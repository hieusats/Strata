#pragma once

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#if defined(__linux__) && !defined(STRATA_USE_HIP)
#include "ncx_decode_cache.hpp"
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace ncx {

// A layer owns the dense prefix on device and the rest in an unlinked, preallocated
// file. Absolute offsets let speculative rollback overwrite rows without a log replay.
struct ColdKV {
    uint8_t *k = nullptr, *v = nullptr;
    size_t bytes = 0;
#if defined(__linux__) && !defined(STRATA_USE_HIP)
    DecodeCache cache;
#endif
    int resident_end = 0;
    void invalidate() {
        resident_end = 0;
#if defined(__linux__) && !defined(STRATA_USE_HIP)
        cache.next = -1;
#endif
    }

    ColdKV() = default;
    ColdKV(const ColdKV&) = delete;
    ColdKV& operator=(const ColdKV&) = delete;
    ~ColdKV() {
#if defined(__linux__) && !defined(STRATA_USE_HIP)
        if (cache.tags) cudaFree(cache.tags);
        if (k) munmap(k, bytes);
#endif
    }

    bool open_layer(const std::string& dir, size_t plane) {
#if defined(__linux__) && !defined(STRATA_USE_HIP)
        std::string name = dir + "/ncx-kv-XXXXXX";
        int fd = mkostemp(name.data(), O_CLOEXEC);
        if (fd < 0) return false;
        int err = unlink(name.c_str()) == 0 ? 0 : errno;
        if (!err) err = posix_fallocate(fd, 0, 2 * plane);
        if (!err) {
            void* p = mmap(nullptr, 2 * plane, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
            if (p == MAP_FAILED) err = errno;
            else {
                k = static_cast<uint8_t*>(p);
                v = k + plane;
                bytes = 2 * plane;
            }
        }
        close(fd);
        if (!err) {
            CK(cudaMalloc(reinterpret_cast<void**>(&cache.tags), DecodeCache::bytes));
            cache.demand = reinterpret_cast<int*>(cache.tags + DecodeCache::entries);
        }
        if (err) errno = err;
        return !err;
#else
        return false;
#endif
    }
};

// Two host banks share one device table. Keep MQA's query count above 16 when
// subdividing prefill: smaller launches change the kernel's split reduction.
struct TieredKV {
    static constexpr int topk = 2048;
    static constexpr int tile = 34;
    static constexpr int capacity = tile * topk;
    std::string dir;
    int hot = topk;
    size_t rb = 0;
    static constexpr int group = 4 * tile;
    std::vector<int32_t> slots, touched;
    int32_t* ids = nullptr;
    uint8_t* buffers[2] = {};
    cudaEvent_t ready[2] = {};
    size_t staged = 0, archived = 0, index_bytes = 0;
    size_t decode_hits = 0, decode_misses = 0, decode_queries = 0;

    // Borrow one layer's K/V from the prefill arena, never from the decode budget.
    // Chunks of the same layer run consecutively in layer-major prefill.
    struct Prefill {
        uint8_t* data = nullptr;
        int rows = 0;
        const ColdKV* owner = nullptr;
        int end = 0;
    } prefill;
    size_t history_loads = 0, history_reuses = 0;
    static constexpr size_t metadata_per_layer =
#if defined(__linux__) && !defined(STRATA_USE_HIP)
        DecodeCache::bytes;
#else
        0;
#endif

    TieredKV() = default;
    TieredKV(const TieredKV&) = delete;
    TieredKV& operator=(const TieredKV&) = delete;
    ~TieredKV() {
        for (auto ev : ready) if (ev) cudaEventDestroy(ev);
        if (ids) cudaFreeHost(ids);
    }
    static bool needs_file(int ctx) { return ctx > topk + capacity; }
    size_t pinned_bytes() const { return size_t(group) * topk * sizeof(int32_t) + 4 * capacity * rb; }

    int device_rows(int ctx) const { return dir.empty() ? ctx : std::min(ctx, hot + capacity); }
    static int batch(int left, int limit = tile) {
        if (left <= limit) return left;
        return std::min(limit, left - 17);
    }
    void init(int ctx, size_t row_bytes) {
        if (!needs_file(ctx)) { dir.clear(); return; }
        rb = row_bytes;
        slots.assign(ctx - hot, -1);
        touched.reserve(capacity);
        CK(cudaMallocHost(reinterpret_cast<void**>(&ids), pinned_bytes()));
        buffers[0] = reinterpret_cast<uint8_t*>(ids + group * topk);
        buffers[1] = buffers[0] + 2 * capacity * rb;
        for (auto& ev : ready) CK(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming));
    }

    // Only deduplicate physical reads. Keep every selected entry in its original
    // reduction order (including padding) and leave the indexer itself untouched.
    size_t gather(const ColdKV& file, int pos, int count, int32_t* rows, uint8_t* dst) {
        for (int i = 0; i < count * topk; ++i) {
            int32_t& id = rows[i];
            if (id < hot) continue;
            if (id > pos + i / topk || size_t(id - hot) >= slots.size()) {
                std::fprintf(stderr, "[kv] invalid DSA row %d at position %d\n", id, pos + i / topk);
                std::exit(2);
            }
            const int cold = id - hot;
            int32_t& slot = slots[cold];
            if (slot < 0) {
                slot = hot + int(touched.size());
                touched.push_back(cold);
            }
            id = slot;
        }
        const size_t bytes = pack_rows(file, touched.data(), touched.size(), dst);
        for (int row : touched) slots[row] = -1;
        touched.clear();
        return bytes;
    }

    size_t pack_rows(const ColdKV& file, const int32_t* cold, size_t count, uint8_t* dst) {
        const size_t bytes = count * rb;
        // Read ahead across the sparse source while writing sequentially to pinned RAM.
        for (size_t i = 0; i < count; ++i) {
#if defined(__GNUC__)
            if (i + 12 < count) {
                const size_t next = cold[i + 12] * rb;
                for (size_t j = 0; j < rb; j += 64) {
                    __builtin_prefetch(file.k + next + j);
                    __builtin_prefetch(file.v + next + j);
                }
            }
#endif
            const size_t src = cold[i] * rb;
            std::memcpy(dst + i * rb, file.k + src, rb);
            std::memcpy(dst + bytes + i * rb, file.v + src, rb);
        }
        staged += bytes * 2;
        return bytes;
    }
};

} // namespace ncx
