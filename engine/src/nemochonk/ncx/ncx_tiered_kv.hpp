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

    ColdKV() = default;
    ColdKV(const ColdKV&) = delete;
    ColdKV& operator=(const ColdKV&) = delete;
    ~ColdKV() {
#if defined(__linux__) && !defined(STRATA_USE_HIP)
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
        if (err) errno = err;
        return !err;
#else
        return false;
#endif
    }
};

// One staging buffer per engine. Keep MQA's query count above 16 when
// subdividing prefill: smaller launches change the kernel's split reduction.
struct TieredKV {
    static constexpr int topk = 2048;
    static constexpr int tile = 34;
    static constexpr int capacity = tile * topk;
    std::string dir;
    int hot = topk;
    size_t rb = 0;
    std::vector<int32_t> ids, slots, touched;
    std::vector<uint8_t> keys, values;
    size_t staged = 0, archived = 0;

    int device_rows(int ctx) const { return dir.empty() ? ctx : std::min(ctx, hot + capacity); }
    static int batch(int left) {
        if (left <= tile) return left;
        return std::min(tile, left - 17);
    }
    void init(int ctx, size_t row_bytes) {
        rb = row_bytes;
        const int rows = device_rows(ctx) - hot;
        slots.assign(ctx - hot, -1);
        touched.reserve(rows);
        ids.resize(capacity);
        keys.resize(rows * rb);
        values.resize(rows * rb);
    }

    // Only deduplicate physical reads. Keep every selected entry in its original
    // reduction order (including padding) and leave the indexer itself untouched.
    size_t gather(const ColdKV& file, int pos, int count) {
        for (int i = 0; i < count * topk; ++i) {
            int32_t& id = ids[i];
            if (id < hot) continue;
            if (id > pos + i / topk || size_t(id - hot) >= slots.size()) {
                std::fprintf(stderr, "[kv] invalid DSA row %d at position %d\n", id, pos + i / topk);
                std::exit(2);
            }
            const int cold = id - hot;
            int32_t& slot = slots[cold];
            if (slot < 0) {
                const size_t dst = touched.size() * rb;
                const size_t src = size_t(cold) * rb;
                std::memcpy(keys.data() + dst, file.k + src, rb);
                std::memcpy(values.data() + dst, file.v + src, rb);
                slot = hot + int(touched.size());
                touched.push_back(cold);
            }
            id = slot;
        }
        const size_t bytes = touched.size() * rb;
        for (int row : touched) slots[row] = -1;
        touched.clear();
        staged += bytes * 2;
        return bytes;
    }
};

} // namespace ncx
