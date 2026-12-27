#pragma once

#include "ncx_tiered_kv.hpp"
#include "nc_kernels.cuh"

namespace ncx {
using namespace strata::nemochonk;

// The device suffix doubles as append scratch and the compact attention table.
// A single stream orders all transfers against the native append and MQA kernels.
inline void append_cold(TieredKV& tier, ColdKV& file, const __nv_bfloat16* k, const __nv_bfloat16* v,
                        void* kc, void* vc, int pos, int count, int dim, NcKvType type, cudaStream_t st) {
    auto& pp = tier.prefill;
    const int end = pos + count;
    const int prefix = std::clamp(tier.hot - pos, 0, count);
    // The entire live sequence fits in this layer's existing allocation. Mirror
    // appends so a later transition or conversation snapshot needs no backfill.
    const bool resident = end <= tier.hot + TieredKV::capacity && pos <= std::max(tier.hot, file.resident_end);
    const bool borrow = !resident && count > 16 && end <= pp.rows;
    if (resident || borrow) {
        file.invalidate();
        auto* keys = static_cast<uint8_t*>(kc);
        auto* vals = static_cast<uint8_t*>(vc);
        if (borrow) {
            keys = pp.data;
            vals = keys + pp.rows * tier.rb;
            if (pp.owner != &file || pp.end != pos) {
                const size_t head = std::min(pos, tier.hot) * tier.rb;
                const size_t tail = pos * tier.rb - head;
                CK(cudaMemcpyAsync(keys, kc, head, cudaMemcpyDeviceToDevice, st));
                CK(cudaMemcpyAsync(vals, vc, head, cudaMemcpyDeviceToDevice, st));
                if (tail) {
                    CK(cudaMemcpyAsync(keys + head, file.k, tail, cudaMemcpyHostToDevice, st));
                    CK(cudaMemcpyAsync(vals + head, file.v, tail, cudaMemcpyHostToDevice, st));
                    tier.staged += 2 * tail;
                }
                ++tier.history_loads;
            } else {
                ++tier.history_reuses;
            }
        } else {
            file.resident_end = end;
        }
        pp.owner = borrow ? &file : nullptr;
        pp.end = end;
        nc_kv_cache_append(k, v, keys, vals, pos, count, dim, st, type);
        if (borrow && prefix) {
            CK(cudaMemcpyAsync(static_cast<uint8_t*>(kc) + pos * tier.rb, keys + pos * tier.rb, prefix * tier.rb, cudaMemcpyDeviceToDevice, st));
            CK(cudaMemcpyAsync(static_cast<uint8_t*>(vc) + pos * tier.rb, vals + pos * tier.rb, prefix * tier.rb, cudaMemcpyDeviceToDevice, st));
        }
        if (count > prefix) {
            const size_t src = (pos + prefix) * tier.rb, dst = src - tier.hot * tier.rb;
            const size_t bytes = (count - prefix) * tier.rb;
            CK(cudaMemcpyAsync(file.k + dst, keys + src, bytes, cudaMemcpyDeviceToHost, st));
            CK(cudaMemcpyAsync(file.v + dst, vals + src, bytes, cudaMemcpyDeviceToHost, st));
            tier.archived += 2 * bytes;
        }
        return;
    }
    pp.owner = nullptr;
    if (count != 1) file.invalidate();
    file.resident_end = 0;
    if (prefix) nc_kv_cache_append(k, v, kc, vc, pos, prefix, dim, st, type);
    for (int i = prefix; i < count; i += TieredKV::capacity) {
        const int n = std::min(count - i, TieredKV::capacity);
        nc_kv_cache_append(k + size_t(i) * dim, v + size_t(i) * dim, kc, vc, tier.hot, n, dim, st, type);
        const size_t src = tier.hot * tier.rb, dst = (pos + i - tier.hot) * tier.rb;
        CK(cudaMemcpyAsync(file.k + dst, static_cast<uint8_t*>(kc) + src, n * tier.rb, cudaMemcpyDeviceToHost, st));
        CK(cudaMemcpyAsync(file.v + dst, static_cast<uint8_t*>(vc) + src, n * tier.rb, cudaMemcpyDeviceToHost, st));
        tier.archived += 2 * n * tier.rb;
    }
}

#if defined(__linux__) && !defined(STRATA_USE_HIP)
inline void fetch_decode(TieredKV& tier, ColdKV& file, void* kc, void* vc, int32_t* indices, int pos, cudaStream_t st) {
    static_assert(TieredKV::topk == DecodeCache::width);
    static_assert((DecodeCache::banks + 1) * DecodeCache::width <= TieredKV::capacity);
    auto& cache = file.cache;
    // Each tag holds a 32-bit logical row offset. Clear on discontinuity or wrap.
    if (cache.next != pos || unsigned(pos) * DecodeCache::width == 0)
        CK(cudaMemsetAsync(cache.tags, 0, DecodeCache::tag_bytes, st));
    cache.next = pos + 1;
    cache.remap(indices, pos, st);
    CK(cudaMemcpyAsync(tier.ids, cache.demand, DecodeCache::demand_bytes, cudaMemcpyDeviceToHost, st));
    CK(cudaStreamSynchronize(st));
    const int misses = tier.ids[0];
    if (misses < 0) { std::fprintf(stderr, "[kv] invalid DSA row at position %d\n", pos); std::exit(2); }
    tier.decode_hits += tier.ids[1];
    tier.decode_misses += misses;
    ++tier.decode_queries;
    tier.index_bytes += DecodeCache::demand_bytes;
    if (!misses) return;
    auto* buf = tier.buffers[0];
    const size_t bytes = tier.pack_rows(file, tier.ids + 2, misses, buf);
    const size_t dst = DecodeCache::start(pos) * tier.rb;
    CK(cudaMemcpyAsync(static_cast<uint8_t*>(kc) + dst, buf, bytes, cudaMemcpyHostToDevice, st));
    CK(cudaMemcpyAsync(static_cast<uint8_t*>(vc) + dst, buf + bytes, bytes, cudaMemcpyHostToDevice, st));
}
#endif

inline void attend_cold(TieredKV& tier, ColdKV& file, const __nv_bfloat16* q, void* kc, void* vc,
                        int32_t* indices, __nv_bfloat16* out, float* split_o, float* split_ml,
                        int pos, int count, int heads, int dim, NcKvType type, cudaStream_t st) {
    const auto& pp = tier.prefill;
    if (file.resident_end == pos + count || pp.owner == &file) {
        if (pp.owner == &file) {
            kc = pp.data;
            vc = pp.data + pp.rows * tier.rb;
        }
        nc_mqa_attention(q, kc, vc, indices, TieredKV::topk, out, split_o, split_ml,
                         pos, count, heads, dim, st, nullptr, type, false);
        return;
    }
#if defined(__linux__) && !defined(STRATA_USE_HIP)
    if (count == 1) {
        fetch_decode(tier, file, kc, vc, indices, pos, st);
        nc_mqa_attention(q, kc, vc, indices, TieredKV::topk, out, split_o, split_ml,
                         pos, count, heads, dim, st, nullptr, type, false);
        return;
    }
#endif
    for (int base = 0; base < count;) {
        const int len = TieredKV::batch(count - base, TieredKV::group);
        const size_t total = size_t(len) * TieredKV::topk * sizeof(int32_t);
        CK(cudaMemcpyAsync(tier.ids, indices + size_t(base) * TieredKV::topk, total, cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st)); // publishes appends, releases both banks and the index buffer
        tier.index_bytes += total;
        int turn = 0;
        for (int i = 0; i < len; ++turn) {
            const int n = TieredKV::batch(len - i);
            const int bank = turn & 1;
            if (turn >= 2) CK(cudaEventSynchronize(tier.ready[bank]));
            uint8_t* buf = tier.buffers[bank];
            int32_t* rows = tier.ids + size_t(i) * TieredKV::topk;
            int32_t* idx = indices + size_t(base + i) * TieredKV::topk;
            const size_t bytes = tier.gather(file, pos + base + i, n, rows, buf);
            if (bytes) {
                const size_t offset = tier.hot * tier.rb;
                const size_t nb = size_t(n) * TieredKV::topk * sizeof(int32_t);
                CK(cudaMemcpyAsync(static_cast<uint8_t*>(kc) + offset, buf, bytes, cudaMemcpyHostToDevice, st));
                CK(cudaMemcpyAsync(static_cast<uint8_t*>(vc) + offset, buf + bytes, bytes, cudaMemcpyHostToDevice, st));
                CK(cudaMemcpyAsync(idx, rows, nb, cudaMemcpyHostToDevice, st));
                tier.index_bytes += nb;
            }
            // Before reusing this bank two tiles later, wait for DMA, not attention.
            if (len - i - n > TieredKV::tile) CK(cudaEventRecord(tier.ready[bank], st));
            const size_t off = size_t(base + i) * heads * dim;
            nc_mqa_attention(q + off, kc, vc, idx, TieredKV::topk, out + off, split_o, split_ml,
                             pos + base + i, n, heads, dim, st, nullptr, type, false);
            i += n;
        }
        base += len;
    }
}
} // namespace ncx
