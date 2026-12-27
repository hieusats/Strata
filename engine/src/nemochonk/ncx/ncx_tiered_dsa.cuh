#pragma once

#include "ncx_tiered_kv.hpp"
#include "nc_kernels.cuh"

namespace ncx {
using namespace strata::nemochonk;

// The device suffix doubles as append scratch and the compact attention table.
// A single stream orders all transfers against the native append and MQA kernels.
inline void append_cold(TieredKV& tier, ColdKV& file, const __nv_bfloat16* k, const __nv_bfloat16* v,
                        void* kc, void* vc, int pos, int count, int dim, NcKvType type, cudaStream_t st) {
    const int prefix = std::clamp(tier.hot - pos, 0, count);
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

inline void attend_cold(TieredKV& tier, const ColdKV& file, const __nv_bfloat16* q, void* kc, void* vc,
                        int32_t* indices, __nv_bfloat16* out, float* split_o, float* split_ml,
                        int pos, int count, int heads, int dim, NcKvType type, cudaStream_t st) {
    for (int i = 0; i < count;) {
        const int n = TieredKV::batch(count - i);
        int32_t* idx = indices + size_t(i) * TieredKV::topk;
        const size_t nb = size_t(n) * TieredKV::topk * sizeof(int32_t);
        CK(cudaMemcpyAsync(tier.ids.data(), idx, nb, cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st)); // also publishes this layer's just-appended rows
        const size_t bytes = tier.gather(file, pos + i, n);
        if (bytes) {
            const size_t offset = tier.hot * tier.rb;
            CK(cudaMemcpyAsync(static_cast<uint8_t*>(kc) + offset, tier.keys.data(), bytes, cudaMemcpyHostToDevice, st));
            CK(cudaMemcpyAsync(static_cast<uint8_t*>(vc) + offset, tier.values.data(), bytes, cudaMemcpyHostToDevice, st));
            CK(cudaMemcpyAsync(idx, tier.ids.data(), nb, cudaMemcpyHostToDevice, st));
        }
        const size_t off = size_t(i) * heads * dim;
        nc_mqa_attention(q + off, kc, vc, idx, TieredKV::topk, out + off, split_o, split_ml,
                         pos + i, n, heads, dim, st, nullptr, type, false);
        i += n;
    }
}
} // namespace ncx
