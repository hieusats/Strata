#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#define CK(call) do { const auto err = (call); if (err != cudaSuccess) { \
    std::fprintf(stderr, "%s: %s\n", #call, cudaGetErrorString(err)); std::exit(1); } } while (0)
#include "ncx_tiered_dsa.cuh"

using namespace strata::nemochonk;

template<class T> struct Device {
    T* p;
    explicit Device(size_t n) { CK(cudaMalloc(&p, n * sizeof(T))); }
    ~Device() { cudaFree(p); }
};

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) return 77;
    constexpr int ctx = 73728, dim = 256, heads = 16, queries = 273, topk = ncx::TieredKV::topk;
    constexpr auto type = NcKvType::Q8_0;
    const size_t rb = nc_kv_row_bytes(dim, type);
    ncx::TieredKV tier;
    tier.dir = ".";
    tier.init(topk + ncx::TieredKV::capacity, rb);
    if (!tier.dir.empty() || tier.ids) return 1;
    tier.dir = ".";
    tier.init(ctx, rb);
    ncx::ColdKV file;
    if (!file.open_layer(tier.dir, (ctx - tier.hot) * rb)) { std::perror("cold layer"); return 1; }
    const size_t gpu_bytes = tier.device_rows(ctx) * rb;
    if (gpu_bytes >= ctx * rb) return 1;
    Device<uint8_t> full_k(ctx * rb), full_v(ctx * rb), kc(gpu_bytes), vc(gpu_bytes);
    Device<__nv_bfloat16> k(ctx * dim), v(ctx * dim), q(queries * heads * dim), expected(queries * heads * dim), actual(queries * heads * dim);
    Device<int32_t> indices(queries * topk);
    Device<float> split_o(queries * heads * dim), split_ml(queries * heads * 2);
    std::mt19937 rng(37);
    auto fill = [&](auto* dst, size_t n) {
        std::vector<__nv_bfloat16> host(n);
        for (auto& x : host) x = __float2bfloat16((int(rng() % 256) - 128) / 256.0f);
        CK(cudaMemcpy(dst, host.data(), n * 2, cudaMemcpyHostToDevice));
    };
    fill(q.p, queries * heads * dim);
    fill(k.p, ctx * dim);
    fill(v.p, ctx * dim);
    cudaStream_t st;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    auto append = [&](int pos, int n) {
        nc_kv_cache_append(k.p, v.p, full_k.p, full_v.p, pos, n, dim, st, type);
        ncx::append_cold(tier, file, k.p, v.p, kc.p, vc.p, pos, n, dim, type, st);
    };
    const int boundary = topk + ncx::TieredKV::capacity;
    append(0, boundary - queries);
    auto compare = [&](int pos, int n) {
        append(pos, n);
        std::vector<int32_t> ids(n * topk);
        for (int i = 0; i < n; ++i) {
            auto* row = ids.data() + i * topk;
            for (int j = 0; j < topk; ++j) row[j] = int(rng() % (pos + i + 1));
            row[0] = 0; row[1] = tier.hot - 1; row[2] = tier.hot;
            row[3] = row[4] = pos + i; row[5] = -1;
            row[6] = tier.hot + 65536; // hash collision with row[2]
            row[7] = tier.hot + 1;
            row[8] = pos - 1;
        }
        CK(cudaMemcpyAsync(indices.p, ids.data(), ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice, st));
        nc_mqa_attention(q.p, full_k.p, full_v.p, indices.p, topk, expected.p, split_o.p, split_ml.p,
                         pos, n, heads, dim, st, nullptr, type, true);
        ncx::attend_cold(tier, file, q.p, kc.p, vc.p, indices.p, actual.p, split_o.p, split_ml.p,
                         pos, n, heads, dim, type, st);
        std::vector<uint16_t> ref(n * heads * dim), result(ref.size());
        CK(cudaMemcpyAsync(ref.data(), expected.p, ref.size() * 2, cudaMemcpyDeviceToHost, st));
        CK(cudaMemcpyAsync(result.data(), actual.p, result.size() * 2, cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
        if (ref != result) { std::fprintf(stderr, "Q8_0 mismatch at %d for T=%d\n", pos, n); std::exit(1); }
    };
    compare(boundary - queries, queries);
    if (tier.staged != 0) return 1;
    Device<uint8_t> history(2 * ctx * rb);
    tier.prefill = {history.p, ctx};
    compare(boundary, 128);
    compare(boundary + 128, 128);
    if (tier.history_loads != 1 || tier.history_reuses != 1) return 1;
    compare(boundary + 64, 128); // rewind must reload the historical prefix
    if (tier.history_loads != 2) return 1;
    tier.prefill = {};
    compare(boundary + 192, 1);
    append(boundary + 193, ctx - queries - boundary - 193);
    for (int n : {273, 152, 137, 136, 128, 69, 35, 17, 16, 8}) compare(ctx - n, n);
    for (int i = 65; i > 0; --i) compare(ctx - i, 1);
    if (!tier.decode_hits || !tier.decode_misses) return 1;
    const auto hits = tier.decode_hits;
    compare(ctx - 4, 1);
    if (tier.decode_hits != hits) return 1;
    file.invalidate();
    compare(ctx - 3, 1);
    if (tier.decode_hits != hits) return 1;
    CK(cudaStreamDestroy(st));
    std::puts("Q8_0 dense-cache vs NVMe sparse attention: bit-exact");
}
