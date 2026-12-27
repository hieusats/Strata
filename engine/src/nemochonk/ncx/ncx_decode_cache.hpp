#pragma once
#include <cstddef>
#include <cuda_runtime.h>

namespace ncx {

struct DecodeCache {
    static constexpr int width = 2048, banks = 32, entries = width * banks;
    static constexpr size_t tag_bytes = entries * sizeof(unsigned long long);
    static constexpr size_t demand_bytes = (width + 2) * sizeof(int);
    static constexpr size_t bytes = tag_bytes + demand_bytes;
    unsigned long long* tags = nullptr;
    int* demand = nullptr;
    int next = -1;

    __host__ __device__ static int start(int pos) { return (2 + pos % banks) * width; }
    void remap(int* ids, int pos, cudaStream_t st);
};

} // namespace ncx
