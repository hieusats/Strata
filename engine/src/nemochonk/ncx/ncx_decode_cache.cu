#include <cuda_runtime.h>
#include "ncx_decode_cache.hpp"

namespace ncx {

// One CTA owns a complete query. Finish all tag reads before publishing any
// replacements: even a hash collision cannot evict a hit during this lookup.
__global__ void remap_decode(int* ids, unsigned long long* tags, int* demand, int pos) {
    constexpr int width = DecodeCache::width, banks = DecodeCache::banks;
    __shared__ int misses, hits, invalid;
    if (!threadIdx.x) misses = hits = invalid = 0;
    __syncthreads();
    const unsigned step = unsigned(pos) * width;
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        const int row = ids[i];
        if (row < width) continue; // prefix and masked entries
        if (row > pos) { atomicExch(&invalid, 1); continue; }
        if (row == pos) { ids[i] = width; continue; } // native append scratch
        const auto tag = tags[row % DecodeCache::entries];
        const unsigned logical = unsigned(tag);
        const unsigned age = (step - (logical & ~(width - 1u))) / width;
        if (unsigned(tag >> 32) == unsigned(row) && age > 0 && age < banks) {
            ids[i] = 2 * width + logical % (banks * width);
            atomicAdd(&hits, 1);
        } else {
            const int j = atomicAdd(&misses, 1);
            demand[2 + j] = row - width;
            ids[i] = DecodeCache::start(pos) + j;
        }
    }
    __syncthreads();
    if (!threadIdx.x) {
        demand[0] = invalid ? -1 : misses;
        demand[1] = hits;
    }
    for (int i = threadIdx.x; i < misses; i += blockDim.x) {
        const unsigned row = demand[2 + i] + width;
        // Collisions affect reuse only. The physical slot for every miss is unique.
        atomicExch(tags + row % DecodeCache::entries, (static_cast<unsigned long long>(row) << 32) | (step + i));
    }
}

void DecodeCache::remap(int* ids, int pos, cudaStream_t st) {
    remap_decode<<<1, 256, 0, st>>>(ids, tags, demand, pos);
}

} // namespace ncx
