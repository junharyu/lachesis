// Tile sorting, LPT queue, chunk reduction, and per-frame policy, shared by the
// 3DGS and 3DGUT rasterizers.
#include <cub/device/device_radix_sort.cuh>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <cooperative_groups.h>
#include "Coexec.cuh"

namespace cg = cooperative_groups;

namespace gsplat {
namespace coexec {

uint32_t* lpt_queue_word(cudaStream_t stream) {
    static uint32_t* word = nullptr;
    if (word == nullptr) {
        word = reinterpret_cast<uint32_t*>(
            c10::cuda::CUDACachingAllocator::raw_alloc(sizeof(uint32_t)));
    }
    cudaMemsetAsync(word, 0, sizeof(uint32_t), stream);
    return word;
}

__global__ void tile_workloads_kernel(
    uint32_t n_tiles,
    const int32_t* __restrict__ tile_offsets,
    uint32_t n_isects,
    uint32_t* __restrict__ workloads,
    uint32_t* __restrict__ ids
) {
    uint32_t t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n_tiles) return;
    const uint32_t start = (uint32_t)tile_offsets[t];
    const uint32_t end = (t + 1u == n_tiles) ? n_isects
                                             : (uint32_t)tile_offsets[t + 1];
    workloads[t] = end - start;
    ids[t] = t;
}

__global__ void identity_kernel(uint32_t n, uint32_t* __restrict__ out) {
    uint32_t t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t < n) out[t] = t;
}

void identity_tile_ids(uint32_t n_tiles, uint32_t* out, cudaStream_t stream) {
    identity_kernel<<<(n_tiles + 255) / 256, 256, 0, stream>>>(n_tiles, out);
}

void sorted_tile_ids(
    uint32_t n_tiles,
    const int32_t* tile_offsets,
    uint32_t n_isects,
    uint32_t* out_sorted,
    cudaStream_t stream
) {
    const size_t bytes = (size_t)n_tiles * sizeof(uint32_t);
    uint32_t* workloads = reinterpret_cast<uint32_t*>(
        c10::cuda::CUDACachingAllocator::raw_alloc(bytes));
    uint32_t* ids = reinterpret_cast<uint32_t*>(
        c10::cuda::CUDACachingAllocator::raw_alloc(bytes));
    uint32_t* sorted_w = reinterpret_cast<uint32_t*>(
        c10::cuda::CUDACachingAllocator::raw_alloc(bytes));

    tile_workloads_kernel<<<(n_tiles + 255) / 256, 256, 0, stream>>>(
        n_tiles, tile_offsets, n_isects, workloads, ids);

    size_t temp_bytes = 0;
    cub::DeviceRadixSort::SortPairsDescending(
        nullptr, temp_bytes, workloads, sorted_w, ids, out_sorted,
        n_tiles, 0, sizeof(uint32_t) * 8, stream);
    void* temp = c10::cuda::CUDACachingAllocator::raw_alloc(temp_bytes);
    cub::DeviceRadixSort::SortPairsDescending(
        temp, temp_bytes, workloads, sorted_w, ids, out_sorted,
        n_tiles, 0, sizeof(uint32_t) * 8, stream);

    c10::cuda::CUDACachingAllocator::raw_delete(temp);
    c10::cuda::CUDACachingAllocator::raw_delete(sorted_w);
    c10::cuda::CUDACachingAllocator::raw_delete(ids);
    c10::cuda::CUDACachingAllocator::raw_delete(workloads);
}

// Merges the chunks of each tile in depth order. A negative T marks a chunk that
// terminated early; the chunks after it are skipped.
template <uint32_t CDIM>
__global__ void reduce_kernel(
    const uint32_t* __restrict__ tile_ids,
    uint32_t n_tiles,
    uint32_t num_chunks,
    uint32_t tile_size,
    uint32_t tile_width,
    uint32_t image_width,
    uint32_t image_height,
    const float* __restrict__ partial,
    const uint32_t* __restrict__ partial_idx,
    const float* __restrict__ backgrounds,
    float* __restrict__ render_colors,
    float* __restrict__ render_alphas,
    int32_t* __restrict__ last_ids,
    const uint32_t* __restrict__ policy
) {
    auto block = cg::this_thread_block();
    const uint32_t tile_idx = blockIdx.x;
    if (policy != nullptr) {
        n_tiles = policy[1];
        num_chunks = policy[2];
    }
    if (tile_idx >= n_tiles) return;

    const uint32_t tile_id = tile_ids[tile_idx];
    const uint32_t ty = tile_id / tile_width;
    const uint32_t tx = tile_id % tile_width;
    const uint32_t i = ty * tile_size + block.thread_index().y;
    const uint32_t j = tx * tile_size + block.thread_index().x;
    if (i >= image_height || j >= image_width) return;
    const uint32_t pix_id = i * image_width + j;

    const uint32_t block_size = tile_size * tile_size;
    const uint32_t compact_hw = n_tiles * block_size;
    const uint32_t compact_id = tile_idx * block_size + block.thread_rank();
    #define PGET(plane, sid)                                                   \
        partial[((uint32_t)(plane)) * num_chunks * compact_hw                  \
                + ((uint32_t)(sid)) * compact_hw + compact_id]

    float T = 1.0f;
    float out[CDIM] = {0.f};
    uint32_t cur_idx = 0;

    for (uint32_t sid = 0; sid < num_chunks; ++sid) {
        const float Ts = PGET(COEXEC_PLANE_T, sid);
        const float T_local = fabsf(Ts);
        const bool stopped = (Ts < 0.0f);

#pragma unroll
        for (uint32_t k = 0; k < CDIM; ++k)
            out[k] += T * PGET(COEXEC_PLANE_C + k, sid);

        const uint32_t ci = partial_idx[sid * compact_hw + compact_id];
        if (ci > cur_idx) cur_idx = ci;

        T *= T_local;
        if (stopped) break;
    }

    render_alphas[pix_id] = 1.0f - T;
#pragma unroll
    for (uint32_t k = 0; k < CDIM; ++k)
        render_colors[pix_id * CDIM + k] =
            backgrounds == nullptr ? out[k] : (out[k] + T * backgrounds[k]);
    last_ids[pix_id] = static_cast<int32_t>(cur_idx);
    #undef PGET
}

template <uint32_t CDIM>
void launch_reduce(
    const uint32_t* tile_ids, uint32_t n_tiles, uint32_t num_chunks,
    uint32_t tile_size, uint32_t tile_width,
    uint32_t image_width, uint32_t image_height,
    const float* partial, const uint32_t* partial_idx,
    const float* backgrounds,
    float* render_colors, float* render_alphas, int32_t* last_ids,
    cudaStream_t stream,
    const uint32_t* policy
) {
    dim3 grid = {n_tiles, 1, 1};
    dim3 threads = {tile_size, tile_size, 1};
    reduce_kernel<CDIM><<<grid, threads, 0, stream>>>(
        tile_ids, n_tiles, num_chunks, tile_size, tile_width,
        image_width, image_height, partial, partial_idx, backgrounds,
        render_colors, render_alphas, last_ids, policy);
}

// Selects (h, k) for the current frame.
__global__ void policy_decide_kernel(
    const uint32_t* __restrict__ sorted_tile_ids,
    const int32_t* __restrict__ tile_offsets,
    uint32_t n_tiles, uint32_t n_isects, uint32_t K, uint32_t block_size,
    uint32_t h_max, uint32_t k_max, uint32_t hk_cap,
    float lam, float beta, float eps,
    uint32_t* __restrict__ state, uint32_t* __restrict__ queue
) {
    const uint32_t lane = threadIdx.x;
    auto count = [&](uint32_t t) -> float {
        const uint32_t s = (uint32_t)tile_offsets[t];
        const uint32_t e = (t + 1u == n_tiles) ? n_isects : (uint32_t)tile_offsets[t + 1];
        return (float)(e - s);
    };
    const float W = (float)n_isects;
    const float Kf = fmaxf((float)K, 1.0f);
    const uint32_t lim = min(h_max, n_tiles);
    const float N1 = count(sorted_tile_ids[0]);
    const float T0 = fmaxf(W / Kf, N1) + beta * N1;
    float bestT = (1.0f - eps) * T0;
    uint32_t bestH = 0u, bestK = 1u;

    for (uint32_t k = 2u; k <= k_max; k <<= 1) {
        float carryC = 0.0f;                   // largest chunk so far
        for (uint32_t base = 0u; base < lim; base += 32u) {
            const uint32_t i = base + lane;    // candidate h = i + 1
            float Ni = 0.0f, Nnext = 0.0f;
            if (i < lim) {
                Ni = count(sorted_tile_ids[i]);
                if (i + 1u < n_tiles) Nnext = count(sorted_tile_ids[i + 1u]);
            }
            // A tile has at most ceil(N / block_size) chunks.
            const float c = fmaxf(fminf((float)k, ceilf(Ni / (float)block_size)), 1.0f);
            float Cmax = (i < lim) ? (Ni / c) : 0.0f;
            for (int off = 1; off < 32; off <<= 1) {
                const float c2 = __shfl_up_sync(0xffffffffu, Cmax, off);
                if (lane >= (uint32_t)off) Cmax = fmaxf(Cmax, c2);
            }
            Cmax = fmaxf(Cmax, carryC);
            carryC = __shfl_sync(0xffffffffu, Cmax, 31);

            const float ell = fmaxf(Cmax, Nnext);
            const bool ok = (i < lim) && (hk_cap == 0u || (i + 1u) * k <= hk_cap);
            float T = ok ? fmaxf((W + lam * (float)(i + 1u) * (float)k) / Kf, ell) + beta * ell
                         : 3.4e38f;
            uint32_t hCand = i + 1u;
            for (int off = 16; off > 0; off >>= 1) {
                const float oT = __shfl_down_sync(0xffffffffu, T, off);
                const uint32_t oH = __shfl_down_sync(0xffffffffu, hCand, off);
                if (oT < T) { T = oT; hCand = oH; }
            }
            if (lane == 0u && T < bestT) { bestT = T; bestH = hCand; bestK = k; }
            // Stop when a larger h cannot improve the result.
            const float bestT_all = __shfl_sync(0xffffffffu, bestT, 0);
            if ((W + lam * (float)min(base + 32u, lim) * (float)k) / Kf > bestT_all) break;
        }
    }
    if (lane != 0u) return;
    state[0] = (bestH > 0u) ? 1u : 0u;
    state[1] = bestH;
    state[2] = (bestH > 0u) ? bestK : 1u;
    state[3] = 1u;
    *queue = bestH;                            // LPT starts after the chunked tiles
}

void launch_policy_decide(
    const uint32_t* sorted_tile_ids, const int32_t* tile_offsets,
    uint32_t n_tiles, uint32_t n_isects, uint32_t K, uint32_t block_size,
    uint32_t h_max, uint32_t k_max, uint32_t hk_cap,
    float lam, float beta, float eps,
    uint32_t* state, uint32_t* queue, cudaStream_t stream
) {
    policy_decide_kernel<<<1, 32, 0, stream>>>(
        sorted_tile_ids, tile_offsets, n_tiles, n_isects, K, block_size,
        h_max, k_max, hk_cap, lam, beta, eps, state, queue);
}

// Instantiated for 3 (RGB) and 4 (RGB + depth) channels.
template void launch_reduce<3>(
    const uint32_t*, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
    uint32_t, const float*, const uint32_t*, const float*,
    float*, float*, int32_t*, cudaStream_t, const uint32_t*);
template void launch_reduce<4>(
    const uint32_t*, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
    uint32_t, const float*, const uint32_t*, const float*,
    float*, float*, int32_t*, cudaStream_t, const uint32_t*);

} // namespace coexec
} // namespace gsplat
