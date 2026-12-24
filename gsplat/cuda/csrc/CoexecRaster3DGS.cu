// Chunk and LPT kernels for the 3DGS rasterizer.
//
//   chunk   one CTA per (tile, chunk); writes partial results that are merged by
//           the reduction kernel in CoexecCommon.cu
//   LPT     persistent CTAs that pull tiles from a queue
#include <ATen/Dispatch.h>
#include <ATen/core/Tensor.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <cooperative_groups.h>

#include "Common.h"
#include "Rasterization.h"
#include "Coexec.cuh"

namespace gsplat {

namespace cg = cooperative_groups;

#define ALPHA_THRESHOLD (1.f / 255.f)

// ------------------------------------------------------------------- chunk

template <uint32_t CDIM, typename scalar_t>
__global__ void coexec_chunk_3dgs_kernel(
    const uint32_t* __restrict__ tile_ids,   // [n_tiles] workload-sorted
    uint32_t n_tiles,
    uint32_t num_chunks,
    const uint32_t n_isects,
    const vec2 *__restrict__ means2d,
    const vec3 *__restrict__ conics,
    const scalar_t *__restrict__ colors,
    const scalar_t *__restrict__ opacities,
    const uint32_t image_width,
    const uint32_t image_height,
    const uint32_t tile_size,
    const uint32_t tile_width,
    const uint32_t tile_height,
    const int32_t *__restrict__ tile_offsets,
    const int32_t *__restrict__ flatten_ids,
    float *__restrict__ partial,             // [(CDIM+1), num_chunks, hw]
    uint32_t *__restrict__ partial_idx,      // [num_chunks, hw]
    uint32_t *__restrict__ sat_flags,        // [n_tiles] or nullptr
    const uint32_t *__restrict__ policy      // policy state or nullptr
) {
    auto block = cg::this_thread_block();
    const uint32_t tile_idx = block.group_index().x;
    const uint32_t chunk_id = block.group_index().y;
    // Use (h, k) selected by the policy.
    if (policy != nullptr) {
        n_tiles = policy[1];
        num_chunks = policy[2];
        if (chunk_id >= num_chunks) return;
    }
    if (tile_idx >= n_tiles) return;

    const uint32_t tile_id = tile_ids[tile_idx];
    const uint32_t ty = tile_id / tile_width;
    const uint32_t tx = tile_id % tile_width;
    const uint32_t i = ty * tile_size + block.thread_index().y;
    const uint32_t j = tx * tile_size + block.thread_index().x;
    const bool inside = (i < image_height && j < image_width);

    const uint32_t block_size = tile_size * tile_size;
    const uint32_t compact_hw = n_tiles * block_size;
    const uint32_t compact_id = tile_idx * block_size + block.thread_rank();
    #define PSET(plane, v)                                                     \
        partial[((uint32_t)(plane)) * num_chunks * compact_hw                  \
                + chunk_id * compact_hw + compact_id] = (v)

    const uint32_t range_start = (uint32_t)tile_offsets[tile_id];
    const uint32_t range_end =
        (tile_id + 1u == tile_width * tile_height)
            ? n_isects
            : (uint32_t)tile_offsets[tile_id + 1];
    const uint32_t total = range_end - range_start;

    // Use at most ceil(total / block_size) chunks.
    const uint32_t eff_chunks =
        max(1u, min(num_chunks, (total + block_size - 1u) / block_size));
    if (chunk_id >= eff_chunks) {
        if (inside) {
            PSET(COEXEC_PLANE_T, 1.0f);
#pragma unroll
            for (uint32_t k = 0; k < CDIM; ++k) PSET(COEXEC_PLANE_C + k, 0.0f);
            partial_idx[chunk_id * compact_hw + compact_id] = 0u;
        }
        return;
    }

    const uint32_t per = (total + eff_chunks - 1u) / eff_chunks;
    const uint32_t chunk_start = range_start + chunk_id * per;
    const uint32_t chunk_end = min(range_start + (chunk_id + 1u) * per, range_end);

    extern __shared__ int s[];
    int32_t *id_batch = (int32_t *)s;
    vec3 *xy_opacity_batch = reinterpret_cast<vec3 *>(&id_batch[block_size]);
    vec3 *conic_batch = reinterpret_cast<vec3 *>(&xy_opacity_batch[block_size]);
    uint32_t *s_sat = reinterpret_cast<uint32_t *>(&conic_batch[block_size]);

    const float px = (float)j + 0.5f;
    const float py = (float)i + 0.5f;
    bool done = !inside;
    // Set when this chunk terminates early; stored as the sign of T.
    bool early_stop = false;

    const uint32_t tr = block.thread_rank();
    const uint32_t num_batches =
        (chunk_end - chunk_start + block_size - 1u) / block_size;

    float T = 1.0f;
    uint32_t cur_idx = 0;
    float pix_out[CDIM] = {0.f};

    for (uint32_t b = 0; b < num_batches; ++b) {
        if (sat_flags != nullptr && tr == 0)
            *s_sat = *(volatile uint32_t *)&sat_flags[tile_idx];
        if (__syncthreads_count(done) >= block_size) break;
        // Stop if an earlier chunk has terminated for every pixel of this tile.
        if (sat_flags != nullptr && *s_sat < chunk_id) break;

        const uint32_t batch_start = chunk_start + block_size * b;
        const uint32_t idx = batch_start + tr;
        if (idx < chunk_end) {
            int32_t g = flatten_ids[idx];
            id_batch[tr] = g;
            const vec2 xy = means2d[g];
            const float opac = opacities[g];
            xy_opacity_batch[tr] = {xy.x, xy.y, opac};
            conic_batch[tr] = conics[g];
        }
        block.sync();

        const uint32_t batch_size = min(block_size, chunk_end - batch_start);
        for (uint32_t t = 0; (t < batch_size) && !done; ++t) {
            const vec3 conic = conic_batch[t];
            const vec3 xy_opac = xy_opacity_batch[t];
            const float opac = xy_opac.z;
            const vec2 delta = {xy_opac.x - px, xy_opac.y - py};
            const float sigma = 0.5f * (conic.x * delta.x * delta.x +
                                        conic.z * delta.y * delta.y) +
                                conic.y * delta.x * delta.y;
            float alpha = min(0.999f, opac * __expf(-sigma));
            if (sigma < 0.f || alpha < ALPHA_THRESHOLD) continue;

            const float next_T = T * (1.0f - alpha);
            if (next_T <= 1e-4f) {
                done = true;
                early_stop = true;
                break;
            }

            int32_t g = id_batch[t];
            const float vis = alpha * T;
            const float *c_ptr = colors + g * CDIM;
#pragma unroll
            for (uint32_t k = 0; k < CDIM; ++k) pix_out[k] += c_ptr[k] * vis;
            cur_idx = batch_start + t;
            T = next_T;
        }
    }

    if (inside) {
        PSET(COEXEC_PLANE_T, early_stop ? -T : T);
#pragma unroll
        for (uint32_t k = 0; k < CDIM; ++k) PSET(COEXEC_PLANE_C + k, pix_out[k]);
        partial_idx[chunk_id * compact_hw + compact_id] = cur_idx;
    }

    // Set the flag once every pixel of the tile has terminated.
    if (sat_flags != nullptr) {
        const int n_sat = __syncthreads_count(early_stop || !inside);
        if (tr == 0 && n_sat == (int)block_size)
            atomicMin(&sat_flags[tile_idx], chunk_id);
    }
    #undef PSET
}

// --------------------------------------------------------------------- LPT

template <uint32_t CDIM, typename scalar_t>
__global__ void coexec_lpt_3dgs_kernel(
    const uint32_t* __restrict__ tile_ids,
    const uint32_t n_tiles,
    const uint32_t n_isects,
    const vec2 *__restrict__ means2d,
    const vec3 *__restrict__ conics,
    const scalar_t *__restrict__ colors,
    const scalar_t *__restrict__ opacities,
    const scalar_t *__restrict__ backgrounds,
    const uint32_t image_width,
    const uint32_t image_height,
    const uint32_t tile_size,
    const uint32_t tile_width,
    const uint32_t tile_height,
    const int32_t *__restrict__ tile_offsets,
    const int32_t *__restrict__ flatten_ids,
    scalar_t *__restrict__ render_colors,
    scalar_t *__restrict__ render_alphas,
    int32_t *__restrict__ last_ids,
    uint32_t *__restrict__ queue
) {
    auto block = cg::this_thread_block();
    const uint32_t block_size = tile_size * tile_size;
    const uint32_t tr = block.thread_rank();

    extern __shared__ int s[];
    int32_t *id_batch = (int32_t *)s;
    vec3 *xy_opacity_batch = reinterpret_cast<vec3 *>(&id_batch[block_size]);
    vec3 *conic_batch = reinterpret_cast<vec3 *>(&xy_opacity_batch[block_size]);
    uint32_t *s_tile = reinterpret_cast<uint32_t *>(&conic_batch[block_size]);

    while (true) {
        if (tr == 0)
            *s_tile = atomicAdd(queue, 1u);
        block.sync();
        const uint32_t tile_idx = *s_tile;
        if (tile_idx >= n_tiles) return;

        const uint32_t tile_id = tile_ids[tile_idx];
        const uint32_t ty = tile_id / tile_width;
        const uint32_t tx = tile_id % tile_width;
        const uint32_t i = ty * tile_size + block.thread_index().y;
        const uint32_t j = tx * tile_size + block.thread_index().x;
        const bool inside = (i < image_height && j < image_width);
        const uint32_t pix_id = i * image_width + j;
        const float px = (float)j + 0.5f;
        const float py = (float)i + 0.5f;
        bool done = !inside;

        const uint32_t range_start = (uint32_t)tile_offsets[tile_id];
        const uint32_t range_end =
            (tile_id + 1u == tile_width * tile_height)
                ? n_isects
                : (uint32_t)tile_offsets[tile_id + 1];
        const uint32_t num_batches =
            (range_end - range_start + block_size - 1u) / block_size;

        float T = 1.0f;
        uint32_t cur_idx = 0;
        float pix_out[CDIM] = {0.f};

        for (uint32_t b = 0; b < num_batches; ++b) {
            if (__syncthreads_count(done) >= block_size) break;

            const uint32_t batch_start = range_start + block_size * b;
            const uint32_t idx = batch_start + tr;
            if (idx < range_end) {
                int32_t g = flatten_ids[idx];
                id_batch[tr] = g;
                const vec2 xy = means2d[g];
                const float opac = opacities[g];
                xy_opacity_batch[tr] = {xy.x, xy.y, opac};
                conic_batch[tr] = conics[g];
            }
            block.sync();

            const uint32_t batch_size = min(block_size, range_end - batch_start);
            for (uint32_t t = 0; (t < batch_size) && !done; ++t) {
                const vec3 conic = conic_batch[t];
                const vec3 xy_opac = xy_opacity_batch[t];
                const float opac = xy_opac.z;
                const vec2 delta = {xy_opac.x - px, xy_opac.y - py};
                const float sigma = 0.5f * (conic.x * delta.x * delta.x +
                                            conic.z * delta.y * delta.y) +
                                    conic.y * delta.x * delta.y;
                float alpha = min(0.999f, opac * __expf(-sigma));
                if (sigma < 0.f || alpha < ALPHA_THRESHOLD) continue;

                const float next_T = T * (1.0f - alpha);
                if (next_T <= 1e-4f) { done = true; break; }

                int32_t g = id_batch[t];
                const float vis = alpha * T;
                const float *c_ptr = colors + g * CDIM;
#pragma unroll
                for (uint32_t k = 0; k < CDIM; ++k) pix_out[k] += c_ptr[k] * vis;
                cur_idx = batch_start + t;
                T = next_T;
            }
        }

        if (inside) {
            render_alphas[pix_id] = 1.0f - T;
#pragma unroll
            for (uint32_t k = 0; k < CDIM; ++k)
                render_colors[pix_id * CDIM + k] =
                    backgrounds == nullptr ? pix_out[k]
                                           : (pix_out[k] + T * backgrounds[k]);
            last_ids[pix_id] = static_cast<int32_t>(cur_idx);
        }
        // Synchronize before pulling the next tile.
        block.sync();
    }
}

// ------------------------------------------------------------ host launchers

namespace coexec {

template <uint32_t CDIM>
void launch_chunk_3dgs(
    const uint32_t* tile_ids, uint32_t n_tiles, uint32_t num_chunks,
    uint32_t n_isects,
    const at::Tensor means2d, const at::Tensor conics,
    const at::Tensor colors, const at::Tensor opacities,
    uint32_t image_width, uint32_t image_height, uint32_t tile_size,
    uint32_t tile_width, uint32_t tile_height,
    const at::Tensor tile_offsets, const at::Tensor flatten_ids,
    float* partial, uint32_t* partial_idx, uint32_t* sat_flags,
    cudaStream_t stream,
    const uint32_t* policy
) {
    const uint32_t block_size = tile_size * tile_size;
    int64_t shmem = block_size * (sizeof(int32_t) + sizeof(vec3) + sizeof(vec3));
    shmem += sizeof(uint32_t);
    auto kern = coexec_chunk_3dgs_kernel<CDIM, float>;
    if (cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             shmem) != cudaSuccess)
        AT_ERROR("co-exec chunk: failed to set dynamic shared memory to ", shmem);

    dim3 grid = {n_tiles, num_chunks, 1};
    dim3 threads = {tile_size, tile_size, 1};
    kern<<<grid, threads, shmem, stream>>>(
        tile_ids, n_tiles, num_chunks, n_isects,
        reinterpret_cast<vec2 *>(means2d.data_ptr<float>()),
        reinterpret_cast<vec3 *>(conics.data_ptr<float>()),
        colors.data_ptr<float>(), opacities.data_ptr<float>(),
        image_width, image_height, tile_size, tile_width, tile_height,
        tile_offsets.data_ptr<int32_t>(), flatten_ids.data_ptr<int32_t>(),
        partial, partial_idx, sat_flags, policy);
}

template <uint32_t CDIM>
void launch_lpt_3dgs(
    const uint32_t* tile_ids, uint32_t n_tiles, uint32_t n_isects,
    const at::Tensor means2d, const at::Tensor conics,
    const at::Tensor colors, const at::Tensor opacities,
    const at::optional<at::Tensor> backgrounds,
    uint32_t image_width, uint32_t image_height, uint32_t tile_size,
    uint32_t tile_width, uint32_t tile_height,
    const at::Tensor tile_offsets, const at::Tensor flatten_ids,
    at::Tensor renders, at::Tensor alphas, at::Tensor last_ids,
    cudaStream_t stream,
    uint32_t* queue_preset
) {
    const uint32_t block_size = tile_size * tile_size;
    const int64_t shmem =
        block_size * (sizeof(int32_t) + sizeof(vec3) + sizeof(vec3))
        + sizeof(uint32_t);
    auto kern = coexec_lpt_3dgs_kernel<CDIM, float>;
    if (cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             shmem) != cudaSuccess)
        AT_ERROR("co-exec LPT: failed to set dynamic shared memory to ", shmem);

    uint32_t* queue = queue_preset != nullptr ? queue_preset : lpt_queue_word(stream);
    dim3 grid = {lpt_grid_3dgs(), 1, 1};
    dim3 threads = {tile_size, tile_size, 1};
    kern<<<grid, threads, shmem, stream>>>(
        tile_ids, n_tiles, n_isects,
        reinterpret_cast<vec2 *>(means2d.data_ptr<float>()),
        reinterpret_cast<vec3 *>(conics.data_ptr<float>()),
        colors.data_ptr<float>(), opacities.data_ptr<float>(),
        backgrounds.has_value() ? backgrounds.value().data_ptr<float>() : nullptr,
        image_width, image_height, tile_size, tile_width, tile_height,
        tile_offsets.data_ptr<int32_t>(), flatten_ids.data_ptr<int32_t>(),
        renders.data_ptr<float>(), alphas.data_ptr<float>(),
        last_ids.data_ptr<int32_t>(), queue);
}

uint32_t lpt_grid_3dgs() {
    return (uint32_t)lpt_grid_size();
}

template void launch_chunk_3dgs<3>(
    const uint32_t*, uint32_t, uint32_t, uint32_t,
    const at::Tensor, const at::Tensor, const at::Tensor, const at::Tensor,
    uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
    const at::Tensor, const at::Tensor,
    float*, uint32_t*, uint32_t*, cudaStream_t, const uint32_t*);
template void launch_chunk_3dgs<4>(
    const uint32_t*, uint32_t, uint32_t, uint32_t,
    const at::Tensor, const at::Tensor, const at::Tensor, const at::Tensor,
    uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
    const at::Tensor, const at::Tensor,
    float*, uint32_t*, uint32_t*, cudaStream_t, const uint32_t*);

template void launch_lpt_3dgs<3>(
    const uint32_t*, uint32_t, uint32_t,
    const at::Tensor, const at::Tensor, const at::Tensor, const at::Tensor,
    const at::optional<at::Tensor>,
    uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
    const at::Tensor, const at::Tensor,
    at::Tensor, at::Tensor, at::Tensor, cudaStream_t, uint32_t*);
template void launch_lpt_3dgs<4>(
    const uint32_t*, uint32_t, uint32_t,
    const at::Tensor, const at::Tensor, const at::Tensor, const at::Tensor,
    const at::optional<at::Tensor>,
    uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
    const at::Tensor, const at::Tensor,
    at::Tensor, at::Tensor, at::Tensor, cudaStream_t, uint32_t*);

} // namespace coexec
} // namespace gsplat
