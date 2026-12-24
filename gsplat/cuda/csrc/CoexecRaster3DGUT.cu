// Chunk and LPT kernels for the 3DGUT rasterizer. They follow the same structure as
// CoexecRaster3DGS.cu, with alpha computed from the ray-Gaussian intersection in
// world space.
#include <ATen/Dispatch.h>
#include <ATen/core/Tensor.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <cooperative_groups.h>

#include "Common.h"
#include "Rasterization.h"
#include "Cameras.cuh"
#include "Utils.cuh"
#include "WorldRayFromPixel.cuh"
#include "Coexec.cuh"

namespace gsplat {

namespace cg = cooperative_groups;

// Loads one Gaussian of the batch.
template <typename scalar_t>
inline __device__ void load_world_batch(
    const uint32_t tr,
    const int32_t isect_id,
    const uint32_t C,
    const uint32_t N,
    const vec3 *__restrict__ means,
    const vec4 *__restrict__ quats,
    const vec3 *__restrict__ scales,
    const scalar_t *__restrict__ opacities,
    int32_t *id_batch,
    vec4 *xyz_opacity_batch,
    mat3 *iscl_rot_batch
) {
    const int32_t isect_bid = isect_id / (C * N);
    const int32_t isect_gid = isect_id % N;
    id_batch[tr] = isect_id;
    const vec3 xyz = means[isect_bid * N + isect_gid];
    const float opac = opacities[isect_id];
    xyz_opacity_batch[tr] = {xyz.x, xyz.y, xyz.z, opac};

    const vec4 quat = quats[isect_bid * N + isect_gid];
    const vec3 scale = scales[isect_bid * N + isect_gid];
    mat3 R = quat_to_rotmat(quat);
    mat3 S = mat3(
        1.0f / scale[0], 0.f, 0.f,
        0.f, 1.0f / scale[1], 0.f,
        0.f, 0.f, 1.0f / scale[2]
    );
    iscl_rot_batch[tr] = S * glm::transpose(R);
}

inline __device__ bool world_alpha(
    const vec4 xyz_opac,
    const mat3 iscl_rot,
    const vec3 ray_o,
    const vec3 ray_d,
    float &alpha
) {
    const float opac = xyz_opac[3];
    const vec3 xyz = {xyz_opac[0], xyz_opac[1], xyz_opac[2]};
    const vec3 gro = iscl_rot * (ray_o - xyz);
    const vec3 grd = safe_normalize(iscl_rot * ray_d);
    const vec3 gcrod = glm::cross(grd, gro);
    const float grayDist = glm::dot(gcrod, gcrod);
    const float power = -0.5f * grayDist;
    alpha = min(0.999f, opac * __expf(power));
    return alpha >= (1.f / 255.f);
}

// ------------------------------------------------------------------- chunk

template <uint32_t CDIM, typename scalar_t>
__global__ void coexec_chunk_3dgut_kernel(
    const uint32_t* __restrict__ tile_ids,
    uint32_t n_tiles,
    uint32_t num_chunks,
    const uint32_t C,
    const uint32_t N,
    const uint32_t n_isects,
    const vec3 *__restrict__ means,
    const vec4 *__restrict__ quats,
    const vec3 *__restrict__ scales,
    const scalar_t *__restrict__ colors,
    const scalar_t *__restrict__ opacities,
    const uint32_t image_width,
    const uint32_t image_height,
    const uint32_t tile_size,
    const uint32_t tile_width,
    const uint32_t tile_height,
    const scalar_t *__restrict__ viewmats0,
    const scalar_t *__restrict__ viewmats1,
    const scalar_t *__restrict__ Ks,
    const CameraModelType camera_model_type,
    const ShutterType rs_type,
    const scalar_t *__restrict__ radial_coeffs,
    const scalar_t *__restrict__ tangential_coeffs,
    const scalar_t *__restrict__ thin_prism_coeffs,
    const FThetaCameraDistortionParameters ftheta_coeffs,
    const int32_t *__restrict__ tile_offsets,
    const int32_t *__restrict__ flatten_ids,
    float *__restrict__ partial,
    uint32_t *__restrict__ partial_idx,
    uint32_t *__restrict__ sat_flags,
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

    // Only a single image is supported, so the camera index is 0.
    const float px = (float)j + 0.5f;
    const float py = (float)i + 0.5f;
    WorldRay ray = world_ray_from_pixel<scalar_t>(
        px, py, 0, image_width, image_height, viewmats0, viewmats1, Ks,
        camera_model_type, rs_type, radial_coeffs, tangential_coeffs,
        thin_prism_coeffs, ftheta_coeffs);
    const vec3 ray_d = ray.ray_dir;
    const vec3 ray_o = ray.ray_org;

    extern __shared__ int s[];
    int32_t *id_batch = (int32_t *)s;
    vec4 *xyz_opacity_batch = reinterpret_cast<vec4 *>(&id_batch[block_size]);
    mat3 *iscl_rot_batch = reinterpret_cast<mat3 *>(&xyz_opacity_batch[block_size]);
    uint32_t *s_sat = reinterpret_cast<uint32_t *>(&iscl_rot_batch[block_size]);

    bool done = (!inside) || (!ray.valid_flag);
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
        if (sat_flags != nullptr && *s_sat < chunk_id) break;

        const uint32_t batch_start = chunk_start + block_size * b;
        const uint32_t idx = batch_start + tr;
        if (idx < chunk_end) {
            load_world_batch<scalar_t>(
                tr, flatten_ids[idx], C, N, means, quats, scales, opacities,
                id_batch, xyz_opacity_batch, iscl_rot_batch);
        }
        block.sync();

        const uint32_t batch_size = min(block_size, chunk_end - batch_start);
        for (uint32_t t = 0; (t < batch_size) && !done; ++t) {
            float alpha;
            if (!world_alpha(xyz_opacity_batch[t], iscl_rot_batch[t],
                             ray_o, ray_d, alpha))
                continue;

            const float next_T = T * (1.0f - alpha);
            if (next_T <= 1e-4f) {
                done = true;
                early_stop = true;
                break;
            }

            const int32_t isect_id = id_batch[t];
            const float vis = alpha * T;
            const float *c_ptr = colors + isect_id * CDIM;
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

    if (sat_flags != nullptr) {
        // Pixels with invalid rays count as terminated.
        const int n_sat = __syncthreads_count(early_stop || !inside || !ray.valid_flag);
        if (tr == 0 && n_sat == (int)block_size)
            atomicMin(&sat_flags[tile_idx], chunk_id);
    }
    #undef PSET
}

// --------------------------------------------------------------------- LPT

template <uint32_t CDIM, typename scalar_t>
__global__ void coexec_lpt_3dgut_kernel(
    const uint32_t* __restrict__ tile_ids,
    const uint32_t n_tiles,
    const uint32_t C,
    const uint32_t N,
    const uint32_t n_isects,
    const vec3 *__restrict__ means,
    const vec4 *__restrict__ quats,
    const vec3 *__restrict__ scales,
    const scalar_t *__restrict__ colors,
    const scalar_t *__restrict__ opacities,
    const scalar_t *__restrict__ backgrounds,
    const uint32_t image_width,
    const uint32_t image_height,
    const uint32_t tile_size,
    const uint32_t tile_width,
    const uint32_t tile_height,
    const scalar_t *__restrict__ viewmats0,
    const scalar_t *__restrict__ viewmats1,
    const scalar_t *__restrict__ Ks,
    const CameraModelType camera_model_type,
    const ShutterType rs_type,
    const scalar_t *__restrict__ radial_coeffs,
    const scalar_t *__restrict__ tangential_coeffs,
    const scalar_t *__restrict__ thin_prism_coeffs,
    const FThetaCameraDistortionParameters ftheta_coeffs,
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
    vec4 *xyz_opacity_batch = reinterpret_cast<vec4 *>(&id_batch[block_size]);
    mat3 *iscl_rot_batch = reinterpret_cast<mat3 *>(&xyz_opacity_batch[block_size]);
    uint32_t *s_tile = reinterpret_cast<uint32_t *>(&iscl_rot_batch[block_size]);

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

        WorldRay ray = world_ray_from_pixel<scalar_t>(
            px, py, 0, image_width, image_height, viewmats0, viewmats1, Ks,
            camera_model_type, rs_type, radial_coeffs, tangential_coeffs,
            thin_prism_coeffs, ftheta_coeffs);
        const vec3 ray_d = ray.ray_dir;
        const vec3 ray_o = ray.ray_org;
        bool done = (!inside) || (!ray.valid_flag);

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
                load_world_batch<scalar_t>(
                    tr, flatten_ids[idx], C, N, means, quats, scales, opacities,
                    id_batch, xyz_opacity_batch, iscl_rot_batch);
            }
            block.sync();

            const uint32_t batch_size = min(block_size, range_end - batch_start);
            for (uint32_t t = 0; (t < batch_size) && !done; ++t) {
                float alpha;
                if (!world_alpha(xyz_opacity_batch[t], iscl_rot_batch[t],
                                 ray_o, ray_d, alpha))
                    continue;

                const float next_T = T * (1.0f - alpha);
                if (next_T <= 1e-4f) { done = true; break; }

                const int32_t isect_id = id_batch[t];
                const float vis = alpha * T;
                const float *c_ptr = colors + isect_id * CDIM;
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
        block.sync();
    }
}

// ------------------------------------------------------------ host launchers

namespace coexec {

// Shared memory for one batch of Gaussians and the termination flag.
static inline int64_t shmem_3dgut(uint32_t block_size, bool with_sat) {
    int64_t n = (int64_t)block_size *
                (sizeof(int32_t) + sizeof(vec4) + sizeof(mat3));
    if (with_sat) n += sizeof(uint32_t);
    return n;
}

template <uint32_t CDIM>
void launch_chunk_3dgut(
    const uint32_t* tile_ids, uint32_t n_tiles, uint32_t num_chunks,
    uint32_t C, uint32_t N, uint32_t n_isects,
    const at::Tensor means, const at::Tensor quats, const at::Tensor scales,
    const at::Tensor colors, const at::Tensor opacities,
    uint32_t image_width, uint32_t image_height, uint32_t tile_size,
    uint32_t tile_width, uint32_t tile_height,
    const at::Tensor viewmats0, const at::optional<at::Tensor> viewmats1,
    const at::Tensor Ks, const CameraModelType camera_model,
    const ShutterType rs_type,
    const at::optional<at::Tensor> radial_coeffs,
    const at::optional<at::Tensor> tangential_coeffs,
    const at::optional<at::Tensor> thin_prism_coeffs,
    const FThetaCameraDistortionParameters ftheta_coeffs,
    const at::Tensor tile_offsets, const at::Tensor flatten_ids,
    float* partial, uint32_t* partial_idx, uint32_t* sat_flags,
    cudaStream_t stream,
    const uint32_t* policy
) {
    const uint32_t block_size = tile_size * tile_size;
    const int64_t shmem = shmem_3dgut(block_size, true);
    auto kern = coexec_chunk_3dgut_kernel<CDIM, float>;
    if (cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             shmem) != cudaSuccess)
        AT_ERROR("co-exec chunk (3dgut): shared memory ", shmem, " refused");

    dim3 grid = {n_tiles, num_chunks, 1};
    dim3 threads = {tile_size, tile_size, 1};
    kern<<<grid, threads, shmem, stream>>>(
        tile_ids, n_tiles, num_chunks, C, N, n_isects,
        reinterpret_cast<vec3 *>(means.data_ptr<float>()),
        reinterpret_cast<vec4 *>(quats.data_ptr<float>()),
        reinterpret_cast<vec3 *>(scales.data_ptr<float>()),
        colors.data_ptr<float>(), opacities.data_ptr<float>(),
        image_width, image_height, tile_size, tile_width, tile_height,
        viewmats0.data_ptr<float>(),
        viewmats1.has_value() ? viewmats1.value().data_ptr<float>() : nullptr,
        Ks.data_ptr<float>(), camera_model, rs_type,
        radial_coeffs.has_value() ? radial_coeffs.value().data_ptr<float>() : nullptr,
        tangential_coeffs.has_value() ? tangential_coeffs.value().data_ptr<float>() : nullptr,
        thin_prism_coeffs.has_value() ? thin_prism_coeffs.value().data_ptr<float>() : nullptr,
        ftheta_coeffs,
        tile_offsets.data_ptr<int32_t>(), flatten_ids.data_ptr<int32_t>(),
        partial, partial_idx, sat_flags, policy);
}

template <uint32_t CDIM>
void launch_lpt_3dgut(
    const uint32_t* tile_ids, uint32_t n_tiles,
    uint32_t C, uint32_t N, uint32_t n_isects,
    const at::Tensor means, const at::Tensor quats, const at::Tensor scales,
    const at::Tensor colors, const at::Tensor opacities,
    const at::optional<at::Tensor> backgrounds,
    uint32_t image_width, uint32_t image_height, uint32_t tile_size,
    uint32_t tile_width, uint32_t tile_height,
    const at::Tensor viewmats0, const at::optional<at::Tensor> viewmats1,
    const at::Tensor Ks, const CameraModelType camera_model,
    const ShutterType rs_type,
    const at::optional<at::Tensor> radial_coeffs,
    const at::optional<at::Tensor> tangential_coeffs,
    const at::optional<at::Tensor> thin_prism_coeffs,
    const FThetaCameraDistortionParameters ftheta_coeffs,
    const at::Tensor tile_offsets, const at::Tensor flatten_ids,
    at::Tensor renders, at::Tensor alphas, at::Tensor last_ids,
    cudaStream_t stream,
    uint32_t* queue_preset
) {
    const uint32_t block_size = tile_size * tile_size;
    const int64_t shmem = shmem_3dgut(block_size, true);
    auto kern = coexec_lpt_3dgut_kernel<CDIM, float>;
    if (cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             shmem) != cudaSuccess)
        AT_ERROR("co-exec LPT (3dgut): shared memory ", shmem, " refused");

    uint32_t* queue = queue_preset != nullptr ? queue_preset : lpt_queue_word(stream);
    dim3 grid = {lpt_grid_3dgut(), 1, 1};
    dim3 threads = {tile_size, tile_size, 1};
    kern<<<grid, threads, shmem, stream>>>(
        tile_ids, n_tiles, C, N, n_isects,
        reinterpret_cast<vec3 *>(means.data_ptr<float>()),
        reinterpret_cast<vec4 *>(quats.data_ptr<float>()),
        reinterpret_cast<vec3 *>(scales.data_ptr<float>()),
        colors.data_ptr<float>(), opacities.data_ptr<float>(),
        backgrounds.has_value() ? backgrounds.value().data_ptr<float>() : nullptr,
        image_width, image_height, tile_size, tile_width, tile_height,
        viewmats0.data_ptr<float>(),
        viewmats1.has_value() ? viewmats1.value().data_ptr<float>() : nullptr,
        Ks.data_ptr<float>(), camera_model, rs_type,
        radial_coeffs.has_value() ? radial_coeffs.value().data_ptr<float>() : nullptr,
        tangential_coeffs.has_value() ? tangential_coeffs.value().data_ptr<float>() : nullptr,
        thin_prism_coeffs.has_value() ? thin_prism_coeffs.value().data_ptr<float>() : nullptr,
        ftheta_coeffs,
        tile_offsets.data_ptr<int32_t>(), flatten_ids.data_ptr<int32_t>(),
        renders.data_ptr<float>(), alphas.data_ptr<float>(),
        last_ids.data_ptr<int32_t>(), queue);
}

// Number of persistent CTAs in the 3DGUT LPT kernel.
uint32_t lpt_grid_3dgut() {
    return (uint32_t)lpt_grid_size();
}

template void launch_chunk_3dgut<3>(
    const uint32_t*, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
    const at::Tensor, const at::Tensor, const at::Tensor, const at::Tensor,
    const at::Tensor, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
    const at::Tensor, const at::optional<at::Tensor>, const at::Tensor,
    const CameraModelType, const ShutterType,
    const at::optional<at::Tensor>, const at::optional<at::Tensor>,
    const at::optional<at::Tensor>, const FThetaCameraDistortionParameters,
    const at::Tensor, const at::Tensor,
    float*, uint32_t*, uint32_t*, cudaStream_t, const uint32_t*);
template void launch_chunk_3dgut<4>(
    const uint32_t*, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
    const at::Tensor, const at::Tensor, const at::Tensor, const at::Tensor,
    const at::Tensor, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
    const at::Tensor, const at::optional<at::Tensor>, const at::Tensor,
    const CameraModelType, const ShutterType,
    const at::optional<at::Tensor>, const at::optional<at::Tensor>,
    const at::optional<at::Tensor>, const FThetaCameraDistortionParameters,
    const at::Tensor, const at::Tensor,
    float*, uint32_t*, uint32_t*, cudaStream_t, const uint32_t*);

template void launch_lpt_3dgut<3>(
    const uint32_t*, uint32_t, uint32_t, uint32_t, uint32_t,
    const at::Tensor, const at::Tensor, const at::Tensor, const at::Tensor,
    const at::Tensor, const at::optional<at::Tensor>,
    uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
    const at::Tensor, const at::optional<at::Tensor>, const at::Tensor,
    const CameraModelType, const ShutterType,
    const at::optional<at::Tensor>, const at::optional<at::Tensor>,
    const at::optional<at::Tensor>, const FThetaCameraDistortionParameters,
    const at::Tensor, const at::Tensor,
    at::Tensor, at::Tensor, at::Tensor, cudaStream_t, uint32_t*);
template void launch_lpt_3dgut<4>(
    const uint32_t*, uint32_t, uint32_t, uint32_t, uint32_t,
    const at::Tensor, const at::Tensor, const at::Tensor, const at::Tensor,
    const at::Tensor, const at::optional<at::Tensor>,
    uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
    const at::Tensor, const at::optional<at::Tensor>, const at::Tensor,
    const CameraModelType, const ShutterType,
    const at::optional<at::Tensor>, const at::optional<at::Tensor>,
    const at::optional<at::Tensor>, const FThetaCameraDistortionParameters,
    const at::Tensor, const at::Tensor,
    at::Tensor, at::Tensor, at::Tensor, cudaStream_t, uint32_t*);

} // namespace coexec
} // namespace gsplat
