// Device-side declarations for co-execution.
#ifndef GSPLAT_COEXEC_CUH
#define GSPLAT_COEXEC_CUH

#include <cuda.h>
#include <cuda_runtime.h>
#include "Coexec.h"

namespace gsplat {
namespace coexec {

// Number of persistent CTAs launched by the LPT kernels.
inline int lpt_grid_size() {
    int dev = 0, sms = 1;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    return sms * COEXEC_LPT_OCCUPANCY;
}

// Returns the LPT queue head (index of the next tile), zeroed on `stream`.
uint32_t* lpt_queue_word(cudaStream_t stream);

// Tile ids in raster order.
void identity_tile_ids(uint32_t n_tiles, uint32_t* out, cudaStream_t stream);

// Tile ids sorted by descending Gaussian count.
void sorted_tile_ids(
    uint32_t n_tiles,
    const int32_t* tile_offsets,
    uint32_t n_isects,
    uint32_t* out_sorted,
    cudaStream_t stream);

template <uint32_t CDIM>
void launch_reduce(
    const uint32_t* tile_ids, uint32_t n_tiles, uint32_t num_chunks,
    uint32_t tile_size, uint32_t tile_width,
    uint32_t image_width, uint32_t image_height,
    const float* partial, const uint32_t* partial_idx,
    const float* backgrounds,
    float* render_colors, float* render_alphas, int32_t* last_ids,
    cudaStream_t stream,
    // Policy state [gate, h, k, unused], or nullptr to use the arguments.
    const uint32_t* policy = nullptr);

// Selects (h, k) with the cost model in Coexec.h, writes them to `state`, and
// sets the LPT queue head to h.
void launch_policy_decide(
    const uint32_t* sorted_tile_ids, const int32_t* tile_offsets,
    uint32_t n_tiles, uint32_t n_isects, uint32_t K, uint32_t block_size,
    uint32_t h_max, uint32_t k_max, uint32_t hk_cap,
    float lam, float beta, float eps,
    uint32_t* state, uint32_t* queue, cudaStream_t stream);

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
    const uint32_t* policy = nullptr);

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
    // Initialized queue head, or nullptr to start from the first tile.
    uint32_t* queue_preset = nullptr);

// Number of persistent CTAs in the 3DGS LPT kernel.
uint32_t lpt_grid_3dgs();
// Number of persistent CTAs in the 3DGUT LPT kernel.
uint32_t lpt_grid_3dgut();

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
    const uint32_t* policy = nullptr);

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
    uint32_t* queue_preset = nullptr);

} // namespace coexec
} // namespace gsplat

// Layout of the partial results written by the chunk kernels:
//   plane 0          : transmittance T, negative if the chunk terminated early
//   planes 1 .. CDIM : color
// The last Gaussian index is stored in a separate uint32 buffer.
#define COEXEC_PLANE_T 0
#define COEXEC_PLANE_C 1
#define COEXEC_PLANES(CDIM) ((CDIM) + 1)

#endif // GSPLAT_COEXEC_CUH
