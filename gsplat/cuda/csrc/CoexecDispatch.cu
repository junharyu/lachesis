// Launches the co-execution kernels: sorts the tiles, selects (h, k), runs the
// chunk and LPT kernels on two streams, and synchronizes them.
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAStream.h>

#include "Common.h"
#include "Coexec.cuh"

namespace gsplat {
namespace coexec {

namespace {

// Stream and events used by the chunk kernel, created once.
struct Streams {
    cudaStream_t chunk = nullptr;
    cudaEvent_t sort_done = nullptr;    // tile order ready (caller's stream)
    cudaEvent_t chunk_ready = nullptr;  // side stream reached the chunk kernel
    cudaEvent_t chunk_done = nullptr;   // chunk + reduce finished
    Streams() {
        cudaStreamCreateWithFlags(&chunk, cudaStreamNonBlocking);
        cudaEventCreateWithFlags(&sort_done, cudaEventDisableTiming);
        cudaEventCreateWithFlags(&chunk_ready, cudaEventDisableTiming);
        cudaEventCreateWithFlags(&chunk_done, cudaEventDisableTiming);
    }
};
Streams& streams() { static Streams s; return s; }

// Buffers reused across frames.
struct Scratch {
    uint32_t* tile_ids = nullptr;    uint32_t tile_cap = 0;
    float* partial = nullptr;        size_t partial_cap = 0;
    uint32_t* partial_idx = nullptr; size_t idx_cap = 0;
    uint32_t* sat = nullptr;         uint32_t sat_cap = 0;
    uint32_t* state = nullptr;       // policy state [gate, h, k, unused]

    template <typename T>
    static T* grow(T*& p, size_t& cap, size_t n) {
        if (n > cap) {
            if (p) c10::cuda::CUDACachingAllocator::raw_delete(p);
            p = reinterpret_cast<T*>(
                c10::cuda::CUDACachingAllocator::raw_alloc(n * sizeof(T)));
            cap = n;
        }
        return p;
    }
    uint32_t* tiles(uint32_t n) {
        size_t cap = tile_cap; grow(tile_ids, cap, n); tile_cap = (uint32_t)cap;
        return tile_ids;
    }
    float* partials(size_t n) { return grow(partial, partial_cap, n); }
    uint32_t* indices(size_t n) { return grow(partial_idx, idx_cap, n); }
    uint32_t* sat_flags(uint32_t n) {
        size_t cap = sat_cap; grow(sat, cap, n); sat_cap = (uint32_t)cap;
        return sat;
    }
    uint32_t* policy_state() {
        if (state == nullptr)
            state = reinterpret_cast<uint32_t*>(
                c10::cuda::CUDACachingAllocator::raw_alloc(4 * sizeof(uint32_t)));
        return state;
    }
};
Scratch& scratch() { static Scratch s; return s; }

} // namespace

// Shared by 3DGS and 3DGUT. `chunk` and `lpt` launch the kernels, and `lpt_grid`
// is the number of persistent CTAs.
template <uint32_t CDIM, typename ChunkFn, typename LptFn>
static void run_coexec(
    Mode mode,
    uint32_t n_tiles, uint32_t n_isects, uint32_t tile_size, uint32_t tile_width,
    uint32_t image_width, uint32_t image_height,
    const at::Tensor& tile_offsets, const at::optional<at::Tensor>& backgrounds,
    at::Tensor& renders, at::Tensor& alphas, at::Tensor& last_ids,
    uint32_t lpt_grid, ChunkFn chunk, LptFn lpt
) {
    auto& st = streams();
    auto& sc = scratch();
    cudaStream_t main_stream = at::cuda::getCurrentCUDAStream();
    const uint32_t block_size = tile_size * tile_size;
    uint32_t* tile_ids = sc.tiles(n_tiles);
    const float* bg =
        backgrounds.has_value() ? backgrounds.value().data_ptr<float>() : nullptr;

    // Chunking only.
    if (mode == Mode::ChunkOnly) {
        const uint32_t k = chunk_k();
        const size_t units = (size_t)n_tiles * k * block_size;
        identity_tile_ids(n_tiles, tile_ids, main_stream);
        float* partial = sc.partials(units * COEXEC_PLANES(CDIM));
        uint32_t* partial_idx = sc.indices(units);
        uint32_t* sat = sc.sat_flags(n_tiles);
        cudaMemsetAsync(sat, 0xFF, (size_t)n_tiles * sizeof(uint32_t), main_stream);
        chunk(tile_ids, n_tiles, k, partial, partial_idx, sat, main_stream,
              (const uint32_t*)nullptr);
        launch_reduce<CDIM>(
            tile_ids, n_tiles, k, tile_size, tile_width,
            image_width, image_height, partial, partial_idx, bg,
            renders.data_ptr<float>(), alphas.data_ptr<float>(),
            last_ids.data_ptr<int32_t>(), main_stream);
        return;
    }

    // Sort tiles by descending Gaussian count.
    sorted_tile_ids(n_tiles, tile_offsets.data_ptr<int32_t>(), n_isects,
                    tile_ids, main_stream);

    // LPT only.
    if (mode == Mode::LptOnly) {
        lpt(tile_ids, n_tiles, (uint32_t*)nullptr);
        return;
    }

    // Select (h, k) and start the LPT queue at tile h.
    const uint32_t h_max = std::min((uint32_t)COEXEC_HMAX, n_tiles);
    const uint32_t k_max = COEXEC_KMAX;
    size_t units = (size_t)h_max * k_max;
    if (COEXEC_HK_CAP > 0) units = std::min(units, (size_t)COEXEC_HK_CAP);
    units *= block_size;

    uint32_t* state = sc.policy_state();
    uint32_t* queue = lpt_queue_word(main_stream);
    launch_policy_decide(
        tile_ids, tile_offsets.data_ptr<int32_t>(), n_tiles, n_isects,
        lpt_grid, block_size, h_max, k_max, COEXEC_HK_CAP,
        COEXEC_LAMBDA, COEXEC_BETA, COEXEC_EPS,
        state, queue, main_stream);
    cudaEventRecord(st.sort_done, main_stream);
    cudaStreamWaitEvent(st.chunk, st.sort_done, 0);

    float* partial = sc.partials(units * COEXEC_PLANES(CDIM));
    uint32_t* partial_idx = sc.indices(units);
    // No chunk has terminated yet.
    uint32_t* sat = sc.sat_flags(h_max);
    cudaMemsetAsync(sat, 0xFF, (size_t)h_max * sizeof(uint32_t), st.chunk);
    // Launch the chunk kernel before the LPT kernel.
    cudaEventRecord(st.chunk_ready, st.chunk);
    cudaStreamWaitEvent(main_stream, st.chunk_ready, 0);

    chunk(tile_ids, h_max, k_max, partial, partial_idx, sat, st.chunk,
          (const uint32_t*)state);
    launch_reduce<CDIM>(
        tile_ids, h_max, k_max, tile_size, tile_width,
        image_width, image_height, partial, partial_idx, bg,
        renders.data_ptr<float>(), alphas.data_ptr<float>(),
        last_ids.data_ptr<int32_t>(), st.chunk, state);
    cudaEventRecord(st.chunk_done, st.chunk);

    lpt(tile_ids, n_tiles, queue);
    cudaStreamWaitEvent(main_stream, st.chunk_done, 0);
}

template <uint32_t CDIM>
static bool coexec_3dgs_impl(
    const at::Tensor means2d,
    const at::Tensor conics,
    const at::Tensor colors,
    const at::Tensor opacities,
    const at::optional<at::Tensor> backgrounds,
    const at::optional<at::Tensor> masks,
    uint32_t image_width,
    uint32_t image_height,
    uint32_t tile_size,
    const at::Tensor tile_offsets,
    const at::Tensor flatten_ids,
    at::Tensor renders,
    at::Tensor alphas,
    at::Tensor last_ids
) {
    const Mode mode_ = mode();
    if (mode_ == Mode::Off) return false;
    // Tile masks are not supported.
    if (masks.has_value()) return false;

    const uint32_t tile_height = tile_offsets.size(-2);
    const uint32_t tile_width = tile_offsets.size(-1);
    const uint32_t n_tiles = tile_height * tile_width;
    // Batched images are not supported.
    if ((uint32_t)tile_offsets.numel() != n_tiles) return false;
    if (n_tiles == 0) return false;
    const uint32_t n_isects = flatten_ids.size(0);

    auto chunk = [&](const uint32_t* ids, uint32_t h, uint32_t k, float* partial,
                     uint32_t* partial_idx, uint32_t* sat, cudaStream_t s,
                     const uint32_t* policy) {
        launch_chunk_3dgs<CDIM>(
            ids, h, k, n_isects, means2d, conics, colors, opacities,
            image_width, image_height, tile_size, tile_width, tile_height,
            tile_offsets, flatten_ids, partial, partial_idx, sat, s, policy);
    };
    auto lpt = [&](const uint32_t* ids, uint32_t n, uint32_t* queue) {
        launch_lpt_3dgs<CDIM>(
            ids, n, n_isects, means2d, conics, colors, opacities, backgrounds,
            image_width, image_height, tile_size, tile_width, tile_height,
            tile_offsets, flatten_ids, renders, alphas, last_ids,
            at::cuda::getCurrentCUDAStream(), queue);
    };
    run_coexec<CDIM>(mode_, n_tiles, n_isects, tile_size, tile_width, image_width,
                     image_height, tile_offsets, backgrounds, renders, alphas,
                     last_ids, lpt_grid_3dgs(), chunk, lpt);
    return true;
}

template <uint32_t CDIM>
static bool coexec_3dgut_impl(
    const at::Tensor means,
    const at::Tensor quats,
    const at::Tensor scales,
    const at::Tensor colors,
    const at::Tensor opacities,
    const at::optional<at::Tensor> backgrounds,
    const at::optional<at::Tensor> masks,
    uint32_t image_width,
    uint32_t image_height,
    uint32_t tile_size,
    const at::Tensor viewmats0,
    const at::optional<at::Tensor> viewmats1,
    const at::Tensor Ks,
    const CameraModelType camera_model,
    const ShutterType rs_type,
    const at::optional<at::Tensor> radial_coeffs,
    const at::optional<at::Tensor> tangential_coeffs,
    const at::optional<at::Tensor> thin_prism_coeffs,
    const FThetaCameraDistortionParameters ftheta_coeffs,
    const at::Tensor tile_offsets,
    const at::Tensor flatten_ids,
    at::Tensor renders,
    at::Tensor alphas,
    at::Tensor last_ids
) {
    const Mode mode_ = mode();
    if (mode_ == Mode::Off) return false;
    if (masks.has_value()) return false;

    const uint32_t tile_height = tile_offsets.size(-2);
    const uint32_t tile_width = tile_offsets.size(-1);
    const uint32_t n_tiles = tile_height * tile_width;
    if ((uint32_t)tile_offsets.numel() != n_tiles) return false;
    if (n_tiles == 0) return false;

    // Only a single image is supported.
    const uint32_t N = means.size(-2);
    const uint32_t C = viewmats0.size(-3);
    if (C != 1) return false;
    if (means.numel() != (int64_t)N * 3) return false;  // B == 1
    const uint32_t n_isects = flatten_ids.size(0);

    auto chunk = [&](const uint32_t* ids, uint32_t h, uint32_t k, float* partial,
                     uint32_t* partial_idx, uint32_t* sat, cudaStream_t s,
                     const uint32_t* policy) {
        launch_chunk_3dgut<CDIM>(
            ids, h, k, C, N, n_isects, means, quats, scales, colors, opacities,
            image_width, image_height, tile_size, tile_width, tile_height,
            viewmats0, viewmats1, Ks, camera_model, rs_type,
            radial_coeffs, tangential_coeffs, thin_prism_coeffs, ftheta_coeffs,
            tile_offsets, flatten_ids, partial, partial_idx, sat, s, policy);
    };
    auto lpt = [&](const uint32_t* ids, uint32_t n, uint32_t* queue) {
        launch_lpt_3dgut<CDIM>(
            ids, n, C, N, n_isects, means, quats, scales, colors, opacities,
            backgrounds, image_width, image_height, tile_size, tile_width,
            tile_height, viewmats0, viewmats1, Ks, camera_model, rs_type,
            radial_coeffs, tangential_coeffs, thin_prism_coeffs, ftheta_coeffs,
            tile_offsets, flatten_ids, renders, alphas, last_ids,
            at::cuda::getCurrentCUDAStream(), queue);
    };
    run_coexec<CDIM>(mode_, n_tiles, n_isects, tile_size, tile_width, image_width,
                     image_height, tile_offsets, backgrounds, renders, alphas,
                     last_ids, lpt_grid_3dgut(), chunk, lpt);
    return true;
}

bool try_coexec_3dgs(
    const at::Tensor means2d, const at::Tensor conics, const at::Tensor colors,
    const at::Tensor opacities, const at::optional<at::Tensor> backgrounds,
    const at::optional<at::Tensor> masks, uint32_t image_width,
    uint32_t image_height, uint32_t tile_size, const at::Tensor tile_offsets,
    const at::Tensor flatten_ids, at::Tensor renders, at::Tensor alphas,
    at::Tensor last_ids)
{
    switch (colors.size(-1)) {
    case 3: return coexec_3dgs_impl<3>(means2d, conics, colors, opacities,
                backgrounds, masks, image_width, image_height, tile_size,
                tile_offsets, flatten_ids, renders, alphas, last_ids);
    case 4: return coexec_3dgs_impl<4>(means2d, conics, colors, opacities,
                backgrounds, masks, image_width, image_height, tile_size,
                tile_offsets, flatten_ids, renders, alphas, last_ids);
    default: return false;
    }
}

bool try_coexec_3dgut(
    const at::Tensor means, const at::Tensor quats, const at::Tensor scales,
    const at::Tensor colors, const at::Tensor opacities,
    const at::optional<at::Tensor> backgrounds,
    const at::optional<at::Tensor> masks, uint32_t image_width,
    uint32_t image_height, uint32_t tile_size, const at::Tensor viewmats0,
    const at::optional<at::Tensor> viewmats1, const at::Tensor Ks,
    const CameraModelType camera_model, const ShutterType rs_type,
    const at::optional<at::Tensor> radial_coeffs,
    const at::optional<at::Tensor> tangential_coeffs,
    const at::optional<at::Tensor> thin_prism_coeffs,
    const FThetaCameraDistortionParameters ftheta_coeffs,
    const at::Tensor tile_offsets, const at::Tensor flatten_ids,
    at::Tensor renders, at::Tensor alphas, at::Tensor last_ids)
{
    switch (colors.size(-1)) {
    case 3: return coexec_3dgut_impl<3>(means, quats, scales, colors, opacities,
                backgrounds, masks, image_width, image_height, tile_size,
                viewmats0, viewmats1, Ks, camera_model, rs_type, radial_coeffs,
                tangential_coeffs, thin_prism_coeffs, ftheta_coeffs,
                tile_offsets, flatten_ids, renders, alphas, last_ids);
    case 4: return coexec_3dgut_impl<4>(means, quats, scales, colors, opacities,
                backgrounds, masks, image_width, image_height, tile_size,
                viewmats0, viewmats1, Ks, camera_model, rs_type, radial_coeffs,
                tangential_coeffs, thin_prism_coeffs, ftheta_coeffs,
                tile_offsets, flatten_ids, renders, alphas, last_ids);
    default: return false;
    }
}

} // namespace coexec
} // namespace gsplat
