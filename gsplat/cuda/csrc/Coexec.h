// Interface of the co-execution rasterizer.
//
//   * LPT dispatch: persistent CTAs pull tiles from a queue in descending order
//     of Gaussian count.
//   * Selective chunking: the h heaviest tiles are split into k chunks along
//     depth on a separate stream and merged in depth order.
//   * Per-frame policy: (h, k) is selected on the device from the tile workloads.
//
// Usage (environment variables, read per call):
//
//   (unset)                     original gsplat rasterizer
//   GSPLAT_SCHED_POLICY=coexec  LPT dispatch + selective chunking
//   GSPLAT_SCHED_POLICY=lpt     LPT dispatch only
//   GSPLAT_SCHED_POLICY=chunk   every tile split into up to GSPLAT_NUM_CHUNKS
//                               chunks (default 4)
//
// Rendering only: leave GSPLAT_SCHED_POLICY unset when training.
//
// The original kernel is used when:
//   * GSPLAT_SCHED_POLICY is unset or not one of the values above
//   * the number of channels is not 3 or 4
//   * more than one image is rendered per call
//   * a tile mask is given
#ifndef GSPLAT_COEXEC_H
#define GSPLAT_COEXEC_H

#include <ATen/core/Tensor.h>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include "Common.h"
#include "Cameras.h"

#ifndef COEXEC_NUM_CHUNKS
#define COEXEC_NUM_CHUNKS 4
#endif
// Policy cost model:
//   T_hat(h, k) = max((N_total + lambda*h*k) / K, ell) + beta*ell,
//   ell(h, k)   = max(N_1 / k, N_{h+1}),
// where N_1 >= N_2 >= ... are the tile Gaussian counts, N_total is their sum,
// and K is the number of persistent CTAs.
#ifndef COEXEC_LAMBDA
#define COEXEC_LAMBDA 1000.0f
#endif
#ifndef COEXEC_BETA
#define COEXEC_BETA 0.2f
#endif
#ifndef COEXEC_EPS
#define COEXEC_EPS 0.1f
#endif
#ifndef COEXEC_HMAX
#define COEXEC_HMAX 128u
#endif
#ifndef COEXEC_KMAX
#define COEXEC_KMAX 16u
#endif
#ifndef COEXEC_HK_CAP
#define COEXEC_HK_CAP 1024u
#endif
#ifndef COEXEC_LPT_OCCUPANCY
#define COEXEC_LPT_OCCUPANCY 6
#endif

namespace gsplat {
namespace coexec {

inline uint32_t env_u32(const char* name, uint32_t fallback,
                        uint32_t lo, uint32_t hi) {
    const char* v = std::getenv(name);
    if (!v || !*v) return fallback;
    char* end = nullptr;
    unsigned long parsed = std::strtoul(v, &end, 10);
    if (end == v) return fallback;
    return parsed < lo ? lo : (parsed > hi ? hi : (uint32_t)parsed);
}

enum class Mode { Off, Coexec, LptOnly, ChunkOnly };

inline Mode mode() {
    const char* v = std::getenv("GSPLAT_SCHED_POLICY");
    if (v == nullptr) return Mode::Off;
    if (std::strcmp(v, "coexec") == 0) return Mode::Coexec;
    if (std::strcmp(v, "lpt") == 0) return Mode::LptOnly;
    if (std::strcmp(v, "chunk") == 0) return Mode::ChunkOnly;
    return Mode::Off;
}

inline uint32_t chunk_k() {
    return env_u32("GSPLAT_NUM_CHUNKS", COEXEC_NUM_CHUNKS, 1u, COEXEC_KMAX);
}


// Returns false if the input is not supported or the feature is disabled.
bool try_coexec_3dgs(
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
    at::Tensor last_ids);

// 3DGUT counterpart of try_coexec_3dgs.
bool try_coexec_3dgut(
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
    at::Tensor last_ids);

} // namespace coexec
} // namespace gsplat

#endif // GSPLAT_COEXEC_H
