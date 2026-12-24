# Mitigating SM-Level Load Imbalance in 3D Gaussian Splatting on GPUs

[![arXiv](https://img.shields.io/badge/arXiv-2611.12319-b31b1b.svg)](https://arxiv.org/abs/2611.12319)

This repository implements load-balanced 3D Gaussian Splatting (3DGS) rendering on top of [gsplat](https://github.com/nerfstudio-project/gsplat) (v1.5.3).

In large-scale urban scenes, uneven tile workloads create long execution tails and leave most GPU SMs idle. We address this with two concurrent kernels: one splits the heaviest tiles across multiple CTAs, while a persistent kernel processes the remaining tiles in longest-processing-time-first (LPT) order.

Our implementation supports both 3DGS and 3DGUT without hardware modifications or retraining.

## Features

<p align="center">
  <img src="assets/coexec_schematic.png" width="700" alt="Heavy tiles are split into chunks while the remaining tiles run in LPT order on a concurrent stream">
</p>

- **LPT Scheduling:** Persistent CTAs pull tiles from a queue in longest-processing-time-first (LPT) order, so heavy tiles start first.
- **Selective Tile Partitioning:** Splits the heaviest tiles along depth into chunks and renders them on multiple CTAs, in a separate CUDA stream that runs concurrently with the LPT kernel.
- **Online Policy:** While rendering, picks how many tiles to split and into how many chunks from each frame's own tile workloads, or skips splitting when it would not help.
- **Rasterizer Compatibility:** Orthogonal to existing optimizations, so it can be applied on top of state-of-the-art rasterizers. This repository supports 3DGS and 3DGUT in gsplat.
- **Drop-In Integration:** Requires no changes to existing gsplat rendering scripts.

## Installation

> [!NOTE]
> Install [PyTorch](https://pytorch.org/get-started/locally/) with CUDA support before building the library.

```bash
git clone --recursive https://github.com/junharyu/lachesis.git
cd lachesis && pip install --no-build-isolation -e .
```

## Quick Start

Enable our method by setting the `GSPLAT_SCHED_POLICY` environment variable:

```bash
GSPLAT_SCHED_POLICY=coexec python your_render_script.py
```

Existing `gsplat.rasterization(...)` calls automatically use our implementation. When `GSPLAT_SCHED_POLICY` is unset, the original gsplat execution path is used.

No changes to the rendering pipeline or trained Gaussian models are required.

> [!NOTE]
> The current release supports rendering only, so leave `GSPLAT_SCHED_POLICY` unset when training.

## Execution Modes

The execution mode can be selected through `GSPLAT_SCHED_POLICY`.

| Mode | LPT | Chunking | Description |
|:---:|:---:|:---:|:---|
| unset | – | – | original gsplat |
| `coexec` | ✓ | outlier&nbsp;tiles | full method with the online policy |
| `lpt` | ✓ | – | LPT dispatch only |
| `chunk` | – | all&nbsp;tiles | every tile split into the same number of chunks |

For the `chunk` mode, the number of chunks per tile can be configured using `GSPLAT_NUM_CHUNKS`.

```bash
GSPLAT_SCHED_POLICY=chunk GSPLAT_NUM_CHUNKS=8 python your_render_script.py
```

## Performance

Rasterization speedup of this repository over original gsplat on representative imbalanced scenes, measured on NVIDIA GB10 (DGX Spark):

| Scene | Rasterizer | LPT-only | Ours |
|:---|:---:|:---:|:---:|
| nuScenes 005 | 3DGS | 1.06× | 1.77× |
| nuScenes 003 | 3DGS | 1.10× | 1.71× |
| PandaSet 001 | 3DGS | 1.10× | 1.39× |
| NuRec 28dcc0c4 (cross-left) | 3DGUT | 1.25× | 1.30× |
| NuRec 05e74bef (cross-left) | 3DGUT | 1.23× | 1.28× |
| NuRec 3a75ba12 (front-wide) | 3DGUT | 1.06× | 1.24× |

Gains are larger on more imbalanced scenes and on GPUs with more SMs. In the paper, our approach reaches 2.93× on average (up to 5.64× per frame) on a city-scale scene with Hierarchical 3DGS, and up to 2.13× on driving scenes with an RTX A6000.

## Code Structure

All implementation changes are contained in `gsplat/cuda/csrc/`. The original rasterization kernels remain unchanged and are used when our method is disabled.

| File | Status | Description |
|:---|:---:|:---|
| `Rasterization.cpp` | modified | calls the new kernels from the existing rasterization functions |
| `CoexecDispatch.cu` | new | mode selection, kernel launches, and stream synchronization |
| `CoexecCommon.cu` | new | tile sorting, work queue, online policy, and chunk reduction |
| `CoexecRaster3DGS.cu` | new | LPT and chunk kernels for 3DGS |
| `CoexecRaster3DGUT.cu` | new | LPT and chunk kernels for 3DGUT |
| `WorldRayFromPixel.cuh` | new | per-pixel camera rays for 3DGUT |
| `Coexec.h`, `Coexec.cuh` | new | interfaces and tuning constants |

## Citation

If you find this work useful in your research, please consider citing our paper:

```bibtex
@article{ryu2026lachesis,
  title   = {Mitigating SM-Level Load Imbalance in 3D Gaussian Splatting on GPUs},
  author  = {Ryu, Junha and Yoo, Hoi-Jun},
  journal = {arXiv preprint arXiv:2611.12319},
  year    = {2026}
}
```

## Acknowledgments

This implementation builds upon [gsplat](https://github.com/nerfstudio-project/gsplat). We thank the gsplat contributors for making their rasterization framework publicly available.
