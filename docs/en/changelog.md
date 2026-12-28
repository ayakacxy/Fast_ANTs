# Changelog

[English](changelog.md) · [简体中文](../zh-CN/changelog.md)

## 0.6.0

Deep Numba CPU kernel optimizations across both `cpu_fp32` and `cpu_fp64` backends, nearly doubling full-pipeline CPU registration speed while preserving registration accuracy, deformation regularity, and cross-thread determinism.

### Benchmark highlights (macOS Apple M5, 10 threads, 256×256×150 MRI, `brain-syn` preset)

- **CPU FP32**: **22.08 s** (23.0× vs official ANTs FP32; -44.8% vs v0.4.0's 40.00 s), foreground NCC 0.6644, mean landmark error 1.436 mm, minimum Jacobian 0.1614, zero nonpositive voxels, inverse-consistency RMS 0.0237 mm.
- **CPU FP64**: **28.06 s** (18.0× vs official ANTs FP64; -47.6% vs v0.4.0's 53.59 s), foreground NCC 0.6644, mean landmark error 1.434 mm, minimum Jacobian 0.1618, zero nonpositive voxels, inverse-consistency RMS 0.0235 mm.
- **Metal FP32**: **10.53 s** (48.2× vs official ANTs FP32; unchanged GPU path re-verified on v0.6.0).

### CPU backend improvements (`cpu_fp32` and `cpu_fp64`)

- **Linear Mattes MI**: fused 3D row-strided coordinate stepping, branchless interior trilinear interpolation, and SIMD Parzen histogram/derivative accumulation (including new FP64 LLVM vector intrinsics in `parzen64.py`), with worker-private histogram buffers and fixed-order tree reductions.
- **SyN field inversion**: 16-byte-aligned packed-4 (`(*shape, 4)`) vector layout with 4-wide trilinear intrinsics for FP32 and packed-3 (`(*shape, 3)`) layout for FP64, zero-initial shortcuts, fused update-plus-next-residual passes, boundary peeling, and packed-output reuse across `syn_step` to eliminate intermediate repacking.
- **Field and image Gaussian smoothing**: two-pass fused X+Y and L1-staged Z-strip (`by=4`) field smoothing using 16-wide (`4×v4f32`) Kahan intrinsics on FP32 and 8-wide (`4×v2f64`) symmetric intrinsics on FP64; cache-blocked 3D recursive image smoothing in place of transpose-and-reshape passes.
- **Separable local CC and scaled composition**: vectorized separable Y/Z window merges with near-integer-snapped antisymmetric oblique gradient stencils and low-halo `(z, y)` strip partitioning; per-channel row-buffered `scaled_compose` to eliminate multi-plane cache contention; blocked/row-streamed image warping.

## 0.5.0

Reorganized the CUDA and Metal GPU backend codebase by separating all inline GPU kernel source strings from Python modules into standalone `.cuh` and `.metal` files under each backend submodule, improving readability, maintenance, and extensibility while preserving all v0.4.0 registration algorithms, CLI/API behavior, and performance.

### Codebase structure and packaging

- **Externalized GPU kernels**: moved 81 CUDA kernel files (`.cuh`) and 115 Metal kernel files (`.metal`) out of Python modules into eight `kernels/` subpackages under `backends/cuda/` and `backends/metal/` (core operators, `fields/`, `metrics/cc/`, and `metrics/mattes/`), and removed the legacy `fields/kernels.py` string-container modules.
- **Shared kernel loader**: added `fast_ants._kernels.load_kernel` backed by `importlib.resources` and `functools.lru_cache` to load packaged kernel sources on demand.
- **Packaging and documentation**: updated `pyproject.toml` (`package-data`), `MANIFEST.in`, [Architecture](architecture.md), and [Development guide](development.md) so wheels and source archives package and document all standalone `.metal`, `.cuh`, and `.cu` sources.

## 0.4.0

Performance optimizations across CPU FP32, CPU FP64, NVIDIA CUDA FP32, and Apple Metal FP32, delivering substantial end-to-end speedups while maintaining registration accuracy and deformation regularity.

### Benchmark highlights (256×256×150 MRI, `brain-syn` preset)

- **Windows (i5-14400F + RTX 4060 Ti, 16 threads)**: CUDA FP32 **6.10 s** (86.0× vs ANTs FP32; -18% vs v0.3.0), CPU FP32 **63.39 s** (8.27×; -17%), CPU FP64 **67.76 s** (7.92×; -28%).
- **Linux (dual Xeon Gold 6230 + RTX 2080 Ti, 32 threads)**: CUDA FP32 **5.33 s** (62.7× vs ANTs FP32; -35% vs v0.2.0), CPU FP32 **36.54 s** (9.15×; -29%), CPU FP64 **37.20 s** (10.7×; 2.30× faster than v0.2.0). At 40 physical cores, CPU FP32 and CPU FP64 reach **31.72 s** (10.5×) and **29.72 s** (13.3×).
- **macOS (Apple M5, 10 threads)**: Metal FP32 **10.79 s** (47.1× vs ANTs FP32; -29.7% vs v0.1.0), CPU FP32 **40.00 s** (12.7×; -6.0%), CPU FP64 **53.59 s** (9.44×; -11.3%).

### Backend improvements

- **CPU FP32 & FP64**: 2D `(z, y)` separable unmasked local CC with deterministic reduction order across thread counts; fused four-lane SIMD Parzen histogram and derivative updates for rigid and affine stages; single-division cubic B-spline weighting; `uint8` compressed fixed-bin storage and clamping-free interior indexing; selective zero-gradient background skipping; packed inverse steps, combined update scaling and composition, and thread-balanced work partitioning.
- **NVIDIA CUDA FP32**: Z-sliding shared-memory separable kernel for `radius=2` unmasked local CC with inline gradients; shared-memory Y-axis field filtering; batched device control transfers to remove intermediate SyN host synchronizations; concurrent multi-stream CUDA Graph capture for Mattes MI; and oblique-grid zero-gradient background skipping.
- **Apple Metal FP32**: Selective zero-gradient background skipping, packed per-level GPU constants, fused Mattes value/derivative passes, and streamlined displacement-field updates.

## 0.3.0

- Add native Windows CPU and CUDA measurements. On Windows 11 with i5-14400F, RTX 4060 Ti and 16 threads, complete 256×256×150 MRI registration takes 7.43 s with CUDA FP32, 76.29 s with CPU FP32 and 93.88 s with CPU FP64 (medians of two runs using existing compilation caches). See [Performance measurements](performance.md) and [Testing and quality assessment](validation.md).
- Add the `cuda13` extra for CUDA 13.x; `cuda` remains available for CUDA 12.x.
- Add `--cpu-threads` to set Numba CPU workers, retaining `--threads` as an alias and the recipe default.
- Support Windows process timing and peak working-set measurements. The CUDA benchmark tool can also measure CPU FP64 and ANTs FP64.

## 0.2.0

This version adds NVIDIA CUDA execution to the CPU and Apple Metal registration workflows introduced in v0.1.0.

### Added features

- CUDA FP32 rigid, affine, and standard greedy SyN registration through optional CuPy dependencies.
- `register_cuda` Python API and `fast_ants register --backend cuda --precision fp32`.
- Native FP64 final field quality checks on CUDA, including inverse consistency, finite checks and exact percentile summaries; fitting remains FP32.
- Default English CLI progress logs, interactive per-level `tqdm` bars on Metal and CUDA, and plain-text diagnostic logs in `console.log`.
- `--quiet` disables progress and verbose diagnostics; `--log-every` controls GPU iteration logging.
- Project-local CUDA conda environment named `ants`; CPU imports remain independent of CuPy and MLX.

### Implementation and performance

- Device-resident images and four-field SyN state, with shared geometry and host-side optimizer controls.
- CUDA Graph replay for Mattes evaluation, grouped fixed-bin histograms, value-only evaluation and bounded pinned control transfers.
- Paired CC updates and inverse-field scheduling, coalesced field filtering and reusable geometry buffers.
- Native FP64 output quality checks run on the device without downloading dense temporary arrays.
- Streaming NIfTI output with gzip level 0 by default and optional pigz; `FAST_ANTS_GZIP_LEVEL` selects compression level.
- Native 256×256×150 MRI registration on RTX 2080 Ti and dual Xeon Gold 6230 with 32 threads: CUDA FP32 8.24 s, CPU FP32 51.79 s and CPU FP64 85.58 s, using the median of two complete fresh processes with existing caches.
- Independent saved-output checks for all measured backends and official ANTs. See [Performance measurements](performance.md) and [Testing and quality assessment](validation.md); v0.1.0 Apple M5 results remain recorded separately.

## 0.1.0

Fast ANTs is licensed under GPL-3.0-only, with ANTs and ITK license texts and attribution included.

### Features

- Three-dimensional rigid, affine, and standard greedy SyN registration.
- CPU FP64, CPU FP32, and Apple Metal FP32 backends.
- Mattes mutual information, local normalized cross-correlation, multiresolution image pyramids, and transform application.
- `fast_ants register` command with the `brain-syn` preset and JSON configuration.
- NIfTI image and displacement-field I/O, affine transform I/O, and registration quality summaries.
- English progress logs and Python registration API.
- English and Simplified Chinese documentation, examples, and development tools.

### Performance

- Multithreaded Numba CPU kernels, fused sampling and metric evaluation, and reusable workspaces.
- Four-lane FP32 SIMD for dense sample mapping, Parzen histogram updates, derivative channels and unmasked local CC statistics.
- Shared interpolation indices, cached zero-background gradient support, sparse linear Jacobians and reusable CC merge coefficients.
- Device-resident Metal operations, streamed mutual-information derivatives, centred local statistics, and asynchronous submission of independent work.
- Parallel image I/O and chunked output processing.
