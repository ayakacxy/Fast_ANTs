# Changelog

[English](changelog.md) · [简体中文](../zh-CN/changelog.md)

## 0.4.0

Comprehensive kernel optimization release across CPU FP32, CPU FP64, NVIDIA CUDA FP32, and Apple Metal FP32 without relaxing numerical contracts or stability guards.

### Performance across platforms (256×256×150 MRI, `brain-syn` preset)

- **Windows 10/11 (i5-14400F + RTX 4060 Ti, 16 threads)**: CUDA FP32 **6.10 s** (**86.0×** vs official ANTs FP32, down from 7.43 s in v0.3.0), CPU FP32 **63.39 s** (**8.27×**, down from 76.29 s), CPU FP64 **67.76 s** (**7.92×**, down from 93.88 s).
- **Linux (dual Xeon Gold 6230 + RTX 2080 Ti, 32 threads)**: CUDA FP32 **5.33 s** (**62.7×** vs ANTs FP32, down from 8.24 s in v0.2.0), CPU FP32 **36.54 s** (**9.15×**, down from 51.79 s), CPU FP64 **37.20 s** (**10.7×**, down from 85.58 s, **2.30×** faster than v0.2.0). With 40 physical cores pinned (`taskset -c 0-39 --cpu-threads 40`), CPU FP32 reaches **31.72 s** (**10.5×**) and CPU FP64 reaches **29.72 s** (**13.3×**).
- **macOS (Apple M5, 10 threads)**: Metal FP32 **14.28 s** (**35.5×** vs ANTs FP32, down from 15.34 s in v0.1.0), CPU FP32 **40.00 s** (**12.7×**, down from 42.57 s), CPU FP64 **53.59 s** (**9.44×**, down from 60.44 s).

### Backend optimizations

- **CPU FP32 and FP64**:
  - 2D `(z_slab, y_strip)` separable unmasked local CC (`cc_separable.py` for FP32, `cc_pair.py` for FP64) with thread-deterministic row-order reduction, hoisted plane statistics, 4-way row Kahan sums in FP32, and clamping-free interior shift indexing.
  - Fused 4-slot SIMD Parzen derivative kernels (`derivative_add_slots4_p12` for Affine and `derivative_add_slots4_p6` for Rigid) plus single-division B-spline evaluation (`parzen_add4` and `parzen_value_add4`), dual-gate zero-support skipping (`zero_frac >= 0.20` and eroded `support_frac >= 0.10`), `uint8` fixed-bin fast path, clamping-free interior interpolation, fast floor indexing, `error_model='numpy'`, and thread-divisible chunk targets (`40`–`256`).
  - Packed non-normalized inverse steps preserving exact `r * factor * epsilon` rounding, combined scale-and-compose field updates, worker-grouped Gaussian sections, and cached preprocessing preparation.
- **NVIDIA CUDA FP32**:
  - Z-sliding shared-memory separable `radius=2` unmasked CC kernel (`_cc_pair_separable_r2`) with inline axial and oblique gradient evaluation.
  - Shared-memory Y-axis tile filtering kernel (`convolve_field_y_tile`).
  - Batched 8-uint32 device control packet (`syn_scale_pair`) eliminating intermediate SyN host syncs, paired with FP64 `scale_factor_device`, exact `scaled_compose_device`, and `inverse_step_device_nonorm`.
  - Concurrent child-stream CUDA Graph capture for Mattes MI, oblique `zero_support32` masking with dual gain gate, cached grid metadata, thread-local `zero_hits`, shared-memory transform matrices, and unrolled parameter loops.
- **Apple Metal FP32**:
  - Zero-gradient background support gating (`background.py`), fused Mattes value/derivative kernels, packed per-level constants, and optimized displacement-field operators.
- **Tests**: Added regression and determinism suites `tests/cpu_fp32/test_cc_separable32.py`, `tests/cpu_fp32/test_cpu_fast_ops32.py`, `tests/cpu_fp64/test_fast_fp64_ops.py`, `tests/cuda/test_cuda_fast_ops32.py`, and `tests/metal/test_metal_mattes_fast32.py`.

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
