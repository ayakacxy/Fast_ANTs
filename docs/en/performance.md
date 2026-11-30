# Performance measurements

[English](performance.md) · [简体中文](../zh-CN/performance.md) · [Documentation](index.md)

All benchmarks register IXI012-HH-1211 to IXI002-Guys-0828 (256×256×150 T1 MRI) using the [`brain-syn` preset](#registration-parameters). Speedups compare matching precision on the same machine: FP32 against ANTs `--float 1`, and FP64 against ANTs `--float 0`.

Wall-clock times cover the complete process: startup, imports, input loading, rigid/affine/SyN registration, GPU synchronization and downloads, output writing, and Fast ANTs' built-in quality checks (official ANTs uses its default writer without that extra step). Registration quality is evaluated separately from saved transforms with a common CPU FP64 sampler; see [Testing and quality assessment](validation.md).

Each backend runs serially in a fresh process. On Windows and Linux, each Fast ANTs backend runs one untimed warmup pass to populate JIT caches, followed by two measured runs in opposite orders; tables report the median. Official ANTs is precompiled C++ and runs directly. On macOS, each backend is measured once with existing compilation caches. Full per-run timings, software versions, and system metadata are recorded in the linked JSON files.

## Windows CUDA and CPU, 16 threads

Fast ANTs v0.3.0 on Windows 11 with Intel Core i5-14400F (10 cores / 16 logical CPUs), 32 GB RAM, and RTX 4060 Ti (8 GB VRAM). Numba and ITK use 16 threads (BLAS/OMP set to 1). CUDA runtime 13.2, CuPy 14.2.0, native Windows ANTs 2.6.5.

| Backend | Complete process / s | Speedup |
| --- | ---: | ---: |
| CUDA FP32 | 7.43 | 70.54× |
| CPU FP32 | 76.29 | 6.87× |
| CPU FP64 | 93.88 | 5.71× |
| ANTs FP32 | 524.23 | — |
| ANTs FP64 | 536.38 | — |

A separate single CUDA run starting with empty CuPy, CUDA driver, and Numba compilation caches took **27.26 s**. Fast ANTs wrote outputs using Python gzip level 0 with one writer thread per file.

[Windows benchmark data](../assets/benchmarks/windows-native-16t.json) · [Windows quality results](validation.md#native-windows-mri-results)

## Linux CUDA and CPU, 32 threads

Fast ANTs v0.2.0 on Linux x86-64 with dual Xeon Gold 6230 (40 cores / 80 logical CPUs) and RTX 2080 Ti (11 GiB VRAM). Registration uses 32 threads (BLAS/OMP set to 1). CuPy 14.2.0, ANTs 2.6.5.dev1.

| Backend | Complete process / s | Speedup |
| --- | ---: | ---: |
| CUDA FP32 | 8.24 | 40.6× |
| CPU FP32 | 51.79 | 6.46× |
| CPU FP64 | 85.58 | 4.63× |
| ANTs FP32 | 334.32 | — |
| ANTs FP64 | 396.34 | — |

Inputs are pre-read before each run to warm the OS file cache. Fast ANTs wrote outputs with gzip level 0 via `pigz` (two workers per file). Background CPU utilization sampled before and after runs ranged from 0.30% to 2.52%.

[Linux benchmark data](../assets/benchmarks/linux-native-32t.json) · [Linux quality results](validation.md#native-linux-mri-results)

## macOS Metal and CPU, 10 threads

Fast ANTs v0.1.0 on macOS 27.0.1 arm64 with Apple M5 (Mac17,3, 10 logical CPU cores). Registration uses 10 threads. MLX 0.32.4, ANTs 2.6.5.

| Backend | Complete process / s | Speedup |
| --- | ---: | ---: |
| Metal FP32 | 15.34 | 33.1× |
| CPU FP32 | 42.57 | 11.9× |
| CPU FP64 | 60.44 | 8.37× |
| ANTs FP32 | 507.48 | — |
| ANTs FP64 | 505.85 | — |

SIMD kernels were precompiled via small operator calls. One Numba cache miss occurred during the CPU FP32 run (40 hits, 1 miss) and is included in the reported time.

[macOS benchmark data](../assets/benchmarks/v0.1.0-native.json) · [macOS quality results](validation.md#native-macos-mri-results)

## Registration parameters

| Stage | Metric | Maximum iterations | Shrink factors | Image smoothing / vox |
| --- | --- | --- | --- | --- |
| Rigid | Mattes MI, 32 bins | 1000×500×250×100 | 8×4×2×1 | 3×2×1×0 |
| Affine | Mattes MI, 32 bins | 1000×500×250×100 | 8×4×2×1 | 3×2×1×0 |
| SyN | Local CC, radius 2 | 100×70×50×20 | 8×4×2×1 | 3×2×1×0 |

Dense sampling with seed 20261022; SyN step 0.2, update-field variance 3, total-field variance 0; convergence threshold 1e-6 over a 10-iteration window; winsorization and histogram matching disabled.

## Reproduce

Prepare the public IXI inputs as described in [Validation tools](../../validation/README.md). To run a single CPU FP32 measurement from the repository root:

```bash
python -B validation/benchmarks/measure_fp32_pipeline.py \
  --source src --config src/fast_ants/presets/brain-syn.json \
  --case ixi002_to_ixi012 --resolution native --threads 10 \
  --engine cpu --warmups 0 --repeats 1 \
  --output validation/reports/native-cpu-fp32
```

Use `--engine metal` on Apple Silicon macOS with a fresh output directory. First-use kernel compilation is included if caches are empty. The [validation tools](../../validation/README.md) also support CPU FP64, official ANTs, repeated runs, and profiling.

### Windows reproduction

After [Windows installation](installation.md#windows-powershell), run from the repository root (point `--ants-registration` to your `antsRegistration.exe` and use fresh output directories):

```powershell
.\.venv\Scripts\python.exe -B -m validation.reference_tools.fetch_public_data
.\.venv\Scripts\python.exe -B -m validation.benchmarks.measure_cuda_native `
  --source src --data validation/data/public `
  --ants-registration .\setup\windows\reference\ants-2.6.5\bin\antsRegistration.exe `
  --threads 16 --repeats 2 --include-fp64 --skip-official-warmup `
  --timeout 3600 --output validation/reports/windows-native-16t
.\.venv\Scripts\python.exe -B -m validation.benchmarks.measure_cuda_native `
  --assess-report validation/reports/windows-native-16t/report.json `
  --threads 16 --output validation/reports/windows-native-16t-quality
```

This script records cold-start and warm-cache timings separately and saves all outputs for the final transform quality assessment.
