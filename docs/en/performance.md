# Performance measurements

[English](performance.md) · [简体中文](../zh-CN/performance.md) · [Documentation](index.md)

All benchmarks register IXI012-HH-1211 to IXI002-Guys-0828 (256×256×150 T1 MRI) using the [`brain-syn` preset](#registration-parameters). Speedups are computed at matching floating-point precision against official ANTs on the same host (FP32 vs `--float 1`, FP64 vs `--float 0`).

Reported times cover complete fresh-process execution from launch through image loading, rigid/affine/SyN registration, GPU synchronization and downloads, output writing, and built-in quality summaries. Linux 32-thread and macOS Metal timings report medians of two runs after warmup; Windows, Linux 40-core, and macOS CPU timings report single runs with warmed compilation caches. Saved-transform quality metrics are evaluated separately via a unified CPU FP64 sampler in [Testing and quality assessment](validation.md), and full per-run metadata is recorded in the linked JSON files.

## Windows CUDA and CPU, 16 threads

Fast ANTs v0.4.0 on Windows 10/11 with Intel Core i5-14400F (10 cores / 16 threads), 32 GB RAM, and RTX 4060 Ti (8188 MiB VRAM). Numba and ITK use 16 threads (BLAS/OMP set to 1); CUDA runtime 13.2, CuPy 14.2.0, and native Windows ANTs 2.6.5.

| Backend | Complete process / s | Speedup vs ANTs |
| --- | ---: | ---: |
| CUDA FP32 | **6.10** | **86.0×** |
| CPU FP32 | **63.39** | **8.27×** |
| CPU FP64 | **67.76** | **7.92×** |
| ANTs FP32 | 524.23 | — |
| ANTs FP64 | 536.38 | — |

In-process API registration timings (excluding process startup and NIfTI I/O) at 16 threads are **3.38 s** on CUDA (3.233 s pipeline + 0.056 s QA + 0.090 s download), **58.40 s** on CPU FP32, and **69.51 s** on CPU FP64; at 10 threads, CPU FP32 runs in **68.68 s** and CPU FP64 in **66.97 s**. Outputs use Python gzip level 0 with one writer thread per file.

[v0.4.0 CLI data](../assets/benchmarks/v0.4.0-windows-cli-16t.json) · [v0.4.0 16t API data](../assets/benchmarks/v0.4.0-windows-bench-16t.json) · [v0.4.0 10t API data](../assets/benchmarks/v0.4.0-windows-bench-10t.json) · [Windows ANTs baseline](../assets/benchmarks/windows-native-16t.json) · [Windows quality results](validation.md#native-windows-mri-results)

## Linux CUDA and CPU, 32 threads

Fast ANTs v0.4.0 on Linux x86-64 with dual Xeon Gold 6230 (40 physical cores / 80 logical CPUs) and RTX 2080 Ti (11 GiB VRAM). Standard comparisons run with 32 threads (BLAS/OMP set to 1); CuPy 14.2.0 and ANTs 2.6.5.dev1.

| Backend | Threads | Complete process / s | Speedup vs ANTs |
| --- | ---: | ---: | ---: |
| CUDA FP32 | 32 | **5.33** | **62.7×** |
| CPU FP32 | 32 | **36.54** | **9.15×** |
| CPU FP64 | 32 | **37.20** | **10.7×** |
| CPU FP32 (physical cores `0-39`) | 40 | **31.72** | **10.5×** |
| CPU FP64 (physical cores `0-39`) | 40 | **29.72** | **13.3×** |
| ANTs FP32 | 32 | 334.32 | — |
| ANTs FP64 | 32 | 396.34 | — |

The 40-core runs pin all physical Xeon cores without hyper-threading, demonstrating full-socket CPU scaling. Outputs use gzip level 0 via `pigz` with two writer threads per file.

[v0.4.0 Linux data](../assets/benchmarks/v0.4.0-linux-cli-32t.json) · [Linux ANTs baseline](../assets/benchmarks/linux-native-32t.json) · [Linux quality results](validation.md#native-linux-mri-results)

## macOS Metal and CPU, 10 threads

Fast ANTs v0.6.0 on macOS 27.3 arm64 with Apple M5 (Mac17,3, 10 CPU cores). Registration uses 10 threads; MLX 0.32.4 and ANTs 2.6.5.

| Backend | Complete process / s | Speedup vs ANTs |
| --- | ---: | ---: |
| Metal FP32 | **10.53** | **48.2×** |
| CPU FP32 | **22.08** | **23.0×** |
| CPU FP64 | **28.06** | **18.0×** |
| ANTs FP32 | 507.48 | — |
| ANTs FP64 | 505.85 | — |

Measured sequentially in fresh processes with warmed compilation and OS file caches (Metal FP32: median of two runs; CPU: single runs).

[v0.6.0 macOS data](../assets/benchmarks/v0.6.0-macos-cli-10t.json) · [v0.4.0 macOS data](../assets/benchmarks/v0.4.0-macos-cli-10t.json) · [macOS ANTs baseline](../assets/benchmarks/v0.1.0-native.json) · [macOS quality results](validation.md#native-macos-mri-results)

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
