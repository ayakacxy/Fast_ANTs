# Performance measurements

[English](performance.md) · [简体中文](../zh-CN/performance.md) · [Documentation](index.md)

All benchmarks register IXI012-HH-1211 to IXI002-Guys-0828 (256×256×150 T1 MRI) using the [`brain-syn` preset](#registration-parameters). Speedups compare matching precision on the same machine: FP32 against ANTs `--float 1`, and FP64 against ANTs `--float 0`.

Wall-clock times cover the complete process: startup, imports, input loading, rigid/affine/SyN registration, GPU synchronization and downloads, output writing, and Fast ANTs' built-in quality checks (official ANTs uses its default writer without that extra step). Registration quality is evaluated separately from saved transforms with a common CPU FP64 sampler; see [Testing and quality assessment](validation.md).

Each backend runs serially in a fresh process. On Linux (32 threads), each Fast ANTs backend runs one untimed warmup pass to populate JIT caches, followed by two measured runs whose median is reported; on Windows and macOS v0.4.0 CLI runs, each engine is measured once with warm compilation caches (with 20–25 s inter-backend cooldown on macOS). Official ANTs baselines are precompiled C++ binaries recorded on the same three machines. Full per-run timings, software versions, and system metadata are recorded in the linked JSON files.

## Windows CUDA and CPU, 16 threads

Fast ANTs v0.4.0 on Windows 10/11 with Intel Core i5-14400F (10 cores / 16 logical CPUs), 32 GB RAM, and RTX 4060 Ti (8188 MiB VRAM). Numba and ITK use 16 threads (BLAS/OMP set to 1). CUDA runtime 13.2, CuPy 14.2.0, native Windows ANTs 2.6.5 baseline.

| Backend | Complete process / s | Speedup vs ANTs | vs v0.3.0 |
| --- | ---: | ---: | ---: |
| CUDA FP32 | **6.10** | **86.0×** | -18.0% (from 7.43 s) |
| CPU FP32 | **63.39** | **8.27×** | -16.9% (from 76.29 s) |
| CPU FP64 | **67.76** | **7.92×** | -27.8% (from 93.88 s) |
| ANTs FP32 (baseline) | 524.23 | — | — |
| ANTs FP64 (baseline) | 536.38 | — | — |

In-process warm API timings (`bench_windows.py`, Python 3.11.14, NumPy 2.3.0, Numba 0.64.0, CuPy 14.2.0): at 16 threads, pure registration takes **3.379 s** on CUDA (`3.233 s` synchronized pipeline + `0.056 s` QA + `0.090 s` download), **58.402 s** on CPU FP32, and **69.514 s** on CPU FP64; at 10 threads, CPU FP32 takes **68.682 s** and CPU FP64 takes **66.966 s**. For comparison, a separate v0.3.0 CUDA cold-cache start took 27.26 s. Fast ANTs wrote outputs using Python gzip level 0 with one writer thread per file.

[v0.4.0 CLI data](../assets/benchmarks/v0.4.0-windows-cli-16t.json) · [v0.4.0 16t API data](../assets/benchmarks/v0.4.0-windows-bench-16t.json) · [v0.4.0 10t API data](../assets/benchmarks/v0.4.0-windows-bench-10t.json) · [v0.3.0 & ANTs baseline](../assets/benchmarks/windows-native-16t.json) · [Windows quality results](validation.md#native-windows-mri-results)

## Linux CUDA and CPU, 32 threads

Fast ANTs v0.4.0 on Linux x86-64 with dual Xeon Gold 6230 (40 physical cores / 80 logical CPUs) and RTX 2080 Ti (11 GiB VRAM). Standard comparison uses 32 threads (BLAS/OMP set to 1); CuPy 14.2.0, ANTs 2.6.5.dev1 baseline.

| Backend | Threads | Complete process / s | Speedup vs ANTs | vs v0.2.0 |
| --- | ---: | ---: | ---: | ---: |
| CUDA FP32 | 32 | **5.33** | **62.7×** | -35.3% (from 8.24 s) |
| CPU FP32 | 32 | **36.54** | **9.15×** | -29.4% (from 51.79 s) |
| CPU FP64 | 32 | **37.20** | **10.7×** | -56.5% (from 85.58 s) |
| CPU FP32 (pinned physical) | 40 (`0-39`) | **31.72** | **10.5×** | — |
| CPU FP64 (pinned physical) | 40 (`0-39`) | **29.72** | **13.3×** | — |
| ANTs FP32 (baseline) | 32 | 334.32 | — | — |
| ANTs FP64 (baseline) | 32 | 396.34 | — | — |

32-thread values are medians of two fresh-process runs after warmup; 40-core `taskset -c 0-39` values are single warm-cache runs showing full physical-core scaling. Fast ANTs wrote outputs with gzip level 0 via `pigz` (two workers per file).

[v0.4.0 Linux data](../assets/benchmarks/v0.4.0-linux-cli-32t.json) · [v0.2.0 & ANTs baseline](../assets/benchmarks/linux-native-32t.json) · [Linux quality results](validation.md#native-linux-mri-results)

## macOS Metal and CPU, 10 threads

Fast ANTs v0.4.0 on macOS 27.2.1 arm64 with Apple M5 (Mac17,3, 10 logical CPU cores). Registration uses 10 threads; MLX 0.32.4, ANTs 2.6.5 baseline.

| Backend | Complete process / s | Speedup vs ANTs | vs v0.1.0 |
| --- | ---: | ---: | ---: |
| Metal FP32 | **14.28** | **35.5×** | -6.9% (from 15.34 s) |
| CPU FP32 | **40.00** | **12.7×** | -6.0% (from 42.57 s) |
| CPU FP64 | **53.59** | **9.44×** | -11.3% (from 60.44 s) |
| ANTs FP32 (baseline) | 507.48 | — | — |
| ANTs FP64 (baseline) | 505.85 | — | — |

Measured with warm Numba and Metal compilation caches, pre-warmed OS input page caches, and 20–25 s inter-backend cooldown on passive-cooled Apple Silicon.

[v0.4.0 macOS data](../assets/benchmarks/v0.4.0-macos-cli-10t.json) · [v0.1.0 & ANTs baseline](../assets/benchmarks/v0.1.0-native.json) · [macOS quality results](validation.md#native-macos-mri-results)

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
