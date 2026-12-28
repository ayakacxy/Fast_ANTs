<h1 align="center">Fast ANTs</h1>

<div align="center">

**An accelerated Python implementation of ANTs registration algorithms.**

[![Version: 0.6.0](https://img.shields.io/badge/Version-0.6.0-5D5FEF)](docs/en/changelog.md)
[![License: GPL-3.0-only](https://img.shields.io/badge/License-GPL--3.0--only-blue)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![CPU: Numba](https://img.shields.io/badge/CPU-Numba-00A3E0)](docs/en/optimizations.md)
[![GPU: Metal](https://img.shields.io/badge/GPU-Metal-333333?logo=apple&logoColor=white)](docs/en/installation.md)
[![Precision: FP64 / FP32](https://img.shields.io/badge/Precision-FP64%20%2F%20FP32-6D4AFF)](docs/en/architecture.md)
[![GPU: CUDA](https://img.shields.io/badge/GPU-CUDA_FP32-76B900?logo=nvidia&logoColor=white)](docs/en/installation.md#cuda-environment)

[English](README.md) · [简体中文](README.zh-CN.md) · [Documentation](docs/en/index.md) · [Registration algorithms](docs/en/algorithms.md) · [Implementation optimizations](docs/en/optimizations.md) · [Performance measurements](docs/en/performance.md)

🧠 **Rigid / affine / SyN** · ⚙️ **Multithreaded CPU** · ⚡ **Metal / CUDA** · 🐍 **Python API & CLI**

</div>

Fast ANTs implements the ANTs/ITK rigid → affine → greedy SyN registration workflow in Python, accelerating image sampling, similarity metrics, filtering, and displacement-field operations with multithreaded Numba CPU kernels, custom Metal kernels (MLX), and optional CUDA kernels (CuPy), while reading and writing ANTs-compatible transforms.

## ⚡ Performance

End-to-end registration of the same 256×256×150 T1 MRI pair (`brain-syn` preset):

| OS · Hardware / threads | Backend | Time / s | Speedup | Foreground NCC | Mean landmark error / mm |
| --- | --- | ---: | ---: | ---: | ---: |
| Windows · RTX 4060 Ti + i5-14400F / 16 | CUDA FP32 | **6.10** | **86.0×** | — | — |
| Windows · RTX 4060 Ti + i5-14400F / 16 | CPU FP32 | 63.39 | 8.27× | — | — |
| Windows · RTX 4060 Ti + i5-14400F / 16 | CPU FP64 | 67.76 | 7.92× | — | — |
| Windows · RTX 4060 Ti + i5-14400F / 16 | Official ANTs FP32 | 524.23 | — | 0.6644 | 1.435 |
| Windows · RTX 4060 Ti + i5-14400F / 16 | Official ANTs FP64 | 536.38 | — | 0.6639 | 1.434 |
| Linux · RTX 2080 Ti + dual Xeon / 32 | CUDA FP32 | **5.33** | **62.7×** | 0.6644 | 1.434 |
| Linux · RTX 2080 Ti + dual Xeon / 32 | CPU FP32 | 36.54 | 9.15× | 0.6630 | 1.419 |
| Linux · RTX 2080 Ti + dual Xeon / 32 | CPU FP64 | 37.20 | 10.7× | 0.6644 | 1.434 |
| Linux · RTX 2080 Ti + dual Xeon / 32 | Official ANTs FP32 | 334.32 | — | 0.6637 | 1.429 |
| Linux · RTX 2080 Ti + dual Xeon / 32 | Official ANTs FP64 | 396.34 | — | 0.6639 | 1.434 |
| macOS · Apple M5 / 10 | Metal FP32 | **10.53** | **48.2×** | 0.6629 | 1.425 |
| macOS · Apple M5 / 10 | CPU FP32 | **22.08** | **23.0×** | 0.6644 | 1.436 |
| macOS · Apple M5 / 10 | CPU FP64 | **28.06** | **18.0×** | 0.6644 | 1.434 |
| macOS · Apple M5 / 10 | Official ANTs FP32 | 507.48 | — | 0.6644 | 1.432 |
| macOS · Apple M5 / 10 | Official ANTs FP64 | 505.85 | — | 0.6644 | 1.434 |

- **Timing scope**: full fresh-process wall-clock time measured with warmed compilation caches, covering startup, image loading, registration, GPU synchronization and downloads, output writing, and built-in quality checks. macOS rows reflect v0.6.0 measurements; Windows and Linux rows retain v0.4.0 measurements. Linux and macOS Metal times are medians of two runs; Windows and macOS CPU times are single runs. With all 40 physical Xeon cores on Linux (`--cpu-threads 40`, v0.4.0), CPU FP32 finishes in **31.72 s** (10.5×) and CPU FP64 finishes in **29.72 s** (13.3×). Speedups compare matching precision against the official ANTs baseline on the same machine.
- **Quality evaluation**: saved transforms from Linux, macOS, and the official ANTs baselines are reapplied through a unified CPU FP64 sampler. Windows runs confirm strictly positive forward and inverse Jacobians (`min ≥ 0.161`, zero nonpositive voxels), whole-volume NCC of 0.9176–0.9178, and CUDA inverse-consistency RMS of 0.0231 mm; see [Testing and quality assessment](docs/en/validation.md#native-windows-mri-results) for per-run details and saved-transform reference metrics. Mean landmark error averages post-registration distances across four manually placed corresponding landmarks, and foreground normalized cross-correlation (NCC) is evaluated over fixed-image voxels $\Omega$ above the minimum intensity plus 5% of the intensity range:

```math
\mathrm{NCC}_{\Omega} =
\frac{\sum_{i\in\Omega}(F_i-\bar{F})(W_i-\bar{W})}
{\sqrt{\sum_{i\in\Omega}(F_i-\bar{F})^2}\,
 \sqrt{\sum_{i\in\Omega}(W_i-\bar{W})^2}}.
```

Here $F$ is the fixed image, $W$ is the warped moving image on the fixed grid, and $\bar{F}$, $\bar{W}$ are their means over $\Omega$. NCC lies in $[-1, 1]$, where values closer to 1 indicate stronger positive intensity correlation.

[Performance measurements](docs/en/performance.md) · [Testing and quality assessment](docs/en/validation.md)

## 📚 Contents

- [Performance](#-performance)
- [Features](#-features)
- [Algorithm](#-algorithm)
- [Installation](#-installation)
- [Quick start](#-quick-start)
- [Python API](#-python-api)
- [Documentation](#-documentation)
- [License and acknowledgements](#-license-and-acknowledgements)

## 🧠 Features

- **Standard registration pipeline**: rigid → affine → greedy SyN with multiresolution image pyramids.
- **Similarity metrics**: Mattes mutual information for linear stages and local normalized cross-correlation (CC) for SyN.
- **Multiple backends**: CPU FP64, CPU FP32, Apple Metal FP32, and NVIDIA CUDA FP32.
- **ANTs compatibility**: reads and writes ANTs-compatible affine matrices and displacement fields.
- **Ergonomics**: CLI and Python API, progress bars and English diagnostic logs, and automatic output quality checks.

Under the hood, CPU kernels combine multithreading, 4-wide SIMD vectorization, fused sampling-to-histogram paths, and separable neighbourhood reductions with reusable workspaces. The Metal backend keeps images and fields on the GPU, shares samples across parameter channels, and batches independent work to reduce synchronization. The CUDA backend compiles custom CuPy kernels, replays Mattes MI via CUDA Graphs, executes separable local CC in sliding shared memory, and computes final displacement-field regularity checks in native FP64 on the device. See [Implementation optimizations](docs/en/optimizations.md) for details.

## 🧮 Algorithm

The [Registration algorithms](docs/en/algorithms.md) guide covers the mathematical formulation of rigid and affine transforms, Mattes MI, local CC, and greedy SyN, along with image gradients, multiresolution optimization, field composition, and iterative field inversion.

## 📦 Installation

The Python package, import module, and CLI command are all named `fast_ants` (requires Python 3.11+). Download a release wheel from [GitHub Releases](https://github.com/ayakacxy/Fast_ANTs/releases), or build and install from the repository root:

```bash
python -m pip wheel . --no-deps -w dist
python -m pip install ./dist/fast_ants-0.6.0-py3-none-any.whl
```

Install an optional extra to enable GPU acceleration:

```bash
# Apple Silicon macOS (Metal via MLX)
python -m pip install './dist/fast_ants-0.6.0-py3-none-any.whl[metal]'

# NVIDIA GPU with CUDA 12.x (CuPy)
python -m pip install './dist/fast_ants-0.6.0-py3-none-any.whl[cuda]'

# NVIDIA GPU with CUDA 13.x (CuPy)
python -m pip install './dist/fast_ants-0.6.0-py3-none-any.whl[cuda13]'
```

Install the single CuPy variant matching your CUDA runtime. CPU execution requires only NumPy, NiBabel, and Numba, without any GPU libraries. See [Installation](docs/en/installation.md) for Windows PowerShell commands, editable source installs, and conda environments.

## 🚀 Quick start

The commands below work in both Bash and PowerShell (on Windows `.venv` installs, use `.\.venv\Scripts\fast_ants.exe`):

```bash
# CPU (FP64)
fast_ants register fixed.nii.gz moving.nii.gz --output registration-cpu --backend cpu --precision fp64 --preset brain-syn --cpu-threads 10

# NVIDIA GPU (CUDA FP32)
fast_ants register fixed.nii.gz moving.nii.gz --output registration-cuda --backend cuda --precision fp32 --preset brain-syn --cpu-threads 32

# Apple Silicon GPU (Metal FP32)
fast_ants register fixed.nii.gz moving.nii.gz --output registration-metal --backend metal --precision fp32 --preset brain-syn --cpu-threads 10
```

- `--output` must point to a new directory.
- `--cpu-threads` sets the Numba CPU worker count (default: 10 for `brain-syn`; `--threads` is an alias). It also governs CPU-side helper work on GPU backends, while GPU parallelism is managed automatically.
- By default, inputs use ITK/ANTs-compatible scanner geometry (`itk_scanner`) and intensity scaling (`itk`). Add `--geometry-policy nifti --scaling-policy nifti` for standard NiBabel behavior.
- Progress output is enabled by default, with per-level `tqdm` bars for Metal and CUDA in interactive terminals and plain-text diagnostics in `console.log`. Pass `--quiet` to disable progress logging.

The output directory contains the affine transform, forward and inverse displacement fields, warped image, iteration history, quality summaries, and `console.log`. See [Usage](docs/en/usage.md) and [Inputs and outputs](docs/en/inputs-outputs.md).

## 🐍 Python API

```python
from fast_ants import load_images, register

fixed, moving = load_images(
    ("fixed.nii.gz", "moving.nii.gz"),
    geometry_policy="itk_scanner",
    scaling_policy="itk",
)
result = register(fixed, moving, output_directory="registration-api")
warped = result.warped
```

Choose `register` (CPU FP64), `register32` (CPU FP32), `register_metal` (Metal FP32), or `register_cuda` (CUDA FP32). The Python API defaults to a two-level pyramid; see [examples/register_api.py](examples/register_api.py) to run the full four-level `brain-syn` schedule from Python.

## 📖 Documentation

- [Registration configuration](configs/README.md): preset parameters and custom JSON files.
- [Registration algorithms](docs/en/algorithms.md): transforms, similarity metrics, and SyN updates.
- [Implementation optimizations](docs/en/optimizations.md): CPU parallelism, operator fusion, memory reuse, and GPU scheduling.
- [Architecture](docs/en/architecture.md): module layout and backend implementations.
- [Testing and quality assessment](docs/en/validation.md): numerical tests and MRI quality metrics.
- [Development guide](docs/en/development.md) and [Contributing](.github/CONTRIBUTING.md).
- [Roadmap](docs/en/roadmap.md): supported features and planned work.

## 📄 License and acknowledgements

Fast ANTs is licensed under the [GNU General Public License v3.0 only](LICENSE) (`GPL-3.0-only`).

The implementation follows registration methods from ANTs and ITK. Their Apache-2.0 license texts are retained in [LICENSE-ANTs](licenses/LICENSE-ANTs) and [LICENSE-ITK](licenses/LICENSE-ITK), with copyright notices and source references in [Third-party notices](licenses/NOTICE.md).
