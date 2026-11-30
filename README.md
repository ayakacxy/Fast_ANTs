<h1 align="center">Fast ANTs</h1>

<div align="center">

**An accelerated Python implementation of ANTs registration algorithms.**

[![Version: 0.3.0](https://img.shields.io/badge/Version-0.3.0-5D5FEF)](docs/en/changelog.md)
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
| Windows · RTX 4060 Ti + i5-14400F / 16 | CUDA FP32 | **7.43** | **70.54×** | 0.6644 | 1.435 |
| Windows · RTX 4060 Ti + i5-14400F / 16 | CPU FP32 | 76.29 | 6.87× | 0.6644 | 1.435 |
| Windows · RTX 4060 Ti + i5-14400F / 16 | CPU FP64 | 93.88 | 5.71× | 0.6644 | 1.434 |
| Windows · RTX 4060 Ti + i5-14400F / 16 | Official ANTs FP32 | 524.23 | — | 0.6644 | 1.435 |
| Windows · RTX 4060 Ti + i5-14400F / 16 | Official ANTs FP64 | 536.38 | — | 0.6639 | 1.434 |
| Linux · RTX 2080 Ti + dual Xeon / 32 | CUDA FP32 | **8.24** | **40.6×** | 0.6637 | 1.432 |
| Linux · RTX 2080 Ti + dual Xeon / 32 | CPU FP32 | 51.79 | 6.46× | 0.6644 | 1.431 |
| Linux · RTX 2080 Ti + dual Xeon / 32 | CPU FP64 | 85.58 | 4.63× | 0.6644 | 1.434 |
| Linux · RTX 2080 Ti + dual Xeon / 32 | Official ANTs FP32 | 334.32 | — | 0.6637 | 1.429 |
| Linux · RTX 2080 Ti + dual Xeon / 32 | Official ANTs FP64 | 396.34 | — | 0.6639 | 1.434 |
| macOS · Apple M5 / 10 | Metal FP32 | **15.34** | **33.1×** | 0.6626 | 1.430 |
| macOS · Apple M5 / 10 | CPU FP32 | 42.57 | 11.9× | 0.6645 | 1.438 |
| macOS · Apple M5 / 10 | CPU FP64 | 60.44 | 8.37× | 0.6644 | 1.434 |
| macOS · Apple M5 / 10 | Official ANTs FP32 | 507.48 | — | 0.6644 | 1.432 |
| macOS · Apple M5 / 10 | Official ANTs FP64 | 505.85 | — | 0.6644 | 1.434 |

- **Timing scope**: full process wall-clock time with warm compilation caches, including startup, image loading, registration, output writing, and Fast ANTs' built-in quality checks. Windows and Linux values are medians of two runs; macOS values are single runs. Each speedup compares matching precision on the same machine.
- **Quality evaluation**: saved transforms from every engine are reapplied through the same CPU FP64 sampler. Mean landmark error is the average post-registration distance across four manually marked corresponding points. Foreground normalized cross-correlation (NCC) is computed over fixed-image voxels $\Omega$ above the minimum intensity plus 5% of the intensity range:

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

Under the hood, CPU kernels combine multithreading, SIMD vectorization, fused metric evaluation, and reusable workspaces. The Metal backend keeps images and fields on the GPU, fuses sampling with histogram accumulation, and batches independent work to cut synchronization overhead. The CUDA backend uses custom CuPy kernels, CUDA Graph replay, device-resident state, and native FP64 final quality checks. See [Implementation optimizations](docs/en/optimizations.md) for details.

## 🧮 Algorithm

The [Registration algorithms](docs/en/algorithms.md) guide covers the mathematical formulation of rigid and affine transforms, Mattes MI, local CC, and greedy SyN, along with image gradients, multiresolution optimization, field composition, and iterative field inversion.

## 📦 Installation

The Python package, import module, and CLI command are all named `fast_ants` (requires Python 3.11+). Download a release wheel from [GitHub Releases](https://github.com/ayakacxy/Fast_ANTs/releases), or build and install from the repository root:

```bash
python -m pip wheel . --no-deps -w dist
python -m pip install ./dist/fast_ants-0.3.0-py3-none-any.whl
```

Install an optional extra to enable GPU acceleration:

```bash
# Apple Silicon macOS (Metal via MLX)
python -m pip install './dist/fast_ants-0.3.0-py3-none-any.whl[metal]'

# NVIDIA GPU with CUDA 12.x (CuPy)
python -m pip install './dist/fast_ants-0.3.0-py3-none-any.whl[cuda]'

# NVIDIA GPU with CUDA 13.x (CuPy)
python -m pip install './dist/fast_ants-0.3.0-py3-none-any.whl[cuda13]'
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
