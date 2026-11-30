# Installation

[English](installation.md) · [简体中文](../zh-CN/installation.md) · [Documentation](index.md)

## Requirements

- **Python**: 3.11 or later.
- **CPU**: NumPy, NiBabel, and Numba.
- **Metal (optional)**: Apple Silicon macOS with MLX.
- **CUDA (optional)**: NVIDIA GPU, compatible driver, CUDA 12.x or 13.x libraries, and CuPy.

The distribution, import module, and CLI command are all named `fast_ants`. Official ANTs is only needed if you want to run the benchmark comparison scripts in `validation/`.

## Install a wheel

Download a prebuilt wheel from [GitHub Releases](https://github.com/ayakacxy/Fast_ANTs/releases), or build the v0.3.0 wheel from the repository root.

Select an optional extra to enable GPU execution:

| Extra | Backend | Dependency |
| --- | --- | --- |
| `metal` | Apple Metal FP32 | MLX |
| `cuda` | NVIDIA CUDA FP32 (CUDA 12.x) | `cupy-cuda12x>=14,<15` |
| `cuda13` | NVIDIA CUDA FP32 (CUDA 13.x) | `cupy-cuda13x>=14,<15` |

CPU supports both FP64 and FP32. Metal and CUDA run registration in FP32, with CUDA performing final displacement-field quality checks in FP64. Install the single CuPy variant matching your CUDA runtime.

### Windows PowerShell

Create a virtual environment, build and install the wheel, and run a CPU registration:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip wheel . --no-deps -w dist
.\.venv\Scripts\python.exe -m pip install './dist/fast_ants-0.3.0-py3-none-any.whl'
.\.venv\Scripts\fast_ants.exe --version
.\.venv\Scripts\fast_ants.exe register fixed.nii.gz moving.nii.gz --output registration-cpu --backend cpu --precision fp64 --preset brain-syn --cpu-threads 16
```

To add CUDA 13.x support in the same environment:

```powershell
.\.venv\Scripts\python.exe -m pip install './dist/fast_ants-0.3.0-py3-none-any.whl[cuda13]'
```

Numba and CUDA kernels compile on first use and are cached for subsequent runs; see [Windows performance](performance.md#windows-cuda-and-cpu-16-threads) for cold-start and cached timings.

For ANTs comparisons, extract the Windows archive from the [ANTs 2.6.5 release](https://github.com/ANTsX/ANTs/releases/tag/v2.6.5) and pass `antsRegistration.exe` via `--ants-registration`.

### Linux and macOS (Bash)

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip wheel . --no-deps -w dist
python -m pip install ./dist/fast_ants-0.3.0-py3-none-any.whl
fast_ants --version
```

Append the matching extra from the table above to enable a GPU backend (for example, `fast_ants-0.3.0-py3-none-any.whl[metal]` on Apple Silicon macOS).

## Install from source

From the [Fast_ANTs repository](https://github.com/ayakacxy/Fast_ANTs) root:

```bash
python -m pip install -e .
```

Add `[metal]`, `[cuda]`, or `[cuda13]` for GPU support (e.g., `python -m pip install -e '.[cuda13]'`). The full source archive includes tests and validation scripts, whereas the Python source distribution (`sdist`) contains the installable package and documentation.

## Conda environments

Ready-to-use environment files are provided for [CPU](../../environments/cpu.yml) and [Metal](../../environments/metal.yml):

```bash
conda env create -f environments/cpu.yml
conda activate fast-ants-cpu
python -m pip install -e .
```

For Metal, use `environments/metal.yml`, activate `fast-ants-metal`, and install `.[metal]`. The [reference environment](../../environments/reference.yml) also installs ANTs for numerical comparisons.

## CUDA environment

The [CUDA environment](../../environments/cuda.yml) uses Python 3.11 with CUDA 12.x CuPy:

```bash
conda env create -f environments/cuda.yml
conda activate ants
python -m pip install -e '.[cuda]'
```

CUDA libraries can come from a system CUDA toolkit or CuPy's bundled `[ctk]` extra (e.g., `python -m pip install 'cupy-cuda12x[ctk]>=14,<15'`). If multiple toolkits are installed, set `CUDA_PATH` to select the target version; see the [CuPy installation guide](https://docs.cupy.dev/en/stable/install.html).

## Development setup

```bash
python -m pip install -e '.[test,build]'
```

See [Development guide](development.md) for test suites and packaging instructions.
