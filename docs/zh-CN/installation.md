# 安装说明

[English](../en/installation.md) · [简体中文](installation.md) · [文档](index.md)

## 环境要求

- **Python**：3.11 或更新版本。
- **CPU**：NumPy、NiBabel 和 Numba。
- **Metal（可选）**：Apple Silicon macOS 与 MLX。
- **CUDA（可选）**：NVIDIA GPU、兼容驱动、CUDA 12.x 或 13.x 运行库与 CuPy。

发行包名、导入模块名和命令行入口均为 `fast_ants`。官方 ANTs 仅在运行 `validation/` 中的对照基准时需要。

## 安装 wheel

可直接从 [GitHub Releases](https://github.com/ayakacxy/Fast_ANTs/releases) 下载预构建的 wheel，或在项目根目录自行构建 v0.4.0 wheel。

如需启用 GPU 加速，安装对应的可选依赖：

| 可选依赖 | 后端 | 依赖包 |
| --- | --- | --- |
| `metal` | Apple Metal FP32 | MLX |
| `cuda` | NVIDIA CUDA FP32（CUDA 12.x） | `cupy-cuda12x>=14,<15` |
| `cuda13` | NVIDIA CUDA FP32（CUDA 13.x） | `cupy-cuda13x>=14,<15` |

CPU 同时支持 FP64 与 FP32；Metal 与 CUDA 在 FP32 下执行配准，其中 CUDA 会在最终位移场质量检查阶段使用 FP64。同一环境只需安装与本机 CUDA 版本匹配的一种 CuPy。

### Windows PowerShell

创建虚拟环境、构建并安装 wheel，随后运行一次 CPU 配准：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip wheel . --no-deps -w dist
.\.venv\Scripts\python.exe -m pip install './dist/fast_ants-0.4.0-py3-none-any.whl'
.\.venv\Scripts\fast_ants.exe --version
.\.venv\Scripts\fast_ants.exe register fixed.nii.gz moving.nii.gz --output registration-cpu --backend cpu --precision fp64 --preset brain-syn --cpu-threads 16
```

在同一环境中补充 CUDA 13.x 支持：

```powershell
.\.venv\Scripts\python.exe -m pip install './dist/fast_ants-0.4.0-py3-none-any.whl[cuda13]'
```

Numba 和 CUDA 内核会在首次运行时编译并缓存，后续运行可直接复用；首次编译与缓存复用的实测耗时见 [Windows 性能测试](performance.md#windows-cuda-与-cpu16-线程)。

如需与官方 ANTs 对照，解压 [ANTs 2.6.5 发布页](https://github.com/ANTsX/ANTs/releases/tag/v2.6.5)中的 Windows 压缩包，并通过 `--ants-registration` 传入 `antsRegistration.exe` 的路径。

### Linux 与 macOS（Bash）

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip wheel . --no-deps -w dist
python -m pip install ./dist/fast_ants-0.4.0-py3-none-any.whl
fast_ants --version
```

启用 GPU 时在 wheel 文件名后加上对应的可选依赖即可，例如 Apple Silicon macOS 使用 `fast_ants-0.4.0-py3-none-any.whl[metal]`。

## 从源码安装

在 [Fast_ANTs 仓库](https://github.com/ayakacxy/Fast_ANTs)根目录执行：

```bash
python -m pip install -e .
```

按需添加 `[metal]`、`[cuda]` 或 `[cuda13]`（例如 `python -m pip install -e '.[cuda13]'`）。完整源码压缩包包含测试和验证工具；Python 源码发行包（`sdist`）包含可安装的软件包与文档。

## Conda 环境

仓库提供了 [CPU](../../environments/cpu.yml) 和 [Metal](../../environments/metal.yml) 环境配置文件：

```bash
conda env create -f environments/cpu.yml
conda activate fast-ants-cpu
python -m pip install -e .
```

Metal 环境使用 `environments/metal.yml`，激活 `fast-ants-metal` 后安装 `.[metal]`。[参考环境](../../environments/reference.yml)额外安装了 ANTs，用于数值对照。

## CUDA 环境

[CUDA 环境](../../environments/cuda.yml)基于 Python 3.11 和 CUDA 12.x 的 CuPy：

```bash
conda env create -f environments/cuda.yml
conda activate ants
python -m pip install -e '.[cuda]'
```

CUDA 运行库可由系统已安装的 toolkit 提供，也可通过 CuPy 的 `[ctk]` 选项安装（例如 `python -m pip install 'cupy-cuda12x[ctk]>=14,<15'`）。系统存在多个 toolkit 时，可通过 `CUDA_PATH` 指定目标版本，详见 [CuPy 安装指南](https://docs.cupy.dev/en/stable/install.html)。

## 开发环境

```bash
python -m pip install -e '.[test,build]'
```

测试与打包方法见[开发指南](development.md)。
