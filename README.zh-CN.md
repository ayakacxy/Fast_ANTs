<h1 align="center">Fast ANTs</h1>

<div align="center">

**基于 ANTs 配准算法的 Python 加速实现。**

[![Version: 0.6.0](https://img.shields.io/badge/Version-0.6.0-5D5FEF)](docs/zh-CN/changelog.md)
[![License: GPL-3.0-only](https://img.shields.io/badge/License-GPL--3.0--only-blue)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![CPU: Numba](https://img.shields.io/badge/CPU-Numba-00A3E0)](docs/zh-CN/optimizations.md)
[![GPU: Metal](https://img.shields.io/badge/GPU-Metal-333333?logo=apple&logoColor=white)](docs/zh-CN/installation.md)
[![Precision: FP64 / FP32](https://img.shields.io/badge/Precision-FP64%20%2F%20FP32-6D4AFF)](docs/zh-CN/architecture.md)
[![GPU: CUDA](https://img.shields.io/badge/GPU-CUDA_FP32-76B900?logo=nvidia&logoColor=white)](docs/zh-CN/installation.md#cuda-环境)

[English](README.md) · [简体中文](README.zh-CN.md) · [文档](docs/zh-CN/index.md) · [配准算法](docs/zh-CN/algorithms.md) · [优化实现](docs/zh-CN/optimizations.md) · [性能测试](docs/zh-CN/performance.md)

🧠 **刚体 / 仿射 / SyN** · ⚙️ **CPU 多线程** · ⚡ **Metal / CUDA** · 🐍 **Python 与命令行**

</div>

Fast ANTs 用 Python 实现了 ANTs/ITK 的刚体 → 仿射 → greedy SyN 配准流程，借助 Numba 多线程 CPU 内核、MLX 自定义 Metal 内核以及可选的 CuPy CUDA 内核，对图像采样、相似性度量、滤波和位移场运算进行加速，并支持读写 ANTs 兼容的变换文件。

## ⚡ 性能

在同一组 256×256×150 T1 MRI 图像上运行 `brain-syn` 预设的完整配准耗时与质量对比：

| 操作系统 · 硬件 / 线程 | 后端 | 耗时 / s | 加速比 | 前景 NCC | 平均地标误差 / mm |
| --- | --- | ---: | ---: | ---: | ---: |
| Windows · RTX 4060 Ti + i5-14400F / 16 | CUDA FP32 | **6.10** | **86.0×** | — | — |
| Windows · RTX 4060 Ti + i5-14400F / 16 | CPU FP32 | 63.39 | 8.27× | — | — |
| Windows · RTX 4060 Ti + i5-14400F / 16 | CPU FP64 | 67.76 | 7.92× | — | — |
| Windows · RTX 4060 Ti + i5-14400F / 16 | 官方 ANTs FP32 | 524.23 | — | 0.6644 | 1.435 |
| Windows · RTX 4060 Ti + i5-14400F / 16 | 官方 ANTs FP64 | 536.38 | — | 0.6639 | 1.434 |
| Linux · RTX 2080 Ti + 双路 Xeon / 32 | CUDA FP32 | **5.33** | **62.7×** | 0.6644 | 1.434 |
| Linux · RTX 2080 Ti + 双路 Xeon / 32 | CPU FP32 | 36.54 | 9.15× | 0.6630 | 1.419 |
| Linux · RTX 2080 Ti + 双路 Xeon / 32 | CPU FP64 | 37.20 | 10.7× | 0.6644 | 1.434 |
| Linux · RTX 2080 Ti + 双路 Xeon / 32 | 官方 ANTs FP32 | 334.32 | — | 0.6637 | 1.429 |
| Linux · RTX 2080 Ti + 双路 Xeon / 32 | 官方 ANTs FP64 | 396.34 | — | 0.6639 | 1.434 |
| macOS · Apple M5 / 10 | Metal FP32 | **10.53** | **48.2×** | 0.6629 | 1.425 |
| macOS · Apple M5 / 10 | CPU FP32 | **22.08** | **23.0×** | 0.6644 | 1.436 |
| macOS · Apple M5 / 10 | CPU FP64 | **28.06** | **18.0×** | 0.6644 | 1.434 |
| macOS · Apple M5 / 10 | 官方 ANTs FP32 | 507.48 | — | 0.6644 | 1.432 |
| macOS · Apple M5 / 10 | 官方 ANTs FP64 | 505.85 | — | 0.6644 | 1.434 |

- **计时说明**：在预热编译缓存后记录完整进程耗时，涵盖启动、图像读取、配准、GPU 同步与回传、结果写出及内置质量检查。macOS 为 v0.6.0 实测结果，Windows 与 Linux 保留 v0.4.0 实测结果。Linux 与 macOS Metal 取两次运行中位数，Windows 与 macOS CPU 为单次运行。Linux 若使用全部 40 颗物理 Xeon 核心（`--cpu-threads 40`，v0.4.0），CPU FP32 与 CPU FP64 分别耗时 **31.72 s**（10.5×）和 **29.72 s**（13.3×）。加速比在同一硬件、相同精度下与官方 ANTs 基线对比。
- **质量评估**：Linux、macOS 与各平台官方 ANTs 保存的变换均由统一的 CPU FP64 采样器重新应用后评估。Windows 端全部运行均确认正向与逆向 Jacobian 严格为正（最小值 ≥ 0.161，非正体素数为 0）、全图 NCC 稳定在 0.9176–0.9178，且 CUDA 逆一致性 RMS 为 0.0231 mm；逐项指标与参考基准见[测试与质量评估](docs/zh-CN/validation.md#windows-原始-mri-结果)。平均地标误差取 4 组手动标注对应点在配准后的平均距离；前景归一化互相关（NCC）在固定图像前景区域 $\Omega$（强度高于最小值加上 5% 强度范围的体素）上计算：

```math
\mathrm{NCC}_{\Omega} =
\frac{\sum_{i\in\Omega}(F_i-\bar{F})(W_i-\bar{W})}
{\sqrt{\sum_{i\in\Omega}(F_i-\bar{F})^2}\,
 \sqrt{\sum_{i\in\Omega}(W_i-\bar{W})^2}}.
```

其中 $F$ 为固定图像， $W$ 为配准后重采样到固定网格的移动图像， $\bar{F}$ 和 $\bar{W}$ 为二者在 $\Omega$ 内的均值。NCC 取值在 $[-1, 1]$ 之间，越接近 1 表示正相关性越强。

[性能测试](docs/zh-CN/performance.md) · [测试与质量评估](docs/zh-CN/validation.md)

## 📚 目录

- [性能](#-性能)
- [功能](#-功能)
- [算法原理](#-算法原理)
- [安装](#-安装)
- [快速开始](#-快速开始)
- [Python 接口](#-python-接口)
- [文档](#-文档)
- [许可与致谢](#-许可与致谢)

## 🧠 功能

- **完整配准流程**：刚体 → 仿射 → greedy SyN，支持多分辨率图像金字塔。
- **相似性度量**：线性阶段使用 Mattes 互信息，SyN 阶段使用局部归一化互相关（CC）。
- **多后端加速**：支持 CPU FP64、CPU FP32、Apple Metal FP32 和 NVIDIA CUDA FP32。
- **ANTs 格式兼容**：支持读写 ANTs 兼容的仿射矩阵和位移场。
- **易用接口**：提供命令行与 Python API、实时进度条、英文诊断日志和自动输出质量检查。

在实现上，CPU 后端结合了多线程、四路 SIMD 向量化、采样—直方图融合路径、可分离邻域统计与工作区复用；Metal 后端将图像与位移场常驻显存，跨参数通道共享采样结果并通过批量提交减少同步开销；CUDA 后端采用自定义 CuPy 内核，结合 CUDA Graph 重放、基于滑动窗口与共享内存的可分离 CC 与设备端原生 FP64 质量检查，在保持高吞吐的同时确保数值稳健。详情见[优化实现](docs/zh-CN/optimizations.md)。

## 🧮 算法原理

[配准算法](docs/zh-CN/algorithms.md)给出了刚体与仿射变换、Mattes 互信息、局部 CC 及 greedy SyN 的完整数学表述，并说明图像梯度、多分辨率优化、位移场复合与逆场迭代方法。

## 📦 安装

Python 发行包名、导入模块名和命令行入口均为 `fast_ants`（要求 Python 3.11+）。可直接从 [GitHub Releases](https://github.com/ayakacxy/Fast_ANTs/releases) 下载对应版本的 wheel，或在仓库根目录自行构建安装：

```bash
python -m pip wheel . --no-deps -w dist
python -m pip install ./dist/fast_ants-0.6.0-py3-none-any.whl
```

如需启用 GPU 后端，安装对应的可选依赖：

```bash
# Apple Silicon macOS（Metal / MLX）
python -m pip install './dist/fast_ants-0.6.0-py3-none-any.whl[metal]'

# NVIDIA GPU，CUDA 12.x（CuPy）
python -m pip install './dist/fast_ants-0.6.0-py3-none-any.whl[cuda]'

# NVIDIA GPU，CUDA 13.x（CuPy）
python -m pip install './dist/fast_ants-0.6.0-py3-none-any.whl[cuda13]'
```

同一环境只需安装与本机 CUDA 版本匹配的一种 CuPy。CPU 后端仅依赖 NumPy、NiBabel 和 Numba，无需安装 GPU 运行库。Windows PowerShell 命令、源码可编辑安装及 conda 环境配置见[安装说明](docs/zh-CN/installation.md)。

## 🚀 快速开始

以下命令同时适用于 Bash 和 PowerShell（Windows `.venv` 环境请将 `fast_ants` 替换为 `.\.venv\Scripts\fast_ants.exe`）：

```bash
# CPU（FP64）
fast_ants register fixed.nii.gz moving.nii.gz --output registration-cpu --backend cpu --precision fp64 --preset brain-syn --cpu-threads 10

# NVIDIA GPU（CUDA FP32）
fast_ants register fixed.nii.gz moving.nii.gz --output registration-cuda --backend cuda --precision fp32 --preset brain-syn --cpu-threads 32

# Apple Silicon GPU（Metal FP32）
fast_ants register fixed.nii.gz moving.nii.gz --output registration-metal --backend metal --precision fp32 --preset brain-syn --cpu-threads 10
```

- `--output` 需指定一个尚不存在的新目录。
- `--cpu-threads` 控制 Numba CPU 工作线程数（`brain-syn` 默认为 10，`--threads` 为兼容别名）。使用 GPU 后端时，该参数仍控制 CPU 侧辅助运算的线程数，GPU 并行度由后端自动管理。
- 输入默认采用与 ITK/ANTs 一致的扫描仪几何（`itk_scanner`）和强度缩放（`itk`）策略；如需标准 NiBabel NIfTI 行为，添加 `--geometry-policy nifti --scaling-policy nifti`。
- 命令行默认显示进度日志；Metal 和 CUDA 在交互终端按层展示 `tqdm` 进度条，同时将纯文本诊断写入 `console.log`。传入 `--quiet` 可关闭进度输出。

输出目录包含仿射变换、正向与逆向位移场、配准后图像、迭代记录、质量报告及 `console.log`。详见[使用说明](docs/zh-CN/usage.md)和[输入与输出](docs/zh-CN/inputs-outputs.md)。

## 🐍 Python 接口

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

可根据需要选择 `register`（CPU FP64）、`register32`（CPU FP32）、`register_metal`（Metal FP32）或 `register_cuda`（CUDA FP32）。Python 接口默认使用两层金字塔；如需在 Python 中运行完整的四层 `brain-syn` 预设，可参考 [examples/register_api.py](examples/register_api.py)。

## 📖 文档

- [配准参数](configs/README.zh-CN.md)：预设参数说明与自定义 JSON 配置。
- [配准算法](docs/zh-CN/algorithms.md)：变换模型、相似性度量与 SyN 更新公式。
- [优化实现](docs/zh-CN/optimizations.md)：CPU 并行、算子融合、内存复用与 GPU 调度。
- [代码结构](docs/zh-CN/architecture.md)：模块划分与各后端实现。
- [测试与质量评估](docs/zh-CN/validation.md)：数值测试与 MRI 配准质量指标。
- [开发指南](docs/zh-CN/development.md)与[贡献指南](.github/CONTRIBUTING.zh-CN.md)。
- [开发计划](docs/zh-CN/roadmap.md)：已支持功能与后续规划。

## 📄 许可与致谢

Fast ANTs 采用 [GNU General Public License v3.0](LICENSE) 许可（`GPL-3.0-only`）。

项目参考了 ANTs 和 ITK 的配准算法，并保留其 Apache-2.0 许可证原文：[LICENSE-ANTs](licenses/LICENSE-ANTs) 与 [LICENSE-ITK](licenses/LICENSE-ITK)。版权声明与实现来源见[第三方声明](licenses/NOTICE.zh-CN.md)。
