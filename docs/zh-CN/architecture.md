# 代码架构

[English](../en/architecture.md) · [简体中文](architecture.md) · [文档](index.md)

Fast ANTs 将共享的图像几何、配置和主机端优化逻辑与各后端的 CPU、Metal、CUDA 算子解耦，每个后端内部按配准阶段组织。

## 源码结构

```text
src/fast_ants/
├── _kernels.py           # 随包 .cuh / .metal 内核源码加载器
├── api.py, cli.py, progress.py
├── core/                 # Images, grids, transforms, configuration, results
├── io/                   # NIfTI and transform I/O
├── pipeline/             # Pyramids, sampling plans, linear models, optimizers
├── backends/
│   ├── cpu/
│   │   ├── common/
│   │   ├── fp64/
│   │   └── fp32/
│   ├── cuda/             # CuPy 运行时、独立 kernels/*.cuh 与配准阶段
│   └── metal/
│       ├── runtime.py, types.py, ops.py, kernels/*.metal
│       ├── registration.py, linear.py, syn.py
│       ├── images.py, filtering.py, preparation.py
│       ├── metrics/mattes/  # Python 封装 + kernels/*.metal
│       ├── metrics/cc/      # Python 封装 + kernels/*.metal
│       └── fields/          # Python 封装 + kernels/*.metal
├── quality/
└── presets/
```

| 模块 | 主要职责 |
| --- | --- |
| `core` | 网格几何、图像与位移场数据结构、变换、阶段选项和结果类型 |
| `io` | 标量图像、向量场与仿射变换读写，分块 NIfTI 写出 |
| `pipeline` | 共享图像金字塔、采样计划以及 FP64/FP32 线性模型与优化器 |
| `backends/cpu/fp64` | 双精度配准阶段与 Numba 内核 |
| `backends/cpu/fp32` | 单精度配准阶段与 Numba 内核 |
| `backends/cpu/common` | 共享的 CPU 几何与归约辅助函数 |
| `backends/metal` | 单精度 Metal 内核与 GPU 调度 |
| `backends/cuda` | CuPy 设备数组、CUDA 内核、配准流程与 FP64 最终质量检查 |
| `quality` | 图像与位移场质量指标及输出验证 |
| `progress` | 英文阶段与迭代日志 |
| `presets` | 内置配准预设 |

## 配准流程

`api.py` 暴露公共的配准、读写与变换接口；`cli.py` 负责加载预设或自定义配置、调度后端并记录运行元数据。完整配准分为五个步骤：

1. 读取图像几何与体素数据，初始化线性变换。
2. 构建多分辨率金字塔，依次优化刚体和仿射阶段。
3. 在层级间重采样四场 SyN 状态，并迭代更新位移场。
4. 复合最终正逆映射，重采样移动图像。
5. 计算输出质量指标，写出变换、图像与日志。

各后端入口分别位于 [CPU FP64](../../src/fast_ants/backends/cpu/fp64/registration.py)、[CPU FP32](../../src/fast_ants/backends/cpu/fp32/registration.py)、[Metal](../../src/fast_ants/backends/metal/registration.py) 和 [CUDA](../../src/fast_ants/backends/cuda/registration.py)，对应数学过程见[配准算法](algorithms.md)。

## 共享几何与优化器

`core/types.py` 定义图像与网格，`core/fields.py` 和 `core/state.py` 定义位移场与 SyN 状态；小型矩阵和标量运算位于 `core/linalg.py` 与 `core/arithmetic32.py` / `arithmetic64.py`。

CPU FP32、Metal 和 CUDA 共用 `pipeline` 中的 FP32 线性模型和优化器，体素级运算交给当前选定的后端执行。GPU 后端均在调用时按需导入，因此纯 CPU 安装不依赖 MLX 或 CuPy。

## CPU 算子

Numba 将采样、有限差分、滤波、相似性度量与位移场运算编译为多线程原生代码，按独立行、切片、样本块或滤波线并行执行。每个配准层级在内部复用临时工作区，返回给调用方和回调的数组均为独立副本。

源码：[CPU FP64](../../src/fast_ants/backends/cpu/fp64)、[CPU FP32](../../src/fast_ants/backends/cpu/fp32)与[共享 CPU 函数](../../src/fast_ants/backends/cpu/common)。

## Metal 算子

[`MetalContext`](../../src/fast_ants/backends/metal/runtime.py) 管理自定义 Metal 内核编译（通过 `_kernels.py` 从各子模块的 `kernels/` 包读取独立 `.metal` 源码）、调度、设备数组、异步提交和 CPU/GPU 数据传输。[设备类型](../../src/fast_ants/backends/metal/types.py)将数组与 `Grid` 几何关联，[`MetalOps`](../../src/fast_ants/backends/metal/ops.py)组合图像、CC、位移场与 SyN 算子。

Mattes 互信息拆分为采样、直方图构建、导数计算和 GPU 端汇总计算；局部 CC 提供短窗口、共享内存分块和通用邻域三条路径。配准期间图像和位移场常驻 GPU，CPU 负责小型几何计算与优化器决策，结束时再下载最终数组进行写出和 CPU 质量检查。

内核级细节见[优化实现](optimizations.md)。

## CUDA 算子与配准

[`CUDAContext`](../../src/fast_ants/backends/cuda/runtime.py) 管理 CuPy 设备数组、自定义 CUDA 内核编译（通过 `_kernels.py` 从各子模块的 `kernels/` 包读取独立 `.cuh` 源码）与调度、同步以及 CPU/GPU 数据传输。[设备类型](../../src/fast_ants/backends/cuda/types.py)将连续 FP32 图像和位移场与共享 `Grid` 几何关联，[`CUDAImageOps`](../../src/fast_ants/backends/cuda/images.py)提供上传/下载、强度归一化、三线性/最近邻采样和物理梯度计算。

[`CUDAOps`](../../src/fast_ants/backends/cuda/ops.py)与[`register_cuda`](../../src/fast_ants/backends/cuda/registration.py)在 GPU 上以 FP32 执行高斯滤波、Mattes 互信息、双向局部 CC、位移场复合与求逆，小型几何矩阵、滤波系数和优化器控制留在 CPU 端（需要时以 FP64 计算）。`common.cuh` 沿用 FP32 的采样范围和边界规则。

最终质量检查在 GPU 上将 FP32 位移场提升为原生 FP64，计算 Jacobian、有限性检查和精确分位数，最后仅将统计摘要、最终位移场与配准后图像传回主机写出。

测试与后续规划见[开发指南](development.md)和[开发计划](roadmap.md)。
