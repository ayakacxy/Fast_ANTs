# 更新日志

[English](../en/changelog.md) · [简体中文](changelog.md)

## 0.4.0

全面面向 CPU FP32、CPU FP64、NVIDIA CUDA FP32 与 Apple Metal FP32 后端的算子级与调度级性能优化版本，全程不放松浮点精度契约或数值守卫。

### 三端全链路性能提升（256×256×150 MRI，`brain-syn` 预设）

- **Windows 10/11（i5-14400F + RTX 4060 Ti，16 线程）**：CUDA FP32 **6.10 s**（相对官方 ANTs FP32 达 **86.0×**，较 v0.3.0 7.43 s 再快 18%），CPU FP32 **63.39 s**（**8.27×**，原 76.29 s），CPU FP64 **67.76 s**（**7.92×**，原 93.88 s）。
- **Linux（双路 Xeon Gold 6230 + RTX 2080 Ti，32 线程）**：CUDA FP32 **5.33 s**（相对 ANTs FP32 达 **62.7×**，较 v0.2.0 8.24 s 快 35%），CPU FP32 **36.54 s**（**9.15×**，原 51.79 s），CPU FP64 **37.20 s**（**10.7×**，原 85.58 s，较 v0.2.0 **提速 2.30×**）。若绑定 40 物理核心（`taskset -c 0-39 --cpu-threads 40`），CPU FP32 进一步降至 **31.72 s**（**10.5×**），CPU FP64 降至 **29.72 s**（**13.3×**）。
- **macOS（Apple M5，10 线程）**：Metal FP32 **14.28 s**（相对 ANTs FP32 达 **35.5×**，较 v0.1.0 15.34 s 更快），CPU FP32 **40.00 s**（**12.7×**，原 42.57 s），CPU FP64 **53.59 s**（**9.44×**，原 60.44 s）。

### 各后端关键优化

- **CPU FP32 与 FP64**：
  - 2D `(z_slab, y_strip)` 确定性可分离无掩膜局部 CC（FP32 `cc_separable.py`、FP64 `cc_pair.py`），线程数无关的行序归约、提纯平面统计、FP32 行内四路 Kahan 求和及内点无钳位偏移索引。
  - 融合 4-slot SIMD Parzen 导数内核（仿射 `derivative_add_slots4_p12`、刚体 `derivative_add_slots4_p6`）与单次除法 B-spline 计算（`parzen_add4`、`parzen_value_add4`）；双阈值零支撑背景快跳（原始零比例 `>= 0.20` 且腐蚀后支撑比例 `>= 0.10`）；`uint8` 固定分箱快速路径、内点无钳位插值、快速 floor、`error_model='numpy'` 与面向多线程的整除分块目标（`40`–`256`）。
  - 打包无归一化求逆（保留精确 `r * factor * epsilon` 舍入顺序）、融合缩放复合、按线程分组的高斯递归滤波与复用预处理缓存。
- **NVIDIA CUDA FP32**：
  - 面向 `radius=2` 无掩膜 CC 的 Z 轴滑窗共享内存可分离核（`_cc_pair_separable_r2`），支持内联正交与斜交梯度。
  - 共享内存 Y 轴分块场滤波核（`convolve_field_y_tile`）。
  - 8-uint32 批量设备端控制包（`syn_scale_pair`）消除 SyN 迭代内主机同步，配合 FP64 `scale_factor_device`、逐比特等价 `scaled_compose_device` 与 `inverse_step_device_nonorm`。
  - Mattes 互信息多子流并发 CUDA Graph 捕获、斜交网格双阈值 `zero_support32`、每层几何常量缓存、线程局部 `zero_hits`、共享内存变换矩阵与展开参数循环。
- **Apple Metal FP32**：
  - 引入零梯度背景支持域快跳（`background.py`）、融合 Mattes 值与导数内核、打包每层常量并优化位移场算子。
- **新增测试**：补充确定性与数值对照测试模块 `tests/cpu_fp32/test_cc_separable32.py`、`tests/cpu_fp32/test_cpu_fast_ops32.py`、`tests/cpu_fp64/test_fast_fp64_ops.py`、`tests/cuda/test_cuda_fast_ops32.py` 与 `tests/metal/test_metal_mattes_fast32.py`。

## 0.3.0

- 补充原生 Windows CPU 和 CUDA 测量。Windows 11、i5-14400F、RTX 4060 Ti、16 线程下，256×256×150 MRI 完整配准耗时为 CUDA FP32 7.43 s、CPU FP32 76.29 s、CPU FP64 93.88 s（两次使用已有编译缓存测量的中位数）。详见[性能测试](performance.md)和[测试与质量评估](validation.md)。
- 新增 CUDA 13.x 的 `cuda13` 可选依赖，保留 CUDA 12.x 的 `cuda`。
- 新增 `--cpu-threads` 设置 Numba CPU 工作线程数，保留 `--threads` 别名和配置默认值。
- 支持 Windows 进程计时和峰值工作集统计，CUDA 性能测试工具可同时测量 CPU FP64 与 ANTs FP64。

## 0.2.0

本版本在 v0.1.0 的 CPU 和 Apple Metal 配准流程基础上，增加 NVIDIA CUDA 计算。

### 新增功能

- 通过可选 CuPy 依赖提供 CUDA FP32 刚体、仿射和标准 greedy SyN 配准。
- 增加 `register_cuda` Python API，以及 `fast_ants register --backend cuda --precision fp32` 命令。
- CUDA 最终场质量检查使用原生 FP64，包含逆一致性、有限值检查和精确分位数统计；拟合仍使用 FP32。
- 命令行默认输出英文进度日志，Metal 和 CUDA 在交互终端按层显示 `tqdm` 进度条，`console.log` 保留纯文本诊断记录。
- `--quiet` 关闭进度和详细诊断，`--log-every` 控制 GPU 迭代日志频率。
- 提供名为 `ants` 的项目内 CUDA conda 环境；CPU 导入不依赖 CuPy 或 MLX。

### 实现与性能

- 图像与四场 SyN 状态保留在设备端，共享几何定义和主机优化控制。
- Mattes 度量使用 CUDA Graph 重放、固定分箱分组和仅值计算；控制参数通过锁页内存传递，减少传输和调度开销。
- 双向 CC 更新与逆场调度、合并访存的场滤波、可复用几何缓冲区。
- 原生 FP64 输出质量检查在设备端运行，无须下载稠密临时数组。
- 流式 NIfTI 输出默认使用 gzip level 0，可选 pigz；`FAST_ANTS_GZIP_LEVEL` 设置压缩级别。
- RTX 2080 Ti、双路 Xeon Gold 6230、32 线程下，256×256×150 原始 MRI 完整配准耗时中位数：CUDA FP32 8.24 s、CPU FP32 51.79 s、CPU FP64 85.58 s，取两个使用已有缓存的新进程测量值。
- 对所有实测后端及官方 ANTs 进行独立写出结果检查。详见[性能测试](performance.md)和[测试与质量评估](validation.md)；v0.1.0 的 Apple M5 结果单独保留。

## 0.1.0

Fast ANTs 采用 GPL-3.0-only，附有 ANTs 和 ITK 的许可证与来源声明。

### 功能

- 三维刚体、仿射和标准 greedy SyN 配准。
- CPU FP64、CPU FP32 和 Apple Metal FP32 后端。
- Mattes 互信息、局部归一化互相关、多分辨率图像金字塔和变换应用。
- `fast_ants register` 命令，支持 `brain-syn` 预设和 JSON 配置。
- NIfTI 图像与位移场读写、仿射变换读写及配准质量统计。
- 英文进度日志和 Python 配准 API。
- 中英文文档、示例和开发工具。

### 性能优化

- CPU 使用 Numba 多线程、采样与度量计算融合、可复用工作区。
- FP32 稠密样本映射、Parzen 直方图更新、导数通道和无掩膜局部 CC 统计使用四路 SIMD。
- 插值共享索引计算，梯度采样复用全零背景支持域缓存，线性 Jacobian 只计算有效项，CC 复用合并系数。
- Metal 使用设备驻留计算、流式互信息导数、中心化局部统计，以及独立任务的异步提交。
- 并行图像 I/O 和分块输出处理。
