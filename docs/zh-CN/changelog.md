# 更新日志

[English](../en/changelog.md) · [简体中文](changelog.md)

## 0.6.0

面向 `cpu_fp32` 与 `cpu_fp64` 两个 CPU 后端对 Numba 计算内核进行系统优化，在保持配准精度、形变正则性与跨线程确定性的前提下显著缩短 CPU 全流程配准耗时。

### 性能亮点（macOS Apple M5，10 线程，256×256×150 T1 MRI，`brain-syn` 预设）

- **CPU FP32**：**22.08 s**（相对官方 ANTs FP32 达 23.0×，较 v0.4.0 的 40.00 s 缩短 44.8%），前景 NCC 0.6644，平均地标误差 1.436 mm，双向最小 Jacobian 0.1614，非正体素数 0，逆一致性 RMS 0.0237 mm。
- **CPU FP64**：**28.06 s**（相对官方 ANTs FP64 达 18.0×，较 v0.4.0 的 53.59 s 缩短 47.6%），前景 NCC 0.6644，平均地标误差 1.434 mm，双向最小 Jacobian 0.1618，非正体素数 0，逆一致性 RMS 0.0235 mm。
- **Metal FP32**：**10.53 s**（相对官方 ANTs FP32 达 48.2×，在 v0.6.0 上复测验证无回归）。

### CPU 后端改进（`cpu_fp32` 与 `cpu_fp64`）

- **线性阶段 Mattes 互信息**：将三维逐行坐标递推、无边界分支的内部三线性插值与 SIMD Parzen 直方图／导数累加融合执行（FP64 新增 `parzen64.py` 向量内联原语），配合线程私有直方图缓冲与固定顺序树归约。
- **SyN 位移场求逆**：FP32 引入 16 字节对齐的 4 通道紧致布局（`(*shape, 4)`）与四路三线性插值原语，FP64 引入 3 通道紧致布局（`(*shape, 3)`）；合并“当轮更新 + 下一轮残差”通道、零初值快速路径、边界剥离，并在 `syn_step` 中跨步复用紧致输出以省去中间重排。
- **场高斯平滑与图像递归平滑**：将三趟位移场平滑重构为“融合 X+Y”与“按 4 行条带缓存在 L1 环形缓冲中的 Z 轴”两趟计算，FP32 使用 16 宽（`4×v4f32`）Kahan 向量原语，FP64 使用 8 宽（`4×v2f64`）对称卷积原语；图像递归高斯滤波改为三维分块直接遍历，消除轴转置拷贝。
- **可分离局部 CC 与缩放复合**：恢复可自动向量化的 Y/Z 轴可分离窗口合并，对斜交网格梯度采用近整数吸附的反对称差分模板并采用低边界重叠的 `(z, y)` 任务切分；位移场缩放复合改为按行缓冲、分通道顺序插值，降低多平面缓存争抢；同步优化图像重采样内核。

## 0.5.0

重构 CUDA 与 Metal 后端的代码组织方式，将全部内嵌在 Python 模块中的 GPU 内核源码抽离为按子模块存放的独立 `.cuh` 与 `.metal` 文件，改善代码可读性、维护性与后续拓展性；算法逻辑、命令行与 Python 接口及各平台性能表现均与 v0.4.0 保持一致。

### 代码结构与打包改进

- **外置 GPU 内核源码**：将 81 个 CUDA 内核文件（`.cuh`）与 115 个 Metal 内核文件（`.metal`）从 Python 模块拆分至 `backends/cuda/` 和 `backends/metal/` 下的 8 个 `kernels/` 子包（覆盖基础算子、`fields/`、`metrics/cc/` 与 `metrics/mattes/`），并移除旧的 `fields/kernels.py` 字符串容器模块。
- **统一内核加载器**：新增 `fast_ants._kernels.load_kernel`，基于 `importlib.resources` 与 `functools.lru_cache` 按需加载随包分发的内核源码。
- **打包与文档同步**：更新 `pyproject.toml`（`package-data`）、`MANIFEST.in`、[代码结构](architecture.md)与[开发指南](development.md)，确保 wheel 与源码发行包完整包含所有独立 `.metal`、`.cuh` 与 `.cu` 文件。

## 0.4.0

全面优化 CPU FP32、CPU FP64、NVIDIA CUDA FP32 与 Apple Metal FP32 四个计算后端的核心算子与调度流水线，在保证配准精度与形变正则性的前提下显著缩短端到端运行耗时。

### 三端性能提升亮点（256×256×150 T1 MRI，`brain-syn` 预设）

- **Windows（i5-14400F + RTX 4060 Ti，16 线程）**：CUDA FP32 降至 **6.10 s**（相对官方 ANTs FP32 达 86.0×，较 v0.3.0 缩短 18%），CPU FP32 **63.39 s**（8.27×，缩短 17%），CPU FP64 **67.76 s**（7.92×，缩短 28%）。
- **Linux（双路 Xeon Gold 6230 + RTX 2080 Ti，32 线程）**：CUDA FP32 降至 **5.33 s**（62.7×，较 v0.2.0 缩短 35%），CPU FP32 **36.54 s**（9.15×，缩短 29%），CPU FP64 **37.20 s**（10.7×，较 v0.2.0 提速 2.30×）。使用全部 40 颗物理核时，CPU FP32 达到 **31.72 s**（10.5×），CPU FP64 达到 **29.72 s**（13.3×）。
- **macOS（Apple M5，10 线程）**：Metal FP32 降至 **10.79 s**（47.1×，较 v0.1.0 的 15.34 s 缩短 29.7%），CPU FP32 **40.00 s**（12.7×，原 42.57 s），CPU FP64 **53.59 s**（9.44×，原 60.44 s）。

### 后端核心改进

- **CPU FP32 与 FP64**：针对无掩膜图像引入按 `(z, y)` 二维切分的可分离局部 CC（不同线程数下结果一致）；在刚体与仿射阶段采用四路 SIMD 融合计算 Parzen 直方图与导数，并简化三次 B 样条权重计算；分箱数不超过 255 时使用 `uint8` 存储固定图像分箱索引，同时省去内部体素的边界截断检查；在全零背景区域跳过无效梯度采样；融合位移场缩放、复合与逆场迭代步骤，并优化多核任务划分。
- **NVIDIA CUDA FP32**：针对无掩膜 `radius=2` 局部 CC 新增沿 Z 轴滑动窗口的共享内存可分离内核，直接计算正交与斜交网格上的图像梯度；新增基于共享内存的 Y 轴分块场平滑内核；合并传递 SyN 双向控制参数以减少每次迭代中的 CPU/GPU 同步；为 Mattes 互信息引入多流并发 CUDA Graph 捕获，并在斜交网格上同样支持全零背景跳过。
- **Apple Metal FP32**：新增全零背景梯度跳过、合并传递各层 GPU 常量参数、融合 Mattes 度量值与导数计算路径并精简位移场更新开销。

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
- CUDA 最终场质量检查使用原生 FP64，包含逆一致性、有限值检查和精确分位数统计；配准计算仍使用 FP32。
- 命令行默认输出英文进度日志，Metal 和 CUDA 在交互终端按层显示 `tqdm` 进度条，`console.log` 保留纯文本诊断记录。
- `--quiet` 关闭进度和详细诊断，`--log-every` 控制 GPU 迭代日志频率。
- 提供名为 `ants` 的项目内 CUDA conda 环境；CPU 导入不依赖 CuPy 或 MLX。

### 实现与性能

- 图像与四场 SyN 状态保留在设备端，共享几何定义和主机优化控制。
- Mattes 度量使用 CUDA Graph 重放、固定分箱分组和仅计算度量值（跳过导数）；控制参数通过锁页内存传递，减少传输和调度开销。
- 双向 CC 更新与逆场调度、合并访存的场滤波、可复用几何缓冲区。
- 原生 FP64 输出质量检查在设备端运行，无须下载稠密临时数组。
- 流式 NIfTI 输出默认使用 gzip level 0，可选 pigz；`FAST_ANTS_GZIP_LEVEL` 设置压缩级别。
- RTX 2080 Ti、双路 Xeon Gold 6230、32 线程下，256×256×150 原始 MRI 完整配准耗时中位数：CUDA FP32 8.24 s、CPU FP32 51.79 s、CPU FP64 85.58 s，在预热编译缓存后取两次独立运行的中位数。
- 对所有实测后端及官方 ANTs 进行独立的输出质量评估。详见[性能测试](performance.md)和[测试与质量评估](validation.md)；v0.1.0 的 Apple M5 结果单独保留。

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
- 插值共享索引计算，梯度采样跳过全零背景区域，线性 Jacobian 只计算有效项，CC 复用合并系数。
- Metal 使用设备驻留计算、流式互信息导数、中心化局部统计，以及独立任务的异步提交。
- 并行图像 I/O 和分块输出处理。
