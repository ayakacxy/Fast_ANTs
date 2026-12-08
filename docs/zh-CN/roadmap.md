# 开发计划

[English](../en/roadmap.md) · [简体中文](roadmap.md) · [文档](index.md)

## 已支持功能

- 三维刚体、仿射与标准 greedy SyN 配准。
- 线性阶段采用 Mattes 互信息，SyN 阶段采用局部归一化互相关。
- 支持多线程 Numba CPU（FP64/FP32）、Apple Metal FP32 和 NVIDIA CUDA FP32 后端（CUDA 最终位移场质量检查在设备端使用原生 FP64）。
- 多分辨率图像金字塔、融合采样／度量／滤波内核、CUDA Graph 捕获以及 ANTs 兼容的仿射与位移场读写。
- 命令行与 Python 接口、JSON 预设以及英文进度日志。

Windows、Linux 与 macOS 平台实测结果见[性能测试](performance.md)和[测试与质量评估](validation.md)。

## v0.5.0：质量评估与批处理

当前验证工作聚焦于脑部 MRI，按以下优先级推进：

### 1. 多病例质量评估

在标准人工标注数据集上评估 Fast ANTs 的整体表现（与官方 ANTs 的成对基准已收录在已发布报告中）：

- 基于 [LPBA40](https://loni.usc.edu/research/atlases) 等公开人工标注数据构建可复现病例清单，覆盖多种图像方向、体素间距和采集设置。
- 将移动图像标签变换到固定空间并统计标签 Dice、NCC、地标误差（如有标注）、Jacobian 统计、失败率以及首次编译与复用缓存后的耗时分布，同时记录输入来源与软件版本。

### 2. 环境诊断与自动化测试

- 新增 `fast_ants doctor` 命令，检查 Python、依赖包和 GPU 设备可用性，并在选定后端（CPU、CUDA 或 Metal）执行一次轻量自检计算。
- 在 Windows、Linux 和 macOS 上自动化验证标准 wheel 安装、CLI 入口和小型 CPU 配准，并在对应硬件上执行 GPU 测试。

### 3. 批量配准

- 新增基于病例清单的批处理命令，支持逐例输出、单例失败后继续、断点续跑以及汇总报告。
- 复用进程与编译缓存，以批次总耗时、峰值内存和峰值显存为优化指标，并确保断点续跑与单独运行在数值容差内结果一致。

## 后续方向

- 支持 CUDA FP64 配准，并在更多 NVIDIA 显卡架构上验证。
- 统一 CPU、Metal 与 CUDA 后端的逐迭代日志格式。
- 深入剖析度量计算、位移场运算、内存分配与 GPU 同步开销。
- 扩充预设与 Python API 示例，保持命令行与 Python 参数行为一致。
