# 性能测试

[English](../en/performance.md) · [简体中文](performance.md) · [文档](index.md)

所有基准测试均采用 [`brain-syn` 预设](#配准参数)，将 IXI012-HH-1211 配准到 IXI002-Guys-0828（256×256×150 T1 MRI）。加速比在同一硬件、相同精度下计算：FP32 对应官方 ANTs `--float 1`，FP64 对应 `--float 0`。

耗时记录完整进程时间，包括启动、模块导入、图像读取、刚体/仿射/SyN 配准、GPU 同步与回传、结果写出以及 Fast ANTs 内置质量检查（官方 ANTs 使用默认写出，不执行这项额外检查）。配准质量在计时结束后由同一 CPU FP64 采样器统一评估，详见[测试与质量评估](validation.md)。

所有基准测试均采用 [`brain-syn` 预设](#配准参数)，将 IXI012-HH-1211 配准到 IXI002-Guys-0828（256×256×150 T1 MRI）。加速比在同一硬件、相同浮点精度下计算：FP32 对应官方 ANTs `--float 1`，FP64 对应 `--float 0`。

表格报告预热编译缓存后的完整进程墙钟耗时，涵盖启动、图像读取、刚体／仿射／SyN 配准、GPU 同步与回传、结果写出及内置质量检查。Linux 32 线程取两次运行中位数，Windows、Linux 40 核与 macOS 取单次运行。保存变换的质量评估见[测试与质量评估](validation.md)，逐次环境与系统信息记录在对应数据文件中。

## Windows CUDA 与 CPU，16 线程

Fast ANTs v0.4.0，Windows 10/11；Intel Core i5-14400F（10 核 / 16 线程）、32 GB 内存、RTX 4060 Ti（8188 MiB 显存）。Numba 与 ITK 使用 16 线程（BLAS/OMP 设为 1）；CUDA 运行库 13.2、CuPy 14.2.0、原生 Windows ANTs 2.6.5。

| 后端 | 完整流程耗时 / s | 相对 ANTs 加速比 |
| --- | ---: | ---: |
| CUDA FP32 | **6.10** | **86.0×** |
| CPU FP32 | **63.39** | **8.27×** |
| CPU FP64 | **67.76** | **7.92×** |
| ANTs FP32 | 524.23 | — |
| ANTs FP64 | 536.38 | — |

进程内直接调用配准 API（不含进程启动与 NIfTI 读写）在 16 线程下的耗时分别为：CUDA **3.38 s**（流水线 3.233 s + QA 0.056 s + 回传 0.090 s）、CPU FP32 **58.40 s**、CPU FP64 **69.51 s**；10 线程下 CPU FP32 为 **68.68 s**、CPU FP64 为 **66.97 s**。输出默认使用 Python gzip level 0 每文件单线程写出。

[v0.4.0 CLI 数据](../assets/benchmarks/v0.4.0-windows-cli-16t.json) · [v0.4.0 16 线程 API 数据](../assets/benchmarks/v0.4.0-windows-bench-16t.json) · [v0.4.0 10 线程 API 数据](../assets/benchmarks/v0.4.0-windows-bench-10t.json) · [Windows ANTs 基线](../assets/benchmarks/windows-native-16t.json) · [Windows 质量结果](validation.md#windows-原始-mri-结果)

## Linux CUDA 与 CPU，32 线程

Fast ANTs v0.4.0，Linux x86-64；双路 Xeon Gold 6230（40 物理核心 / 80 逻辑 CPU）、RTX 2080 Ti（11 GiB 显存）。标准对比使用 32 线程（BLAS/OMP 设为 1）；CuPy 14.2.0、ANTs 2.6.5.dev1。

| 后端 | 线程数 | 完整流程耗时 / s | 相对 ANTs 加速比 |
| --- | ---: | ---: | ---: |
| CUDA FP32 | 32 | **5.33** | **62.7×** |
| CPU FP32 | 32 | **36.54** | **9.15×** |
| CPU FP64 | 32 | **37.20** | **10.7×** |
| CPU FP32（绑定物理核 `0-39`） | 40 | **31.72** | **10.5×** |
| CPU FP64（绑定物理核 `0-39`） | 40 | **29.72** | **13.3×** |
| ANTs FP32 | 32 | 334.32 | — |
| ANTs FP64 | 32 | 396.34 | — |

40 核测试绑定两颗 CPU 的全部 40 个物理核心（不使用超线程），体现完整多核扩展能力。输出通过 `pigz`（每文件双线程，gzip level 0）写出。

[v0.4.0 Linux 数据](../assets/benchmarks/v0.4.0-linux-cli-32t.json) · [Linux ANTs 基线](../assets/benchmarks/linux-native-32t.json) · [Linux 质量结果](validation.md#linux-原始-mri-结果)

## macOS Metal 与 CPU，10 线程

Fast ANTs v0.4.0，macOS 27.2.1 arm64；Apple M5（Mac17,3，10 核）。配准使用 10 线程；MLX 0.32.4、ANTs 2.6.5。

| 后端 | 完整流程耗时 / s | 相对 ANTs 加速比 |
| --- | ---: | ---: |
| Metal FP32 | **14.28** | **35.5×** |
| CPU FP32 | **40.00** | **12.7×** |
| CPU FP64 | **53.59** | **9.44×** |
| ANTs FP32 | 507.48 | — |
| ANTs FP64 | 505.85 | — |

在已预热编译缓存及系统文件页缓存下于独立进程中顺序测得。

[v0.4.0 macOS 数据](../assets/benchmarks/v0.4.0-macos-cli-10t.json) · [macOS ANTs 基线](../assets/benchmarks/v0.1.0-native.json) · [macOS 质量结果](validation.md#macos-原始-mri-结果)

## 配准参数

| 阶段 | 度量 | 最大迭代次数 | 降采样因子 | 图像平滑 / vox |
| --- | --- | --- | --- | --- |
| Rigid | Mattes MI，32 bins | 1000×500×250×100 | 8×4×2×1 | 3×2×1×0 |
| Affine | Mattes MI，32 bins | 1000×500×250×100 | 8×4×2×1 | 3×2×1×0 |
| SyN | 局部 CC，半径 2 | 100×70×50×20 | 8×4×2×1 | 3×2×1×0 |

采用稠密采样，随机种子 20261022；SyN 步长 0.2、更新场方差 3、总场方差 0；收敛阈值 1e-6，窗口 10；关闭 winsorization 和直方图匹配。

## 复现方法

按[验证工具说明](../../validation/README.zh-CN.md)准备好公开 IXI 数据后，在项目根目录运行一次 CPU FP32 测量：

```bash
python -B validation/benchmarks/measure_fp32_pipeline.py \
  --source src --config src/fast_ants/presets/brain-syn.json \
  --case ixi002_to_ixi012 --resolution native --threads 10 \
  --engine cpu --warmups 0 --repeats 1 \
  --output validation/reports/native-cpu-fp32
```

在 Apple Silicon macOS 上测量 Metal 时改为 `--engine metal` 并指定新的输出目录；若缓存为空，首次编译耗时会计入结果。[验证工具](../../validation/README.zh-CN.md)同样支持 CPU FP64、官方 ANTs、重复测量及性能剖析。

### Windows 复现方法

完成 [Windows 安装](installation.md#windows-powershell)后，在项目根目录运行以下命令（将 `--ants-registration` 指向本机 `antsRegistration.exe`，并使用新的输出目录）：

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

脚本会分别记录空缓存和预热缓存的运行耗时，并保留输出文件供最后一步独立质量评估使用。
