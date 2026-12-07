# 性能测试

[English](../en/performance.md) · [简体中文](performance.md) · [文档](index.md)

所有基准测试均采用 [`brain-syn` 预设](#配准参数)，将 IXI012-HH-1211 配准到 IXI002-Guys-0828（256×256×150 T1 MRI）。加速比在同一硬件、相同精度下计算：FP32 对应官方 ANTs `--float 1`，FP64 对应 `--float 0`。

耗时记录完整进程时间，包括启动、模块导入、图像读取、刚体/仿射/SyN 配准、GPU 同步与回传、结果写出以及 Fast ANTs 内置质量检查（官方 ANTs 使用默认写出，不执行这项额外检查）。配准质量在计时结束后由同一 CPU FP64 采样器统一评估，详见[测试与质量评估](validation.md)。

所有引擎均在新进程中串行运行。Linux 32 线程对比先执行一次不计时的完整预热以生成 JIT 缓存，随后进行两轮正式测量并取中位数；Windows 与 macOS v0.4.0 CLI 测量均在已预热的编译缓存下各测一次（macOS 后端之间穿插 20–25 秒冷却间隔）。各平台官方 ANTs 基线均为同一硬件上的预编译 C++ 实测值。逐次耗时、软件版本及系统环境详见下方数据链接。

## Windows CUDA 与 CPU，16 线程

Fast ANTs v0.4.0，Windows 10/11；Intel Core i5-14400F（10 核 / 16 线程）、32 GB 内存、RTX 4060 Ti（8188 MiB 显存）。Numba 与 ITK 使用 16 线程（BLAS/OMP 设为 1）；CUDA 运行库 13.2、CuPy 14.2.0、原生 Windows ANTs 2.6.5 基线。

| 后端 | 完整流程耗时 / s | 相对 ANTs 加速比 | 相比 v0.3.0 |
| --- | ---: | ---: | ---: |
| CUDA FP32 | **6.10** | **86.0×** | -18.0%（原 7.43 s） |
| CPU FP32 | **63.39** | **8.27×** | -16.9%（原 76.29 s） |
| CPU FP64 | **67.76** | **7.92×** | -27.8%（原 93.88 s） |
| ANTs FP32（基线） | 524.23 | — | — |
| ANTs FP64（基线） | 536.38 | — | — |

进程内暖 API（`bench_windows.py`，Python 3.11.14、NumPy 2.3.0、Numba 0.64.0、CuPy 14.2.0）下，16 线程纯计算与 QA/回传耗时为：CUDA **3.379 s**（同步流水线 `3.233 s` + QA `0.056 s` + 回传 `0.090 s`）、CPU FP32 **58.402 s**、CPU FP64 **69.514 s**；10 线程下 CPU FP32 为 **68.682 s**，CPU FP64 为 **66.966 s**。作为冷启动参照，v0.3.0 清空编译缓存运行一次 CUDA 耗时 27.26 s。Fast ANTs 使用 Python gzip level 0 每文件单线程写入。

[v0.4.0 CLI 数据](../assets/benchmarks/v0.4.0-windows-cli-16t.json) · [v0.4.0 16 线程 API 数据](../assets/benchmarks/v0.4.0-windows-bench-16t.json) · [v0.4.0 10 线程 API 数据](../assets/benchmarks/v0.4.0-windows-bench-10t.json) · [v0.3.0 与 ANTs 基线](../assets/benchmarks/windows-native-16t.json) · [Windows 质量结果](validation.md#windows-原始-mri-结果)

## Linux CUDA 与 CPU，32 线程

Fast ANTs v0.4.0，Linux x86-64；双路 Xeon Gold 6230（40 物理核心 / 80 逻辑 CPU）、RTX 2080 Ti（11 GiB 显存）。标准对比使用 32 线程（BLAS/OMP 设为 1）；CuPy 14.2.0、ANTs 2.6.5.dev1 基线。

| 后端 | 线程数 | 完整流程耗时 / s | 相对 ANTs 加速比 | 相比 v0.2.0 |
| --- | ---: | ---: | ---: | ---: |
| CUDA FP32 | 32 | **5.33** | **62.7×** | -35.3%（原 8.24 s） |
| CPU FP32 | 32 | **36.54** | **9.15×** | -29.4%（原 51.79 s） |
| CPU FP64 | 32 | **37.20** | **10.7×** | -56.5%（原 85.58 s） |
| CPU FP32（绑物理核） | 40 (`0-39`) | **31.72** | **10.5×** | — |
| CPU FP64（绑物理核） | 40 (`0-39`) | **29.72** | **13.3×** | — |
| ANTs FP32（基线） | 32 | 334.32 | — | — |
| ANTs FP64（基线） | 32 | 396.34 | — | — |

32 线程数据取预热后两次新进程测量的中位数；40 核（`taskset -c 0-39`）为单次暖缓存运行，用以展示满物理核心扩展性。Fast ANTs 使用 `pigz`（每文件双线程，gzip level 0）写出。

[v0.4.0 Linux 数据](../assets/benchmarks/v0.4.0-linux-cli-32t.json) · [v0.2.0 与 ANTs 基线](../assets/benchmarks/linux-native-32t.json) · [Linux 质量结果](validation.md#linux-原始-mri-结果)

## macOS Metal 与 CPU，10 线程

Fast ANTs v0.4.0，macOS 27.2.1 arm64；Apple M5（Mac17,3，10 核）。配准使用 10 线程；MLX 0.32.4、ANTs 2.6.5 基线。

| 后端 | 完整流程耗时 / s | 相对 ANTs 加速比 | 相比 v0.1.0 |
| --- | ---: | ---: | ---: |
| Metal FP32 | **14.28** | **35.5×** | -6.9%（原 15.34 s） |
| CPU FP32 | **40.00** | **12.7×** | -6.0%（原 42.57 s） |
| CPU FP64 | **53.59** | **9.44×** | -11.3%（原 60.44 s） |
| ANTs FP32（基线） | 507.48 | — | — |
| ANTs FP64（基线） | 505.85 | — | — |

测量前已预热 Numba、Metal 编译缓存与系统文件页缓存，并在无风扇 Apple Silicon 各后端测量之间保留 20–25 s 冷却间隔。

[v0.4.0 macOS 数据](../assets/benchmarks/v0.4.0-macos-cli-10t.json) · [v0.1.0 与 ANTs 基线](../assets/benchmarks/v0.1.0-native.json) · [macOS 质量结果](validation.md#macos-原始-mri-结果)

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
