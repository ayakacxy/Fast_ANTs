# 性能测试

[English](../en/performance.md) · [简体中文](performance.md) · [文档](index.md)

所有基准测试均采用 [`brain-syn` 预设](#配准参数)，将 IXI012-HH-1211 配准到 IXI002-Guys-0828（256×256×150 T1 MRI）。加速比在同一硬件、相同精度下计算：FP32 对应官方 ANTs `--float 1`，FP64 对应 `--float 0`。

耗时记录完整进程时间，包括启动、模块导入、图像读取、刚体/仿射/SyN 配准、GPU 同步与回传、结果写出以及 Fast ANTs 内置质量检查（官方 ANTs 使用默认写出，不执行这项额外检查）。配准质量在计时结束后由同一 CPU FP64 采样器统一评估，详见[测试与质量评估](validation.md)。

所有引擎均在新进程中串行运行。Windows 与 Linux 平台上，Fast ANTs 各后端先执行一次不计时的完整预热以生成 JIT 缓存，随后按相反顺序执行两轮正式测量并取中位数；官方 ANTs 为预编译 C++ 程序，直接运行。macOS 平台使用已有编译缓存各测一次。逐次耗时、软件版本及系统环境详见下方数据链接。

## Windows CUDA 与 CPU，16 线程

Fast ANTs v0.3.0，Windows 11；Intel Core i5-14400F（10 核 / 16 线程）、32 GB 内存、RTX 4060 Ti（8 GB 显存）。Numba 与 ITK 使用 16 线程（BLAS/OMP 设为 1）；CUDA 运行库 13.2、CuPy 14.2.0、原生 Windows ANTs 2.6.5。

| 后端 | 完整流程耗时 / s | 加速比 |
| --- | ---: | ---: |
| CUDA FP32 | 7.43 | 70.54× |
| CPU FP32 | 76.29 | 6.87× |
| CPU FP64 | 93.88 | 5.71× |
| ANTs FP32 | 524.23 | — |
| ANTs FP64 | 536.38 | — |

清空 CuPy、CUDA 驱动和 Numba 编译缓存目录后单独运行一次 CUDA，耗时 **27.26 s**。Fast ANTs 使用 Python gzip level 0 写出，每文件单线程写入。

[Windows 测试数据](../assets/benchmarks/windows-native-16t.json) · [Windows 质量结果](validation.md#windows-原始-mri-结果)

## Linux CUDA 与 CPU，32 线程

Fast ANTs v0.2.0，Linux x86-64；双路 Xeon Gold 6230（40 核 / 80 线程）、RTX 2080 Ti（11 GiB 显存）。配准使用 32 线程（BLAS/OMP 设为 1）；CuPy 14.2.0、ANTs 2.6.5.dev1。

| 后端 | 完整流程耗时 / s | 加速比 |
| --- | ---: | ---: |
| CUDA FP32 | 8.24 | 40.6× |
| CPU FP32 | 51.79 | 6.46× |
| CPU FP64 | 85.58 | 4.63× |
| ANTs FP32 | 334.32 | — |
| ANTs FP64 | 396.34 | — |

每次测量前先预读输入文件以预热系统文件缓存。Fast ANTs 使用 `pigz`（每文件双线程，gzip level 0）写出。测量前后采样的后台 CPU 占用率为 0.30%–2.52%。

[Linux 测试数据](../assets/benchmarks/linux-native-32t.json) · [Linux 质量结果](validation.md#linux-原始-mri-结果)

## macOS Metal 与 CPU，10 线程

Fast ANTs v0.1.0，macOS 27.0.1 arm64；Apple M5（Mac17,3，10 核）。配准使用 10 线程；MLX 0.32.4、ANTs 2.6.5。

| 后端 | 完整流程耗时 / s | 加速比 |
| --- | ---: | ---: |
| Metal FP32 | 15.34 | 33.1× |
| CPU FP32 | 42.57 | 11.9× |
| CPU FP64 | 60.44 | 8.37× |
| ANTs FP32 | 507.48 | — |
| ANTs FP64 | 505.85 | — |

SIMD 内核通过小规模算子预先编译。CPU FP32 运行期间触发了 1 次 Numba 磁盘缓存未命中（40 次命中、1 次未命中），编译时间已计入总耗时。

[macOS 测试数据](../assets/benchmarks/v0.1.0-native.json) · [macOS 质量结果](validation.md#macos-原始-mri-结果)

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
