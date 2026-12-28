# 测试与质量评估

[English](../en/validation.md) · [简体中文](validation.md) · [文档](index.md)

以下原始 MRI 评估均基于同一对 256×256×150 IXI 图像。各引擎保存的变换在计时结束后由统一的 CPU FP64 采样器重新应用。前景区域为固定图像中强度高于最小值加上 5% 强度范围的 3,236,832 个体素，地标误差取 4 组手动标注对应点的平均距离。配准前前景 NCC 为 0.171354，平均地标误差为 21.4895 mm。

在所有平台与引擎的结果中，重采样图像和位移场均为有限值且与固定网格对齐，正向和逆向位移场的 Jacobian 行列式全部为正（非正体素数为 0）。Linux 32 线程与 macOS Metal 的 NCC 与地标误差取两次运行中位数，Linux 40 物理核心与 macOS CPU 为单次测量值；Jacobian 最小值取全部运行与双向场的最小值，逆一致性 RMS 取全部运行与两个复合方向的最大值。

## Windows 原始 MRI 结果

16 线程 Windows [CLI](../assets/benchmarks/v0.4.0-windows-cli-16t.json) 与 [API](../assets/benchmarks/v0.4.0-windows-bench-16t.json) 形变与图像相关性指标：

| 引擎（16 线程） | 全图 NCC（API） | CLI 最小 Jacobian | API 最小 Jacobian | API 逆一致性 RMS（正向∘逆向 / 逆向∘正向）/ mm |
| --- | ---: | ---: | ---: | ---: |
| CUDA FP32 | 0.917684 | 0.161241 | 0.164228 | 0.023117 / 0.021225 |
| CPU FP32 | 0.917750 | 0.161002 | 0.162947 | 0.023288 / 0.021405 |
| CPU FP64 | 0.917602 | 0.170426 | 0.163616 | 0.022419 / 0.022073 |

[16 线程 Windows 保存结果评估](../assets/benchmarks/windows-native-16t.json)（各引擎两次）的前景 NCC 与地标配准精度：

| 引擎 | 前景 NCC | 平均地标误差 / mm | 双向最小 Jacobian | 最大逆一致性 RMS / mm |
| --- | ---: | ---: | ---: | ---: |
| CUDA FP32 | 0.664377 | 1.4347 | 0.161298 | 0.023652 |
| CPU FP32 | 0.664385 | 1.4345 | 0.161414 | 0.023654 |
| CPU FP64 | 0.664417 | 1.4345 | 0.161804 | 0.023478 |
| ANTs FP32 | 0.664393 | 1.4346 | 0.161264 | 0.023664 |
| ANTs FP64 | 0.663937 | 1.4336 | 0.163237 | 0.023333 |

逐次运行数据与完整环境记录：[Windows CLI](../assets/benchmarks/v0.4.0-windows-cli-16t.json) · [Windows 16 线程 API](../assets/benchmarks/v0.4.0-windows-bench-16t.json) · [Windows 10 线程 API](../assets/benchmarks/v0.4.0-windows-bench-10t.json) · [已保存结果评估](../assets/benchmarks/windows-native-16t.json)。

## Linux 原始 MRI 结果

[Linux 基准](performance.md#linux-cuda-与-cpu32-线程)（32 线程取两次运行中位数，40 物理核心为单次运行）：

| 引擎 | 线程数 | 前景 NCC | 平均地标误差 / mm | 双向最小 Jacobian | 最大逆一致性 RMS / mm |
| --- | ---: | ---: | ---: | ---: | ---: |
| CUDA FP32 | 32 | 0.664380 | 1.4339 | 0.161080 | 0.023665 |
| CPU FP32 | 32 | 0.662967 | 1.4190 | 0.164122 | 0.023063 |
| CPU FP64 | 32 | 0.664417 | 1.4345 | 0.161804 | 0.023478 |
| CPU FP32 (`0-39`) | 40 | 0.664386 | 1.4417 | 0.160985 | 0.024234 |
| CPU FP64 (`0-39`) | 40 | 0.664417 | 1.4345 | 0.161804 | 0.023478 |
| ANTs FP32 | 32 | 0.663660 | 1.4293 | 0.161125 | 0.023659 |
| ANTs FP64 | 32 | 0.663937 | 1.4336 | 0.163237 | 0.023333 |

逐次运行数据与环境记录见：[Linux 数据](../assets/benchmarks/v0.4.0-linux-cli-32t.json) · [Linux ANTs 基线](../assets/benchmarks/linux-native-32t.json)。

## macOS 原始 MRI 结果

[10 线程 macOS 基准](performance.md#macos-metal-与-cpu10-线程)（v0.6.0；Metal FP32 取两次运行中位数，CPU 为单次运行）：

| 引擎 | 前景 NCC | 平均地标误差 / mm | 双向最小 Jacobian | 最大逆一致性 RMS / mm |
| --- | ---: | ---: | ---: | ---: |
| Metal FP32 | 0.662933 | 1.4250 | 0.163746 | 0.023104 |
| CPU FP32 | 0.664405 | 1.4365 | 0.161357 | 0.023664 |
| CPU FP64 | 0.664417 | 1.4345 | 0.161804 | 0.023478 |
| ANTs FP32 | 0.664369 | 1.4315 | 0.160959 | 0.023638 |
| ANTs FP64 | 0.664417 | 1.4345 | 0.161804 | 0.023478 |

Metal 的地标 RMS 和最大误差分别为 1.8631 和 3.3924 mm（ANTs FP32 为 1.8650 和 3.3914 mm），前景归一化均方误差为 0.013549（ANTs FP32 为 0.013509），正向与逆向 Jacobian 最小值分别为 0.163746 和 0.180254。全部 9,830,400 个网格点上的双向逆一致性统计如下：

| 复合顺序 | Metal RMS / mm | ANTs FP32 RMS / mm | Metal P99 / mm | ANTs FP32 P99 / mm | Metal 最大值 / mm | ANTs FP32 最大值 / mm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 正向场作用于逆向场之后 | 0.023104 | 0.023638 | 0.083687 | 0.085717 | 0.400917 | 0.409191 |
| 逆向场作用于正向场之后 | 0.021096 | 0.021935 | 0.078380 | 0.081582 | 0.472514 | 0.489421 |

逐点误差与运行记录见：[v0.6.0 macOS 数据](../assets/benchmarks/v0.6.0-macos-cli-10t.json) · [v0.4.0 macOS 数据](../assets/benchmarks/v0.4.0-macos-cli-10t.json) · [macOS ANTs 基线](../assets/benchmarks/v0.1.0-native.json)。

## 测试分组

自动化测试套件覆盖图像几何与 I/O、数值算子、优化器及端到端配准。CPU FP64 与 ANTs `--float 0` 对照，CPU FP32、Metal 和 CUDA 与 `--float 1` 对照。

```bash
python -B scripts/maintenance/run_tests.py --suite core
python -B scripts/maintenance/run_tests.py --suite cpu-fp64
python -B scripts/maintenance/run_tests.py --suite cpu-fp32
```

GPU 测试组需在对应硬件上运行：

```bash
# Apple Silicon macOS
python -B scripts/maintenance/run_tests.py --suite metal

# NVIDIA GPU（需安装 CuPy）
python -B scripts/maintenance/run_tests.py --suite cuda
```

可通过 `--pattern` 指定单个测试文件，完整分组见[测试说明](../../tests/README.zh-CN.md)。

## 数值测试

算子测试使用小规模数组与已知变换，检查插值、物理梯度、高斯平滑、局部统计、直方图导数、位移场复合与求逆，并覆盖图像边界、常量区域、大坐标原点和各向异性网格。

端到端测试通过已知位移的合成变换同时检验正向与逆向映射。由于不同后端的并行浮点归约顺序存在细微差异，跨后端比较重点验证算子数值精度与最终配准质量。

## 图像与地标对齐

已保存结果的评估工具在同一固定网格与前景掩膜上计算以下指标：

| 指标 | 含义 |
| --- | --- |
| 归一化互相关（NCC） | 重采样后的强度相似性，越大表示正相关性越强 |
| 归一化均方误差 | 强度归一化后的残差，越小表示越接近 |
| 目标配准误差（TRE） | 对应地标变换后的欧氏距离，单位毫米 |

设 $F$ 为固定图像， $W$ 为重采样到固定网格的移动图像，前景 NCC 定义为：

```math
\mathrm{NCC}_{\Omega} =
\frac{\sum_{i\in\Omega}(F_i-\bar{F})(W_i-\bar{W})}
{\sqrt{\sum_{i\in\Omega}(F_i-\bar{F})^2}\,
 \sqrt{\sum_{i\in\Omega}(W_i-\bar{W})^2}},
```

其中均值 $\bar{F}$ 和 $\bar{W}$ 均在固定图像前景区域上计算：

```math
\Omega = \{i\mid F_i \gt F_{\min}+0.05(F_{\max}-F_{\min})\}.
```

NCC 取值在 $-1$ 至 $1$ 之间，越接近 $1$ 表示正相关性越强。[评估工具](../../validation/quality/assess_saved_registration.py)在计算均方误差前会将图像强度线性归一化（不影响 NCC）；分母为零时记为 `null`。前景 NCC 是全前景评估指标，与 SyN 优化阶段使用的局部 CC 不同。

设固定图像地标为 `p_i`、移动图像地标为 `q_i`、固定到移动的映射为 `T`，则：

```math
\mathrm{TRE}_{\mathrm{RMS}}=\sqrt{\frac{1}{N}\sum_i\|T(p_i)-q_i\|^2}.
```

## 位移场质量

位移场 `u` 的空间 Jacobian 为 `J = I + ∇u`。内置质量检查分别统计正向和逆向非线性位移场的 Jacobian 最小值及非正体素数。

逆一致性衡量正逆映射复合后的残差：

```math
r(x)=\phi^{-1}(\phi(x))-x.
```

评估工具在有效区域内检查两个复合方向，报告毫米单位的 RMS、百分位数和最大残差，并确认所有位移场和重采样图像均为有限值。

## 评估数据

评估示例使用三份 256×256×150 IXI T1 图像（IXI002-Guys-0828、IXI012-HH-1211 与 IXI013-HH-1212），详见[输入信息](../../validation/sources/input-inventory.json)、[下载校验值](../../validation/sources/downloaded-files.json)与[数据来源](../../validation/sources/public-data.json)。

原始 IXI MRI 文件采用 CC BY-SA 3.0 许可（Zenodo 附加元数据采用 CC BY 4.0）。影像数据不包含在 Python 发行包中。

## 评估工具

[验证目录](../../validation/README.zh-CN.md)提供参考结果生成与已保存结果的评估脚本：

```bash
python -m validation.quality.assess_saved_registration --help
python -m validation.quality.run_float1_quality_matrix --help
```

与 ANTs 对比时，请保持输入图像、几何与缩放策略、阶段参数、插值、采样和精度一致。[质量评估配置](../../validation/configs/registration_quality_policy.json)列出了评估脚本执行的全部检查项。

## CUDA 检查

CUDA 算子与配准测试位于 `tests/cuda`（在 NVIDIA 硬件上通过 `--suite cuda` 或 `FAST_ANTS_TEST_CUDA=1` 运行），覆盖采样、滤波、Mattes 互信息、位移场运算、逆场停止条件、设备常驻状态、变换重应用以及原生 FP64 最终质量检查。
