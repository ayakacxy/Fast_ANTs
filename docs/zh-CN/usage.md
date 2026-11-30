# 使用说明

[English](../en/usage.md) · [简体中文](usage.md) · [文档](index.md)

## 命令行配准

以下命令同时适用于 Bash 和 PowerShell（Windows `.venv` 环境请将 `fast_ants` 替换为 `.\.venv\Scripts\fast_ants.exe`）。`python -m fast_ants` 与之等价。

使用 CPU FP64 将移动图像配准到固定图像网格：

```bash
fast_ants register fixed.nii.gz moving.nii.gz --output registration-cpu --backend cpu --precision fp64 --preset brain-syn --cpu-threads 10
```

CPU FP32 只需改为 `--precision fp32`。使用 NVIDIA CUDA 时，先安装 [CUDA 依赖](installation.md#cuda-环境)，然后运行：

```bash
fast_ants register fixed.nii.gz moving.nii.gz --output registration-cuda --backend cuda --precision fp32 --preset brain-syn --cpu-threads 10
```

在 Apple Silicon macOS 上安装 `metal` 可选依赖后，使用 `--backend metal --precision fp32`。

| 选项 | 默认值 | 说明 |
| --- | --- | --- |
| `--backend` | `cpu` | 运行后端：`cpu`、`metal` 或 `cuda` |
| `--precision` | CPU 为 `fp64`，Metal/CUDA 为 `fp32` | 数值精度 |
| `--preset` | `brain-syn` | 内置配准预设 |
| `--config` | — | 自定义 JSON 配置文件路径 |
| `--cpu-threads`、`--threads` | 预设值（`brain-syn` 为 10） | Numba CPU 工作线程数（GPU 模式下仍用于 CPU 侧辅助运算） |
| `--geometry-policy` | `itk_scanner` | 输入 NIfTI 图像几何策略 |
| `--scaling-policy` | `itk` | 输入体素强度缩放策略 |
| `--verbose`、`-v` | 开启 | 输出英文进度与诊断日志 |
| `--quiet`、`-q` | 关闭 | 关闭进度与详细诊断日志 |
| `--log-every` | 1 | GPU 迭代诊断日志输出间隔 |

- `--output` 必须指向一个尚不存在的新目录。
- `--cpu-threads`（别名 `--threads`）用于覆盖配置中的 `threads` 值，在所有后端中控制 Numba CPU 线程数；GPU 并行度、图像读写和 gzip 压缩各自独立配置。
- `brain-syn` 预设默认使用随机种子 20261022。
- 默认的 `itk_scanner` 策略要求图像具备 scanner-anatomical sform。如需使用标准 NiBabel NIfTI 行为，添加：

```bash
--geometry-policy nifti --scaling-policy nifti
```

坐标与几何约定详见[输入与输出](inputs-outputs.md)。

## 配准参数

`brain-syn` 预设采用四层分辨率金字塔：先用 Mattes 互信息依次完成刚体和仿射配准，再用局部 CC 执行 SyN 配准。各层迭代次数、平滑参数、降采样因子与收敛阈值见[配准参数](../../configs/README.zh-CN.md)。

如需自定义参数，复制[预设 JSON](../../src/fast_ants/presets/brain-syn.json)修改后通过 `--config` 传入：

```bash
fast_ants register fixed.nii.gz moving.nii.gz --output registration-custom --backend cpu --precision fp64 --config my-recipe.json --cpu-threads 10
```

`--config` 会完整替换预设，与 `--preset` 互斥。命令行模式固定采用稠密采样、线性插值和无掩膜输入，并关闭直方图匹配、winsorization 以及逆向重采样图像输出。

## Python 接口

```python
from fast_ants import load_images, register, register32, register_metal, register_cuda

fixed, moving = load_images(
    ("fixed.nii.gz", "moving.nii.gz"),
    geometry_policy="itk_scanner",
    scaling_policy="itk",
)
result = register(fixed, moving, output_directory="registration-fp64")
# result = register32(fixed, moving, output_directory="registration-fp32")
# result = register_metal(fixed, moving, output_directory="registration-metal", verbose=True, log_every=1)
# result = register_cuda(fixed, moving, output_directory="registration-cuda", verbose=True, log_every=1)
warped = result.warped
pull = result.fixed_to_moving
```

Python 接口默认使用两层分辨率，可通过 `LinearStage` 和 `SyNStage` 自定义各阶段参数。在 Python 中运行完整四层 `brain-syn` 预设的写法见 [examples/register_api.py](../../examples/register_api.py)。

在 CPU FP64 下，向 `register` 传入 `initial_transform` 可跳过线性阶段，直接执行 SyN 配准。`register_metal` 和 `register_cuda` 支持 `verbose`（默认 `False`）和 `log_every`。

### 公共函数与类型

| 分类 | 名称 |
| --- | --- |
| 图像与变换 | `Grid`, `Image`, `RegistrationResult`, `AffineTransform`, `CompositeTransform`, `DisplacementField` |
| 图像读写 | `load_image`, `load_images`, `save_image` |
| 变换读写 | `load_affine`, `save_affine`, `load_field`, `save_field`, `load_ants_transform_list` |
| 采样与重采样 | `apply_image`, `sample_image`, `transform_to_field` |
| 配准 | `LinearStage`, `SyNStage`, `register_linear`, `register`, `register32`, `register_metal`, `register_cuda` |

变换方向和数组布局见[输入与输出](inputs-outputs.md)。

## 日志

运行日志统一使用英文。命令行默认开启进度与诊断输出（`--verbose` 保留以兼容旧习惯）；传入 `--quiet` 可同时关闭终端和 `console.log` 中的进度与诊断信息，错误信息仍会保留。

在交互式终端下，Metal 和 CUDA 会为每个金字塔层级显示 `tqdm` 进度条，实时展示 `metric`、`conv`、`valid`（有记录时还包括 `lr`、`gamma`、`ls_eval`），并在结束时标明停止原因。重定向输出以及写入 `console.log` 时，日志自动转为不含终端控制字符的纯文本。

诊断行格式如下：

```text
DIAGNOSTIC,Iteration,metricValue,convergenceValue,ITERATION_TIME_INDEX,SINCE_LAST,validPoints,learningRate,gamma,lineSearchEvaluations
```

其中 `ITERATION_TIME_INDEX` 为当前层累计耗时，`SINCE_LAST` 为距上次迭代的耗时。`--log-every N` 控制每隔 N 次迭代记录一条 GPU 诊断日志（首尾迭代必定记录），交互式进度条仍会在每次迭代时实时刷新。

## Gzip 输出

为加快大型浮点 NIfTI 图像和位移场的写入速度，兼容布局的输出文件默认采用无压缩的 gzip（`level 0`）。解压后的文件头和体素数据完全一致，只是磁盘占用会大一些。可通过 `FAST_ANTS_GZIP_LEVEL`（0–9）开启压缩：

```powershell
# PowerShell
$env:FAST_ANTS_GZIP_LEVEL = "1"
fast_ants register fixed.nii.gz moving.nii.gz --output registration-compressed --backend cpu --precision fp64 --preset brain-syn --cpu-threads 10
```

```bash
# Bash（Linux / macOS）
FAST_ANTS_GZIP_LEVEL=1 fast_ants register fixed.nii.gz moving.nii.gz \
  --output registration-compressed --backend cpu --precision fp64 \
  --preset brain-syn --cpu-threads 10
```

`FAST_ANTS_GZIP_BACKEND` 控制写入后端：`auto`（默认）在系统装有 `pigz` 时以每文件双线程写入，`gzip` 强制使用 Python 标准库，`pigz` 要求 `PATH` 中存在 `pigz`。遇到不支持的布局时会自动回退到 NiBabel 默认写入器。实际使用的写入方式、压缩级别和线程数会记录在 `run.json` 中。

## 输出与错误处理

命令行会将变换、配准后图像、配置、迭代记录、质量报告、`run.json` 和 `console.log` 写入输出目录（详见[输入与输出](inputs-outputs.md)）。

参数错误、文件缺失、不支持的图像几何或 GPU 不可用时，程序会直接报错退出，不会自动回退到 CPU。失败运行的日志保留在原输出目录中，重试时请更换新的输出目录。
