# 输入与输出

[English](../en/inputs-outputs.md) · [简体中文](inputs-outputs.md) · [文档](index.md)

## 图像格式与坐标

输入为体素值有限的三维标量 NIfTI 图像。Fast ANTs 采用以下数组和坐标约定：

| 数据 | 布局或单位 |
| --- | --- |
| 标量图像数组 | `[z,y,x]` |
| 索引与物理坐标向量 | `[x,y,z]` |
| 物理坐标 | LPS，毫米 |
| 位移场数组 | `[3,z,y,x]`，LPS 分量，单位毫米 |

读取图像时会自动将 NIfTI 的 RAS+ 坐标转换为 LPS；空间单位为米或微米时会换算为毫米，缺失单位则按毫米处理并记录到元数据中。支持倾斜和各向异性网格，只要方向轴彼此正交（不支持剪切网格）。

给定索引向量 `i`、原点 `o`、方向矩阵 `D` 与体素间距矩阵 `S`，物理坐标为：

```math
x=o+DSi.
```

## 读取选项

`load_image` 和 `load_images` 默认使用 `geometry_policy="nifti"` 与 `scaling_policy="nifti"`；命令行默认使用 `itk_scanner` 与 `itk`，以与 ITK/ANTs 保持一致。

| 设置 | 行为 |
| --- | --- |
| `geometry_policy="nifti"` | 采用 NiBabel 默认仿射矩阵选择顺序（带编码的 sform、qform、默认矩阵） |
| `geometry_policy="itk_scanner"` | 要求存在 scanner-anatomical sform，归一化方向列向量并使用文件头体素间距 |
| `scaling_policy="nifti"` | 标准 NiBabel 强度缩放 |
| `scaling_policy="itk"` | ITK 兼容的标量转换，对受支持的带缩放整数输入包含 FP32 中间转换 |

对比不同运行结果时请保持读取选项一致。读取分割标签图像时，可传入合适的整数 `dtype` 以保留标签类型。

## 变换方向

`result.fixed_to_moving` 将固定空间的物理坐标映射到移动图像的采样位置：

```math
W(x)=M(T(x)),\qquad T:\Omega_F\rightarrow\Omega_M.
```

因此，`warped.nii.gz` 是重采样到固定图像网格上的移动图像。若要将移动空间中的点映射到固定空间，使用逆变换 `result.moving_to_fixed`。

记非线性映射为 `phi`、仿射变换为 `A`，完整的采样映射为 `T = A ◦ phi`。`CompositeTransform((first, second))` 先应用 `first` 再应用 `second`；求逆时会反转顺序并对每一部分分别求逆。逆向位移场通过迭代求解。

## 输出文件

| 文件 | 内容 |
| --- | --- |
| `affine.mat` | 仿射矩阵和中心参数 |
| `warp.nii.gz` | 固定网格上的正向非线性位移场 |
| `inverse-warp.nii.gz` | 逆向非线性位移场 |
| `warped.nii.gz` | 重采样到固定图像网格的移动图像 |
| `configuration.json` | 配准参数、后端、精度和坐标设置 |
| `history.json` | 阶段、层级、迭代指标与停止原因 |
| `quality.json` | 输出质量统计 |
| `console.log` | 命令行终端输出与诊断日志 |
| `run.json` | 命令行输入文件、校验哈希与运行配置 |

`console.log` 和 `run.json` 仅由命令行生成。Python 接口在传入 `output_directory` 时将结果写入磁盘，否则仅返回内存对象。

`run.json` 中的 `threads` 字段记录实际生效的 Numba CPU 工作线程数（来自 `--cpu-threads`、`--threads` 或预设配置）。

兼容布局的 NIfTI 输出默认采用无压缩 gzip（`level 0`），可通过 `FAST_ANTS_GZIP_LEVEL`（0–9）启用压缩（见[使用说明](usage.md#gzip-输出)）。

仿射变换支持读写 ANTs MAT-v4 与 ITK 文本格式。位移场以 `[x,y,z,1,3]` 布局存入 NIfTI（读取时也兼容 `[x,y,z,3]`）。虽然 NIfTI 头文件仿射矩阵采用 RAS 坐标，但位移向量分量仍保持为 LPS 毫米，与 ANTs/ITK 保持一致。

## 应用已保存的变换

```python
from fast_ants import load_image, load_ants_transform_list, apply_image, save_image

moving = load_image("moving.nii.gz")
fixed = load_image("fixed.nii.gz")
pull = load_ants_transform_list(["registration/warp.nii.gz", "registration/affine.mat"])
warped = apply_image(moving, fixed.grid, pull, interpolation="Linear")
save_image(warped, "reapplied.nii.gz")
```

强度图像请使用 `Linear` 插值，整数标签请使用 `NearestNeighbor` 插值。保存或重采样位移场时需保留其对应的网格信息。变换复合公式见[配准算法](algorithms.md)。
