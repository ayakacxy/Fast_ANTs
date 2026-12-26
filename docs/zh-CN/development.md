# 开发指南

[English](../en/development.md) · [简体中文](development.md) · [文档](index.md)

## 环境配置

```bash
python -m pip install -e '.[test,build]'
# 可选 Metal 依赖：
python -m pip install -e '.[metal]'
# 可选 CUDA 依赖（CUDA 12.x；CUDA 13.x 请用 .[cuda13]）：
python -m pip install -e '.[cuda]'
```

项目使用 NumPy 管理数组、NiBabel 读写图像、Numba 编译 CPU 内核、MLX 调度 Metal 内核、CuPy 调度 CUDA 内核。conda 环境配置见[安装说明](installation.md)，源码结构见[代码结构](architecture.md)。

## 添加或修改算子

将后端相关实现放入对应的后端与阶段目录，共用的图像类型、配置和 CPU 端优化器留在 `core` 或 `pipeline`。请显式指定数组 dtype，并写明数组布局、物理单位、插值规则及越界处理方式。

- **CPU**：核心循环使用 Numba `nopython` 模式编译，并行处理独立任务，并以确定且数值稳定的顺序合并归约结果。
- **GPU（Metal / CUDA）**：中间数组尽量常驻显存，融合相邻步骤、复用缓冲区，CPU 端仅回读少量控制量与最终结果。
- **缓冲区所有权**：配准内部可按调用或金字塔层级复用工作区，但返回给调用方或传入回调的数组必须是独立副本。
- **延迟导入 GPU 库**：保持 CPU 模块在不安装 MLX 或 CuPy 时可正常导入，日志输出不引入额外 GPU 同步。

现有实现模式见[优化实现](optimizations.md)。

## 测试

使用测试运行器按分组或文件名执行测试：

```bash
python -B scripts/maintenance/run_tests.py --suite contracts
python -B scripts/maintenance/run_tests.py --suite cpu-fp64 --pattern test_fields.py
python -B scripts/maintenance/run_tests.py --suite cpu-fp32 --pattern test_gaussian_sections32.py
python -B scripts/maintenance/run_tests.py --suite cpu --list
```

默认 `cpu` 测试组包含基础功能、接口、FP64 和 FP32 测试。GPU 测试组在对应硬件上运行：

```bash
# Apple Silicon macOS
python -B scripts/maintenance/run_tests.py --suite metal --pattern test_metal_cc_window32.py

# NVIDIA GPU（直接运行 pytest 时需设置 FAST_ANTS_TEST_CUDA=1）
python -B scripts/maintenance/run_tests.py --suite cuda
```

编写数值测试时，注意覆盖图像边界、常量图像、无效值、各向异性间距、倾斜网格以及大坐标原点下的小位移。先用小规模参考验证单个算子，再测试完整配准；改动优化器、归约或位移场更新时，结合[配准质量指标](validation.md)复核结果。

## 性能分析

[验证工具](../../validation/README.zh-CN.md)支持算子剖析、完整流程计时和已保存结果评估。对比测试时应固定输入、参数、精度与线程数，重复计时前先预热 JIT 内核，GPU 计时结束前务必同步，剖析单阶段时将图像 I/O 与计算分开统计。

按改动范围运行相应检查：纯文档修改只需执行 Markdown 格式与链接检查，数值代码改动则需要针对性的算子与质量测试。

## 文档与打包

中英文文档同步维护，命令、默认值、文件名和数学符号保持一致；运行日志与 CLI 消息统一使用英文。

独立公式使用 `math` 代码围栏，行内公式使用 `$...$`（与相邻中文文字或标点之间留一个空格），正体标签和函数名使用 `\mathrm{...}`。

```bash
npx --yes markdownlint-cli2@0.23.2
python -B scripts/maintenance/check_markdown_links.py
python -m build
```

Markdown 格式检查依赖 Node.js，规则定义在 `.markdownlint-cli2.jsonc`。打包发布前请确认 wheel 包含全部 `.metal` 与 `.cuh` 内核源码（含 `common.metal`、`common.cuh` 及各后端子模块 `kernels/` 目录下的内核文件）和预设 JSON，不含影像数据、生成结果与缓存，且完整保留 [NOTICE](../../licenses/NOTICE.zh-CN.md) 与上游许可证文件。
