# Roadmap

[English](roadmap.md) · [简体中文](../zh-CN/roadmap.md) · [Documentation](index.md)

## Supported features

- 3D rigid, affine, and standard greedy SyN registration.
- Mattes mutual information for linear stages and local normalized cross-correlation for SyN.
- Multithreaded Numba CPU (FP64/FP32), Apple Metal FP32, and NVIDIA CUDA FP32 backends (CUDA computes final field quality checks in native FP64 on the device).
- Multiresolution image pyramids, fused sampling/metric/filtering kernels, CUDA Graph capture, and ANTs-compatible affine and displacement-field I/O.
- Command-line and Python interfaces, JSON presets, and English progress logs.

Benchmarks on Windows, Linux, and macOS are reported in [Performance measurements](performance.md) and [Testing and quality assessment](validation.md).

## Upcoming: quality assessment and batch processing

Current validation focuses on brain MRI. Planned priorities, in order:

### 1. Multi-case quality assessment

Evaluate Fast ANTs across standard manually labelled datasets (paired ANTs comparisons are already covered by the published single-pair benchmarks):

- Build a reproducible case list from public labelled datasets such as [LPBA40](https://loni.usc.edu/research/atlases), spanning varied image orientations, voxel spacings, and acquisition settings.
- Warp moving labels onto fixed space and report label Dice, NCC, landmark error (where available), Jacobian statistics, failure rate, and runtime distributions (separating cold-start and cached runs), with full input provenance and software versions.

### 2. Environment diagnostics and automated tests

- Add `fast_ants doctor` to verify Python, dependencies, and GPU device availability, and run a quick smoke computation on the selected CPU, CUDA, or Metal backend.
- Automate standard wheel installation, CLI checks, and small CPU registrations across Windows, Linux, and macOS, with GPU checks on matching hardware.

### 3. Batch registration

- Add a case-list-driven batch CLI command with per-case outputs, continue-on-error behavior, resumable runs, and a run summary report.
- Reuse processes and compilation caches across cases while tracking total batch time, peak RAM, and peak VRAM, ensuring resumed batches match standalone runs within numerical tolerances.

## Later work

- Add CUDA FP64 registration and validate additional NVIDIA GPU architectures.
- Unify per-iteration logging across CPU, Metal, and CUDA backends.
- Profile metric evaluation, displacement-field operations, memory allocation, and GPU synchronization.
- Expand preset and Python API examples while keeping CLI and Python parameter handling consistent.
