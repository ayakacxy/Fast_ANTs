# Architecture

[English](architecture.md) · [简体中文](../zh-CN/architecture.md) · [Documentation](index.md)

Fast ANTs separates shared image geometry, configuration, and host-side optimization from backend-specific CPU, Metal, and CUDA operators. Each backend is organized by registration stage.

## Source layout

```text
src/fast_ants/
├── _kernels.py           # Packaged .cuh / .metal kernel source loader
├── api.py, cli.py, progress.py
├── core/                 # Images, grids, transforms, configuration, results
├── io/                   # NIfTI and transform I/O
├── pipeline/             # Pyramids, sampling plans, linear models, optimizers
├── backends/
│   ├── cpu/
│   │   ├── common/
│   │   ├── fp64/
│   │   └── fp32/
│   ├── cuda/             # CuPy runtime, standalone kernels/*.cuh, registration stages
│   └── metal/
│       ├── runtime.py, types.py, ops.py, kernels/*.metal
│       ├── registration.py, linear.py, syn.py
│       ├── images.py, filtering.py, preparation.py
│       ├── metrics/mattes/  # Python wrappers + kernels/*.metal
│       ├── metrics/cc/      # Python wrappers + kernels/*.metal
│       └── fields/          # Python wrappers + kernels/*.metal
├── quality/
└── presets/
```

| Module | Main responsibility |
| --- | --- |
| `core` | Grid geometry, image and field data structures, transforms, stage options, and result types |
| `io` | Scalar image, vector field, and affine I/O; chunked NIfTI writing |
| `pipeline` | Shared pyramids, sampling plans, and FP64/FP32 linear models and optimizers |
| `backends/cpu/fp64` | Double-precision registration stages and Numba kernels |
| `backends/cpu/fp32` | Single-precision registration stages and Numba kernels |
| `backends/cpu/common` | Shared CPU geometry and reduction helpers |
| `backends/metal` | Single-precision Metal kernels and GPU scheduling |
| `backends/cuda` | CuPy device arrays, CUDA kernels, registration, and FP64 final quality checks |
| `quality` | Image/field quality metrics and output validation |
| `progress` | English stage and iteration logging |
| `presets` | Bundled registration presets |

## Registration pipeline

`api.py` exposes the public registration, I/O, and transform functions. `cli.py` loads a preset or custom configuration, selects the backend, and records run metadata. Each registration follows five steps:

1. Load image geometry and voxel arrays; initialize the linear transform.
2. Build image pyramids and optimize rigid and affine stages.
3. Resample the four-field SyN state across pyramid levels and iteratively update it.
4. Compose the final forward and inverse maps and resample the moving image.
5. Compute output quality summaries and write transforms, images, and logs.

Backend entry points live in [CPU FP64](../../src/fast_ants/backends/cpu/fp64/registration.py), [CPU FP32](../../src/fast_ants/backends/cpu/fp32/registration.py), [Metal](../../src/fast_ants/backends/metal/registration.py), and [CUDA](../../src/fast_ants/backends/cuda/registration.py). Their mathematical stages are detailed in [Registration algorithms](algorithms.md).

## Shared geometry and optimization

`core/types.py` defines images and grids, while `core/fields.py` and `core/state.py` represent displacement fields and the SyN state. Small matrix algebra and scalar helpers live in `core/linalg.py` and `core/arithmetic32.py` / `arithmetic64.py`.

CPU FP32, Metal, and CUDA share the FP32 linear models and optimizer in `pipeline`, offloading voxel-scale work to the active backend. GPU backends are imported lazily on call, keeping CPU-only installations free of MLX and CuPy dependencies.

## CPU operators

Numba compiles sampling, finite differences, filtering, metrics, and field operations into native multithreaded code, parallelizing over independent rows, slices, sample blocks, or filter lines. Each registration level reuses its own scratch buffers internally while returning independent copies to callers and callbacks.

Source: [CPU FP64](../../src/fast_ants/backends/cpu/fp64), [CPU FP32](../../src/fast_ants/backends/cpu/fp32), and [shared CPU helpers](../../src/fast_ants/backends/cpu/common).

## Metal operators

[`MetalContext`](../../src/fast_ants/backends/metal/runtime.py) manages custom Metal kernel compilation (loading standalone `.metal` sources from each submodule's `kernels/` package via `_kernels.py`), dispatch, device arrays, asynchronous submission, and host/device transfers. [Device types](../../src/fast_ants/backends/metal/types.py) pair arrays with `Grid` metadata, and [`MetalOps`](../../src/fast_ants/backends/metal/ops.py) combines image, CC, field, and SyN operations.

Mattes MI is split into sampling, histogram construction, derivatives, and GPU finalization. Local CC provides short-window, shared-memory tiled, and general neighbourhood paths. Images and fields remain on the GPU throughout registration, with the host handling small geometry calculations and optimizer decisions; final arrays are downloaded for output writing and CPU quality checks.

See [Implementation optimizations](optimizations.md) for kernel-level details.

## CUDA operators and registration

[`CUDAContext`](../../src/fast_ants/backends/cuda/runtime.py) manages CuPy device arrays, custom CUDA kernel compilation (loading standalone `.cuh` sources from each submodule's `kernels/` package via `_kernels.py`) and dispatch, synchronization, and host/device transfers. [Device types](../../src/fast_ants/backends/cuda/types.py) pair contiguous FP32 images and fields with shared `Grid` metadata, and [`CUDAImageOps`](../../src/fast_ants/backends/cuda/images.py) handles uploads/downloads, normalization, trilinear/nearest-neighbour sampling, and physical gradients.

[`CUDAOps`](../../src/fast_ants/backends/cuda/ops.py) and [`register_cuda`](../../src/fast_ants/backends/cuda/registration.py) run Gaussian filtering, Mattes MI, paired local CC, field composition, and field inversion in FP32 on the GPU while keeping small geometry matrices, filter coefficients, and optimizer controls on the CPU (in FP64 where needed). `common.cuh` matches the FP32 sampling support and boundary rules.

Final field quality checks promote FP32 fields to native FP64 on the GPU to compute Jacobians, finiteness checks, and exact percentiles, downloading only the bounded summaries along with the final fields and warped image.

See [Development guide](development.md) and [Roadmap](roadmap.md) for testing and upcoming work.
