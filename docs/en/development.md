# Development guide

[English](development.md) · [简体中文](../zh-CN/development.md) · [Documentation](index.md)

## Setup

```bash
python -m pip install -e '.[test,build]'
# Optional Metal dependencies:
python -m pip install -e '.[metal]'
# Optional CUDA dependencies (CUDA 12.x; use .[cuda13] for CUDA 13.x):
python -m pip install -e '.[cuda]'
```

Fast ANTs uses NumPy for arrays, NiBabel for image I/O, Numba for CPU kernels, MLX for Metal kernels, and CuPy for CUDA kernels. See [Installation](installation.md) for conda environments and [Architecture](architecture.md) for module layout.

## Adding or modifying an operator

Place backend-specific implementations under the matching backend and stage, keeping shared image types, configuration, and host-side optimization in `core` or `pipeline`. Use explicit array dtypes and document array layout, physical units, interpolation rules, and out-of-bounds behavior.

- **CPU**: compile hot loops in Numba `nopython` mode, parallelize independent work, and merge reductions in a deterministic, numerically stable order.
- **GPU (Metal / CUDA)**: keep intermediate arrays on the device, fuse related passes, reuse buffers, and limit host reads to small control values and final outputs.
- **Buffer ownership**: internal workspaces may be reused within a registration call or level, but arrays returned to callers or passed to callbacks must remain independent copies.
- **Lazy GPU imports**: keep CPU modules importable without MLX or CuPy, and avoid triggering extra GPU synchronization for logging.

See [Implementation optimizations](optimizations.md) for patterns used in existing kernels.

## Testing

Use the test runner to select suites or individual files:

```bash
python -B scripts/maintenance/run_tests.py --suite contracts
python -B scripts/maintenance/run_tests.py --suite cpu-fp64 --pattern test_fields.py
python -B scripts/maintenance/run_tests.py --suite cpu-fp32 --pattern test_gaussian_sections32.py
python -B scripts/maintenance/run_tests.py --suite cpu --list
```

`cpu` is the default suite (covering core, interface, FP64, and FP32 tests). Run GPU suites on matching hardware:

```bash
# Apple Silicon macOS
python -B scripts/maintenance/run_tests.py --suite metal --pattern test_metal_cc_window32.py

# NVIDIA GPU (or set FAST_ANTS_TEST_CUDA=1 for direct pytest runs)
python -B scripts/maintenance/run_tests.py --suite cuda
```

When adding numerical tests, cover boundary voxels, constant images, invalid values, anisotropic spacing, oblique grids, and large origins with small displacements. Validate individual operators against small references before testing full registrations, and check [registration quality metrics](validation.md) when modifying optimizers, reductions, or field updates.

## Profiling

The [validation tools](../../validation/README.md) support operator profiling, end-to-end timing, and saved-output evaluation. Hold inputs, parameters, precision, and thread counts fixed when comparing runs, warm up JIT kernels before repeated timing, synchronize GPU work before stopping timers, and separate image I/O from compute when profiling individual stages.

Run checks proportional to the change: documentation edits need Markdown lint and link checks, while numerical edits need targeted operator and quality tests.

## Documentation and packaging

Keep English and Simplified Chinese documentation synchronized (commands, defaults, filenames, and mathematical notation). Runtime logs and CLI messages are in English.

Use fenced `math` blocks for display equations and `$...$` for inline math (with a space between inline math and adjacent Chinese text or punctuation). Use `\mathrm{...}` for upright labels and function names.

```bash
npx --yes markdownlint-cli2@0.23.2
python -B scripts/maintenance/check_markdown_links.py
python -m build
```

Markdown lint requires Node.js and follows `.markdownlint-cli2.jsonc`. Before releasing, verify that the built wheel bundles all `.metal` and `.cuh` kernel sources (including `common.metal`, `common.cuh`, and each backend submodule's `kernels/` files) together with the preset JSON files, excludes MRI datasets, generated outputs, and caches, and retains [NOTICE](../../licenses/NOTICE.md) and upstream license files.
