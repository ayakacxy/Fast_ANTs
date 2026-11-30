# Usage

[English](usage.md) · [简体中文](../zh-CN/usage.md) · [Documentation](index.md)

## Command-line registration

The commands below work in both Bash and PowerShell (on Windows `.venv` installs, replace `fast_ants` with `.\.venv\Scripts\fast_ants.exe`). `python -m fast_ants` invokes the same CLI.

Register a moving image onto the fixed-image grid with CPU FP64:

```bash
fast_ants register fixed.nii.gz moving.nii.gz --output registration-cpu --backend cpu --precision fp64 --preset brain-syn --cpu-threads 10
```

Pass `--precision fp32` for CPU FP32. For NVIDIA CUDA, install the [CUDA dependencies](installation.md#cuda-environment) and run:

```bash
fast_ants register fixed.nii.gz moving.nii.gz --output registration-cuda --backend cuda --precision fp32 --preset brain-syn --cpu-threads 10
```

On Apple Silicon macOS with the `metal` extra installed, use `--backend metal --precision fp32`.

| Option | Default | Description |
| --- | --- | --- |
| `--backend` | `cpu` | Execution backend: `cpu`, `metal`, or `cuda` |
| `--precision` | `fp64` (CPU), `fp32` (Metal/CUDA) | Numerical precision |
| `--preset` | `brain-syn` | Bundled registration preset |
| `--config` | — | Path to a complete custom JSON configuration |
| `--cpu-threads`, `--threads` | Recipe value (`brain-syn`: 10) | Numba CPU worker count (also used for CPU-side work on Metal/CUDA) |
| `--geometry-policy` | `itk_scanner` | Input NIfTI geometry policy |
| `--scaling-policy` | `itk` | Input intensity scaling policy |
| `--verbose`, `-v` | On | Print English progress and diagnostic logs |
| `--quiet`, `-q` | Off | Suppress progress and verbose diagnostic logs |
| `--log-every` | 1 | GPU iteration logging interval |

- `--output` must point to a new directory.
- `--cpu-threads` (alias `--threads`) overrides the recipe's `threads` value and sets the Numba CPU worker count across all backends. GPU parallelism, image I/O, and gzip compression use separate settings.
- The `brain-syn` preset uses random seed 20261022.
- The default `itk_scanner` policy expects a scanner-anatomical sform. For standard NiBabel NIfTI handling, pass:

```bash
--geometry-policy nifti --scaling-policy nifti
```

See [Inputs and outputs](inputs-outputs.md) for geometry and coordinate conventions.

## Registration parameters

The `brain-syn` preset runs a four-level pyramid: rigid and affine stages using Mattes MI, followed by SyN using local CC. See [Registration configuration](../../configs/README.md) for all iteration counts, smoothing sigmas, shrink factors, and convergence thresholds.

To customize parameters, copy [the preset JSON](../../src/fast_ants/presets/brain-syn.json), edit it, and pass `--config`:

```bash
fast_ants register fixed.nii.gz moving.nii.gz --output registration-custom --backend cpu --precision fp64 --config my-recipe.json --cpu-threads 10
```

`--config` replaces the entire preset and is mutually exclusive with `--preset`. The CLI workflow uses dense sampling, linear interpolation, and unmasked images, with histogram matching, winsorization, and inverse-warped intensity output disabled.

## Python API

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

The Python API defaults to a two-level schedule; pass `LinearStage` and `SyNStage` objects to customize it. [examples/register_api.py](../../examples/register_api.py) shows how to run the full four-level `brain-syn` preset from Python.

For CPU FP64, passing `initial_transform` to `register` skips linear fitting and runs SyN directly. `register_metal` and `register_cuda` accept `verbose` (default `False`) and `log_every`.

### Public functions and types

| Group | Names |
| --- | --- |
| Images and transforms | `Grid`, `Image`, `RegistrationResult`, `AffineTransform`, `CompositeTransform`, `DisplacementField` |
| Image I/O | `load_image`, `load_images`, `save_image` |
| Transform I/O | `load_affine`, `save_affine`, `load_field`, `save_field`, `load_ants_transform_list` |
| Sampling and resampling | `apply_image`, `sample_image`, `transform_to_field` |
| Registration | `LinearStage`, `SyNStage`, `register_linear`, `register`, `register32`, `register_metal`, `register_cuda` |

See [Inputs and outputs](inputs-outputs.md) for transform direction and array layout.

## Logging

Runtime logs are in English. CLI progress and diagnostic logging are enabled by default (`--verbose` is kept for compatibility); pass `--quiet` to suppress them in both the terminal and `console.log` while still recording errors.

In interactive terminals, Metal and CUDA display a `tqdm` progress bar per pyramid level showing `metric`, `conv`, and `valid` (plus `lr`, `gamma`, and `ls_eval` when available), along with the stop reason on completion. When output is redirected—and in `console.log`—diagnostics are written as plain text without terminal control sequences.

Diagnostic rows follow this format:

```text
DIAGNOSTIC,Iteration,metricValue,convergenceValue,ITERATION_TIME_INDEX,SINCE_LAST,validPoints,learningRate,gamma,lineSearchEvaluations
```

`ITERATION_TIME_INDEX` is elapsed time within the current level, and `SINCE_LAST` is the duration since the previous iteration. `--log-every N` logs the first, every Nth, and final GPU iteration while keeping the interactive bar updated on every iteration.

## Gzip output

To speed up saving large floating-point NIfTI volumes, compatible scalar images and displacement fields default to uncompressed gzip (`level 0`). The decoded headers and voxel values are identical, though files on disk are larger. Set `FAST_ANTS_GZIP_LEVEL` (0–9) to enable compression:

```powershell
# PowerShell
$env:FAST_ANTS_GZIP_LEVEL = "1"
fast_ants register fixed.nii.gz moving.nii.gz --output registration-compressed --backend cpu --precision fp64 --preset brain-syn --cpu-threads 10
```

```bash
# Bash (Linux / macOS)
FAST_ANTS_GZIP_LEVEL=1 fast_ants register fixed.nii.gz moving.nii.gz \
  --output registration-compressed --backend cpu --precision fp64 \
  --preset brain-syn --cpu-threads 10
```

`FAST_ANTS_GZIP_BACKEND` controls the gzip writer: `auto` (default) uses `pigz` with two workers per file when installed, `gzip` forces Python's standard library, and `pigz` requires `pigz` on `PATH`. Unsupported layouts fall back to NiBabel's writer. The CLI records the active writer, level, and worker count in `run.json`.

## Output and errors

The CLI writes transforms, the warped image, configuration, iteration history, quality summaries, `run.json`, and `console.log` into the output directory (see [Inputs and outputs](inputs-outputs.md)).

Invalid arguments, missing files, unsupported image geometry, or an unavailable GPU device exit with an error rather than falling back to CPU. Logs from failed runs remain in the output directory; use a fresh directory when retrying.
