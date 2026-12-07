# Testing and quality assessment

[English](validation.md) · [简体中文](../zh-CN/validation.md) · [Documentation](index.md)

The native MRI benchmarks below all register the same 256×256×150 IXI pair. Saved transforms from every engine are reapplied through a single CPU FP64 sampler after timing. Foreground NCC is evaluated over the 3,236,832 fixed-image voxels above the minimum intensity plus 5% of the intensity range, and landmark error averages distances across four manually marked corresponding points. Before registration, foreground NCC is 0.171354 and mean landmark error is 21.4895 mm.

Across all runs and backends, resampled images and displacement fields are finite and preserve the fixed grid, and every forward and inverse Jacobian determinant is strictly positive (zero nonpositive voxels). Linux 32-thread NCC and landmark values are medians of two runs; Linux 40-core and macOS v0.4.0 values are single runs. Reported Jacobian minima take the minimum across both directions and all runs, and inverse-consistency RMS maxima take the maximum across both composition orders and all runs.

## Native Windows MRI results

v0.4.0 Windows [CLI 16-thread runs](../assets/benchmarks/v0.4.0-windows-cli-16t.json) and [warm API benchmarks](../assets/benchmarks/v0.4.0-windows-bench-16t.json) verify zero nonpositive Jacobian voxels across all engines:

| Engine (v0.4.0, 16 threads) | Whole-volume NCC (API) | CLI min nonlinear Jacobian | API min nonlinear Jacobian | API IC RMS (fai / iaf) / mm |
| --- | ---: | ---: | ---: | ---: |
| CUDA FP32 | 0.917684 | 0.161241 | 0.164228 | 0.023117 / 0.021225 |
| CPU FP32 | 0.917750 | 0.161002 | 0.162947 | 0.023288 / 0.021405 |
| CPU FP64 | 0.917602 | 0.170426 | 0.163616 | 0.022419 / 0.022073 |

Saved-transform foreground NCC and landmark re-evaluation were not re-exported in the v0.4.0 Windows archive; reference v0.3.0 [16-thread Windows saved-output QA](../assets/benchmarks/windows-native-16t.json) (two runs per engine):

| Engine (v0.3.0 / baseline) | Foreground NCC | Mean landmark error / mm | Minimum forward or inverse Jacobian | Maximum inverse-consistency RMS / mm |
| --- | ---: | ---: | ---: | ---: |
| CUDA FP32 | 0.664377 | 1.4347 | 0.161298 | 0.023652 |
| CPU FP32 | 0.664385 | 1.4345 | 0.161414 | 0.023654 |
| CPU FP64 | 0.664417 | 1.4345 | 0.161804 | 0.023478 |
| ANTs FP32 | 0.664393 | 1.4346 | 0.161264 | 0.023664 |
| ANTs FP64 | 0.663937 | 1.4336 | 0.163237 | 0.023333 |

Per-run metrics and provenance: [v0.4.0 CLI](../assets/benchmarks/v0.4.0-windows-cli-16t.json) · [v0.4.0 16t API](../assets/benchmarks/v0.4.0-windows-bench-16t.json) · [v0.4.0 10t API](../assets/benchmarks/v0.4.0-windows-bench-10t.json) · [v0.3.0 summary](../assets/benchmarks/windows-native-16t.json).

## Native Linux MRI results

[Linux v0.4.0 benchmark](performance.md#linux-cuda-and-cpu-32-threads) (two runs per 32-thread engine, single run for 40 physical cores `taskset -c 0-39`, vs `v0.2.0` ANTs baselines):

| Engine | Threads | Foreground NCC | Mean landmark error / mm | Minimum forward or inverse Jacobian | Maximum inverse-consistency RMS / mm |
| --- | ---: | ---: | ---: | ---: | ---: |
| CUDA FP32 | 32 | 0.664380 | 1.4339 | 0.161080 | 0.023665 |
| CPU FP32 | 32 | 0.662967 | 1.4190 | 0.164122 | 0.023063 |
| CPU FP64 | 32 | 0.664417 | 1.4345 | 0.161804 | 0.023478 |
| CPU FP32 (`0-39`) | 40 | 0.664386 | 1.4417 | 0.160985 | 0.024234 |
| CPU FP64 (`0-39`) | 40 | 0.664417 | 1.4345 | 0.161804 | 0.023478 |
| ANTs FP32 | 32 | 0.663660 | 1.4293 | 0.161125 | 0.023659 |
| ANTs FP64 | 32 | 0.663937 | 1.4336 | 0.163237 | 0.023333 |

Per-run metrics and provenance: [v0.4.0 Linux summary](../assets/benchmarks/v0.4.0-linux-cli-32t.json) · [v0.2.0 & ANTs baseline](../assets/benchmarks/linux-native-32t.json).

## Native macOS MRI results

[10-thread macOS v0.4.0 benchmark](performance.md#macos-metal-and-cpu-10-threads) (single run per engine vs v0.1.0 ANTs baselines):

| Engine | Foreground NCC | Mean landmark error / mm | Minimum forward or inverse Jacobian | Maximum inverse-consistency RMS / mm |
| --- | ---: | ---: | ---: | ---: |
| Metal FP32 | 0.662933 | 1.4250 | 0.163746 | 0.023104 |
| CPU FP32 | 0.664234 | 1.4413 | 0.161197 | 0.024233 |
| CPU FP64 | 0.664417 | 1.4345 | 0.161804 | 0.023478 |
| ANTs FP32 | 0.664369 | 1.4315 | 0.160959 | 0.023638 |
| ANTs FP64 | 0.664417 | 1.4345 | 0.161804 | 0.023478 |

For v0.4.0 Metal, landmark RMS and maximum errors are 1.8631 and 3.3924 mm (ANTs FP32: 1.8650 and 3.3914 mm), normalized foreground MSE is 0.013549 (ANTs FP32: 0.013509), and forward/inverse Jacobian minima are 0.163746 and 0.180254. Inverse-consistency statistics across all 9,830,400 grid points:

| Composition order | Metal RMS / mm | ANTs FP32 RMS / mm | Metal P99 / mm | ANTs FP32 P99 / mm | Metal maximum / mm | ANTs FP32 maximum / mm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Forward after inverse | 0.023104 | 0.023638 | 0.083687 | 0.085717 | 0.400917 | 0.409191 |
| Inverse after forward | 0.021096 | 0.021935 | 0.078380 | 0.081582 | 0.472514 | 0.489421 |

Per-point errors and provenance: [v0.4.0 macOS data](../assets/benchmarks/v0.4.0-macos-cli-10t.json) · [v0.1.0 & ANTs baseline](../assets/benchmarks/v0.1.0-native.json).

## Test groups

Unit and integration tests cover image geometry and I/O, numerical operators, optimization, and end-to-end registration (310/310 tests passing on Apple Silicon macOS across `core` 36, `contracts` 64, `cpu-fp32` 96, `cpu-fp64` 48, and `metal` 66; and `cuda` 28/28, `contracts` 64/64, and `cpu-fp32` 96/96 passing on Linux). CPU FP64 is checked against ANTs `--float 0`; CPU FP32, Metal, and CUDA are checked against `--float 1`.

```bash
python -B scripts/maintenance/run_tests.py --suite core
python -B scripts/maintenance/run_tests.py --suite cpu-fp64
python -B scripts/maintenance/run_tests.py --suite cpu-fp32
```

GPU suites run on matching hardware:

```bash
# Apple Silicon macOS
python -B scripts/maintenance/run_tests.py --suite metal

# NVIDIA GPU with CuPy
python -B scripts/maintenance/run_tests.py --suite cuda
```

Use `--pattern` to target a specific test file. See [Tests](../../tests/README.md) for all test groups.

## Numerical tests

Operator tests validate interpolation, physical gradients, Gaussian smoothing, local statistics, histogram derivatives, field composition, and inversion on small arrays with known transforms, including boundary points, constant regions, large coordinate origins, and anisotropic grids.

End-to-end tests verify registration on synthetic transforms with known ground-truth displacements in both directions. Because parallel floating-point reduction orders differ slightly across backends, comparisons evaluate numerical error and final alignment quality rather than bit-exact intermediate trajectories.

## Image and landmark alignment

Saved-output evaluation tools compare engines on the same fixed grid and foreground mask:

| Measure | Interpretation |
| --- | --- |
| Normalized cross-correlation (NCC) | Intensity similarity after resampling; higher values indicate stronger positive correlation |
| Normalized mean squared error | Normalized intensity residual; lower values indicate closer agreement |
| Target registration error (TRE) | Post-registration distance between corresponding landmarks, in millimetres |

Let $F$ be the fixed image and $W$ the registered moving image on the fixed grid. Foreground NCC is:

```math
\mathrm{NCC}_{\Omega} =
\frac{\sum_{i\in\Omega}(F_i-\bar{F})(W_i-\bar{W})}
{\sqrt{\sum_{i\in\Omega}(F_i-\bar{F})^2}\,
 \sqrt{\sum_{i\in\Omega}(W_i-\bar{W})^2}},
```

with means $\bar{F}$ and $\bar{W}$ over the fixed-image foreground:

```math
\Omega = \{i\mid F_i \gt F_{\min}+0.05(F_{\max}-F_{\min})\}.
```

NCC ranges from $-1$ to $1$ (values closer to $1$ indicate stronger positive correlation). The [assessment tool](../../validation/quality/assess_saved_registration.py) linearly normalizes each image to its intensity range before computing MSE, which leaves NCC unchanged; a zero denominator is recorded as `null`. Note that foreground NCC is a whole-region evaluation metric, distinct from the local CC optimized during SyN.

For fixed landmarks `p_i`, moving landmarks `q_i`, and fixed-to-moving map `T`:

```math
\mathrm{TRE}_{\mathrm{RMS}}=\sqrt{\frac{1}{N}\sum_i\|T(p_i)-q_i\|^2}.
```

## Deformation quality

For a displacement field `u`, the spatial Jacobian is `J = I + ∇u`. Built-in quality checks inspect the minimum Jacobian determinant and count voxels with nonpositive determinants for both forward and inverse nonlinear fields.

Inverse consistency measures the round-trip residual:

```math
r(x)=\phi^{-1}(\phi(x))-x.
```

Both composition orders are evaluated over valid points, reporting RMS, percentile, and maximum error in millimetres, along with finiteness checks on all fields and resampled images. Quantitative metrics in `quality.json` complement visual inspection of the registered volumes.

## Evaluation data

The validation examples use three 256×256×150 IXI T1 volumes (IXI002-Guys-0828, IXI012-HH-1211, and IXI013-HH-1212); see [input metadata](../../validation/sources/input-inventory.json), [download checksums](../../validation/sources/downloaded-files.json), and [data sources](../../validation/sources/public-data.json).

Original IXI MRI files are licensed under CC BY-SA 3.0 (while Zenodo's added metadata uses CC BY 4.0). Image datasets are not bundled in the Python package.

## Evaluation tools

The [validation directory](../../validation/README.md) provides reference generation and saved-output assessment scripts:

```bash
python -m validation.quality.assess_saved_registration --help
python -m validation.quality.run_float1_quality_matrix --help
```

When comparing against ANTs, match the input images, geometry/scaling policies, stage parameters, interpolation, sampling, and precision. The [quality configuration](../../validation/configs/registration_quality_policy.json) lists the checks run by the evaluation scripts.

## CUDA checks

CUDA operator and registration tests live in `tests/cuda` (enabled with `--suite cuda` or `FAST_ANTS_TEST_CUDA=1` on NVIDIA hardware). They cover sampling, filtering, Mattes MI, displacement-field operations, inverse stopping, device-resident state, saved-transform reapplication, and native FP64 final quality checks.
