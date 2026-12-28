# Implementation optimizations

[English](optimizations.md) · [简体中文](../zh-CN/optimizations.md) · [Documentation](index.md)

Registration repeatedly samples images, accumulates histograms, computes neighbourhood statistics, and updates displacement fields. Most optimizations target memory traffic and repeated work in those operations. Others reduce kernel launches or CPU/GPU synchronization. The update equations are described in [Registration algorithms](algorithms.md).

## Array sizes used below

| Symbol | Meaning |
| --- | --- |
| $N$ | Number of samples used by a metric |
| $V=n_xn_yn_z$ | Number of voxels in an image or field grid |
| $P$ | Number of linear transform parameters |
| $B$ | Number of histogram bins per intensity axis |
| $C$ | Number of allocated partial-histogram blocks |
| $K$ | Number of CPU workers executing blocks |
| $W$ | Number of plane summaries retained by a CC row queue |

The diagrams below outline the data flow and dependencies across the main operators, and the memory expressions summarize their primary working buffers; here $C$ is the number of partial-histogram blocks, distinct from the CPU worker count $K$.

## 1. CPU compilation and parallel work

Numba compiles voxel and sample loops into native code. Independent rows, slices, sample blocks, and filter lines use `prange`. Each worker writes a separate output region or private histogram, followed by a reduction. This avoids concurrent floating-point updates to a shared PDF cell.

Small arrays use serial paths to avoid thread scheduling overhead. `--cpu-threads` (alias `--threads`) controls the Numba CPU worker budget; operators also check input size before enabling parallel work. Compiled functions are cached for later processes.

The useful parallel unit depends on the operator: image sampling splits samples, field operations split rows or slices, and recursive filtering splits lines while retaining the recurrence order within each line.

Selected CPU FP32 and FP64 operators use explicit LLVM vector intrinsics (128-bit `v4f32` and `v2f64` vectors on Apple Silicon NEON and x86 SIMD). Threads process independent blocks, slices, or strips, while vector lanes process independent bins, parameter channels, field components, or adjacent x voxels inside each block.

On x86, LLVM targets the host instruction set (such as AVX2 and AVX-512 on Xeon Gold 6230). Explicit 128-bit vector intrinsics preserve portable rounding behavior across CPU architectures.

| Operation | Vector lanes |
| --- | --- |
| Dense integer sample mapping | Four adjacent samples, with separate integer cells and FP32 offsets |
| Cubic Parzen accumulation | Four adjacent moving-image bins (FP32 `v4f32` or FP64 `2×v2f64`), each with its own sum |
| Derivative PDF accumulation | Contiguous transform-parameter channels (4-wide FP32 or 2-wide FP64) |
| Field Gaussian convolution | 16 adjacent x voxels (`4×v4f32` Kahan on FP32) or 8 adjacent x voxels (`4×v2f64` symmetric on FP64) |
| Packed-4 field interpolation | All 3 displacement components plus alignment padding in one `v4f32` register |

Histogram vector lanes never accumulate across different samples: each bin and parameter channel preserves standard IEEE rounding and its scalar accumulation order, with scalar tails handling remaining elements.

Source: [shared geometry](../../src/fast_ants/backends/cpu/common/geometry.py), [FP64 filter kernels](../../src/fast_ants/backends/cpu/fp64/filter_kernels.py), [FP64 Parzen SIMD](../../src/fast_ants/backends/cpu/fp64/metrics/parzen64.py), [FP32 dense kernels](../../src/fast_ants/backends/cpu/fp32/dense_kernels.py), [FP32 Parzen SIMD](../../src/fast_ants/backends/cpu/fp32/metrics/parzen.py), [four-sample mapping](../../src/fast_ants/backends/cpu/fp32/metrics/coordinates.py).

## 2. Mattes MI: separate value and derivative work

A metric evaluation transforms points, interpolates the moving image, checks valid samples, and accumulates Parzen weights. Derivative evaluation also needs image gradients and transform Jacobians. Golden-section line search evaluates several trial positions using only values, so those trials skip gradient and Jacobian work.

`_sample_one` in [FP64 linear_fused.py](../../src/fast_ants/backends/cpu/fp64/metrics/linear_fused.py) combines centred transform evaluation, physical-to-index mapping, support checks, interpolation, and optional finite differences. Coordinates and gradient components are scalar local variables rather than small arrays allocated for each sample.

```mermaid
flowchart TD
    Fixed["Cached fixed samples and bins"] --> HistValue
    Fixed --> HistDerivative
    Trial["Transform parameters"] --> Map
    Image["Moving image"] --> Interpolate
    subgraph Sampling["Sampling work"]
        Map["Transform and local coordinates"] --> Interpolate["Support check and interpolation"]
        Interpolate --> Need{"Derivative requested?"}
        Need -->|No| Values["Value and validity"]
        Need -->|Yes| Gradients["Value, validity and physical gradient"]
    end
    Values --> HistValue["Accumulate value PDF"]
    Gradients --> Jacobian["Evaluate small Jacobian products"]
    Jacobian --> HistDerivative["Accumulate PDF and derivative channels"]
    HistValue --> Finalize["Normalize PDFs and compute MI"]
    HistDerivative --> Finalize
```

This is the mathematical data flow; loop and kernel boundaries differ by backend:

| Path | Data retained between sampling and histogram work |
| --- | --- |
| CPU FP64 value | `values[N]` and `states[N]` |
| CPU FP64 derivative | The above plus `gradients[N,3]`; parameter products are formed during histogram accumulation |
| CPU FP32 streaming derivative | Sampling, gradient, Jacobian products, and PDF updates run inside each block; no sample-sized gradient or `[N,P]` derivative array |
| Metal streaming derivative | Values, states, `[N,3]` gradients, moving-bin indices, and fractions; parameter products are formed by histogram kernels |

Both CPU FP64 and Metal retain $O(N)$ per-sample buffers while avoiding the full $N\times P$ intensity-derivative array. Built-in linear models with compatible unmasked inputs take this fused path, while masked images or custom transform models use the general evaluation path.

## 3. Fixed-bin indexing and private histograms

The fixed-image bin does not change when a moving transform changes. Recomputing it for every trial wastes work. The metric prepares fixed values, bin assignments, and stable membership ordering once. Moving-image support, intensity range checks, and valid counts are still evaluated at each trial.

A CSR-style plan stores `indices[N]` and `offsets[B+1]`. The samples belonging to bin $b$ occupy `indices[offsets[b]:offsets[b+1]]`. GPU preparation uses integer counts, prefix sums, and stable scattering without downloading sample data.

```mermaid
flowchart LR
    Fixed["Fixed bin codes"] --> Counts["Count samples in each bin"]
    Counts --> Prefix["Prefix offsets B+1"]
    Prefix --> Order["Stable sample order N"]
    Order --> Heavy["Large fixed-bin row"]
    Order --> Other["Other rows"]
    Heavy --> PartA["Row part A"]
    Heavy --> PartB["Row part B"]
    Other --> PartC["Row part C"]
    PartA --> LocalA["Private histogram"]
    PartB --> LocalB["Private histogram"]
    PartC --> LocalC["Private histogram"]
    LocalA --> Merge["Combine partial rows or PDFs"]
    LocalB --> Merge
    LocalC --> Merge
    Merge --> Result["Joint PDF B x B and derivatives"]
    Avoid["Avoid full N x P derivative storage"] -.-> Merge
```

### CPU FP64: split heavily populated rows

Background intensities can place many samples in one fixed bin. Assigning one worker to each bin then leaves most workers idle. The block path divides long rows into tasks of at most 32768 samples. A task owns one fixed-bin row, so its private value histogram needs `[1,B]` rather than a full `[B,B]` PDF.

Derivative tasks retain `[1,B,P]` partials. Each sample's Jacobian products are calculated once in that task. Partial rows are merged using Neumaier compensated sums; worker scheduling does not choose the merge order.

The dispatcher enables parallel sampling from 16384 samples when multiple workers are available. Histogram selection also depends on the largest bin population: small rows use row-parallel or serial evaluation; other concentrated workloads can split derivative channels.

### CPU FP32: reusable streaming workspace

Work is partitioned into thread-divisible chunks (40–80 chunks on typical multi-core systems, capped at 128 blocks) so workers stay balanced across resolutions. Each block allocates `[C,B,B]` partials for the joint PDF and `[C,B,B,P]` partials for derivatives, paired with compensation buffers, and reuses them across iterations.

Within each block, coordinates, trilinear values, gradients, Jacobian products, and histogram updates execute in a single streaming pass without materializing sample-sized gradient or derivative arrays. Dense integer plans map four samples at a time, store fixed-bin indices as `uint8` when `B <= 255`, and omit redundant boundary clamping on interior voxels. Cubic B-spline weights factor the spline scaling into a single vector division per update, while 6-parameter rigid and 12-parameter affine paths fuse Parzen and derivative accumulation into four-lane SIMD loops while maintaining fixed block merge order.

When a moving image contains a substantial zero-valued background (at least 20% zero voxels overall and at least 10% skippable voxels after neighbourhood erosion), three separable passes build a compact 1-byte-per-voxel mask of cells whose `[i-1,i+2]` gradient stencil is identically zero. Evaluations skip all six shifted interpolations inside those cells and use a zero gradient directly.

### Metal: share samples across parameter channels

The derivative sampling kernel returns 5 arrays: value, state, gradient, bin index, and fraction, totalling $7N$ 32-bit words. The histogram stage reuses that gradient across all parameter channels instead of materializing sample-by-parameter products.

With a fixed-bin plan, derivative rows split into 128 parts, while value-only evaluation uses up to 512 parts to spread large background bins across the GPU. SIMD groups accumulate moving-bin weights per row, part, and channel.

| Main temporary storage | Leading array sizes |
| --- | --- |
| Materialized intensity derivatives | $NP$ scalars |
| CPU FP64 row-block derivatives | $CBP+B^2P$, plus $O(N)$ sampled values/gradients |
| CPU FP32 streaming workspace | $CB^2(P+1)$, with separate compensation arrays |
| Metal streaming derivative | $O(N)+CB^2(P+1)$ |

Source: [FP64 block accumulation](../../src/fast_ants/backends/cpu/fp64/metrics/linear_fused.py), [FP32 value workspace](../../src/fast_ants/backends/cpu/fp32/metrics/value.py), [FP32 derivative workspace](../../src/fast_ants/backends/cpu/fp32/metrics/derivative.py), [zero-gradient support](../../src/fast_ants/backends/cpu/fp32/metrics/background.py), [Metal fixed-bin plan](../../src/fast_ants/backends/metal/metrics/mattes/histogram.py), [Metal derivatives](../../src/fast_ants/backends/metal/metrics/mattes/derivative.py), [Metal value path](../../src/fast_ants/backends/metal/metrics/mattes/sampling.py).

## 4. Jacobian specialization and GPU finalization

Translation parameters select gradient components directly, and sparse affine columns evaluate only their active coordinate terms. The derivative kernels specialize those forms for built-in linear transforms and use the general Jacobian expression for composed or custom models.

On Metal, PDF normalization, marginals, logarithms, metric value, and descent direction run directly on the GPU for compatible unmasked metrics with 5–32 bins, up to 12 parameters, and at least 16,384 samples. Value, descent components, valid sample count, and status pack into a $4(P+3)$-byte `uint32` result packet instead of transferring full PDF arrays back to the CPU.

Source: [Jacobian plans](../../src/fast_ants/backends/metal/metrics/mattes/derivative.py), [GPU finalization](../../src/fast_ants/backends/metal/metrics/mattes/finalize_fused.py), [dispatch and result decoding](../../src/fast_ants/backends/metal/metrics/mattes/metric.py).

## 5. Local CC: reuse neighbourhood statistics

Adjacent CC windows share most of their voxels. Re-reading the entire three-dimensional window for every centre repeats both image loads and statistics.

CPU FP32 computes yz-plane summaries in two passes relative to a local intensity anchor, storing means, centred squared sums, covariance, and count. For masked or strided inputs, each `(z,y)` row uses the queue below: moving the centre along x adds one incoming plane and overwrites the outgoing queue slot.

```mermaid
flowchart TD
    Row["One z,y row; advance along x"] --> Incoming["Read incoming yz plane"]
    Incoming --> Pass1["Anchor and compensated means"]
    Pass1 --> Pass2["Centered variance and covariance"]
    Pass2 --> Ring["Ring queue of W plane summaries"]
    Outgoing["Outgoing plane slot"] -->|overwrite| Ring
    Ring --> Chan["Merge current planes with Chan formulas"]
    Chan --> Stats["Window means, variances, covariance, count"]
    Stats --> Forward["Moving-image centre gradient and forward update"]
    Stats --> Reverse["Fixed-image centre gradient and reverse update"]
    Stats --> Score["Local CC score"]
    Forward --> Advance["Advance centre; reuse retained planes"]
    Reverse --> Advance
    Score --> Advance
    Advance --> Incoming
```

The queue retains at most $W=\min(n_x,2r_x+1)$ summaries per active row. A summary has 7 FP32 statistics and an integer count. Current planes are merged in order with Chan formulas; the implementation does not subtract an outgoing raw variance from a running squared-sum expression.

Contiguous unmasked volumes take a separable path organized over a 2D grid of `(z, y)` strips (`strip_ny = 64` for large volumes to keep Z-halo recomputation low). Precomputing plane sample counts and scale terms outside the inner loop avoids redundant arithmetic; `uint64` loop indexing keeps the X, Y, and Z statistical passes vectorizable; oblique grids use a compact antisymmetric trilinear difference stencil (snapping near-integer matrix-inversion noise before `floor`) for interior gradients; and fixed per-row reduction order guarantees deterministic results across CPU thread counts without allocating volume-sized statistic buffers. Both update directions share the same window statistics while evaluating only the required centre gradients.

### Metal windows and tiles

The short-window path handles radii 0–4 in three passes—computing centred x statistics, merging y groups, and merging z groups into both updates—using 24 bytes per voxel for intermediates (5 FP32 channels and a `uint32` count). For radii up to 2, a tiled kernel loads image intensities and validity together with the halo around each `16×4×4` output tile into threadgroup shared memory. Masked or arbitrary-radius inputs fall back to the general neighbourhood implementation.

Source: [CPU FP32 queue](../../src/fast_ants/backends/cpu/fp32/metrics/cc_queue.py), [CPU FP32 separable CC](../../src/fast_ants/backends/cpu/fp32/metrics/cc_separable.py), [CPU FP32 unmasked SIMD](../../src/fast_ants/backends/cpu/fp32/metrics/cc_simd.py), [FP64 paired CC](../../src/fast_ants/backends/cpu/fp64/metrics/cc_pair.py), [Metal window passes](../../src/fast_ants/backends/metal/metrics/cc/window.py), [Metal shared-memory tiles](../../src/fast_ants/backends/metal/metrics/cc/tiled.py).

## 6. Field filtering, composition, and inversion

CPU field Gaussian smoothing executes in two passes: a fused X+Y slice pass with an L1-resident Y ring buffer, followed by a Z+boundary+mix pass organized into 4-row Y strips with an L1-resident Z ring buffer (`ring_z`) to avoid power-of-two plane-stride cache set conflicts. FP32 uses 16-wide (`4×v4f32`) Kahan vector intrinsics that preserve exact tap order, while FP64 uses 8-wide (`4×v2f64`) symmetric tap-folding intrinsics. Image recursive Gaussian filtering runs directly on 3D volumes using cache-blocked Y/Z tiles instead of transposing and reshaping whole arrays. On Metal, field convolution streams directly across the `[3,z,y,x]` layout and fuses boundary zeroing and small-variance blending into the final pass.

Both CPU and Metal SyN fuse update scaling with field composition (`scaled_compose`) once the global norm is known, eliminating a separate scaled-update allocation. On CPU, `scaled_compose` buffers each row's interior base offsets and fractional weights once and interpolates the three field channels sequentially (`c = 0, 1, 2`) to reduce concurrent memory streams and cache contention; inside `syn_step`, it also emits packed field layouts directly for the subsequent inverse solver.

Same-grid inverse residuals operate directly in local voxel indices and physical displacement components, cancelling the common grid transform algebraically to avoid world-coordinate round trips and preserve subvoxel precision near large origins. On CPU, FP32 uses 16-byte-aligned `(*shape, 4)` packed fields with `v4f32` trilinear intrinsics and FP64 uses `(*shape, 3)` packed fields; each solver fuses the current inverse update with the next residual evaluation, skips redundant initial composition when starting from a zero field, peels boundary rows, and reuses packed buffers across the four inversions in a SyN step.

Source: [FP64 local residuals](../../src/fast_ants/backends/cpu/fp64/local_fields.py), [FP64 field kernels](../../src/fast_ants/backends/cpu/fp64/field_kernels.py), [FP64 filter kernels](../../src/fast_ants/backends/cpu/fp64/filter_kernels.py), [FP32 inverse workspace](../../src/fast_ants/backends/cpu/fp32/inverse.py), [FP32 dense kernels](../../src/fast_ants/backends/cpu/fp32/dense_kernels.py), [Metal field filtering](../../src/fast_ants/backends/metal/filtering.py), [scaled composition](../../src/fast_ants/backends/metal/fields/composition.py).

## 7. Workspaces and image preparation

Sequential SyN levels pre-allocate smoothing buffers, validity scratch, and inverse workspaces, alternating between two `[3,z,y,x]` four-field state batches so iterations never allocate or copy full displacement fields. Internal reuse is isolated from user callbacks and public operators, which receive independent copies. Metal additionally caches positive-sigma smoothed pyramid images within a single registration.

```mermaid
flowchart LR
    CurrentA["Batch A: 4 current fields"] --> ReadK["Iteration k reads A"]
    ReadK --> ScratchK["Reusable smoothing and inverse scratch"]
    ScratchK --> WriteB["Write next state into batch B"]
    WriteB --> ReadNext["Iteration k+1 reads B"]
    ReadNext --> ScratchNext["Reuse scratch after previous consumers finish"]
    ScratchNext --> WriteA["Write next state into batch A"]
```

Source: [FP64 SyN workspace](../../src/fast_ants/backends/cpu/fp64/syn.py), [FP32 SyN workspace](../../src/fast_ants/backends/cpu/fp32/syn.py), [Metal preparation cache](../../src/fast_ants/backends/metal/preparation.py).

## 8. CPU/GPU asynchronous scheduling

A host read forces evaluation of a lazy GPU graph. Submitting independent work first lets the CPU prepare the next operation while the GPU runs queued kernels. The sequence diagram below illustrates submission and dependency order on the GPU queue.

```mermaid
sequenceDiagram
    participant Host as CPU
    participant Queue as GPU queue
    participant GPU as GPU
    Note over Host,GPU: Linear search: two already-known independent trials
    Host->>Queue: Submit trial A
    Queue->>GPU: Evaluate A
    Host->>Host: Prepare trial B
    Host->>Queue: Submit trial B and packed pair
    Queue->>GPU: Evaluate B and pack results
    GPU-->>Host: Read both trial values
    Host->>Host: Choose subsequent adaptive trial
    Note over Host,GPU: SyN: score and update share CC outputs
    Host->>Queue: Submit CC updates and score packet
    Queue->>GPU: Compute CC
    Host->>Queue: Queue smoothing and composition
    Note over Host,GPU: One round of paired inverse solvers
    Host->>Queue: Queue residuals and device norm controls
    Queue->>GPU: Compute current residuals and maxima
    Host->>Queue: Submit current updates using device maxima
    Queue->>GPU: Run current inverse updates
    GPU-->>Host: Read norm controls for each active side
    Host->>Host: Apply threshold checks independently
    opt Guard changes an update maximum
        Host->>Queue: Recompute affected current update
    end
    alt Side continues and budget remains
        Host->>Queue: Queue next residual after stop decision
    else Side finished
        Host->>Host: Retain its final updated field
    end
    Note over Host,GPU: After required inverse solves
    GPU-->>Host: Resolve cached CC score packet
    Host->>Host: Check outer convergence before next SyN step
```

The value-trial path batches only independent points already required by line search. Trials chosen from those values are prepared afterward. The CC packet is resolved once and shared by both direction results.

Paired inversions batch control transfers while keeping each direction's iteration count and stopping rule independent. Because the solver applies an update before testing convergence, the current update can be queued ahead of reading the stopping scalars, while the next residual waits for the decision.

`MetalContext.submit` uses `mx.async_eval` to overlap host preparation with GPU execution, keeping full array downloads to final outputs.

Source: [Metal runtime](../../src/fast_ants/backends/metal/runtime.py), [inverse scheduling](../../src/fast_ants/backends/metal/fields/overlap.py), [deferred CC packet](../../src/fast_ants/backends/metal/metrics/cc/control.py), [trial batching](../../src/fast_ants/backends/metal/metrics/mattes/metric.py).

## 9. Final quality checks and I/O

On Metal, final Jacobian and inverse-consistency checks stream FP32 fields in CPU blocks and promote samples to FP64 inline, avoiding full FP64 field copies or temporary residual volumes while retaining only a single $V$-element norm vector for exact percentiles.

Input images load with up to 2 reader threads, contiguous NIfTI payloads write via `memoryview` in 1 MiB chunks, and independent image and field outputs write concurrently across up to 3 writer threads.

Source: [output quality kernels](../../src/fast_ants/quality/output_kernels.py), [image I/O](../../src/fast_ants/io/images.py), [NIfTI writer](../../src/fast_ants/io/nifti.py), [Metal output orchestration](../../src/fast_ants/backends/metal/registration.py).

## 10. CUDA registration

### Device data and Mattes MI

Images and the four SyN state fields remain resident in GPU FP32 memory throughout registration, while small geometry matrices, filter coefficients, and optimizer steps run on the host; per-level grid metadata and control scratch buffers are cached across iterations.

Mattes MI groups fixed samples by histogram bin and skips gradient and Jacobian work during value-only line-search trials. Derivative accumulation keeps transform matrices in shared memory, unrolls parameter loops, counts invalid background hits in thread-local registers, and skips zero-gradient neighbourhoods across both axial and oblique grids. Sampling, histogram accumulation, and finalization execute concurrently across child streams captured into a CUDA Graph, communicating with the host through pinned scalar buffers.

### CC, filtering and inverse fields

For unmasked `radius=2` SyN stages, local CC runs a separable Z-sliding shared-memory kernel that evaluates both update directions and axial or oblique centre gradients inline. Field Gaussian filtering uses coalesced X/Z passes paired with a shared-memory Y-axis tile kernel, fusing boundary zeroing and small-variance blending into the final pass.

SyN update scaling, composition, and bidirectional inverse-field steps pack both directions into a compact device control packet to evaluate FP64 scale factors, fused composition, and non-normalized inverse steps directly on the GPU, avoiding intermediate host synchronizations while preserving independent convergence decisions per direction.

### Output quality and writing

CUDA output quality checks promote FP32 fields to native FP64 on the GPU, computing Jacobians, finite checks, and exact percentiles on the device before downloading compact summaries and final outputs. The NIfTI writer defaults to gzip level 0 (and uses two `pigz` threads per file when installed); `FAST_ANTS_GZIP_LEVEL=1` enables compression.

Source: [CUDA runtime](../../src/fast_ants/backends/cuda/runtime.py), [Mattes scheduling](../../src/fast_ants/backends/cuda/metrics/mattes/metric.py), [CC operators](../../src/fast_ants/backends/cuda/metrics/cc/operators.py), [CC sliding window](../../src/fast_ants/backends/cuda/metrics/cc/window.py), [field filtering](../../src/fast_ants/backends/cuda/filtering.py), [inverse scheduling](../../src/fast_ants/backends/cuda/fields/inverse.py), [output quality checks](../../src/fast_ants/backends/cuda/output_quality.py), and [NIfTI writer](../../src/fast_ants/io/nifti.py).

## Numerical stability and profiling

Centred window statistics, compensated sums, pairwise reductions, local coordinates, and difference-driven Gaussian sections limit cancellation and accumulation drift under standard IEEE arithmetic while keeping sample validity, physical units, composition order, and stopping rules intact. Execution time scales with image size, iteration count, sampling density, memory bandwidth, compilation cache state, and synchronization; see the [measurement tools](../../validation/README.md) for profiling scripts.
