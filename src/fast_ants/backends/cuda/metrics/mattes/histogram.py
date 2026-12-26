"""Fixed-bin GPU grouping and bounded shared-memory Mattes histograms.

The fixed sample order is prepared once per resolution. Each CUDA block owns
one fixed row and at most ``plan.tile`` samples. Value-only tiles with at most
32 bins use thread-private or warp-private shared rows and warp reductions.
Derivative tiles fuse coordinate mapping, trilinear interpolation, gradients,
and sparse Jacobian evaluation directly into shared FP32 histograms without
intermediate full-volume buffers; a warp-parallel compensated merge combines
tiles without global atomics.
"""

from dataclasses import dataclass
import numpy as np

from fast_ants._kernels import load_kernel
from fast_ants.backends.cuda.runtime import cp


@dataclass
class FixedBinPlan:
    indices: object
    offsets: object
    task_offsets: object
    tasks: int
    bins: int
    tile: int = 4096


def fixed_bin_plan(ctx, fixed, bins, tile=4096):
    """Create a reusable device grouping, reading only the fixed marginal."""
    tile = int(tile)
    with ctx.device, ctx.stream:
        indices = cp.argsort(fixed).astype(cp.uint32)
        counts = cp.bincount(fixed, minlength=bins).astype(cp.uint32)
    marginal = ctx.control(counts, 'mattes_plan_counts', bins).astype(np.uint64)
    offsets = np.concatenate(([0], np.cumsum(marginal))).astype(np.uint32)
    tasks = np.concatenate(([0], np.cumsum((marginal + tile - 1) // tile))).astype(np.uint32)
    return FixedBinPlan(indices, ctx.upload(offsets, 'mattes_plan', np.uint32),
                        ctx.upload(tasks, 'mattes_plan', np.uint32), int(tasks[-1]), bins, tile)


def _merge_partial_tiles(ctx, partial, counts, plan, bins, channels):
    total_items = bins * bins * channels
    if total_items == 0 or plan.tasks == 0:
        raise ValueError('Empty Mattes histogram merge')
    # One warp (32 lanes) per output element (row, col, channel) keeps all SMs
    # busy even for value-only bins=32 (1024 warps -> 128 blocks of 256 threads).
    warps_per_block = 8
    block_threads = warps_per_block * 32
    grid_blocks = (total_items + warps_per_block - 1) // warps_per_block
    return ctx.call('mattes_grouped_merge_warp',
      load_kernel(__package__, 'mattes_grouped_merge_warp.cuh'),
      {'partial': partial, 'counts': counts, 'tasks': plan.task_offsets, 'meta': ctx.meta(bins, channels)},
      [(bins, bins, channels), (bins,)], total_items * 32, [np.float32, np.uint32],
      grid=(grid_blocks,), block=(block_threads,))


def histograms(ctx, plan, moving, valid, intensity, bin_indices, fractions, moving_range, *,
               geometry=None, parameters=None, range_device=None, aggregate=False, private=False):
    """Return device joint/derivative bins and exact uint32 fixed counts."""
    bins = plan.bins
    tile = int(plan.tile)
    if parameters is None:
        parameters = intensity.shape[1]
    channels = parameters + 1
    if bins * channels > 8192:
        raise ValueError('CUDA Mattes shared histogram exceeds 8192 FP32 values per row')
    if geometry is None:
        inputs = {'intensity': intensity}
    else:
        points, gradients, control, fixed = geometry
        inputs = {'points': points, 'gradients': gradients, 'control': control, 'fixed': fixed}
    name = 'mattes_grouped_local_tiles' if geometry is not None else 'mattes_grouped_tiles'
    if aggregate:
        name += '_warp'
    if private and not parameters:
        name += '_private'
        source = (f'constexpr unsigned int B={bins},TILE={tile};\n'
                  + load_kernel(__package__, 'mattes_grouped_tiles_private.cuh'))
    else:
        source = (f'constexpr unsigned int B={bins},P={parameters},K=P+1,TILE={tile};\n'
                  f'#define HAS_GEOMETRY {1 if geometry is not None else 0}\n'
                  f'#define AGGREGATE {1 if aggregate else 0}\n'
                  + load_kernel(__package__, 'mattes_grouped_tiles.cuh'))
    partial, counts = ctx.call(name + '_b' + str(bins) + '_p' + str(parameters) + '_t' + str(tile), source,
        {'order': plan.indices, 'offsets': plan.offsets, 'tasks': plan.task_offsets,
         'moving': moving, 'valid': valid, **inputs, 'bin_indices': bin_indices,
         'fractions': fractions, 'range': ctx.upload(moving_range) if range_device is None else range_device},
        [(plan.tasks, bins, channels), (plan.tasks,)], plan.tasks * 256, [np.float32, np.uint32])
    return _merge_partial_tiles(ctx, partial, counts, plan, bins, channels)


def stream_histograms(ctx, plan, data, control, fixed, *, bins, parameters, moving_shape,
                      fixed_shape=None, points=None, zero_support=None,
                      aggregate=True, private=True):
    """Single-pass Mattes sampling, gradient, and histogram accumulation without global intermediates."""
    tile = int(plan.tile)
    channels = parameters + 1
    if bins * channels > 8192:
        raise ValueError('CUDA Mattes shared histogram exceeds 8192 FP32 values per row')
    mz, my, mx = moving_shape
    use_points = points is not None
    use_zs = zero_support is not None
    inputs = {
        'order': plan.indices,
        'offsets': plan.offsets,
        'tasks': plan.task_offsets,
        'data': data,
        'control': control,
        'fixed': fixed,
    }
    if use_points:
        inputs['points'] = points
        meta_vals = (mx, my, mz)
    else:
        fz, fy, fx = fixed_shape
        meta_vals = (mx, my, mz, fx, fx * fy)
    if use_zs:
        inputs['zero_support'] = zero_support
    inputs['meta'] = ctx.meta(*meta_vals)

    common_defs = (f'#define USE_POINTS {1 if use_points else 0}\n'
                   f'#define USE_ZS {1 if use_zs else 0}\n')

    if parameters == 0:
        if private and bins <= 32:
            block_threads = 128
            source = (f'constexpr unsigned int B={bins},TILE={tile};\n'
                      + common_defs
                      + load_kernel(__package__, 'mattes_stream_value_priv128.cuh'))
            tag = '_priv128'
        else:
            block_threads = 256
            source = (f'constexpr unsigned int B={bins},TILE={tile};\n'
                      + common_defs
                      + f'#define AGGREGATE {1 if aggregate else 0}\n'
                      + load_kernel(__package__, 'mattes_stream_value.cuh'))
            tag = '_warp' if aggregate else ''
    else:
        block_threads = 256
        source = (f'constexpr unsigned int B={bins},P={parameters},K=P+1,TILE={tile};\n'
                  + common_defs
                  + f'#define AGGREGATE {1 if aggregate else 0}\n'
                  + load_kernel(__package__, 'mattes_stream_deriv.cuh'))
        tag = '_warpmerge' if aggregate else ''

    kname = ('mattes_stream_' + ('pts_' if use_points else 'dense_') +
             ('zs_' if use_zs else '') + 'b' + str(bins) + '_p' + str(parameters) +
             '_t' + str(tile) + tag)
    partial, counts = ctx.call(kname, source, inputs,
        [(plan.tasks, bins, channels), (plan.tasks,)], plan.tasks * block_threads,
        [np.float32, np.uint32], grid=(plan.tasks,), block=(block_threads,))
    return _merge_partial_tiles(ctx, partial, counts, plan, bins, channels)
