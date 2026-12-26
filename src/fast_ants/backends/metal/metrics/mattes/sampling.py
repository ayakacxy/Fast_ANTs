"""Mattes moving-image sampling and value-only PDF construction.

Both the fused sampling fallback and the streamed CSR value path retain their
original kernels and precision rules. Dispatch selection belongs to the metric.
"""
import math
import numpy as np
from fast_ants._kernels import load_kernel
from fast_ants.backends.metal.runtime import mx

def sample_value_bins(ctx, data, points, linear, offset, center, bins, parameters):
    """Return moving values, spatial validity, bin indices and fractions.

    ``linear/offset/center`` use the same bounded host geometry setup as
    mattes.local_mapping. ``parameters`` is the device float1
    [BinSize, NormalizedMin] pair. Binning uses the FP32 interpolated pixel,
    never a recomputed residual or a reciprocal-width rearrangement.
    """
    if not isinstance(data, mx.array) or data.dtype != mx.float32 or data.ndim != 3:
        raise ValueError('Fused value sampling requires a 3D FP32 device image')
    if (not isinstance(points, mx.array) or points.dtype != mx.float32
            or points.ndim != 2 or points.shape[1] != 3 or points.shape[0] < 1):
        raise ValueError('Fused value sampling requires nonempty FP32 device points')
    if (not isinstance(parameters, mx.array) or parameters.dtype != mx.float32
            or parameters.shape != (2,)):
        raise ValueError('Fused value sampling requires a device float1 bin pair')
    if not isinstance(bins, (int, np.integer)) or bins < 5:
        raise ValueError('Fused value sampling requires at least five bins')
    linear, offset, center = (np.asarray(value) for value in (linear, offset, center))
    if (linear.shape != (3, 3) or offset.shape != (3,) or center.shape != (3,)
            or not all(np.isfinite(value).all() for value in (linear, offset, center))):
        raise ValueError('Invalid bounded affine geometry for fused sampling')
    # Keep exactly the same host decomposition and FP32 upload boundaries as
    # local_mapping, rather than constructing global FP32 world positions.
    integer = np.rint(linear).astype(np.int32)
    integer_offset = np.rint(offset).astype(np.int32)
    nz, ny, nx = data.shape
    count = points.shape[0]
    source = load_kernel(__package__, 'fused_value_sampling32.metal')
    return ctx.call('fused_value_sampling32', source,
        {'data': data, 'points': points,
         'integer': ctx.upload(integer, dtype=np.int32),
         'bo': ctx.upload(integer_offset, dtype=np.int32),
         'residual': ctx.upload(linear-integer),
         'offset': ctx.upload(offset-integer_offset), 'center': ctx.upload(center),
         'params': parameters, 'meta': ctx.meta(nx, ny, nz, int(bins))},
        [(count,)]*4, count, [mx.float32, mx.bool_, mx.int32, mx.float32])


def stream_value_histograms(ctx, data, points, bins, moving_range, mapping,
                            fixed_plan, *, moving_parameters=None, return_device=False):
    """Return bounded host (joint, counts, empty derivative, count, width).

    Only fixed membership is cached. Moving support, rounded-pixel range and
    float1 Parzen bins are reevaluated for every transform. Per-lane Kahan
    accumulation and SIMD sums replace the old global-sample partitioning;
    no floating atomics or expanded-precision arithmetic are used.
    """
    from fast_ants.backends.metal.metrics.mattes.histogram import FixedBinPlan
    from fast_ants.backends.metal.metrics.mattes.histogram import merge_histogram_controls

    if (not isinstance(data, mx.array) or data.dtype != mx.float32
            or data.ndim != 3 or min(data.shape) < 1):
        raise ValueError('Streaming MI value needs a nonempty FP32 device image')
    if (not isinstance(points, mx.array) or points.dtype != mx.float32
            or points.ndim != 2 or points.shape[1] != 3
            or not 0 < points.shape[0] < 2**32):
        raise ValueError('Streaming MI value needs nonempty FP32 device indices')
    if not isinstance(bins, (int, np.integer)) or not 5 <= bins <= 32:
        raise ValueError('Streaming MI value supports 5..32 bins')
    size, bins = points.shape[0], int(bins)
    if (not isinstance(fixed_plan, FixedBinPlan)
            or fixed_plan.size != size or fixed_plan.bins != bins
            or not isinstance(fixed_plan.indices, mx.array)
            or fixed_plan.indices.dtype != mx.uint32
            or fixed_plan.indices.shape != (size,)
            or not isinstance(fixed_plan.offsets, mx.array)
            or fixed_plan.offsets.dtype != mx.uint32
            or fixed_plan.offsets.shape != (bins+1,)):
        raise ValueError('Streaming MI value fixed-bin plan must match the sample vector')
    bounds = np.asarray(moving_range, np.float32)
    if (bounds.shape != (2,) or not np.isfinite(bounds).all()
            or bounds[1] <= bounds[0]):
        raise ValueError('Streaming MI value needs a finite nonconstant moving range')
    width = np.float32(np.float32(bounds[1]-bounds[0])/np.float32(bins-4))
    normalized = np.float32(np.float32(bounds[0]/width)-np.float32(2))
    if not np.isfinite(width) or width <= 0 or not np.isfinite(normalized):
        raise ValueError('Streaming MI value needs finite float1 bin parameters')
    if moving_parameters is None:
        moving_parameters = ctx.upload([width, normalized])
    if (not isinstance(moving_parameters, mx.array)
            or moving_parameters.dtype != mx.float32
            or moving_parameters.shape != (2,)):
        raise ValueError('Streaming MI value needs a device float1 bin pair')
    linear, offset, center = (np.asarray(value) for value in mapping)
    if (linear.shape != (3, 3) or offset.shape != (3,) or center.shape != (3,)
            or not all(np.isfinite(a).all() for a in (linear, offset, center))):
        raise ValueError('Invalid bounded affine geometry for streaming MI value')
    rounded_linear, rounded_offset = np.rint(linear), np.rint(offset)
    limits = np.iinfo(np.int32)
    if any(np.any((a < limits.min) | (a > limits.max))
           for a in (rounded_linear, rounded_offset)):
        raise ValueError('Streaming MI value affine decomposition exceeds int32')
    integer = rounded_linear.astype(np.int32)
    integer_offset = rounded_offset.astype(np.int32)
    # More independent parts keep the large background CSR row occupied even
    # though value-only PDFs have just one channel. Residency stays bounded.
    parts = min(512, max(1, math.ceil(size/2048)))
    nz, ny, nx = data.shape
    source = (f'constexpr uint NB={bins};\n'
              + load_kernel(__package__, 'stream_value_fixed_simd32.metal'))
    sums, counts, bad = ctx.call('stream_value_fixed_simd32_b'+str(bins), source,
        {'data': data, 'points': points, 'indices': fixed_plan.indices,
         'offsets': fixed_plan.offsets,
         'integer': ctx.upload(integer, dtype=np.int32),
         'bo': ctx.upload(integer_offset, dtype=np.int32),
         'residual': ctx.upload(linear-integer),
         'offset': ctx.upload(offset-integer_offset), 'center': ctx.upload(center),
         'params': moving_parameters, 'ranges': ctx.upload(bounds),
         'meta': ctx.meta(nx, ny, nz, bins, parts)},
        [(parts, bins, bins, 1), (parts, bins+1), (bins, parts)],
        bins*parts*32, [mx.float32, mx.uint32, mx.uint32])
    merged = merge_histogram_controls(
        ctx, sums, counts, bins, 0, parts, badflags=bad,
        derive_total_from_rows=True, return_device=return_device)
    if return_device:
        return merged, float(width)
    joint, fixed_counts, derivative, valid_count = merged
    return joint, fixed_counts, derivative, valid_count, float(width)


def pack_value_controls(mapping):
    """Pack per-evaluation affine mapping decomposition into one uint32 array."""
    linear, offset, _ = (np.asarray(value) for value in mapping)
    if linear.shape != (3, 3) or offset.shape != (3,) or not (np.isfinite(linear).all() and np.isfinite(offset).all()):
        raise ValueError('Invalid bounded affine geometry for streaming MI value')
    rounded_linear, rounded_offset = np.rint(linear), np.rint(offset)
    limits = np.iinfo(np.int32)
    if any(np.any((a < limits.min) | (a > limits.max)) for a in (rounded_linear, rounded_offset)):
        raise ValueError('Streaming MI value affine decomposition exceeds int32')
    integer = rounded_linear.astype(np.int32)
    integer_offset = rounded_offset.astype(np.int32)
    residual = np.asarray(linear - integer, np.float32)
    residual_offset = np.asarray(offset - integer_offset, np.float32)
    return np.concatenate((
        integer.reshape(-1).view(np.uint32),
        integer_offset.reshape(-1).view(np.uint32),
        residual.reshape(-1).view(np.uint32),
        residual_offset.reshape(-1).view(np.uint32),
    ))


def fast_value_histograms(ctx, data, points, bins, mapping, fixed_plan, tasks,
                          static_constants, *, dense_shape=None, zero_support=None,
                          zero_in_range=False, zero_mbin=2):
    """Balanced-task GPU value MI with packed controls, implicit dense coords and zero support."""
    from fast_ants.backends.metal.metrics.mattes.histogram import merge_task_controls

    nz, ny, nx = data.shape
    bins = int(bins)
    T = tasks.task_count
    use_dense = dense_shape is not None
    use_zero = zero_support is not None
    fx, fy, fz = dense_shape if use_dense else (1, 1, 1)
    source = (f'constexpr uint NB={bins}u;\n'
              f'#define USE_DENSE {1 if use_dense else 0}\n'
              f'#define USE_ZERO {1 if use_zero else 0}\n'
              + load_kernel(__package__, 'fast_value_mi32.metal'))
    inputs = {
        'data': data,
        'indices': fixed_plan.indices,
        'task_begins': tasks.begins,
        'task_ends': tasks.ends,
        'control': ctx.upload(pack_value_controls(mapping), 'mattes_value_control', np.uint32),
        'static_c': static_constants,
        'meta': ctx.meta(nx, ny, nz, bins, T, fx, fy, int(bool(zero_in_range)), int(zero_mbin)),
    }
    name = 'fast_value_mi32_b' + str(bins)
    if use_dense:
        name += '_dense'
    else:
        inputs['points'] = points
    if use_zero:
        inputs['zero_support'] = zero_support
        name += '_zs'
    sums, counts, bad = ctx.call(
        name, source, inputs,
        [(T, bins, 1), (T,), (T,)], T * 32,
        [mx.float32, mx.uint32, mx.uint32],
        grid=(T * 32, 1, 1), threadgroup=(32, 1, 1),
    )
    return merge_task_controls(ctx, sums, counts, bad, tasks, bins, 0)

