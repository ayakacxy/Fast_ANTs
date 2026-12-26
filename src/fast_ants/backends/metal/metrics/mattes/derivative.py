"""Two-stage FP32 Metal Mattes derivatives without voxel-by-parameter arrays.

Local mapping, rounded-pixel sampling, centered gradients and float1 bins share
one sample kernel. SIMD histogram channels evaluate their small Jacobians from
the shared gradient vector and original virtual index. No mapped-coordinate,
local-coordinate, cubic-weight or N-by-P intensity-derivative volume is stored.
"""

import math
import numpy as np

from fast_ants._kernels import load_kernel
from fast_ants.backends.metal.runtime import mx


def _bin_parameters(value_range, bins):
    low, high = np.asarray(value_range, np.float32)
    width = np.float32(np.float32(high-low)/np.float32(bins-4))
    normalized = np.float32(np.float32(low/width)-np.float32(2))
    return np.asarray([width, normalized], np.float32)


def _jacobian_plan(linear, translation):
    """Recognize sparse affine columns and translations, in any ordering.

    A frozen preceding affine turns a unit local Jacobian into one active
    coordinate column. Keep that column's three products/FMA order rather than
    assuming it is still a unit basis after transform composition.
    """
    plan = np.zeros((linear.shape[0], 3), np.int32)
    for p in range(len(plan)):
        positions = np.argwhere(linear[p] != 0)
        active_translation = np.flatnonzero(translation[p] != 0)
        if (len(positions) == 1 and len(active_translation) == 0
                and linear[p, positions[0, 0], positions[0, 1]] == 1):
            plan[p] = (1, positions[0, 0], positions[0, 1])
        elif (len(positions) == 0 and len(active_translation) == 1
              and translation[p, active_translation[0]] == 1):
            plan[p] = (2, active_translation[0], 0)
        elif len(positions) == 0 and np.isfinite(translation[p]).all():
            plan[p] = (4, 0, 0)
        elif len(active_translation) == 0 and np.isfinite(linear[p]).all():
            columns = np.flatnonzero(np.any(linear[p] != 0, axis=0))
            if len(columns) == 1:
                plan[p] = (3, columns[0], 0)
    return plan


def sample_gradient_bins(ctx, data, points, mapping, bins, moving_range,
                         gradient_geometry, *, moving_parameters=None):
    """Return values/state/gradients/bin indices/fractions on the GPU.

    ``mapping`` is the existing (linear, offset, integer-floor centre) affine
    decomposition. Gradient geometry is (LPS half-spacing shifts, spacing).
    Geometry and gradient parameters are bounded host tables, never images.
    State is uint32: bit 0 is spatial validity, bit 1 denotes finite virtual
    indices bounded by 1e8, and bit 2 marks three exact-zero finite gradients.
    Nonfinite in-range gradients become a nonfinite moving-value sentinel so
    the histogram's existing bounded diagnostics reject them once.
    """
    if (not isinstance(data, mx.array) or data.dtype != mx.float32
            or data.ndim != 3 or min(data.shape) < 1):
        raise ValueError('Streaming MI needs a nonempty 3D FP32 device image')
    if (not isinstance(points, mx.array) or points.dtype != mx.float32
            or points.ndim != 2 or points.shape[1] != 3 or points.shape[0] < 1):
        raise ValueError('Streaming MI needs nonempty FP32 device points')
    if not isinstance(bins, (int, np.integer)) or not 5 <= bins <= 32:
        raise ValueError('Streaming MI supports 5..32 bins')
    bounds = np.asarray(moving_range, np.float32)
    if (bounds.shape != (2,) or not np.isfinite(bounds).all()
            or bounds[1] <= bounds[0]):
        raise ValueError('Streaming MI needs a finite nonconstant moving range')
    parameters = _bin_parameters(bounds, bins)
    if not np.isfinite(parameters).all() or parameters[0] <= 0:
        raise ValueError('Streaming MI float1 bin parameters must be finite')
    if moving_parameters is None:
        moving_parameters = ctx.upload(parameters)
    if (not isinstance(moving_parameters, mx.array)
            or moving_parameters.dtype != mx.float32
            or moving_parameters.shape != (2,)):
        raise ValueError('Streaming MI needs a device float1 bin pair')
    linear, offset, center = (np.asarray(value) for value in mapping)
    shift, spacing = (np.asarray(value, np.float32) for value in gradient_geometry)
    if (linear.shape != (3, 3) or offset.shape != (3,) or center.shape != (3,)
            or not all(np.isfinite(a).all() for a in (linear, offset, center))):
        raise ValueError('Invalid bounded affine geometry for streaming MI')
    if (shift.shape != (3, 3) or spacing.shape != (3,)
            or not np.isfinite(shift).all() or not np.isfinite(spacing).all()
            or np.any(spacing <= 0)):
        raise ValueError('Invalid physical gradient geometry for streaming MI')
    rounded_linear, rounded_offset = np.rint(linear), np.rint(offset)
    limit = np.iinfo(np.int32)
    if any(np.any((a < limit.min) | (a > limit.max))
           for a in (rounded_linear, rounded_offset)):
        raise ValueError('Streaming MI affine decomposition exceeds int32')
    integer, integer_offset = rounded_linear.astype(np.int32), rounded_offset.astype(np.int32)
    count = points.shape[0]
    nz, ny, nx = data.shape
    source = load_kernel(__package__, 'stream_derivative_sample32.metal')
    return ctx.call('stream_derivative_sample32', source,
        {'data': data, 'points': points,
         'integer': ctx.upload(integer, dtype=np.int32),
         'bo': ctx.upload(integer_offset, dtype=np.int32),
         'residual': ctx.upload(linear-integer),
         'offset': ctx.upload(offset-integer_offset), 'center': ctx.upload(center),
         'shift': ctx.upload(shift), 'spacing': ctx.upload(spacing),
         'params': moving_parameters, 'ranges': ctx.upload(bounds),
         'meta': ctx.meta(nx, ny, nz, int(bins))},
        [(count,), (count,), (count, 3), (count,), (count,)], count,
        [mx.float32, mx.uint32, mx.float32, mx.int32, mx.float32])


def stream_derivative_histograms(ctx, data, points, fixed_bin_indices, bins,
                                 moving_range, mapping, gradient_geometry,
                                 local_geometry, linear_derivatives,
                                 translation_derivatives, *, moving_parameters=None,
                                 fixed_plan=None, return_device=False):
    """Return bounded host (joint, counts, derivative PDF, count, bin width).

    Moving masks and larger/custom parameter counts stay in the caller's
    existing general path. All volume work here remains on the GPU; only the
    final bounded PDFs, counts and nonfinite flags cross to the host. An
    optional reusable fixed-bin CSR plan visits only each row's membership;
    moving support and intensity validity are still checked on every call.
    """
    from fast_ants.backends.metal.metrics.mattes.histogram import merge_histogram_controls

    linear = np.ascontiguousarray(linear_derivatives, np.float32)
    translation = np.ascontiguousarray(translation_derivatives, np.float32)
    if (linear.ndim != 3 or linear.shape[1:] != (3, 3)
            or not 1 <= linear.shape[0] <= 12
            or translation.shape != (linear.shape[0], 3)):
        raise ValueError('Streaming MI supports 1..12 three-dimensional Jacobian parameters')
    if (not isinstance(fixed_bin_indices, mx.array)
            or fixed_bin_indices.dtype != mx.int32
            or fixed_bin_indices.shape != (points.shape[0],)):
        raise ValueError('Streaming MI needs cached fixed-bin indices')
    if fixed_plan is not None:
        from fast_ants.backends.metal.metrics.mattes.histogram import FixedBinPlan
        if (not isinstance(fixed_plan, FixedBinPlan)
                or fixed_plan.size != points.shape[0] or fixed_plan.bins != bins
                or not isinstance(fixed_plan.indices, mx.array)
                or fixed_plan.indices.dtype != mx.uint32
                or fixed_plan.indices.shape != (points.shape[0],)
                or not isinstance(fixed_plan.offsets, mx.array)
                or fixed_plan.offsets.dtype != mx.uint32
                or fixed_plan.offsets.shape != (bins+1,)):
            raise ValueError('Streaming MI fixed-bin plan must match this sample vector and bin count')
    local_linear, local_offset, local_center = (
        np.asarray(value, np.float32) for value in local_geometry)
    if (local_linear.shape != (3, 3) or local_offset.shape != (3,)
            or local_center.shape != (3,)):
        raise ValueError('Invalid local Jacobian geometry')
    # These conservative bounds guarantee finite local coordinates for the
    # bounded virtual-index points tested in the shader, even in unused axes.
    # Unsafe inputs retain every multiplication in the generic expression.
    safe_geometry = all(np.isfinite(a).all() and np.max(np.abs(a)) <= 1e8
                        for a in (local_linear, local_offset, local_center))
    safe_coefficients = all(np.isfinite(a).all() and np.max(np.abs(a)) <= 1e8
                           for a in (linear, translation))
    plan = _jacobian_plan(linear, translation)
    moving, states, gradients, bin_indices, fractions = sample_gradient_bins(
        ctx, data, points, mapping, bins, moving_range, gradient_geometry,
        moving_parameters=moving_parameters)
    count, parameters = points.shape[0], linear.shape[0]
    channels = parameters+1
    block = max(2048, math.ceil(count/128))
    chunks = math.ceil(count/block) if fixed_plan is None else 128
    source = (f'constexpr uint NB={int(bins)};\n'
              f'#define FIXED_ROWS {1 if fixed_plan is not None else 0}\n'
              + load_kernel(__package__, 'stream_derivative_histogram_simd32.metal'))
    name = 'stream_derivative_histogram_simd32_b'+str(int(bins))
    inputs = {'moving': moving, 'states': states, 'gradients': gradients,
              'points': points, 'fixed_bins': fixed_bin_indices,
              'bin_indices': bin_indices, 'fractions': fractions,
              'linear': ctx.upload(linear), 'translation': ctx.upload(translation),
              'plan': ctx.upload(plan, dtype=np.int32),
              'local_linear': ctx.upload(local_linear), 'local_offset': ctx.upload(local_offset),
              'local_center': ctx.upload(local_center), 'ranges': ctx.upload(moving_range),
              'meta': ctx.meta(count, bins, parameters, block,
                               int(safe_geometry), int(safe_coefficients))}
    if fixed_plan is not None:
        inputs.pop('fixed_bins')
        inputs.update(fixed_indices=fixed_plan.indices, fixed_offsets=fixed_plan.offsets)
        name += '_fixed_rows'
    sums, counts, bad = ctx.call(name, source, inputs,
        [(chunks, bins, bins, channels), (chunks, bins+1), (chunks, bins, channels)],
        chunks*bins*channels*32, [mx.float32, mx.uint32, mx.uint32])
    merged = merge_histogram_controls(
        ctx, sums, counts, bins, parameters, chunks, badflags=bad,
        derive_total_from_rows=fixed_plan is not None, return_device=return_device)
    width = float(_bin_parameters(moving_range, bins)[0])
    if return_device:
        return merged, width
    hist, fixed_counts, derivative, valid_count = merged
    return hist, fixed_counts, derivative, valid_count, width


def pack_derivative_controls(mapping, linear, translation, plan):
    """Pack affine mapping and Jacobian derivatives/plan into one uint32 buffer."""
    lin_map, offset, _ = (np.asarray(value) for value in mapping)
    if (lin_map.shape != (3, 3) or offset.shape != (3,)
            or not (np.isfinite(lin_map).all() and np.isfinite(offset).all())):
        raise ValueError('Invalid bounded affine geometry for streaming MI')
    rounded_linear, rounded_offset = np.rint(lin_map), np.rint(offset)
    limits = np.iinfo(np.int32)
    if any(np.any((a < limits.min) | (a > limits.max)) for a in (rounded_linear, rounded_offset)):
        raise ValueError('Streaming MI affine decomposition exceeds int32')
    integer = rounded_linear.astype(np.int32)
    integer_offset = rounded_offset.astype(np.int32)
    residual = np.asarray(lin_map - integer, np.float32)
    residual_offset = np.asarray(offset - integer_offset, np.float32)
    return np.concatenate((
        integer.reshape(-1).view(np.uint32),
        integer_offset.reshape(-1).view(np.uint32),
        residual.reshape(-1).view(np.uint32),
        residual_offset.reshape(-1).view(np.uint32),
        np.ascontiguousarray(linear, np.float32).reshape(-1).view(np.uint32),
        np.ascontiguousarray(translation, np.float32).reshape(-1).view(np.uint32),
        np.ascontiguousarray(plan, np.int32).reshape(-1).view(np.uint32),
    ))


def fast_sample_gradient_bins(ctx, data, points, control, static_constants, count, bins,
                              *, dense_shape=None, zero_support=None,
                              zero_mbin=2, zero_frac=0.0):
    """Sample moving intensities, centered gradients and float1 bins in one pass."""
    nz, ny, nx = data.shape
    use_dense = dense_shape is not None
    use_zero = zero_support is not None
    fx, fy, fz = dense_shape if use_dense else (1, 1, 1)
    source = (f'#define USE_DENSE {1 if use_dense else 0}\n'
              f'#define USE_ZERO {1 if use_zero else 0}\n'
              + load_kernel(__package__, 'fast_deriv_sample32.metal'))
    inputs = {'data': data, 'control': control, 'static_c': static_constants,
              'meta': ctx.meta(nx, ny, nz, int(bins), fx, fy, int(zero_mbin))}
    name = 'fast_deriv_sample32'
    if use_dense:
        name += '_dense'
    else:
        inputs['points'] = points
    if use_zero:
        inputs['zero_support'] = zero_support
        inputs['params_zero'] = ctx.upload([zero_frac], 'zero_fraction')
        name += '_zs'
    return ctx.call(name, source, inputs,
                    [(count,), (count,), (count, 3), (count,), (count,)], count,
                    [mx.float32, mx.uint32, mx.float32, mx.int32, mx.float32])


def fast_derivative_histograms(ctx, data, points, fixed_plan, tasks, bins, mapping,
                               local_geometry, linear_derivatives, translation_derivatives,
                               static_constants, *, dense_shape=None, zero_support=None,
                               zero_mbin=2, zero_frac=0.0):
    """Single-pass multi-channel threadgroup-assisted GPU derivative histogram."""
    from fast_ants.backends.metal.metrics.mattes.histogram import merge_task_controls

    linear = np.ascontiguousarray(linear_derivatives, np.float32)
    translation = np.ascontiguousarray(translation_derivatives, np.float32)
    parameters = int(linear.shape[0])
    if (linear.ndim != 3 or linear.shape[1:] != (3, 3) or not 1 <= parameters <= 12
            or translation.shape != (parameters, 3)):
        raise ValueError('Streaming MI supports 1..12 three-dimensional Jacobian parameters')
    local_linear, local_offset, local_center = (
        np.asarray(value, np.float32) for value in local_geometry)
    safe_geometry = all(np.isfinite(a).all() and np.max(np.abs(a)) <= 1e8
                        for a in (local_linear, local_offset, local_center))
    safe_coefficients = all(np.isfinite(a).all() and np.max(np.abs(a)) <= 1e8
                            for a in (linear, translation))
    plan = _jacobian_plan(linear, translation)
    control = ctx.upload(pack_derivative_controls(mapping, linear, translation, plan),
                         'mattes_derivative_control', np.uint32)
    count = tasks.size
    moving, states, gradients, bin_indices, fractions = fast_sample_gradient_bins(
        ctx, data, points, control, static_constants, count, bins,
        dense_shape=dense_shape, zero_support=zero_support,
        zero_mbin=zero_mbin, zero_frac=zero_frac)
    bins = int(bins)
    channels = parameters + 1
    T = tasks.task_count
    use_dense = dense_shape is not None
    fx, fy, _ = dense_shape if use_dense else (1, 1, 1)
    source = (
        f'constexpr uint B = {bins}u, P = {parameters}u, K = {channels}u;\n'
        f'#define USE_DENSE {1 if use_dense else 0}\n'
        + load_kernel(__package__, 'fast_deriv_hist32.metal')
    )
    inputs = {
        'moving': moving,
        'states': states,
        'gradients': gradients,
        'fixed_indices': fixed_plan.indices,
        'task_begins': tasks.begins,
        'task_ends': tasks.ends,
        'bin_indices': bin_indices,
        'fractions': fractions,
        'control': control,
        'static_c': static_constants,
        'meta': ctx.meta(count, int(safe_geometry), int(safe_coefficients), fx, fy),
    }
    name = f'fast_deriv_hist32_b{bins}_p{parameters}'
    if use_dense:
        name += '_dense'
    else:
        inputs['points'] = points
    sums, counts, bad = ctx.call(
        name, source, inputs,
        [(T, bins, channels), (T,), (T,)], T * 32,
        [mx.float32, mx.uint32, mx.uint32],
        grid=(T * 32, 1, 1), threadgroup=(32, 1, 1),
    )
    return merge_task_controls(ctx, sums, counts, bad, tasks, bins, parameters)
