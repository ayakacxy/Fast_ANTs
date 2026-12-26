"""Device displacement composition, norm controls, and inverse updates."""
import numpy as np
from fast_ants._kernels import load_kernel
from fast_ants.backends.cuda import reductions
from fast_ants.backends.cuda.runtime import cp


def multiply(ctx, values, factor):
    return ctx.call('multiply', load_kernel(__package__, 'multiply.cuh', subdir=''),
        {'data': values, 'factor': ctx.geometry([factor])}, [values.shape], values.size)


def compose(ctx, outer, inner, linear, offset, inverse):
    _, nz, ny, nx = inner.shape
    _, oz, oy, ox = outer.shape
    bx, by, bz = 32, 4, 2
    gx = (nx + bx - 1) // bx
    gy = (ny + by - 1) // by
    gz = (nz + bz - 1) // bz
    return ctx.call('compose3d', load_kernel(__package__, 'compose3d.cuh', subdir=''),
      {'outer': outer, 'inner': inner, 'linear': ctx.geometry(linear), 'offset': ctx.geometry(offset),
       'inverse': ctx.geometry(inverse), 'meta': ctx.meta(nx, ny, nz, ox, oy, oz)},
      [inner.shape], nx * ny * nz, grid=(gx, gy, gz), block=(bx, by, bz))


def scale_factor_device(ctx, max_vec, spacing, learning_rate):
    """Compute scalar scaling factor on device in FP64 without a host sync."""
    target = float(np.float32(learning_rate))
    params = np.ascontiguousarray([*spacing, target], np.float64).view(np.uint32)
    return ctx.call('scale_factor_from_max_vec_fp64',
      load_kernel(__package__, 'scale_factor_from_max_vec_fp64.cuh', subdir=''),
      {'max_vec': max_vec, 'params': ctx.geometry(params, dtype=np.uint32)},
      [(1,)], 1)


def scaled_compose_device(ctx, outer, inner, linear, offset, inverse, factor_dev):
    """Compose (factor * outer)(x + inner(x)) + inner(x) using device scalar factor without host sync."""
    _, nz, ny, nx = inner.shape
    _, oz, oy, ox = outer.shape
    bx, by, bz = 32, 4, 2
    gx = (nx + bx - 1) // bx
    gy = (ny + by - 1) // by
    gz = (nz + bz - 1) // bz
    return ctx.call('scaled_compose3d', load_kernel(__package__, 'scaled_compose3d.cuh', subdir=''),
      {'outer': outer, 'inner': inner, 'linear': ctx.geometry(linear), 'offset': ctx.geometry(offset),
       'inverse': ctx.geometry(inverse), 'factor_dev': factor_dev, 'meta': ctx.meta(nx, ny, nz, ox, oy, oz)},
      [inner.shape], nx * ny * nz, grid=(gx, gy, gz), block=(bx, by, bz))


def residual_arrays(ctx, outer, current, inverse, spacing):
    """Queue the exact residual and voxel norm arrays without a host read."""
    _, nz, ny, nx = current.shape
    residual, values = ctx.call('inverse_residual_norms',
      load_kernel(__package__, 'inverse_residual_norms.cuh', subdir=''),
      {'outer': outer, 'current': current, 'inverse': ctx.geometry(inverse), 'spacing': ctx.geometry(spacing),
       'meta': ctx.meta(nx, ny, nz)}, [current.shape, current.shape[1:]], nx * ny * nz)
    return residual, values


def residual_tiles_nonorm(ctx, outer, current, inverse, spacing):
    """Compute inverse residual and block-reduced norm sums/maxima without a full norms array."""
    _, nz, ny, nx = current.shape
    bx, by, bz = 32, 4, 2
    gx = (nx + bx - 1) // bx
    gy = (ny + by - 1) // by
    gz = (nz + bz - 1) // bz
    nblocks = gx * gy * gz
    nvox = nx * ny * nz
    residual, block_sums, block_maxes = ctx.call('inverse_residual_tiles_nonorm',
      load_kernel(__package__, 'inverse_residual_tiles_nonorm.cuh', subdir=''),
      {'outer': outer, 'current': current, 'inverse': ctx.geometry(inverse), 'spacing': ctx.geometry(spacing),
       'meta': ctx.meta(nx, ny, nz)}, [current.shape, (nblocks,), (nblocks,)], nblocks * 256,
      grid=(gx, gy, gz), block=(bx, by, bz))
    return residual, (block_sums, block_maxes, nvox)


def residual_controls(ctx, outer, current, inverse, spacing):
    """Queue the exact residual, row Kahan reduction and device controls."""
    residual, values = residual_arrays(ctx, outer, current, inverse, spacing)
    return residual, values, reductions.row_norms(ctx, values)


def guarded_norms(ctx, values, mean, maximum, mean_tolerance=None):
    """Apply the existing finite and near-threshold scalar controls."""
    if not np.isfinite([mean, maximum]).all():
        raise ValueError('Inverse residual norms must be finite')
    if mean_tolerance is not None:
        scale = max(float(mean), float(mean_tolerance), np.finfo(np.float32).tiny)
        if abs(float(mean) - mean_tolerance) <= 32 * np.finfo(np.float32).eps * scale:
            mean, maximum = ctx.control(reductions.serial_norms(ctx, values), 'inverse_norms_guard', 2)
    return float(mean), float(maximum)


def guarded_norms_nonorm(ctx, residual, spacing, mean, maximum, mean_tolerance=None):
    """Apply finite and near-threshold scalar guards directly from a residual field."""
    if not np.isfinite([mean, maximum]).all():
        raise ValueError('Inverse residual norms must be finite')
    if mean_tolerance is not None:
        scale = max(float(mean), float(mean_tolerance), np.finfo(np.float32).tiny)
        if abs(float(mean) - mean_tolerance) <= 32 * np.finfo(np.float32).eps * scale:
            mean, maximum = ctx.control(reductions.residual_serial_norms(ctx, residual, spacing),
                                        'inverse_norms_guard', 2)
    return float(mean), float(maximum)


def residual_norms(ctx, outer, current, inverse, spacing, mean_tolerance=None):
    """Evaluate the CPU FP32 inverse's integer-origin local interpolant."""
    residual, values, controls = residual_controls(ctx, outer, current, inverse, spacing)
    mean, maximum = ctx.control(controls, 'inverse_norms', 2)
    mean, maximum = guarded_norms(ctx, values, mean, maximum, mean_tolerance)
    return residual, values, mean, maximum


def maximum_control(ctx, field, spacing):
    candidate = reductions.maximum_vector(ctx, field, spacing)
    values = ctx.control(candidate, 'maximum_vector', 3).astype(np.float64) / np.asarray(spacing, np.float64)
    maximum = float(np.sqrt(values @ values))
    if not np.isfinite(maximum):
        raise ValueError('Displacement norms must be finite')
    return maximum


def inverse_step(ctx, current, residual, norms, maximum, epsilon, enforce_boundary):
    _, nz, ny, nx = current.shape
    return ctx.call('inverse_step', load_kernel(__package__, 'inverse_step.cuh', subdir=''),
      {'current': current, 'residual': residual, 'norms': norms, 'params': ctx.geometry([maximum, epsilon]),
       'meta': ctx.meta(nx, ny, nz, int(enforce_boundary))}, [current.shape], nx * ny * nz)


def inverse_step_device(ctx, current, residual, norms, controls, index, epsilon, enforce_boundary):
    """Queue an immutable update using the already reduced device maximum."""
    _, nz, ny, nx = current.shape
    return ctx.call('inverse_step_device_max',
      load_kernel(__package__, 'inverse_step_device_max.cuh', subdir=''),
      {'current': current, 'residual': residual, 'norms': norms, 'controls': controls,
       'params': ctx.geometry([epsilon]), 'meta': ctx.meta(nx, ny, nz, int(enforce_boundary), index)},
      [current.shape], nx * ny * nz)


def inverse_step_nonorm(ctx, current, residual, spacing, maximum, epsilon, enforce_boundary):
    """Queue an immutable update recomputing norms from residual without norms scratch."""
    _, nz, ny, nx = current.shape
    bx, by, bz = min(nx, 32), min(ny, 4), min(nz, 2)
    gx, gy, gz = (nx + bx - 1) // bx, (ny + by - 1) // by, (nz + bz - 1) // bz
    return ctx.call('inverse_step_nonorm3d',
      load_kernel(__package__, 'inverse_step_nonorm3d.cuh', subdir=''),
      {'current': current, 'residual': residual, 'spacing': ctx.geometry(spacing),
       'params': ctx.geometry([maximum, epsilon]), 'meta': ctx.meta(nx, ny, nz, int(enforce_boundary))},
      [current.shape], nx * ny * nz, grid=(gx, gy, gz), block=(bx, by, bz))


def inverse_step_device_nonorm(ctx, current, residual, spacing, controls, index, epsilon, enforce_boundary):
    """Queue an immutable update using device controls and no full norms buffer."""
    _, nz, ny, nx = current.shape
    bx, by, bz = min(nx, 32), min(ny, 4), min(nz, 2)
    gx, gy, gz = (nx + bx - 1) // bx, (ny + by - 1) // by, (nz + bz - 1) // bz
    return ctx.call('inverse_step_device_nonorm3d',
      load_kernel(__package__, 'inverse_step_device_nonorm3d.cuh', subdir=''),
      {'current': current, 'residual': residual, 'spacing': ctx.geometry(spacing), 'controls': controls,
       'params': ctx.geometry([epsilon]), 'meta': ctx.meta(nx, ny, nz, int(enforce_boundary), index)},
      [current.shape], nx * ny * nz, grid=(gx, gy, gz), block=(bx, by, bz))
