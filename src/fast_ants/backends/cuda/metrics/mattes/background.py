"""GPU zero-gradient support volume for ordinary-FP32 CUDA Mattes."""

from fast_ants._kernels import load_kernel
from fast_ants.backends.cuda.runtime import cp


def _launch3d(nx, ny, nz):
    bx = min(nx, 32)
    by = min(ny, 4)
    bz = min(nz, 2)
    gx = (nx + bx - 1) // bx
    gy = (ny + by - 1) // by
    gz = (nz + bz - 1) // bz
    return (gx, gy, gz), (bx, by, bz)


def zero_support32(ctx, data):
    """Mark cells whose full [i-1,i+2]^3 trilinear gradient support is exact zero.

    Matches CPU FP32 and Metal zero_support32 semantics: NaN, infinity and
    nonzero finite values clear the flag; exact zero (including -0.0) retains it.
    """
    if not isinstance(data, cp.ndarray) or data.dtype != cp.float32 or data.ndim != 3 or min(data.shape) < 1:
        raise ValueError('CUDA zero support needs a nonempty 3D FP32 device image')
    nz, ny, nx = data.shape
    grid, block = _launch3d(nx, ny, nz)
    meta = ctx.meta(nx, ny, nz)
    along_x = ctx.call('zero_support_x32', load_kernel(__package__, 'zero_support_x32.cuh'),
      {'data': data, 'meta': meta}, [data.shape], data.size, [cp.bool_], grid=grid, block=block)
    along_y = ctx.call('zero_support_y32', load_kernel(__package__, 'zero_support_y32.cuh'),
      {'data': along_x, 'meta': meta}, [data.shape], data.size, [cp.bool_], grid=grid, block=block)
    del along_x
    return ctx.call('zero_support_z32', load_kernel(__package__, 'zero_support_z32.cuh'),
      {'data': along_y, 'meta': meta}, [data.shape], data.size, [cp.bool_], grid=grid, block=block)
