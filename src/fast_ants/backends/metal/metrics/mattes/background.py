"""GPU zero-gradient support volume for ordinary-FP32 Metal Mattes."""

from fast_ants._kernels import load_kernel
from fast_ants.backends.metal.runtime import mx


def _tg3d(nx, ny, nz):
    return (min(nx, 16), min(ny, 4), min(nz, 4))


def zero_support32(ctx, data):
    """Mark cells whose full [i-1,i+2]^3 trilinear gradient support is exact zero.

    Matches CPU FP32 ``zero_support32`` semantics: NaN, infinity and nonzero
    finite values clear the flag; exact zero (including -0.0) retains it.
    """
    if not isinstance(data, mx.array) or data.dtype != mx.float32 or data.ndim != 3 or min(data.shape) < 1:
        raise ValueError('Metal zero support needs a nonempty 3D FP32 device image')
    nz, ny, nx = data.shape
    grid = (nx, ny, nz)
    tg = _tg3d(nx, ny, nz)
    meta = ctx.meta(nx, ny, nz)
    along_x = ctx.call('zero_support_x32', load_kernel(__package__, 'zero_support_x32.metal'),
      {'data': data, 'meta': meta}, [data.shape], data.size, [mx.bool_], grid=grid, threadgroup=tg)
    along_y = ctx.call('zero_support_y32', load_kernel(__package__, 'zero_support_y32.metal'),
      {'data': along_x, 'meta': meta}, [data.shape], data.size, [mx.bool_], grid=grid, threadgroup=tg)
    del along_x
    return ctx.call('zero_support_z32', load_kernel(__package__, 'zero_support_z32.metal'),
      {'data': along_y, 'meta': meta}, [data.shape], data.size, [mx.bool_], grid=grid, threadgroup=tg)
