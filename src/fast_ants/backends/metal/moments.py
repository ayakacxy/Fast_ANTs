"""Stable parallel centered image moments, without serial watchdog slices.

Each lane uses ordinary FP32 compensated sums; a fixed compensated tree
combines those sums, followed by a bounded block merge. Only the returned
four scalars need a host read. No image-sized scratch or precision emulation
is used, and reduction grouping need not reproduce the serial traversal.
"""

from fast_ants._kernels import load_kernel
from fast_ants.backends.metal.runtime import mx


TILE = 256
MAX_BLOCKS = 4096


def moments(ctx, data):
    """Return device FP32 ``[mass, centered_x, centered_y, centered_z]``.

    The centered components are ``sum(value * (index - (size-1)/2))``.
    Division by mass and conversion to physical coordinates remain the
    caller's bounded host geometry work. Zero/signed masses are not clamped.
    """
    if not isinstance(data, mx.array) or data.dtype != mx.float32:
        raise ValueError('Parallel moments require an FP32 device image')
    if data.ndim != 3 or min(data.shape) < 1 or data.size >= 2**32:
        raise ValueError('Parallel moments require a nonempty 3D uint32-sized image')
    nz, ny, nx = data.shape
    per_lane = max(16, (data.size + TILE*MAX_BLOCKS-1)//(TILE*MAX_BLOCKS))
    block = TILE*per_lane
    blocks = (data.size+block-1)//block
    partial, correction = ctx.call('moments_parallel_tiles32',
      load_kernel(__package__, 'moments_parallel_tiles32.metal'),
      {'data': data, 'meta': ctx.meta(nx, ny, nz, data.size, block)},
      [(blocks, 4), (blocks, 4)], blocks*TILE)
    return ctx.call('moments_parallel_merge32',
      load_kernel(__package__, 'moments_parallel_merge32.metal'),
      {'sums': partial, 'correction': correction, 'meta': ctx.meta(blocks)},
      [(4,)], 4)
