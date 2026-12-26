"""Shared-halo CC pair, retaining centered ordinary FP32 statistics.

A 16 x 4 x 4 output tile cooperatively caches its image/mask halo. At radius
two this consumes 15 KiB of shared memory, and radius four uses 41 KiB.
This saves repeated global
image reads, while deliberately retaining both centered compensated passes
and their traversal order. Arithmetic and gradient storage are unchanged.
Larger radii use the existing dense implementation.
"""

from fast_ants._kernels import load_kernel
from fast_ants.backends.cuda.metrics.cc import dense
from fast_ants.backends.cuda.runtime import cp


_TILE = (16, 4, 4)
_THREADS = 256

_SOURCE = load_kernel(__package__, 'cc_tiled_pair32.cuh')


def cc_pair(ctx, fixed, moving, fixed_gradient, moving_gradient, valid, radius):
    """Return forward/reverse updates, CC value and number of valid centers.

    Out-of-image halo entries are invalid and never enter an accumulator.
    Consequently clipped and masked windows retain the dense z/y/x sample
    order, including singleton axes, zero radius and the flat-window rule.
    """
    if not isinstance(radius, int) or radius < 0:
        raise ValueError('CC radius must be a nonnegative integer')
    images = (fixed, moving)
    if any(not isinstance(a, cp.ndarray) or a.dtype != cp.float32 for a in images):
        raise ValueError('Tiled CC requires FP32 device images')
    if fixed.ndim != 3 or min(fixed.shape) < 1 or fixed.shape != moving.shape:
        raise ValueError('Tiled CC requires matching nonempty 3D images')
    if fixed.size >= 2**32:
        raise ValueError('Tiled CC requires uint32-sized images')
    if any(not isinstance(a, cp.ndarray) or a.dtype != cp.float32 or
           a.shape != (3, *fixed.shape) for a in (fixed_gradient, moving_gradient)):
        raise ValueError('Tiled CC requires matching FP32 gradients')
    if not isinstance(valid, cp.ndarray) or valid.dtype != cp.bool_ or valid.shape != fixed.shape:
        raise ValueError('Tiled CC validity grid/type mismatch')
    if radius > 4:
        return dense.cc_pair(ctx, fixed, moving, fixed_gradient, moving_gradient, valid, radius)

    nz, ny, nx = fixed.shape
    gx, gy, gz = ((n+t-1)//t for n, t in zip((nx, ny, nz), _TILE))
    hx, hy, hz = (t+2*radius for t in _TILE)
    source = _SOURCE.replace('$HS', str(hx*hy*hz)).replace('$HX', str(hx)).replace('$HY', str(hy))
    forward, reverse, score = ctx.call(
        'cc_tiled_pair32_r'+str(radius), dense._CC_FLOAT1_PREAMBLE+source,
        {'fixed': fixed, 'moving': moving, 'fixed_grad': fixed_gradient,
         'moving_grad': moving_gradient, 'valid': valid,
         'meta': ctx.meta(nx, ny, nz, radius, gx, gy)},
        [(3, nz, ny, nx), (3, nz, ny, nx), fixed.shape], gx*gy*gz*_THREADS)
    value, count = dense._cc_score(ctx, score, valid)
    return forward, reverse, value, count
