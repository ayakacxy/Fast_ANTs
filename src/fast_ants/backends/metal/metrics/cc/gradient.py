"""Paired CC candidate with gradients computed inside active updates.

Window statistics and scalar reduction retain the existing Metal paired-CC
formulas. The only execution change is to avoid two complete gradient images:
centres with degenerate variance have zero updates and need no gradient work.
This module remains independently selectable until whole-pipeline measurement.
"""

import numpy as np

from fast_ants._kernels import load_kernel
from fast_ants.backends.metal import dense
from fast_ants.backends.metal.runtime import mx


_SOURCE = dense._CC_FLOAT1_PREAMBLE + load_kernel(__package__, 'cc_pair_gradient.metal')


def cc_pair_gradient(ctx, fixed, moving, valid, radius, shift, spacing):
    """Return forward/reverse updates, shared CC value and valid-centre count.

    Device scalar images and Boolean validity occupy one z/y/x grid. ``shift``
    is the small host half-spacing-to-index matrix, and ``spacing`` is its LPS
    spacing vector. The stencil uses the same anchored ``sample1`` arithmetic
    as :func:`dense.gradient`, including oblique support and edge clamping.
    No full gradient volume is allocated or downloaded.
    """
    if fixed.dtype != mx.float32 or moving.dtype != mx.float32:
        raise ValueError('Paired CC needs FP32 device images')
    if fixed.ndim != 3 or fixed.shape != moving.shape:
        raise ValueError('Paired CC images must occupy one scalar grid')
    if valid.dtype != mx.bool_ or valid.shape != fixed.shape:
        raise ValueError('Paired CC validity must be Boolean on the image grid')
    if not isinstance(radius, int) or radius < 0:
        raise ValueError('CC radius must be a nonnegative integer')
    shift = np.ascontiguousarray(shift, dtype=np.float32)
    spacing = np.ascontiguousarray(spacing, dtype=np.float32)
    if (shift.shape != (3, 3) or spacing.shape != (3,) or
            not np.isfinite(shift).all() or not np.isfinite(spacing).all() or
            np.any(spacing <= 0)):
        raise ValueError('CC gradient geometry must be finite with positive spacing')
    nz, ny, nx = fixed.shape
    forward, reverse, score = ctx.call(
        'cc_pair_gradient', _SOURCE,
        {'fixed': fixed, 'moving': moving, 'valid': valid,
         'shift': ctx.upload(shift), 'spacing': ctx.upload(spacing),
         'meta': ctx.meta(nx, ny, nz, radius)},
        [(3, nz, ny, nx), (3, nz, ny, nx), fixed.shape], fixed.size)
    value, count = dense._cc_score(ctx, score, valid)
    return forward, reverse, value, count
