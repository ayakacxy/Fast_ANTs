"""Unmasked paired local cross-correlation with inline axial gradients and fused block reductions."""

import numpy as np

from fast_ants._kernels import load_kernel
from fast_ants.backends.cuda.metrics.cc import dense
from fast_ants.backends.cuda.runtime import cp
from fast_ants.pipeline.float1_policy import FLOAT1_CC_EPS_METAL


_CC_FLOAT1_PREAMBLE = f"constexpr float cc_epsilon = {FLOAT1_CC_EPS_METAL};\n"


def is_axial_unit_shift(grid):
    """Return True when finite-difference index shifts match axial half-voxels."""
    shift = grid.lps_to_index[:3, :3] @ np.diag(grid.spacing_xyz * 0.5)
    return (np.all(np.abs(shift - np.diag(np.diag(shift))) <= 1e-6) and
            np.all(np.abs(np.diag(shift) - 0.5) <= 1e-6))


def _block_reduce_score(ctx, block_sums, block_counts, nblocks):
    value, count = ctx.call('cc_block_reduce_merge',
      load_kernel(__package__, 'cc_block_reduce_merge.cuh'),
      {'block_sums': block_sums, 'block_counts': block_counts, 'meta': ctx.meta(nblocks)},
      [(1,), (1,)], 256, [cp.float32, cp.uint32], grid=(1,), block=(256,))
    if getattr(ctx, 'defer_cc_score', False):
        return value, count
    return float(ctx.control(value, 'cc_value')[0]), int(ctx.control(count, 'cc_count')[0])


def cc_pair_unmasked(ctx, fixed, moving, radius, *, spacing, shift=None, fixed_gradient=None, moving_gradient=None):
    """Compute paired unmasked CC updates and fused mean score on GPU.

    Uses a (32, 4, 2) shared halo tile with coalesced X writes. Computes
    gradients directly from shared memory for axial grids (7-load fast path)
    and oblique grids whose shifts stay within the halo radius, eliminating
    both full-volume gradient passes and the valid mask allocation.
    """
    if not isinstance(radius, int) or radius < 0:
        raise ValueError('CC radius must be a nonnegative integer')
    if any(not isinstance(a, cp.ndarray) or a.dtype != cp.float32 for a in (fixed, moving)):
        raise ValueError('Unmasked CC requires FP32 device images')
    if fixed.ndim != 3 or min(fixed.shape) < 1 or fixed.shape != moving.shape:
        raise ValueError('Unmasked CC requires matching nonempty 3D images')
    if fixed.size >= 2**32:
        raise ValueError('Unmasked CC requires uint32-sized images')
    precomputed = fixed_gradient is not None or moving_gradient is not None
    if precomputed:
        if (fixed_gradient is None or moving_gradient is None or
                any(not isinstance(a, cp.ndarray) or a.dtype != cp.float32 or
                    a.shape != (3, *fixed.shape) for a in (fixed_gradient, moving_gradient))):
            raise ValueError('Unmasked CC requires matching FP32 gradients')

    if radius > 4:
        valid = ctx.call('valid_ones', load_kernel(__package__, 'valid_ones.cuh'), {}, [fixed.shape], fixed.size, [cp.bool_])
        if not precomputed:
            from fast_ants.backends.cuda.images import gradient, gradient_axial
            if shift is None:
                fixed_gradient = gradient_axial(ctx, fixed, spacing)
                moving_gradient = gradient_axial(ctx, moving, spacing)
            else:
                fixed_gradient = gradient(ctx, fixed, shift, spacing)
                moving_gradient = gradient(ctx, moving, shift, spacing)
        return dense.cc_pair(ctx, fixed, moving, fixed_gradient, moving_gradient, valid, radius)

    nz, ny, nx = fixed.shape
    use_sep = (
        radius == 2
        and not precomputed
        and (shift is None or float(np.max(np.abs(shift))) < 1.0)
    )
    if use_sep:
        return _cc_pair_separable_r2(ctx, fixed, moving, spacing, shift)
    tx, ty, tz = 32, 4, 2
    thr = tx * ty * tz
    halo_r = max(radius, 1) if not precomputed else radius
    hx, hy, hz = tx + 2 * halo_r, ty + 2 * halo_r, tz + 2 * halo_r
    hs = hx * hy * hz
    gx = (nx + tx - 1) // tx
    gy = (ny + ty - 1) // ty
    gz = (nz + tz - 1) // tz
    nblocks = gx * gy * gz

    inputs = {'fixed': fixed, 'moving': moving}
    if not precomputed and shift is None:
        mode = 'axial'
        grad_mode = 0
        inputs['spacing'] = ctx.geometry(spacing)
    elif not precomputed:
        mode = 'oblique_inline'
        grad_mode = 1
        inputs['shift'] = ctx.geometry(shift)
        inputs['spacing'] = ctx.geometry(spacing)
    else:
        mode = 'grad'
        grad_mode = 2
        inputs['fixed_grad'] = fixed_gradient
        inputs['moving_grad'] = moving_gradient
    inputs['meta'] = ctx.meta(nx, ny, nz)

    source = (_CC_FLOAT1_PREAMBLE +
              f'constexpr int R={radius}, HR={halo_r}, TX={tx}, TY={ty}, TZ={tz}, HX={hx}, HY={hy}, HZ={hz}, HS={hs};\n' +
              f'#define GRAD_MODE {grad_mode}\n' +
              load_kernel(__package__, 'cc_unmasked_pair32.cuh'))

    kname = f'cc_unmasked_pair32_r{radius}_{mode}'
    forward, reverse, block_sums, block_counts = ctx.call(
        kname, source, inputs,
        [(3, nz, ny, nx), (3, nz, ny, nx), (nblocks,), (nblocks,)],
        nblocks * thr, [cp.float32, cp.float32, cp.float32, cp.uint32],
        grid=(gx, gy, gz), block=(thr,))
    value, count = _block_reduce_score(ctx, block_sums, block_counts, nblocks)
    return forward, reverse, value, count


def _cc_pair_separable_r2(ctx, fixed, moving, spacing, shift):
    """Z-sliding separable shared-memory CC kernel for radius=2 with inline gradients."""
    nz, ny, nx = fixed.shape
    tx, ty, dz = 32, 4, 16
    thr = tx * ty
    gx = (nx + tx - 1) // tx
    gy = (ny + ty - 1) // ty
    gz = (nz + dz - 1) // dz
    nblocks = gx * gy * gz
    inputs = {'fixed': fixed, 'moving': moving, 'spacing': ctx.geometry(spacing)}
    if shift is None:
        mode = 'axial'
        axial_grad = 1
    else:
        mode = 'oblique_inline'
        axial_grad = 0
        inputs['shift'] = ctx.geometry(shift)
    inputs['meta'] = ctx.meta(nx, ny, nz)
    source = (_CC_FLOAT1_PREAMBLE +
              f'#define AXIAL_GRAD {axial_grad}\n' +
              load_kernel(__package__, 'cc_unmasked_sep_r2.cuh'))
    forward, reverse, block_sums, block_counts = ctx.call(
        f'cc_unmasked_sep_r2_{mode}', source, inputs,
        [(3, nz, ny, nx), (3, nz, ny, nx), (nblocks,), (nblocks,)],
        nblocks * thr, [cp.float32, cp.float32, cp.float32, cp.uint32],
        grid=(gx, gy, gz), block=(thr,))
    value, count = _block_reduce_score(ctx, block_sums, block_counts, nblocks)
    return forward, reverse, value, count
