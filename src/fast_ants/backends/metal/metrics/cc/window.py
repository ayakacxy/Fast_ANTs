"""Opt-in separable, centered ordinary-FP32 neighborhood CC statistics.

The x pass computes local means and centered second moments in two short
passes. The y and z passes merge disjoint groups with Chan's identities.
Means remain offsets from each original image value, avoiding subtraction
of raw squared intensity sums. These anchors are intensity origins, not
software-expanded precision. Each intermediate is five FP32 channels plus
one uint32 count per voxel; the last pass directly writes both updates.

This changes the reduction grouping. It preserves the CC objective and
cutoffs, rather than claiming identical last bits or optimizer trajectories.
"""

from fast_ants._kernels import load_kernel
from fast_ants.backends.metal import dense
from fast_ants.backends.metal.runtime import mx


MAX_RADIUS = 4

_X_STATS = load_kernel(__package__, 'cc_window_x32.metal')
_Y_STATS = load_kernel(__package__, 'cc_window_y32.metal')
_Z_PAIR = load_kernel(__package__, 'cc_window_z_pair32.metal')


def cc_pair(ctx, fixed, moving, fixed_gradient, moving_gradient, valid, radius):
    """Return forward/reverse updates, mean CC score and valid-center count.

    Radius 0--4 uses separable window statistics. Larger windows retain the
    existing dense implementation. Inputs and local anchors use ordinary
    FP32; masks gate samples in the first pass and centers in the last pass.
    """
    if not isinstance(radius, int) or radius < 0:
        raise ValueError('CC radius must be a nonnegative integer')
    if any(not isinstance(a, mx.array) or a.dtype != mx.float32 for a in (fixed, moving)):
        raise ValueError('Window CC requires FP32 device images')
    if fixed.ndim != 3 or min(fixed.shape) < 1 or moving.shape != fixed.shape:
        raise ValueError('Window CC requires matching nonempty 3D images')
    if fixed.size >= 2**32:
        raise ValueError('Window CC requires uint32-sized images')
    if any(not isinstance(a, mx.array) or a.dtype != mx.float32 or
           a.shape != (3, *fixed.shape) for a in (fixed_gradient, moving_gradient)):
        raise ValueError('Window CC requires matching FP32 gradients')
    if not isinstance(valid, mx.array) or valid.dtype != mx.bool_ or valid.shape != fixed.shape:
        raise ValueError('Window CC validity grid/type mismatch')
    if radius > MAX_RADIUS:
        return dense.cc_pair(ctx, fixed, moving, fixed_gradient, moving_gradient, valid, radius)
    if fixed.size > (2**32-1)//5:
        raise ValueError('Window CC statistics exceed uint32 channel indexing')

    nz, ny, nx = fixed.shape
    metadata = ctx.meta(nx, ny, nz, radius)
    images = {'fixed': fixed, 'moving': moving}
    shapes = [(5, nz, ny, nx), fixed.shape]
    dtypes = [mx.float32, mx.uint32]
    stats_x, count_x = ctx.call('cc_window_x32', _X_STATS,
        {**images, 'valid': valid, 'meta': metadata}, shapes, fixed.size, dtypes)
    stats_y, count_y = ctx.call('cc_window_y32', _Y_STATS,
        {**images, 'stats': stats_x, 'counts': count_x, 'meta': metadata},
        shapes, fixed.size, dtypes)
    # Keep dependency edges, but let MLX release consumed intermediate arrays
    # instead of pinning both pairs through the bounded score host control.
    del stats_x, count_x
    forward, reverse, score = ctx.call('cc_window_z_pair32', dense._CC_FLOAT1_PREAMBLE+_Z_PAIR,
        {**images, 'stats': stats_y, 'counts': count_y, 'valid': valid,
         'fixed_grad': fixed_gradient, 'moving_grad': moving_gradient, 'meta': metadata},
        [(3, nz, ny, nx), (3, nz, ny, nx), fixed.shape], fixed.size)
    del stats_y, count_y
    value, count = dense._cc_score(ctx, score, valid)
    return forward, reverse, value, count


def cc_pair_unmasked(ctx, fixed, moving, fixed_gradient, moving_gradient, radius,
                     *, shift=None, spacing=None):
    """Unmasked separable CC without valid-mask arrays, count buffers, or full score reads."""
    from fast_ants.backends.metal.images import _axial_shift_info

    if radius > MAX_RADIUS:
        valid = ctx.call('valid_ones', load_kernel(__package__, 'valid_ones.metal'), {},
                         [fixed.shape], fixed.size, [mx.bool_])
        if fixed_gradient is None:
            from fast_ants.backends.metal.images import gradient as img_gradient
            fixed_gradient = img_gradient(ctx, fixed, shift, spacing)
            moving_gradient = img_gradient(ctx, moving, shift, spacing)
        return dense.cc_pair(ctx, fixed, moving, fixed_gradient, moving_gradient, valid, radius)

    nz, ny, nx = fixed.shape
    N = fixed.size
    metadata = ctx.meta(nx, ny, nz, radius)
    images = {'fixed': fixed, 'moving': moving}
    shapes = [(5, nz, ny, nx)]
    tg3d = (min(nx, 16), min(ny, 4), min(nz, 4))
    grid3d = (nx, ny, nz)

    stats_x = ctx.call('cc_window_x_unmasked32',
      load_kernel(__package__, 'cc_window_x_unmasked32.metal'),
      {**images, 'meta': metadata}, shapes, N, grid=grid3d, threadgroup=tg3d)

    stats_y = ctx.call('cc_window_y_unmasked32',
      load_kernel(__package__, 'cc_window_y_unmasked32.metal'),
      {**images, 'stats': stats_x, 'meta': metadata}, shapes, N, grid=grid3d, threadgroup=tg3d)
    del stats_x

    axial = _axial_shift_info(shift) if (fixed_gradient is None and moving_gradient is None and shift is not None) else None
    if axial is None and (fixed_gradient is None or moving_gradient is None):
        from fast_ants.backends.metal.images import gradient as img_gradient
        fixed_gradient = img_gradient(ctx, fixed, shift, spacing)
        moving_gradient = img_gradient(ctx, moving, shift, spacing)

    if axial is not None:
        axes, signs = axial
        grad_decl = (
            f'constexpr int AX0={axes[0]}, AX1={axes[1]}, AX2={axes[2]};\n'
            f'constexpr float S0={signs[0]}.0f, S1={signs[1]}.0f, S2={signs[2]}.0f;\n'
            '#define AXIAL_GRAD 1\n'
        )
        z_name = 'cc_window_z_pair_unmasked_axial32'
    else:
        grad_decl = '#define AXIAL_GRAD 0\n'
        z_name = 'cc_window_z_pair_unmasked32'

    fused_reduce = ('parallel_cc' in ctx.optimizations and not ctx.serial_cc_guard)
    z_inputs = {**images, 'stats': stats_y}
    if axial is not None:
        z_inputs['spacing'] = ctx.upload(spacing, 'cc_spacing')
    else:
        z_inputs['fixed_grad'] = fixed_gradient
        z_inputs['moving_grad'] = moving_gradient

    z_template = load_kernel(__package__, 'cc_window_z_pair_unmasked32.metal')
    if fused_reduce:
        gx, gy, gz = (nx + 15) // 16, (ny + 3) // 4, (nz + 3) // 4
        blocks = gx * gy * gz
        z_inputs['meta'] = ctx.meta(nx, ny, nz, radius, gx, gy)
        z_source = dense._CC_FLOAT1_PREAMBLE + grad_decl + '#define FUSED_REDUCE 1\n' + z_template
        forward, reverse, partial_scores = ctx.call(
            z_name + '_fused', z_source, z_inputs,
            [(3, nz, ny, nx), (3, nz, ny, nx), (blocks,)], N,
            grid=(gx * 16, gy * 4, gz * 4), threadgroup=(16, 4, 4),
        )
        del stats_y
        value_arr, count_arr = ctx.call('cc_reduce_merge_unmasked',
          load_kernel(__package__, 'cc_reduce_merge_unmasked.metal'),
          {'sums': partial_scores, 'meta': ctx.meta(blocks, N)},
          [(1,), (1,)], 1, [mx.float32, mx.uint32])
        if getattr(ctx, 'defer_cc_score', False):
            return forward, reverse, value_arr, count_arr
        return (forward, reverse,
                float(ctx.control(value_arr, 'cc_value')[0]),
                int(ctx.control(count_arr, 'cc_count')[0]))

    z_inputs['meta'] = metadata
    z_source = dense._CC_FLOAT1_PREAMBLE + grad_decl + '#define FUSED_REDUCE 0\n' + z_template
    forward, reverse, score = ctx.call(
        z_name, z_source, z_inputs,
        [(3, nz, ny, nx), (3, nz, ny, nx), fixed.shape], N,
        grid=grid3d, threadgroup=tg3d,
    )
    del stats_y
    valid = ctx.call('valid_ones', load_kernel(__package__, 'valid_ones.metal'), {},
                     [fixed.shape], N, [mx.bool_])
    value, count = dense._cc_score(ctx, score, valid)
    return forward, reverse, value, count
