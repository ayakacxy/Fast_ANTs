"""Deterministic parallel reductions for ordinary FP32 device arrays.

Extrema preserve the earliest squared-norm argmax. Positive norm sums use a
fixed tree and a compensated block merge. Near an inverse stopping threshold,
the caller repeats the reference serial compensated reduction on the GPU.
"""

from fast_ants._kernels import load_kernel
from fast_ants.backends.cuda.runtime import cp

TILE = 256


def range32(ctx, data):
    blocks = (data.size + TILE - 1) // TILE
    partial = ctx.call('range_tiles', load_kernel(__package__, 'range_tiles.cuh'),
      {'data': data, 'meta': ctx.meta(data.size)}, [(blocks, 2)], blocks*TILE)
    return ctx.call('range_merge', load_kernel(__package__, 'range_merge.cuh'),
      {'data': partial, 'meta': ctx.meta(blocks)}, [(2,)], 1)


def maximum_vector(ctx, field, spacing):
    n = field.size // 3
    blocks = (n + TILE - 1) // TILE
    scores, indices = ctx.call('maximum_vector_tiles', load_kernel(__package__, 'maximum_vector_tiles.cuh'),
      {'field': field, 'spacing': ctx.geometry(spacing), 'meta': ctx.meta(n)},
      [(blocks,), (blocks,)], blocks*TILE, [cp.float32, cp.uint32])
    return ctx.call('maximum_vector_merge', load_kernel(__package__, 'maximum_vector_merge.cuh'),
      {'field': field, 'scores': scores, 'indices': indices, 'meta': ctx.meta(n, blocks)}, [(3,)], TILE)


def norms(ctx, values):
    blocks = (values.size + TILE - 1) // TILE
    partial = ctx.call('norm_reduce_tiles', load_kernel(__package__, 'norm_reduce_tiles.cuh'),
      {'data': values, 'meta': ctx.meta(values.size)}, [(blocks, 2)], blocks*TILE)
    return ctx.call('norm_reduce_merge', load_kernel(__package__, 'norm_reduce_merge.cuh'),
      {'data': partial, 'meta': ctx.meta(values.size, blocks)}, [(2,)], 1)


def cc_score(ctx,score,valid):
    blocks=(score.size+TILE-1)//TILE
    sums,counts=ctx.call('cc_reduce_tiles', load_kernel(__package__, 'cc_reduce_tiles.cuh'),
      {'score':score,'valid':valid,'meta':ctx.meta(score.size)},[(blocks,),(blocks,)],blocks*TILE,[cp.float32,cp.uint32])
    return ctx.call('cc_reduce_merge', load_kernel(__package__, 'cc_reduce_merge.cuh'),
      {'sums':sums,'counts':counts,'meta':ctx.meta(blocks)},[(1,),(1,)],1,[cp.float32,cp.uint32])


def _row_norm_partials(ctx,values):
    nz,ny,nx=values.shape;rows=nz*ny;blocks=(rows+TILE-1)//TILE
    partial=ctx.call('inverse_norm_rows', load_kernel(__package__, 'inverse_norm_rows.cuh'),
      {'data':values,'meta':ctx.meta(nx,rows)},[(blocks,2)],blocks*TILE)
    return partial


def row_norms(ctx,values):
    """Match CPU inverse row-wise Kahan sums and the fixed pairwise merge."""
    partial=_row_norm_partials(ctx,values);blocks=partial.shape[0]
    merged=ctx.call('inverse_norm_row_merge', load_kernel(__package__, 'inverse_norm_row_merge.cuh'),
      {'data':partial,'meta':ctx.meta(blocks,values.size)},[(blocks,2)],TILE)
    return merged.reshape(-1)[:2]


def row_norms_pair(ctx,first,second):
    """Merge two unchanged row trees in independent blocks and one packet."""
    a,b=_row_norm_partials(ctx,first),_row_norm_partials(ctx,second)
    blocks=max(a.shape[0],b.shape[0])
    _,controls=ctx.call('inverse_norm_pair_merge', load_kernel(__package__, 'inverse_norm_pair_merge.cuh'),
      {'first':a,'second':b,'meta':ctx.meta(a.shape[0],first.size,b.shape[0],second.size,blocks)},
      [(2,blocks,2),(2,2)],2*TILE)
    return controls


def serial_norms(ctx,values):
    return ctx.call('norm_reduce_serial_guard', load_kernel(__package__, 'norm_reduce_serial_guard.cuh'),
      {'data':values,'meta':ctx.meta(values.size)},[(2,)],1)


def serial_cc_score(ctx,score,valid):
    return ctx.call('cc_reduce_serial_guard', load_kernel(__package__, 'cc_reduce_serial_guard.cuh'),
      {'score':score,'valid':valid,'meta':ctx.meta(score.size)},[(1,),(1,)],1,[cp.float32,cp.uint32])


def nonorm_pair_merge(ctx, pending_blocks):
    """Merge 1 or 2 sides of per-block norm sums and maxima into (sides, 2) controls."""
    if len(pending_blocks) == 1:
        b_sum, b_max, nvox = pending_blocks[0]
        nb = b_sum.size
        return ctx.call('nonorm_single_merge', load_kernel(__package__, 'nonorm_single_merge.cuh'),
          {'sums': b_sum, 'maxes': b_max, 'meta': ctx.meta(nb, nvox)},
          [(1, 2)], 256, [cp.float32], grid=(1,), block=(256,))
    (s0, m0, n0), (s1, m1, n1) = pending_blocks
    return ctx.call('nonorm_pair_merge', load_kernel(__package__, 'nonorm_pair_merge.cuh'),
      {'s0': s0, 'm0': m0, 's1': s1, 'm1': m1, 'meta': ctx.meta(s0.size, n0, s1.size, n1)},
      [(2, 2)], 512, [cp.float32], grid=(2,), block=(256,))


def residual_serial_norms(ctx, residual, spacing):
    """Exact serial compensated norm guard computed from a residual field without norms scratch."""
    nvox = residual.size // 3
    return ctx.call('residual_serial_norms_guard', load_kernel(__package__, 'residual_serial_norms_guard.cuh'),
      {'residual': residual, 'spacing': ctx.geometry(spacing), 'meta': ctx.meta(nvox)}, [(2,)], 1)
