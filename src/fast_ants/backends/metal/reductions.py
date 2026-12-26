"""Deterministic parallel reductions for ordinary FP32 device arrays.

Extrema preserve the earliest squared-norm argmax. Positive norm sums use a
fixed tree and a compensated block merge. Near an inverse stopping threshold,
the caller repeats the reference serial compensated reduction on the GPU.
"""

from fast_ants._kernels import load_kernel
from fast_ants.backends.metal.runtime import mx

TILE = 256


def range32(ctx, data):
    blocks = (data.size + TILE - 1) // TILE
    partial = ctx.call('range_tiles', load_kernel(__package__, 'range_tiles.metal'),
      {'data': data, 'meta': ctx.meta(data.size)}, [(blocks, 2)], blocks*TILE)
    return ctx.call('range_merge', load_kernel(__package__, 'range_merge.metal'),
      {'data': partial, 'meta': ctx.meta(blocks)}, [(2,)], 1)


def maximum_vector(ctx, field, spacing):
    n = field.size // 3
    blocks = (n + TILE - 1) // TILE
    scores, indices = ctx.call('maximum_vector_tiles', load_kernel(__package__, 'maximum_vector_tiles.metal'),
      {'field': field, 'spacing': ctx.upload(spacing), 'meta': ctx.meta(n)},
      [(blocks,), (blocks,)], blocks*TILE, [mx.float32, mx.uint32])
    return ctx.call('maximum_vector_merge', load_kernel(__package__, 'maximum_vector_merge.metal'),
      {'field': field, 'scores': scores, 'indices': indices, 'meta': ctx.meta(n, blocks)}, [(3,)], 1)


def norms(ctx, values):
    blocks = (values.size + TILE - 1) // TILE
    partial = ctx.call('norm_reduce_tiles', load_kernel(__package__, 'norm_reduce_tiles.metal'),
      {'data': values, 'meta': ctx.meta(values.size)}, [(blocks, 2)], blocks*TILE)
    return ctx.call('norm_reduce_merge', load_kernel(__package__, 'norm_reduce_merge.metal'),
      {'data': partial, 'meta': ctx.meta(values.size, blocks)}, [(2,)], 1)


def cc_score(ctx,score,valid):
    blocks=(score.size+TILE-1)//TILE
    sums,counts=ctx.call('cc_reduce_tiles', load_kernel(__package__, 'cc_reduce_tiles.metal'),
      {'score':score,'valid':valid,'meta':ctx.meta(score.size)},[(blocks,),(blocks,)],blocks*TILE,[mx.float32,mx.uint32])
    return ctx.call('cc_reduce_merge', load_kernel(__package__, 'cc_reduce_merge.metal'),
      {'sums':sums,'counts':counts,'meta':ctx.meta(blocks)},[(1,),(1,)],1,[mx.float32,mx.uint32])
