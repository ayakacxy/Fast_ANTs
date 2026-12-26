"""Paired update controls and scale-before-interpolation field composition.

The maximum-vector reductions are the existing deterministic GPU operators.
Only their two three-component controls share a host read. The bounded host
FP64 norm and FP32 scale assignments match ``MetalOps.scale``. Composition
multiplies each sampled vertex before the original ``sample1`` interpolation,
so it does not allocate or scan a separate scaled update field.
"""

import numpy as np

from fast_ants._kernels import load_kernel
from fast_ants.backends.metal import dense
from fast_ants.backends.metal import reductions
from fast_ants.backends.metal.runtime import mx


# Keep the same uncontracted lerps as common.metal sample1. The header disables
# implicit FMA/reassociation, and every vertex multiplication stores a float
# before either differences or interpolation weights are applied. In particular,
# sample1(unscaled)*factor would cross the old FP32 assignment boundaries.
_SCALED_COMPOSE = dense._COMPOSE_COORDINATES + load_kernel(__package__, 'scaled_compose32_body.metal')


def _compose_scaled(ctx, outer, inner, factor):
    inverse=outer.grid.lps_to_index[:3,:3]
    linear=inverse@inner.grid.index_to_lps[:3,:3]
    offset=inverse@(inner.grid.origin-outer.grid.origin)
    _,nz,ny,nx=inner.data.shape
    _,oz,oy,ox=outer.data.shape
    return ctx.call('scaled_compose32',_SCALED_COMPOSE,
        {'outer':outer.data,'inner':inner.data,
         'linear':ctx.upload(linear),'offset':ctx.upload(offset),
         'inverse':ctx.upload(inverse),'factor':ctx.upload([factor]),
         'meta':ctx.meta(nx,ny,nz,ox,oy,oz)},
        [inner.data.shape],nx*ny*nz)


def scaled_compose_pair(ops, fields, inners, learning_rate=.1):
    """Return ``(first, second, first_scale, second_scale)`` without scaled fields.

    Each output lives on its own inner field's grid; source/output geometry
    need not match. The public scale detail dictionaries retain their existing
    meanings. Explicit configurations without ``parallel_max`` use the old
    independent scale/compose route, including serial selection and tie rules.
    Inputs are never mutated. Callers needing captured scaled intermediate
    fields should continue to use that old route.
    """
    from fast_ants.backends.metal.types import MetalField

    if len(fields)!=2 or len(inners)!=2:
        raise ValueError('Paired scaled composition needs two updates and two inner fields')
    if not all(isinstance(value,MetalField) for value in (*fields,*inners)):
        raise ValueError('Paired scaled composition requires Metal fields')
    if not np.isfinite(learning_rate) or learning_rate<0:
        raise ValueError('Invalid learning rate')
    ctx=ops.context
    if 'parallel_max' not in ctx.optimizations:
        first,first_scale=ops.scale(fields[0],learning_rate)
        second,second_scale=ops.scale(fields[1],learning_rate)
        return (ops.compose(first,inners[0]),ops.compose(second,inners[1]),
                first_scale,second_scale)

    candidates=[reductions.maximum_vector(ctx,field.data,field.grid.spacing_xyz)
                for field in fields]
    packed=ctx.call('scaled_compose_maximum_pair32',
        load_kernel(__package__, 'scaled_compose_maximum_pair32.metal'),
        {'first':candidates[0],'second':candidates[1]},[(6,)],6)
    vectors=ctx.control(packed,'scaled_compose_maxima',6).reshape(2,3)
    target=float(np.float32(learning_rate))
    details=[]
    outputs=[]
    for field,inner,vector in zip(fields,inners,vectors):
        values=vector.astype(np.float64)/np.asarray(field.grid.spacing_xyz,np.float64)
        maximum=float(np.sqrt(values@values))
        factor=np.float32(target/maximum) if maximum>0 else np.float32(target)
        details.append({'maximum_spacing_scaled_norm':maximum,'scale':float(factor),
                        'effective_target':target})
        outputs.append(MetalField(_compose_scaled(ctx,field,inner,factor),inner.grid))
    return outputs[0],outputs[1],details[0],details[1]


def _compose_scaled_device(ctx, outer, inner, max_vector, spacing, target):
    """Compute scale factor on GPU from 3-component max vector and compose."""
    inverse = outer.grid.lps_to_index[:3, :3]
    linear = inverse @ inner.grid.index_to_lps[:3, :3]
    offset = inverse @ (inner.grid.origin - outer.grid.origin)
    _, nz, ny, nx = inner.data.shape
    _, oz, oy, ox = outer.data.shape
    same_grid = (outer.grid is inner.grid) or (
        outer.grid.shape_zyx == inner.grid.shape_zyx
        and np.array_equal(outer.grid.index_to_lps, inner.grid.index_to_lps))
    tg3d = (min(nx, 16), min(ny, 4), min(nz, 4))
    source = (f'#define SAME_GRID {1 if same_grid else 0}\n'
              + load_kernel(__package__, 'scaled_compose_device32.metal'))
    inputs = {
        'outer': outer.data, 'inner': inner.data, 'max_vec': max_vector,
        'spacing': ctx.upload(spacing), 'target': ctx.upload([target]),
        'inverse': ctx.upload(inverse),
        'meta': ctx.meta(nx, ny, nz, ox, oy, oz),
    }
    if not same_grid:
        inputs['linear'] = ctx.upload(linear)
        inputs['offset'] = ctx.upload(offset)
    name = 'scaled_compose_device_same32' if same_grid else 'scaled_compose_device32'
    return ctx.call(name, source, inputs, [inner.data.shape], nx * ny * nz,
                    grid=(nx, ny, nz), threadgroup=tg3d)


def scaled_compose_pair_device(ops, fields, inners, learning_rate=.1, *, max_tiles=(None, None)):
    """GPU-computed scale + compose without an intermediate CPU synchronization."""
    from fast_ants.backends.metal.types import MetalField

    ctx = ops.context
    target = float(np.float32(learning_rate))
    vectors = []
    for field, tiles in zip(fields, max_tiles):
        if tiles is not None:
            scores, indices = tiles
            n = field.data.size // 3
            vec = ctx.call('maximum_vector_merge',
              load_kernel('fast_ants.backends.metal', 'maximum_vector_merge.metal'),
              {'field': field.data, 'scores': scores, 'indices': indices,
               'meta': ctx.meta(n, scores.size)}, [(3,)], 1)
        else:
            vec = reductions.maximum_vector(ctx, field.data, field.grid.spacing_xyz)
        vectors.append(vec)
    outputs = [
        MetalField(_compose_scaled_device(ctx, field, inner, vec, field.grid.spacing_xyz, target), inner.grid)
        for field, inner, vec in zip(fields, inners, vectors)
    ]
    packed_max = ctx.call('scaled_compose_maximum_pair32',
        load_kernel(__package__, 'scaled_compose_maximum_pair32.metal'),
        {'first': vectors[0], 'second': vectors[1]}, [(6,)], 6)
    return outputs[0], outputs[1], packed_max, target
