"""Paired update controls and scale-before-interpolation field composition.

The maximum-vector reductions are the existing deterministic GPU operators.
Only their two three-component controls share a host read. The bounded host
FP64 norm and FP32 scale assignments match ``MetalOps.scale``. Composition
multiplies each sampled vertex before the original ``sample1`` interpolation,
so it does not allocate or scan a separate scaled update field.
"""

import numpy as np

from fast_ants.backends.metal import dense
from fast_ants.backends.metal import reductions
from fast_ants.backends.metal.runtime import mx


# Keep the same uncontracted lerps as common.metal sample1. The header disables
# implicit FMA/reassociation, and every vertex multiplication stores a float
# before either differences or interpolation weights are applied. In particular,
# sample1(unscaled)*factor would cross the old FP32 assignment boundaries.
_SCALED_COMPOSE = dense._COMPOSE_COORDINATES + '''
  for(int c=0;c<3;c++){
    float sampled=0.0f;
    if(valid){
      float3 point=metal::clamp(q,float3(0),float3(src-1));
      int3 lo=int3(metal::floor(point)),hi=metal::min(lo+1,src-1);
      float3 d=point-float3(lo);uint base=c*O;
      float a000=outer[base+idx(lo.x,lo.y,lo.z,src)]*factor[0];
      float a100=outer[base+idx(hi.x,lo.y,lo.z,src)]*factor[0];
      float a010=outer[base+idx(lo.x,hi.y,lo.z,src)]*factor[0];
      float a110=outer[base+idx(hi.x,hi.y,lo.z,src)]*factor[0];
      float a001=outer[base+idx(lo.x,lo.y,hi.z,src)]*factor[0];
      float a101=outer[base+idx(hi.x,lo.y,hi.z,src)]*factor[0];
      float a011=outer[base+idx(lo.x,hi.y,hi.z,src)]*factor[0];
      float a111=outer[base+idx(hi.x,hi.y,hi.z,src)]*factor[0];
      float aa=(a000-0.0f)+(a100-a000)*d.x;
      float bb=(a010-0.0f)+(a110-a010)*d.x;
      float cc=(a001-0.0f)+(a101-a001)*d.x;
      float dd=(a011-0.0f)+(a111-a011)*d.x;
      float low=aa+(bb-aa)*d.y,high=cc+(dd-cc)*d.y;
      sampled=low+(high-low)*d.z;
    }
    out0[c*N+i]=inner[c*N+i]+sampled;
  }'''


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
        'uint i=thread_position_in_grid.x;out0[i]=i<3u?first[i]:second[i-3u];',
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
    coord_block = ('''
      float3 q;
      for (int c = 0; c < 3; c++)
        q[c] = float(p[c])
             + inverse[c*3]*inner[i] + inverse[c*3+1]*inner[N+i] + inverse[c*3+2]*inner[2u*N+i];'''
        if same_grid else '''
      float3 q;
      for (int c = 0; c < 3; c++) {
        float v = offset[c] + linear[c*3]*float(p.x) + linear[c*3+1]*float(p.y) + linear[c*3+2]*float(p.z);
        for (int j = 0; j < 3; j++) v += inverse[c*3+j]*inner[j*N+i];
        q[c] = v;
      }''')
    source = '''
      uint3 p3 = thread_position_in_grid;
      int3 n = int3(meta[0], meta[1], meta[2]), src = int3(meta[3], meta[4], meta[5]);
      if (int(p3.x) >= n.x || int(p3.y) >= n.y || int(p3.z) >= n.z) return;
      int3 p = int3(p3); uint N = meta[0]*meta[1]*meta[2], O = meta[3]*meta[4]*meta[5];
      uint i = idx(p.x, p.y, p.z, n);
      float s0 = max_vec[0] / spacing[0], s1 = max_vec[1] / spacing[1], s2 = max_vec[2] / spacing[2];
      float maximum = metal::sqrt(s0*s0 + s1*s1 + s2*s2);
      float fac = maximum > 0.0f ? (target[0] / maximum) : target[0];
    ''' + coord_block + '''
      bool valid = inside(q, src);
      uint o000=0,o100=0,o010=0,o110=0,o001=0,o101=0,o011=0,o111=0;
      float dx=0,dy=0,dz=0;
      if (valid) {
        float3 pt = metal::clamp(q, float3(0), float3(src - 1));
        int3 lo = int3(metal::floor(pt)), hi = metal::min(lo + 1, src - 1);
        float3 d = pt - float3(lo); dx = d.x; dy = d.y; dz = d.z;
        o000 = idx(lo.x, lo.y, lo.z, src); o100 = idx(hi.x, lo.y, lo.z, src);
        o010 = idx(lo.x, hi.y, lo.z, src); o110 = idx(hi.x, hi.y, lo.z, src);
        o001 = idx(lo.x, lo.y, hi.z, src); o101 = idx(hi.x, lo.y, hi.z, src);
        o011 = idx(lo.x, hi.y, hi.z, src); o111 = idx(hi.x, hi.y, hi.z, src);
      }
      for (int c = 0; c < 3; c++) {
        float sampled = 0.0f;
        if (valid) {
          uint base = uint(c) * O;
          float a000 = outer[base + o000] * fac, a100 = outer[base + o100] * fac;
          float a010 = outer[base + o010] * fac, a110 = outer[base + o110] * fac;
          float a001 = outer[base + o001] * fac, a101 = outer[base + o101] * fac;
          float a011 = outer[base + o011] * fac, a111 = outer[base + o111] * fac;
          float aa = a000 + (a100 - a000) * dx;
          float bb = a010 + (a110 - a010) * dx;
          float cc = a001 + (a101 - a001) * dx;
          float dd = a011 + (a111 - a011) * dx;
          float low = aa + (bb - aa) * dy, high = cc + (dd - cc) * dy;
          sampled = low + (high - low) * dz;
        }
        out0[c * N + i] = inner[c * N + i] + sampled;
      }'''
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
            vec = ctx.call('maximum_vector_merge', '''float maximum=0;uint selected=0;
              for(uint b=0;b<meta[1];b++){
                if(scores[b]>maximum||(scores[b]==maximum&&indices[b]<selected)){
                  maximum=scores[b];selected=indices[b];}}
              for(int c=0;c<3;c++)out0[c]=field[c*meta[0]+selected];''',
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
        'uint i=thread_position_in_grid.x;out0[i]=i<3u?first[i]:second[i-3u];',
        {'first': vectors[0], 'second': vectors[1]}, [(6,)], 6)
    return outputs[0], outputs[1], packed_max, target
