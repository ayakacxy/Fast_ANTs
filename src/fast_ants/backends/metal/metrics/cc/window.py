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

from fast_ants.backends.metal import dense
from fast_ants.backends.metal.runtime import mx


MAX_RADIUS = 4

_SETUP = '''
  uint i=thread_position_in_grid.x,N=meta[0]*meta[1]*meta[2];
  int3 n=int3(meta[0],meta[1],meta[2]),p=xyz(i,n);int r=int(meta[3]);
'''

_X_STATS = _SETUP + '''
  // Invalid centers still summarize valid neighbors for the next axes.
  float f0=fixed[i],m0=moving[i];
  float2 sf=float2(0),sm=float2(0);uint count=0;
  for(int x=metal::max(0,p.x-r);x<metal::min(n.x,p.x+r+1);x++){
    uint j=idx(x,p.y,p.z,n);
    if(valid[j]){
      sf=compensated(sf,fixed[j]-f0);
      sm=compensated(sm,moving[j]-m0);count++;
    }
  }
  float af=count?sf.x/float(count):0.0f,am=count?sm.x/float(count):0.0f;
  float2 ff=float2(0),mm=float2(0),fm=float2(0);
  for(int x=metal::max(0,p.x-r);x<metal::min(n.x,p.x+r+1);x++){
    uint j=idx(x,p.y,p.z,n);
    if(valid[j]){
      float f=(fixed[j]-f0)-af,m=(moving[j]-m0)-am;
      ff=compensated(ff,f*f);mm=compensated(mm,m*m);fm=compensated(fm,f*m);
    }
  }
  out0[i]=af;out0[N+i]=am;
  out0[2u*N+i]=ff.x;out0[3u*N+i]=mm.x;out0[4u*N+i]=fm.x;
  out1[i]=count;
'''

_MERGE = '''
  float f0=fixed[i],m0=moving[i];
  float2 af=float2(0),am=float2(0),ff=float2(0),mm=float2(0),fm=float2(0);
  uint count=0;
  for(int s=metal::max(0,p.$AXIS-r);s<metal::min(n.$AXIS,p.$AXIS+r+1);s++){
    int3 q=p;q.$AXIS=s;uint j=idx(q.x,q.y,q.z,n),other_count=counts[j];
    if(!other_count)continue;
    // Move the neighbor's local mean into this center's intensity origin.
    float other_f=(fixed[j]-f0)+stats[j];
    float other_m=(moving[j]-m0)+stats[N+j];
    if(!count){
      af=float2(other_f,0.0f);am=float2(other_m,0.0f);
      ff=float2(stats[2u*N+j],0.0f);mm=float2(stats[3u*N+j],0.0f);
      fm=float2(stats[4u*N+j],0.0f);count=other_count;
    }else{
      uint merged_count=count+other_count;
      float ratio=float(other_count)/float(merged_count);
      float weight=float(count)*ratio,df=other_f-af.x,dm=other_m-am.x;
      ff=compensated(ff,stats[2u*N+j]);ff=compensated(ff,df*df*weight);
      mm=compensated(mm,stats[3u*N+j]);mm=compensated(mm,dm*dm*weight);
      fm=compensated(fm,stats[4u*N+j]);fm=compensated(fm,df*dm*weight);
      af=compensated(af,df*ratio);am=compensated(am,dm*ratio);
      count=merged_count;
    }
  }
'''

_Y_STATS = _SETUP + _MERGE.replace('$AXIS', 'y') + '''
  out0[i]=af.x;out0[N+i]=am.x;
  out0[2u*N+i]=ff.x;out0[3u*N+i]=mm.x;out0[4u*N+i]=fm.x;
  out1[i]=count;
'''

_Z_PAIR = _SETUP + '''
  for(int c=0;c<3;c++){out0[c*N+i]=0.0f;out1[c*N+i]=0.0f;}
  out2[i]=0.0f;if(!valid[i])return;
''' + _MERGE.replace('$AXIS', 'z') + '''
  // A valid center contributes to all three passes, so count is nonzero.
  float product=ff.x*mm.x,eps=cc_epsilon;
  float value=metal::abs(product)>eps?fm.x*fm.x/product:1.0f;
  if(ff.x>eps&&mm.x>eps){
    float forward_weight=2.0f*fm.x/product*(-af.x+fm.x/mm.x*am.x);
    float reverse_weight=2.0f*fm.x/product*(-am.x+fm.x/ff.x*af.x);
    for(int c=0;c<3;c++){
      out0[c*N+i]=forward_weight*moving_grad[c*N+i];
      out1[c*N+i]=reverse_weight*fixed_grad[c*N+i];
    }
  }
  out2[i]=-value;
'''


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
        valid = ctx.call('valid_ones', 'out0[thread_position_in_grid.x]=true;', {},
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

    stats_x = ctx.call('cc_window_x_unmasked32', '''
      uint3 p3 = thread_position_in_grid;
      int3 n = int3(int(meta[0]), int(meta[1]), int(meta[2]));
      if (int(p3.x) >= n.x || int(p3.y) >= n.y || int(p3.z) >= n.z) return;
      int3 p = int3(p3); int r = int(meta[3]);
      uint N = meta[0] * meta[1] * meta[2];
      uint i = idx(p.x, p.y, p.z, n);
      float f0 = fixed[i], m0 = moving[i];
      float2 sf = float2(0), sm = float2(0);
      int x0 = metal::max(0, p.x - r), x1 = metal::min(n.x, p.x + r + 1);
      uint count = uint(x1 - x0);
      uint row_base = uint((p.z * n.y + p.y) * n.x);
      for (int x = x0; x < x1; x++) {
        uint j = row_base + uint(x);
        sf = compensated(sf, fixed[j] - f0);
        sm = compensated(sm, moving[j] - m0);
      }
      float af = sf.x / float(count), am = sm.x / float(count);
      float2 ff = float2(0), mm = float2(0), fm = float2(0);
      for (int x = x0; x < x1; x++) {
        uint j = row_base + uint(x);
        float f = (fixed[j] - f0) - af, m = (moving[j] - m0) - am;
        ff = compensated(ff, f * f); mm = compensated(mm, m * m); fm = compensated(fm, f * m);
      }
      out0[i] = af; out0[N + i] = am;
      out0[2u * N + i] = ff.x; out0[3u * N + i] = mm.x; out0[4u * N + i] = fm.x;''',
      {**images, 'meta': metadata}, shapes, N, grid=grid3d, threadgroup=tg3d)

    stats_y = ctx.call('cc_window_y_unmasked32', '''
      uint3 p3 = thread_position_in_grid;
      int3 n = int3(int(meta[0]), int(meta[1]), int(meta[2]));
      if (int(p3.x) >= n.x || int(p3.y) >= n.y || int(p3.z) >= n.z) return;
      int3 p = int3(p3); int r = int(meta[3]);
      uint N = meta[0] * meta[1] * meta[2];
      uint i = idx(p.x, p.y, p.z, n);
      float f0 = fixed[i], m0 = moving[i];
      float2 af = float2(0), am = float2(0), ff = float2(0), mm = float2(0), fm = float2(0);
      uint other_count = uint(metal::min(n.x, p.x + r + 1) - metal::max(0, p.x - r));
      uint count = 0u;
      int y0 = metal::max(0, p.y - r), y1 = metal::min(n.y, p.y + r + 1);
      for (int s = y0; s < y1; s++) {
        uint j = idx(p.x, s, p.z, n);
        float other_f = (fixed[j] - f0) + stats[j];
        float other_m = (moving[j] - m0) + stats[N + j];
        if (!count) {
          af = float2(other_f, 0.0f); am = float2(other_m, 0.0f);
          ff = float2(stats[2u * N + j], 0.0f); mm = float2(stats[3u * N + j], 0.0f);
          fm = float2(stats[4u * N + j], 0.0f); count = other_count;
        } else {
          uint merged_count = count + other_count;
          float ratio = float(other_count) / float(merged_count);
          float weight = float(count) * ratio, df = other_f - af.x, dm = other_m - am.x;
          ff = compensated(ff, stats[2u * N + j]); ff = compensated(ff, df * df * weight);
          mm = compensated(mm, stats[3u * N + j]); mm = compensated(mm, dm * dm * weight);
          fm = compensated(fm, stats[4u * N + j]); fm = compensated(fm, df * dm * weight);
          af = compensated(af, df * ratio); am = compensated(am, dm * ratio);
          count = merged_count;
        }
      }
      out0[i] = af.x; out0[N + i] = am.x;
      out0[2u * N + i] = ff.x; out0[3u * N + i] = mm.x; out0[4u * N + i] = fm.x;''',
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
        )
        grad_compute = '''
          int coords[3] = {p.x, p.y, p.z};
          int dims[3] = {n.x, n.y, n.z};
          uint strides[3] = {1u, meta[0], meta[0] * meta[1]};
          int axes[3] = {AX0, AX1, AX2};
          float sgns[3] = {S0, S1, S2};
          for (int c = 0; c < 3; c++) {
            int ax = axes[c], k = coords[ax], d = dims[ax];
            float gf = 0.0f, gm = 0.0f;
            if (k < d - 1 && d >= 2) {
              uint st = strides[ax];
              float fpos = (fixed[i + st] - f0) * 0.5f;
              float fneg = (k > 0) ? ((fixed[i - st] - f0) + (f0 - fixed[i - st]) * 0.5f) : 0.0f;
              float mpos = (moving[i + st] - m0) * 0.5f;
              float mneg = (k > 0) ? ((moving[i - st] - m0) + (m0 - moving[i - st]) * 0.5f) : 0.0f;
              float inv_sp = 1.0f / spacing[c];
              gf = (sgns[c] > 0.0f ? (fpos - fneg) : (fneg - fpos)) * inv_sp;
              gm = (sgns[c] > 0.0f ? (mpos - mneg) : (mneg - mpos)) * inv_sp;
            }
            out0[c * N + i] = forward_weight * gm;
            out1[c * N + i] = reverse_weight * gf;
          }'''
        z_name = 'cc_window_z_pair_unmasked_axial32'
    else:
        grad_decl = ''
        grad_compute = '''
          for (int c = 0; c < 3; c++) {
            out0[c * N + i] = forward_weight * moving_grad[c * N + i];
            out1[c * N + i] = reverse_weight * fixed_grad[c * N + i];
          }'''
        z_name = 'cc_window_z_pair_unmasked32'

    fused_reduce = ('parallel_cc' in ctx.optimizations and not ctx.serial_cc_guard)
    z_body = '''
      int3 n = int3(int(meta[0]), int(meta[1]), int(meta[2]));
      int r = int(meta[3]);
      uint N = meta[0] * meta[1] * meta[2];
      float vscore = 0.0f;
      if (int(p3.x) < n.x && int(p3.y) < n.y && int(p3.z) < n.z) {
        int3 p = int3(p3);
        uint i = idx(p.x, p.y, p.z, n);
        float f0 = fixed[i], m0 = moving[i];
        float2 af = float2(0), am = float2(0), ff = float2(0), mm = float2(0), fm = float2(0);
        uint other_count = uint(metal::min(n.x, p.x + r + 1) - metal::max(0, p.x - r))
                         * uint(metal::min(n.y, p.y + r + 1) - metal::max(0, p.y - r));
        uint count = 0u;
        int z0 = metal::max(0, p.z - r), z1 = metal::min(n.z, p.z + r + 1);
        for (int s = z0; s < z1; s++) {
          uint j = idx(p.x, p.y, s, n);
          float other_f = (fixed[j] - f0) + stats[j];
          float other_m = (moving[j] - m0) + stats[N + j];
          if (!count) {
            af = float2(other_f, 0.0f); am = float2(other_m, 0.0f);
            ff = float2(stats[2u * N + j], 0.0f); mm = float2(stats[3u * N + j], 0.0f);
            fm = float2(stats[4u * N + j], 0.0f); count = other_count;
          } else {
            uint merged_count = count + other_count;
            float ratio = float(other_count) / float(merged_count);
            float weight = float(count) * ratio, df = other_f - af.x, dm = other_m - am.x;
            ff = compensated(ff, stats[2u * N + j]); ff = compensated(ff, df * df * weight);
            mm = compensated(mm, stats[3u * N + j]); mm = compensated(mm, dm * dm * weight);
            fm = compensated(fm, stats[4u * N + j]); fm = compensated(fm, df * dm * weight);
            af = compensated(af, df * ratio); am = compensated(am, dm * ratio);
            count = merged_count;
          }
        }
        float product = ff.x * mm.x, eps = cc_epsilon;
        float value = metal::abs(product) > eps ? fm.x * fm.x / product : 1.0f;
        if (ff.x > eps && mm.x > eps) {
          float forward_weight = 2.0f * fm.x / product * (-af.x + fm.x / mm.x * am.x);
          float reverse_weight = 2.0f * fm.x / product * (-am.x + fm.x / ff.x * af.x);
          ''' + grad_compute + '''
        } else {
          for (int c = 0; c < 3; c++) { out0[c * N + i] = 0.0f; out1[c * N + i] = 0.0f; }
        }
        vscore = -value;
      }'''

    z_inputs = {**images, 'stats': stats_y}
    if axial is not None:
        z_inputs['spacing'] = ctx.upload(spacing, 'cc_spacing')
    else:
        z_inputs['fixed_grad'] = fixed_gradient
        z_inputs['moving_grad'] = moving_gradient

    if fused_reduce:
        gx, gy, gz = (nx + 15) // 16, (ny + 3) // 4, (nz + 3) // 4
        blocks = gx * gy * gz
        z_inputs['meta'] = ctx.meta(nx, ny, nz, radius, gx, gy)
        z_source = dense._CC_FLOAT1_PREAMBLE + grad_decl + '''
          uint3 p3 = thread_position_in_grid, lt = thread_position_in_threadgroup;
          uint3 tgid = p3 / uint3(16u, 4u, 4u);
          uint tid = (lt.z * 4u + lt.y) * 16u + lt.x;
          threadgroup float s_sum[256];
        ''' + z_body + '''
          s_sum[tid] = vscore;
          threadgroup_barrier(mem_flags::mem_threadgroup);
          for (uint stride = 128u; stride > 0u; stride /= 2u) {
            if (tid < stride) s_sum[tid] += s_sum[tid + stride];
            threadgroup_barrier(mem_flags::mem_threadgroup);
          }
          if (tid == 0u) out2[(tgid.z * meta[5] + tgid.y) * meta[4] + tgid.x] = s_sum[0];'''
        forward, reverse, partial_scores = ctx.call(
            z_name + '_fused', z_source, z_inputs,
            [(3, nz, ny, nx), (3, nz, ny, nx), (blocks,)], N,
            grid=(gx * 16, gy * 4, gz * 4), threadgroup=(16, 4, 4),
        )
        del stats_y
        value_arr, count_arr = ctx.call('cc_reduce_merge_unmasked', '''
          float2 total = float2(0);
          for (uint b = 0; b < meta[0]; b++) total = compensated(total, sums[b]);
          out0[0] = meta[1] ? total.x / float(meta[1]) : 0.0f;
          out1[0] = meta[1];''',
          {'sums': partial_scores, 'meta': ctx.meta(blocks, N)},
          [(1,), (1,)], 1, [mx.float32, mx.uint32])
        if getattr(ctx, 'defer_cc_score', False):
            return forward, reverse, value_arr, count_arr
        return (forward, reverse,
                float(ctx.control(value_arr, 'cc_value')[0]),
                int(ctx.control(count_arr, 'cc_count')[0]))

    z_inputs['meta'] = metadata
    z_source = dense._CC_FLOAT1_PREAMBLE + grad_decl + '''
      uint3 p3 = thread_position_in_grid;
    ''' + z_body + '''
      if (int(p3.x) < n.x && int(p3.y) < n.y && int(p3.z) < n.z)
        out2[idx(int(p3.x), int(p3.y), int(p3.z), n)] = vscore;'''
    forward, reverse, score = ctx.call(
        z_name, z_source, z_inputs,
        [(3, nz, ny, nx), (3, nz, ny, nx), fixed.shape], N,
        grid=grid3d, threadgroup=tg3d,
    )
    del stats_y
    valid = ctx.call('valid_ones', 'out0[thread_position_in_grid.x]=true;', {},
                     [fixed.shape], N, [mx.bool_])
    value, count = dense._cc_score(ctx, score, valid)
    return forward, reverse, value, count
