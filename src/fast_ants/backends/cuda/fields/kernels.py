"""Device displacement composition, norm controls, and inverse updates."""
import numpy as np
from fast_ants.backends.cuda import reductions
from fast_ants.backends.cuda.runtime import cp


def multiply(ctx, values, factor):
    return ctx.call('multiply', 'out0[i]=data[i]*factor[0];',
        {'data': values, 'factor': ctx.geometry([factor])}, [values.shape], values.size)


def compose(ctx, outer, inner, linear, offset, inverse):
    _, nz, ny, nx = inner.shape
    _, oz, oy, ox = outer.shape
    bx, by, bz = 32, 4, 2
    gx = (nx + bx - 1) // bx
    gy = (ny + by - 1) // by
    gz = (nz + bz - 1) // bz
    return ctx.call('compose3d', '''
      int3 n = make_int3(meta[0], meta[1], meta[2]);
      int3 src = make_int3(meta[3], meta[4], meta[5]);
      int px = int(blockIdx.x * blockDim.x + threadIdx.x);
      int py = int(blockIdx.y * blockDim.y + threadIdx.y);
      int pz = int(blockIdx.z * blockDim.z + threadIdx.z);
      if (px >= n.x || py >= n.y || pz >= n.z) return;
      unsigned int i = idx(px, py, pz, n);
      unsigned int N = static_cast<unsigned int>(n.x) * n.y * n.z;
      unsigned int O = static_cast<unsigned int>(src.x) * src.y * src.z;
      float invals[3] = {inner[i], inner[N + i], inner[2u * N + i]};
      float q[3];
      for (int c = 0; c < 3; c++) {
        float v = offset[c] + linear[c * 3] * float(px) + linear[c * 3 + 1] * float(py) + linear[c * 3 + 2] * float(pz);
        for (int j = 0; j < 3; j++) v += inverse[c * 3 + j] * invals[j];
        q[c] = v;
      }
      float3 point = make_float3(q[0], q[1], q[2]);
      bool valid = inside(point, src);
      if (!valid) {
        out0[i] = invals[0]; out0[N + i] = invals[1]; out0[2u * N + i] = invals[2];
        return;
      }
      point.x = fminf(fmaxf(point.x, 0.0f), float(src.x - 1));
      point.y = fminf(fmaxf(point.y, 0.0f), float(src.y - 1));
      point.z = fminf(fmaxf(point.z, 0.0f), float(src.z - 1));
      int3 lo = make_int3(int(floorf(point.x)), int(floorf(point.y)), int(floorf(point.z)));
      int3 hi = make_int3(min(lo.x + 1, src.x - 1), min(lo.y + 1, src.y - 1), min(lo.z + 1, src.z - 1));
      float3 d = make_float3(point.x - float(lo.x), point.y - float(lo.y), point.z - float(lo.z));
      unsigned int i000 = idx(lo.x, lo.y, lo.z, src), i100 = idx(hi.x, lo.y, lo.z, src);
      unsigned int i010 = idx(lo.x, hi.y, lo.z, src), i110 = idx(hi.x, hi.y, lo.z, src);
      unsigned int i001 = idx(lo.x, lo.y, hi.z, src), i101 = idx(hi.x, lo.y, hi.z, src);
      unsigned int i011 = idx(lo.x, hi.y, hi.z, src), i111 = idx(hi.x, hi.y, hi.z, src);
      for (int c = 0; c < 3; c++) {
        const float* a = outer + c * O;
        float aa = a[i000] + (a[i100] - a[i000]) * d.x;
        float bb = a[i010] + (a[i110] - a[i010]) * d.x;
        float cc = a[i001] + (a[i101] - a[i001]) * d.x;
        float dd = a[i011] + (a[i111] - a[i011]) * d.x;
        float l = aa + (bb - aa) * d.y, h = cc + (dd - cc) * d.y;
        out0[c * N + i] = invals[c] + (l + (h - l) * d.z);
      }''',
      {'outer': outer, 'inner': inner, 'linear': ctx.geometry(linear), 'offset': ctx.geometry(offset),
       'inverse': ctx.geometry(inverse), 'meta': ctx.meta(nx, ny, nz, ox, oy, oz)},
      [inner.shape], nx * ny * nz, grid=(gx, gy, gz), block=(bx, by, bz))


def scale_factor_device(ctx, max_vec, spacing, learning_rate):
    """Compute scalar scaling factor on device in FP64 without a host sync."""
    target = float(np.float32(learning_rate))
    params = np.ascontiguousarray([*spacing, target], np.float64).view(np.uint32)
    return ctx.call('scale_factor_from_max_vec_fp64', '''
      const double* p = reinterpret_cast<const double*>(params);
      double s0 = double(max_vec[0]) / p[0];
      double s1 = double(max_vec[1]) / p[1];
      double s2 = double(max_vec[2]) / p[2];
      double max_norm = sqrt(s0 * s0 + s1 * s1 + s2 * s2);
      out0[0] = (max_norm > 0.0) ? float(p[3] / max_norm) : float(p[3]);''',
      {'max_vec': max_vec, 'params': ctx.geometry(params, dtype=np.uint32)},
      [(1,)], 1)


def scaled_compose_device(ctx, outer, inner, linear, offset, inverse, factor_dev):
    """Compose (factor * outer)(x + inner(x)) + inner(x) using device scalar factor without host sync."""
    _, nz, ny, nx = inner.shape
    _, oz, oy, ox = outer.shape
    bx, by, bz = 32, 4, 2
    gx = (nx + bx - 1) // bx
    gy = (ny + by - 1) // by
    gz = (nz + bz - 1) // bz
    return ctx.call('scaled_compose3d', '''
      int3 n = make_int3(meta[0], meta[1], meta[2]);
      int3 src = make_int3(meta[3], meta[4], meta[5]);
      int px = int(blockIdx.x * blockDim.x + threadIdx.x);
      int py = int(blockIdx.y * blockDim.y + threadIdx.y);
      int pz = int(blockIdx.z * blockDim.z + threadIdx.z);
      if (px >= n.x || py >= n.y || pz >= n.z) return;
      float factor = factor_dev[0];
      unsigned int i = idx(px, py, pz, n);
      unsigned int N = static_cast<unsigned int>(n.x) * n.y * n.z;
      unsigned int O = static_cast<unsigned int>(src.x) * src.y * src.z;
      float invals[3] = {inner[i], inner[N + i], inner[2u * N + i]};
      float q[3];
      for (int c = 0; c < 3; c++) {
        float v = offset[c] + linear[c * 3] * float(px) + linear[c * 3 + 1] * float(py) + linear[c * 3 + 2] * float(pz);
        for (int j = 0; j < 3; j++) v += inverse[c * 3 + j] * invals[j];
        q[c] = v;
      }
      float3 point = make_float3(q[0], q[1], q[2]);
      if (!inside(point, src)) {
        out0[i] = invals[0]; out0[N + i] = invals[1]; out0[2u * N + i] = invals[2];
        return;
      }
      point.x = fminf(fmaxf(point.x, 0.0f), float(src.x - 1));
      point.y = fminf(fmaxf(point.y, 0.0f), float(src.y - 1));
      point.z = fminf(fmaxf(point.z, 0.0f), float(src.z - 1));
      int3 lo = make_int3(int(floorf(point.x)), int(floorf(point.y)), int(floorf(point.z)));
      int3 hi = make_int3(min(lo.x + 1, src.x - 1), min(lo.y + 1, src.y - 1), min(lo.z + 1, src.z - 1));
      float3 d = make_float3(point.x - float(lo.x), point.y - float(lo.y), point.z - float(lo.z));
      unsigned int i000 = idx(lo.x, lo.y, lo.z, src), i100 = idx(hi.x, lo.y, lo.z, src);
      unsigned int i010 = idx(lo.x, hi.y, lo.z, src), i110 = idx(hi.x, hi.y, lo.z, src);
      unsigned int i001 = idx(lo.x, lo.y, hi.z, src), i101 = idx(hi.x, lo.y, hi.z, src);
      unsigned int i011 = idx(lo.x, hi.y, hi.z, src), i111 = idx(hi.x, hi.y, hi.z, src);
      for (int c = 0; c < 3; c++) {
        const float* a = outer + c * O;
        float v000 = a[i000] * factor, v100 = a[i100] * factor;
        float v010 = a[i010] * factor, v110 = a[i110] * factor;
        float v001 = a[i001] * factor, v101 = a[i101] * factor;
        float v011 = a[i011] * factor, v111 = a[i111] * factor;
        float aa = v000 + (v100 - v000) * d.x;
        float bb = v010 + (v110 - v010) * d.x;
        float cc = v001 + (v101 - v001) * d.x;
        float dd = v011 + (v111 - v011) * d.x;
        float l = aa + (bb - aa) * d.y, h = cc + (dd - cc) * d.y;
        out0[c * N + i] = invals[c] + (l + (h - l) * d.z);
      }''',
      {'outer': outer, 'inner': inner, 'linear': ctx.geometry(linear), 'offset': ctx.geometry(offset),
       'inverse': ctx.geometry(inverse), 'factor_dev': factor_dev, 'meta': ctx.meta(nx, ny, nz, ox, oy, oz)},
      [inner.shape], nx * ny * nz, grid=(gx, gy, gz), block=(bx, by, bz))


def residual_arrays(ctx, outer, current, inverse, spacing):
    """Queue the exact residual and voxel norm arrays without a host read."""
    _, nz, ny, nx = current.shape
    residual, values = ctx.call('inverse_residual_norms', '''
      int3 n=make_int3(meta[0],meta[1],meta[2]),p=xyz(i,n);unsigned int N=meta[0]*meta[1]*meta[2];
      float u0=current[i],u1=current[N+i],u2=current[2*N+i];
      float dx=inverse[0]*u0+inverse[1]*u1+inverse[2]*u2;
      float dy=inverse[3]*u0+inverse[4]*u1+inverse[5]*u2;
      float dz=inverse[6]*u0+inverse[7]*u1+inverse[8]*u2;
      LocalAxis x=local_axis(p.x,dx,n.x),y=local_axis(p.y,dy,n.y),z=local_axis(p.z,dz,n.z);
      bool valid=x.valid&&y.valid&&z.valid;float squared=0.0f;
      for(int c=0;c<3;c++){
        float value=current[c*N+i];
        if(valid){
          const float* data=outer+c*N;
          float a=data[idx(x.lo,y.lo,z.lo,n)]+(data[idx(x.hi,y.lo,z.lo,n)]-data[idx(x.lo,y.lo,z.lo,n)])*x.fraction;
          float b=data[idx(x.lo,y.hi,z.lo,n)]+(data[idx(x.hi,y.hi,z.lo,n)]-data[idx(x.lo,y.hi,z.lo,n)])*x.fraction;
          float low=data[idx(x.lo,y.lo,z.hi,n)]+(data[idx(x.hi,y.lo,z.hi,n)]-data[idx(x.lo,y.lo,z.hi,n)])*x.fraction;
          float high=data[idx(x.lo,y.hi,z.hi,n)]+(data[idx(x.hi,y.hi,z.hi,n)]-data[idx(x.lo,y.hi,z.hi,n)])*x.fraction;
          float lo=a+(b-a)*y.fraction,hi=low+(high-low)*y.fraction;
          value+=lo+(hi-lo)*z.fraction;
        }
        out0[c*N+i]=value;float v=value/spacing[c];squared+=v*v;
      }
      out1[i]=sqrtf(squared);''',
      {'outer': outer, 'current': current, 'inverse': ctx.geometry(inverse), 'spacing': ctx.geometry(spacing),
       'meta': ctx.meta(nx, ny, nz)}, [current.shape, current.shape[1:]], nx * ny * nz)
    return residual, values


def residual_tiles_nonorm(ctx, outer, current, inverse, spacing):
    """Compute inverse residual and block-reduced norm sums/maxima without a full norms array."""
    _, nz, ny, nx = current.shape
    bx, by, bz = 32, 4, 2
    gx = (nx + bx - 1) // bx
    gy = (ny + by - 1) // by
    gz = (nz + bz - 1) // bz
    nblocks = gx * gy * gz
    nvox = nx * ny * nz
    residual, block_sums, block_maxes = ctx.call('inverse_residual_tiles_nonorm', '''
      int3 n = make_int3(meta[0], meta[1], meta[2]);
      int px = int(blockIdx.x * 32u + threadIdx.x);
      int py = int(blockIdx.y * 4u + threadIdx.y);
      int pz = int(blockIdx.z * 2u + threadIdx.z);
      unsigned int t = (threadIdx.z * 4u + threadIdx.y) * 32u + threadIdx.x;
      unsigned int lane = t & 31u, warp = t >> 5;
      float my_norm = 0.0f;
      if (px < n.x && py < n.y && pz < n.z) {
        unsigned int i = idx(px, py, pz, n);
        unsigned int N = static_cast<unsigned int>(n.x) * n.y * n.z;
        float u0 = current[i], u1 = current[N + i], u2 = current[2u * N + i];
        float dx = inverse[0] * u0 + inverse[1] * u1 + inverse[2] * u2;
        float dy = inverse[3] * u0 + inverse[4] * u1 + inverse[5] * u2;
        float dz = inverse[6] * u0 + inverse[7] * u1 + inverse[8] * u2;
        LocalAxis x = local_axis(px, dx, n.x), y = local_axis(py, dy, n.y), z = local_axis(pz, dz, n.z);
        bool valid = x.valid && y.valid && z.valid;
        unsigned int i000 = 0u, i100 = 0u, i010 = 0u, i110 = 0u, i001 = 0u, i101 = 0u, i011 = 0u, i111 = 0u;
        if (valid) {
          i000 = idx(x.lo, y.lo, z.lo, n); i100 = idx(x.hi, y.lo, z.lo, n);
          i010 = idx(x.lo, y.hi, z.lo, n); i110 = idx(x.hi, y.hi, z.lo, n);
          i001 = idx(x.lo, y.lo, z.hi, n); i101 = idx(x.hi, y.lo, z.hi, n);
          i011 = idx(x.lo, y.hi, z.hi, n); i111 = idx(x.hi, y.hi, z.hi, n);
        }
        float uvals[3] = {u0, u1, u2};
        float squared = 0.0f;
        for (int c = 0; c < 3; c++) {
          float value = uvals[c];
          if (valid) {
            const float* data = outer + c * N;
            float a = data[i000] + (data[i100] - data[i000]) * x.fraction;
            float b = data[i010] + (data[i110] - data[i010]) * x.fraction;
            float low = data[i001] + (data[i101] - data[i001]) * x.fraction;
            float high = data[i011] + (data[i111] - data[i011]) * x.fraction;
            float lo = a + (b - a) * y.fraction, hi = low + (high - low) * y.fraction;
            value += lo + (hi - lo) * z.fraction;
          }
          out0[c * N + i] = value;
          float v = value / spacing[c];
          squared += v * v;
        }
        my_norm = sqrtf(squared);
      }
      float s = my_norm, mx = my_norm;
      for (int shift = 16; shift > 0; shift >>= 1) {
        float os = __shfl_down_sync(0xffffffffu, s, shift);
        float om = __shfl_down_sync(0xffffffffu, mx, shift);
        s += os;
        mx = (!isfinite(om) || !isfinite(mx)) ? (mx + om) : fmaxf(mx, om);
      }
      __shared__ float ws[8], wm[8];
      if (lane == 0u) { ws[warp] = s; wm[warp] = mx; }
      __syncthreads();
      if (t < 32u) {
        float bs = (t < 8u) ? ws[t] : 0.0f;
        float bm = (t < 8u) ? wm[t] : 0.0f;
        for (int shift = 4; shift > 0; shift >>= 1) {
          float os = __shfl_down_sync(0xffffffffu, bs, shift);
          float om = __shfl_down_sync(0xffffffffu, bm, shift);
          bs += os;
          bm = (!isfinite(om) || !isfinite(bm)) ? (bm + om) : fmaxf(bm, om);
        }
        if (t == 0u) {
          unsigned int bid = (blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x;
          out1[bid] = bs;
          out2[bid] = bm;
        }
      }''',
      {'outer': outer, 'current': current, 'inverse': ctx.geometry(inverse), 'spacing': ctx.geometry(spacing),
       'meta': ctx.meta(nx, ny, nz)}, [current.shape, (nblocks,), (nblocks,)], nblocks * 256,
      grid=(gx, gy, gz), block=(bx, by, bz))
    return residual, (block_sums, block_maxes, nvox)


def residual_controls(ctx, outer, current, inverse, spacing):
    """Queue the exact residual, row Kahan reduction and device controls."""
    residual, values = residual_arrays(ctx, outer, current, inverse, spacing)
    return residual, values, reductions.row_norms(ctx, values)


def guarded_norms(ctx, values, mean, maximum, mean_tolerance=None):
    """Apply the existing finite and near-threshold scalar controls."""
    if not np.isfinite([mean, maximum]).all():
        raise ValueError('Inverse residual norms must be finite')
    if mean_tolerance is not None:
        scale = max(float(mean), float(mean_tolerance), np.finfo(np.float32).tiny)
        if abs(float(mean) - mean_tolerance) <= 32 * np.finfo(np.float32).eps * scale:
            mean, maximum = ctx.control(reductions.serial_norms(ctx, values), 'inverse_norms_guard', 2)
    return float(mean), float(maximum)


def guarded_norms_nonorm(ctx, residual, spacing, mean, maximum, mean_tolerance=None):
    """Apply finite and near-threshold scalar guards directly from a residual field."""
    if not np.isfinite([mean, maximum]).all():
        raise ValueError('Inverse residual norms must be finite')
    if mean_tolerance is not None:
        scale = max(float(mean), float(mean_tolerance), np.finfo(np.float32).tiny)
        if abs(float(mean) - mean_tolerance) <= 32 * np.finfo(np.float32).eps * scale:
            mean, maximum = ctx.control(reductions.residual_serial_norms(ctx, residual, spacing),
                                        'inverse_norms_guard', 2)
    return float(mean), float(maximum)


def residual_norms(ctx, outer, current, inverse, spacing, mean_tolerance=None):
    """Evaluate the CPU FP32 inverse's integer-origin local interpolant."""
    residual, values, controls = residual_controls(ctx, outer, current, inverse, spacing)
    mean, maximum = ctx.control(controls, 'inverse_norms', 2)
    mean, maximum = guarded_norms(ctx, values, mean, maximum, mean_tolerance)
    return residual, values, mean, maximum


def maximum_control(ctx, field, spacing):
    candidate = reductions.maximum_vector(ctx, field, spacing)
    values = ctx.control(candidate, 'maximum_vector', 3).astype(np.float64) / np.asarray(spacing, np.float64)
    maximum = float(np.sqrt(values @ values))
    if not np.isfinite(maximum):
        raise ValueError('Displacement norms must be finite')
    return maximum


def inverse_step(ctx, current, residual, norms, maximum, epsilon, enforce_boundary):
    _, nz, ny, nx = current.shape
    return ctx.call('inverse_step', '''unsigned int N=meta[0]*meta[1]*meta[2];
      int3 n=make_int3(meta[0],meta[1],meta[2]),p=xyz(i,n);float maximum=params[0],eps=params[1];
      float factor=norms[i]>eps*maximum?eps*maximum/norms[i]:1.0f;
      for(int c=0;c<3;c++){float v=current[c*N+i]-residual[c*N+i]*factor*eps;
        out0[c*N+i]=meta[3]&&edge(p,n)?0.0f:v;}''',
      {'current': current, 'residual': residual, 'norms': norms, 'params': ctx.geometry([maximum, epsilon]),
       'meta': ctx.meta(nx, ny, nz, int(enforce_boundary))}, [current.shape], nx * ny * nz)


def inverse_step_device(ctx, current, residual, norms, controls, index, epsilon, enforce_boundary):
    """Queue an immutable update using the already reduced device maximum."""
    _, nz, ny, nx = current.shape
    return ctx.call('inverse_step_device_max', '''unsigned int N=meta[0]*meta[1]*meta[2];
      int3 n=make_int3(meta[0],meta[1],meta[2]),p=xyz(i,n);
      float maximum=controls[2*meta[4]+1],eps=params[0];
      float factor=norms[i]>eps*maximum?eps*maximum/norms[i]:1.0f;
      for(int c=0;c<3;c++){float v=current[c*N+i]-residual[c*N+i]*factor*eps;
        out0[c*N+i]=meta[3]&&edge(p,n)?0.0f:v;}''',
      {'current': current, 'residual': residual, 'norms': norms, 'controls': controls,
       'params': ctx.geometry([epsilon]), 'meta': ctx.meta(nx, ny, nz, int(enforce_boundary), index)},
      [current.shape], nx * ny * nz)


def inverse_step_nonorm(ctx, current, residual, spacing, maximum, epsilon, enforce_boundary):
    """Queue an immutable update recomputing norms from residual without norms scratch."""
    _, nz, ny, nx = current.shape
    bx, by, bz = min(nx, 32), min(ny, 4), min(nz, 2)
    gx, gy, gz = (nx + bx - 1) // bx, (ny + by - 1) // by, (nz + bz - 1) // bz
    return ctx.call('inverse_step_nonorm3d', '''
      int3 n = make_int3(meta[0], meta[1], meta[2]);
      int px = int(blockIdx.x * blockDim.x + threadIdx.x);
      int py = int(blockIdx.y * blockDim.y + threadIdx.y);
      int pz = int(blockIdx.z * blockDim.z + threadIdx.z);
      if (px >= n.x || py >= n.y || pz >= n.z) return;
      unsigned int i = idx(px, py, pz, n);
      unsigned int N = static_cast<unsigned int>(n.x) * n.y * n.z;
      float r0 = residual[i], r1 = residual[N + i], r2 = residual[2u * N + i];
      float s0 = r0 / spacing[0], s1 = r1 / spacing[1], s2 = r2 / spacing[2];
      float norm = sqrtf(s0 * s0 + s1 * s1 + s2 * s2);
      float maximum = params[0], eps = params[1];
      float factor = norm > eps * maximum ? eps * maximum / norm : 1.0f;
      bool bnd = meta[3] && (px == 0 || py == 0 || pz == 0 || px == n.x - 1 || py == n.y - 1 || pz == n.z - 1);
      out0[i] = bnd ? 0.0f : current[i] - r0 * factor * eps;
      out0[N + i] = bnd ? 0.0f : current[N + i] - r1 * factor * eps;
      out0[2u * N + i] = bnd ? 0.0f : current[2u * N + i] - r2 * factor * eps;''',
      {'current': current, 'residual': residual, 'spacing': ctx.geometry(spacing),
       'params': ctx.geometry([maximum, epsilon]), 'meta': ctx.meta(nx, ny, nz, int(enforce_boundary))},
      [current.shape], nx * ny * nz, grid=(gx, gy, gz), block=(bx, by, bz))


def inverse_step_device_nonorm(ctx, current, residual, spacing, controls, index, epsilon, enforce_boundary):
    """Queue an immutable update using device controls and no full norms buffer."""
    _, nz, ny, nx = current.shape
    bx, by, bz = min(nx, 32), min(ny, 4), min(nz, 2)
    gx, gy, gz = (nx + bx - 1) // bx, (ny + by - 1) // by, (nz + bz - 1) // bz
    return ctx.call('inverse_step_device_nonorm3d', '''
      int3 n = make_int3(meta[0], meta[1], meta[2]);
      int px = int(blockIdx.x * blockDim.x + threadIdx.x);
      int py = int(blockIdx.y * blockDim.y + threadIdx.y);
      int pz = int(blockIdx.z * blockDim.z + threadIdx.z);
      if (px >= n.x || py >= n.y || pz >= n.z) return;
      unsigned int i = idx(px, py, pz, n);
      unsigned int N = static_cast<unsigned int>(n.x) * n.y * n.z;
      float r0 = residual[i], r1 = residual[N + i], r2 = residual[2u * N + i];
      float s0 = r0 / spacing[0], s1 = r1 / spacing[1], s2 = r2 / spacing[2];
      float norm = sqrtf(s0 * s0 + s1 * s1 + s2 * s2);
      float maximum = controls[2u * meta[4] + 1u], eps = params[0];
      float factor = norm > eps * maximum ? eps * maximum / norm : 1.0f;
      bool bnd = meta[3] && (px == 0 || py == 0 || pz == 0 || px == n.x - 1 || py == n.y - 1 || pz == n.z - 1);
      out0[i] = bnd ? 0.0f : current[i] - r0 * factor * eps;
      out0[N + i] = bnd ? 0.0f : current[N + i] - r1 * factor * eps;
      out0[2u * N + i] = bnd ? 0.0f : current[2u * N + i] - r2 * factor * eps;''',
      {'current': current, 'residual': residual, 'spacing': ctx.geometry(spacing), 'controls': controls,
       'params': ctx.geometry([epsilon]), 'meta': ctx.meta(nx, ny, nz, int(enforce_boundary), index)},
      [current.shape], nx * ny * nz, grid=(gx, gy, gz), block=(bx, by, bz))
