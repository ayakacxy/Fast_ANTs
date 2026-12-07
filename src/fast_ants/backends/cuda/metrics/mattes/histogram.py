"""Fixed-bin GPU grouping and bounded shared-memory Mattes histograms.

The fixed sample order is prepared once per resolution. Each CUDA block owns
one fixed row and at most ``plan.tile`` samples. Value-only tiles with at most
32 bins use thread-private or warp-private shared rows and warp reductions.
Derivative tiles fuse coordinate mapping, trilinear interpolation, gradients,
and sparse Jacobian evaluation directly into shared FP32 histograms without
intermediate full-volume buffers; a warp-parallel compensated merge combines
tiles without global atomics.
"""

from dataclasses import dataclass
import numpy as np

from fast_ants.backends.cuda.runtime import cp


@dataclass
class FixedBinPlan:
    indices: object
    offsets: object
    task_offsets: object
    tasks: int
    bins: int
    tile: int = 4096


def fixed_bin_plan(ctx, fixed, bins, tile=4096):
    """Create a reusable device grouping, reading only the fixed marginal."""
    tile = int(tile)
    with ctx.device, ctx.stream:
        indices = cp.argsort(fixed).astype(cp.uint32)
        counts = cp.bincount(fixed, minlength=bins).astype(cp.uint32)
    marginal = ctx.control(counts, 'mattes_plan_counts', bins).astype(np.uint64)
    offsets = np.concatenate(([0], np.cumsum(marginal))).astype(np.uint32)
    tasks = np.concatenate(([0], np.cumsum((marginal + tile - 1) // tile))).astype(np.uint32)
    return FixedBinPlan(indices, ctx.upload(offsets, 'mattes_plan', np.uint32),
                        ctx.upload(tasks, 'mattes_plan', np.uint32), int(tasks[-1]), bins, tile)


def _merge_partial_tiles(ctx, partial, counts, plan, bins, channels):
    total_items = bins * bins * channels
    if total_items == 0 or plan.tasks == 0:
        raise ValueError('Empty Mattes histogram merge')
    # One warp (32 lanes) per output element (row, col, channel) keeps all SMs
    # busy even for value-only bins=32 (1024 warps -> 128 blocks of 256 threads).
    warps_per_block = 8
    block_threads = warps_per_block * 32
    grid_blocks = (total_items + warps_per_block - 1) // warps_per_block
    return ctx.call('mattes_grouped_merge_warp', '''
      unsigned int lane = threadIdx.x & 31u;
      unsigned int warp_in_block = threadIdx.x >> 5;
      unsigned int item = blockIdx.x * 8u + warp_in_block;
      unsigned int B = meta[0], K = meta[1];
      unsigned int stride = B * K;
      if (item >= B * stride) return;
      unsigned int row = item / stride;
      unsigned int column = item - row * stride;
      unsigned int t0 = tasks[row], t1 = tasks[row + 1];
      float2 total = make_float2(0.0f, 0.0f);
      for (unsigned int task = t0 + lane; task < t1; task += 32u) {
        total = compensated(total, partial[task * stride + column]);
      }
      float sum = total.x;
      for (int shift = 16; shift > 0; shift >>= 1) {
        sum += __shfl_down_sync(0xffffffffu, sum, shift);
      }
      if (lane == 0u) out0[item] = sum;
      if (column == 0u) {
        unsigned int count = 0u;
        for (unsigned int task = t0 + lane; task < t1; task += 32u) {
          count += counts[task];
        }
        for (int shift = 16; shift > 0; shift >>= 1) {
          count += __shfl_down_sync(0xffffffffu, count, shift);
        }
        if (lane == 0u) out1[row] = count;
      }''',
      {'partial': partial, 'counts': counts, 'tasks': plan.task_offsets, 'meta': ctx.meta(bins, channels)},
      [(bins, bins, channels), (bins,)], total_items * 32, [np.float32, np.uint32],
      grid=(grid_blocks,), block=(block_threads,))


def histograms(ctx, plan, moving, valid, intensity, bin_indices, fractions, moving_range, *,
               geometry=None, parameters=None, range_device=None, aggregate=False, private=False):
    """Return device joint/derivative bins and exact uint32 fixed counts."""
    bins = plan.bins
    tile = int(plan.tile)
    if parameters is None:
        parameters = intensity.shape[1]
    channels = parameters + 1
    if bins * channels > 8192:
        raise ValueError('CUDA Mattes shared histogram exceeds 8192 FP32 values per row')
    if geometry is None:
        inputs = {'intensity': intensity}
        local = ''
        component = 'intensity[n*P+p]'
    else:
        points, gradients, control, fixed = geometry
        inputs = {'points': points, 'gradients': gradients, 'control': control, 'fixed': fixed}
        local = '''
        const float* linear=reinterpret_cast<const float*>(control+24);
        const float* translation=linear+P*9;
        float position[3],intensity[P?P:1];
        for(int c=0;c<3;c++){
          float value=fixed[24+c];
          for(int j=0;j<3;j++)value+=fixed[15+c*3+j]*(points[3*n+j]-fixed[27+j]);
          position[c]=value;}
        for(unsigned int p=0;p<P;p++){
          float total=0;for(int c=0;c<3;c++){
            float spatial=translation[p*3+c];
            for(int j=0;j<3;j++)spatial=__fmaf_rn(linear[p*9+c*3+j],position[j],spatial);
            total=__fmaf_rn(gradients[3*n+c],spatial,total);}
          intensity[p]=total;}
        ''' if parameters else ''
        component = 'intensity[p]' if parameters else '0.0f'
    source = ('constexpr unsigned int B=' + str(bins) + ',P=' + str(parameters) + ',K=P+1,TILE=' + str(tile) + ';\n' + '''
      unsigned int t=threadIdx.x,task=blockIdx.x,row=0;
      while(task>=tasks[row+1])row++;
      unsigned int begin=offsets[row]+(task-tasks[row])*TILE;
      unsigned int end=min(offsets[row+1],begin+TILE);
      __shared__ float histogram[B*K];__shared__ unsigned int count;
      for(unsigned int q=t;q<B*K;q+=256)histogram[q]=0;
      if(t==0)count=0;__syncthreads();
      unsigned int selected=0;
      for(unsigned int q=begin+t;q<end;q+=256){
        unsigned int n=order[q];float value=moving[n];
        if(!valid[n]||value<range[0]||value>range[1])continue;
        selected++;int mi=bin_indices[n];float fraction=fractions[n];
        LOCAL_DERIVATIVES
        for(int k=0;k<4;k++){
          int column=mi+k-1;float argument=float(k-1)-fraction;
          VALUE_UPDATE
          float weight=cubic_derivative(argument);
          for(unsigned int p=0;p<P;p++)
            DERIVATIVE_UPDATE
        }
      }
      atomicAdd(&count,selected);__syncthreads();
      for(unsigned int q=t;q<B*K;q+=256)out0[task*B*K+q]=histogram[q];
      if(t==0)out1[task]=count;''').replace('LOCAL_DERIVATIVES', local).replace('COMPONENT', component)
    source = source.replace('VALUE_UPDATE', ('''
          #if __CUDA_ARCH__ >= 700
          unsigned int active=__activemask();
          unsigned int exact=__ballot_sync(active,fraction==0.0f);
          if(fraction==0.0f){
            unsigned int peers=__match_any_sync(exact,mi);
            if((t&31)==__ffs(peers)-1)atomicAdd(&histogram[column*K],cubic(argument)*float(__popc(peers)));
          }else atomicAdd(&histogram[column*K],cubic(argument));
          #else
          atomicAdd(&histogram[column*K],cubic(argument));
          #endif
          ''') if aggregate else
          'atomicAdd(&histogram[column*K],cubic(argument));')
    source = source.replace('DERIVATIVE_UPDATE',
        ('{float contribution=COMPONENT*weight;if(contribution!=0)atomicAdd(&histogram[column*K+p+1],contribution);}'
         if aggregate and geometry is not None and parameters else
         'atomicAdd(&histogram[column*K+p+1],COMPONENT*weight);').replace('COMPONENT', component))
    name = 'mattes_grouped_local_tiles' if geometry is not None else 'mattes_grouped_tiles'
    if aggregate:
        name += '_warp'
    if private and not parameters:
        name += '_private'
        source = ('constexpr unsigned int B=' + str(bins) + ',TILE=' + str(tile) + ';\n' + '''
          unsigned int t=threadIdx.x,task=blockIdx.x,row=0;
          while(task>=tasks[row+1])row++;
          unsigned int begin=offsets[row]+(task-tasks[row])*TILE;
          unsigned int end=min(offsets[row+1],begin+TILE);
          __shared__ float histogram[B*256];__shared__ unsigned int count;
          for(unsigned int column=0;column<B;column++)histogram[column*256+t]=0;
          if(t==0)count=0;__syncthreads();
          unsigned int selected=0;
          for(unsigned int q=begin+t;q<end;q+=256){
            unsigned int n=order[q];float value=moving[n];
            if(!valid[n]||value<range[0]||value>range[1])continue;
            selected++;int mi=bin_indices[n];float fraction=fractions[n];
            for(int k=0;k<4;k++){
              int column=mi+k-1;float argument=float(k-1)-fraction;
              histogram[column*256+t]+=cubic(argument);}}
          atomicAdd(&count,selected);__syncthreads();
          unsigned int lane=t&31,warp=t/32;
          for(unsigned int column=warp;column<B;column+=8){
            float total=0;
            for(unsigned int q=lane;q<256;q+=32)total+=histogram[column*256+q];
            for(int shift=16;shift;shift/=2)total+=__shfl_down_sync(0xffffffff,total,shift);
            if(lane==0)out0[task*B+column]=total;}
          if(t==0)out1[task]=count;''')
    partial, counts = ctx.call(name + '_b' + str(bins) + '_p' + str(parameters) + '_t' + str(tile), source,
        {'order': plan.indices, 'offsets': plan.offsets, 'tasks': plan.task_offsets,
         'moving': moving, 'valid': valid, **inputs, 'bin_indices': bin_indices,
         'fractions': fractions, 'range': ctx.upload(moving_range) if range_device is None else range_device},
        [(plan.tasks, bins, channels), (plan.tasks,)], plan.tasks * 256, [np.float32, np.uint32])
    return _merge_partial_tiles(ctx, partial, counts, plan, bins, channels)


def stream_histograms(ctx, plan, data, control, fixed, *, bins, parameters, moving_shape,
                      fixed_shape=None, points=None, zero_support=None,
                      aggregate=True, private=True):
    """Single-pass Mattes sampling, gradient, and histogram accumulation without global intermediates."""
    tile = int(plan.tile)
    channels = parameters + 1
    if bins * channels > 8192:
        raise ValueError('CUDA Mattes shared histogram exceeds 8192 FP32 values per row')
    mz, my, mx = moving_shape
    use_points = points is not None
    use_zs = zero_support is not None
    inputs = {
        'order': plan.indices,
        'offsets': plan.offsets,
        'tasks': plan.task_offsets,
        'data': data,
        'control': control,
        'fixed': fixed,
    }
    if use_points:
        inputs['points'] = points
        point_src = '''
          float pt0 = points[3u * n], pt1 = points[3u * n + 1u], pt2 = points[3u * n + 2u];
        '''
        meta_vals = (mx, my, mz)
    else:
        fz, fy, fx = fixed_shape
        point_src = '''
          unsigned int fnx = meta[3], fnxy = meta[4];
          unsigned int pz_u = n / fnxy;
          unsigned int rem_u = n - pz_u * fnxy;
          unsigned int py_u = rem_u / fnx;
          unsigned int px_u = rem_u - py_u * fnx;
          float pt0 = float(px_u), pt1 = float(py_u), pt2 = float(pz_u);
        '''
        meta_vals = (mx, my, mz, fx, fx * fy)
    if use_zs:
        inputs['zero_support'] = zero_support
        zs_src = '''
          int zsx = b.x + int(floorf(p.x));
          int zsy = b.y + int(floorf(p.y));
          int zsz = b.z + int(floorf(p.z));
          bool in_zs = (zsx >= 0 && zsx < mov_n.x - 1 && zsy >= 0 && zsy < mov_n.y - 1 && zsz >= 0 && zsz < mov_n.z - 1)
                       && zero_support[idx(zsx, zsy, zsz, mov_n)];
        '''
    else:
        zs_src = 'constexpr bool in_zs = false;'
    inputs['meta'] = ctx.meta(*meta_vals)

    common_sample = '''
      const int* integer = reinterpret_cast<const int*>(control);
      const int* bo = reinterpret_cast<const int*>(control + 9);
      const float* residual = reinterpret_cast<const float*>(control + 12);
      const float* offset = reinterpret_cast<const float*>(control + 21);
      int3 mov_n = make_int3(meta[0], meta[1], meta[2]);
      unsigned int t = threadIdx.x, task = blockIdx.x, row = 0;
      while (task >= tasks[row + 1]) row++;
      unsigned int begin = offsets[row] + (task - tasks[row]) * TILE;
      unsigned int end = min(offsets[row + 1], begin + TILE);
      bool zero_in_range = (0.0f >= fixed[30] && 0.0f <= fixed[31]);
    '''
    sample_body = '''
        unsigned int n = order[q];
        ''' + point_src + '''
        bool safe = true;
        float q0 = pt0 - fixed[0], q1 = pt1 - fixed[1], q2 = pt2 - fixed[2];
        if (!isfinite(q0) || fabsf(q0) > 1073741824.0f ||
            !isfinite(q1) || fabsf(q1) > 1073741824.0f ||
            !isfinite(q2) || fabsf(q2) > 1073741824.0f) safe = false;
        if (!safe) continue;
        int w0 = int(floorf(q0)), w1 = int(floorf(q1)), w2 = int(floorf(q2));
        float f0 = q0 - float(w0), f1 = q1 - float(w1), f2 = q2 - float(w2);
        int base[3]; float local[3];
        for (int c = 0; c < 3; c++) {
          long long anchor = bo[c]
            + static_cast<long long>(integer[3 * c]) * w0
            + static_cast<long long>(integer[3 * c + 1]) * w1
            + static_cast<long long>(integer[3 * c + 2]) * w2;
          float val = __fmaf_rn(residual[3 * c], float(w0), offset[c]);
          val = __fmaf_rn(residual[3 * c + 1], float(w1), val);
          val = __fmaf_rn(residual[3 * c + 2], float(w2), val);
          val = __fmaf_rn(float(integer[3 * c]) + residual[3 * c], f0, val);
          val = __fmaf_rn(float(integer[3 * c + 1]) + residual[3 * c + 1], f1, val);
          val = __fmaf_rn(float(integer[3 * c + 2]) + residual[3 * c + 2], f2, val);
          base[c] = anchor < -2147483647LL ? -2147483647 : (anchor > 2147483647LL ? 2147483647 : int(anchor));
          local[c] = val;
        }
        int3 b = make_int3(base[0], base[1], base[2]);
        float3 p = make_float3(local[0], local[1], local[2]);
        if (!local_inside(b, p, mov_n)) continue;
        ''' + zs_src + '''
        if (in_zs) {
          if (zero_in_range) { selected++; zero_hits++; }
          continue;
        }
        float value = local_at(data, b, p, mov_n);
        if (value < fixed[30] || value > fixed[31]) continue;
        selected++;
        float term = value / fixed[32] - fixed[33];
        int mi = min(max(int(term), 2), int(B) - 3);
        float fraction = term - float(mi);
    '''

    if parameters == 0:
        if private and bins <= 32:
            # 128 threads/block keeps shared histogram at B*128*4 <= 16 KiB,
            # allowing higher occupancy on Turing SMs with zero atomics and bank conflicts.
            block_threads = 128
            source = ('constexpr unsigned int B=' + str(bins) + ',TILE=' + str(tile) + ';\n' +
                      common_sample + '''
              __shared__ float histogram[B * 128];
              __shared__ unsigned int count;
              for (unsigned int column = 0; column < B; column++) histogram[column * 128 + t] = 0.0f;
              if (t == 0u) count = 0u;
              __syncthreads();
              unsigned int selected = 0u, zero_hits = 0u;
              for (unsigned int q = begin + t; q < end; q += 128u) {
                ''' + sample_body + '''
                for (int k = 0; k < 4; k++) {
                  int column = mi + k - 1;
                  float argument = float(k - 1) - fraction;
                  histogram[column * 128 + t] += cubic(argument);
                }
              }
              if (zero_hits > 0u && zero_in_range) {
                float zterm = 0.0f / fixed[32] - fixed[33];
                int zmi = min(max(int(zterm), 2), int(B) - 3);
                float zfrac = zterm - float(zmi);
                float zcnt = float(zero_hits);
                for (int k = 0; k < 4; k++) {
                  histogram[(zmi + k - 1) * 128 + t] += zcnt * cubic(float(k - 1) - zfrac);
                }
              }
              atomicAdd(&count, selected);
              __syncthreads();
              unsigned int lane = t & 31u, warp = t >> 5;
              for (unsigned int column = warp; column < B; column += 4u) {
                float total = 0.0f;
                for (unsigned int q = lane; q < 128u; q += 32u) total += histogram[column * 128 + q];
                for (int shift = 16; shift > 0; shift >>= 1) total += __shfl_down_sync(0xffffffffu, total, shift);
                if (lane == 0u) out0[task * B + column] = total;
              }
              if (t == 0u) out1[task] = count;
            ''')
            tag = '_priv128'
        else:
            block_threads = 256
            val_update = ('''
              #if __CUDA_ARCH__ >= 700
              unsigned int active = __activemask();
              unsigned int exact = __ballot_sync(active, fraction == 0.0f);
              if (fraction == 0.0f) {
                unsigned int peers = __match_any_sync(exact, mi);
                if ((t & 31u) == (__ffs(peers) - 1)) atomicAdd(&histogram[column], cubic(argument) * float(__popc(peers)));
              } else atomicAdd(&histogram[column], cubic(argument));
              #else
              atomicAdd(&histogram[column], cubic(argument));
              #endif
            ''' if aggregate else 'atomicAdd(&histogram[column], cubic(argument));')
            source = ('constexpr unsigned int B=' + str(bins) + ',TILE=' + str(tile) + ';\n' +
                      common_sample + '''
              __shared__ float histogram[B];
              __shared__ unsigned int count;
              for (unsigned int q = t; q < B; q += 256u) histogram[q] = 0.0f;
              if (t == 0u) count = 0u;
              __syncthreads();
              unsigned int selected = 0u, zero_hits = 0u;
              for (unsigned int q = begin + t; q < end; q += 256u) {
                ''' + sample_body + '''
                for (int k = 0; k < 4; k++) {
                  int column = mi + k - 1;
                  float argument = float(k - 1) - fraction;
                  ''' + val_update + '''
                }
              }
              if (zero_hits > 0u && zero_in_range) {
                float zterm = 0.0f / fixed[32] - fixed[33];
                int zmi = min(max(int(zterm), 2), int(B) - 3);
                float zfrac = zterm - float(zmi);
                float zcnt = float(zero_hits);
                for (int k = 0; k < 4; k++) {
                  atomicAdd(&histogram[zmi + k - 1], zcnt * cubic(float(k - 1) - zfrac));
                }
              }
              atomicAdd(&count, selected);
              __syncthreads();
              for (unsigned int q = t; q < B; q += 256u) out0[task * B + q] = histogram[q];
              if (t == 0u) out1[task] = count;
            ''')
            tag = '_warp' if aggregate else ''
    else:
        block_threads = 256
        # Keep all 32 warp lanes active on the uniform tile loop so Volta+ warp
        # match/ballot collectives reduce same-bin clusters without deadlocks.
        if aggregate:
            deriv_loop = '''
          unsigned int zero_hits = 0u;
          for (unsigned int q_base = begin; q_base < end; q_base += 256u) {
            unsigned int q = q_base + t;
            bool take = false;
            bool has_grad = false;
            int mi = -1;
            float fraction = 0.0f;
            float intensity[P];
            #pragma unroll
            for (unsigned int pr = 0; pr < P; pr++) intensity[pr] = 0.0f;
            if (q < end) {
              unsigned int n = order[q];
              ''' + point_src + '''
              bool safe = isfinite(pt0 - sh_fixed[0]) && fabsf(pt0 - sh_fixed[0]) <= 1073741824.0f
                       && isfinite(pt1 - sh_fixed[1]) && fabsf(pt1 - sh_fixed[1]) <= 1073741824.0f
                       && isfinite(pt2 - sh_fixed[2]) && fabsf(pt2 - sh_fixed[2]) <= 1073741824.0f;
              if (safe) {
                float q0 = pt0 - sh_fixed[0], q1 = pt1 - sh_fixed[1], q2 = pt2 - sh_fixed[2];
                int w0 = int(floorf(q0)), w1 = int(floorf(q1)), w2 = int(floorf(q2));
                float f0 = q0 - float(w0), f1 = q1 - float(w1), f2 = q2 - float(w2);
                int base[3]; float local[3];
                #pragma unroll
                for (int c = 0; c < 3; c++) {
                  long long anchor = bo[c]
                    + static_cast<long long>(integer[3 * c]) * w0
                    + static_cast<long long>(integer[3 * c + 1]) * w1
                    + static_cast<long long>(integer[3 * c + 2]) * w2;
                  float val = __fmaf_rn(residual[3 * c], float(w0), offset[c]);
                  val = __fmaf_rn(residual[3 * c + 1], float(w1), val);
                  val = __fmaf_rn(residual[3 * c + 2], float(w2), val);
                  val = __fmaf_rn(float(integer[3 * c]) + residual[3 * c], f0, val);
                  val = __fmaf_rn(float(integer[3 * c + 1]) + residual[3 * c + 1], f1, val);
                  val = __fmaf_rn(float(integer[3 * c + 2]) + residual[3 * c + 2], f2, val);
                  base[c] = anchor < -2147483647LL ? -2147483647 : (anchor > 2147483647LL ? 2147483647 : int(anchor));
                  local[c] = val;
                }
                int3 b = make_int3(base[0], base[1], base[2]);
                float3 p = make_float3(local[0], local[1], local[2]);
                if (local_inside(b, p, mov_n)) {
                  ''' + zs_src + '''
                  if (in_zs) {
                    if (zero_in_range) { selected++; zero_hits++; }
                  } else {
                    float value = local_at(data, b, p, mov_n);
                    if (value >= sh_fixed[30] && value <= sh_fixed[31]) {
                      take = true;
                      selected++;
                      float term = value / sh_fixed[32] - sh_fixed[33];
                      mi = min(max(int(term), 2), int(B) - 3);
                      fraction = term - float(mi);
                      float g[3] = {0.0f, 0.0f, 0.0f};
                      #pragma unroll
                      for (int c = 0; c < 3; c++) {
                        float3 a = make_float3(p.x + sh_fixed[3 + c], p.y + sh_fixed[6 + c], p.z + sh_fixed[9 + c]);
                        float3 m = make_float3(p.x - sh_fixed[3 + c], p.y - sh_fixed[6 + c], p.z - sh_fixed[9 + c]);
                        if (local_inside(b, a, mov_n) && local_inside(b, m, mov_n)) {
                          float d = (local_at(data, b, a, mov_n, value) - local_at(data, b, m, mov_n, value)) / sh_fixed[12 + c];
                          g[c] = d;
                          if (d != 0.0f) has_grad = true;
                        }
                      }
                      if (has_grad) {
                        float l0 = pt0 - sh_fixed[27], l1 = pt1 - sh_fixed[28], l2 = pt2 - sh_fixed[29];
                        float p_x = sh_fixed[24] + sh_fixed[15] * l0 + sh_fixed[16] * l1 + sh_fixed[17] * l2;
                        float p_y = sh_fixed[25] + sh_fixed[18] * l0 + sh_fixed[19] * l1 + sh_fixed[20] * l2;
                        float p_z = sh_fixed[26] + sh_fixed[21] * l0 + sh_fixed[22] * l1 + sh_fixed[23] * l2;
                        #pragma unroll
                        for (unsigned int pr = 0; pr < P; pr++) {
                          float total = 0.0f;
                          float s0 = __fmaf_rn(sh_lin[pr * 9 + 2], p_z, __fmaf_rn(sh_lin[pr * 9 + 1], p_y, __fmaf_rn(sh_lin[pr * 9 + 0], p_x, sh_tr[pr * 3 + 0])));
                          float s1 = __fmaf_rn(sh_lin[pr * 9 + 5], p_z, __fmaf_rn(sh_lin[pr * 9 + 4], p_y, __fmaf_rn(sh_lin[pr * 9 + 3], p_x, sh_tr[pr * 3 + 1])));
                          float s2 = __fmaf_rn(sh_lin[pr * 9 + 8], p_z, __fmaf_rn(sh_lin[pr * 9 + 7], p_y, __fmaf_rn(sh_lin[pr * 9 + 6], p_x, sh_tr[pr * 3 + 2])));
                          total = __fmaf_rn(g[2], s2, __fmaf_rn(g[1], s1, __fmaf_rn(g[0], s0, 0.0f)));
                          intensity[pr] = total;
                        }
                      }
                    }
                  }
                }
              }
            }
            float vw[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float dw[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (take) {
              if (fraction >= 0.0f && fraction < 1.0f) {
                float omf = 1.0f - fraction;
                float omf2 = omf * omf, f2 = fraction * fraction;
                vw[0] = (omf2 * omf) / 6.0f;
                vw[1] = __fmaf_rn(f2, __fmaf_rn(3.0f, fraction, -6.0f), 4.0f) / 6.0f;
                vw[2] = __fmaf_rn(omf2, __fmaf_rn(3.0f, omf, -6.0f), 4.0f) / 6.0f;
                vw[3] = (f2 * fraction) / 6.0f;
                if (has_grad) {
                  dw[0] = 0.5f * omf2;
                  dw[1] = -fraction * __fmaf_rn(1.5f, fraction, -2.0f);
                  dw[2] = omf * __fmaf_rn(1.5f, omf, -2.0f);
                  dw[3] = -0.5f * f2;
                }
              } else {
                for (int k = 0; k < 4; k++) {
                  float arg = float(k - 1) - fraction;
                  vw[k] = cubic(arg);
                  dw[k] = has_grad ? cubic_derivative(arg) : 0.0f;
                }
              }
            }
            #if __CUDA_ARCH__ >= 700
            unsigned int lane = t & 31u;
            unsigned int peers = __match_any_sync(0xffffffffu, mi);
            bool heavy = take && (__popc(peers) >= 4);
            if (take && !heavy) {
              for (int k = 0; k < 4; k++) {
                int col = mi + k - 1;
                atomicAdd(&histogram[col * K], vw[k]);
                if (has_grad) {
                  for (unsigned int pr = 0; pr < P; pr++) {
                    float contribution = intensity[pr] * dw[k];
                    if (contribution != 0.0f) atomicAdd(&histogram[col * K + pr + 1], contribution);
                  }
                }
              }
            }
            unsigned int todo = __ballot_sync(0xffffffffu, heavy);
            while (todo) {
              int lead = __ffs(todo) - 1;
              int tmi = __shfl_sync(0xffffffffu, mi, lead);
              unsigned int grp = __ballot_sync(0xffffffffu, heavy && (mi == tmi));
              todo &= ~grp;
              bool in_grp = (grp & (1u << lane)) != 0u;
              bool grp_grad = __any_sync(0xffffffffu, in_grp && has_grad);
              for (int k = 0; k < 4; k++) {
                float v_sum = in_grp ? vw[k] : 0.0f;
                for (int s = 16; s > 0; s >>= 1) v_sum += __shfl_down_sync(0xffffffffu, v_sum, s);
                if (lane == 0u && v_sum != 0.0f) atomicAdd(&histogram[(tmi + k - 1) * K], v_sum);
                if (grp_grad) {
                  float d0 = (in_grp && has_grad) ? dw[k] : 0.0f;
                  for (unsigned int pr = 0; pr < P; pr++) {
                    float dp = d0 * intensity[pr];
                    for (int s = 16; s > 0; s >>= 1) dp += __shfl_down_sync(0xffffffffu, dp, s);
                    if (lane == 0u && dp != 0.0f) atomicAdd(&histogram[(tmi + k - 1) * K + pr + 1], dp);
                  }
                }
              }
            }
            #else
            if (take) {
              for (int k = 0; k < 4; k++) {
                int col = mi + k - 1;
                atomicAdd(&histogram[col * K], vw[k]);
                if (has_grad) {
                  for (unsigned int pr = 0; pr < P; pr++) {
                    float contribution = intensity[pr] * dw[k];
                    if (contribution != 0.0f) atomicAdd(&histogram[col * K + pr + 1], contribution);
                  }
                }
              }
            }
            #endif
          }
          if (zero_hits > 0u && zero_in_range) {
            float zterm = 0.0f / sh_fixed[32] - sh_fixed[33];
            int zmi = min(max(int(zterm), 2), int(B) - 3);
            float zfrac = zterm - float(zmi);
            float zcnt = float(zero_hits);
            for (int k = 0; k < 4; k++) {
              atomicAdd(&histogram[(zmi + k - 1) * K], zcnt * cubic(float(k - 1) - zfrac));
            }
          }
            '''
        else:
            deriv_loop = '''
          unsigned int zero_hits = 0u;
          for (unsigned int q = begin + t; q < end; q += 256u) {
            ''' + sample_body + '''
            float g[3] = {0.0f, 0.0f, 0.0f};
            bool has_grad = false;
            for (int c = 0; c < 3; c++) {
              float3 a = make_float3(p.x + sh_fixed[3 + c], p.y + sh_fixed[6 + c], p.z + sh_fixed[9 + c]);
              float3 m = make_float3(p.x - sh_fixed[3 + c], p.y - sh_fixed[6 + c], p.z - sh_fixed[9 + c]);
              if (local_inside(b, a, mov_n) && local_inside(b, m, mov_n)) {
                float d = (local_at(data, b, a, mov_n, value) - local_at(data, b, m, mov_n, value)) / sh_fixed[12 + c];
                g[c] = d;
                if (d != 0.0f) has_grad = true;
              }
            }
            float intensity[P];
            if (has_grad) {
              float position[3];
              float l0 = pt0 - sh_fixed[27], l1 = pt1 - sh_fixed[28], l2 = pt2 - sh_fixed[29];
              for (int c = 0; c < 3; c++) {
                position[c] = sh_fixed[24 + c] + sh_fixed[15 + c * 3] * l0 + sh_fixed[15 + c * 3 + 1] * l1 + sh_fixed[15 + c * 3 + 2] * l2;
              }
              for (unsigned int pr = 0; pr < P; pr++) {
                float total = 0.0f;
                for (int c = 0; c < 3; c++) {
                  float spatial = sh_tr[pr * 3 + c];
                  for (int j = 0; j < 3; j++) spatial = __fmaf_rn(sh_lin[pr * 9 + c * 3 + j], position[j], spatial);
                  total = __fmaf_rn(g[c], spatial, total);
                }
                intensity[pr] = total;
              }
            }
            for (int k = 0; k < 4; k++) {
              int column = mi + k - 1;
              float argument = float(k - 1) - fraction;
              atomicAdd(&histogram[column * K], cubic(argument));
              if (has_grad) {
                float dweight = cubic_derivative(argument);
                for (unsigned int pr = 0; pr < P; pr++) {
                  float contribution = intensity[pr] * dweight;
                  if (contribution != 0.0f) atomicAdd(&histogram[column * K + pr + 1], contribution);
                }
              }
            }
          }
          if (zero_hits > 0u && zero_in_range) {
            float zterm = 0.0f / sh_fixed[32] - sh_fixed[33];
            int zmi = min(max(int(zterm), 2), int(B) - 3);
            float zfrac = zterm - float(zmi);
            float zcnt = float(zero_hits);
            for (int k = 0; k < 4; k++) {
              atomicAdd(&histogram[(zmi + k - 1) * K], zcnt * cubic(float(k - 1) - zfrac));
            }
          }
            '''
        source = ('constexpr unsigned int B=' + str(bins) + ',P=' + str(parameters) + ',K=P+1,TILE=' + str(tile) + ';\n' +
                  common_sample + '''
          const float* linear = reinterpret_cast<const float*>(control + 24);
          const float* translation = linear + P * 9;
          __shared__ float histogram[B * K];
          __shared__ float sh_fixed[34], sh_lin[P * 9], sh_tr[P * 3];
          __shared__ unsigned int count;
          for (unsigned int q = t; q < B * K; q += 256u) histogram[q] = 0.0f;
          if (t < 34u) sh_fixed[t] = fixed[t];
          for (unsigned int q = t; q < P * 9u; q += 256u) sh_lin[q] = linear[q];
          if (t < P * 3u) sh_tr[t] = translation[t];
          if (t == 0u) count = 0u;
          __syncthreads();
          unsigned int selected = 0u;
          ''' + deriv_loop + '''
          atomicAdd(&count, selected);
          __syncthreads();
          for (unsigned int q = t; q < B * K; q += 256u) out0[task * B * K + q] = histogram[q];
          if (t == 0u) out1[task] = count;
        ''')
        tag = '_warpmerge' if aggregate else ''

    kname = ('mattes_stream_' + ('pts_' if use_points else 'dense_') +
             ('zs_' if use_zs else '') + 'b' + str(bins) + '_p' + str(parameters) +
             '_t' + str(tile) + tag)
    partial, counts = ctx.call(kname, source, inputs,
        [(plan.tasks, bins, channels), (plan.tasks,)], plan.tasks * block_threads,
        [np.float32, np.uint32], grid=(plan.tasks,), block=(block_threads,))
    return _merge_partial_tiles(ctx, partial, counts, plan, bins, channels)
