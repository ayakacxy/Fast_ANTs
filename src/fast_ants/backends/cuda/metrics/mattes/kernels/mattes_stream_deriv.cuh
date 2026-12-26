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
unsigned int zero_hits = 0u;
#if AGGREGATE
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
#if USE_POINTS
    float pt0 = points[3u * n], pt1 = points[3u * n + 1u], pt2 = points[3u * n + 2u];
#else
    unsigned int fnx = meta[3], fnxy = meta[4];
    unsigned int pz_u = n / fnxy;
    unsigned int rem_u = n - pz_u * fnxy;
    unsigned int py_u = rem_u / fnx;
    unsigned int px_u = rem_u - py_u * fnx;
    float pt0 = float(px_u), pt1 = float(py_u), pt2 = float(pz_u);
#endif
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
#if USE_ZS
        int zsx = b.x + int(floorf(p.x));
        int zsy = b.y + int(floorf(p.y));
        int zsz = b.z + int(floorf(p.z));
        bool in_zs = (zsx >= 0 && zsx < mov_n.x - 1 && zsy >= 0 && zsy < mov_n.y - 1 && zsz >= 0 && zsz < mov_n.z - 1)
                     && zero_support[idx(zsx, zsy, zsz, mov_n)];
#else
        constexpr bool in_zs = false;
#endif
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
#else
for (unsigned int q = begin + t; q < end; q += 256u) {
  unsigned int n = order[q];
#if USE_POINTS
  float pt0 = points[3u * n], pt1 = points[3u * n + 1u], pt2 = points[3u * n + 2u];
#else
  unsigned int fnx = meta[3], fnxy = meta[4];
  unsigned int pz_u = n / fnxy;
  unsigned int rem_u = n - pz_u * fnxy;
  unsigned int py_u = rem_u / fnx;
  unsigned int px_u = rem_u - py_u * fnx;
  float pt0 = float(px_u), pt1 = float(py_u), pt2 = float(pz_u);
#endif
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
#if USE_ZS
  int zsx = b.x + int(floorf(p.x));
  int zsy = b.y + int(floorf(p.y));
  int zsz = b.z + int(floorf(p.z));
  bool in_zs = (zsx >= 0 && zsx < mov_n.x - 1 && zsy >= 0 && zsy < mov_n.y - 1 && zsz >= 0 && zsz < mov_n.z - 1)
               && zero_support[idx(zsx, zsy, zsz, mov_n)];
#else
  constexpr bool in_zs = false;
#endif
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
#endif
if (zero_hits > 0u && zero_in_range) {
  float zterm = 0.0f / sh_fixed[32] - sh_fixed[33];
  int zmi = min(max(int(zterm), 2), int(B) - 3);
  float zfrac = zterm - float(zmi);
  float zcnt = float(zero_hits);
  for (int k = 0; k < 4; k++) {
    atomicAdd(&histogram[(zmi + k - 1) * K], zcnt * cubic(float(k - 1) - zfrac));
  }
}
atomicAdd(&count, selected);
__syncthreads();
for (unsigned int q = t; q < B * K; q += 256u) out0[task * B * K + q] = histogram[q];
if (t == 0u) out1[task] = count;
