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
__shared__ float histogram[B];
__shared__ unsigned int count;
for (unsigned int q = t; q < B; q += 256u) histogram[q] = 0.0f;
if (t == 0u) count = 0u;
__syncthreads();
unsigned int selected = 0u, zero_hits = 0u;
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
  for (int k = 0; k < 4; k++) {
    int column = mi + k - 1;
    float argument = float(k - 1) - fraction;
#if AGGREGATE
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
#else
    atomicAdd(&histogram[column], cubic(argument));
#endif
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
