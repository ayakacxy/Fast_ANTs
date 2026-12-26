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
}
