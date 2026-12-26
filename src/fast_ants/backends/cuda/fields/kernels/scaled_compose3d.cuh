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
}
