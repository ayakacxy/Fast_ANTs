int3 n = make_int3(meta[0], meta[1], meta[2]);
int px = int(blockIdx.x * blockDim.x + threadIdx.x);
int py = int(blockIdx.y * blockDim.y + threadIdx.y);
int pz = int(blockIdx.z * blockDim.z + threadIdx.z);
if (px >= n.x || py >= n.y || pz >= n.z) return;
unsigned int i = idx(px, py, pz, n);
unsigned int count = static_cast<unsigned int>(n.x) * n.y * n.z;
float anchor = data[i];
auto ax_diff = [&](int pos, int len, unsigned int stride) {
  if (len < 2 || pos >= len - 1) return 0.0f;
  float hi = (data[i + stride] - anchor) * 0.5f;
  float lo = (pos == 0) ? 0.0f : (data[i - stride] - anchor) * 0.5f;
  return hi - lo;
};
out0[i] = ax_diff(px, n.x, 1u) / spacing[0];
out0[count + i] = ax_diff(py, n.y, static_cast<unsigned int>(n.x)) / spacing[1];
out0[2u * count + i] = ax_diff(pz, n.z, static_cast<unsigned int>(n.x) * n.y) / spacing[2];
