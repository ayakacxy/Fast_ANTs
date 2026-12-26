int3 n = make_int3(meta[0], meta[1], meta[2]);
int px = int(blockIdx.x * blockDim.x + threadIdx.x);
int py = int(blockIdx.y * blockDim.y + threadIdx.y);
int pz = int(blockIdx.z * blockDim.z + threadIdx.z);
if (px >= n.x || py >= n.y || pz >= n.z) return;
unsigned int i = idx(px, py, pz, n);
unsigned int count = static_cast<unsigned int>(n.x) * n.y * n.z;
float anchor = data[i];
for (int c = 0; c < 3; c++) {
  float3 a = make_float3(float(px) + shift[c], float(py) + shift[3 + c], float(pz) + shift[6 + c]);
  float3 b = make_float3(float(px) - shift[c], float(py) - shift[3 + c], float(pz) - shift[6 + c]);
  out0[c * count + i] = inside(a, n) && inside(b, n) ? (sample1(data, a, n, anchor) - sample1(data, b, n, anchor)) / spacing[c] : 0.0f;
}
