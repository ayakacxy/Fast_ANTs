int3 n = make_int3(meta[0], meta[1], meta[2]), src = make_int3(meta[3], meta[4], meta[5]);
int px = int(blockIdx.x * blockDim.x + threadIdx.x);
int py = int(blockIdx.y * blockDim.y + threadIdx.y);
int pz = int(blockIdx.z * blockDim.z + threadIdx.z);
if (px >= n.x || py >= n.y || pz >= n.z) return;
unsigned int i = idx(px, py, pz, n);
unsigned int count = static_cast<unsigned int>(n.x) * n.y * n.z;
float fv[3] = {field[i], field[count + i], field[2u * count + i]};
float q[3];
for (int c = 0; c < 3; c++) {
  float v = offset[c] + linear[c * 3] * float(px) + linear[c * 3 + 1] * float(py) + linear[c * 3 + 2] * float(pz);
  for (int j = 0; j < 3; j++) v += fl[c * 3 + j] * fv[j];
  q[c] = v;
}
float3 point = make_float3(q[0], q[1], q[2]);
float v = 0.0f;
if (inside(point, src)) {
  if (meta[6]) {
    int x = min(int(floorf(point.x + 0.5f)), src.x - 1);
    int y = min(int(floorf(point.y + 0.5f)), src.y - 1);
    int z = min(int(floorf(point.z + 0.5f)), src.z - 1);
    v = data[idx(x, y, z, src)];
  } else v = sample1(data, point, src);
}
out0[i] = v;
