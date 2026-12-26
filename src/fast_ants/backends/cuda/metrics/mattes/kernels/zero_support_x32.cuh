int nx = int(meta[0]), ny = int(meta[1]), nz = int(meta[2]);
int x = int(blockIdx.x * blockDim.x + threadIdx.x);
int y = int(blockIdx.y * blockDim.y + threadIdx.y);
int z = int(blockIdx.z * blockDim.z + threadIdx.z);
if (x >= nx || y >= ny || z >= nz) return;
unsigned int row = (static_cast<unsigned int>(z) * ny + y) * nx;
int lo = max(0, x - 1), hi = min(nx, x + 3);
bool empty = true;
for (int xx = lo; xx < hi; xx++) {
  if (data[row + static_cast<unsigned int>(xx)] != 0.0f) { empty = false; break; }
}
out0[row + static_cast<unsigned int>(x)] = empty;
