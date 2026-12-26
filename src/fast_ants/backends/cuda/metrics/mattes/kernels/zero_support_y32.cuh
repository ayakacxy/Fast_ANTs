int nx = int(meta[0]), ny = int(meta[1]), nz = int(meta[2]);
int x = int(blockIdx.x * blockDim.x + threadIdx.x);
int y = int(blockIdx.y * blockDim.y + threadIdx.y);
int z = int(blockIdx.z * blockDim.z + threadIdx.z);
if (x >= nx || y >= ny || z >= nz) return;
int lo = max(0, y - 1), hi = min(ny, y + 3);
bool empty = true;
for (int yy = lo; yy < hi; yy++) {
  if (!data[(static_cast<unsigned int>(z) * ny + yy) * nx + x]) { empty = false; break; }
}
out0[(static_cast<unsigned int>(z) * ny + y) * nx + x] = empty;
