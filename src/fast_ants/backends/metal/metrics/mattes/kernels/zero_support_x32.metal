uint3 p = thread_position_in_grid;
int nx = int(meta[0]), ny = int(meta[1]), nz = int(meta[2]);
int x = int(p.x), y = int(p.y), z = int(p.z);
if (x >= nx || y >= ny || z >= nz) return;
uint row = uint((z * ny + y) * nx);
int lo = metal::max(0, x - 1), hi = metal::min(nx, x + 3);
bool empty = true;
for (int xx = lo; xx < hi; xx++) {
  if (data[row + uint(xx)] != 0.0f) { empty = false; break; }
}
out0[row + uint(x)] = empty;
