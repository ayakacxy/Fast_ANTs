uint3 p = thread_position_in_grid;
int nx = int(meta[0]), ny = int(meta[1]), nz = int(meta[2]);
int x = int(p.x), y = int(p.y), z = int(p.z);
if (x >= nx || y >= ny || z >= nz) return;
int lo = metal::max(0, y - 1), hi = metal::min(ny, y + 3);
bool empty = true;
for (int yy = lo; yy < hi; yy++) {
  if (!data[uint((z * ny + yy) * nx + x)]) { empty = false; break; }
}
out0[uint((z * ny + y) * nx + x)] = empty;
