uint3 p3 = thread_position_in_grid;
int3 n = int3(int(meta[0]), int(meta[1]), int(meta[2]));
if (int(p3.x) >= n.x || int(p3.y) >= n.y || int(p3.z) >= n.z) return;
int3 p = int3(p3); int r = int(meta[3]);
uint N = meta[0] * meta[1] * meta[2];
uint i = idx(p.x, p.y, p.z, n);
float f0 = fixed[i], m0 = moving[i];
float2 sf = float2(0), sm = float2(0);
int x0 = metal::max(0, p.x - r), x1 = metal::min(n.x, p.x + r + 1);
uint count = uint(x1 - x0);
uint row_base = uint((p.z * n.y + p.y) * n.x);
for (int x = x0; x < x1; x++) {
  uint j = row_base + uint(x);
  sf = compensated(sf, fixed[j] - f0);
  sm = compensated(sm, moving[j] - m0);
}
float af = sf.x / float(count), am = sm.x / float(count);
float2 ff = float2(0), mm = float2(0), fm = float2(0);
for (int x = x0; x < x1; x++) {
  uint j = row_base + uint(x);
  float f = (fixed[j] - f0) - af, m = (moving[j] - m0) - am;
  ff = compensated(ff, f * f); mm = compensated(mm, m * m); fm = compensated(fm, f * m);
}
out0[i] = af; out0[N + i] = am;
out0[2u * N + i] = ff.x; out0[3u * N + i] = mm.x; out0[4u * N + i] = fm.x;
