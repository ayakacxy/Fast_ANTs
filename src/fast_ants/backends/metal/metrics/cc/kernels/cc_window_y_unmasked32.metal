uint3 p3 = thread_position_in_grid;
int3 n = int3(int(meta[0]), int(meta[1]), int(meta[2]));
if (int(p3.x) >= n.x || int(p3.y) >= n.y || int(p3.z) >= n.z) return;
int3 p = int3(p3); int r = int(meta[3]);
uint N = meta[0] * meta[1] * meta[2];
uint i = idx(p.x, p.y, p.z, n);
float f0 = fixed[i], m0 = moving[i];
float2 af = float2(0), am = float2(0), ff = float2(0), mm = float2(0), fm = float2(0);
uint other_count = uint(metal::min(n.x, p.x + r + 1) - metal::max(0, p.x - r));
uint count = 0u;
int y0 = metal::max(0, p.y - r), y1 = metal::min(n.y, p.y + r + 1);
for (int s = y0; s < y1; s++) {
  uint j = idx(p.x, s, p.z, n);
  float other_f = (fixed[j] - f0) + stats[j];
  float other_m = (moving[j] - m0) + stats[N + j];
  if (!count) {
    af = float2(other_f, 0.0f); am = float2(other_m, 0.0f);
    ff = float2(stats[2u * N + j], 0.0f); mm = float2(stats[3u * N + j], 0.0f);
    fm = float2(stats[4u * N + j], 0.0f); count = other_count;
  } else {
    uint merged_count = count + other_count;
    float ratio = float(other_count) / float(merged_count);
    float weight = float(count) * ratio, df = other_f - af.x, dm = other_m - am.x;
    ff = compensated(ff, stats[2u * N + j]); ff = compensated(ff, df * df * weight);
    mm = compensated(mm, stats[3u * N + j]); mm = compensated(mm, dm * dm * weight);
    fm = compensated(fm, stats[4u * N + j]); fm = compensated(fm, df * dm * weight);
    af = compensated(af, df * ratio); am = compensated(am, dm * ratio);
    count = merged_count;
  }
}
out0[i] = af.x; out0[N + i] = am.x;
out0[2u * N + i] = ff.x; out0[3u * N + i] = mm.x; out0[4u * N + i] = fm.x;
