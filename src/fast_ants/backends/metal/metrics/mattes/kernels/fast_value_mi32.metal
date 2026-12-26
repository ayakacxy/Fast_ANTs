uint gid = thread_position_in_grid.x, lane = gid % 32u, task = gid / 32u;
uint begin = task_begins[task], end = task_ends[task];
int3 dimensions = int3(int(meta[0]), int(meta[1]), int(meta[2]));
float2 accum[NB];
for (uint j = 0; j < NB; j++) accum[j] = float2(0);
uint count = 0, bad = 0, zero_count = 0;
for (uint logical = begin + lane; logical < end; logical += 32u) {
  uint n = indices[logical];
#if USE_DENSE
  int3 pt = int3(int(n % meta[5]), int((n / meta[5]) % meta[6]), int(n / (meta[5] * meta[6])));
  int3 q = pt - int3(int(static_c[0]), int(static_c[1]), int(static_c[2]));
  int3 base = int3(0); float3 position = float3(0);
  for (int c = 0; c < 3; c++) {
    int i0 = as_type<int>(control[3*c]), i1 = as_type<int>(control[3*c+1]), i2 = as_type<int>(control[3*c+2]);
    float r0 = as_type<float>(control[12+3*c]), r1 = as_type<float>(control[12+3*c+1]), r2 = as_type<float>(control[12+3*c+2]);
    int b = as_type<int>(control[9+c]) + i0*q.x + i1*q.y + i2*q.z;
    float value = as_type<float>(control[21+c]);
    value = metal::fma(r0, float(q.x), value);
    value = metal::fma(r1, float(q.y), value);
    value = metal::fma(r2, float(q.z), value);
    base[c] = b; position[c] = value;
  }
#else
  bool finite_point = true;
  for (int j = 0; j < 3; j++) finite_point = finite_point && metal::isfinite(points[3*n+j]);
  if (!finite_point) { bad++; continue; }
  int3 base = int3(0); float3 position = float3(0);
  for (int c = 0; c < 3; c++) {
    int b = as_type<int>(control[9+c]); float value = as_type<float>(control[21+c]);
    for (int j = 0; j < 3; j++) {
      float q = points[3*n+j] - static_c[j];
      int whole = int(metal::floor(q)); float fraction = q - float(whole);
      int iv = as_type<int>(control[3*c+j]);
      float rv = as_type<float>(control[12+3*c+j]);
      b += iv * whole;
      value = metal::fma(rv, float(whole), value);
      value = metal::fma(float(iv) + rv, fraction, value);
    }
    base[c] = b; position[c] = value;
  }
#endif
  if (!local_inside(base, position, dimensions)) continue;
#if USE_ZERO
  int zcx = metal::clamp(base.x + int(metal::floor(position.x)), 0, dimensions.x - 1);
  int zcy = metal::clamp(base.y + int(metal::floor(position.y)), 0, dimensions.y - 1);
  int zcz = metal::clamp(base.z + int(metal::floor(position.z)), 0, dimensions.z - 1);
  if (zero_support[idx(zcx, zcy, zcz, dimensions)]) {
    if (meta[7]) { zero_count++; count++; }
    continue;
  }
#endif
  float pixel = local_at(data, base, position, dimensions);
  if (!metal::isfinite(pixel)) { bad++; continue; }
  if (pixel < static_c[3] || pixel > static_c[4]) continue;
  float term = pixel / static_c[6] - static_c[7];
  if (!metal::isfinite(term)) { bad++; continue; }
  int moving_bin = metal::clamp(int(term), 2, int(NB) - 3);
  float fraction = term - float(moving_bin);
  count++;
  for (int j = moving_bin - 1; j < moving_bin + 3; j++)
    accum[j] = compensated(accum[j], cubic(float(j - moving_bin) - fraction));
}
uint zero_total = metal::simd_sum(zero_count);
int zero_mbin = int(meta[8]);
for (uint j = 0; j < NB; j++) {
  float value = metal::simd_sum(accum[j].x);
  if (lane == 0) {
    if (zero_total > 0u && int(j) >= zero_mbin - 1 && int(j) <= zero_mbin + 2)
      value += float(zero_total) * static_c[35u + uint(int(j) - (zero_mbin - 1))];
    out0[task * NB + j] = value;
  }
}
uint selected = metal::simd_sum(count), invalid = metal::simd_sum(bad);
if (lane == 0) {
  out1[task] = selected;
  out2[task] = invalid;
}
