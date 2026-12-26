uint i = thread_position_in_grid.x;
#if USE_DENSE
int3 pt = int3(int(i % meta[4]), int((i / meta[4]) % meta[5]), int(i / (meta[4] * meta[5])));
int3 q = pt - int3(int(static_c[0]), int(static_c[1]), int(static_c[2]));
int3 b = int3(0); float3 p = float3(0);
bool bounded_point = true;
for (int c = 0; c < 3; c++) {
  int i0 = as_type<int>(control[3*c]), i1 = as_type<int>(control[3*c+1]), i2 = as_type<int>(control[3*c+2]);
  float r0 = as_type<float>(control[12+3*c]), r1 = as_type<float>(control[12+3*c+1]), r2 = as_type<float>(control[12+3*c+2]);
  b[c] = as_type<int>(control[9+c]) + i0*q.x + i1*q.y + i2*q.z;
  float v = as_type<float>(control[21+c]);
  v = metal::fma(r0, float(q.x), v);
  v = metal::fma(r1, float(q.y), v);
  v = metal::fma(r2, float(q.z), v);
  p[c] = v;
}
#else
int3 b = int3(0); float3 p = float3(0);
bool finite_point = true, bounded_point = true;
for (int j = 0; j < 3; j++) {
  finite_point = finite_point && metal::isfinite(points[3*i+j]);
  bounded_point = bounded_point && metal::abs(points[3*i+j]) <= 1e8f;
}
if (!finite_point) {
  out0[i] = as_type<float>(0x7fc00000u); out1[i] = 1u;
  for (int c = 0; c < 3; c++) out2[3*i+c] = 0;
  out3[i] = 2; out4[i] = 0; return;
}
for (int c = 0; c < 3; c++) {
  int base = as_type<int>(control[9+c]); float v = as_type<float>(control[21+c]);
  for (int j = 0; j < 3; j++) {
    float q = points[3*i+j] - static_c[j];
    int whole = int(metal::floor(q)); float fraction = q - float(whole);
    int iv = as_type<int>(control[3*c+j]);
    float rv = as_type<float>(control[12+3*c+j]);
    base += iv * whole;
    v = metal::fma(rv, float(whole), v);
    v = metal::fma(float(iv) + rv, fraction, v);
  }
  b[c] = base; p[c] = v;
}
#endif
int3 n = int3(int(meta[0]), int(meta[1]), int(meta[2]));
bool valid = local_inside(b, p, n);
uint state = (valid ? 1u : 0u) | (bounded_point ? 2u : 0u);
for (int c = 0; c < 3; c++) out2[3*i+c] = 0;
if (!valid) {
  out0[i] = 0.0f; out1[i] = state; out3[i] = 2; out4[i] = 0; return;
}
#if USE_ZERO
int zcx = metal::clamp(b.x + int(metal::floor(p.x)), 0, n.x - 1);
int zcy = metal::clamp(b.y + int(metal::floor(p.y)), 0, n.y - 1);
int zcz = metal::clamp(b.z + int(metal::floor(p.z)), 0, n.z - 1);
if (zero_support[idx(zcx, zcy, zcz, n)]) {
  out0[i] = 0.0f;
  out1[i] = state | 4u;
  out3[i] = int(meta[6]);
  out4[i] = params_zero[0];
  return;
}
#endif
float value = local_at(data, b, p, n);
out0[i] = value; out1[i] = state; out3[i] = 2; out4[i] = 0;
if (!metal::isfinite(value) || value < static_c[3] || value > static_c[4]) return;
bool finite_gradient = true, zero_gradient = true;
for (int c = 0; c < 3; c++) {
  float3 d = float3(static_c[8+c], static_c[11+c], static_c[14+c]);
  float3 positive = p + d, negative = p - d;
  float component = 0;
  if (local_inside(b, positive, n) && local_inside(b, negative, n))
    component = (local_at(data, b, positive, n, value) -
                 local_at(data, b, negative, n, value)) / static_c[17+c];
  out2[3*i+c] = component;
  finite_gradient = finite_gradient && metal::isfinite(component);
  zero_gradient = zero_gradient && component == 0;
}
if (!finite_gradient) { out0[i] = as_type<float>(0x7fc00000u); return; }
if (zero_gradient) state |= 4u;
out1[i] = state;
float term = value / static_c[6] - static_c[7];
int index = metal::clamp(int(term), 2, int(meta[3]) - 3);
out3[i] = index; out4[i] = term - float(index);
