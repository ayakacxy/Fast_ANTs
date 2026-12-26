#if FUSED_REDUCE
uint3 p3 = thread_position_in_grid, lt = thread_position_in_threadgroup;
uint3 tgid = p3 / uint3(16u, 4u, 4u);
uint tid = (lt.z * 4u + lt.y) * 16u + lt.x;
threadgroup float s_sum[256];
#else
uint3 p3 = thread_position_in_grid;
#endif
int3 n = int3(int(meta[0]), int(meta[1]), int(meta[2]));
int r = int(meta[3]);
uint N = meta[0] * meta[1] * meta[2];
float vscore = 0.0f;
if (int(p3.x) < n.x && int(p3.y) < n.y && int(p3.z) < n.z) {
  int3 p = int3(p3);
  uint i = idx(p.x, p.y, p.z, n);
  float f0 = fixed[i], m0 = moving[i];
  float2 af = float2(0), am = float2(0), ff = float2(0), mm = float2(0), fm = float2(0);
  uint other_count = uint(metal::min(n.x, p.x + r + 1) - metal::max(0, p.x - r))
                   * uint(metal::min(n.y, p.y + r + 1) - metal::max(0, p.y - r));
  uint count = 0u;
  int z0 = metal::max(0, p.z - r), z1 = metal::min(n.z, p.z + r + 1);
  for (int s = z0; s < z1; s++) {
    uint j = idx(p.x, p.y, s, n);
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
  float product = ff.x * mm.x, eps = cc_epsilon;
  float value = metal::abs(product) > eps ? fm.x * fm.x / product : 1.0f;
  if (ff.x > eps && mm.x > eps) {
    float forward_weight = 2.0f * fm.x / product * (-af.x + fm.x / mm.x * am.x);
    float reverse_weight = 2.0f * fm.x / product * (-am.x + fm.x / ff.x * af.x);
#if AXIAL_GRAD
    int coords[3] = {p.x, p.y, p.z};
    int dims[3] = {n.x, n.y, n.z};
    uint strides[3] = {1u, meta[0], meta[0] * meta[1]};
    int axes[3] = {AX0, AX1, AX2};
    float sgns[3] = {S0, S1, S2};
    for (int c = 0; c < 3; c++) {
      int ax = axes[c], k = coords[ax], d = dims[ax];
      float gf = 0.0f, gm = 0.0f;
      if (k < d - 1 && d >= 2) {
        uint st = strides[ax];
        float fpos = (fixed[i + st] - f0) * 0.5f;
        float fneg = (k > 0) ? ((fixed[i - st] - f0) + (f0 - fixed[i - st]) * 0.5f) : 0.0f;
        float mpos = (moving[i + st] - m0) * 0.5f;
        float mneg = (k > 0) ? ((moving[i - st] - m0) + (m0 - moving[i - st]) * 0.5f) : 0.0f;
        float inv_sp = 1.0f / spacing[c];
        gf = (sgns[c] > 0.0f ? (fpos - fneg) : (fneg - fpos)) * inv_sp;
        gm = (sgns[c] > 0.0f ? (mpos - mneg) : (mneg - mpos)) * inv_sp;
      }
      out0[c * N + i] = forward_weight * gm;
      out1[c * N + i] = reverse_weight * gf;
    }
#else
    for (int c = 0; c < 3; c++) {
      out0[c * N + i] = forward_weight * moving_grad[c * N + i];
      out1[c * N + i] = reverse_weight * fixed_grad[c * N + i];
    }
#endif
  } else {
    for (int c = 0; c < 3; c++) { out0[c * N + i] = 0.0f; out1[c * N + i] = 0.0f; }
  }
  vscore = -value;
}
#if FUSED_REDUCE
s_sum[tid] = vscore;
threadgroup_barrier(mem_flags::mem_threadgroup);
for (uint stride = 128u; stride > 0u; stride /= 2u) {
  if (tid < stride) s_sum[tid] += s_sum[tid + stride];
  threadgroup_barrier(mem_flags::mem_threadgroup);
}
if (tid == 0u) out2[(tgid.z * meta[5] + tgid.y) * meta[4] + tgid.x] = s_sum[0];
#else
if (int(p3.x) < n.x && int(p3.y) < n.y && int(p3.z) < n.z)
  out2[idx(int(p3.x), int(p3.y), int(p3.z), n)] = vscore;
#endif
