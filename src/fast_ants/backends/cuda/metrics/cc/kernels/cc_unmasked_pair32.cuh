int3 n = make_int3(meta[0], meta[1], meta[2]);
int ox = int(blockIdx.x) * TX, oy = int(blockIdx.y) * TY, oz = int(blockIdx.z) * TZ;
unsigned int t = threadIdx.x;
__shared__ float f_tile[HS], m_tile[HS];
for (int h = int(t); h < HS; h += 256) {
  int hz_i = h / (HX * HY);
  int rem = h - hz_i * HX * HY;
  int hy_i = rem / HX;
  int hx_i = rem - hy_i * HX;
  int qx = ox + hx_i - HR, qy = oy + hy_i - HR, qz = oz + hz_i - HR;
  bool ok = (qx >= 0 && qy >= 0 && qz >= 0 && qx < n.x && qy < n.y && qz < n.z);
  unsigned int j = ok ? idx(qx, qy, qz, n) : 0u;
  f_tile[h] = ok ? fixed[j] : 0.0f;
  m_tile[h] = ok ? moving[j] : 0.0f;
}
__syncthreads();
int lx = int(t & 31u), ly = int((t >> 5) & 3u), lz = int(t >> 7);
int px = ox + lx, py = oy + ly, pz = oz + lz;
bool in_img = (px < n.x && py < n.y && pz < n.z);
float my_score = 0.0f;
unsigned int my_valid = 0u;
if (in_img) {
  int ci = ((lz + HR) * HY + (ly + HR)) * HX + (lx + HR);
  float f0 = f_tile[ci], m0 = m_tile[ci];
  unsigned int N = static_cast<unsigned int>(n.x) * n.y * n.z;
  unsigned int gidx = idx(px, py, pz, n);
  float fg0, fg1, fg2, mg0, mg1, mg2;
#if GRAD_MODE == 0
  auto ax_grad = [&](const float* tile, float cval, int stride, int pos, int len) {
    if (len < 2 || pos >= len - 1) return 0.0f;
    float hi = (tile[ci + stride] - cval) * 0.5f;
    float lo = (pos == 0) ? 0.0f : (tile[ci - stride] - cval) * 0.5f;
    return hi - lo;
  };
  fg0 = ax_grad(f_tile, f0, 1, px, n.x) / spacing[0];
  fg1 = ax_grad(f_tile, f0, HX, py, n.y) / spacing[1];
  fg2 = ax_grad(f_tile, f0, HX * HY, pz, n.z) / spacing[2];
  mg0 = ax_grad(m_tile, m0, 1, px, n.x) / spacing[0];
  mg1 = ax_grad(m_tile, m0, HX, py, n.y) / spacing[1];
  mg2 = ax_grad(m_tile, m0, HX * HY, pz, n.z) / spacing[2];
#elif GRAD_MODE == 1
  auto sample_tile = [&](const float* tile, float3 pt, float anchor) {
    pt.x = fminf(fmaxf(pt.x, 0.0f), float(n.x - 1));
    pt.y = fminf(fmaxf(pt.y, 0.0f), float(n.y - 1));
    pt.z = fminf(fmaxf(pt.z, 0.0f), float(n.z - 1));
    int3 lo = make_int3(int(floorf(pt.x)), int(floorf(pt.y)), int(floorf(pt.z)));
    int3 hi = make_int3(min(lo.x + 1, n.x - 1), min(lo.y + 1, n.y - 1), min(lo.z + 1, n.z - 1));
    float3 d = make_float3(pt.x - float(lo.x), pt.y - float(lo.y), pt.z - float(lo.z));
    int lx0 = lo.x - ox + HR, lx1 = hi.x - ox + HR;
    int ly0 = lo.y - oy + HR, ly1 = hi.y - oy + HR;
    int lz0 = lo.z - oz + HR, lz1 = hi.z - oz + HR;
    int o000 = (lz0 * HY + ly0) * HX + lx0, o100 = (lz0 * HY + ly0) * HX + lx1;
    int o010 = (lz0 * HY + ly1) * HX + lx0, o110 = (lz0 * HY + ly1) * HX + lx1;
    int o001 = (lz1 * HY + ly0) * HX + lx0, o101 = (lz1 * HY + ly0) * HX + lx1;
    int o011 = (lz1 * HY + ly1) * HX + lx0, o111 = (lz1 * HY + ly1) * HX + lx1;
    float aa = (tile[o000] - anchor) + (tile[o100] - tile[o000]) * d.x;
    float bb = (tile[o010] - anchor) + (tile[o110] - tile[o010]) * d.x;
    float cc = (tile[o001] - anchor) + (tile[o101] - tile[o001]) * d.x;
    float dd = (tile[o011] - anchor) + (tile[o111] - tile[o011]) * d.x;
    float l = aa + (bb - aa) * d.y, h = cc + (dd - cc) * d.y;
    return l + (h - l) * d.z;
  };
  float fgv[3], mgv[3];
  for (int c = 0; c < 3; c++) {
    float3 a = make_float3(float(px) + shift[c], float(py) + shift[3 + c], float(pz) + shift[6 + c]);
    float3 b = make_float3(float(px) - shift[c], float(py) - shift[3 + c], float(pz) - shift[6 + c]);
    bool ok_ab = inside(a, n) && inside(b, n);
    fgv[c] = ok_ab ? (sample_tile(f_tile, a, f0) - sample_tile(f_tile, b, f0)) / spacing[c] : 0.0f;
    mgv[c] = ok_ab ? (sample_tile(m_tile, a, m0) - sample_tile(m_tile, b, m0)) / spacing[c] : 0.0f;
  }
  fg0 = fgv[0]; fg1 = fgv[1]; fg2 = fgv[2];
  mg0 = mgv[0]; mg1 = mgv[1]; mg2 = mgv[2];
#else
  fg0 = fixed_grad[gidx]; fg1 = fixed_grad[N + gidx]; fg2 = fixed_grad[2u * N + gidx];
  mg0 = moving_grad[gidx]; mg1 = moving_grad[N + gidx]; mg2 = moving_grad[2u * N + gidx];
#endif
  int x0 = max(0, px - R) - ox + HR, x1 = min(n.x - 1, px + R) - ox + HR;
  int y0 = max(0, py - R) - oy + HR, y1 = min(n.y - 1, py + R) - oy + HR;
  int z0 = max(0, pz - R) - oz + HR, z1 = min(n.z - 1, pz + R) - oz + HR;
  int count = (x1 - x0 + 1) * (y1 - y0 + 1) * (z1 - z0 + 1);
  float2 sf = make_float2(0.0f, 0.0f), sm = make_float2(0.0f, 0.0f);
  for (int kz = z0; kz <= z1; kz++)
    for (int ky = y0; ky <= y1; ky++)
      for (int kx = x0; kx <= x1; kx++) {
        int j = (kz * HY + ky) * HX + kx;
        sf = compensated(sf, f_tile[j] - f0);
        sm = compensated(sm, m_tile[j] - m0);
      }
  float af = sf.x / float(count), am = sm.x / float(count);
  float2 ff = make_float2(0.0f, 0.0f), mm2 = make_float2(0.0f, 0.0f), fm = make_float2(0.0f, 0.0f);
  for (int kz = z0; kz <= z1; kz++)
    for (int ky = y0; ky <= y1; ky++)
      for (int kx = x0; kx <= x1; kx++) {
        int j = (kz * HY + ky) * HX + kx;
        float df = (f_tile[j] - f0) - af;
        float dm = (m_tile[j] - m0) - am;
        ff = compensated(ff, df * df);
        mm2 = compensated(mm2, dm * dm);
        fm = compensated(fm, df * dm);
      }
  float product = ff.x * mm2.x, eps = cc_epsilon;
  float value = fabsf(product) > eps ? fm.x * fm.x / product : 1.0f;
  float fw = 0.0f, rw = 0.0f;
  if (ff.x > eps && mm2.x > eps) {
    fw = 2.0f * fm.x / product * (-af + fm.x / mm2.x * am);
    rw = 2.0f * fm.x / product * (-am + fm.x / ff.x * af);
  }
  out0[gidx] = fw * mg0;
  out0[N + gidx] = fw * mg1;
  out0[2u * N + gidx] = fw * mg2;
  out1[gidx] = rw * fg0;
  out1[N + gidx] = rw * fg1;
  out1[2u * N + gidx] = rw * fg2;
  my_score = -value;
  my_valid = 1u;
}
for (int s = 16; s > 0; s >>= 1) {
  my_score += __shfl_down_sync(0xffffffffu, my_score, s);
  my_valid += __shfl_down_sync(0xffffffffu, my_valid, s);
}
__shared__ float b_sum[8];
__shared__ unsigned int b_cnt[8];
if ((t & 31u) == 0u) {
  b_sum[t >> 5] = my_score;
  b_cnt[t >> 5] = my_valid;
}
__syncthreads();
if (t < 32u) {
  float bs = (t < 8u) ? b_sum[t] : 0.0f;
  unsigned int bc = (t < 8u) ? b_cnt[t] : 0u;
  for (int s = 4; s > 0; s >>= 1) {
    bs += __shfl_down_sync(0xffffffffu, bs, s);
    bc += __shfl_down_sync(0xffffffffu, bc, s);
  }
  if (t == 0u) {
    unsigned int bid = (blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x;
    out2[bid] = bs;
    out3[bid] = bc;
  }
}
