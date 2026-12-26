int3 n = make_int3(meta[0], meta[1], meta[2]);
int ox = int(blockIdx.x) * 32, oy = int(blockIdx.y) * 4, oz = int(blockIdx.z) * 16;
unsigned int t = threadIdx.x;
int lx = int(t & 31u), ly = int(t >> 5);
int px = ox + lx, py = oy + ly;
bool in_xy = (px < n.x && py < n.y);
unsigned int N = static_cast<unsigned int>(n.x) * n.y * n.z;

__shared__ float f_img[5][288];
__shared__ float m_img[5][288];
__shared__ float x_st[7][8][32];
__shared__ float z_st[5][7][128];

auto build_slice = [&](int z_s) {
  int slot = z_s % 5;
  for (int h = int(t); h < 288; h += 128) {
    int hy = h / 36, hx = h - hy * 36;
    int qx = ox + hx - 2, qy = oy + hy - 2;
    bool ok = (qx >= 0 && qy >= 0 && qx < n.x && qy < n.y);
    unsigned int gi = ok ? idx(qx, qy, z_s, n) : 0u;
    f_img[slot][h] = ok ? fixed[gi] : 0.0f;
    m_img[slot][h] = ok ? moving[gi] : 0.0f;
  }
  __syncthreads();
  if (px < n.x) {
    int x_lo = max(0, px - 2) - ox + 2;
    int x_hi = min(n.x - 1, px + 2) - ox + 2;
    float inv_cx = 1.0f / float(x_hi - x_lo + 1);
    for (int pass = 0; pass < 2; pass++) {
      int hy = pass * 4 + ly;
      int qy = oy + hy - 2;
      if (qy >= 0 && qy < n.y) {
        int rbase = hy * 36;
        float af = f_img[slot][rbase + x_lo], am = m_img[slot][rbase + x_lo];
        float2 sf = make_float2(0.0f, 0.0f), sm = make_float2(0.0f, 0.0f);
        for (int xx = x_lo + 1; xx <= x_hi; xx++) {
          sf = compensated(sf, f_img[slot][rbase + xx] - af);
          sm = compensated(sm, m_img[slot][rbase + xx] - am);
        }
        float mf = sf.x * inv_cx, mm = sm.x * inv_cx;
        float2 ff = make_float2(0.0f, 0.0f), mm2 = make_float2(0.0f, 0.0f), fm = make_float2(0.0f, 0.0f);
        for (int xx = x_lo; xx <= x_hi; xx++) {
          float df = (f_img[slot][rbase + xx] - af) - mf;
          float dm = (m_img[slot][rbase + xx] - am) - mm;
          ff = compensated(ff, df * df);
          mm2 = compensated(mm2, dm * dm);
          fm = compensated(fm, df * dm);
        }
        x_st[0][hy][lx] = af; x_st[1][hy][lx] = am;
        x_st[2][hy][lx] = mf; x_st[3][hy][lx] = mm;
        x_st[4][hy][lx] = ff.x; x_st[5][hy][lx] = mm2.x; x_st[6][hy][lx] = fm.x;
      }
    }
  }
  __syncthreads();
  if (in_xy) {
    int y0 = max(0, py - 2) - oy + 2, y1 = min(n.y - 1, py + 2) - oy + 2;
    float cx_f = float(min(n.x - 1, px + 2) - max(0, px - 2) + 1);
    float af = x_st[0][y0][lx], am = x_st[1][y0][lx];
    float mf = x_st[2][y0][lx], mm = x_st[3][y0][lx];
    float ff = x_st[4][y0][lx], mm2 = x_st[5][y0][lx], fm = x_st[6][y0][lx];
    int k = 1;
    for (int yy = y0 + 1; yy <= y1; yy++) {
      k++;
      float frac = 1.0f / float(k);
      float cw = cx_f * float(k - 1) * frac;
      float df = (x_st[0][yy][lx] - af) + (x_st[2][yy][lx] - mf);
      float dm = (x_st[1][yy][lx] - am) + (x_st[3][yy][lx] - mm);
      mf += df * frac;
      mm += dm * frac;
      ff = ff + x_st[4][yy][lx] + df * df * cw;
      mm2 = mm2 + x_st[5][yy][lx] + dm * dm * cw;
      fm = fm + x_st[6][yy][lx] + df * dm * cw;
    }
    z_st[slot][0][t] = af; z_st[slot][1][t] = am;
    z_st[slot][2][t] = mf; z_st[slot][3][t] = mm;
    z_st[slot][4][t] = ff; z_st[slot][5][t] = mm2; z_st[slot][6][t] = fm;
  }
  __syncthreads();
};

int z_begin = oz, z_end = min(n.z, oz + 16);
int z_pre_lo = max(0, z_begin - 2), z_pre_hi = min(n.z - 1, z_begin + 2);
for (int zz = z_pre_lo; zz <= z_pre_hi; zz++) {
  build_slice(zz);
}

float my_score = 0.0f;
unsigned int my_valid = 0u;
float cxy_f = float((min(n.x - 1, px + 2) - max(0, px - 2) + 1) * (min(n.y - 1, py + 2) - max(0, py - 2) + 1));

for (int pz = z_begin; pz < z_end; pz++) {
  int z_in = pz + 2;
  if (z_in < n.z && z_in > z_pre_hi) {
    build_slice(z_in);
  }
  if (in_xy) {
    int z0 = max(0, pz - 2), z1 = min(n.z - 1, pz + 2);
    int sz0 = z0 % 5, zslot = pz % 5;
    float af = z_st[sz0][0][t], am = z_st[sz0][1][t];
    float mf = z_st[sz0][2][t], mm = z_st[sz0][3][t];
    float ff = z_st[sz0][4][t], mm2 = z_st[sz0][5][t], fm = z_st[sz0][6][t];
    int k = 1;
    for (int zz = z0 + 1; zz <= z1; zz++) {
      k++;
      int sz = zz % 5;
      float frac = 1.0f / float(k);
      float cw = cxy_f * float(k - 1) * frac;
      float df = (z_st[sz][0][t] - af) + (z_st[sz][2][t] - mf);
      float dm = (z_st[sz][1][t] - am) + (z_st[sz][3][t] - mm);
      mf += df * frac;
      mm += dm * frac;
      ff = ff + z_st[sz][4][t] + df * df * cw;
      mm2 = mm2 + z_st[sz][5][t] + dm * dm * cw;
      fm = fm + z_st[sz][6][t] + df * dm * cw;
    }
    float product = ff * mm2, eps = cc_epsilon;
    float value = fabsf(product) > eps ? fm * fm / product : 1.0f;
    unsigned int gidx = idx(px, py, pz, n);
    if (ff > eps && mm2 > eps) {
      float fg0, fg1, fg2, mg0, mg1, mg2;
#if AXIAL_GRAD
      int sm_x0 = max(px - 1, 0) - ox + 2;
      int sm_x1 = min(px + 1, n.x - 1) - ox + 2;
      int sm_y0 = max(py - 1, 0) - oy + 2;
      int sm_y1 = min(py + 1, n.y - 1) - oy + 2;
      int ci = (ly + 2) * 36 + (lx + 2);
      int cy0 = sm_y0 * 36 + (lx + 2), cy1 = sm_y1 * 36 + (lx + 2);
      int cx0 = (ly + 2) * 36 + sm_x0, cx1 = (ly + 2) * 36 + sm_x1;
      float f0 = f_img[zslot][ci], m0 = m_img[zslot][ci];
      fg0 = (n.x < 2 || px >= n.x - 1) ? 0.0f : ((f_img[zslot][cx1] - f0) * 0.5f - (px == 0 ? 0.0f : (f_img[zslot][cx0] - f0) * 0.5f)) / spacing[0];
      mg0 = (n.x < 2 || px >= n.x - 1) ? 0.0f : ((m_img[zslot][cx1] - m0) * 0.5f - (px == 0 ? 0.0f : (m_img[zslot][cx0] - m0) * 0.5f)) / spacing[0];
      fg1 = (n.y < 2 || py >= n.y - 1) ? 0.0f : ((f_img[zslot][cy1] - f0) * 0.5f - (py == 0 ? 0.0f : (f_img[zslot][cy0] - f0) * 0.5f)) / spacing[1];
      mg1 = (n.y < 2 || py >= n.y - 1) ? 0.0f : ((m_img[zslot][cy1] - m0) * 0.5f - (py == 0 ? 0.0f : (m_img[zslot][cy0] - m0) * 0.5f)) / spacing[1];
      if (n.z < 2 || pz >= n.z - 1) {
        fg2 = 0.0f; mg2 = 0.0f;
      } else {
        int zp1 = (pz + 1) % 5, zm1 = (pz > 0 ? pz - 1 : 0) % 5;
        float pfz = (f_img[zp1][ci] - f0) * 0.5f, pmz = (m_img[zp1][ci] - m0) * 0.5f;
        float nfz = (pz == 0) ? 0.0f : (f_img[zm1][ci] - f0) * 0.5f;
        float nmz = (pz == 0) ? 0.0f : (m_img[zm1][ci] - m0) * 0.5f;
        fg2 = (pfz - nfz) / spacing[2];
        mg2 = (pmz - nmz) / spacing[2];
      }
#else
      float f0 = f_img[zslot][(ly + 2) * 36 + (lx + 2)];
      float m0 = m_img[zslot][(ly + 2) * 36 + (lx + 2)];
      auto sample_smem = [&](const float img_buf[5][288], float3 pt, float anchor) {
        pt.x = fminf(fmaxf(pt.x, 0.0f), float(n.x - 1));
        pt.y = fminf(fmaxf(pt.y, 0.0f), float(n.y - 1));
        pt.z = fminf(fmaxf(pt.z, 0.0f), float(n.z - 1));
        int3 lo = make_int3(int(floorf(pt.x)), int(floorf(pt.y)), int(floorf(pt.z)));
        int3 hi = make_int3(min(lo.x + 1, n.x - 1), min(lo.y + 1, n.y - 1), min(lo.z + 1, n.z - 1));
        float3 d = make_float3(pt.x - float(lo.x), pt.y - float(lo.y), pt.z - float(lo.z));
        int lx0 = lo.x - ox + 2, lx1 = hi.x - ox + 2;
        int ly0 = lo.y - oy + 2, ly1 = hi.y - oy + 2;
        int sz0 = lo.z % 5, sz1 = hi.z % 5;
        int off00 = ly0 * 36 + lx0, off10 = ly0 * 36 + lx1;
        int off01 = ly1 * 36 + lx0, off11 = ly1 * 36 + lx1;
        float aa = (img_buf[sz0][off00] - anchor) + (img_buf[sz0][off10] - img_buf[sz0][off00]) * d.x;
        float bb = (img_buf[sz0][off01] - anchor) + (img_buf[sz0][off11] - img_buf[sz0][off01]) * d.x;
        float cc = (img_buf[sz1][off00] - anchor) + (img_buf[sz1][off10] - img_buf[sz1][off00]) * d.x;
        float dd = (img_buf[sz1][off01] - anchor) + (img_buf[sz1][off11] - img_buf[sz1][off01]) * d.x;
        float l = aa + (bb - aa) * d.y, h = cc + (dd - cc) * d.y;
        return l + (h - l) * d.z;
      };
      float fgv[3], mgv[3];
      #pragma unroll
      for (int c = 0; c < 3; c++) {
        float3 a = make_float3(float(px) + shift[c], float(py) + shift[3 + c], float(pz) + shift[6 + c]);
        float3 b = make_float3(float(px) - shift[c], float(py) - shift[3 + c], float(pz) - shift[6 + c]);
        bool ok_ab = inside(a, n) && inside(b, n);
        fgv[c] = ok_ab ? (sample_smem(f_img, a, f0) - sample_smem(f_img, b, f0)) / spacing[c] : 0.0f;
        mgv[c] = ok_ab ? (sample_smem(m_img, a, m0) - sample_smem(m_img, b, m0)) / spacing[c] : 0.0f;
      }
      fg0 = fgv[0]; fg1 = fgv[1]; fg2 = fgv[2];
      mg0 = mgv[0]; mg1 = mgv[1]; mg2 = mgv[2];
#endif
      float centre_f = (f0 - af) - mf;
      float centre_m = (m0 - am) - mm;
      float fw = 2.0f * fm / product * (centre_f - fm / mm2 * centre_m);
      float rw = 2.0f * fm / product * (centre_m - fm / ff * centre_f);
      out0[gidx] = fw * mg0;
      out0[N + gidx] = fw * mg1;
      out0[2u * N + gidx] = fw * mg2;
      out1[gidx] = rw * fg0;
      out1[N + gidx] = rw * fg1;
      out1[2u * N + gidx] = rw * fg2;
    } else {
      out0[gidx] = 0.0f; out0[N + gidx] = 0.0f; out0[2u * N + gidx] = 0.0f;
      out1[gidx] = 0.0f; out1[N + gidx] = 0.0f; out1[2u * N + gidx] = 0.0f;
    }
    my_score += -value;
    my_valid += 1u;
  }
  __syncthreads();
}
for (int s = 16; s > 0; s >>= 1) {
  my_score += __shfl_down_sync(0xffffffffu, my_score, s);
  my_valid += __shfl_down_sync(0xffffffffu, my_valid, s);
}
__shared__ float b_sum[4];
__shared__ unsigned int b_cnt[4];
if ((t & 31u) == 0u) {
  b_sum[t >> 5] = my_score;
  b_cnt[t >> 5] = my_valid;
}
__syncthreads();
if (t < 32u) {
  float bs = (t < 4u) ? b_sum[t] : 0.0f;
  unsigned int bc = (t < 4u) ? b_cnt[t] : 0u;
  for (int s = 2; s > 0; s >>= 1) {
    bs += __shfl_down_sync(0xffffffffu, bs, s);
    bc += __shfl_down_sync(0xffffffffu, bc, s);
  }
  if (t == 0u) {
    unsigned int bid = (blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x;
    out2[bid] = bs;
    out3[bid] = bc;
  }
}
