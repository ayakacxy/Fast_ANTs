uint3 p3 = thread_position_in_grid;
int3 n = int3(meta[0], meta[1], meta[2]), src = int3(meta[3], meta[4], meta[5]);
if (int(p3.x) >= n.x || int(p3.y) >= n.y || int(p3.z) >= n.z) return;
int3 p = int3(p3); uint N = meta[0]*meta[1]*meta[2], O = meta[3]*meta[4]*meta[5];
uint i = idx(p.x, p.y, p.z, n);
float s0 = max_vec[0] / spacing[0], s1 = max_vec[1] / spacing[1], s2 = max_vec[2] / spacing[2];
float maximum = metal::sqrt(s0*s0 + s1*s1 + s2*s2);
float fac = maximum > 0.0f ? (target[0] / maximum) : target[0];
float3 q;
#if SAME_GRID
for (int c = 0; c < 3; c++)
  q[c] = float(p[c])
       + inverse[c*3]*inner[i] + inverse[c*3+1]*inner[N+i] + inverse[c*3+2]*inner[2u*N+i];
#else
for (int c = 0; c < 3; c++) {
  float v = offset[c] + linear[c*3]*float(p.x) + linear[c*3+1]*float(p.y) + linear[c*3+2]*float(p.z);
  for (int j = 0; j < 3; j++) v += inverse[c*3+j]*inner[j*N+i];
  q[c] = v;
}
#endif
bool valid = inside(q, src);
uint o000=0,o100=0,o010=0,o110=0,o001=0,o101=0,o011=0,o111=0;
float dx=0,dy=0,dz=0;
if (valid) {
  float3 pt = metal::clamp(q, float3(0), float3(src - 1));
  int3 lo = int3(metal::floor(pt)), hi = metal::min(lo + 1, src - 1);
  float3 d = pt - float3(lo); dx = d.x; dy = d.y; dz = d.z;
  o000 = idx(lo.x, lo.y, lo.z, src); o100 = idx(hi.x, lo.y, lo.z, src);
  o010 = idx(lo.x, hi.y, lo.z, src); o110 = idx(hi.x, hi.y, lo.z, src);
  o001 = idx(lo.x, lo.y, hi.z, src); o101 = idx(hi.x, lo.y, hi.z, src);
  o011 = idx(lo.x, hi.y, hi.z, src); o111 = idx(hi.x, hi.y, hi.z, src);
}
for (int c = 0; c < 3; c++) {
  float sampled = 0.0f;
  if (valid) {
    uint base = uint(c) * O;
    float a000 = outer[base + o000] * fac, a100 = outer[base + o100] * fac;
    float a010 = outer[base + o010] * fac, a110 = outer[base + o110] * fac;
    float a001 = outer[base + o001] * fac, a101 = outer[base + o101] * fac;
    float a011 = outer[base + o011] * fac, a111 = outer[base + o111] * fac;
    float aa = a000 + (a100 - a000) * dx;
    float bb = a010 + (a110 - a010) * dx;
    float cc = a001 + (a101 - a001) * dx;
    float dd = a011 + (a111 - a011) * dx;
    float low = aa + (bb - aa) * dy, high = cc + (dd - cc) * dy;
    sampled = low + (high - low) * dz;
  }
  out0[c * N + i] = inner[c * N + i] + sampled;
}
