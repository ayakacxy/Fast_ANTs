unsigned int t = threadIdx.x, lane = t & 31u, warp = t >> 5;
float2 local_sum = make_float2(0.0f, 0.0f);
unsigned int local_cnt = 0u;
for (unsigned int b = t; b < meta[0]; b += 256u) {
  local_sum = compensated(local_sum, block_sums[b]);
  local_cnt += block_counts[b];
}
float s = local_sum.x;
for (int shift = 16; shift > 0; shift >>= 1) {
  s += __shfl_down_sync(0xffffffffu, s, shift);
  local_cnt += __shfl_down_sync(0xffffffffu, local_cnt, shift);
}
__shared__ float w_sum[8];
__shared__ unsigned int w_cnt[8];
if (lane == 0u) {
  w_sum[warp] = s;
  w_cnt[warp] = local_cnt;
}
__syncthreads();
if (t < 32u) {
  float final_s = (t < 8u) ? w_sum[t] : 0.0f;
  unsigned int final_c = (t < 8u) ? w_cnt[t] : 0u;
  for (int shift = 4; shift > 0; shift >>= 1) {
    final_s += __shfl_down_sync(0xffffffffu, final_s, shift);
    final_c += __shfl_down_sync(0xffffffffu, final_c, shift);
  }
  if (t == 0u) {
    out0[0] = final_c ? final_s / float(final_c) : 0.0f;
    out1[0] = final_c;
  }
}
