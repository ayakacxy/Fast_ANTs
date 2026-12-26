unsigned int lane = threadIdx.x & 31u;
unsigned int warp_in_block = threadIdx.x >> 5;
unsigned int item = blockIdx.x * 8u + warp_in_block;
unsigned int B = meta[0], K = meta[1];
unsigned int stride = B * K;
if (item >= B * stride) return;
unsigned int row = item / stride;
unsigned int column = item - row * stride;
unsigned int t0 = tasks[row], t1 = tasks[row + 1];
float2 total = make_float2(0.0f, 0.0f);
for (unsigned int task = t0 + lane; task < t1; task += 32u) {
  total = compensated(total, partial[task * stride + column]);
}
float sum = total.x;
for (int shift = 16; shift > 0; shift >>= 1) {
  sum += __shfl_down_sync(0xffffffffu, sum, shift);
}
if (lane == 0u) out0[item] = sum;
if (column == 0u) {
  unsigned int count = 0u;
  for (unsigned int task = t0 + lane; task < t1; task += 32u) {
    count += counts[task];
  }
  for (int shift = 16; shift > 0; shift >>= 1) {
    count += __shfl_down_sync(0xffffffffu, count, shift);
  }
  if (lane == 0u) out1[row] = count;
}
