uint i = thread_position_in_grid.x;
uint B = meta[0], K = meta[1], S = meta[2], BK = B * K;
if (i < S) {
  uint row = i / BK, col = i % BK;
  uint t0 = row_offsets[row], t1 = row_offsets[row + 1u];
  float2 total = float2(0);
  for (uint t = t0; t < t1; t++)
    total = compensated(total, data[t * BK + col]);
  out0[i] = as_type<uint>(total.x);
} else if (i < S + B + 1u) {
  uint j = i - S, total = 0;
  if (j < B) {
    uint t0 = row_offsets[j], t1 = row_offsets[j + 1u];
    for (uint t = t0; t < t1; t++) total += counts[t];
  } else {
    for (uint t = 0; t < meta[3]; t++) total += counts[t];
  }
  out0[i] = total;
} else {
  uint begin = (i - S - B - 1u) * 256u, flag = 0;
  for (uint j = begin; j < metal::min(meta[4], begin + 256u); j++)
    flag |= badflags[j];
  out0[i] = flag;
}
