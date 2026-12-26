float2 total = float2(0);
for (uint b = 0; b < meta[0]; b++) total = compensated(total, sums[b]);
out0[0] = meta[1] ? total.x / float(meta[1]) : 0.0f;
out1[0] = meta[1];
