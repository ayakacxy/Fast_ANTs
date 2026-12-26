uint c=thread_position_in_grid.x;float2 total=float2(0);
for(uint b=0;b<meta[0];b++){
  total=compensated(total,sums[b*4u+c]);
  total=compensated(total,-correction[b*4u+c]);
}
out0[c]=total.x;
