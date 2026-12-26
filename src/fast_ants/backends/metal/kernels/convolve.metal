uint i=thread_position_in_grid.x;int L=int(meta[0]),K=int(meta[1]);
uint base=(i/L)*L;int p=i%L;float2 total=float2(0);
for(int k=0;k<K;k++) total=compensated(total,coeff[k]*data[base+metal::clamp(p+k-K/2,0,L-1)]);
out0[i]=total.x;
