int L=int(meta[0]),K=int(meta[1]);
unsigned int base=(i/L)*L;int p=i%L;float2 total=make_float2(0.0f,0.0f);
for(int k=0;k<K;k++) total=compensated(total,coeff[k]*data[base+min(max(p+k-K/2,0),L-1)]);
out0[i]=total.x;
