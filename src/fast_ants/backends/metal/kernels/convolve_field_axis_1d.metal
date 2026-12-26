uint i=thread_position_in_grid.x;
int L=int(meta[0]),K=int(meta[1]),S=int(meta[2]);
int p=int(i/uint(S))%L;uint base=i-uint(p*S);float2 total=float2(0);
for(int k=0;k<K;k++){
  uint j=base+uint(metal::clamp(p+k-K/2,0,L-1)*S);
  total=compensated(total,coeff[k]*data[j]);
}
__OUT_STMT__
