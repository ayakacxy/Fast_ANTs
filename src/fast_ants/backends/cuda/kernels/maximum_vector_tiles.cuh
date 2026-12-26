unsigned int t=threadIdx.x, lane=t&31u, warp=t>>5, N=meta[0];
__shared__ float warp_scores[8];__shared__ unsigned int warp_indices[8];
float squared=0;
if(i<N)for(int c=0;c<3;c++){float v=field[c*N+i]/spacing[c];squared+=v*v;}
float best=squared>0?squared:0.0f;
unsigned int best_idx=i<N?i:0xffffffffu;
for(int shift=16;shift>0;shift>>=1){
  float other=__shfl_down_sync(0xffffffffu,best,shift);
  unsigned int oidx=__shfl_down_sync(0xffffffffu,best_idx,shift);
  if(other>best||(other==best&&oidx<best_idx)){best=other;best_idx=oidx;}
}
if(lane==0u){warp_scores[warp]=best;warp_indices[warp]=best_idx;}
__syncthreads();
if(t<32u){
  float bs=t<8u?warp_scores[t]:0.0f;
  unsigned int bi=t<8u?warp_indices[t]:0xffffffffu;
  for(int shift=4;shift>0;shift>>=1){
    float other=__shfl_down_sync(0xffffffffu,bs,shift);
    unsigned int oidx=__shfl_down_sync(0xffffffffu,bi,shift);
    if(other>bs||(other==bs&&oidx<bi)){bs=other;bi=oidx;}
  }
  if(t==0u){out0[blockIdx.x]=bs;out1[blockIdx.x]=bi;}
}
