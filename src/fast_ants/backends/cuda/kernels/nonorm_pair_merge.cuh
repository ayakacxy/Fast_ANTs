unsigned int side=blockIdx.x, t=threadIdx.x, lane=t&31u, warp=t>>5;
const float* sums=side==0u?s0:s1;
const float* maxes=side==0u?m0:m1;
unsigned int nb=side==0u?meta[0]:meta[2];
unsigned int nvox=side==0u?meta[1]:meta[3];
float2 total=make_float2(0.0f,0.0f); float mx=0.0f;
for(unsigned int b=t;b<nb;b+=256u){
  float s=sums[b], m=maxes[b];
  total=(isfinite(s)&&isfinite(total.x))?compensated(total,s):make_float2(total.x+s,0.0f);
  mx=(!isfinite(m)||!isfinite(mx))?(mx+m):fmaxf(mx,m);
}
float s=total.x;
for(int shift=16;shift>0;shift>>=1){
  float os=__shfl_down_sync(0xffffffffu,s,shift);
  float om=__shfl_down_sync(0xffffffffu,mx,shift);
  s+=os;
  mx=(!isfinite(om)||!isfinite(mx))?(mx+om):fmaxf(mx,om);
}
__shared__ float ws[8], wm[8];
if(lane==0u){ws[warp]=s;wm[warp]=mx;}
__syncthreads();
if(t<32u){
  float fs=t<8u?ws[t]:0.0f, fm=t<8u?wm[t]:0.0f;
  for(int shift=4;shift>0;shift>>=1){
    float os=__shfl_down_sync(0xffffffffu,fs,shift);
    float om=__shfl_down_sync(0xffffffffu,fm,shift);
    fs+=os;
    fm=(!isfinite(om)||!isfinite(fm))?(fm+om):fmaxf(fm,om);
  }
  if(t==0u){out0[2u*side]=fs/float(nvox);out0[2u*side+1u]=fm;}
}
