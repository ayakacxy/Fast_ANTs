unsigned int t=threadIdx.x, lane=t&31u, warp=t>>5;
float maximum=0;unsigned int selected=0;
__shared__ float warp_maxima[8];__shared__ unsigned int warp_selected[8];
for(unsigned int b=t;b<meta[1];b+=256){
  if(scores[b]>maximum||(scores[b]==maximum&&indices[b]<selected)){
    maximum=scores[b];selected=indices[b];}}
for(int shift=16;shift>0;shift>>=1){
  float other=__shfl_down_sync(0xffffffffu,maximum,shift);
  unsigned int oidx=__shfl_down_sync(0xffffffffu,selected,shift);
  if(other>maximum||(other==maximum&&oidx<selected)){maximum=other;selected=oidx;}
}
if(lane==0u){warp_maxima[warp]=maximum;warp_selected[warp]=selected;}
__syncthreads();
if(t<32u){
  float fm=t<8u?warp_maxima[t]:0.0f;
  unsigned int fs=t<8u?warp_selected[t]:0xffffffffu;
  for(int shift=4;shift>0;shift>>=1){
    float other=__shfl_down_sync(0xffffffffu,fm,shift);
    unsigned int oidx=__shfl_down_sync(0xffffffffu,fs,shift);
    if(other>fm||(other==fm&&oidx<fs)){fm=other;fs=oidx;}
  }
  if(t==0u)warp_selected[0]=fs;
}
__syncthreads();
if(t<3u)out0[t]=field[t*meta[0]+warp_selected[0]];
