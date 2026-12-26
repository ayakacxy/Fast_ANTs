float2 total=make_float2(0.0f,0.0f);float maximum=0.0f;
if(i<meta[1])for(unsigned int x=0;x<meta[0];x++){
  float v=data[i*meta[0]+x];maximum=max(maximum,v);
  if(isfinite(v)&&isfinite(total.x))total=compensated(total,v);
  else total=make_float2(total.x+v,0.0f);
}
__shared__ float sums[256],maxima[256];unsigned int t=threadIdx.x;
sums[t]=total.x;maxima[t]=maximum;__syncthreads();
for(unsigned int stride=1;stride<256;stride*=2){
  if(t%(2*stride)==0&&i+stride<meta[1]){
    sums[t]+=sums[t+stride];maxima[t]=max(maxima[t],maxima[t+stride]);
  }
  __syncthreads();
}
if(t==0){out0[2*blockIdx.x]=sums[0];out0[2*blockIdx.x+1]=maxima[0];}
