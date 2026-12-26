unsigned int t=threadIdx.x;
__shared__ float sums[256],maxima[256];float v=i<meta[0]?data[i]:0.0f;
sums[t]=v;maxima[t]=v;__syncthreads();
for(unsigned int stride=128;stride>0;stride/=2){
  if(t<stride){sums[t]+=sums[t+stride];maxima[t]=max(maxima[t],maxima[t+stride]);}
  __syncthreads();
}
if(t==0){out0[2*(i/256)]=sums[0];out0[2*(i/256)+1]=maxima[0];}
