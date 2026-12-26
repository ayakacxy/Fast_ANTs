unsigned int t=threadIdx.x;
__shared__ float lo[256],hi[256];
lo[t]=i<meta[0]?data[i]:INFINITY;hi[t]=i<meta[0]?data[i]:-INFINITY;
__syncthreads();
for(unsigned int stride=128;stride>0;stride/=2){
  if(t<stride){lo[t]=min(lo[t],lo[t+stride]);hi[t]=max(hi[t],hi[t+stride]);}
  __syncthreads();
}
if(t==0){out0[2*(i/256)]=lo[0];out0[2*(i/256)+1]=hi[0];}
