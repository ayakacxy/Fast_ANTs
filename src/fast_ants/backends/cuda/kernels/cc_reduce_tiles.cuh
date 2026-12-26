unsigned int t=threadIdx.x;
__shared__ float sums[256];__shared__ unsigned int counts[256];
bool take=i<meta[0]&&valid[i];sums[t]=take?score[i]:0.0f;counts[t]=static_cast<unsigned int>(take);
__syncthreads();
for(unsigned int stride=128;stride>0;stride/=2){
  if(t<stride){sums[t]+=sums[t+stride];counts[t]+=counts[t+stride];}
  __syncthreads();
}
if(t==0){out0[i/256]=sums[0];out1[i/256]=counts[0];}
