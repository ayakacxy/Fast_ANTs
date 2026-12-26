for(unsigned int row=i;row<meta[0];row+=256){out0[2*row]=data[2*row];out0[2*row+1]=data[2*row+1];}
__syncthreads();
for(unsigned int stride=1;stride<meta[0];stride*=2){
  for(unsigned int row=2*stride*i;row<meta[0];row+=2*stride*256){
    unsigned int other=row+stride;
    if(other<meta[0]){out0[2*row]+=out0[2*other];out0[2*row+1]=max(out0[2*row+1],out0[2*other+1]);}
  }
  __syncthreads();
}
if(i==0)out0[0]/=float(meta[1]);
