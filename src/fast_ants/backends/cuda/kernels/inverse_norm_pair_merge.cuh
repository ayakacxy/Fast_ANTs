unsigned int side=blockIdx.x,t=threadIdx.x,count=meta[2*side];
const float* data=side==0?first:second;float* scratch=out0+2*side*meta[4];
for(unsigned int row=t;row<count;row+=256){scratch[2*row]=data[2*row];scratch[2*row+1]=data[2*row+1];}
__syncthreads();
for(unsigned int stride=1;stride<count;stride*=2){
  for(unsigned int row=2*stride*t;row<count;row+=2*stride*256){
    unsigned int other=row+stride;
    if(other<count){scratch[2*row]+=scratch[2*other];scratch[2*row+1]=max(scratch[2*row+1],scratch[2*other+1]);}
  }
  __syncthreads();
}
if(t==0){out1[2*side]=scratch[0]/float(meta[2*side+1]);out1[2*side+1]=scratch[1];}
