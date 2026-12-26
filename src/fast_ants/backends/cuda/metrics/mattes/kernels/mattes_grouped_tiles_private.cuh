unsigned int t=threadIdx.x,task=blockIdx.x,row=0;
while(task>=tasks[row+1])row++;
unsigned int begin=offsets[row]+(task-tasks[row])*TILE;
unsigned int end=min(offsets[row+1],begin+TILE);
__shared__ float histogram[B*256];__shared__ unsigned int count;
for(unsigned int column=0;column<B;column++)histogram[column*256+t]=0;
if(t==0)count=0;__syncthreads();
unsigned int selected=0;
for(unsigned int q=begin+t;q<end;q+=256){
  unsigned int n=order[q];float value=moving[n];
  if(!valid[n]||value<range[0]||value>range[1])continue;
  selected++;int mi=bin_indices[n];float fraction=fractions[n];
  for(int k=0;k<4;k++){
    int column=mi+k-1;float argument=float(k-1)-fraction;
    histogram[column*256+t]+=cubic(argument);}}
atomicAdd(&count,selected);__syncthreads();
unsigned int lane=t&31,warp=t/32;
for(unsigned int column=warp;column<B;column+=8){
  float total=0;
  for(unsigned int q=lane;q<256;q+=32)total+=histogram[column*256+q];
  for(int shift=16;shift;shift/=2)total+=__shfl_down_sync(0xffffffff,total,shift);
  if(lane==0)out0[task*B+column]=total;}
if(t==0)out1[task]=count;
