unsigned int t=threadIdx.x,task=blockIdx.x,row=0;
while(task>=tasks[row+1])row++;
unsigned int begin=offsets[row]+(task-tasks[row])*TILE;
unsigned int end=min(offsets[row+1],begin+TILE);
__shared__ float histogram[B*K];__shared__ unsigned int count;
for(unsigned int q=t;q<B*K;q+=256)histogram[q]=0;
if(t==0)count=0;__syncthreads();
unsigned int selected=0;
for(unsigned int q=begin+t;q<end;q+=256){
  unsigned int n=order[q];float value=moving[n];
  if(!valid[n]||value<range[0]||value>range[1])continue;
  selected++;int mi=bin_indices[n];float fraction=fractions[n];
#if HAS_GEOMETRY && P > 0
  const float* linear=reinterpret_cast<const float*>(control+24);
  const float* translation=linear+P*9;
  float position[3],intensity[P?P:1];
  for(int c=0;c<3;c++){
    float value=fixed[24+c];
    for(int j=0;j<3;j++)value+=fixed[15+c*3+j]*(points[3*n+j]-fixed[27+j]);
    position[c]=value;}
  for(unsigned int p=0;p<P;p++){
    float total=0;for(int c=0;c<3;c++){
      float spatial=translation[p*3+c];
      for(int j=0;j<3;j++)spatial=__fmaf_rn(linear[p*9+c*3+j],position[j],spatial);
      total=__fmaf_rn(gradients[3*n+c],spatial,total);}
    intensity[p]=total;}
#endif
  for(int k=0;k<4;k++){
    int column=mi+k-1;float argument=float(k-1)-fraction;
#if AGGREGATE
    #if __CUDA_ARCH__ >= 700
    unsigned int active=__activemask();
    unsigned int exact=__ballot_sync(active,fraction==0.0f);
    if(fraction==0.0f){
      unsigned int peers=__match_any_sync(exact,mi);
      if((t&31)==__ffs(peers)-1)atomicAdd(&histogram[column*K],cubic(argument)*float(__popc(peers)));
    }else atomicAdd(&histogram[column*K],cubic(argument));
    #else
    atomicAdd(&histogram[column*K],cubic(argument));
    #endif
#else
    atomicAdd(&histogram[column*K],cubic(argument));
#endif
    float weight=cubic_derivative(argument);
    for(unsigned int p=0;p<P;p++){
#if HAS_GEOMETRY
      float comp=(P>0)?intensity[p]:0.0f;
#else
      float comp=intensity[n*P+p];
#endif
#if AGGREGATE && HAS_GEOMETRY && P > 0
      float contribution=comp*weight;
      if(contribution!=0)atomicAdd(&histogram[column*K+p+1],contribution);
#else
      atomicAdd(&histogram[column*K+p+1],comp*weight);
#endif
    }
  }
}
atomicAdd(&count,selected);__syncthreads();
for(unsigned int q=t;q<B*K;q+=256)out0[task*B*K+q]=histogram[q];
if(t==0)out1[task]=count;
