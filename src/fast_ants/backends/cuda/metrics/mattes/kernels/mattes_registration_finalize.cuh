unsigned int t=threadIdx.x;
__shared__ float joint[B*B],ratio[B*B],fixed[B],moving[B],log_fixed[B],scale[2];
__shared__ unsigned int state[2];
if(t==0){state[0]=0;state[1]=0;}__syncthreads();
unsigned int bad=0;
for(unsigned int at=t;at<B*B*K;at+=256){
  float value=histogram[at];
  if(!isfinite(value)||(at%K==0&&value<0))bad|=1;}
if(bad)atomicOr(&state[1],bad);
#if PRELOAD_JOINT
for(unsigned int at=t;at<B*B;at+=256)joint[at]=histogram[at*K];
__syncthreads();
#endif
if(t==0){
  unsigned int count=0;double total=0,correction=0;
  for(unsigned int row=0;row<B;row++){
    count+=counts[row];
    for(unsigned int column=0;column<B;column++){
#if PRELOAD_JOINT
      float value=joint[row*B+column];
#else
      float value=histogram[(row*B+column)*K];
#endif
      double a=double(value)-correction,s=total+a;correction=(s-total)-a;total=s;}}
  float sum=float(total),denominator=params[0]*float(count);unsigned int flags=0;
  if(count==0||sum<PDF_EPS)flags|=2;
  if(!isfinite(sum)||!isfinite(denominator)||denominator<=0)flags|=4;
  if(flags)atomicOr(&state[1],flags);
  scale[0]=float(1.0/double(sum));scale[1]=float(-1.0/double(denominator));state[0]=count;}
__syncthreads();
if(state[1]){if(t<K)out0[t]=__float_as_uint(0.0f);
  if(t==0){out0[P+1]=state[0];out0[P+2]=state[1];}return;}
#if PRELOAD_JOINT
for(unsigned int at=t;at<B*B;at+=256)joint[at]=joint[at]*scale[0];
#else
for(unsigned int at=t;at<B*B;at+=256)joint[at]=histogram[at*K]*scale[0];
#endif
if(t<B){fixed[t]=float(counts[t])*scale[0];log_fixed[t]=logf(fixed[t]);}
__syncthreads();
if(t<B){float total=0;for(unsigned int row=0;row<B;row++)total+=joint[row*B+t];moving[t]=total;}
__syncthreads();
for(unsigned int at=t;at<B*B;at+=256){unsigned int row=at/B,column=at%B;
  ratio[at]=(fixed[row]>PDF_EPS&&moving[column]>PDF_EPS&&joint[at]>PDF_EPS)?
    logf(joint[at]/moving[column]):0.0f;}
__syncthreads();
if(t<K){float total=0;
  for(unsigned int row=0;row<B;row++){
    if(fixed[row]<=PDF_EPS)continue;
    for(unsigned int column=0;column<B;column++){
      unsigned int at=row*B+column;
      if(moving[column]>PDF_EPS&&joint[at]>PDF_EPS){
        if(t==0)total=__fmaf_rn(joint[at],ratio[at]-log_fixed[row],total);
        else {float derivative=histogram[at*K+t]*scale[1];
          total=__fmaf_rn(derivative,ratio[at],total);}}}}
  out0[t]=__float_as_uint(t==0?-total:total);}
if(t==0){out0[P+1]=state[0];out0[P+2]=state[1];}
