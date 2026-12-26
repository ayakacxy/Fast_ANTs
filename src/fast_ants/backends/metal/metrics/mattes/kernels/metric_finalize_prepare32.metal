uint t=thread_index_in_threadgroup,B=meta[0],P=meta[1],K=P+1u;
uint S=B*B*K,C=B*B;
threadgroup float totals[256];threadgroup uint flags[256];
threadgroup float normalization,derivative_factor;
threadgroup uint state,valid;
float2 sum=float2(0);uint bad=0;
for(uint cell=t;cell<C;cell+=256u){
  float h=as_type<float>(packed[cell*K]);
  if(!metal::isfinite(h))bad|=1u;
  else if(h<0)bad|=2u;
  else sum=compensated(sum,h);
  for(uint p=1;p<K;p++)
    if(!metal::isfinite(as_type<float>(packed[cell*K+p])))bad|=1u;
}
for(uint i=t;i<meta[2];i+=256u)
  if(packed[S+B+1u+i])bad|=1u;
totals[t]=sum.x;flags[t]=bad;
threadgroup_barrier(mem_flags::mem_threadgroup);
for(uint stride=128u;stride>0;stride/=2u){
  if(t<stride){totals[t]+=totals[t+stride];flags[t]|=flags[t+stride];}
  threadgroup_barrier(mem_flags::mem_threadgroup);
}
if(t==0){
  valid=packed[S+B];state=flags[0];normalization=0;derivative_factor=0;
  float total=totals[0],denominator=params[0]*float(valid);
  if(!metal::isfinite(total))state|=4u;
  if(valid==0u||total<PDF_EPS)state|=8u;
  if(valid>0u&&(!metal::isfinite(denominator)||denominator<=0))state|=4u;
  if(state==0u){
    normalization=1.0f/total;
    if(P>0u)derivative_factor=-1.0f/denominator;
    if(!metal::isfinite(normalization)||normalization<=0||
       !metal::isfinite(derivative_factor))state|=4u;
  }
  out0[0]=normalization;out0[1]=derivative_factor;
  out2[0]=valid;out2[1]=state;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if(t<B){
  float fixed=0,moving=0;
  if(state==0u){
    fixed=float(packed[S+t])*normalization;
    for(uint i=0;i<B;i++)
      moving+=as_type<float>(packed[(i*B+t)*K])*normalization;
  }
  out1[t]=fixed;out1[B+t]=moving;
}
