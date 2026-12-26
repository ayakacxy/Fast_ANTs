uint t=thread_index_in_threadgroup,B=meta[0],P=meta[1],K=P+1u;
threadgroup uint flags[32];uint bad=status[1];float result=0;
if(t<K){
  if(bad==0u){
    float sum=0,normalization=scales[0],factor=scales[1];
    for(uint i=0;i<B;i++){
      float fixed=marginals[i];
      if(fixed<=PDF_EPS)continue;
      float log_fixed=t==0u?metal::log(fixed):0.0f;
      for(uint j=0;j<B;j++){
        uint cell=(i*B+j)*K;
        float moving=marginals[B+j];
        float joint=as_type<float>(packed[cell])*normalization;
        if(moving>PDF_EPS&&joint>PDF_EPS){
          float ratio=metal::log(joint/moving);
          if(t==0u)sum=metal::fma(joint,ratio-log_fixed,sum);
          else{
            float derivative=as_type<float>(packed[cell+t])*factor;
            sum=metal::fma(derivative,ratio,sum);
          }
        }
      }
    }
    result=t==0u?-sum:sum;
    if(!metal::isfinite(result))bad|=16u;
  }else result=t==0u?3.4028234663852886e38f:0.0f;
  out0[t]=as_type<uint>(result);
}
flags[t]=bad;
threadgroup_barrier(mem_flags::mem_threadgroup);
if(t==0u){
  uint total=0;for(uint i=0;i<32u;i++)total|=flags[i];
  out0[K]=status[0];out0[K+1u]=total;
}
