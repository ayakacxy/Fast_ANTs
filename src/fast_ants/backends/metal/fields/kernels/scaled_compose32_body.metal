for(int c=0;c<3;c++){
  float sampled=0.0f;
  if(valid){
    float3 point=metal::clamp(q,float3(0),float3(src-1));
    int3 lo=int3(metal::floor(point)),hi=metal::min(lo+1,src-1);
    float3 d=point-float3(lo);uint base=c*O;
    float a000=outer[base+idx(lo.x,lo.y,lo.z,src)]*factor[0];
    float a100=outer[base+idx(hi.x,lo.y,lo.z,src)]*factor[0];
    float a010=outer[base+idx(lo.x,hi.y,lo.z,src)]*factor[0];
    float a110=outer[base+idx(hi.x,hi.y,lo.z,src)]*factor[0];
    float a001=outer[base+idx(lo.x,lo.y,hi.z,src)]*factor[0];
    float a101=outer[base+idx(hi.x,lo.y,hi.z,src)]*factor[0];
    float a011=outer[base+idx(lo.x,hi.y,hi.z,src)]*factor[0];
    float a111=outer[base+idx(hi.x,hi.y,hi.z,src)]*factor[0];
    float aa=(a000-0.0f)+(a100-a000)*d.x;
    float bb=(a010-0.0f)+(a110-a010)*d.x;
    float cc=(a001-0.0f)+(a101-a001)*d.x;
    float dd=(a011-0.0f)+(a111-a011)*d.x;
    float low=aa+(bb-aa)*d.y,high=cc+(dd-cc)*d.y;
    sampled=low+(high-low)*d.z;
  }
  out0[c*N+i]=inner[c*N+i]+sampled;
}
