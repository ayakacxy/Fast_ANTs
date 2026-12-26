uint3 p3=thread_position_in_grid,lt=thread_position_in_threadgroup;
uint3 tgid=p3/uint3(16u,4u,4u);
uint tid=(lt.z*4u+lt.y)*16u+lt.x;
int3 n=int3(meta[0],meta[1],meta[2]),src=int3(meta[3],meta[4],meta[5]);
threadgroup float sums[256],maxima[256];
float norm=0.0f;
if(int(p3.x)<n.x&&int(p3.y)<n.y&&int(p3.z)<n.z){
  int3 p=int3(p3);uint N=meta[0]*meta[1]*meta[2],O=meta[3]*meta[4]*meta[5];
  uint i=idx(p.x,p.y,p.z,n);
  float3 q;
#if SAME_GRID
  for(int c=0;c<3;c++)
    q[c]=float(p[c])+inverse[c*3]*inner[i]+inverse[c*3+1]*inner[N+i]+inverse[c*3+2]*inner[2u*N+i];
#else
  for(int c=0;c<3;c++){
    float v=offset[c]+linear[c*3]*float(p.x)+linear[c*3+1]*float(p.y)+linear[c*3+2]*float(p.z);
    for(int j=0;j<3;j++)v+=inverse[c*3+j]*inner[j*N+i];
    q[c]=v;
  }
#endif
  bool valid=inside(q,src);
  uint o000=0,o100=0,o010=0,o110=0,o001=0,o101=0,o011=0,o111=0;
  float dx=0,dy=0,dz=0;
  if(valid){
    float3 pt=metal::clamp(q,float3(0),float3(src-1));
    int3 lo=int3(metal::floor(pt)),hi=metal::min(lo+1,src-1);
    float3 d=pt-float3(lo);dx=d.x;dy=d.y;dz=d.z;
    o000=idx(lo.x,lo.y,lo.z,src);o100=idx(hi.x,lo.y,lo.z,src);
    o010=idx(lo.x,hi.y,lo.z,src);o110=idx(hi.x,hi.y,lo.z,src);
    o001=idx(lo.x,lo.y,hi.z,src);o101=idx(hi.x,lo.y,hi.z,src);
    o011=idx(lo.x,hi.y,hi.z,src);o111=idx(hi.x,hi.y,hi.z,src);
  }
  float squared=0.0f;
  for(int c=0;c<3;c++){
    float sampled=0.0f;
    if(valid){
      uint base=uint(c)*O;
      float s000=outer[base+o000],s010=outer[base+o010],s001=outer[base+o001],s011=outer[base+o011];
      float aa=s000+(outer[base+o100]-s000)*dx;
      float bb=s010+(outer[base+o110]-s010)*dx;
      float cc=s001+(outer[base+o101]-s001)*dx;
      float dd=s011+(outer[base+o111]-s011)*dx;
      float l=aa+(bb-aa)*dy,h=cc+(dd-cc)*dy;
      sampled=l+(h-l)*dz;
    }
    float residual=inner[c*N+i]+sampled;
    out0[c*N+i]=residual;
    float scaled=residual/spacing[c];squared+=scaled*scaled;
  }
  norm=metal::sqrt(squared);
#if STORE_NORMS
  out1[i]=norm;
#endif
}
sums[tid]=norm;maxima[tid]=norm;
threadgroup_barrier(mem_flags::mem_threadgroup);
for(uint stride=128u;stride>0u;stride/=2u){
  if(tid<stride){sums[tid]+=sums[tid+stride];maxima[tid]=metal::max(maxima[tid],maxima[tid+stride]);}
  threadgroup_barrier(mem_flags::mem_threadgroup);
}
if(tid==0u){
  uint b=(tgid.z*meta[7]+tgid.y)*meta[6]+tgid.x;
#if STORE_NORMS
  out2[2u*b]=sums[0];out2[2u*b+1u]=maxima[0];
#else
  out1[2u*b]=sums[0];out1[2u*b+1u]=maxima[0];
#endif
}
