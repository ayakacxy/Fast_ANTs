uint3 p3=thread_position_in_grid;
int3 n=int3(meta[0],meta[1],meta[2]), src=int3(meta[3],meta[4],meta[5]);
if(int(p3.x)>=n.x||int(p3.y)>=n.y||int(p3.z)>=n.z)return;
int3 p=int3(p3);uint N=meta[0]*meta[1]*meta[2],O=meta[3]*meta[4]*meta[5];
uint i=idx(p.x,p.y,p.z,n);float3 q;
for(int c=0;c<3;c++){
  float v=offset[c]+linear[c*3]*float(p.x)+linear[c*3+1]*float(p.y)+linear[c*3+2]*float(p.z);
  for(int j=0;j<3;j++)v+=inverse[c*3+j]*inner[j*N+i];q[c]=v;}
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
#if WITH_NORMS
float sum=0.0f;
#endif
for(int c=0;c<3;c++){
  float sampled=0.0f;
  if(valid){
    uint base=uint(c)*O;
    float s000=outer[base+o000],s010=outer[base+o010],s001=outer[base+o001],s011=outer[base+o011];
    float aa=s000+(outer[base+o100]-s000)*dx;
    float bb=s010+(outer[base+o110]-s010)*dx;
    float cc=s001+(outer[base+o101]-s001)*dx;
    float dd=s011+(outer[base+o111]-s011)*dx;
    float l=aa+(bb-aa)*dy, h=cc+(dd-cc)*dy;
    sampled=l+(h-l)*dz;
  }
#if WITH_NORMS
  float residual=inner[c*N+i]+sampled;
  out0[c*N+i]=residual;
  float v=residual/spacing[c];sum+=v*v;
#else
  out0[c*N+i]=inner[c*N+i]+sampled;
#endif
}
#if WITH_NORMS
out1[i]=metal::sqrt(sum);
#endif
