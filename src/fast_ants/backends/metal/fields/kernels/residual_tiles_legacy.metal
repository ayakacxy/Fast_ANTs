uint i=thread_position_in_grid.x,t=thread_index_in_threadgroup;
uint count=meta[0]*meta[1]*meta[2];
threadgroup float sums[256],maxima[256];
float norm=0.0f;
if(i<count){
  int3 n=int3(meta[0],meta[1],meta[2]);
  int3 src=int3(meta[3],meta[4],meta[5]),p=xyz(i,n);uint N=meta[0]*meta[1]*meta[2],O=meta[3]*meta[4]*meta[5];float3 q;
  for(int c=0;c<3;c++){
    float v=offset[c]+linear[c*3]*float(p.x)+linear[c*3+1]*float(p.y)+linear[c*3+2]*float(p.z);
    for(int j=0;j<3;j++)v+=inverse[c*3+j]*inner[j*N+i];q[c]=v;}
  bool valid=inside(q,src);
  float squared=0.0f;
  for(int c=0;c<3;c++){
    float residual=inner[c*N+i]+(valid?sample1(outer+c*O,q,src):0.0f);
    out0[c*N+i]=residual;
    float scaled=residual/spacing[c];squared+=scaled*scaled;
  }
  norm=metal::sqrt(squared);out1[i]=norm;
}
sums[t]=norm;maxima[t]=norm;
threadgroup_barrier(mem_flags::mem_threadgroup);
for(uint stride=128u;stride>0u;stride/=2u){
  if(t<stride){sums[t]+=sums[t+stride];maxima[t]=metal::max(maxima[t],maxima[t+stride]);}
  threadgroup_barrier(mem_flags::mem_threadgroup);
}
if(t==0u){out2[2u*(i/256u)]=sums[0];out2[2u*(i/256u)+1u]=maxima[0];}
