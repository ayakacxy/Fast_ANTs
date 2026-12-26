uint3 p3=thread_position_in_grid,lt=thread_position_in_threadgroup;
uint3 tgid=p3/uint3(16u,4u,4u);
uint tid=(lt.z*4u+lt.y)*16u+lt.x;
int nx=int(meta[3]),ny=int(meta[4]),nz=int(meta[5]);
int L=int(meta[0]),K=int(meta[1]);uint S=meta[2],N=uint(nx*ny*nz);
threadgroup float s_scores[256];threadgroup uint s_indices[256];
float best_sq=0.0f;uint best_idx=0xffffffffu;
if(int(p3.x)<nx&&int(p3.y)<ny&&int(p3.z)<nz){
  int3 q3=int3(p3);
  uint i=idx(q3.x,q3.y,q3.z,int3(nx,ny,nz));
  int p=q3.__AXIS__;
  uint base=i-uint(p)*S;
  bool is_edge=edge(q3,int3(nx,ny,nz));
  float sq=0.0f;
  for(int c=0;c<3;c++){
    uint cbase=uint(c)*N+base;
    float2 total=float2(0);
    for(int k=0;k<K;k++){
      uint j=cbase+uint(metal::clamp(p+k-K/2,0,L-1))*S;
      total=compensated(total,coeff[k]*data[j]);
    }
    float v=__VALUE_EXPR__;
    out0[uint(c)*N+i]=v;
    float sv=v/spacing[c];sq+=sv*sv;
  }
  best_sq=sq>0.0f?sq:0.0f;best_idx=i;
}
s_scores[tid]=best_sq;s_indices[tid]=best_idx;
threadgroup_barrier(mem_flags::mem_threadgroup);
for(uint st=128u;st>0u;st/=2u){
  if(tid<st){
    float other=s_scores[tid+st];uint oidx=s_indices[tid+st];
    if(other>s_scores[tid]||(other==s_scores[tid]&&oidx<s_indices[tid])){
      s_scores[tid]=other;s_indices[tid]=oidx;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}
if(tid==0u){
  uint b=(tgid.z*meta[7]+tgid.y)*meta[6]+tgid.x;
  out1[b]=s_scores[0];out2[b]=s_indices[0];
}
