uint3 p3=thread_position_in_grid;
int nx=int(meta[3]),ny=int(meta[4]),nz=int(meta[5]);
if(int(p3.x)>=nx||int(p3.y)>=ny||int(p3.z)>=nz)return;
int3 q3=int3(p3);
uint i=idx(q3.x,q3.y,q3.z,int3(nx,ny,nz));
int L=int(meta[0]),K=int(meta[1]);uint S=meta[2],N=uint(nx*ny*nz);
int p=q3.__AXIS__;
uint base=i-uint(p)*S;
bool is_edge=edge(q3,int3(nx,ny,nz));
for(int c=0;c<3;c++){
  uint cbase=uint(c)*N+base;
  float2 total=float2(0);
  for(int k=0;k<K;k++)total=compensated(total,coeff[k]*data[cbase+uint(metal::clamp(p+k-K/2,0,L-1))*S]);
  out0[uint(c)*N+i]=__VALUE_EXPR__;
}
