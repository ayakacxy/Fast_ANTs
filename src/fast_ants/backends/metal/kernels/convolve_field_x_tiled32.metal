uint3 p3=thread_position_in_grid,lt=thread_position_in_threadgroup,tgp=p3/uint3(256u,1u,1u);
int L=int(meta[0]),K=int(meta[1]),rad=K/2;
uint row=(p3.z*meta[2]+p3.y)*meta[0];
int gx_base=int(tgp.x)*256;
threadgroup float sh[256+64];
uint total_load=uint(256+2*rad);
for(uint u=lt.x;u<total_load;u+=256u){
  int sx=metal::clamp(gx_base+int(u)-rad,0,L-1);
  sh[u]=data[row+uint(sx)];
}
threadgroup_barrier(mem_flags::mem_threadgroup);
int x=gx_base+int(lt.x);
if(x<L){
  float2 total=float2(0);
  for(int k=0;k<K;k++)total=compensated(total,coeff[k]*sh[int(lt.x)+k]);
  out0[row+uint(x)]=total.x;
}
