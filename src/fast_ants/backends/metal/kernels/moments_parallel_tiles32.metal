uint gid=thread_position_in_grid.x,t=thread_index_in_threadgroup;
uint b=gid/256u,begin=b*meta[4];
uint end=begin+metal::min(meta[4],meta[3]-begin);
int3 n=int3(meta[0],meta[1],meta[2]);
float2 sums[4];for(uint c=0;c<4;c++)sums[c]=float2(0);
for(uint offset=t;offset<end-begin;offset+=256u){
  uint i=begin+offset;
  float value=data[i];int3 p=xyz(i,n);
  sums[0]=compensated(sums[0],value);
  for(uint c=0;c<3;c++){
    float coordinate=float(p[c])-float(n[c]-1)*0.5f;
    sums[c+1]=compensated(sums[c+1],value*coordinate);
  }
}
threadgroup float2 states[1024];
for(uint c=0;c<4;c++)states[c*256u+t]=sums[c];
threadgroup_barrier(mem_flags::mem_threadgroup);
for(uint stride=128u;stride>0;stride/=2u){
  if(t<stride){
    for(uint c=0;c<4;c++){
      uint at=c*256u+t;float2 other=states[at+stride];
      float2 total=compensated(states[at],other.x);
      states[at]=compensated(total,-other.y);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}
if(t==0){
  for(uint c=0;c<4;c++){
    out0[b*4u+c]=states[c*256u].x;
    out1[b*4u+c]=states[c*256u].y;
  }
}
