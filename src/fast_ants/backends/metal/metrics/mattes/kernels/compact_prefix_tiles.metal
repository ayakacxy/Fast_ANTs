uint i=thread_position_in_grid.x,t=thread_index_in_threadgroup;
threadgroup uint scratch[256];uint v=i<meta[0]?uint(valid[i]):0;
scratch[t]=v;threadgroup_barrier(mem_flags::mem_threadgroup);
for(uint offset=1;offset<256;offset*=2){
  uint previous=t>=offset?scratch[t-offset]:0;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  scratch[t]+=previous;
  threadgroup_barrier(mem_flags::mem_threadgroup);
}
if(i<meta[0])out0[i]=scratch[t]-v;
if(t==255)out1[i/256]=scratch[t];
