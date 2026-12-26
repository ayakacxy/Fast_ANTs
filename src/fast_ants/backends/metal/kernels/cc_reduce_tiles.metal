uint i=thread_position_in_grid.x,t=thread_index_in_threadgroup;
threadgroup float sums[256];threadgroup uint counts[256];
bool take=i<meta[0]&&valid[i];sums[t]=take?score[i]:0.0f;counts[t]=uint(take);
threadgroup_barrier(mem_flags::mem_threadgroup);
for(uint stride=128;stride>0;stride/=2){
  if(t<stride){sums[t]+=sums[t+stride];counts[t]+=counts[t+stride];}
  threadgroup_barrier(mem_flags::mem_threadgroup);
}
if(t==0){out0[i/256]=sums[0];out1[i/256]=counts[0];}
