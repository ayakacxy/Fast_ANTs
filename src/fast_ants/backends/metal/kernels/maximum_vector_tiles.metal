uint i=thread_position_in_grid.x,t=thread_index_in_threadgroup,N=meta[0];
threadgroup float scores[256];threadgroup uint indices[256];
float squared=0;
if(i<N)for(int c=0;c<3;c++){float v=field[c*N+i]/spacing[c];squared+=v*v;}
scores[t]=squared>0?squared:0.0f;indices[t]=i<N?i:0xffffffffu;
threadgroup_barrier(mem_flags::mem_threadgroup);
for(uint stride=128;stride>0;stride/=2){
  if(t<stride){float other=scores[t+stride];uint index=indices[t+stride];
    if(other>scores[t]||(other==scores[t]&&index<indices[t])){scores[t]=other;indices[t]=index;}}
  threadgroup_barrier(mem_flags::mem_threadgroup);
}
if(t==0){out0[i/256]=scores[0];out1[i/256]=indices[0];}
