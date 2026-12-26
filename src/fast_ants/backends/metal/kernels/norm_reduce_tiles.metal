uint i=thread_position_in_grid.x,t=thread_index_in_threadgroup;
threadgroup float sums[256],maxima[256];float v=i<meta[0]?data[i]:0.0f;
sums[t]=v;maxima[t]=v;threadgroup_barrier(mem_flags::mem_threadgroup);
for(uint stride=128;stride>0;stride/=2){
  if(t<stride){sums[t]+=sums[t+stride];maxima[t]=metal::max(maxima[t],maxima[t+stride]);}
  threadgroup_barrier(mem_flags::mem_threadgroup);
}
if(t==0){out0[2*(i/256)]=sums[0];out0[2*(i/256)+1]=maxima[0];}
