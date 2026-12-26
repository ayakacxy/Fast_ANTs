uint i=thread_position_in_grid.x,t=thread_index_in_threadgroup;
threadgroup float lo[256],hi[256];
lo[t]=i<meta[0]?data[i]:INFINITY;hi[t]=i<meta[0]?data[i]:-INFINITY;
threadgroup_barrier(mem_flags::mem_threadgroup);
for(uint stride=128;stride>0;stride/=2){
  if(t<stride){lo[t]=metal::min(lo[t],lo[t+stride]);hi[t]=metal::max(hi[t],hi[t+stride]);}
  threadgroup_barrier(mem_flags::mem_threadgroup);
}
if(t==0){out0[2*(i/256)]=lo[0];out0[2*(i/256)+1]=hi[0];}
