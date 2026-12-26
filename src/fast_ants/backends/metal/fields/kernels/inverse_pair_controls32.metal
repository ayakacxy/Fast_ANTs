uint t=thread_index_in_threadgroup,side=thread_position_in_grid.x/256u,count=0u;
float2 total=float2(0);float maximum=0.0f;
threadgroup float sums[256],maxima[256];
if(side==0u){
  count=meta[0];
  for(uint b=t;b<meta[1];b+=256u){
    total=compensated(total,partial0[2u*b]);
    maximum=metal::max(maximum,partial0[2u*b+1u]);
  }
}
#if NUM_SIDES == 2
else if(side==1u){
  count=meta[2];
  for(uint b=t;b<meta[3];b+=256u){
    total=compensated(total,partial1[2u*b]);
    maximum=metal::max(maximum,partial1[2u*b+1u]);
  }
}
#endif
sums[t]=total.x;maxima[t]=maximum;
threadgroup_barrier(mem_flags::mem_threadgroup);
for(uint stride=128u;stride>0u;stride/=2u){
  if(t<stride){sums[t]+=sums[t+stride];maxima[t]=metal::max(maxima[t],maxima[t+stride]);}
  threadgroup_barrier(mem_flags::mem_threadgroup);
}
if(t==0u){out0[2u*side]=sums[0]/float(count);out0[2u*side+1u]=maxima[0];}
