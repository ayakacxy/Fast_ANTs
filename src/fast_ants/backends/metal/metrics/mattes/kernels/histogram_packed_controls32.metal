#if INDEXED
uint N=sample_count[0],block=metal::max(2048u,(N+127u)/128u);
uint active=(N+block-1u)/block;
#else
uint active=meta[1];
#endif
uint i=thread_position_in_grid.x,S=meta[0],B=meta[2];
if(i<S){
  float2 total=float2(0);
  for(uint c=0;c<active;c++)total=compensated(total,data[c*S+i]);
  out0[i]=as_type<uint>(total.x);
}else if(i<S+B+1u){
  uint j=i-S,total=0;
#if DERIVE_TOTAL
  if(j<B){
    for(uint c=0;c<active;c++)total+=counts[c*(B+1u)+j];
  }else{
    for(uint c=0;c<active;c++)
      for(uint row=0;row<B;row++)total+=counts[c*(B+1u)+row];
  }
#else
  for(uint c=0;c<active;c++)total+=counts[c*(B+1u)+j];
#endif
  out0[i]=total;
}
#if HAS_BADFLAGS
else{
  uint begin=(i-S-B-1u)*256u,flag=0;
  for(uint j=begin;j<metal::min(meta[3],begin+256u);j++)flag|=badflags[j];
  out0[i]=flag;
}
#endif
