uint i=thread_position_in_grid.x,S=meta[0],B=meta[1];
if(i<S)out0[i]=as_type<uint>(data[i]);
else if(i<S+B+1u)out0[i]=counts[i-S];
#if HAS_BADFLAGS
else{uint begin=(i-S-B-1u)*256u,bad=0;
  for(uint n=begin;n<metal::min(meta[2],begin+256u);n++)bad|=badflags[n];
  out0[i]=bad;}
#endif
