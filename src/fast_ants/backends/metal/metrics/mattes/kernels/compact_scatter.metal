uint i=thread_position_in_grid.x,C=meta[0];
#if HAS_BLOCKS
if(valid[i]){uint position=positions[i]+block_offsets[i/256];
  for(uint c=0;c<C;c++)out0[position*C+c]=data[i*C+c];}
#else
if(valid[i])for(uint c=0;c<C;c++)out0[positions[i]*C+c]=data[i*C+c];
#endif
