uint i=thread_position_in_grid.x;
#if HAS_BLOCKS
if(valid[i])out0[positions[i] + blocks[i/256]]=i;
#else
if(valid[i])out0[positions[i]]=i;
#endif
