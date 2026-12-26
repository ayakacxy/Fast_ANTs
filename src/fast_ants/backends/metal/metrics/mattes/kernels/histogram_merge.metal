#if INDEXED
uint N=sample_count[0],block=metal::max(2048u,(N+127u)/128u),active_chunks=(N+block-1)/block;
#else
uint active_chunks=meta[1];
#endif
uint i=thread_position_in_grid.x,S=meta[0];float2 v=float2(0);
for(uint c=0;c<active_chunks;c++)v=compensated(v,data[c*S+i]);out0[i]=v.x;
