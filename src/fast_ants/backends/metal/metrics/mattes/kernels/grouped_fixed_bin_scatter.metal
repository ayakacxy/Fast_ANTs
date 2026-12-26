uint task=thread_position_in_grid.x,B=meta[1],row=task%B,tile=task/B;
uint target=offsets[row]+local_offsets[task];
uint begin=tile*meta[2],end=begin+metal::min(meta[2],meta[0]-begin);
for(uint n=begin;n<end;n++)if(uint(bin_indices[n])==row)out0[target++]=n;
