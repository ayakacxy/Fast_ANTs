uint task=thread_position_in_grid.x,B=meta[1],row=task%B,tile=task/B;
uint count=0,begin=tile*meta[2],end=begin+metal::min(meta[2],meta[0]-begin);
for(uint n=begin;n<end;n++)if(uint(bin_indices[n])==row)count++;
out0[task]=count;
