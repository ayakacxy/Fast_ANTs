uint row=thread_position_in_grid.x,B=meta[0],count=0;
for(uint tile=0;tile<meta[1];tile++){
  uint i=tile*B+row;out0[i]=count;count+=counts[i];
}
out1[row]=count;
