uint row=thread_position_in_grid.x,B=meta[0],count=0;
if(row<B){for(uint part=0;part<meta[1];part++)count+=counts[part*B+row];}
else{for(uint part=0;part<meta[1];part++)for(uint r=0;r<B;r++)count+=counts[part*B+r];}
out0[row]=count;
