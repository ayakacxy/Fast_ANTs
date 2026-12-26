uint i=thread_position_in_grid.x,S=meta[0];float2 total=float2(0);
for(uint part=0;part<meta[1];part++)total=compensated(total,data[part*S+i]);
out0[i]=total.x;
