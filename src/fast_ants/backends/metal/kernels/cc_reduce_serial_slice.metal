float2 total=float2(state[0],state[1]);uint count=counts[0];
for(uint i=meta[0];i<meta[1];i++)if(valid[i]){total=compensated(total,score[i]);count++;}
out0[0]=total.x;out0[1]=total.y;out1[0]=count;
