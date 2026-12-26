float2 sum=float2(state[0],state[1]);float maximum=state[2];
for(uint i=meta[0];i<meta[1];i++){sum=compensated(sum,data[i]);maximum=metal::max(maximum,data[i]);}
out0[0]=sum.x;out0[1]=sum.y;out0[2]=maximum;
