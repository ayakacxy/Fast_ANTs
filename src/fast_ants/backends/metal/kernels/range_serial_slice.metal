float lo=state[0],hi=state[1];
for(uint i=meta[0];i<meta[1];i++){lo=metal::min(lo,data[i]);hi=metal::max(hi,data[i]);}
out0[0]=lo;out0[1]=hi;
