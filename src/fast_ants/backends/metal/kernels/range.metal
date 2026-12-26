float lo=data[0],hi=data[0];
for(uint i=1;i<meta[0];i++){lo=metal::min(lo,data[i]);hi=metal::max(hi,data[i]);}
out0[0]=lo;out0[1]=hi;
