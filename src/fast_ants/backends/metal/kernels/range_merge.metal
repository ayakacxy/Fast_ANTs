float lo=data[0],hi=data[1];
for(uint b=1;b<meta[0];b++){lo=metal::min(lo,data[2*b]);hi=metal::max(hi,data[2*b+1]);}
out0[0]=lo;out0[1]=hi;
