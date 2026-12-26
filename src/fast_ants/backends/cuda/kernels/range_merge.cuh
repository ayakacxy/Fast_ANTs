float lo=data[0],hi=data[1];
for(unsigned int b=1;b<meta[0];b++){lo=min(lo,data[2*b]);hi=max(hi,data[2*b+1]);}
out0[0]=lo;out0[1]=hi;
