float2 total=float2(0);float maximum=0;
for(uint b=0;b<meta[1];b++){total=compensated(total,data[2*b]);maximum=metal::max(maximum,data[2*b+1]);}
out0[0]=total.x/float(meta[0]);out0[1]=maximum;
