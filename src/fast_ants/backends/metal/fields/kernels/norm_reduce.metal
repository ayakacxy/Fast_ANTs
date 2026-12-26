float2 sum=float2(0);float maximum=0;
for(uint i=0;i<meta[0];i++){sum=compensated(sum,data[i]);maximum=metal::max(maximum,data[i]);}
out0[0]=sum.x/float(meta[0]);out0[1]=maximum;
