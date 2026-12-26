float2 total=make_float2(0.0f,0.0f);float maximum=0;
for(unsigned int b=0;b<meta[1];b++){total=compensated(total,data[2*b]);maximum=max(maximum,data[2*b+1]);}
out0[0]=total.x/float(meta[0]);out0[1]=maximum;
