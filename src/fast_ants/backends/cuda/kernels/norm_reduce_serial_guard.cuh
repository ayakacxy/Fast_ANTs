float2 total=make_float2(0.0f,0.0f);float maximum=0.0f;
for(unsigned int j=0;j<meta[0];j++){total=compensated(total,data[j]);maximum=max(maximum,data[j]);}
out0[0]=total.x/float(meta[0]);out0[1]=maximum;
