float2 total=make_float2(0.0f,0.0f);unsigned int count=0;
for(unsigned int b=0;b<meta[0];b++){total=compensated(total,sums[b]);count+=counts[b];}
out0[0]=count?total.x/float(count):0.0f;out1[0]=count;
