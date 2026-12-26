float2 total=float2(0);uint count=0;
for(uint b=0;b<meta[0];b++){total=compensated(total,sums[b]);count+=counts[b];}
out0[0]=count?total.x/float(count):0.0f;out1[0]=count;
