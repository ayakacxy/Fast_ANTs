float2 total=float2(0);uint count=0;
for(uint i=0;i<meta[0];i++)if(valid[i]){total=compensated(total,score[i]);count++;}
out0[0]=count?total.x/float(count):0;out1[0]=count;
