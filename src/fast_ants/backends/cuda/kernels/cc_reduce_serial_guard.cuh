float2 total=make_float2(0.0f,0.0f);unsigned int count=0;
for(unsigned int j=0;j<meta[0];j++)if(valid[j]){total=compensated(total,score[j]);count++;}
out0[0]=count?total.x/float(count):0.0f;out1[0]=count;
