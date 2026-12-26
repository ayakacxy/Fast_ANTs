unsigned int line=i;int L=int(meta[0]);unsigned int base=line*L;
float anchor=data[base];
for(int i=0;i<L;i++){float2 feed=make_float2(0.0f,0.0f),back=make_float2(0.0f,0.0f);
  for(int j=0;j<4;j++){
    feed=compensated(feed,coeff[j]*(data[base+max(0,i-j)]-anchor));
    float v=i-j-1>=0?coeff[4+j]*out1[base+i-j-1]:coeff[12+j]*(data[base]-anchor);
    back=compensated(back,v);}
  out1[base+i]=feed.x-back.x;}
for(int i=L-1;i>=0;i--){float2 feed=make_float2(0.0f,0.0f),back=make_float2(0.0f,0.0f);
  for(int j=0;j<4;j++){
    feed=compensated(feed,coeff[8+j]*(data[base+min(L-1,i+j+1)]-anchor));
    float v=i+j+1<L?coeff[4+j]*out2[base+i+j+1]:coeff[16+j]*(data[base+L-1]-anchor);
    back=compensated(back,v);}
  out2[base+i]=feed.x-back.x;}
for(int i=0;i<L;i++)out0[base+i]=out1[base+i]+out2[base+i]+anchor;
