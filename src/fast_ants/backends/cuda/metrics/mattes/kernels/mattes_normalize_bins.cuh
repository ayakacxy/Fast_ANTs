unsigned int B=meta[0],P=meta[1]-1;
out0[i]=histogram[i*(P+1)]*controls[0];
for(unsigned int p=0;p<P;p++)out1[i*P+p]=histogram[i*(P+1)+p+1]*controls[1];
if(i<B)out2[i]=float(counts[i])*controls[0];
