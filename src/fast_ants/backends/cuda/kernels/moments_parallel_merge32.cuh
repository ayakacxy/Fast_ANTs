float total=0,error=0;
for(unsigned int b=0;b<meta[0];b++){
  float a=sums[b*4+i]-error,s=total+a;error=(s-total)-a;total=s;
  a=-correction[b*4+i]-error;s=total+a;error=(s-total)-a;total=s;}
out0[i]=total;
