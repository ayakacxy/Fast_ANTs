unsigned int B=meta[0],K=meta[1],count=0,bad=0;
double total=0,correction=0;
for(unsigned int row=0;row<B;row++){
  count+=counts[row];
  for(unsigned int column=0;column<B;column++){
    unsigned int at=(row*B+column)*K;float value=histogram[at];
    if(!isfinite(value)||value<0)bad|=1;
    double a=double(value)-correction,s=total+a;correction=(s-total)-a;total=s;
    for(unsigned int p=1;p<K;p++)if(!isfinite(histogram[at+p]))bad|=1;
  }
}
float sum=float(total),denominator=params[0]*float(count);
if(count==0||sum<PDF_EPS)bad|=2;
if(!isfinite(sum)||!isfinite(denominator)||denominator<=0)bad|=4;
out0[0]=bad?0:float(1.0/double(sum));
out0[1]=bad?0:float(-1.0/double(denominator));
out1[0]=count;out1[1]=bad;
