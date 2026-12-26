unsigned int B=meta[0],P=meta[1]-1;float total=0;
if(state[1]==0){
  for(unsigned int row=0;row<B;row++){
    if(fixed[row]<=PDF_EPS)continue;
    float log_fixed=logf(fixed[row]);
    for(unsigned int column=0;column<B;column++){
      unsigned int at=row*B+column;
      if(moving[column]>PDF_EPS&&joint[at]>PDF_EPS){
        float ratio=logf(joint[at]/moving[column]);
        if(i==0)total=__fmaf_rn(joint[at],ratio-log_fixed,total);
        else total=__fmaf_rn(pdf[at*P+i-1],ratio,total);
      }
    }
  }
}
float value=i==0?-total:total;
out0[i]=__float_as_uint(value);
if(i==0){out0[P+1]=state[0];out0[P+2]=state[1];}
