unsigned int P=meta[0];
for(unsigned int p=0;p<P;p++){
  float total=0;for(int c=0;c<3;c++){
    float spatial=translation[p*3+c];
    for(int j=0;j<3;j++)spatial=__fmaf_rn(linear[p*9+c*3+j],points[3*i+j],spatial);
    total=__fmaf_rn(gradients[3*i+c],spatial,total);}
  out0[i*P+p]=total;}
