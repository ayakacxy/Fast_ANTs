float p[3]={points[3*i],points[3*i+1],points[3*i+2]};
for(unsigned int k=0;k<meta[0];k++){
  float q[3];for(int c=0;c<3;c++){
    float sum=0;for(int j=0;j<3;j++)sum=__fmaf_rn(matrices[k*12+c*4+j],p[j],sum);
    q[c]=sum+matrices[k*12+c*4+3];}
  for(int c=0;c<3;c++)p[c]=q[c];}
for(int c=0;c<3;c++)out0[3*i+c]=p[c];
