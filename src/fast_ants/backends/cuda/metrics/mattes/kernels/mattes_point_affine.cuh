for(int c=0;c<3;c++){
  float value=offset[c];for(int j=0;j<3;j++)value+=linear[c*3+j]*(points[3*i+j]-center[j]);
  out0[3*i+c]=value;}
