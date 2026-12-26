uint N=meta[0],selected=indices[0];float maximum=scores[0];
for(uint i=meta[1];i<meta[2];i++){float squared=0;
  for(int c=0;c<3;c++){float v=field[c*N+i]/spacing[c];squared+=v*v;}
  if(squared>maximum){maximum=squared;selected=i;}}
out0[0]=maximum;out1[0]=selected;
