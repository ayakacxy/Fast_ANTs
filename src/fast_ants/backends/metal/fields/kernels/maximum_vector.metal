float maximum=0;uint selected=0,N=meta[0];
for(uint i=0;i<N;i++){float squared=0;
  for(int c=0;c<3;c++){float v=field[c*N+i]/spacing[c];squared+=v*v;}
  if(squared>maximum){maximum=squared;selected=i;}}
for(int c=0;c<3;c++)out0[c]=field[c*N+selected];
