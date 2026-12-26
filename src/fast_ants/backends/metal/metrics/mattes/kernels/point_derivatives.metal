uint i=thread_position_in_grid.x,P=meta[0];
for(uint p=0;p<P;p++){float total=0;
  for(int c=0;c<3;c++){float spatial=translation[p*3+c];
    for(int j=0;j<3;j++)spatial=metal::fma(linear[p*9+c*3+j],points[i*3+j],spatial);total=metal::fma(gradients[3*i+c],spatial,total);}
  out0[i*P+p]=total;}
