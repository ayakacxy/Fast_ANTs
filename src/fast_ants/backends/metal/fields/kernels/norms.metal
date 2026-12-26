uint i=thread_position_in_grid.x,N=meta[0];float sum=0;
for(int c=0;c<3;c++){float v=field[c*N+i]/spacing[c];sum+=v*v;}out0[i]=metal::sqrt(sum);
