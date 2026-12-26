uint i=thread_position_in_grid.x;
for(int k=0;k<4;k++){float argument=float(k-1)-fractions[i];out0[i*meta[0]+k]=cubic(argument);
  if(meta[0]==8)out0[i*8+k+4]=cubic_derivative(argument);}
