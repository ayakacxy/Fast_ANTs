uint i=thread_position_in_grid.x;
for(int c=0;c<3;c++){float v=offset[c];for(int j=0;j<3;j++)v+=linear[c*3+j]*(points[3*i+j]-center[j]);out0[3*i+c]=v;}
