uint i=thread_position_in_grid.x; int3 p=xyz(i,int3(meta[0],meta[1],meta[2]));
for(int c=0;c<3;c++) out0[3*i+c]=float(p[c]);
