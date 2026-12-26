uint i=thread_position_in_grid.x;
float term=values[i]/params[0]-params[1];
int index=metal::clamp(int(term),2,int(meta[0])-3);
out0[i]=index;out1[i]=term-float(index);
