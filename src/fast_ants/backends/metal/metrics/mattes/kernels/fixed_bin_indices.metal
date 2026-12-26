uint i=thread_position_in_grid.x;
out0[i]=metal::clamp(int(values[i]/params[0]-params[1]),2,int(meta[0])-3);
