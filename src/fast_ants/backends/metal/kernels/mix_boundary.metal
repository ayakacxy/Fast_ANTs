uint i=thread_position_in_grid.x;int3 n=int3(meta[0],meta[1],meta[2]);
int3 p=xyz(i%(meta[0]*meta[1]*meta[2]),n);
out0[i]=edge(p,n)?0.0f:smoothed[i]*weight[0]+original[i]*(1.0f-weight[0]);
