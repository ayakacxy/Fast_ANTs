uint i=thread_position_in_grid.x;int3 n=int3(meta[0],meta[1],meta[2]);
int3 src=int3(meta[3],meta[4],meta[5]),p=xyz(i,n);uint N=meta[0]*meta[1]*meta[2],O=meta[3]*meta[4]*meta[5];float3 q;
for(int c=0;c<3;c++){
  float v=offset[c]+linear[c*3]*float(p.x)+linear[c*3+1]*float(p.y)+linear[c*3+2]*float(p.z);
  for(int j=0;j<3;j++)v+=inverse[c*3+j]*inner[j*N+i];q[c]=v;}
bool valid=inside(q,src);
