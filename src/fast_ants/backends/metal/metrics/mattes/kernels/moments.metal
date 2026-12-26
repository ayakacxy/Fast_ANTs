float2 sums[4];for(int c=0;c<4;c++)sums[c]=float2(0);
int3 n=int3(meta[0],meta[1],meta[2]);uint N=meta[0]*meta[1]*meta[2];
for(uint i=0;i<N;i++){int3 p=xyz(i,n);float v=data[i];sums[0]=compensated(sums[0],v);
  for(int c=0;c<3;c++)sums[c+1]=compensated(sums[c+1],v*(float(p[c])-float(n[c]-1)*0.5f));}
for(int c=0;c<4;c++)out0[c]=sums[c].x;
