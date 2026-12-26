float2 sums[4];for(int c=0;c<4;c++)sums[c]=float2(totals[c],corrections[c]);
int3 n=int3(meta[0],meta[1],meta[2]);
for(uint i=meta[3];i<meta[4];i++){int3 p=xyz(i,n);float v=data[i];sums[0]=compensated(sums[0],v);
  for(int c=0;c<3;c++)sums[c+1]=compensated(sums[c+1],v*(float(p[c])-float(n[c]-1)*0.5f));}
for(int c=0;c<4;c++){out0[c]=sums[c].x;out1[c]=sums[c].y;}
