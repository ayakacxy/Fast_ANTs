uint i=thread_position_in_grid.x;int3 n=int3(meta[0],meta[1],meta[2]);
int3 b=int3(bases[3*i],bases[3*i+1],bases[3*i+2]);float3 p=float3(offsets[3*i],offsets[3*i+1],offsets[3*i+2]);
int k=metal::clamp(int((values[i]-params[0])*params[1]),0,int(meta[3])-5);float fraction=0;
for(int attempt=0;attempt<3;attempt++){
  fraction=(local_at(data,b,p,n,anchors[k])-biases[k])*params[1];
  if(fraction<0&&k>0){k--;continue;}if(fraction>=1&&k<int(meta[3])-5){k++;continue;}break;}
out0[i]=k+2;out1[i]=fraction;
