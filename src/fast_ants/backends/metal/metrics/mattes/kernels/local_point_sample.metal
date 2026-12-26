uint i=thread_position_in_grid.x;int3 n=int3(meta[0],meta[1],meta[2]);
int3 b=int3(bases[3*i],bases[3*i+1],bases[3*i+2]);float3 p=float3(offsets[3*i],offsets[3*i+1],offsets[3*i+2]);
bool valid=local_inside(b,p,n);float v=0;
if(valid){if(meta[3]){int3 q=b+int3(metal::floor(p+0.5f));v=data[idx(q.x,q.y,q.z,n)];}else v=local_at(data,b,p,n);}
out0[i]=v;out1[i]=valid;
