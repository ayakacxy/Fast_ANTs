int3 n=make_int3(meta[0],meta[1],meta[2]);
int3 b=make_int3(bases[3*i],bases[3*i+1],bases[3*i+2]);
float3 p=make_float3(offsets[3*i],offsets[3*i+1],offsets[3*i+2]);
bool valid=local_inside(b,p,n);float value=0;
if(valid){
  if(meta[3]){
    int x=min(max(b.x+int(floorf(p.x+0.5f)),0),n.x-1);
    int y=min(max(b.y+int(floorf(p.y+0.5f)),0),n.y-1);
    int z=min(max(b.z+int(floorf(p.z+0.5f)),0),n.z-1);
    value=data[idx(x,y,z,n)];
  }else value=local_at(data,b,p,n);}
out0[i]=value;out1[i]=valid;
