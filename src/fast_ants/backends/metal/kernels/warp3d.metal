uint3 p3=thread_position_in_grid;
int3 n=int3(meta[0],meta[1],meta[2]), src=int3(meta[3],meta[4],meta[5]);
if(int(p3.x)>=n.x||int(p3.y)>=n.y||int(p3.z)>=n.z)return;
uint i=idx(int(p3.x),int(p3.y),int(p3.z),n);
int3 p=int3(p3);float3 q;uint count=meta[0]*meta[1]*meta[2];
for(int c=0;c<3;c++){
  float v=offset[c]+linear[c*3]*float(p.x)+linear[c*3+1]*float(p.y)+linear[c*3+2]*float(p.z);
  for(int j=0;j<3;j++)v+=fl[c*3+j]*field[j*count+i];q[c]=v;
}
float v=0;
if(inside(q,src))v=meta[6]?data[idx(int(metal::floor(q.x+0.5f)),int(metal::floor(q.y+0.5f)),int(metal::floor(q.z+0.5f)),src)]:sample1(data,q,src);
out0[i]=v;
