uint3 p3=thread_position_in_grid;
int3 n=int3(meta[0],meta[1],meta[2]);
if(int(p3.x)>=n.x||int(p3.y)>=n.y||int(p3.z)>=n.z)return;
uint i=idx(int(p3.x),int(p3.y),int(p3.z),n);float3 p=float3(p3);
uint count=meta[0]*meta[1]*meta[2];
for(int c=0;c<3;c++){
  float3 d=float3(shift[c],shift[3+c],shift[6+c]), a=p+d,b=p-d;
  out0[c*count+i]=inside(a,n)&&inside(b,n)?(sample1(data,a,n,data[i])-sample1(data,b,n,data[i]))/spacing[c]:0.0f;
}
