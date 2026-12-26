uint i=thread_position_in_grid.x;int3 n=int3(meta[0],meta[1],meta[2]);
int3 b=int3(bases[3*i],bases[3*i+1],bases[3*i+2]);float3 p=float3(offsets[3*i],offsets[3*i+1],offsets[3*i+2]);
float anchor=local_at(data,b,p,n);
for(int c=0;c<3;c++){float3 d=float3(shift[c],shift[3+c],shift[6+c]);float3 a=p+d,m=p-d;
  out0[3*i+c]=local_inside(b,a,n)&&local_inside(b,m,n)?(local_at(data,b,a,n,anchor)-local_at(data,b,m,n,anchor))/spacing[c]:0.0f;}
