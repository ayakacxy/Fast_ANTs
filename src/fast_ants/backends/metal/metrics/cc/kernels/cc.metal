uint i=thread_position_in_grid.x;
int3 n=int3(meta[0],meta[1],meta[2]),p=xyz(i,n);int r=int(meta[3]);uint N=meta[0]*meta[1]*meta[2];
for(int c=0;c<3;c++)out0[c*N+i]=0.0f;out1[i]=0;
if(!valid[i])return;
float f0=fixed[i],m0=moving[i];float2 sf=float2(0),sm=float2(0);uint count=0;
for(int z=metal::max(0,p.z-r);z<metal::min(n.z,p.z+r+1);z++)
 for(int y=metal::max(0,p.y-r);y<metal::min(n.y,p.y+r+1);y++)
  for(int x=metal::max(0,p.x-r);x<metal::min(n.x,p.x+r+1);x++){
   uint j=idx(x,y,z,n);if(valid[j]){sf=compensated(sf,fixed[j]-f0);sm=compensated(sm,moving[j]-m0);count++;}}
float af=sf.x/float(count),am=sm.x/float(count);
float2 ff=float2(0),mm=float2(0),fm=float2(0);
for(int z=metal::max(0,p.z-r);z<metal::min(n.z,p.z+r+1);z++)
 for(int y=metal::max(0,p.y-r);y<metal::min(n.y,p.y+r+1);y++)
  for(int x=metal::max(0,p.x-r);x<metal::min(n.x,p.x+r+1);x++){
   uint j=idx(x,y,z,n);if(valid[j]){float f=(fixed[j]-f0)-af,m=(moving[j]-m0)-am;
    ff=compensated(ff,f*f);mm=compensated(mm,m*m);fm=compensated(fm,f*m);}}
float product=ff.x*mm.x,eps=cc_epsilon;
float value=metal::abs(product)>eps?fm.x*fm.x/product:1.0f;
if(ff.x>eps&&mm.x>eps){float weight=2.0f*fm.x/product*(-af+fm.x/mm.x*am);
  for(int c=0;c<3;c++)out0[c*N+i]=weight*grad[c*N+i];}
out1[i]=-value;
