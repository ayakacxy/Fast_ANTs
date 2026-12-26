uint i=thread_position_in_grid.x,N=meta[0]*meta[1]*meta[2];
int3 n=int3(meta[0],meta[1],meta[2]),p=xyz(i,n);int r=int(meta[3]);
// Invalid centers still summarize valid neighbors for the next axes.
float f0=fixed[i],m0=moving[i];
float2 sf=float2(0),sm=float2(0);uint count=0;
for(int x=metal::max(0,p.x-r);x<metal::min(n.x,p.x+r+1);x++){
  uint j=idx(x,p.y,p.z,n);
  if(valid[j]){
    sf=compensated(sf,fixed[j]-f0);
    sm=compensated(sm,moving[j]-m0);count++;
  }
}
float af=count?sf.x/float(count):0.0f,am=count?sm.x/float(count):0.0f;
float2 ff=float2(0),mm=float2(0),fm=float2(0);
for(int x=metal::max(0,p.x-r);x<metal::min(n.x,p.x+r+1);x++){
  uint j=idx(x,p.y,p.z,n);
  if(valid[j]){
    float f=(fixed[j]-f0)-af,m=(moving[j]-m0)-am;
    ff=compensated(ff,f*f);mm=compensated(mm,m*m);fm=compensated(fm,f*m);
  }
}
out0[i]=af;out0[N+i]=am;
out0[2u*N+i]=ff.x;out0[3u*N+i]=mm.x;out0[4u*N+i]=fm.x;
out1[i]=count;
