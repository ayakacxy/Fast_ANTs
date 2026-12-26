int3 n=make_int3(meta[0],meta[1],meta[2]),p=xyz(i,n);int r=int(meta[3]);unsigned int N=meta[0]*meta[1]*meta[2];
for(int c=0;c<3;c++){out0[c*N+i]=0.0f;out1[c*N+i]=0.0f;}out2[i]=0;
if(!valid[i])return;
float f0=fixed[i],m0=moving[i];float2 sf=make_float2(0.0f,0.0f),sm=make_float2(0.0f,0.0f);unsigned int count=0;
for(int z=max(0,p.z-r);z<min(n.z,p.z+r+1);z++)
 for(int y=max(0,p.y-r);y<min(n.y,p.y+r+1);y++)
  for(int x=max(0,p.x-r);x<min(n.x,p.x+r+1);x++){
   unsigned int j=idx(x,y,z,n);if(valid[j]){sf=compensated(sf,fixed[j]-f0);sm=compensated(sm,moving[j]-m0);count++;}}
float af=sf.x/float(count),am=sm.x/float(count);
float2 ff=make_float2(0.0f,0.0f),mm=make_float2(0.0f,0.0f),fm=make_float2(0.0f,0.0f);
for(int z=max(0,p.z-r);z<min(n.z,p.z+r+1);z++)
 for(int y=max(0,p.y-r);y<min(n.y,p.y+r+1);y++)
  for(int x=max(0,p.x-r);x<min(n.x,p.x+r+1);x++){
   unsigned int j=idx(x,y,z,n);if(valid[j]){float f=(fixed[j]-f0)-af,m=(moving[j]-m0)-am;
    ff=compensated(ff,f*f);mm=compensated(mm,m*m);fm=compensated(fm,f*m);}}
float product=ff.x*mm.x,eps=cc_epsilon;
float value=fabsf(product)>eps?fm.x*fm.x/product:1.0f;
if(ff.x>eps&&mm.x>eps){
  float forward_weight=2.0f*fm.x/product*(-af+fm.x/mm.x*am);
  float reverse_weight=2.0f*fm.x/product*(-am+fm.x/ff.x*af);
  for(int c=0;c<3;c++){
    out0[c*N+i]=forward_weight*moving_grad[c*N+i];
    out1[c*N+i]=reverse_weight*fixed_grad[c*N+i];}}
out2[i]=-value;
