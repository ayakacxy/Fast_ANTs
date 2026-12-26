unsigned int gid=i,t=threadIdx.x;
unsigned int group=gid/256u,gx=meta[4],gy=meta[5];
int3 origin=make_int3((group%gx)*16u,((group/gx)%gy)*4u,(group/(gx*gy))*4u);
int3 n=make_int3(meta[0],meta[1],meta[2]);int r=int(meta[3]);
__shared__ float fixed_tile[$HS];
__shared__ float moving_tile[$HS];
__shared__ unsigned int valid_tile[$HS];
for(unsigned int h=t;h<$HS;h+=256u){
  int3 hp=make_int3(h%$HX,(h/$HX)%$HY,h/($HX*$HY));
  int3 q=make_int3(origin.x+hp.x-r,origin.y+hp.y-r,origin.z+hp.z-r);
  unsigned int take=0;float f=0.0f,m=0.0f;
  if(q.x>=0&&q.y>=0&&q.z>=0&&q.x<n.x&&q.y<n.y&&q.z<n.z){
    unsigned int j=idx(q.x,q.y,q.z,n);take=static_cast<unsigned int>(valid[j]);
    if(take){f=fixed[j];m=moving[j];}
  }
  fixed_tile[h]=f;moving_tile[h]=m;valid_tile[h]=take;
}
__syncthreads();
// Even lanes outside the image participate in the halo/barrier above.
int3 local=make_int3(t%16u,(t/16u)%4u,t/64u);
int3 p=make_int3(origin.x+local.x,origin.y+local.y,origin.z+local.z);
if(p.x>=n.x||p.y>=n.y||p.z>=n.z)return;
i=idx(p.x,p.y,p.z,n);unsigned int N=meta[0]*meta[1]*meta[2];
for(int c=0;c<3;c++){out0[c*N+i]=0.0f;out1[c*N+i]=0.0f;}
out2[i]=0.0f;
int3 center=make_int3(local.x+r,local.y+r,local.z+r);
unsigned int ci=(center.z*$HY+center.y)*$HX+center.x;
if(!valid_tile[ci])return;
float f0=fixed_tile[ci],m0=moving_tile[ci];
float2 sf=make_float2(0.0f,0.0f),sm=make_float2(0.0f,0.0f);unsigned int count=0;
for(int z=center.z-r;z<=center.z+r;z++)
  for(int y=center.y-r;y<=center.y+r;y++)
    for(int x=center.x-r;x<=center.x+r;x++){
      unsigned int j=(z*$HY+y)*$HX+x;
      if(valid_tile[j]){
        sf=compensated(sf,fixed_tile[j]-f0);
        sm=compensated(sm,moving_tile[j]-m0);count++;
      }
    }
float af=sf.x/float(count),am=sm.x/float(count);
float2 ff=make_float2(0.0f,0.0f),mm=make_float2(0.0f,0.0f),fm=make_float2(0.0f,0.0f);
for(int z=center.z-r;z<=center.z+r;z++)
  for(int y=center.y-r;y<=center.y+r;y++)
    for(int x=center.x-r;x<=center.x+r;x++){
      unsigned int j=(z*$HY+y)*$HX+x;
      if(valid_tile[j]){
        float f=(fixed_tile[j]-f0)-af,m=(moving_tile[j]-m0)-am;
        ff=compensated(ff,f*f);mm=compensated(mm,m*m);fm=compensated(fm,f*m);
      }
    }
float product=ff.x*mm.x,eps=cc_epsilon;
float value=fabsf(product)>eps?fm.x*fm.x/product:1.0f;
if(ff.x>eps&&mm.x>eps){
  float forward_weight=2.0f*fm.x/product*(-af+fm.x/mm.x*am);
  float reverse_weight=2.0f*fm.x/product*(-am+fm.x/ff.x*af);
  for(int c=0;c<3;c++){
    out0[c*N+i]=forward_weight*moving_grad[c*N+i];
    out1[c*N+i]=reverse_weight*fixed_grad[c*N+i];
  }
}
out2[i]=-value;
