uint i=thread_position_in_grid.x,N=meta[0]*meta[1]*meta[2];
int3 n=int3(meta[0],meta[1],meta[2]),p=xyz(i,n);int r=int(meta[3]);
for(int c=0;c<3;c++){out0[c*N+i]=0.0f;out1[c*N+i]=0.0f;}
out2[i]=0.0f;if(!valid[i])return;
float f0=fixed[i],m0=moving[i];
float2 af=float2(0),am=float2(0),ff=float2(0),mm=float2(0),fm=float2(0);
uint count=0;
for(int s=metal::max(0,p.z-r);s<metal::min(n.z,p.z+r+1);s++){
  int3 q=p;q.z=s;uint j=idx(q.x,q.y,q.z,n),other_count=counts[j];
  if(!other_count)continue;
  // Move the neighbor's local mean into this center's intensity origin.
  float other_f=(fixed[j]-f0)+stats[j];
  float other_m=(moving[j]-m0)+stats[N+j];
  if(!count){
    af=float2(other_f,0.0f);am=float2(other_m,0.0f);
    ff=float2(stats[2u*N+j],0.0f);mm=float2(stats[3u*N+j],0.0f);
    fm=float2(stats[4u*N+j],0.0f);count=other_count;
  }else{
    uint merged_count=count+other_count;
    float ratio=float(other_count)/float(merged_count);
    float weight=float(count)*ratio,df=other_f-af.x,dm=other_m-am.x;
    ff=compensated(ff,stats[2u*N+j]);ff=compensated(ff,df*df*weight);
    mm=compensated(mm,stats[3u*N+j]);mm=compensated(mm,dm*dm*weight);
    fm=compensated(fm,stats[4u*N+j]);fm=compensated(fm,df*dm*weight);
    af=compensated(af,df*ratio);am=compensated(am,dm*ratio);
    count=merged_count;
  }
}
// A valid center contributes to all three passes, so count is nonzero.
float product=ff.x*mm.x,eps=cc_epsilon;
float value=metal::abs(product)>eps?fm.x*fm.x/product:1.0f;
if(ff.x>eps&&mm.x>eps){
  float forward_weight=2.0f*fm.x/product*(-af.x+fm.x/mm.x*am.x);
  float reverse_weight=2.0f*fm.x/product*(-am.x+fm.x/ff.x*af.x);
  for(int c=0;c<3;c++){
    out0[c*N+i]=forward_weight*moving_grad[c*N+i];
    out1[c*N+i]=reverse_weight*fixed_grad[c*N+i];
  }
}
out2[i]=-value;
