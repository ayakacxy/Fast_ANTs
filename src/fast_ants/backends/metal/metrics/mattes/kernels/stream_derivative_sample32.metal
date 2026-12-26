uint i=thread_position_in_grid.x;
int3 b=int3(0);float3 p=float3(0);
bool finite_point=true,bounded_point=true;
for(int j=0;j<3;j++){
  finite_point=finite_point&&metal::isfinite(points[3*i+j]);
  bounded_point=bounded_point&&metal::abs(points[3*i+j])<=1e8f;
}
if(!finite_point){
  out0[i]=as_type<float>(0x7fc00000u);out1[i]=1u;
  for(int c=0;c<3;c++)out2[3*i+c]=0;
  out3[i]=2;out4[i]=0;return;
}
for(int c=0;c<3;c++){
  int base=bo[c];float v=offset[c];
  for(int j=0;j<3;j++){
    float q=points[3*i+j]-center[j];
    int whole=int(metal::floor(q));float fraction=q-float(whole);
    base+=integer[3*c+j]*whole;
    v=metal::fma(residual[3*c+j],float(whole),v);
    v=metal::fma(float(integer[3*c+j])+residual[3*c+j],fraction,v);
  }
  b[c]=base;p[c]=v;
}
int3 n=int3(meta[0],meta[1],meta[2]);
bool valid=local_inside(b,p,n);float value=0;
for(int c=0;c<3;c++)out2[3*i+c]=0;
out3[i]=2;out4[i]=0;
if(valid)value=local_at(data,b,p,n);
uint state=(valid?1u:0u)|(bounded_point?2u:0u);
out0[i]=value;out1[i]=state;
// Out-of-range samples do not contribute to either PDF. Their image
// gradients need not be evaluated, just as in the streaming CPU path.
if(!valid||!metal::isfinite(value)||value<ranges[0]||value>ranges[1])return;
bool finite_gradient=true,zero_gradient=true;
for(int c=0;c<3;c++){
  float3 d=float3(shift[c],shift[3+c],shift[6+c]);
  float3 positive=p+d,negative=p-d;
  float component=0;
  if(local_inside(b,positive,n)&&local_inside(b,negative,n))
    component=(local_at(data,b,positive,n,value)-
                 local_at(data,b,negative,n,value))/spacing[c];
  out2[3*i+c]=component;
  finite_gradient=finite_gradient&&metal::isfinite(component);
  zero_gradient=zero_gradient&&component==0;
}
if(!finite_gradient){out0[i]=as_type<float>(0x7fc00000u);return;}
if(zero_gradient)state|=4u;
out1[i]=state;
// Preserve the already-rounded pixel and explicit float1 division.
float term=value/params[0]-params[1];
int index=metal::clamp(int(term),2,int(meta[3])-3);
out3[i]=index;out4[i]=term-float(index);
