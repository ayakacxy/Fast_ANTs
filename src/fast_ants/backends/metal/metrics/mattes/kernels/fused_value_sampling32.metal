uint i=thread_position_in_grid.x;
int3 b=int3(0);float3 p=float3(0);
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
if(valid)value=local_at(data,b,p,n);
// value is an ordinary FP32 pixel, as in the separate sample output.
float term=value/params[0]-params[1];
int index=metal::clamp(int(term),2,int(meta[3])-3);
out0[i]=value;out1[i]=valid;out2[i]=index;out3[i]=term-float(index);
