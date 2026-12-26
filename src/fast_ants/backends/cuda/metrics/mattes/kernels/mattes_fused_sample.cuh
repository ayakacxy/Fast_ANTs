const int* integer=reinterpret_cast<const int*>(control);
const int* bo=reinterpret_cast<const int*>(control+9);
const float* residual=reinterpret_cast<const float*>(control+12);
const float* offset=reinterpret_cast<const float*>(control+21);
int base[3];float local[3];bool safe=true;
for(int j=0;j<3;j++){
  float q=points[3*i+j]-fixed[j];
  if(!isfinite(q)||fabsf(q)>1073741824.0f)safe=false;}
for(int c=0;c<3;c++){
  long long anchor=bo[c];float value=offset[c];
  if(safe)for(int j=0;j<3;j++){
    float q=points[3*i+j]-fixed[j];int whole=int(floorf(q));float fraction=q-float(whole);
    anchor+=static_cast<long long>(integer[3*c+j])*whole;
    value=__fmaf_rn(residual[3*c+j],float(whole),value);
    value=__fmaf_rn(float(integer[3*c+j])+residual[3*c+j],fraction,value);}
  base[c]=safe?(anchor < -2147483647LL ? -2147483647 : (anchor > 2147483647LL ? 2147483647 : int(anchor))):1073741824;
  local[c]=safe?value:0.0f;}
int3 n=make_int3(meta[0],meta[1],meta[2]);
int3 b=make_int3(base[0],base[1],base[2]);
float3 p=make_float3(local[0],local[1],local[2]);
bool valid=local_inside(b,p,n);float value=valid?local_at(data,b,p,n):0.0f;
float term=value/fixed[32]-fixed[33];int bin=min(max(int(term),2),int(meta[3])-3);
out0[i]=value;out1[i]=valid;out2[i]=bin;out3[i]=term-float(bin);
if(derivative){
  float anchor=valid?value:local_at(data,b,p,n);
  for(int c=0;c<3;c++){
    float3 a=make_float3(p.x+fixed[3+c],p.y+fixed[6+c],p.z+fixed[9+c]);
    float3 m=make_float3(p.x-fixed[3+c],p.y-fixed[6+c],p.z-fixed[9+c]);
    out4[3*i+c]=(local_inside(b,a,n)&&local_inside(b,m,n))?
      (local_at(data,b,a,n,anchor)-local_at(data,b,m,n,anchor))/fixed[12+c]:0.0f;}}
