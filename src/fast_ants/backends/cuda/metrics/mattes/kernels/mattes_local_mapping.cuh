for(int j=0;j<3;j++){
  float q=points[3*i+j]-center[j];
  if(!isfinite(q)||fabsf(q)>1073741824.0f){
    for(int c=0;c<3;c++){out0[3*i+c]=1073741824;out1[3*i+c]=0;}return;}}
for(int c=0;c<3;c++){
  long long base=bo[c];float value=offset[c];
  for(int j=0;j<3;j++){
    float q=points[3*i+j]-center[j];int whole=int(floorf(q));float fraction=q-float(whole);
    base+=static_cast<long long>(integer[3*c+j])*whole;
    value=__fmaf_rn(residual[3*c+j],float(whole),value);
    value=__fmaf_rn(float(integer[3*c+j])+residual[3*c+j],fraction,value);}
  out0[3*i+c]=base < -2147483647LL ? -2147483647 : (base > 2147483647LL ? 2147483647 : int(base));
  out1[3*i+c]=value;}
