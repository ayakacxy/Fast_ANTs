unsigned int N=meta[0];
float2 total=make_float2(0.0f,0.0f); float maximum=0.0f;
for(unsigned int j=0;j<N;j++){
  float v0=residual[j]/spacing[0], v1=residual[N+j]/spacing[1], v2=residual[2u*N+j]/spacing[2];
  float v=sqrtf(v0*v0+v1*v1+v2*v2);
  total=(isfinite(v)&&isfinite(total.x))?compensated(total,v):make_float2(total.x+v,0.0f);
  maximum=(!isfinite(v)||!isfinite(maximum))?(maximum+v):fmaxf(maximum,v);
}
out0[0]=total.x/float(N); out0[1]=maximum;
