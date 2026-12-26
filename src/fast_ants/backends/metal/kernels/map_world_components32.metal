uint i=thread_position_in_grid.x;
float3 p=float3(points[3*i],points[3*i+1],points[3*i+2]);
for(uint k=0;k<meta[0];k++){
  float3 q;
  for(uint c=0;c<3;c++){
    float sum=0.0f;
    for(uint j=0;j<3;j++)sum=metal::fma(matrices[k*12+c*4+j],p[j],sum);
    q[c]=sum+matrices[k*12+c*4+3];
  }
  p=q;
}
for(uint c=0;c<3;c++)out0[3*i+c]=p[c];
