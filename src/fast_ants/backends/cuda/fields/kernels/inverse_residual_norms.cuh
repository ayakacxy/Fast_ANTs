int3 n=make_int3(meta[0],meta[1],meta[2]),p=xyz(i,n);unsigned int N=meta[0]*meta[1]*meta[2];
float u0=current[i],u1=current[N+i],u2=current[2*N+i];
float dx=inverse[0]*u0+inverse[1]*u1+inverse[2]*u2;
float dy=inverse[3]*u0+inverse[4]*u1+inverse[5]*u2;
float dz=inverse[6]*u0+inverse[7]*u1+inverse[8]*u2;
LocalAxis x=local_axis(p.x,dx,n.x),y=local_axis(p.y,dy,n.y),z=local_axis(p.z,dz,n.z);
bool valid=x.valid&&y.valid&&z.valid;float squared=0.0f;
for(int c=0;c<3;c++){
  float value=current[c*N+i];
  if(valid){
    const float* data=outer+c*N;
    float a=data[idx(x.lo,y.lo,z.lo,n)]+(data[idx(x.hi,y.lo,z.lo,n)]-data[idx(x.lo,y.lo,z.lo,n)])*x.fraction;
    float b=data[idx(x.lo,y.hi,z.lo,n)]+(data[idx(x.hi,y.hi,z.lo,n)]-data[idx(x.lo,y.hi,z.lo,n)])*x.fraction;
    float low=data[idx(x.lo,y.lo,z.hi,n)]+(data[idx(x.hi,y.lo,z.hi,n)]-data[idx(x.lo,y.lo,z.hi,n)])*x.fraction;
    float high=data[idx(x.lo,y.hi,z.hi,n)]+(data[idx(x.hi,y.hi,z.hi,n)]-data[idx(x.lo,y.hi,z.hi,n)])*x.fraction;
    float lo=a+(b-a)*y.fraction,hi=low+(high-low)*y.fraction;
    value+=lo+(hi-lo)*z.fraction;
  }
  out0[c*N+i]=value;float v=value/spacing[c];squared+=v*v;
}
out1[i]=sqrtf(squared);
