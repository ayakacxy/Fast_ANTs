unsigned int N=meta[0]*meta[1]*meta[2];
int3 n=make_int3(meta[0],meta[1],meta[2]),p=xyz(i,n);
float maximum=controls[2*meta[4]+1],eps=params[0];
float factor=norms[i]>eps*maximum?eps*maximum/norms[i]:1.0f;
for(int c=0;c<3;c++){float v=current[c*N+i]-residual[c*N+i]*factor*eps;
  out0[c*N+i]=meta[3]&&edge(p,n)?0.0f:v;}
