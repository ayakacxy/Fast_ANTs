int nx=int(meta[0]),ny=int(meta[1]),nz=int(meta[2]);
int tx=int(threadIdx.x),ty=int(threadIdx.y);
int px=int(blockIdx.x)*TX+tx,oy=int(blockIdx.y)*TY,py=oy+ty,pz=int(blockIdx.z);
unsigned int N=static_cast<unsigned int>(nx)*ny*nz;
__shared__ float tile[HY][TX];
__shared__ float sh_coeff[K];
unsigned int tid=ty*TX+tx;
if(tid<K)sh_coeff[tid]=coeff[tid];
bool valid_col=(px<nx&&pz<nz);
unsigned int z_base=valid_col?static_cast<unsigned int>(pz)*ny*nx+static_cast<unsigned int>(px):0u;
for(int c=0;c<3;c++){
  unsigned int c_base=static_cast<unsigned int>(c)*N+z_base;
  if(valid_col){
    for(int hy_i=ty;hy_i<HY;hy_i+=TY){
      int sy=min(max(oy+hy_i-HALF,0),ny-1);
      tile[hy_i][tx]=data[c_base+static_cast<unsigned int>(sy)*nx];
    }
  }
  __syncthreads();
  if(valid_col&&py<ny){
    float2 total=make_float2(0.0f,0.0f);
    for(int k=0;k<K;k++){
      int ry=oy+ty+k-HALF;
      int clamped=min(max(ry,0),ny-1)-oy+HALF;
      total=compensated(total,sh_coeff[k]*tile[clamped][tx]);
    }
    unsigned int offset=c_base+static_cast<unsigned int>(py)*nx;
#if MIX_MODE == 2
    out0[offset]=(px==0||py==0||pz==0||px==nx-1||py==ny-1||pz==nz-1)?0.0f:total.x*weight[0]+original[offset]*(1.0f-weight[0]);
#elif MIX_MODE == 1
    out0[offset]=(px==0||py==0||pz==0||px==nx-1||py==ny-1||pz==nz-1)?0.0f:total.x;
#else
    out0[offset]=total.x;
#endif
  }
  __syncthreads();
}
