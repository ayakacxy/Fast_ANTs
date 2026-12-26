int nx=int(meta[0]),ny=int(meta[1]),nz=int(meta[2]),K=int(meta[3]);
int tx=int(threadIdx.x),ty=int(threadIdx.y);
int ox=int(blockIdx.x)*TX,py=int(blockIdx.y)*TY+ty,pz=int(blockIdx.z);
int px=ox+tx;
unsigned int N=static_cast<unsigned int>(nx)*ny*nz;
__shared__ float tile[TY][HX];
bool valid_row=(py<ny&&pz<nz);
unsigned int row_base=valid_row?(static_cast<unsigned int>(pz)*ny+py)*nx:0u;
for(int c=0;c<3;c++){
  unsigned int c_base=static_cast<unsigned int>(c)*N+row_base;
  if(valid_row){
    for(int hx_i=tx;hx_i<HX;hx_i+=TX){
      int sx=min(max(ox+hx_i-HALF,0),nx-1);
      tile[ty][hx_i]=data[c_base+static_cast<unsigned int>(sx)];
    }
  }
  __syncthreads();
  if(valid_row&&px<nx){
    float2 total=make_float2(0.0f,0.0f);
    for(int k=0;k<K;k++){
      int rx=ox+tx+k-HALF;
      int clamped=min(max(rx,0),nx-1)-ox+HALF;
      total=compensated(total,coeff[k]*tile[ty][clamped]);
    }
    unsigned int offset=c_base+static_cast<unsigned int>(px);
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
