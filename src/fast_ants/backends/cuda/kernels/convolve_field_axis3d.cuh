int nx=int(meta[0]),ny=int(meta[1]),nz=int(meta[2]);
int L=int(meta[3]),K=int(meta[4]);unsigned int S=meta[5],GZC=meta[6];
unsigned int c=blockIdx.z/GZC;
int pz_blk=int(blockIdx.z-c*GZC);
int px=int(blockIdx.x*blockDim.x+threadIdx.x);
int py=int(blockIdx.y*blockDim.y+threadIdx.y);
int pz=pz_blk*int(blockDim.z)+int(threadIdx.z);
if(px>=nx||py>=ny||pz>=nz)return;
int p=__POS_EXPR__;
unsigned int N=static_cast<unsigned int>(nx)*ny*nz;
unsigned int v_idx=(static_cast<unsigned int>(pz)*ny+py)*nx+px;
unsigned int c_base=c*N;
unsigned int row_anchor=c_base+v_idx-static_cast<unsigned int>(p)*S;
float2 total=make_float2(0.0f,0.0f);
for(int k=0;k<K;k++){
  unsigned int j=row_anchor+static_cast<unsigned int>(min(max(p+k-K/2,0),L-1))*S;
  total=compensated(total,coeff[k]*data[j]);
}
unsigned int offset=c_base+v_idx;
#if MIX_MODE == 2
out0[offset]=(px==0||py==0||pz==0||px==nx-1||py==ny-1||pz==nz-1)?0.0f:total.x*weight[0]+original[offset]*(1.0f-weight[0]);
#elif MIX_MODE == 1
out0[offset]=(px==0||py==0||pz==0||px==nx-1||py==ny-1||pz==nz-1)?0.0f:total.x;
#else
out0[offset]=total.x;
#endif
