"""Recursive image and discrete displacement-field Gaussian kernels."""
import numpy as np
from fast_ants.backends.cuda.runtime import cp
from fast_ants.backends.cuda.types import CUDAImage


def recursive(ctx,lines,coefficients):
    coeff=np.asarray(coefficients,np.float32);count,length=lines.shape
    outputs=ctx.call('recursive', '''unsigned int line=i;int L=int(meta[0]);unsigned int base=line*L;
      float anchor=data[base];
      for(int i=0;i<L;i++){float2 feed=make_float2(0.0f,0.0f),back=make_float2(0.0f,0.0f);
        for(int j=0;j<4;j++){
          feed=compensated(feed,coeff[j]*(data[base+max(0,i-j)]-anchor));
          float v=i-j-1>=0?coeff[4+j]*out1[base+i-j-1]:coeff[12+j]*(data[base]-anchor);
          back=compensated(back,v);}
        out1[base+i]=feed.x-back.x;}
      for(int i=L-1;i>=0;i--){float2 feed=make_float2(0.0f,0.0f),back=make_float2(0.0f,0.0f);
        for(int j=0;j<4;j++){
          feed=compensated(feed,coeff[8+j]*(data[base+min(L-1,i+j+1)]-anchor));
          float v=i+j+1<L?coeff[4+j]*out2[base+i+j+1]:coeff[16+j]*(data[base+L-1]-anchor);
          back=compensated(back,v);}
        out2[base+i]=feed.x-back.x;}
      for(int i=0;i<L;i++)out0[base+i]=out1[base+i]+out2[base+i]+anchor;''',
      {'data':lines,'coeff':ctx.geometry(coeff),'meta':ctx.meta(length)},[lines.shape]*3,count)
    return outputs[0]


def convolve(ctx,lines,kernel):
    count,length=lines.shape
    return ctx.call('convolve', '''int L=int(meta[0]),K=int(meta[1]);
       unsigned int base=(i/L)*L;int p=i%L;float2 total=make_float2(0.0f,0.0f);
       for(int k=0;k<K;k++) total=compensated(total,coeff[k]*data[base+min(max(p+k-K/2,0),L-1)]);
       out0[i]=total.x;''',{'data':lines,'coeff':ctx.geometry(kernel),'meta':ctx.meta(length,len(kernel))},[lines.shape],lines.size)


def convolve_field(ctx,values,kernel,dimension,original=None,weight=None):
    """Convolve native (component,z,y,x) storage without axis-copy buffers.

    3D grid launch removes index divisions. X-axis convolution stages tiles in
    shared memory when the kernel radius fits cleanly; y/z axes stream
    coalesced along x. On the last axis with weight == 1.0, reading original
    is skipped completely.
    """
    _,nz,ny,nx=values.shape
    length=(nx,ny,nz)[dimension]
    half=len(kernel)//2
    use_mix=original is not None
    exact_one=use_mix and float(weight)==1.0
    inputs={'data':values,'coeff':ctx.geometry(kernel)}
    if use_mix and not exact_one:
        inputs.update(original=original,weight=ctx.geometry([weight]))
    if use_mix:
        finish=('out0[offset]=(px==0||py==0||pz==0||px==nx-1||py==ny-1||pz==nz-1)?0.0f:total.x;'
                if exact_one else
                'out0[offset]=(px==0||py==0||pz==0||px==nx-1||py==ny-1||pz==nz-1)?0.0f:total.x*weight[0]+original[offset]*(1.0f-weight[0]);')
    else:
        finish='out0[offset]=total.x;'

    if dimension==0 and len(kernel)<=65 and len(kernel)%2==1:
        tile_x=64;tile_y=4
        hx=tile_x+2*half
        gx=(nx+tile_x-1)//tile_x;gy=(ny+tile_y-1)//tile_y;gz=nz
        inputs['meta']=ctx.meta(nx,ny,nz,len(kernel),half)
        source=('constexpr int TX=64,TY=4,HX='+str(hx)+',HALF='+str(half)+';\n'+'''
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
              '''+finish+'''
            }
            __syncthreads();
          }''')
        name='convolve_field_x_tile'
        if use_mix:name+='_one' if exact_one else '_mix'
        return ctx.call(name,source,inputs,[values.shape],values.size,grid=(gx,gy,gz),block=(tile_x,tile_y,1))

    if dimension==1 and len(kernel)<=65 and len(kernel)%2==1:
        tile_x=32;tile_y=16
        hy=tile_y+2*half
        gx=(nx+tile_x-1)//tile_x;gy=(ny+tile_y-1)//tile_y;gz=nz
        inputs['meta']=ctx.meta(nx,ny,nz,len(kernel),half)
        source=('constexpr int TX=32,TY=16,HY='+str(hy)+',HALF='+str(half)+',K='+str(len(kernel))+';\n'+'''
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
              '''+finish+'''
            }
            __syncthreads();
          }''')
        name='convolve_field_y_tile'
        if use_mix:name+='_one' if exact_one else '_mix'
        return ctx.call(name,source,inputs,[values.shape],values.size,grid=(gx,gy,gz),block=(tile_x,tile_y,1))

    bx=min(nx,32);by=min(ny,4);bz=min(nz,2)
    gx=(nx+bx-1)//bx;gy=(ny+by-1)//by;gz_c=(nz+bz-1)//bz
    stride=(1,nx,nx*ny)[dimension]
    inputs['meta']=ctx.meta(nx,ny,nz,length,len(kernel),stride,gz_c)
    pos_expr=('px','py','pz')[dimension]
    source='''
      int nx=int(meta[0]),ny=int(meta[1]),nz=int(meta[2]);
      int L=int(meta[3]),K=int(meta[4]);unsigned int S=meta[5],GZC=meta[6];
      unsigned int c=blockIdx.z/GZC;
      int pz_blk=int(blockIdx.z-c*GZC);
      int px=int(blockIdx.x*blockDim.x+threadIdx.x);
      int py=int(blockIdx.y*blockDim.y+threadIdx.y);
      int pz=pz_blk*int(blockDim.z)+int(threadIdx.z);
      if(px>=nx||py>=ny||pz>=nz)return;
      int p='''+pos_expr+''';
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
      '''+finish+'''
    '''
    name='convolve_field_axis3d_d'+str(dimension)
    if use_mix:name+='_one' if exact_one else '_mix'
    return ctx.call(name,source,inputs,[values.shape],values.size,grid=(gx,gy,gz_c*3),block=(bx,by,bz))


def mix_boundary(ctx,smoothed,original,weight):
    _,nz,ny,nx=original.shape
    return ctx.call('mix_boundary', '''int3 n=make_int3(meta[0],meta[1],meta[2]);
       int3 p=xyz(i%(meta[0]*meta[1]*meta[2]),n);
       out0[i]=edge(p,n)?0.0f:smoothed[i]*weight[0]+original[i]*(1.0f-weight[0]);''',
       {'smoothed':smoothed,'original':original,'weight':ctx.geometry([weight]),'meta':ctx.meta(nx,ny,nz)},[original.shape],original.size)


def smooth_image(ctx,image,sigma,units='vox',*,method='sections'):
    """Filter image axes on the device in the established z/x/y order."""
    from fast_ants.backends.cpu.fp32.gaussian_sections import coefficients32
    from fast_ants.backends.cuda.gaussian_sections import section_axis32
    from fast_ants.pipeline.gaussian import recursive_gaussian_coefficients
    sigmas=np.full(3,float(sigma)) if np.ndim(sigma)==0 else np.asarray(sigma,np.float64)
    if sigmas.shape!=(3,) or not np.isfinite(sigmas).all() or np.any(sigmas<0):raise ValueError('Invalid Gaussian sigmas')
    if units=='mm':sigmas=sigmas/image.grid.spacing_xyz
    elif units!='vox':raise ValueError('Sigma units must be vox or mm')
    if method not in ('sections','recursive'):raise ValueError('Unknown CUDA Gaussian method')
    values=ctx.require(image.data)
    for dimension in (2,0,1):
        if sigmas[dimension]==0:continue
        axis=2-dimension
        if values.shape[axis]<4:raise ValueError('Gaussian filtering requires four pixels')
        if method=='sections':
            values=section_axis32(ctx,values,coefficients32(float(sigmas[dimension])),axis)
            continue
        with ctx.device,ctx.stream:
            moved=cp.moveaxis(values,axis,-1);shape=moved.shape
            lines=cp.ascontiguousarray(moved).reshape(-1,shape[-1])
        result=recursive(ctx,lines,recursive_gaussian_coefficients(float(sigmas[dimension])))
        with ctx.device,ctx.stream:
            values=cp.ascontiguousarray(cp.moveaxis(result.reshape(shape),-1,axis))
    return CUDAImage(values,image.grid,image.metadata)
