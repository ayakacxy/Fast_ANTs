"""Recursive image and discrete displacement-field Gaussian kernels."""
import numpy as np
from fast_ants._kernels import load_kernel
from fast_ants.backends.cuda.runtime import cp
from fast_ants.backends.cuda.types import CUDAImage


def recursive(ctx,lines,coefficients):
    coeff=np.asarray(coefficients,np.float32);count,length=lines.shape
    outputs=ctx.call('recursive', load_kernel(__package__, 'recursive.cuh'),
      {'data':lines,'coeff':ctx.geometry(coeff),'meta':ctx.meta(length)},[lines.shape]*3,count)
    return outputs[0]


def convolve(ctx,lines,kernel):
    count,length=lines.shape
    return ctx.call('convolve', load_kernel(__package__, 'convolve.cuh'),
      {'data':lines,'coeff':ctx.geometry(kernel),'meta':ctx.meta(length,len(kernel))},[lines.shape],lines.size)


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
    mix_mode=(1 if exact_one else 2) if use_mix else 0

    if dimension==0 and len(kernel)<=65 and len(kernel)%2==1:
        tile_x=64;tile_y=4
        hx=tile_x+2*half
        gx=(nx+tile_x-1)//tile_x;gy=(ny+tile_y-1)//tile_y;gz=nz
        inputs['meta']=ctx.meta(nx,ny,nz,len(kernel),half)
        source=(f'constexpr int TX=64,TY=4,HX={hx},HALF={half};\n'
                f'#define MIX_MODE {mix_mode}\n'
                + load_kernel(__package__, 'convolve_field_x_tile.cuh'))
        name='convolve_field_x_tile'
        if use_mix:name+='_one' if exact_one else '_mix'
        return ctx.call(name,source,inputs,[values.shape],values.size,grid=(gx,gy,gz),block=(tile_x,tile_y,1))

    if dimension==1 and len(kernel)<=65 and len(kernel)%2==1:
        tile_x=32;tile_y=16
        hy=tile_y+2*half
        gx=(nx+tile_x-1)//tile_x;gy=(ny+tile_y-1)//tile_y;gz=nz
        inputs['meta']=ctx.meta(nx,ny,nz,len(kernel),half)
        source=(f'constexpr int TX=32,TY=16,HY={hy},HALF={half},K={len(kernel)};\n'
                f'#define MIX_MODE {mix_mode}\n'
                + load_kernel(__package__, 'convolve_field_y_tile.cuh'))
        name='convolve_field_y_tile'
        if use_mix:name+='_one' if exact_one else '_mix'
        return ctx.call(name,source,inputs,[values.shape],values.size,grid=(gx,gy,gz),block=(tile_x,tile_y,1))

    bx=min(nx,32);by=min(ny,4);bz=min(nz,2)
    gx=(nx+bx-1)//bx;gy=(ny+by-1)//by;gz_c=(nz+bz-1)//bz
    stride=(1,nx,nx*ny)[dimension]
    inputs['meta']=ctx.meta(nx,ny,nz,length,len(kernel),stride,gz_c)
    pos_expr=('px','py','pz')[dimension]
    source=(f'#define MIX_MODE {mix_mode}\n'
            + load_kernel(__package__, 'convolve_field_axis3d.cuh').replace('__POS_EXPR__', pos_expr))
    name='convolve_field_axis3d_d'+str(dimension)
    if use_mix:name+='_one' if exact_one else '_mix'
    return ctx.call(name,source,inputs,[values.shape],values.size,grid=(gx,gy,gz_c*3),block=(bx,by,bz))


def mix_boundary(ctx,smoothed,original,weight):
    _,nz,ny,nx=original.shape
    return ctx.call('mix_boundary', load_kernel(__package__, 'mix_boundary.cuh'),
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
