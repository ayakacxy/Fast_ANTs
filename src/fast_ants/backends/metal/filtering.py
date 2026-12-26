"""Recursive image and discrete displacement-field Gaussian kernels."""
import numpy as np

from fast_ants._kernels import load_kernel
from fast_ants.backends.metal.runtime import mx


def recursive(ctx,lines,coefficients):
    coeff=np.asarray(coefficients,np.float32);count,length=lines.shape
    outputs=ctx.call('recursive', load_kernel(__package__, 'recursive.metal'),
      {'data':lines,'coeff':ctx.upload(coeff),'meta':ctx.meta(length)},[lines.shape]*3,count)
    return outputs[0]


def convolve(ctx,lines,kernel):
    count,length=lines.shape
    return ctx.call('convolve', load_kernel(__package__, 'convolve.metal'),
      {'data':lines,'coeff':ctx.upload(kernel),'meta':ctx.meta(length,len(kernel))},[lines.shape],lines.size)


def convolve_field(ctx,values,kernel,dimension,original=None,weight=None,*,return_max_tiles=False,spacing=None):
    """Convolve native (component,z,y,x) storage without axis-copy buffers.

    Adjacent GPU threads write adjacent voxels for every axis. On the last
    axis, the optional original field folds in the existing boundary/mix pass
    and optionally reduces per-tile maximum-norm candidates in the same pass.
    """
    _,nz,ny,nx=values.shape
    N=nx*ny*nz
    K=len(kernel)
    if dimension==0 and nx>=32 and K<=65 and not return_max_tiles:
        gx=(nx+255)//256
        source=load_kernel(__package__, 'convolve_field_x_tiled32.metal')
        return ctx.call('convolve_field_x_tiled32',source,
            {'data':values,'coeff':ctx.upload(kernel),'meta':ctx.meta(nx,K,ny)},
            [values.shape],values.size,grid=(gx*256,ny,3*nz),threadgroup=(256,1,1))

    if dimension in (1,2):
        stride=(1,nx,nx*ny)[dimension]
        length=(nx,ny,nz)[dimension]
        inputs={'data':values,'coeff':ctx.upload(kernel)}
        need_mix=original is not None
        skip_orig=need_mix and float(np.float32(weight))==1.0
        axis_char='y' if dimension==1 else 'z'
        if return_max_tiles and spacing is not None:
            gx,gy,gz=(nx+15)//16,(ny+3)//4,(nz+3)//4
            blocks=gx*gy*gz
            inputs['spacing']=ctx.upload(spacing)
            inputs['meta']=ctx.meta(length,K,stride,nx,ny,nz,gx,gy)
            if need_mix and not skip_orig:
                inputs['original']=original;inputs['weight']=ctx.upload([weight])
                value_expr='is_edge?0.0f:(total.x*weight[0]+original[uint(c)*N+i]*(1.0f-weight[0]))'
                name='convolve_field_axis_mix_max32'
            elif need_mix:
                value_expr='is_edge?0.0f:total.x'
                name='convolve_field_axis_zb_max32'
            else:
                value_expr='total.x'
                name='convolve_field_axis_max32'
            body=(load_kernel(__package__, 'convolve_field_axis_max32.metal')
                  .replace('__AXIS__', axis_char)
                  .replace('__VALUE_EXPR__', value_expr))
            return ctx.call(name,body,inputs,[values.shape,(blocks,),(blocks,)],N,
                [mx.float32,mx.float32,mx.uint32],
                grid=(gx*16,gy*4,gz*4),threadgroup=(16,4,4))

        inputs['meta']=ctx.meta(length,K,stride,nx,ny,nz)
        if need_mix and not skip_orig:
            inputs['original']=original;inputs['weight']=ctx.upload([weight])
            value_expr='is_edge?0.0f:(total.x*weight[0]+original[uint(c)*N+i]*(1.0f-weight[0]))'
            name='convolve_field_axis_mix'
        elif need_mix:
            value_expr='is_edge?0.0f:total.x'
            name='convolve_field_axis_zb'
        else:
            value_expr='total.x'
            name='convolve_field_axis'
        body=(load_kernel(__package__, 'convolve_field_axis_3d.metal')
              .replace('__AXIS__', axis_char)
              .replace('__VALUE_EXPR__', value_expr))
        return ctx.call(name,body,inputs,[values.shape],N,
            grid=(nx,ny,nz),threadgroup=(min(nx,16),min(ny,4),min(nz,4)))

    stride=(1,nx,nx*ny)[dimension]
    length=(nx,ny,nz)[dimension]
    inputs={'data':values,'coeff':ctx.upload(kernel),
            'meta':ctx.meta(length,len(kernel),stride,nx,ny,nz)}
    if original is None:
        out_stmt='out0[i]=total.x;'
        name='convolve_field_axis'
    elif float(np.float32(weight))==1.0:
        out_stmt=('int3 n=int3(meta[3],meta[4],meta[5]);\n'
                  'int3 p3=xyz(i%(meta[3]*meta[4]*meta[5]),n);\n'
                  'out0[i]=edge(p3,n)?0.0f:total.x;')
        name='convolve_field_axis_zb'
    else:
        inputs.update(original=original,weight=ctx.upload([weight]))
        out_stmt=('int3 n=int3(meta[3],meta[4],meta[5]);\n'
                  'int3 p3=xyz(i%(meta[3]*meta[4]*meta[5]),n);\n'
                  'out0[i]=edge(p3,n)?0.0f:total.x*weight[0]+original[i]*(1.0f-weight[0]);')
        name='convolve_field_axis_mix'
    source=load_kernel(__package__, 'convolve_field_axis_1d.metal').replace('__OUT_STMT__', out_stmt)
    return ctx.call(name,source,inputs,[values.shape],values.size)


def mix_boundary(ctx,smoothed,original,weight):
    _,nz,ny,nx=original.shape
    return ctx.call('mix_boundary', load_kernel(__package__, 'mix_boundary.metal'),
       {'smoothed':smoothed,'original':original,'weight':ctx.upload([weight]),'meta':ctx.meta(nx,ny,nz)},[original.shape],original.size)
