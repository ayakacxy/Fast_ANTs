"""Device displacement composition, norm controls, and inverse updates."""
import numpy as np
from fast_ants._kernels import load_kernel
from fast_ants.backends.metal import reductions
from fast_ants.backends.metal import serial


def multiply(ctx,values,factor):
    return ctx.call('multiply', load_kernel(__package__, 'multiply.metal', subdir=''),
        {'data':values,'factor':ctx.upload([factor])},[values.shape],values.size)


_COMPOSE_COORDINATES = load_kernel(__package__, 'compose_coordinates.metal', subdir='')


def compose(ctx,outer,inner,linear,offset,inverse,spacing=None):
    """Compose fields, optionally producing residual norms in the same pass.

    Inversion needs both arrays. Keeping each FP32 residual in a register
    avoids reading its three stored components again in a separate kernel.
    Interpolation, component order and subsequent norm reduction are unchanged.
    """
    _,nz,ny,nx=inner.shape;_,oz,oy,ox=outer.shape
    N=nx*ny*nz
    tg3d=(min(nx,16),min(ny,4),min(nz,4))
    inputs={'outer':outer,'inner':inner,'linear':ctx.upload(linear),'offset':ctx.upload(offset),
            'inverse':ctx.upload(inverse),'meta':ctx.meta(nx,ny,nz,ox,oy,oz)}
    body=load_kernel(__package__, 'compose3d.metal', subdir='')
    if spacing is None:
        return ctx.call('compose', '#define WITH_NORMS 0\n' + body,
          inputs,[inner.shape],N,grid=(nx,ny,nz),threadgroup=tg3d)
    inputs['spacing']=ctx.upload(spacing)
    return ctx.call('compose_norms', '#define WITH_NORMS 1\n' + body,
      inputs,[inner.shape,inner.shape[1:]],N,grid=(nx,ny,nz),threadgroup=tg3d)


def _serial_norms(ctx,values,name='norm_reduce'):
    if values.size>serial.SLICE:return serial.norms(ctx,values)
    return ctx.call(name, load_kernel(__package__, 'norm_reduce.metal', subdir=''),
      {'data':values,'meta':ctx.meta(values.size)},[(2,)],1)


def norms(ctx,field,spacing,mean_tolerance=None):
    n=field.size//3
    values=ctx.call('norms', load_kernel(__package__, 'norms.metal', subdir=''),
      {'field':field,'spacing':ctx.upload(spacing),'meta':ctx.meta(n)},[field.shape[1:]],n)
    return reduce_norms(ctx,values,mean_tolerance)


def reduce_norms(ctx,values,mean_tolerance=None):
    """Reduce already evaluated norms, retaining the threshold guard."""
    parallel='parallel_norms' in ctx.optimizations
    result=reductions.norms(ctx,values) if parallel else _serial_norms(ctx,values)
    mean,maximum=ctx.control(result,'inverse_norms',2)
    if parallel and mean_tolerance is not None:
        scale=max(float(mean),float(mean_tolerance),np.finfo(np.float32).tiny)
        if abs(float(mean)-mean_tolerance)<=32*np.finfo(np.float32).eps*scale:
            # Positive fixed-tree sums have no cancellation; the guard is wider
            # than their tree error. Preserve reference decisions near a limit.
            mean,maximum=ctx.control(_serial_norms(ctx,values,'norm_reduce_serial_guard'),'inverse_norms_guard',2)
    return values,float(mean),float(maximum)


def maximum_control(ctx,field,spacing):
    candidate=(reductions.maximum_vector(ctx,field,spacing) if 'parallel_max' in ctx.optimizations else
      serial.maximum_vector(ctx,field,spacing) if field.size//3>serial.SLICE else ctx.call('maximum_vector',
      load_kernel(__package__, 'maximum_vector.metal', subdir=''),
      {'field':field,'spacing':ctx.upload(spacing),'meta':ctx.meta(field.size//3)},[(3,)],1))
    # Three values only, using native CPU FP64; no software floating point.
    values=ctx.control(candidate,'maximum_vector',3).astype(np.float64)/np.asarray(spacing,np.float64)
    return float(np.sqrt(values@values))


def inverse_step(ctx,current,residual,norms,maximum,epsilon,enforce_boundary):
    _,nz,ny,nx=current.shape
    return ctx.call('inverse_step', load_kernel(__package__, 'inverse_step.metal', subdir=''),
      {'current':current,'residual':residual,'norms':norms,'params':ctx.upload([maximum,epsilon]),
       'meta':ctx.meta(nx,ny,nz,int(enforce_boundary))},[current.shape],nx*ny*nz)
