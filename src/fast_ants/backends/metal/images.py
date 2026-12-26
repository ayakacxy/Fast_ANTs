"""Device image kernels and geometry-aware preparation/resampling."""
import numpy as np
from fast_ants._kernels import load_kernel
from fast_ants.backends.metal.runtime import mx
from fast_ants.backends.metal import reductions
from fast_ants.backends.metal import serial
from fast_ants.backends.metal.types import MetalImage
from fast_ants.core.types import Image
from fast_ants.core.transforms import AffineTransform
from fast_ants.pipeline.preprocessing import window_parameters
from fast_ants.pipeline.gaussian import recursive_gaussian_coefficients


def zeros(ctx, shape):
    count=int(np.prod(shape))
    return ctx.call('zeros', load_kernel(__package__, 'zeros.metal'), {}, [shape], count)


def indices(ctx, shape):
    nz,ny,nx=shape; count=nx*ny*nz
    return ctx.call('indices', load_kernel(__package__, 'indices.metal'),
        {'meta':ctx.meta(nx,ny,nz)}, [(count,3)], count)


def range32(ctx, data):
    if 'parallel_range' in ctx.optimizations:
        return ctx.control(reductions.range32(ctx,data),'image_range',2)
    if data.size>serial.SLICE:return ctx.control(serial.range32(ctx,data),'image_range',2)
    result=ctx.call('range', load_kernel(__package__, 'range.metal'),
        {'data':data,'meta':ctx.meta(data.size)}, [(2,)], 1)
    return ctx.control(result,'image_range',2)


def window(ctx,data,low,high,scale):
    return ctx.call('window', load_kernel(__package__, 'window.metal'),
        {'data':data,'params':ctx.upload([low,high,scale])},[data.shape],data.size)


def _axial_shift_info(shift):
    """Return ((axis_c...), (sign_c...)) if shift is an exact axial half-voxel permutation."""
    s = np.asarray(shift, np.float32)
    if s.shape != (3, 3):
        return None
    axes = []
    signs = []
    for c in range(3):
        col = s[:, c]
        nz = np.flatnonzero(col != np.float32(0))
        if nz.size != 1:
            return None
        ax = int(nz[0])
        val = col[ax]
        if val == np.float32(0.5):
            sgn = 1
        elif val == np.float32(-0.5):
            sgn = -1
        else:
            return None
        axes.append(ax)
        signs.append(sgn)
    if sorted(axes) != [0, 1, 2]:
        return None
    return tuple(axes), tuple(signs)


def warp(ctx,data,field,linear,offset,field_linear,nearest=False):
    _,nz,ny,nx=field.shape; iz,iy,ix=data.shape
    tg=(min(nx,16),min(ny,4),min(nz,4))
    return ctx.call('warp3d', load_kernel(__package__, 'warp3d.metal'),
        {'data':data,'field':field,'linear':ctx.upload(linear),'offset':ctx.upload(offset),
         'fl':ctx.upload(field_linear),'meta':ctx.meta(nx,ny,nz,ix,iy,iz,int(nearest))},
        [(nz,ny,nx)],nx*ny*nz,grid=(nx,ny,nz),threadgroup=tg)


def gradient(ctx,data,shift,spacing):
    nz,ny,nx=data.shape
    tg=(min(nx,16),min(ny,4),min(nz,4))
    axial=_axial_shift_info(shift)
    if axial is not None:
        axes,signs=axial
        source=(f'constexpr int AX0={axes[0]},AX1={axes[1]},AX2={axes[2]};\n'
                f'constexpr float S0={signs[0]}.0f,S1={signs[1]}.0f,S2={signs[2]}.0f;\n'
                + load_kernel(__package__, 'gradient_axial3d.metal'))
        return ctx.call('gradient_axial3d',source,
            {'data':data,'spacing':ctx.upload(spacing),'meta':ctx.meta(nx,ny,nz)},
            [(3,nz,ny,nx)],data.size,grid=(nx,ny,nz),threadgroup=tg)
    return ctx.call('gradient3d', load_kernel(__package__, 'gradient3d.metal'),
        {'data':data,'shift':ctx.upload(shift),'spacing':ctx.upload(spacing),'meta':ctx.meta(nx,ny,nz)},
        [(3,nz,ny,nx)],data.size,grid=(nx,ny,nz),threadgroup=tg)

# Geometry-aware image preparation and resampling, sharing the kernels above.
from fast_ants.backends.metal import dense


class MetalImageOps:
    """Methods for this registration stage; numerical definitions are unchanged."""

    def image(self,image,normalize=False):
        values=image.data if isinstance(image,MetalImage) else self.context.upload(image.data,'input_image')
        if normalize:
            lo,hi,scale,_=window_parameters(*dense.range32(self.context,values))
            values=dense.window(self.context,values,lo,hi,scale)
        return MetalImage(values,image.grid,dict(image.metadata))

    def download_image(self,image,reason='final_output'):
        return Image(self.context.download(image.data,reason),image.grid,image.metadata)

    def pull(self,image,grid,field=None,linear=None,nearest=False):
        field=self.zero(grid) if field is None else field
        if not field.grid.same_geometry(grid):raise ValueError('Pull field/output grid mismatch')
        linear=AffineTransform.identity() if linear is None else linear
        a=linear.matrix[:3,:3]; inverse=image.grid.lps_to_index[:3,:3]
        values=dense.warp(self.context,image.data,field.data,
                          inverse@a@grid.index_to_lps[:3,:3],
                          inverse@(linear.map_points(grid.origin)-image.grid.origin),inverse@a,nearest)
        return MetalImage(values,grid,image.metadata)

    def gradient(self,image):
        shift=image.grid.lps_to_index[:3,:3]@np.diag(image.grid.spacing_xyz*.5)
        return dense.gradient(self.context,image.data,shift,image.grid.spacing_xyz)

    def smooth_image(self,image,sigma,units='vox'):
        sigmas=np.full(3,float(sigma)) if np.ndim(sigma)==0 else np.array(sigma,np.float64)
        if sigmas.shape!=(3,) or not np.isfinite(sigmas).all() or np.any(sigmas<0):raise ValueError('Invalid Gaussian sigmas')
        if units=='mm':sigmas=sigmas/image.grid.spacing_xyz
        elif units!='vox':raise ValueError('Sigma units must be vox or mm')
        values=image.data
        for dimension in (2,0,1):
            if sigmas[dimension]==0:continue
            axis=2-dimension
            if values.shape[axis]<4:raise ValueError('Recursive Gaussian requires four pixels')
            moved=mx.moveaxis(values,axis,-1);shape=moved.shape
            lines=moved.reshape(-1,shape[-1])
            if 'gaussian_sections' in self.context.optimizations:
                from fast_ants.backends.cpu.fp32.gaussian_sections import coefficients32
                from fast_ants.backends.metal.gaussian_sections import section_lines32
                result=section_lines32(self.context,lines,coefficients32(float(sigmas[dimension])))
            else:
                result=dense.recursive(self.context,lines,recursive_gaussian_coefficients(sigmas[dimension]))
            values=mx.moveaxis(result.reshape(shape),-1,axis)
        return MetalImage(values,image.grid,image.metadata)
