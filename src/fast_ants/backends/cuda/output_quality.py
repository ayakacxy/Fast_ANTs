"""Final field QA in native FP64, without downloading dense QA scratch.

Fitting storage remains FP32. Each field load is promoted before arithmetic;
geometry, interpolation FMAs and half-voxel support follow the CPU reference.
Only bounded summaries and two exact percentile order statistics leave CUDA.
"""

from functools import lru_cache
import math

import cupy as cp
import numpy as np

from fast_ants._kernels import load_kernel
from fast_ants.backends.cuda.runtime import OPTIONS


SOURCE = load_kernel(__package__, 'output_quality.cuh')


@lru_cache(2)
def _kernel(name):
    return cp.RawKernel(SOURCE,name,options=OPTIONS)


def _geometry(ctx,values):
    values=np.ascontiguousarray(values,dtype=np.float64)
    result=cp.asarray(values,blocking=True)
    ctx._record('host_to_device','output_qa_fp64_geometry',values)
    return result


def _control(ctx,values):
    if values.size>8:raise ValueError('Output QA summaries must be bounded')
    result=cp.asnumpy(values,stream=ctx.stream,blocking=True)
    ctx._record('device_to_host','control_output_qa_fp64',result)
    return result


def _direction(ctx,outer,inner):
    nz,ny,nx=inner.grid.shape_zyx;oz,oy,ox=outer.grid.shape_zyx
    size=nx*ny*nz
    geometry=_geometry(ctx,np.r_[inner.grid.index_to_lps[:3,:3].ravel(),inner.grid.origin,
        outer.grid.origin,outer.grid.lps_to_index[:3,:3].ravel(),ox,oy,oz,nx,ny,nz])
    norms=cp.empty(size,cp.float64)
    _kernel('qa_norms')(((size+255)//256,),(256,),
        (outer.data,inner.data,geometry,norms,np.uint32(size)),stream=ctx.stream)
    ctx.kernels['output_qa_norms64']+=1
    valid=norms>=0.
    packet=_control(ctx,cp.stack((cp.count_nonzero(valid),cp.max(norms),
        cp.sum(cp.where(valid,norms*norms,0.),dtype=cp.float64),cp.all(cp.isfinite(norms)))))
    count=int(packet[0])
    if not packet[3] or not math.isfinite(packet[2]):
        raise ValueError('Output QA composition and norms must be finite')
    percentile=None
    if count:
        # Invalid support uses a negative sentinel, so these are exactly the
        # two order statistics of the valid norms. Partition owned scratch.
        index=(count-1)*.99;lower=int(math.floor(index));weight=index-lower
        first=size-count+lower;last=min(first+1,size-1)
        norms.partition((first,last))
        a,b=_control(ctx,norms[first:last+1])[[0,-1]]
        delta=b-a
        percentile=float(b-delta*(1.-weight) if weight>=.5 else a+delta*weight)
    return {'common_valid_points':count,'total_points':size,
        'max_l2_mm':float(packet[1]) if count else None,
        'rms_l2_mm':float(math.sqrt(packet[2]/count)) if count else None,
        'p99_l2_mm':percentile}


def output_quality(ctx,forward,inverse):
    """Match the CPU FP64 final summaries using explicit CUDA QA scratch.

    Native double storage is private to output QA. It never enters fitting
    operators or widens the runtime's FP32/integer storage contract.
    """
    for field in (forward,inverse):
        ctx.require(field.data)
        if field.data.dtype!=cp.float32 or field.data.shape!=(3,*field.grid.shape_zyx):
            raise ValueError('CUDA output QA needs FP32 displacement fields [3,z,y,x]')
    with ctx.device,ctx.stream:
        finite=_control(ctx,cp.stack((cp.all(cp.isfinite(forward.data)),cp.all(cp.isfinite(inverse.data)))))
        if not finite.all():raise ValueError('Output QA displacement fields must be finite')
        consistency={'forward_after_inverse':_direction(ctx,forward,inverse),
                     'inverse_after_forward':_direction(ctx,inverse,forward)}
        nz,ny,nx=forward.grid.shape_zyx;size=nx*ny*nz
        geometry=_geometry(ctx,forward.grid.lps_to_index[:3,:3])
        values=cp.empty(size,cp.float64)
        _kernel('qa_jacobian')(((size+255)//256,),(256,),
            (forward.data,geometry,values,np.uint32(size),np.int32(nx),np.int32(ny),np.int32(nz)),stream=ctx.stream)
        ctx.kernels['output_qa_jacobian64']+=1
        packet=_control(ctx,cp.stack((cp.min(values),cp.count_nonzero(values<=0.),cp.all(cp.isfinite(values)))))
    if not packet[2]:raise ValueError('Output QA Jacobian determinants must be finite')
    return {'nonlinear_inverse_consistency':consistency,
            'minimum_nonlinear_jacobian':float(packet[0]),
            'nonpositive_jacobian_points':int(packet[1])}
