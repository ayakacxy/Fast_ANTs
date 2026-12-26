"""Fused local Mattes sampling with one changing host control packet.

Geometry and float1 bin constants are retained for a resolution/model center.
The mapping, interpolation and gradient expressions retain the unfused FP32
assignment order; no fast-math option or approximate texture sampling is used.
"""

import numpy as np

from fast_ants._kernels import load_kernel


def pack_controls(mapping,derivatives=None,*,out=None):
    """Prepare owned host words before independent GPU trials are launched."""
    linear,offset,_=mapping
    integer=np.rint(linear);integer_offset=np.rint(offset)
    if (not np.isfinite(integer).all() or not np.isfinite(integer_offset).all() or
            np.any(np.abs(integer)>2**30) or np.any(np.abs(integer_offset)>2**30)):
        raise ValueError('CUDA sample geometry exceeds integer index range')
    integer=integer.astype(np.int32);integer_offset=integer_offset.astype(np.int32)
    if out is not None:
        out[:9]=integer.reshape(-1).view(np.uint32)
        out[9:12]=integer_offset.view(np.uint32)
        out[12:21]=np.asarray(linear-integer,np.float32).reshape(-1).view(np.uint32)
        out[21:24]=np.asarray(offset-integer_offset,np.float32).reshape(-1).view(np.uint32)
        if derivatives is not None:
            lin_d,tr_d=derivatives
            n_lin=lin_d.size
            out[24:24+n_lin]=np.asarray(lin_d,np.float32).reshape(-1).view(np.uint32)
            out[24+n_lin:]=np.asarray(tr_d,np.float32).reshape(-1).view(np.uint32)
        return out
    pieces=[integer.reshape(-1).view(np.uint32),integer_offset.view(np.uint32),
            np.asarray(linear-integer,np.float32).reshape(-1).view(np.uint32),
            np.asarray(offset-integer_offset,np.float32).view(np.uint32)]
    if derivatives is not None:
        pieces.extend(np.asarray(value,np.float32).reshape(-1).view(np.uint32) for value in derivatives)
    return np.concatenate(pieces)


def controls(ctx,mapping,derivatives=None):
    return ctx.upload(pack_controls(mapping,derivatives),'mattes_evaluation_controls',np.uint32)


def constants(metric,model):
    """Cache only values independent of the current transform parameters."""
    key=np.asarray(model.center).tobytes()
    if metric._sampling_constants is None or metric._sampling_constants[0]!=key:
        grid=metric.grid;moving=metric.moving.grid
        inverse=moving.lps_to_index[:3,:3]
        values=np.concatenate((np.floor((np.asarray(grid.shape_xyz)-1)*.5),
            (inverse@np.diag(moving.spacing_xyz*.5)).reshape(-1),moving.spacing_xyz,
            grid.index_to_lps[:3,:3].reshape(-1),grid.center-model.center,
            (np.asarray(grid.shape_xyz)-1)*.5,metric.moving_range,
            metric._moving_parameters))
        metric._sampling_constants=(key,metric.ctx.upload(values,'mattes_level_constants'))
    return metric._sampling_constants[1]


def sample(ctx,data,points,packet,static,bins,derivative):
    nz,ny,nx=data.shape;count=points.shape[0]
    source=(f'constexpr bool derivative={str(bool(derivative)).lower()};\n'
            + load_kernel(__package__,'mattes_fused_sample.cuh'))
    return ctx.call('mattes_fused_sample_d'+str(int(derivative)),source,
        {'data':data,'points':points,'control':packet,'fixed':static,'meta':ctx.meta(nx,ny,nz,bins)},
        [(count,),(count,),(count,),(count,),(count,3 if derivative else 0)],count,
        [np.float32,np.bool_,np.int32,np.float32,np.float32])
