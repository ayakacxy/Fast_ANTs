"""Bounded GPU Mattes finalization with deferred, small control reads.

The raw PDF layout is the streaming histogram's packed uint32 transport:
float bit patterns for [fixed bin, moving bin, joint/parameter channel],
integer fixed counts, valid count, then optional diagnostic words. Arithmetic
uses ordinary FP32. A stable positive tree replaces the bounded CPU FP64 joint
total; no software-expanded precision or voxel work on the CPU is introduced.
"""

import numpy as np

from fast_ants._kernels import load_kernel
from fast_ants.backends.metal.runtime import mx
from fast_ants.pipeline.float1_policy import FLOAT1_PDF_EPS
from fast_ants.core.results import NoValidSamplesError


INVALID_DATA=1
NEGATIVE_HISTOGRAM=2
INVALID_NORMALIZATION=4
EMPTY_DOMAIN=8
INVALID_RESULT=16


def _layout(bins,parameters,bin_width):
    if (not isinstance(bins,(int,np.integer)) or not 5<=bins<=32 or
            not isinstance(parameters,(int,np.integer)) or not 0<=parameters<=12):
        raise ValueError('GPU MI finalization supports 5..32 bins and 0..12 parameters')
    with np.errstate(over='ignore',invalid='ignore'):
        width=np.asarray(bin_width,dtype=np.float32)
    if width.ndim or not np.isfinite(width) or width<=0:
        raise ValueError('GPU MI bin width must be finite and positive in FP32')
    return int(bins),int(parameters),np.float32(width)


def finalize_packed_device(ctx,packed,bins,parameters,bin_width,*,bad_blocks=0):
    """Return a lazy uint32 [value, descent..., valid_count, status] packet.

    The first ``parameters+1`` words contain FP32 bit patterns. The last two
    words remain integer controls. No device-to-host read is performed here;
    independent metric trials can be submitted before reading their packets.
    """
    bins,parameters,width=_layout(bins,parameters,bin_width)
    if not isinstance(bad_blocks,(int,np.integer)) or bad_blocks<0:
        raise ValueError('GPU MI diagnostic block count must be nonnegative')
    bad_blocks=int(bad_blocks)
    channels=parameters+1
    cells=bins*bins
    size=cells*channels
    if (not isinstance(packed,mx.array) or packed.dtype!=mx.uint32 or
            packed.shape!=(size+bins+1+bad_blocks,)):
        raise ValueError('Invalid packed GPU MI histogram/control layout')
    epsilon=f'{float(FLOAT1_PDF_EPS):.24g}f'
    prepare=load_kernel(__package__, 'metric_finalize_prepare32.metal').replace('PDF_EPS',epsilon)
    scales,marginals,status=ctx.call('metric_finalize_prepare32',prepare,
        {'packed':packed,'params':ctx.upload([width]),
         'meta':ctx.meta(bins,parameters,bad_blocks)},
        [(2,),(2,bins),(2,)],256,[mx.float32,mx.float32,mx.uint32])
    finish=load_kernel(__package__, 'metric_finalize_controls32.metal').replace('PDF_EPS',epsilon)
    return ctx.call('metric_finalize_controls32',finish,
        {'packed':packed,'scales':scales,'marginals':marginals,'status':status,
         'meta':ctx.meta(bins,parameters)},[(parameters+3,)],32,[mx.uint32])


def finalize_device(ctx,raw_histogram,counts,bin_width,*,badflags=None):
    """Compatibility wrapper for separate device raw PDFs and integer counts.

    Production streaming callers should use :func:`finalize_packed_device`
    directly and avoid this additional layout-pack dispatch.
    """
    if (not isinstance(raw_histogram,mx.array) or raw_histogram.dtype!=mx.float32
            or raw_histogram.ndim!=3 or raw_histogram.shape[0]!=raw_histogram.shape[1]):
        raise ValueError('GPU MI raw PDF must be square FP32 [bins,bins,channels]')
    bins,_,channels=raw_histogram.shape
    bins,parameters,_=_layout(bins,channels-1,bin_width)
    if (not isinstance(counts,mx.array) or counts.dtype!=mx.uint32 or counts.shape!=(bins+1,)):
        raise ValueError('GPU MI counts must be uint32 fixed counts plus valid count')
    if badflags is not None and (not isinstance(badflags,mx.array) or badflags.dtype!=mx.uint32):
        raise ValueError('GPU MI diagnostic flags must be uint32')
    bad_size=0 if badflags is None else badflags.size
    bad_blocks=(bad_size+255)//256
    size=bins*bins*channels
    inputs={'data':raw_histogram,'counts':counts,'meta':ctx.meta(size,bins,bad_size)}
    if bad_size:
        inputs['badflags']=badflags
    source=(f'#define HAS_BADFLAGS {1 if bad_size else 0}\n'
            + load_kernel(__package__, 'metric_finalize_pack_raw32.metal'))
    packed_size=size+bins+1+bad_blocks
    packed=ctx.call('metric_finalize_pack_raw32',source,inputs,[(packed_size,)],packed_size,[mx.uint32])
    return finalize_packed_device(ctx,packed,bins,parameters,bin_width,bad_blocks=bad_blocks)


def decode_control(values,parameters):
    """Decode one materialized control packet without exposing borrowed arrays."""
    values=np.asarray(values)
    if (not isinstance(parameters,(int,np.integer)) or not 0<=parameters<=12 or
            values.dtype!=np.uint32 or values.shape!=(parameters+3,)):
        raise ValueError('Invalid GPU MI final control packet')
    parameters=int(parameters)
    valid=int(values[parameters+1]);status=int(values[parameters+2])
    if status&~EMPTY_DOMAIN:
        raise ValueError('Invalid or nonfinite GPU MI PDF/derivative (status '+str(status)+')')
    if status&EMPTY_DOMAIN or valid==0:
        raise NoValidSamplesError('No valid GPU MI samples or joint probability mass')
    floats=values[:parameters+1].view(np.float32)
    if not np.isfinite(floats).all():
        raise ValueError('GPU MI value and derivatives must be finite')
    return float(floats[0]),floats[1:].copy(),valid


def read_control(ctx,packet,parameters):
    """Read only value, descent and two integer controls from one evaluation."""
    return decode_control(ctx.control(packet,'mattes_final',parameters+3),parameters)
