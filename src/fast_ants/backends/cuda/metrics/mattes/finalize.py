"""Device Mattes PDF finalization with the float1 assignment boundaries.

Only the bounded histogram total uses native double compensated accumulation,
as in ITK. PDF storage, logs, normalization and the value/descent FMA chains
are FP32. Registration downloads a value, its derivatives and two status words.
"""

import numpy as np

from fast_ants._kernels import load_kernel
from fast_ants.core.results import NoValidSamplesError
from fast_ants.pipeline.float1_policy import FLOAT1_PDF_EPS


def finalize_device(ctx,histogram,counts,width):
    bins,_,channels=histogram.shape
    parameters=channels-1
    epsilon=f'{float(FLOAT1_PDF_EPS):.24g}f'
    controls,state=ctx.call('mattes_normalization',
      load_kernel(__package__,'mattes_normalization.cuh').replace('PDF_EPS',epsilon),
      {'histogram':histogram,'counts':counts,'params':ctx.upload([width]),'meta':ctx.meta(bins,channels)},
      [(2,),(2,)],1,[np.float32,np.uint32])
    joint,pdf_derivative,fixed=ctx.call('mattes_normalize_bins',
      load_kernel(__package__,'mattes_normalize_bins.cuh'),
      {'histogram':histogram,'counts':counts,'controls':controls,'meta':ctx.meta(bins,channels)},
      [(bins,bins),(bins,bins,parameters),(bins,)],bins*bins)
    moving=ctx.call('mattes_moving_pdf',
      load_kernel(__package__,'mattes_moving_pdf.cuh'),
      {'joint':joint,'meta':ctx.meta(bins)},[(bins,)],bins)
    packet=ctx.call('mattes_final_controls',
      load_kernel(__package__,'mattes_final_controls.cuh').replace('PDF_EPS',epsilon),
      {'joint':joint,'pdf':pdf_derivative,'fixed':fixed,'moving':moving,'state':state,
       'meta':ctx.meta(bins,channels)},[(parameters+3,)],channels,[np.uint32])
    return packet,(joint,fixed,moving,pdf_derivative)


def finalize_registration(ctx,histogram,counts,parameters,*,preload=True):
    """Fuse bounded registration controls while retaining ordered FP32 sums.

    The public PDF-producing path remains available as an independent oracle.
    Shared PDFs/logs remove intermediate global arrays and four launches. One
    thread retains the exact serial native-double compensated histogram total;
    each result retains the original row/column FMA accumulation sequence.
    """
    bins,_,channels=histogram.shape
    if bins>32 or channels>13:
        raise ValueError('Fused Mattes finalization supports at most 32 bins and 12 parameters')
    epsilon=f'{float(FLOAT1_PDF_EPS):.24g}f'
    source=(f'constexpr unsigned int B={bins},K={channels},P=K-1;\n'
            f'#define PRELOAD_JOINT {1 if preload else 0}\n'
            + load_kernel(__package__,'mattes_registration_finalize.cuh')).replace('PDF_EPS',epsilon)
    name='mattes_registration_finalize'+('_shared' if preload else '')
    packet=ctx.call(name+'_b'+str(bins)+'_p'+str(channels-1),source,
        {'histogram':histogram,'counts':counts,'params':parameters},[(channels+2,)],256,[np.uint32])
    return packet,None


def decode_control(words):
    state=int(words[-1]);count=int(words[-2])
    if state&2:raise NoValidSamplesError('No valid CUDA MI samples after range checks')
    if state:raise ValueError('Nonfinite or invalid CUDA Mattes histogram controls')
    values=words[:-2].view(np.float32)
    if not np.isfinite(values).all():raise ValueError('Nonfinite CUDA Mattes value or derivative')
    return float(values[0]),values[1:].copy(),count
