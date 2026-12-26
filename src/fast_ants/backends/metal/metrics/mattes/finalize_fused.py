"""Single-group Mattes controls with shared, parallel log preparation.

The existing GPU finalizer defines normalization, support and FP32 reduction
order. This candidate retains those rules, including the final per-channel
i/j FMA chain. It combines the two dispatches and computes each joint/log
term once for all channels. No PDF or image data are read back to the CPU.
"""

import numpy as np

from fast_ants._kernels import load_kernel
from fast_ants.backends.metal.runtime import mx
from fast_ants.backends.metal.metrics.mattes.finalize import _layout
from fast_ants.pipeline.float1_policy import FLOAT1_PDF_EPS


def finalize_packed_device(ctx,packed,bins,parameters,bin_width,*,bad_blocks=0):
    """Return lazy uint32 [value bits, descent bits..., valid count, status].

    Supports the existing packed raw histogram layout for 5..32 bins and
    0..12 parameters. A 256-thread group owns all shared state; no inter-group
    synchronization, floating atomics or software precision emulation is used.
    """
    bins,parameters,width=_layout(bins,parameters,bin_width)
    if not isinstance(bad_blocks,(int,np.integer)) or bad_blocks<0:
        raise ValueError('GPU MI diagnostic block count must be nonnegative')
    bad_blocks=int(bad_blocks)
    size=bins*bins*(parameters+1)
    if (not isinstance(packed,mx.array) or packed.dtype!=mx.uint32 or
            packed.shape!=(size+bins+1+bad_blocks,)):
        raise ValueError('Invalid packed GPU MI histogram/control layout')
    epsilon=f'{float(FLOAT1_PDF_EPS):.24g}f'
    # Compile-time sizes bound shared storage (under 11 KiB at B=32), avoiding
    # a worst-case allocation for the smaller metric histograms.
    source=('constexpr uint B='+str(bins)+'u,P='+str(parameters)+'u,K=P+1u,C=B*B,S=C*K;\n'
            'constexpr uint BAD_BLOCKS='+str(bad_blocks)+'u;\n'
            + load_kernel(__package__, 'metric_finalize_fused32.metal')).replace('PDF_EPS',epsilon)
    return ctx.call('metric_finalize_fused32',source,
        {'packed':packed,'params':ctx.upload([width])},
        [(parameters+3,)],256,[mx.uint32])
