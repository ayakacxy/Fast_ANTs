"""Local cross-correlation kernels and paired score/update reductions."""
from fast_ants._kernels import load_kernel
from fast_ants.backends.metal.runtime import mx
from fast_ants.backends.metal import reductions
from fast_ants.backends.metal import serial
from fast_ants.pipeline.float1_policy import FLOAT1_CC_EPS_METAL
from fast_ants.backends.metal.images import gradient


_CC_FLOAT1_PREAMBLE = f"constexpr float cc_epsilon = {FLOAT1_CC_EPS_METAL};\n"


def cc(ctx,fixed,moving,gradient,valid,radius):
    nz,ny,nx=fixed.shape
    update,score=ctx.call('cc', _CC_FLOAT1_PREAMBLE + load_kernel(__package__, 'cc.metal'),
      {'fixed':fixed,'moving':moving,'grad':gradient,'valid':valid,
       'meta':ctx.meta(nx,ny,nz,radius)},[(3,nz,ny,nx),fixed.shape],fixed.size)
    value,count=_cc_score(ctx,score,valid)
    return update,value,count


def _cc_score(ctx,score,valid):
    value,count=(reductions.cc_score(ctx,score,valid) if 'parallel_cc' in ctx.optimizations and not ctx.serial_cc_guard else
      serial.cc_score(ctx,score,valid) if score.size>serial.SLICE else
      ctx.call('cc_reduce_serial_guard' if ctx.serial_cc_guard else 'cc_reduce',
      load_kernel(__package__, 'cc_reduce.metal'),
      {'score':score,'valid':valid,'meta':ctx.meta(score.size)},[(1,),(1,)],1,[mx.float32,mx.uint32]))
    if getattr(ctx,'defer_cc_score',False):return value,count
    return float(ctx.control(value,'cc_value')[0]),int(ctx.control(count,'cc_count')[0])


def cc_pair(ctx,fixed,moving,fixed_gradient,moving_gradient,valid,radius):
    """Share centered window statistics between the two SyN directions.

    The reverse direction exchanges sf/sm and ff/mm. The covariance and
    squared correlation are symmetric, so their reduction is needed once.
    Preserve the single-direction window order, compensation, cutoffs and
    update formulas; only redundant computations are removed. This candidate
    is opt-in until device and official float-1 validation have passed.
    """
    nz,ny,nx=fixed.shape
    forward,reverse,score=ctx.call('cc_pair', _CC_FLOAT1_PREAMBLE + load_kernel(__package__, 'cc_pair.metal'),
      {'fixed':fixed,'moving':moving,'fixed_grad':fixed_gradient,'moving_grad':moving_gradient,'valid':valid,
       'meta':ctx.meta(nx,ny,nz,radius)},[(3,nz,ny,nx),(3,nz,ny,nx),fixed.shape],fixed.size)
    value,count=_cc_score(ctx,score,valid)
    return forward,reverse,value,count
