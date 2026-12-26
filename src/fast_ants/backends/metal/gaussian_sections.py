"""FP32 two-section Gaussian row filter; no dense CPU fallback.

ITK transfer coefficients: NumFOCUS, Apache-2.0. The two damped sinusoid
components are evaluated separately rather than forming a fourth-order state.
Difference inputs drive the state and output is input plus its correction,
which preserves constants without an accumulated DC component.
"""
import numpy as np
from fast_ants._kernels import load_kernel
from fast_ants.backends.metal.runtime import mx


_SOURCE = load_kernel(__package__, 'gaussian_sections32.metal')


def section_lines32(ctx,lines,coefficients):
    """Filter FP32 device rows with a small (2,4) host coefficient table.

    The output uses one device dispatch and two forward-state scratch rows
    per input row. Image data is never downloaded. Empty arrays return without
    dispatch. The coefficient table must come from coefficients32(sigma).
    """
    if not isinstance(lines,mx.array) or lines.dtype!=mx.float32 or lines.ndim!=2:
        raise ValueError('Section filter requires two-dimensional FP32 device rows')
    if not isinstance(coefficients,np.ndarray) or coefficients.dtype!=np.float32 or coefficients.shape!=(2,4):
        raise ValueError('Section filter requires a (2,4) float32 coefficient table')
    if not np.isfinite(coefficients).all():raise ValueError('Finite section coefficients required')
    count,length=lines.shape
    if not lines.size:return lines
    output,_=ctx.call('gaussian_sections32',_SOURCE,
        {'data':lines,'coeff':ctx.upload(coefficients,'gaussian_section_coefficients'),'meta':ctx.meta(length)},
        [lines.shape,(count,2,length)],count)
    return output
