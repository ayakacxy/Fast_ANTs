from fast_ants.pipeline.gaussian import _bessel_n
from fast_ants.pipeline.gaussian import recursive_gaussian_coefficients
from fast_ants.pipeline.gaussian import _polynomial
from fast_ants.pipeline.gaussian import _bessel0
from fast_ants.pipeline.gaussian import _bessel1
from fast_ants.pipeline.gaussian import discrete_gaussian_kernel
"""Image recursive Gaussian and SyN discrete Gaussian are separate operators.

Coefficient calculations adapted from ITK 5.4.7 (Copyright NumFOCUS,
Apache-2.0): itkRecursiveGaussianImageFilter.hxx and itkGaussianOperator.hxx.
Python translation and array interfaces are modified implementations.
"""

import math
import numpy as np

from fast_ants.backends.cpu.fp64.filter_kernels import convolve_lines
from fast_ants.backends.cpu.fp64.filter_kernels import convolve_field_axis
from fast_ants.backends.cpu.fp64.filter_kernels import convolve_field_into
from fast_ants.backends.cpu.fp64.filter_kernels import convolve_field_z_mix_into
from fast_ants.backends.cpu.fp64.filter_kernels import smooth_field_xy_z_64
from fast_ants.backends.cpu.fp64.filter_kernels import mix_field_and_zero_boundary
from fast_ants.backends.cpu.fp64.filter_kernels import recursive_lines
from fast_ants.backends.cpu.fp64.filter_kernels import recursive_axis0_3d_64
from fast_ants.backends.cpu.fp64.filter_kernels import recursive_axis1_3d_64
from fast_ants.backends.cpu.fp64.filter_kernels import recursive_axis2_3d_64
from fast_ants.core.types import Image
from fast_ants.core.fields import DisplacementField




def _axis_filter(values, axis, operation, *args):
    moved = np.moveaxis(values, axis, -1)
    lines = np.ascontiguousarray(moved.reshape(-1, moved.shape[-1]), dtype=np.float64)
    filtered = operation(lines, *args).reshape(moved.shape)
    return np.ascontiguousarray(np.moveaxis(filtered, -1, axis))


def smooth_image(image, sigma, units="vox", itk_float_intermediates=True):
    sigmas = np.full(3, float(sigma)) if np.ndim(sigma) == 0 else np.asarray(sigma, dtype=np.float64)
    if sigmas.shape != (3,) or not np.isfinite(sigmas).all() or np.any(sigmas < 0):
        raise ValueError("Smoothing requires one or three nonnegative finite sigmas, in x,y,z order")
    if units == "mm":
        sigmas = sigmas / image.grid.spacing_xyz
    elif units != "vox":
        raise ValueError("Sigma units must be vox or mm")
    values = np.asarray(image.data, dtype=np.float64)
    active = [dimension for dimension in (2, 0, 1) if sigmas[dimension] != 0]
    if not active:
        return Image(values.copy(), image.grid, {**image.metadata, "smoothing_units": units,
                                                 "itk_float_intermediates": itk_float_intermediates})
    for dimension in active:
        if values.shape[2 - dimension] < 4:
            raise ValueError("ITK recursive smoothing needs at least four pixels per filtered dimension")
    from numba import get_num_threads
    if values.ndim == 3 and values.flags.c_contiguous and values.size > 0:
        use_parallel = values.size >= 16384 and get_num_threads() > 1
        buf_a = np.empty(values.shape, dtype=np.float64)
        buf_b = np.empty(values.shape, dtype=np.float64) if len(active) > 1 else None
        cur_src = values
        cur_dst = buf_a
        cast_f32 = bool(itk_float_intermediates)
        for step, dimension in enumerate(active):
            axis = 2 - dimension
            coeffs = recursive_gaussian_coefficients(sigmas[dimension])
            if axis == 2:
                recursive_axis2_3d_64(cur_src, cur_dst, *coeffs, cast_f32, use_parallel)
            elif axis == 1:
                recursive_axis1_3d_64(cur_src, cur_dst, *coeffs, cast_f32, use_parallel)
            else:
                recursive_axis0_3d_64(cur_src, cur_dst, *coeffs, cast_f32, use_parallel)
            if step + 1 < len(active):
                cur_src = cur_dst
                cur_dst = buf_b if cur_dst is buf_a else buf_a
        return Image(cur_dst, image.grid, {**image.metadata, "smoothing_units": units,
                                           "itk_float_intermediates": itk_float_intermediates})
    for dimension in active:
        axis = 2 - dimension
        values = _axis_filter(values, axis, recursive_lines, *recursive_gaussian_coefficients(sigmas[dimension]))
        if itk_float_intermediates:
            values = values.astype(np.float32).astype(np.float64)
    return Image(values.copy(), image.grid, {**image.metadata, "smoothing_units": units,
                                             "itk_float_intermediates": itk_float_intermediates})












def smooth_field(field, variance, *, _buffers=None):
    if not np.isfinite(variance) or variance < 0:
        raise ValueError("Field smoothing variance must be nonnegative and finite")
    original = np.asarray(field.data, dtype=np.float64)
    if variance == 0:
        return DisplacementField(original.copy(), field.grid)
    from numba import get_num_threads
    weight = 1.0 - variance / 0.5 if variance < 0.5 else 1.0
    use_parallel = original.size >= 16384 and get_num_threads() > 1
    kx = discrete_gaussian_kernel(variance, field.grid.shape_xyz[0])
    ky = discrete_gaussian_kernel(variance, field.grid.shape_xyz[1])
    kz = discrete_gaussian_kernel(variance, field.grid.shape_xyz[2])
    kx_sym = bool(kx.size % 2 == 1 and np.array_equal(kx, kx[::-1]))
    ky_sym = bool(ky.size % 2 == 1 and np.array_equal(ky, ky[::-1]))
    kz_sym = bool(kz.size % 2 == 1 and np.array_equal(kz, kz[::-1]))
    if _buffers is None:
        tmp = np.empty_like(original)
        out = np.empty_like(original)
    else:
        tmp = _buffers[1]
        out = _buffers[0]
    values = smooth_field_xy_z_64(original, kx, ky, kz, kx_sym, ky_sym, kz_sym, weight, tmp, out, use_parallel)
    return DisplacementField(values, field.grid)
