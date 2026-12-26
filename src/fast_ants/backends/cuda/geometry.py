"""Explicit FP32 physical-point transform components on the CUDA device."""

import numpy as np

from fast_ants._kernels import load_kernel
from fast_ants.backends.cuda.runtime import cp


def map_world_components32(ctx,points32,matrices32):
    """Apply affine components in order, retaining each FP32 point boundary."""
    if not isinstance(points32,cp.ndarray) or points32.dtype!=cp.float32:
        raise TypeError('Physical points must be an FP32 CUDA device array')
    if points32.ndim!=2 or points32.shape[1]!=3:
        raise ValueError('Physical points must have shape (N,3)')
    if not isinstance(matrices32,(np.ndarray,cp.ndarray)) or matrices32.dtype!=cp.float32:
        raise TypeError('Affine components must be an FP32 NumPy or CUDA array')
    if matrices32.ndim!=3 or matrices32.shape[1:]!=(3,4):
        raise ValueError('Affine components must have shape (K,3,4)')
    count,components=points32.shape[0],matrices32.shape[0]
    if count==0:return points32
    if components==0:
        return ctx.call('copy_world_points32',load_kernel(__package__,'copy_world_points32.cuh'),
                        {'points':points32},[points32.shape],count)
    matrices=(ctx.upload(matrices32,'affine_components') if isinstance(matrices32,np.ndarray)
              else matrices32)
    return ctx.call('map_world_components32',load_kernel(__package__,'map_world_components32.cuh'),
      {'points':points32,'matrices':matrices,'meta':ctx.meta(components)},[points32.shape],count)
