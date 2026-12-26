"""Stable centered image moments with bounded FP32 parallel reductions."""

from fast_ants._kernels import load_kernel
from fast_ants.backends.cuda.runtime import cp


def moments(ctx,data):
    """Return device [mass, centered_x, centered_y, centered_z] scalars."""
    if not isinstance(data,cp.ndarray) or data.dtype!=cp.float32:
        raise ValueError('Parallel moments require an FP32 device image')
    if data.ndim!=3 or min(data.shape)<1 or data.size>=2**32:
        raise ValueError('Parallel moments require a nonempty 3D uint32-sized image')
    nz,ny,nx=data.shape
    block=max(4096,((data.size+4095)//4096+255)//256*256)
    blocks=(data.size+block-1)//block
    partial,correction=ctx.call('moments_parallel_tiles32',
      load_kernel(__package__,'moments_parallel_tiles32.cuh'),
      {'data':data,'meta':ctx.meta(nx,ny,nz,data.size,block)},[(blocks,4),(blocks,4)],blocks*256)
    return ctx.call('moments_parallel_merge32',
      load_kernel(__package__,'moments_parallel_merge32.cuh'),
      {'sums':partial,'correction':correction,'meta':ctx.meta(blocks)},[(4,)],4)
