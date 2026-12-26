"""Device image kernels and geometry-aware FP32 resampling."""
import numpy as np
from fast_ants._kernels import load_kernel
from fast_ants.backends.cuda.runtime import CUDAContext, cp
from fast_ants.backends.cuda.types import CUDAImage, CUDAField
from fast_ants.core.types import Image
from fast_ants.core.transforms import AffineTransform
from fast_ants.pipeline.preprocessing import window_parameters


def _launch3d(nx, ny, nz):
    bx = min(int(nx), 32)
    by = min(int(ny), 4)
    bz = min(int(nz), 2)
    return ((int(nx) + bx - 1) // bx, (int(ny) + by - 1) // by, (int(nz) + bz - 1) // bz), (bx, by, bz)


def zeros(ctx, shape):
    count = int(np.prod(shape))
    return ctx.call('zeros', load_kernel(__package__, 'zeros.cuh'), {}, [shape], count)


def window(ctx, data, low, high, scale):
    return ctx.call('window', load_kernel(__package__, 'window.cuh'),
        {'data': data, 'params': ctx.geometry([low, high, scale])}, [data.shape], data.size)


def warp(ctx, data, field, linear, offset, field_linear, nearest=False):
    _, nz, ny, nx = field.shape
    iz, iy, ix = data.shape
    grid, block = _launch3d(nx, ny, nz)
    return ctx.call('warp3d', load_kernel(__package__, 'warp3d.cuh'),
        {'data': data, 'field': field, 'linear': ctx.geometry(linear), 'offset': ctx.geometry(offset),
         'fl': ctx.geometry(field_linear), 'meta': ctx.meta(nx, ny, nz, ix, iy, iz, int(nearest))},
        [(nz, ny, nx)], nx * ny * nz, grid=grid, block=block)


def gradient_axial(ctx, data, spacing):
    """7-load central difference gradient for axis-aligned grids (shift == 0.5 * I)."""
    nz, ny, nx = data.shape
    grid, block = _launch3d(nx, ny, nz)
    return ctx.call('gradient_axial3d', load_kernel(__package__, 'gradient_axial3d.cuh'),
        {'data': data, 'spacing': ctx.geometry(spacing), 'meta': ctx.meta(nx, ny, nz)},
        [(3, nz, ny, nx)], data.size, grid=grid, block=block)


def gradient(ctx, data, shift, spacing):
    nz, ny, nx = data.shape
    shift_arr = np.asarray(shift, np.float64)
    if (shift_arr.shape == (3, 3) and
            np.all(np.abs(shift_arr - np.diag(np.diag(shift_arr))) <= 1e-6) and
            np.all(np.abs(np.diag(shift_arr) - 0.5) <= 1e-6)):
        return gradient_axial(ctx, data, spacing)
    grid, block = _launch3d(nx, ny, nz)
    return ctx.call('gradient3d', load_kernel(__package__, 'gradient3d.cuh'),
        {'data': data, 'shift': ctx.geometry(shift), 'spacing': ctx.geometry(spacing), 'meta': ctx.meta(nx, ny, nz)},
        [(3, nz, ny, nx)], data.size, grid=grid, block=block)


class CUDAImageOps:
    """Geometry-aware device image preparation and resampling."""

    def __init__(self, context=None):
        self.context = CUDAContext() if context is None else context

    def image(self, image, normalize=False):
        values = image.data if isinstance(image, CUDAImage) else self.context.upload(image.data, 'input_image')
        self.context.require(values)
        if normalize:
            with self.context.device, self.context.stream:
                limits = cp.stack((cp.min(values), cp.max(values)))
            lo, hi, scale, _ = window_parameters(*self.context.control(limits, 'image_range', 2))
            values = window(self.context, values, lo, hi, scale)
        return CUDAImage(values, image.grid, dict(image.metadata))

    def download_image(self, image, reason='final_output'):
        return Image(self.context.download(image.data, reason), image.grid, image.metadata)

    def zero(self, grid):
        return CUDAField(zeros(self.context, (3, *grid.shape_zyx)), grid)

    def pull(self, image, grid, field=None, linear=None, nearest=False):
        """Pull image at linear(x+field(x)), using local FP32 source indices."""
        if not isinstance(image, CUDAImage):
            raise TypeError('CUDA pull requires a CUDAImage')
        field = self.zero(grid) if field is None else field
        if not isinstance(field, CUDAField):
            raise TypeError('CUDA pull requires a CUDAField')
        if not field.grid.same_geometry(grid):
            raise ValueError('Pull field/output grid mismatch')
        linear = AffineTransform.identity() if linear is None else linear
        a = linear.matrix[:3, :3]
        inverse = image.grid.lps_to_index[:3, :3]
        # Subtract physical origins in small CPU FP64 geometry before uploading.
        values = warp(self.context, image.data, field.data,
                      inverse @ a @ grid.index_to_lps[:3, :3],
                      inverse @ (linear.map_points(grid.origin) - image.grid.origin), inverse @ a, nearest)
        return CUDAImage(values, grid, image.metadata)

    def gradient(self, image):
        if not isinstance(image, CUDAImage):
            raise TypeError('CUDA gradient requires a CUDAImage')
        shift = image.grid.lps_to_index[:3, :3] @ np.diag(image.grid.spacing_xyz * .5)
        return gradient(self.context, image.data, shift, image.grid.spacing_xyz)

    def smooth_image(self, image, sigma, units='vox'):
        from fast_ants.backends.cuda.filtering import smooth_image
        return smooth_image(self.context, image, sigma, units)
