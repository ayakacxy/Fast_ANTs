"""FP64 fused physical pull and transform rasterisation kernels.

Exactly matching output/field grids use their stored voxel displacements
directly. Other geometry conversion and interpolation retain the unfused
operation order. Only independent rows are parallelised; scratch is per row.
"""

import math

import numpy as np
from numba import get_num_threads, njit, prange

from fast_ants.backends.cpu.fp64.sampling_kernels import inside
from fast_ants.backends.cpu.fp64.sampling_kernels import linear_value


@njit(cache=True, fastmath=False, inline="always")
def _indices_scalar(px, py, pz, inverse_linear, origin):
    ox, oy, oz = origin[0], origin[1], origin[2]
    qx, qy, qz = px - ox, py - oy, pz - oz
    i0 = inverse_linear[0, 0] * qx + inverse_linear[0, 1] * qy + inverse_linear[0, 2] * qz
    i1 = inverse_linear[1, 0] * qx + inverse_linear[1, 1] * qy + inverse_linear[1, 2] * qz
    i2 = inverse_linear[2, 0] * qx + inverse_linear[2, 1] * qy + inverse_linear[2, 2] * qz
    return i0, i1, i2


@njit(cache=True, fastmath=False, inline="always")
def _affine_scalar(px, py, pz, linear, center, translation):
    cx, cy, cz = center[0], center[1], center[2]
    rx, ry, rz = px - cx, py - cy, pz - cz
    ox = (cx + translation[0]) + linear[0, 0] * rx + linear[0, 1] * ry + linear[0, 2] * rz
    oy = (cy + translation[1]) + linear[1, 0] * rx + linear[1, 1] * ry + linear[1, 2] * rz
    oz = (cz + translation[2]) + linear[2, 0] * rx + linear[2, 1] * ry + linear[2, 2] * rz
    return ox, oy, oz


@njit(cache=True, fastmath=False, inline="always")
def _field_scalar(px, py, pz, field, inverse_linear, origin):
    ix, iy, iz = _indices_scalar(px, py, pz, inverse_linear, origin)
    _, nz, ny, nx = field.shape
    if inside(ix, iy, iz, nx, ny, nz):
        if 0.0 <= ix < nx - 1 and 0.0 <= iy < ny - 1 and 0.0 <= iz < nz - 1:
            x, y, z = ix, iy, iz
            x0, y0, z0 = int(ix), int(iy), int(iz)
            x1, y1, z1 = x0 + 1, y0 + 1, z0 + 1
        else:
            x = min(max(ix, 0.0), nx - 1)
            y = min(max(iy, 0.0), ny - 1)
            z = min(max(iz, 0.0), nz - 1)
            x0, y0, z0 = int(math.floor(x)), int(math.floor(y)), int(math.floor(z))
            x1, y1, z1 = min(x0 + 1, nx - 1), min(y0 + 1, ny - 1), min(z0 + 1, nz - 1)
        dx, dy, dz = x - x0, y - y0, z - z0
        a0 = field[0, z0, y0, x0] + (field[0, z0, y0, x1] - field[0, z0, y0, x0]) * dx
        b0 = field[0, z0, y1, x0] + (field[0, z0, y1, x1] - field[0, z0, y1, x0]) * dx
        c0 = field[0, z1, y0, x0] + (field[0, z1, y0, x1] - field[0, z1, y0, x0]) * dx
        d0 = field[0, z1, y1, x0] + (field[0, z1, y1, x1] - field[0, z1, y1, x0]) * dx
        lo0, hi0 = a0 + (b0 - a0) * dy, c0 + (d0 - c0) * dy
        px = px + (lo0 + (hi0 - lo0) * dz)
        a1 = field[1, z0, y0, x0] + (field[1, z0, y0, x1] - field[1, z0, y0, x0]) * dx
        b1 = field[1, z0, y1, x0] + (field[1, z0, y1, x1] - field[1, z0, y1, x0]) * dx
        c1 = field[1, z1, y0, x0] + (field[1, z1, y0, x1] - field[1, z1, y0, x0]) * dx
        d1 = field[1, z1, y1, x0] + (field[1, z1, y1, x1] - field[1, z1, y1, x0]) * dx
        lo1, hi1 = a1 + (b1 - a1) * dy, c1 + (d1 - c1) * dy
        py = py + (lo1 + (hi1 - lo1) * dz)
        a2 = field[2, z0, y0, x0] + (field[2, z0, y0, x1] - field[2, z0, y0, x0]) * dx
        b2 = field[2, z0, y1, x0] + (field[2, z0, y1, x1] - field[2, z0, y1, x0]) * dx
        c2 = field[2, z1, y0, x0] + (field[2, z1, y0, x1] - field[2, z1, y0, x0]) * dx
        d2 = field[2, z1, y1, x0] + (field[2, z1, y1, x1] - field[2, z1, y1, x0]) * dx
        lo2, hi2 = a2 + (b2 - a2) * dy, c2 + (d2 - c2) * dy
        pz = pz + (lo2 + (hi2 - lo2) * dz)
        return px, py, pz
    return px + 0.0, py + 0.0, pz + 0.0


@njit(cache=True, fastmath=False, inline="always")
def _finite_xyz(x, y, z):
    return np.isfinite(x) and np.isfinite(y) and np.isfinite(z)


@njit(cache=True, fastmath=False, inline="always")
def _map_scalar(px, py, pz, field, field_inverse, field_origin, linear, center,
                translation, mode):
    if not _finite_xyz(px, py, pz):
        return px, py, pz, False
    if mode == 1 or mode == 4:
        px, py, pz = _affine_scalar(px, py, pz, linear, center, translation)
        if not _finite_xyz(px, py, pz):
            return px, py, pz, False
    if mode >= 2:
        px, py, pz = _field_scalar(px, py, pz, field, field_inverse, field_origin)
        if not _finite_xyz(px, py, pz):
            return px, py, pz, False
    if mode == 3:
        px, py, pz = _affine_scalar(px, py, pz, linear, center, translation)
    return px, py, pz, _finite_xyz(px, py, pz)


@njit(cache=True, fastmath=False)
def _pull_row(data, output, matrix, inverse, origin, field, field_inverse,
              field_origin, linear, center, translation, mode, default,
              nearest, z, y, direct_field=False):
    nz, ny, nx = data.shape
    finite = True
    m00, m10, m20 = matrix[0, 0], matrix[1, 0], matrix[2, 0]
    base_x = matrix[0, 3] + matrix[0, 1] * y + matrix[0, 2] * z
    base_y = matrix[1, 3] + matrix[1, 1] * y + matrix[1, 2] * z
    base_z = matrix[2, 3] + matrix[2, 1] * y + matrix[2, 2] * z
    for x in range(output.shape[2]):
        px = base_x + m00 * x
        py = base_y + m10 * x
        pz = base_z + m20 * x
        if direct_field:
            mapped_finite = _finite_xyz(px, py, pz)
            if mapped_finite:
                px = px + field[0, z, y, x]
                py = py + field[1, z, y, x]
                pz = pz + field[2, z, y, x]
                mapped_finite = _finite_xyz(px, py, pz)
                if mapped_finite and mode == 3:
                    px, py, pz = _affine_scalar(px, py, pz, linear, center, translation)
                    mapped_finite = _finite_xyz(px, py, pz)
        else:
            px, py, pz, mapped_finite = _map_scalar(
                px, py, pz, field, field_inverse, field_origin, linear,
                center, translation, mode,
            )
        if not mapped_finite:
            finite = False
            output[z, y, x] = default
            continue
        i0, i1, i2 = _indices_scalar(px, py, pz, inverse, origin)
        if inside(i0, i1, i2, nx, ny, nz):
            if nearest:
                output[z, y, x] = data[int(math.floor(i2 + .5)),
                                        int(math.floor(i1 + .5)),
                                        int(math.floor(i0 + .5))]
            else:
                output[z, y, x] = linear_value(data, i0, i1, i2)
        else:
            output[z, y, x] = default
    return finite


@njit(cache=True, fastmath=False)
def _pull_serial(data, output, matrix, inverse, origin, field, field_inverse,
                 field_origin, linear, center, translation, mode, default,
                 nearest, finite, direct_field=False):
    nz, ny, nx = output.shape
    for z in range(nz):
        for y in range(ny):
            finite[z, y] = _pull_row(data, output, matrix, inverse, origin,
                                     field, field_inverse, field_origin, linear,
                                     center, translation, mode, default, nearest, z, y, direct_field)


@njit(cache=True, fastmath=False, parallel=True)
def _pull_parallel(data, output, matrix, inverse, origin, field, field_inverse,
                   field_origin, linear, center, translation, mode, default,
                   nearest, finite, direct_field=False):
    nz, ny, nx = output.shape
    for task in prange(nz * ny):
        row = np.int64(task)
        z, y = row // ny, row % ny
        finite[z, y] = _pull_row(data, output, matrix, inverse, origin,
                                 field, field_inverse, field_origin, linear,
                                 center, translation, mode, default, nearest, z, y, direct_field)


@njit(cache=True, fastmath=False)
def _field_row(output, matrix, field, field_inverse, field_origin, linear,
               center, translation, mode, z, y):
    m00, m10, m20 = matrix[0, 0], matrix[1, 0], matrix[2, 0]
    base_x = matrix[0, 3] + matrix[0, 1] * y + matrix[0, 2] * z
    base_y = matrix[1, 3] + matrix[1, 1] * y + matrix[1, 2] * z
    base_z = matrix[2, 3] + matrix[2, 1] * y + matrix[2, 2] * z
    finite = True
    for x in range(output.shape[3]):
        ox = base_x + m00 * x
        oy = base_y + m10 * x
        oz = base_z + m20 * x
        px, py, pz, ok = _map_scalar(
            ox, oy, oz, field, field_inverse, field_origin, linear,
            center, translation, mode,
        )
        if not ok:
            finite = False
        output[0, z, y, x] = px - ox
        output[1, z, y, x] = py - oy
        output[2, z, y, x] = pz - oz
    return finite


@njit(cache=True, fastmath=False)
def _field_serial(output, matrix, field, field_inverse, field_origin, linear,
                  center, translation, mode, finite):
    _, nz, ny, nx = output.shape
    for z in range(nz):
        for y in range(ny):
            finite[z, y] = _field_row(output, matrix, field, field_inverse,
                                      field_origin, linear, center, translation, mode, z, y)


@njit(cache=True, fastmath=False, parallel=True)
def _field_parallel(output, matrix, field, field_inverse, field_origin, linear,
                    center, translation, mode, finite):
    _, nz, ny, nx = output.shape
    for task in prange(nz * ny):
        row = np.int64(task)
        z, y = row // ny, row % ny
        finite[z, y] = _field_row(output, matrix, field, field_inverse,
                                  field_origin, linear, center, translation, mode, z, y)


def _field_matches_output_grid(grid, parameters):
    """Exact geometry only: tolerance-based equality cannot skip sampling."""
    field, field_inverse, field_origin, _, _, _, mode = parameters
    return (mode in (2, 3) and field.shape[1:] == grid.shape_zyx and
            np.array_equal(field_inverse, grid.lps_to_index[:3, :3]) and
            np.array_equal(field_origin, grid.origin))


def pull_image64(data, grid, inverse, origin, parameters, default, nearest):
    output = np.empty(grid.shape_zyx, dtype=data.dtype if nearest else np.float64)
    finite = np.empty(grid.shape_zyx[:2], dtype=np.bool_)
    operation = _pull_parallel if output.size >= 16384 and get_num_threads() > 1 else _pull_serial
    operation(data, output, grid.index_to_lps, inverse, origin, *parameters,
              default, nearest, finite, _field_matches_output_grid(grid, parameters))
    if not finite.all():
        raise ValueError("Points must be finite (..., 3) physical or index coordinates")
    return output


def rasterize_transform64(grid, parameters):
    output = np.empty((3, *grid.shape_zyx), dtype=np.float64)
    finite = np.empty(grid.shape_zyx[:2], dtype=np.bool_)
    operation = _field_parallel if output.size >= 16384 and get_num_threads() > 1 else _field_serial
    operation(output, grid.index_to_lps, *parameters, finite)
    if not finite.all():
        raise ValueError("Points must be finite (..., 3) physical or index coordinates")
    return output
