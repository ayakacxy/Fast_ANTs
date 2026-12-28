"""Strict CPU field operators; inversion follows ITK, NumFOCUS/Apache-2.0.

Independent rows execute in parallel; scalar reductions keep source order.
"""


import math
import numpy as np
from numba import get_num_threads, njit, prange
from fast_ants.backends.cpu.fp64.sampling_kernels import inside
from fast_ants.backends.cpu.fp64.sampling_kernels import linear_value
from fast_ants.core.arithmetic64 import fma64


@njit(cache=True, fastmath=False, inline="always")
def _component(data, c, x0, x1, y0, y1, z0, z1, dx, dy, dz):
    a0, b0 = data[c,z0,y0,x0], data[c,z0,y1,x0]
    c0, d0 = data[c,z1,y0,x0], data[c,z1,y1,x0]
    a = fma64(data[c,z0,y0,x1]-a0, dx, a0)
    b = fma64(data[c,z0,y1,x1]-b0, dx, b0)
    cc = fma64(data[c,z1,y0,x1]-c0, dx, c0)
    d = fma64(data[c,z1,y1,x1]-d0, dx, d0)
    lower, upper = fma64(b-a, dy, a), fma64(d-cc, dy, cc)
    return fma64(upper-lower, dz, lower)


@njit(cache=True, fastmath=False, inline="always")
def _vector(data, x, y, z):
    _, nz, ny, nx = data.shape
    if 0. <= x < nx - 1 and 0. <= y < ny - 1 and 0. <= z < nz - 1:
        x0,y0,z0 = int(x),int(y),int(z)
        x1,y1,z1 = x0+1,y0+1,z0+1
    else:
        x, y, z = min(max(x,0.),nx-1), min(max(y,0.),ny-1), min(max(z,0.),nz-1)
        x0,y0,z0 = int(math.floor(x)),int(math.floor(y)),int(math.floor(z))
        x1,y1,z1 = min(x0+1,nx-1),min(y0+1,ny-1),min(z0+1,nz-1)
    dx,dy,dz = x-x0,y-y0,z-z0
    return (_component(data,0,x0,x1,y0,y1,z0,z1,dx,dy,dz),
            _component(data,1,x0,x1,y0,y1,z0,z1,dx,dy,dz),
            _component(data,2,x0,x1,y0,y1,z0,z1,dx,dy,dz))


@njit(cache=True, fastmath=False)
def _compose_arrays_row(outer, inner, inner_linear, inner_origin, outer_origin, outer_inverse, world_rounding, z, y, output, valid):
    _, nz, ny, nx = inner.shape
    _, oz, oy, ox = outer.shape
    for x in range(nx):
        p0 = inner_origin[0] + inner_linear[0,0]*x + inner_linear[0,1]*y + inner_linear[0,2]*z
        u0 = inner[0,z,y,x]
        p1 = inner_origin[1] + inner_linear[1,0]*x + inner_linear[1,1]*y + inner_linear[1,2]*z
        u1 = inner[1,z,y,x]
        p2 = inner_origin[2] + inner_linear[2,0]*x + inner_linear[2,1]*y + inner_linear[2,2]*z
        u2 = inner[2,z,y,x]
        if world_rounding:
            l0 = p0 + u0 - outer_origin[0]
            l1 = p1 + u1 - outer_origin[1]
            l2 = p2 + u2 - outer_origin[2]
        else:
            l0 = inner_origin[0]-outer_origin[0]+inner_linear[0,0]*x+inner_linear[0,1]*y+inner_linear[0,2]*z+u0
            l1 = inner_origin[1]-outer_origin[1]+inner_linear[1,0]*x+inner_linear[1,1]*y+inner_linear[1,2]*z+u1
            l2 = inner_origin[2]-outer_origin[2]+inner_linear[2,0]*x+inner_linear[2,1]*y+inner_linear[2,2]*z+u2
        i0 = 0.0 + outer_inverse[0,0]*l0 + outer_inverse[0,1]*l1 + outer_inverse[0,2]*l2
        i1 = 0.0 + outer_inverse[1,0]*l0 + outer_inverse[1,1]*l1 + outer_inverse[1,2]*l2
        i2 = 0.0 + outer_inverse[2,0]*l0 + outer_inverse[2,1]*l1 + outer_inverse[2,2]*l2
        good = inside(i0,i1,i2,ox,oy,oz)
        valid[z,y,x] = good
        d0,d1,d2 = _vector(outer,i0,i1,i2) if good else (0.,0.,0.)
        if world_rounding:
            output[0,z,y,x] = p0 + u0 + d0 - p0
            output[1,z,y,x] = p1 + u1 + d1 - p1
            output[2,z,y,x] = p2 + u2 + d2 - p2
        else:
            output[0,z,y,x] = u0 + d0
            output[1,z,y,x] = u1 + d1
            output[2,z,y,x] = u2 + d2


@njit(cache=True, fastmath=False)
def _inverse_step_row(inverse, residual, norms, maximum, epsilon, enforce_boundary, z, y, output):
    _, nz, ny, nx = inverse.shape
    for x in range(nx):
        factor = 1.0
        norm = norms[z, y, x]
        if norm > epsilon * maximum:
            factor = epsilon * maximum / norm
        boundary = x == 0 or y == 0 or z == 0 or (x == nx - 1) or (y == ny - 1) or (z == nz - 1)
        for c in range(3):
            value = inverse[c, z, y, x] - residual[c, z, y, x] * factor * epsilon
            output[c, z, y, x] = 0.0 if enforce_boundary and boundary else value


@njit(cache=True, fastmath=False)
def _jacobian_determinants_row(field, inverse_linear, z, y, output):
    _, nz, ny, nx = field.shape
    i00, i01, i02 = inverse_linear[0, 0], inverse_linear[0, 1], inverse_linear[0, 2]
    i10, i11, i12 = inverse_linear[1, 0], inverse_linear[1, 1], inverse_linear[1, 2]
    i20, i21, i22 = inverse_linear[2, 0], inverse_linear[2, 1], inverse_linear[2, 2]
    ylo, yhi = max(y - 1, 0), min(y + 1, ny - 1)
    zlo, zhi = max(z - 1, 0), min(z + 1, nz - 1)
    inv_dy = 1.0 / (yhi - ylo) if yhi != ylo else 0.0
    inv_dz = 1.0 / (zhi - zlo) if zhi != zlo else 0.0
    for x in range(nx):
        xlo, xhi = max(x - 1, 0), min(x + 1, nx - 1)
        if xhi != xlo:
            dx_den = float(xhi - xlo)
            d00 = (field[0, z, y, xhi] - field[0, z, y, xlo]) / dx_den
            d10 = (field[1, z, y, xhi] - field[1, z, y, xlo]) / dx_den
            d20 = (field[2, z, y, xhi] - field[2, z, y, xlo]) / dx_den
        else:
            d00 = d10 = d20 = 0.0
        if yhi != ylo:
            dy_den = float(yhi - ylo)
            d01 = (field[0, z, yhi, x] - field[0, z, ylo, x]) / dy_den
            d11 = (field[1, z, yhi, x] - field[1, z, ylo, x]) / dy_den
            d21 = (field[2, z, yhi, x] - field[2, z, ylo, x]) / dy_den
        else:
            d01 = d11 = d21 = 0.0
        if zhi != zlo:
            dz_den = float(zhi - zlo)
            d02 = (field[0, zhi, y, x] - field[0, zlo, y, x]) / dz_den
            d12 = (field[1, zhi, y, x] - field[1, zlo, y, x]) / dz_den
            d22 = (field[2, zhi, y, x] - field[2, zlo, y, x]) / dz_den
        else:
            d02 = d12 = d22 = 0.0
        j00 = d00 * i00 + d01 * i10 + d02 * i20 + 1.0
        j01 = d00 * i01 + d01 * i11 + d02 * i21
        j02 = d00 * i02 + d01 * i12 + d02 * i22
        j10 = d10 * i00 + d11 * i10 + d12 * i20
        j11 = d10 * i01 + d11 * i11 + d12 * i21 + 1.0
        j12 = d10 * i02 + d11 * i12 + d12 * i22
        j20 = d20 * i00 + d21 * i10 + d22 * i20
        j21 = d20 * i01 + d21 * i11 + d22 * i21
        j22 = d20 * i02 + d21 * i12 + d22 * i22 + 1.0
        output[z, y, x] = (
            j00 * (j11 * j22 - j12 * j21)
            - j01 * (j10 * j22 - j12 * j20)
            + j02 * (j10 * j21 - j11 * j20)
        )



@njit(cache=True, fastmath=False, parallel=True)
def _compose_arrays_work(outer, inner, inner_linear, inner_origin, outer_origin, outer_inverse, world_rounding, use_parallel):
    _, nz, ny, nx = inner.shape
    output = np.empty(inner.shape, dtype=np.float64)
    valid = np.empty((nz, ny, nx), dtype=np.bool_)
    if not use_parallel:
        for row in range(nz*ny):
            _compose_arrays_row(outer, inner, inner_linear, inner_origin, outer_origin, outer_inverse, world_rounding, row//ny, row%ny, output, valid)
    else:
        for task in prange(nz*ny):
            row = np.int64(task)
            _compose_arrays_row(outer, inner, inner_linear, inner_origin, outer_origin, outer_inverse, world_rounding, row//ny, row%ny, output, valid)
    return output, valid


@njit(cache=True, fastmath=False, parallel=True)
def _multiply_field_work(values, factor, use_parallel):
    output = np.empty(values.shape, dtype=np.float64)
    src, dst = values.ravel(), output.ravel()
    if not use_parallel:
        for i in range(values.size):
            dst[i] = src[i]*factor
    else:
        for i in prange(values.size):
            dst[i] = src[i]*factor
    return output


@njit(cache=True, fastmath=False)
def _norm_row(residual, spacing, z, y, norms):
    for x in range(residual.shape[3]):
        value = 0.0
        for c in range(3):
            component = residual[c, z, y, x]/spacing[c]
            value += component*component
        norms[z, y, x] = math.sqrt(value)


@njit(cache=True, fastmath=False, parallel=True)
def _scaled_residual_norms_work(residual, spacing, use_parallel):
    _, nz, ny, nx = residual.shape
    norms = np.empty((nz, ny, nx), dtype=np.float64)
    if not use_parallel:
        for row in range(nz*ny):
            _norm_row(residual, spacing, row//ny, row%ny, norms)
    else:
        for task in prange(nz*ny):
            row = np.int64(task)
            _norm_row(residual, spacing, row//ny, row%ny, norms)
    # This loop intentionally stays serial, including its original max semantics.
    values = norms.ravel()
    total, maximum = 0.0, 0.0
    for i in range(values.size):
        total += values[i]
        maximum = max(maximum, values[i])
    return norms, total/(nz*ny*nx), maximum


@njit(cache=True, fastmath=False, parallel=True)
def _inverse_step_work(inverse, residual, norms, maximum, epsilon, enforce_boundary, use_parallel):
    _, nz, ny, nx = inverse.shape
    output = np.empty(inverse.shape, dtype=np.float64)
    if not use_parallel:
        for row in range(nz*ny):
            _inverse_step_row(inverse, residual, norms, maximum, epsilon, enforce_boundary, row//ny, row%ny, output)
    else:
        for task in prange(nz*ny):
            row = np.int64(task)
            _inverse_step_row(inverse, residual, norms, maximum, epsilon, enforce_boundary, row//ny, row%ny, output)
    return output


@njit(cache=True, fastmath=False, parallel=True)
def _jacobian_determinants_work(field, inverse_linear, use_parallel):
    _, nz, ny, nx = field.shape
    output = np.empty((nz, ny, nx), dtype=np.float64)
    if not use_parallel:
        for row in range(nz*ny):
            _jacobian_determinants_row(field, inverse_linear, row//ny, row%ny, output)
    else:
        for task in prange(nz*ny):
            row = np.int64(task)
            _jacobian_determinants_row(field, inverse_linear, row//ny, row%ny, output)
    return output


# Keep runtime thread-pool queries outside compiled code: Numba marks functions
# referencing this dynamic runtime address uncacheable on the supported runtime.
def compose_arrays(outer, inner, inner_linear, inner_origin, outer_origin, outer_inverse, world_rounding):
    parallel = inner.size >= 49152 and get_num_threads() > 1
    return _compose_arrays_work(outer, inner, inner_linear, inner_origin, outer_origin, outer_inverse, world_rounding, parallel)


def multiply_field(values, factor):
    return _multiply_field_work(values, factor, values.size >= 49152 and get_num_threads() > 1)


def scaled_residual_norms(residual, spacing):
    return _scaled_residual_norms_work(residual, spacing, residual.size >= 49152 and get_num_threads() > 1)


def inverse_step(inverse, residual, norms, maximum, epsilon, enforce_boundary):
    parallel = inverse.size >= 49152 and get_num_threads() > 1
    return _inverse_step_work(inverse, residual, norms, maximum, epsilon, enforce_boundary, parallel)


def jacobian_determinants(field, inverse_linear):
    return _jacobian_determinants_work(field, inverse_linear, field.size >= 49152 and get_num_threads() > 1)


@njit(cache=True, fastmath=False)
def _inversion_residual_row(outer, inner, linear, origin, inverse_linear,
                            spacing, residual, norms, store_residual, z, y):
    """Compose in world coordinates and immediately consume each component.

    Unlike public composition, inversion does not need a support mask. The
    expressions match _compose_arrays_row(world_rounding=True) and _norm_row.
    """
    _, oz, oy, ox = outer.shape
    finite = True
    for x in range(inner.shape[3]):
        p0 = origin[0]+linear[0,0]*x+linear[0,1]*y+linear[0,2]*z
        u0 = inner[0,z,y,x]
        l0 = p0+u0-origin[0]
        p1 = origin[1]+linear[1,0]*x+linear[1,1]*y+linear[1,2]*z
        u1 = inner[1,z,y,x]
        l1 = p1+u1-origin[1]
        p2 = origin[2]+linear[2,0]*x+linear[2,1]*y+linear[2,2]*z
        u2 = inner[2,z,y,x]
        l2 = p2+u2-origin[2]
        i0 = 0.0 + inverse_linear[0,0]*l0 + inverse_linear[0,1]*l1 + inverse_linear[0,2]*l2
        i1 = 0.0 + inverse_linear[1,0]*l0 + inverse_linear[1,1]*l1 + inverse_linear[1,2]*l2
        i2 = 0.0 + inverse_linear[2,0]*l0 + inverse_linear[2,1]*l1 + inverse_linear[2,2]*l2
        good = inside(i0,i1,i2,ox,oy,oz)
        d0,d1,d2 = _vector(outer,i0,i1,i2) if good else (0.,0.,0.)
        v0 = p0+u0+d0-p0
        v1 = p1+u1+d1-p1
        v2 = p2+u2+d2-p2
        if store_residual:
            residual[0,z,y,x] = v0
            residual[1,z,y,x] = v1
            residual[2,z,y,x] = v2
        if not (math.isfinite(v0) and math.isfinite(v1) and math.isfinite(v2)):
            finite = False
        q0 = v0/spacing[0]
        q1 = v1/spacing[1]
        q2 = v2/spacing[2]
        norms[z,y,x] = math.sqrt(0.0 + q0*q0 + q1*q1 + q2*q2)
    return finite


@njit(cache=True, fastmath=False, inline="always")
def _component_packed(data, c, x0, x1, y0, y1, z0, z1, dx, dy, dz):
    a0, b0 = data[z0,y0,x0,c], data[z0,y1,x0,c]
    c0, d0 = data[z1,y0,x0,c], data[z1,y1,x0,c]
    a = fma64(data[z0,y0,x1,c]-a0, dx, a0)
    b = fma64(data[z0,y1,x1,c]-b0, dx, b0)
    cc = fma64(data[z1,y0,x1,c]-c0, dx, c0)
    d = fma64(data[z1,y1,x1,c]-d0, dx, d0)
    lower, upper = fma64(b-a, dy, a), fma64(d-cc, dy, cc)
    return fma64(upper-lower, dz, lower)


@njit(cache=True, fastmath=False, inline="always")
def _vector_packed(data, x, y, z):
    nz, ny, nx, _ = data.shape
    if 0. <= x < nx - 1 and 0. <= y < ny - 1 and 0. <= z < nz - 1:
        x0,y0,z0 = int(x),int(y),int(z)
        x1,y1,z1 = x0+1,y0+1,z0+1
    else:
        x, y, z = min(max(x,0.),nx-1), min(max(y,0.),ny-1), min(max(z,0.),nz-1)
        x0,y0,z0 = int(math.floor(x)),int(math.floor(y)),int(math.floor(z))
        x1,y1,z1 = min(x0+1,nx-1),min(y0+1,ny-1),min(z0+1,nz-1)
    dx,dy,dz = x-x0,y-y0,z-z0
    return (_component_packed(data,0,x0,x1,y0,y1,z0,z1,dx,dy,dz),
            _component_packed(data,1,x0,x1,y0,y1,z0,z1,dx,dy,dz),
            _component_packed(data,2,x0,x1,y0,y1,z0,z1,dx,dy,dz))


@njit(cache=True, fastmath=False)
def _inversion_residual_packed_row(outer, inner, linear, origin, inverse_linear,
                            spacing, residual, norms, store_residual, z, y):
    """Compose in world coordinates and immediately consume each component.

    Unlike public composition, inversion does not need a support mask. The
    expressions match _compose_arrays_row(world_rounding=True) and _norm_row.
    """
    oz, oy, ox, _ = outer.shape
    finite = True
    for x in range(inner.shape[3]):
        p0 = origin[0]+linear[0,0]*x+linear[0,1]*y+linear[0,2]*z
        u0 = inner[0,z,y,x]
        l0 = p0+u0-origin[0]
        p1 = origin[1]+linear[1,0]*x+linear[1,1]*y+linear[1,2]*z
        u1 = inner[1,z,y,x]
        l1 = p1+u1-origin[1]
        p2 = origin[2]+linear[2,0]*x+linear[2,1]*y+linear[2,2]*z
        u2 = inner[2,z,y,x]
        l2 = p2+u2-origin[2]
        i0 = 0.0 + inverse_linear[0,0]*l0 + inverse_linear[0,1]*l1 + inverse_linear[0,2]*l2
        i1 = 0.0 + inverse_linear[1,0]*l0 + inverse_linear[1,1]*l1 + inverse_linear[1,2]*l2
        i2 = 0.0 + inverse_linear[2,0]*l0 + inverse_linear[2,1]*l1 + inverse_linear[2,2]*l2
        good = inside(i0,i1,i2,ox,oy,oz)
        d0,d1,d2 = _vector_packed(outer,i0,i1,i2) if good else (0.,0.,0.)
        v0 = p0+u0+d0-p0
        v1 = p1+u1+d1-p1
        v2 = p2+u2+d2-p2
        if store_residual:
            residual[0,z,y,x] = v0
            residual[1,z,y,x] = v1
            residual[2,z,y,x] = v2
        if not (math.isfinite(v0) and math.isfinite(v1) and math.isfinite(v2)):
            finite = False
        q0 = v0/spacing[0]
        q1 = v1/spacing[1]
        q2 = v2/spacing[2]
        norms[z,y,x] = math.sqrt(0.0 + q0*q0 + q1*q1 + q2*q2)
    return finite


@njit(cache=True, fastmath=False, parallel=True)
def _inversion_residual_into(outer, inner, linear, origin, inverse_linear,
                             spacing, residual, norms, finite, store_residual, use_parallel, packed=False):
    _, nz, ny, nx = inner.shape
    if packed:
        for task in prange(nz*ny):
            row=np.int64(task)
            finite[row//ny,row%ny]=_inversion_residual_packed_row(outer,inner,linear,origin,inverse_linear,spacing,residual,norms,store_residual,row//ny,row%ny)
    elif not use_parallel:
        for row in range(nz * ny):
            finite[row // ny, row % ny] = _inversion_residual_row(
                outer, inner, linear, origin, inverse_linear, spacing,
                residual, norms, store_residual, row // ny, row % ny)
    else:
        for task in prange(nz * ny):
            row = np.int64(task)
            finite[row // ny, row % ny] = _inversion_residual_row(
                outer, inner, linear, origin, inverse_linear, spacing,
                residual, norms, store_residual, row // ny, row % ny)
    # Keep the original ravelled z/y/x total and max order. Norm overflow is
    # permitted just as before; only nonfinite displacement values are errors.
    values = norms.ravel()
    total, maximum = 0.0, 0.0
    for i in range(values.size):
        total += values[i]
        maximum = max(maximum, values[i])
    return residual, norms, total / (nz * ny * nx), maximum, finite


@njit(cache=True, fastmath=False)
def _inversion_residual_work(outer, inner, linear, origin, inverse_linear,
                             spacing, store_residual, use_parallel):
    _,nz,ny,nx=inner.shape
    residual=np.empty(inner.shape if store_residual else (3,0,0,0),np.float64)
    norms=np.empty((nz,ny,nx),np.float64)
    finite=np.empty((nz,ny),np.bool_)
    return _inversion_residual_into(outer,inner,linear,origin,inverse_linear,
        spacing,residual,norms,finite,store_residual,use_parallel)


@njit(cache=True, fastmath=False)
def _inversion_update_row(inverse, residual, norms, maximum, epsilon,
                          enforce_boundary, z, y, output):
    _, nz, ny, nx = inverse.shape
    finite = True
    for x in range(nx):
        factor = 1.0
        norm = norms[z, y, x]
        if norm > epsilon * maximum:
            factor = epsilon * maximum / norm
        boundary = x == 0 or y == 0 or z == 0 or (x == nx - 1) or (y == ny - 1) or (z == nz - 1)
        for c in range(3):
            value = inverse[c, z, y, x] - residual[c, z, y, x] * factor * epsilon
            value = 0.0 if enforce_boundary and boundary else value
            output[c, z, y, x] = value
            if not math.isfinite(value):
                finite = False
    return finite


@njit(cache=True, fastmath=False, parallel=True)
def _inversion_update_into(inverse, residual, norms, maximum, epsilon,
                           enforce_boundary, output, finite, use_parallel):
    _, nz, ny, nx = inverse.shape
    if not use_parallel:
        for row in range(nz * ny):
            finite[row // ny, row % ny] = _inversion_update_row(
                inverse, residual, norms, maximum, epsilon, enforce_boundary,
                row // ny, row % ny, output)
    else:
        for task in prange(nz * ny):
            row = np.int64(task)
            finite[row // ny, row % ny] = _inversion_update_row(
                inverse, residual, norms, maximum, epsilon, enforce_boundary,
                row // ny, row % ny, output)
    return output, finite


@njit(cache=True, fastmath=False)
def _inversion_update_work(inverse, residual, norms, maximum, epsilon,
                           enforce_boundary, use_parallel):
    output=np.empty(inverse.shape,np.float64)
    finite=np.empty(inverse.shape[1:3],np.bool_)
    return _inversion_update_into(inverse,residual,norms,maximum,epsilon,
        enforce_boundary,output,finite,use_parallel)


def _inversion_residual(outer, inner, linear, origin, inverse_linear, spacing, store_residual=True):
    """Private inverse-only path; public compose_fields retains its contract."""
    residual, norms, mean, maximum, finite = _inversion_residual_work(
        outer, inner, linear, origin, inverse_linear, spacing, bool(store_residual),
        inner.size >= 49152 and get_num_threads() > 1)
    if not finite.all():
        raise ValueError("Displacement field must be finite")
    return residual, norms, mean, maximum


def _inversion_update(inverse, residual, norms, maximum, epsilon, enforce_boundary):
    output, finite = _inversion_update_work(
        inverse, residual, norms, maximum, epsilon, enforce_boundary,
        inverse.size >= 49152 and get_num_threads() > 1)
    if not finite.all():
        raise ValueError("Displacement field must be finite")
    return output


@njit(cache=True,fastmath=False,parallel=True)
def compose_arrays_into(outer,inner,inner_linear,inner_origin,outer_origin,outer_inverse,
                        world_rounding,output,valid,use_parallel):
    _,nz,ny,nx=inner.shape
    if use_parallel:
        for task in prange(nz*ny):
            row=np.int64(task)
            _compose_arrays_row(outer,inner,inner_linear,inner_origin,outer_origin,outer_inverse,world_rounding,row//ny,row%ny,output,valid)
    else:
        for row in range(nz*ny):
            _compose_arrays_row(outer,inner,inner_linear,inner_origin,outer_origin,outer_inverse,world_rounding,row//ny,row%ny,output,valid)
    return output,valid


@njit(cache=True,fastmath=False,parallel=True)
def multiply_field_inplace(values,factor,use_parallel):
    flat=values.ravel()
    if use_parallel:
        for i in prange(flat.size):flat[i]=flat[i]*factor
    else:
        for i in range(flat.size):flat[i]=flat[i]*factor
    return values


@njit(cache=True,fastmath=False,parallel=True)
def pack_field_into(values,packed):
    _,nz,ny,nx=values.shape
    for task in prange(nz*ny):
        row=np.int64(task)
        z,y=row//ny,row%ny
        for x in range(nx):
            for c in range(3):packed[z,y,x,c]=values[c,z,y,x]
    return packed


@njit(cache=True, fastmath=False, error_model="numpy")
def _inversion_update_nonorm_row(inverse, residual, sx, sy, sz, limit, use_fast, inv0, inv1, inv2, bsq,
                                 epsilon, enforce_boundary, z, y, output):
    _, nz, ny, nx = inverse.shape
    finite = True
    boundary_yz = y == 0 or z == 0 or (y == ny - 1) or (z == nz - 1)
    for x in range(nx):
        if enforce_boundary and (boundary_yz or x == 0 or x == nx - 1):
            output[0, z, y, x] = 0.0
            output[1, z, y, x] = 0.0
            output[2, z, y, x] = 0.0
        else:
            v0 = residual[0, z, y, x]
            v1 = residual[1, z, y, x]
            v2 = residual[2, z, y, x]
            factor = 1.0
            skip = False
            if use_fast:
                q0, q1, q2 = v0 * inv0, v1 * inv1, v2 * inv2
                if q0 * q0 + q1 * q1 + q2 * q2 < bsq:
                    skip = True
            if not skip:
                q0, q1, q2 = v0 / sx, v1 / sy, v2 / sz
                norm = math.sqrt(q0 * q0 + q1 * q1 + q2 * q2)
                factor = limit / norm if norm > limit else 1.0
            scale = factor * epsilon
            o0 = inverse[0, z, y, x] - v0 * scale
            o1 = inverse[1, z, y, x] - v1 * scale
            o2 = inverse[2, z, y, x] - v2 * scale
            output[0, z, y, x] = o0
            output[1, z, y, x] = o1
            output[2, z, y, x] = o2
            if not (math.isfinite(o0) and math.isfinite(o1) and math.isfinite(o2)):
                finite = False
    return finite


@njit(cache=True, fastmath=False, error_model="numpy", parallel=True)
def _inversion_update_nonorm_into(inverse, residual, spacing, maximum, epsilon,
                                  enforce_boundary, output, finite, use_parallel):
    _, nz, ny, nx = inverse.shape
    sx, sy, sz = spacing[0], spacing[1], spacing[2]
    limit = epsilon * maximum
    use_fast = False
    inv0 = inv1 = inv2 = bsq = 0.0
    if (math.isfinite(sx) and math.isfinite(sy) and math.isfinite(sz)
            and 1e-100 <= sx <= 1e100 and 1e-100 <= sy <= 1e100 and 1e-100 <= sz <= 1e100
            and math.isfinite(limit) and 1e-100 <= limit <= 1e100):
        inv0 = 1.0 / sx; inv1 = 1.0 / sy; inv2 = 1.0 / sz
        b = limit * 0.999999999
        bsq = b * b
        if math.isfinite(inv0) and math.isfinite(inv1) and math.isfinite(inv2) and math.isfinite(bsq) and bsq > 0.0:
            use_fast = True
    if not use_parallel:
        for row in range(nz * ny):
            finite[row // ny, row % ny] = _inversion_update_nonorm_row(
                inverse, residual, sx, sy, sz, limit, use_fast, inv0, inv1, inv2, bsq,
                epsilon, enforce_boundary, row // ny, row % ny, output)
    else:
        for task in prange(nz * ny):
            row = np.int64(task)
            finite[row // ny, row % ny] = _inversion_update_nonorm_row(
                inverse, residual, sx, sy, sz, limit, use_fast, inv0, inv1, inv2, bsq,
                epsilon, enforce_boundary, row // ny, row % ny, output)
    return output, finite


@njit(cache=True, fastmath=False, inline="always")
def _component_scaled(data, scale, c, x0, x1, y0, y1, z0, z1, dx, dy, dz):
    a0, b0 = data[c, z0, y0, x0] * scale, data[c, z0, y1, x0] * scale
    c0, d0 = data[c, z1, y0, x0] * scale, data[c, z1, y1, x0] * scale
    a = fma64(data[c, z0, y0, x1] * scale - a0, dx, a0)
    b = fma64(data[c, z0, y1, x1] * scale - b0, dx, b0)
    cc = fma64(data[c, z1, y0, x1] * scale - c0, dx, c0)
    d = fma64(data[c, z1, y1, x1] * scale - d0, dx, d0)
    lower, upper = fma64(b - a, dy, a), fma64(d - cc, dy, cc)
    return fma64(upper - lower, dz, lower)


@njit(cache=True, fastmath=False, inline="always")
def _vector_scaled(data, scale, x, y, z):
    _, nz, ny, nx = data.shape
    x, y, z = min(max(x, 0.), nx - 1), min(max(y, 0.), ny - 1), min(max(z, 0.), nz - 1)
    x0, y0, z0 = int(math.floor(x)), int(math.floor(y)), int(math.floor(z))
    x1, y1, z1 = min(x0 + 1, nx - 1), min(y0 + 1, ny - 1), min(z0 + 1, nz - 1)
    dx, dy, dz = x - x0, y - y0, z - z0
    return (_component_scaled(data, scale, 0, x0, x1, y0, y1, z0, z1, dx, dy, dz),
            _component_scaled(data, scale, 1, x0, x1, y0, y1, z0, z1, dx, dy, dz),
            _component_scaled(data, scale, 2, x0, x1, y0, y1, z0, z1, dx, dy, dz))


@njit(cache=True, fastmath=False)
def _scaled_compose_arrays_row(outer, outer_scale, inner, inner_linear, inner_origin,
                               outer_origin, outer_inverse, world_rounding, z, y, output, valid):
    _, nz, ny, nx = inner.shape
    _, oz, oy, ox = outer.shape
    il00, il01, il02 = inner_linear[0, 0], inner_linear[0, 1], inner_linear[0, 2]
    il10, il11, il12 = inner_linear[1, 0], inner_linear[1, 1], inner_linear[1, 2]
    il20, il21, il22 = inner_linear[2, 0], inner_linear[2, 1], inner_linear[2, 2]
    oi00, oi01, oi02 = outer_inverse[0, 0], outer_inverse[0, 1], outer_inverse[0, 2]
    oi10, oi11, oi12 = outer_inverse[1, 0], outer_inverse[1, 1], outer_inverse[1, 2]
    oi20, oi21, oi22 = outer_inverse[2, 0], outer_inverse[2, 1], outer_inverse[2, 2]
    io0, io1, io2 = inner_origin[0], inner_origin[1], inner_origin[2]
    oo0, oo1, oo2 = outer_origin[0], outer_origin[1], outer_origin[2]
    py0 = io0 + il01 * y + il02 * z
    py1 = io1 + il11 * y + il12 * z
    py2 = io2 + il21 * y + il22 * z
    for x in range(nx):
        p0 = py0 + il00 * x
        u0 = inner[0, z, y, x]
        p1 = py1 + il10 * x
        u1 = inner[1, z, y, x]
        p2 = py2 + il20 * x
        u2 = inner[2, z, y, x]
        if world_rounding:
            l0 = p0 + u0 - oo0
            l1 = p1 + u1 - oo1
            l2 = p2 + u2 - oo2
        else:
            l0 = (io0 - oo0) + il00 * x + il01 * y + il02 * z + u0
            l1 = (io1 - oo1) + il10 * x + il11 * y + il12 * z + u1
            l2 = (io2 - oo2) + il20 * x + il21 * y + il22 * z + u2
        i0 = 0.0 + oi00 * l0 + oi01 * l1 + oi02 * l2
        i1 = 0.0 + oi10 * l0 + oi11 * l1 + oi12 * l2
        i2 = 0.0 + oi20 * l0 + oi21 * l1 + oi22 * l2
        good = inside(i0, i1, i2, ox, oy, oz)
        valid[z, y, x] = good
        if good:
            d0, d1, d2 = _vector_scaled(outer, outer_scale, i0, i1, i2)
        else:
            d0, d1, d2 = 0.0, 0.0, 0.0
        if world_rounding:
            output[0, z, y, x] = p0 + u0 + d0 - p0
            output[1, z, y, x] = p1 + u1 + d1 - p1
            output[2, z, y, x] = p2 + u2 + d2 - p2
        else:
            output[0, z, y, x] = u0 + d0
            output[1, z, y, x] = u1 + d1
            output[2, z, y, x] = u2 + d2


@njit(cache=True, fastmath=False, error_model="numpy", inline="always")
def _scaled_trilin_interior64(o0, o1, o2, b00, oy_ox, ox, dx, dy, dz, scale):
    b01 = b00 + ox
    b10 = b00 + oy_ox
    b11 = b10 + ox

    a0 = o0[b00] * scale; b0 = o0[b01] * scale; c0 = o0[b10] * scale; d0 = o0[b11] * scale
    a = fma64(o0[b00 + 1] * scale - a0, dx, a0)
    b = fma64(o0[b01 + 1] * scale - b0, dx, b0)
    cc = fma64(o0[b10 + 1] * scale - c0, dx, c0)
    d = fma64(o0[b11 + 1] * scale - d0, dx, d0)
    lo, hi = fma64(b - a, dy, a), fma64(d - cc, dy, cc)
    r0 = fma64(hi - lo, dz, lo)

    a0 = o1[b00] * scale; b0 = o1[b01] * scale; c0 = o1[b10] * scale; d0 = o1[b11] * scale
    a = fma64(o1[b00 + 1] * scale - a0, dx, a0)
    b = fma64(o1[b01 + 1] * scale - b0, dx, b0)
    cc = fma64(o1[b10 + 1] * scale - c0, dx, c0)
    d = fma64(o1[b11 + 1] * scale - d0, dx, d0)
    lo, hi = fma64(b - a, dy, a), fma64(d - cc, dy, cc)
    r1 = fma64(hi - lo, dz, lo)

    a0 = o2[b00] * scale; b0 = o2[b01] * scale; c0 = o2[b10] * scale; d0 = o2[b11] * scale
    a = fma64(o2[b00 + 1] * scale - a0, dx, a0)
    b = fma64(o2[b01 + 1] * scale - b0, dx, b0)
    cc = fma64(o2[b10 + 1] * scale - c0, dx, c0)
    d = fma64(o2[b11 + 1] * scale - d0, dx, d0)
    lo, hi = fma64(b - a, dy, a), fma64(d - cc, dy, cc)
    r2 = fma64(hi - lo, dz, lo)
    return r0, r1, r2


@njit(cache=True, fastmath=False, error_model="numpy", parallel=True)
def scaled_compose_arrays_into(outer, outer_scale, inner, inner_linear, inner_origin,
                               outer_origin, outer_inverse, world_rounding, output, valid,
                               use_parallel, write_valid=True):
    _, nz, ny, nx = inner.shape
    _, oz, oy, ox = outer.shape
    if nz == 0 or ny == 0 or nx == 0:
        return output, valid
    o0 = outer[0].reshape(-1); o1 = outer[1].reshape(-1); o2 = outer[2].reshape(-1)
    oy_ox = np.int64(oy) * np.int64(ox)
    ox_m1 = float(ox - 1); oy_m1 = float(oy - 1); oz_m1 = float(oz - 1)
    il00, il01, il02 = inner_linear[0, 0], inner_linear[0, 1], inner_linear[0, 2]
    il10, il11, il12 = inner_linear[1, 0], inner_linear[1, 1], inner_linear[1, 2]
    il20, il21, il22 = inner_linear[2, 0], inner_linear[2, 1], inner_linear[2, 2]
    oi00, oi01, oi02 = outer_inverse[0, 0], outer_inverse[0, 1], outer_inverse[0, 2]
    oi10, oi11, oi12 = outer_inverse[1, 0], outer_inverse[1, 1], outer_inverse[1, 2]
    oi20, oi21, oi22 = outer_inverse[2, 0], outer_inverse[2, 1], outer_inverse[2, 2]
    io0, io1, io2 = inner_origin[0], inner_origin[1], inner_origin[2]
    oo0, oo1, oo2 = outer_origin[0], outer_origin[1], outer_origin[2]
    di0 = io0 - oo0; di1 = io1 - oo1; di2 = io2 - oo2
    if use_parallel:
        for task in prange(nz):
            z = np.int64(task)
            b00_r = np.empty(nx, np.int64)
            dx_r = np.empty(nx, np.float64)
            dy_r = np.empty(nx, np.float64)
            dz_r = np.empty(nx, np.float64)
            for y in range(ny):
                py0 = io0 + il01 * y + il02 * z
                py1 = io1 + il11 * y + il12 * z
                py2 = io2 + il21 * y + il22 * z
                all_int = True
                for x in range(nx):
                    p0 = py0 + il00 * x; u0 = inner[0, z, y, x]
                    p1 = py1 + il10 * x; u1 = inner[1, z, y, x]
                    p2 = py2 + il20 * x; u2 = inner[2, z, y, x]
                    if world_rounding:
                        l0 = p0 + u0 - oo0; l1 = p1 + u1 - oo1; l2 = p2 + u2 - oo2
                    else:
                        l0 = di0 + il00 * x + il01 * y + il02 * z + u0
                        l1 = di1 + il10 * x + il11 * y + il12 * z + u1
                        l2 = di2 + il20 * x + il21 * y + il22 * z + u2
                    i0 = 0.0 + oi00 * l0 + oi01 * l1 + oi02 * l2
                    i1 = 0.0 + oi10 * l0 + oi11 * l1 + oi12 * l2
                    i2 = 0.0 + oi20 * l0 + oi21 * l1 + oi22 * l2
                    if 0.0 <= i0 < ox_m1 and 0.0 <= i1 < oy_m1 and 0.0 <= i2 < oz_m1:
                        x0 = int(i0); y0 = int(i1); z0 = int(i2)
                        b00_r[x] = np.int64(z0) * oy_ox + np.int64(y0) * ox + np.int64(x0)
                        dx_r[x] = i0 - x0; dy_r[x] = i1 - y0; dz_r[x] = i2 - z0
                        if write_valid:
                            valid[z, y, x] = True
                    else:
                        all_int = False
                        b00_r[x] = -1
                        dx_r[x] = i0; dy_r[x] = i1; dz_r[x] = i2
                if all_int:
                    for c in range(3):
                        oc = o0 if c == 0 else (o1 if c == 1 else o2)
                        pyc = py0 if c == 0 else (py1 if c == 1 else py2)
                        ilc = il00 if c == 0 else (il10 if c == 1 else il20)
                        for x in range(nx):
                            b00 = b00_r[x]; b01 = b00 + ox; b10 = b00 + oy_ox; b11 = b10 + ox
                            dx = dx_r[x]; dy = dy_r[x]; dz = dz_r[x]
                            a0 = oc[b00] * outer_scale; b0 = oc[b01] * outer_scale
                            c0 = oc[b10] * outer_scale; d0 = oc[b11] * outer_scale
                            a = fma64(oc[b00 + 1] * outer_scale - a0, dx, a0)
                            b = fma64(oc[b01 + 1] * outer_scale - b0, dx, b0)
                            cc = fma64(oc[b10 + 1] * outer_scale - c0, dx, c0)
                            d = fma64(oc[b11 + 1] * outer_scale - d0, dx, d0)
                            lo, hi = fma64(b - a, dy, a), fma64(d - cc, dy, cc)
                            dv = fma64(hi - lo, dz, lo)
                            u = inner[c, z, y, x]
                            if world_rounding:
                                pc = pyc + ilc * x
                                output[c, z, y, x] = pc + u + dv - pc
                            else:
                                output[c, z, y, x] = u + dv
                else:
                    for x in range(nx):
                        b00 = b00_r[x]
                        if b00 >= 0:
                            b01 = b00 + ox; b10 = b00 + oy_ox; b11 = b10 + ox
                            dx = dx_r[x]; dy = dy_r[x]; dz = dz_r[x]
                            for c in range(3):
                                oc = o0 if c == 0 else (o1 if c == 1 else o2)
                                a0 = oc[b00] * outer_scale; b0 = oc[b01] * outer_scale
                                c0 = oc[b10] * outer_scale; d0 = oc[b11] * outer_scale
                                a = fma64(oc[b00 + 1] * outer_scale - a0, dx, a0)
                                b = fma64(oc[b01 + 1] * outer_scale - b0, dx, b0)
                                cc = fma64(oc[b10 + 1] * outer_scale - c0, dx, c0)
                                d = fma64(oc[b11 + 1] * outer_scale - d0, dx, d0)
                                lo, hi = fma64(b - a, dy, a), fma64(d - cc, dy, cc)
                                dv = fma64(hi - lo, dz, lo)
                                u = inner[c, z, y, x]
                                if world_rounding:
                                    pc = (py0 + il00 * x) if c == 0 else ((py1 + il10 * x) if c == 1 else (py2 + il20 * x))
                                    output[c, z, y, x] = pc + u + dv - pc
                                else:
                                    output[c, z, y, x] = u + dv
                        else:
                            i0 = dx_r[x]; i1 = dy_r[x]; i2 = dz_r[x]
                            if inside(i0, i1, i2, ox, oy, oz):
                                good = True
                                d0, d1, d2 = _vector_scaled(outer, outer_scale, i0, i1, i2)
                            else:
                                good = False
                                d0, d1, d2 = 0.0, 0.0, 0.0
                            if write_valid:
                                valid[z, y, x] = good
                            if world_rounding:
                                p0 = py0 + il00 * x; p1 = py1 + il10 * x; p2 = py2 + il20 * x
                                output[0, z, y, x] = p0 + inner[0, z, y, x] + d0 - p0
                                output[1, z, y, x] = p1 + inner[1, z, y, x] + d1 - p1
                                output[2, z, y, x] = p2 + inner[2, z, y, x] + d2 - p2
                            else:
                                output[0, z, y, x] = inner[0, z, y, x] + d0
                                output[1, z, y, x] = inner[1, z, y, x] + d1
                                output[2, z, y, x] = inner[2, z, y, x] + d2
    else:
        for row in range(nz * ny):
            z, y = row // ny, row % ny
            _scaled_compose_arrays_row(
                outer, outer_scale, inner, inner_linear, inner_origin,
                outer_origin, outer_inverse, world_rounding, z, y, output, valid)
    return output, valid


@njit(cache=True, fastmath=False, error_model="numpy", parallel=True)
def scaled_compose_arrays_into_packed(outer, outer_scale, inner, inner_linear, inner_origin,
                                      outer_origin, outer_inverse, world_rounding,
                                      output, packed_output, use_parallel):
    _, nz, ny, nx = inner.shape
    _, oz, oy, ox = outer.shape
    if nz == 0 or ny == 0 or nx == 0:
        return output
    o0 = outer[0].reshape(-1); o1 = outer[1].reshape(-1); o2 = outer[2].reshape(-1)
    oy_ox = np.int64(oy) * np.int64(ox)
    ox_m1 = float(ox - 1); oy_m1 = float(oy - 1); oz_m1 = float(oz - 1)
    il00, il01, il02 = inner_linear[0, 0], inner_linear[0, 1], inner_linear[0, 2]
    il10, il11, il12 = inner_linear[1, 0], inner_linear[1, 1], inner_linear[1, 2]
    il20, il21, il22 = inner_linear[2, 0], inner_linear[2, 1], inner_linear[2, 2]
    oi00, oi01, oi02 = outer_inverse[0, 0], outer_inverse[0, 1], outer_inverse[0, 2]
    oi10, oi11, oi12 = outer_inverse[1, 0], outer_inverse[1, 1], outer_inverse[1, 2]
    oi20, oi21, oi22 = outer_inverse[2, 0], outer_inverse[2, 1], outer_inverse[2, 2]
    io0, io1, io2 = inner_origin[0], inner_origin[1], inner_origin[2]
    oo0, oo1, oo2 = outer_origin[0], outer_origin[1], outer_origin[2]
    di0 = io0 - oo0; di1 = io1 - oo1; di2 = io2 - oo2
    if use_parallel:
        for task in prange(nz):
            z = np.int64(task)
            b00_r = np.empty(nx, np.int64)
            dx_r = np.empty(nx, np.float64)
            dy_r = np.empty(nx, np.float64)
            dz_r = np.empty(nx, np.float64)
            r0_r = np.empty(nx, np.float64)
            r1_r = np.empty(nx, np.float64)
            r2_r = np.empty(nx, np.float64)
            for y in range(ny):
                py0 = io0 + il01 * y + il02 * z
                py1 = io1 + il11 * y + il12 * z
                py2 = io2 + il21 * y + il22 * z
                all_int = True
                for x in range(nx):
                    p0 = py0 + il00 * x; u0 = inner[0, z, y, x]
                    p1 = py1 + il10 * x; u1 = inner[1, z, y, x]
                    p2 = py2 + il20 * x; u2 = inner[2, z, y, x]
                    if world_rounding:
                        l0 = p0 + u0 - oo0; l1 = p1 + u1 - oo1; l2 = p2 + u2 - oo2
                    else:
                        l0 = di0 + il00 * x + il01 * y + il02 * z + u0
                        l1 = di1 + il10 * x + il11 * y + il12 * z + u1
                        l2 = di2 + il20 * x + il21 * y + il22 * z + u2
                    i0 = 0.0 + oi00 * l0 + oi01 * l1 + oi02 * l2
                    i1 = 0.0 + oi10 * l0 + oi11 * l1 + oi12 * l2
                    i2 = 0.0 + oi20 * l0 + oi21 * l1 + oi22 * l2
                    if 0.0 <= i0 < ox_m1 and 0.0 <= i1 < oy_m1 and 0.0 <= i2 < oz_m1:
                        x0 = int(i0); y0 = int(i1); z0 = int(i2)
                        b00_r[x] = np.int64(z0) * oy_ox + np.int64(y0) * ox + np.int64(x0)
                        dx_r[x] = i0 - x0; dy_r[x] = i1 - y0; dz_r[x] = i2 - z0
                    else:
                        all_int = False
                        b00_r[x] = -1
                        dx_r[x] = i0; dy_r[x] = i1; dz_r[x] = i2
                if all_int:
                    for c in range(3):
                        oc = o0 if c == 0 else (o1 if c == 1 else o2)
                        pyc = py0 if c == 0 else (py1 if c == 1 else py2)
                        ilc = il00 if c == 0 else (il10 if c == 1 else il20)
                        rr = r0_r if c == 0 else (r1_r if c == 1 else r2_r)
                        for x in range(nx):
                            b00 = b00_r[x]; b01 = b00 + ox; b10 = b00 + oy_ox; b11 = b10 + ox
                            dx = dx_r[x]; dy = dy_r[x]; dz = dz_r[x]
                            a0 = oc[b00] * outer_scale; b0 = oc[b01] * outer_scale
                            c0 = oc[b10] * outer_scale; d0 = oc[b11] * outer_scale
                            a = fma64(oc[b00 + 1] * outer_scale - a0, dx, a0)
                            b = fma64(oc[b01 + 1] * outer_scale - b0, dx, b0)
                            cc = fma64(oc[b10 + 1] * outer_scale - c0, dx, c0)
                            d = fma64(oc[b11 + 1] * outer_scale - d0, dx, d0)
                            lo, hi = fma64(b - a, dy, a), fma64(d - cc, dy, cc)
                            dv = fma64(hi - lo, dz, lo)
                            u = inner[c, z, y, x]
                            if world_rounding:
                                pc = pyc + ilc * x
                                w = pc + u + dv - pc
                            else:
                                w = u + dv
                            output[c, z, y, x] = w
                            rr[x] = w
                    for x in range(nx):
                        packed_output[z, y, x, 0] = r0_r[x]
                        packed_output[z, y, x, 1] = r1_r[x]
                        packed_output[z, y, x, 2] = r2_r[x]
                else:
                    for x in range(nx):
                        b00 = b00_r[x]
                        if b00 >= 0:
                            b01 = b00 + ox; b10 = b00 + oy_ox; b11 = b10 + ox
                            dx = dx_r[x]; dy = dy_r[x]; dz = dz_r[x]
                            for c in range(3):
                                oc = o0 if c == 0 else (o1 if c == 1 else o2)
                                a0 = oc[b00] * outer_scale; b0 = oc[b01] * outer_scale
                                c0 = oc[b10] * outer_scale; d0 = oc[b11] * outer_scale
                                a = fma64(oc[b00 + 1] * outer_scale - a0, dx, a0)
                                b = fma64(oc[b01 + 1] * outer_scale - b0, dx, b0)
                                cc = fma64(oc[b10 + 1] * outer_scale - c0, dx, c0)
                                d = fma64(oc[b11 + 1] * outer_scale - d0, dx, d0)
                                lo, hi = fma64(b - a, dy, a), fma64(d - cc, dy, cc)
                                dv = fma64(hi - lo, dz, lo)
                                u = inner[c, z, y, x]
                                if world_rounding:
                                    pc = (py0 + il00 * x) if c == 0 else ((py1 + il10 * x) if c == 1 else (py2 + il20 * x))
                                    w = pc + u + dv - pc
                                else:
                                    w = u + dv
                                output[c, z, y, x] = w
                                packed_output[z, y, x, c] = w
                        else:
                            i0 = dx_r[x]; i1 = dy_r[x]; i2 = dz_r[x]
                            if inside(i0, i1, i2, ox, oy, oz):
                                d0, d1, d2 = _vector_scaled(outer, outer_scale, i0, i1, i2)
                            else:
                                d0, d1, d2 = 0.0, 0.0, 0.0
                            if world_rounding:
                                p0 = py0 + il00 * x; p1 = py1 + il10 * x; p2 = py2 + il20 * x
                                w0 = p0 + inner[0, z, y, x] + d0 - p0
                                w1 = p1 + inner[1, z, y, x] + d1 - p1
                                w2 = p2 + inner[2, z, y, x] + d2 - p2
                            else:
                                w0 = inner[0, z, y, x] + d0
                                w1 = inner[1, z, y, x] + d1
                                w2 = inner[2, z, y, x] + d2
                            output[0, z, y, x] = w0; output[1, z, y, x] = w1; output[2, z, y, x] = w2
                            packed_output[z, y, x, 0] = w0; packed_output[z, y, x, 1] = w1; packed_output[z, y, x, 2] = w2
    else:
        for row in range(nz * ny):
            z, y = row // ny, row % ny
            py0 = io0 + il01 * y + il02 * z
            py1 = io1 + il11 * y + il12 * z
            py2 = io2 + il21 * y + il22 * z
            for x in range(nx):
                p0 = py0 + il00 * x; u0 = inner[0, z, y, x]
                p1 = py1 + il10 * x; u1 = inner[1, z, y, x]
                p2 = py2 + il20 * x; u2 = inner[2, z, y, x]
                if world_rounding:
                    l0 = p0 + u0 - oo0; l1 = p1 + u1 - oo1; l2 = p2 + u2 - oo2
                else:
                    l0 = di0 + il00 * x + il01 * y + il02 * z + u0
                    l1 = di1 + il10 * x + il11 * y + il12 * z + u1
                    l2 = di2 + il20 * x + il21 * y + il22 * z + u2
                i0 = 0.0 + oi00 * l0 + oi01 * l1 + oi02 * l2
                i1 = 0.0 + oi10 * l0 + oi11 * l1 + oi12 * l2
                i2 = 0.0 + oi20 * l0 + oi21 * l1 + oi22 * l2
                if 0.0 <= i0 < ox_m1 and 0.0 <= i1 < oy_m1 and 0.0 <= i2 < oz_m1:
                    x0 = int(i0); y0 = int(i1); z0 = int(i2)
                    b00 = np.int64(z0) * oy_ox + np.int64(y0) * ox + np.int64(x0)
                    d0, d1, d2 = _scaled_trilin_interior64(o0, o1, o2, b00, oy_ox, ox, i0 - x0, i1 - y0, i2 - z0, outer_scale)
                elif inside(i0, i1, i2, ox, oy, oz):
                    d0, d1, d2 = _vector_scaled(outer, outer_scale, i0, i1, i2)
                else:
                    d0, d1, d2 = 0.0, 0.0, 0.0
                if world_rounding:
                    w0 = p0 + u0 + d0 - p0; w1 = p1 + u1 + d1 - p1; w2 = p2 + u2 + d2 - p2
                else:
                    w0 = u0 + d0; w1 = u1 + d1; w2 = u2 + d2
                output[0, z, y, x] = w0; output[1, z, y, x] = w1; output[2, z, y, x] = w2
                packed_output[z, y, x, 0] = w0; packed_output[z, y, x, 1] = w1; packed_output[z, y, x, 2] = w2
    return output
