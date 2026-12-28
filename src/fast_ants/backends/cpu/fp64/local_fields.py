"""Same-grid FP64 inverse residuals without a world-coordinate round trip.

The displacement and spacing conventions match the standard inverse filter.
Row-wise positive norm sums are combined in a fixed pairwise tree; they do not
replay the original serial sum. There is no fast-math or precision reduction.
"""

import math
import numpy as np
from numba import njit, prange

from fast_ants.backends.cpu.fp64.field_kernels import _vector
from fast_ants.backends.cpu.fp64.field_kernels import _vector_packed
from fast_ants.backends.cpu.fp64.sampling_kernels import inside
from fast_ants.core.arithmetic64 import fma64


@njit(cache=True, fastmath=False, inline="always")
def _vec3_interior_packed64(flat, base00, ny_nx, nx, dx, dy, dz):
    r00 = base00 * 3
    r01 = (base00 + nx) * 3
    r10 = (base00 + ny_nx) * 3
    r11 = (base00 + ny_nx + nx) * 3
    a0 = flat[r00]; b0 = flat[r01]; c0 = flat[r10]; d0 = flat[r11]
    a = fma64(flat[r00 + 3] - a0, dx, a0)
    b = fma64(flat[r01 + 3] - b0, dx, b0)
    cc = fma64(flat[r10 + 3] - c0, dx, c0)
    d = fma64(flat[r11 + 3] - d0, dx, d0)
    lo, hi = fma64(b - a, dy, a), fma64(d - cc, dy, cc)
    v0 = fma64(hi - lo, dz, lo)

    a0 = flat[r00 + 1]; b0 = flat[r01 + 1]; c0 = flat[r10 + 1]; d0 = flat[r11 + 1]
    a = fma64(flat[r00 + 4] - a0, dx, a0)
    b = fma64(flat[r01 + 4] - b0, dx, b0)
    cc = fma64(flat[r10 + 4] - c0, dx, c0)
    d = fma64(flat[r11 + 4] - d0, dx, d0)
    lo, hi = fma64(b - a, dy, a), fma64(d - cc, dy, cc)
    v1 = fma64(hi - lo, dz, lo)

    a0 = flat[r00 + 2]; b0 = flat[r01 + 2]; c0 = flat[r10 + 2]; d0 = flat[r11 + 2]
    a = fma64(flat[r00 + 5] - a0, dx, a0)
    b = fma64(flat[r01 + 5] - b0, dx, b0)
    cc = fma64(flat[r10 + 5] - c0, dx, c0)
    d = fma64(flat[r11 + 5] - d0, dx, d0)
    lo, hi = fma64(b - a, dy, a), fma64(d - cc, dy, cc)
    v2 = fma64(hi - lo, dz, lo)
    return v0, v1, v2


@njit(cache=True, fastmath=False, inline="always")
def _sample_outer_packed64(outer_packed, flat, i0, i1, i2, nz, ny, nx, ny_nx):
    if 0.0 <= i0 < nx - 1 and 0.0 <= i1 < ny - 1 and 0.0 <= i2 < nz - 1:
        x0 = int(i0); y0 = int(i1); z0 = int(i2)
        dx = i0 - x0; dy = i1 - y0; dz = i2 - z0
        base00 = np.int64(z0) * ny_nx + np.int64(y0) * nx + np.int64(x0)
        return _vec3_interior_packed64(flat, base00, ny_nx, nx, dx, dy, dz)
    if inside(i0, i1, i2, nx, ny, nz):
        return _vector_packed(outer_packed, i0, i1, i2)
    return 0.0, 0.0, 0.0


@njit(cache=True, fastmath=False, inline="always")
def _fast_clip_setup64(sp0, sp1, sp2, limit):
    if (math.isfinite(sp0) and math.isfinite(sp1) and math.isfinite(sp2)
            and 1e-100 <= sp0 <= 1e100 and 1e-100 <= sp1 <= 1e100 and 1e-100 <= sp2 <= 1e100
            and math.isfinite(limit) and 1e-100 <= limit <= 1e100):
        inv0 = 1.0 / sp0; inv1 = 1.0 / sp1; inv2 = 1.0 / sp2
        b = limit * 0.999999999
        bsq = b * b
        if math.isfinite(inv0) and math.isfinite(inv1) and math.isfinite(inv2) and math.isfinite(bsq) and bsq > 0.0:
            return True, inv0, inv1, inv2, bsq
    return False, 0.0, 0.0, 0.0, 0.0


@njit(cache=True, fastmath=False, inline="always")
def _clip_factor64(r0, r1, r2, sp0, sp1, sp2, limit, use_fast, inv0, inv1, inv2, bsq):
    if use_fast:
        q0 = r0 * inv0; q1 = r1 * inv1; q2 = r2 * inv2
        if q0 * q0 + q1 * q1 + q2 * q2 < bsq:
            return 1.0
    q0 = r0 / sp0; q1 = r1 / sp1; q2 = r2 / sp2
    norm = math.sqrt(q0 * q0 + q1 * q1 + q2 * q2)
    return limit / norm if norm > limit else 1.0


@njit(cache=True, fastmath=False, parallel=True)
def _reduce_partials64(partials, count, use_parallel):
    stride = 1
    while stride < count:
        step = 2 * stride
        n_pairs = 0 if count <= stride else (count - stride + step - 1) // step
        if use_parallel and n_pairs >= 64:
            for p in prange(n_pairs):
                row = np.int64(p) * step
                other = row + stride
                partials[row, 0] += partials[other, 0]
                partials[row, 1] = max(partials[row, 1], partials[other, 1])
        else:
            for p in range(n_pairs):
                row = p * step
                other = row + stride
                partials[row, 0] += partials[other, 0]
                partials[row, 1] = max(partials[row, 1], partials[other, 1])
        stride = step
    return partials[0, 0], partials[0, 1]


@njit(cache=True, fastmath=False, error_model="numpy")
def _residual_row(outer, inner, inverse_linear, spacing, residual, norms,
                  store_residual, store_norms, packed, z, y):
    _, nz, ny, nx = inner.shape
    finite = True
    total, maximum = 0.0, 0.0
    inv00, inv01, inv02 = inverse_linear[0, 0], inverse_linear[0, 1], inverse_linear[0, 2]
    inv10, inv11, inv12 = inverse_linear[1, 0], inverse_linear[1, 1], inverse_linear[1, 2]
    inv20, inv21, inv22 = inverse_linear[2, 0], inverse_linear[2, 1], inverse_linear[2, 2]
    sp0, sp1, sp2 = spacing[0], spacing[1], spacing[2]
    fy = float(y)
    fz = float(z)
    for x in range(nx):
        u0, u1, u2 = inner[0, z, y, x], inner[1, z, y, x], inner[2, z, y, x]
        i0 = x + (inv00 * u0 + inv01 * u1 + inv02 * u2)
        i1 = fy + (inv10 * u0 + inv11 * u1 + inv12 * u2)
        i2 = fz + (inv20 * u0 + inv21 * u1 + inv22 * u2)
        d0, d1, d2 = 0.0, 0.0, 0.0
        if inside(i0, i1, i2, nx, ny, nz):
            if packed:
                d0, d1, d2 = _vector_packed(outer, i0, i1, i2)
            else:
                d0, d1, d2 = _vector(outer, i0, i1, i2)
        v0, v1, v2 = u0 + d0, u1 + d1, u2 + d2
        if store_residual:
            residual[0, z, y, x] = v0
            residual[1, z, y, x] = v1
            residual[2, z, y, x] = v2
        if not (math.isfinite(v0) and math.isfinite(v1) and math.isfinite(v2)):
            finite = False
        q0, q1, q2 = v0 / sp0, v1 / sp1, v2 / sp2
        value = math.sqrt(q0 * q0 + q1 * q1 + q2 * q2)
        if store_norms:
            norms[z, y, x] = value
        total += value
        maximum = max(maximum, value)
    return finite, total, maximum


@njit(cache=True, fastmath=False, error_model="numpy", parallel=True)
def inversion_residual_into(outer, inner, inverse_linear, spacing, residual, norms,
                            finite, partials, store_residual, use_parallel, packed=False, store_norms=True):
    """Write residual/norm scratch, collecting reductions without a volume scan."""
    _, nz, ny, nx = inner.shape
    count = nz * ny
    if use_parallel:
        for task in prange(count):
            row = np.int64(task); z, y = row // ny, row % ny
            finite[z, y], partials[row, 0], partials[row, 1] = _residual_row(
                outer, inner, inverse_linear, spacing, residual, norms, store_residual, store_norms, packed, z, y)
    else:
        for row in range(count):
            z, y = row // ny, row % ny
            finite[z, y], partials[row, 0], partials[row, 1] = _residual_row(
                outer, inner, inverse_linear, spacing, residual, norms, store_residual, store_norms, packed, z, y)
    total, maximum = _reduce_partials64(partials, count, use_parallel)
    return residual, norms, total / (nz * ny * nx), maximum, finite


@njit(cache=True, fastmath=False, error_model="numpy", parallel=True)
def residual_packed64_into(outer_p, cur_p, cur_soa, cur_is_packed, inverse_linear, spacing,
                           finite, partials, use_parallel):
    nz, ny, nx, _ = outer_p.shape
    ny_nx = np.int64(ny) * np.int64(nx)
    flat = outer_p.reshape(-1)
    inv00, inv01, inv02 = inverse_linear[0, 0], inverse_linear[0, 1], inverse_linear[0, 2]
    inv10, inv11, inv12 = inverse_linear[1, 0], inverse_linear[1, 1], inverse_linear[1, 2]
    inv20, inv21, inv22 = inverse_linear[2, 0], inverse_linear[2, 1], inverse_linear[2, 2]
    sp0, sp1, sp2 = spacing[0], spacing[1], spacing[2]
    count = nz * ny
    if use_parallel:
        for task in prange(count):
            row = np.int64(task); z, y = row // ny, row % ny
            fy = float(y); fz = float(z)
            total, maximum = 0.0, 0.0
            ok = True
            for x in range(nx):
                if cur_is_packed:
                    u0 = cur_p[z, y, x, 0]; u1 = cur_p[z, y, x, 1]; u2 = cur_p[z, y, x, 2]
                else:
                    u0 = cur_soa[0, z, y, x]; u1 = cur_soa[1, z, y, x]; u2 = cur_soa[2, z, y, x]
                i0 = x + (inv00 * u0 + inv01 * u1 + inv02 * u2)
                i1 = fy + (inv10 * u0 + inv11 * u1 + inv12 * u2)
                i2 = fz + (inv20 * u0 + inv21 * u1 + inv22 * u2)
                d0, d1, d2 = _sample_outer_packed64(outer_p, flat, i0, i1, i2, nz, ny, nx, ny_nx)
                v0, v1, v2 = u0 + d0, u1 + d1, u2 + d2
                if not (math.isfinite(v0) and math.isfinite(v1) and math.isfinite(v2)):
                    ok = False
                q0, q1, q2 = v0 / sp0, v1 / sp1, v2 / sp2
                val = math.sqrt(q0 * q0 + q1 * q1 + q2 * q2)
                total += val
                maximum = max(maximum, val)
            finite[z, y] = ok
            partials[row, 0] = total
            partials[row, 1] = maximum
    else:
        for row in range(count):
            z, y = row // ny, row % ny
            fy = float(y); fz = float(z)
            total, maximum = 0.0, 0.0
            ok = True
            for x in range(nx):
                if cur_is_packed:
                    u0 = cur_p[z, y, x, 0]; u1 = cur_p[z, y, x, 1]; u2 = cur_p[z, y, x, 2]
                else:
                    u0 = cur_soa[0, z, y, x]; u1 = cur_soa[1, z, y, x]; u2 = cur_soa[2, z, y, x]
                i0 = x + (inv00 * u0 + inv01 * u1 + inv02 * u2)
                i1 = fy + (inv10 * u0 + inv11 * u1 + inv12 * u2)
                i2 = fz + (inv20 * u0 + inv21 * u1 + inv22 * u2)
                d0, d1, d2 = _sample_outer_packed64(outer_p, flat, i0, i1, i2, nz, ny, nx, ny_nx)
                v0, v1, v2 = u0 + d0, u1 + d1, u2 + d2
                if not (math.isfinite(v0) and math.isfinite(v1) and math.isfinite(v2)):
                    ok = False
                q0, q1, q2 = v0 / sp0, v1 / sp1, v2 / sp2
                val = math.sqrt(q0 * q0 + q1 * q1 + q2 * q2)
                total += val
                maximum = max(maximum, val)
            finite[z, y] = ok
            partials[row, 0] = total
            partials[row, 1] = maximum
    total, maximum = _reduce_partials64(partials, count, use_parallel)
    return total / (nz * ny * nx), maximum, finite


@njit(cache=True, fastmath=False, error_model="numpy", inline="always")
def _row_all_finite_p64(cur_p, res_p, z, y, nx, check_cur):
    for x in range(nx):
        if check_cur:
            if not (math.isfinite(cur_p[z, y, x, 0]) and math.isfinite(cur_p[z, y, x, 1]) and math.isfinite(cur_p[z, y, x, 2])):
                return False
        if not (math.isfinite(res_p[z, y, x, 0]) and math.isfinite(res_p[z, y, x, 1]) and math.isfinite(res_p[z, y, x, 2])):
            return False
    return True


@njit(cache=True, fastmath=False, error_model="numpy", inline="always")
def _fused_edge_zero_p64(outer_p, z, y, x, sp0, sp1, sp2, out_cur_p, out_res_p):
    out_cur_p[z, y, x, 0] = 0.0; out_cur_p[z, y, x, 1] = 0.0; out_cur_p[z, y, x, 2] = 0.0
    v0 = 0.0 + outer_p[z, y, x, 0]; v1 = 0.0 + outer_p[z, y, x, 1]; v2 = 0.0 + outer_p[z, y, x, 2]
    out_res_p[z, y, x, 0] = v0; out_res_p[z, y, x, 1] = v1; out_res_p[z, y, x, 2] = v2
    q0 = v0 / sp0; q1 = v1 / sp1; q2 = v2 / sp2
    return math.sqrt(q0 * q0 + q1 * q1 + q2 * q2)


@njit(cache=True, fastmath=False, error_model="numpy", parallel=True)
def zero_res_stats_packed64_into(outer_p, spacing, partials, finite, use_parallel):
    nz, ny, nx, _ = outer_p.shape
    sp0, sp1, sp2 = spacing[0], spacing[1], spacing[2]
    sp_ok = (math.isfinite(sp0) and math.isfinite(sp1) and math.isfinite(sp2) and sp0 > 0.0 and sp1 > 0.0 and sp2 > 0.0)
    count = nz * ny
    if use_parallel:
        for task in prange(count):
            row = np.int64(task); z, y = row // ny, row % ny
            total = 0.0; maximum = 0.0
            for x in range(nx):
                v0 = 0.0 + outer_p[z, y, x, 0]
                v1 = 0.0 + outer_p[z, y, x, 1]
                v2 = 0.0 + outer_p[z, y, x, 2]
                q0 = v0 / sp0; q1 = v1 / sp1; q2 = v2 / sp2
                val = math.sqrt(q0 * q0 + q1 * q1 + q2 * q2)
                total += val
                if val > maximum:
                    maximum = val
            finite[z, y] = True if (sp_ok and math.isfinite(total)) else _row_all_finite_p64(outer_p, outer_p, z, y, nx, False)
            partials[row, 0] = total
            partials[row, 1] = maximum
    else:
        for row in range(count):
            z, y = row // ny, row % ny
            total = 0.0; maximum = 0.0
            for x in range(nx):
                v0 = 0.0 + outer_p[z, y, x, 0]
                v1 = 0.0 + outer_p[z, y, x, 1]
                v2 = 0.0 + outer_p[z, y, x, 2]
                q0 = v0 / sp0; q1 = v1 / sp1; q2 = v2 / sp2
                val = math.sqrt(q0 * q0 + q1 * q1 + q2 * q2)
                total += val
                if val > maximum:
                    maximum = val
            finite[z, y] = True if (sp_ok and math.isfinite(total)) else _row_all_finite_p64(outer_p, outer_p, z, y, nx, False)
            partials[row, 0] = total
            partials[row, 1] = maximum
    total, maximum = _reduce_partials64(partials, count, use_parallel)
    return total / (nz * ny * nx), maximum, finite


@njit(cache=True, fastmath=False, error_model="numpy", parallel=True)
def fused_zero_update_res_packed64_into(outer_p, inverse_linear, spacing, maximum, epsilon,
                                        boundary, out_cur_p, out_res_p, partials, finite, use_parallel):
    nz, ny, nx, _ = outer_p.shape
    ny_nx = np.int64(ny) * np.int64(nx)
    flat = outer_p.reshape(-1)
    inv00, inv01, inv02 = inverse_linear[0, 0], inverse_linear[0, 1], inverse_linear[0, 2]
    inv10, inv11, inv12 = inverse_linear[1, 0], inverse_linear[1, 1], inverse_linear[1, 2]
    inv20, inv21, inv22 = inverse_linear[2, 0], inverse_linear[2, 1], inverse_linear[2, 2]
    sp0, sp1, sp2 = spacing[0], spacing[1], spacing[2]
    sp_ok = (math.isfinite(sp0) and math.isfinite(sp1) and math.isfinite(sp2) and sp0 > 0.0 and sp1 > 0.0 and sp2 > 0.0)
    limit = epsilon * maximum
    use_fast, inv0, inv1, inv2, bsq = _fast_clip_setup64(sp0, sp1, sp2, limit)
    count = nz * ny
    if use_parallel:
        for task in prange(count):
            row = np.int64(task); z, y = row // ny, row % ny
            fy = float(y); fz = float(z)
            tot = 0.0; mx = 0.0
            if boundary and (y == 0 or z == 0 or y == ny - 1 or z == nz - 1):
                for x in range(nx):
                    val = _fused_edge_zero_p64(outer_p, z, y, x, sp0, sp1, sp2, out_cur_p, out_res_p)
                    tot += val
                    if val > mx: mx = val
            elif not boundary:
                for x in range(nx):
                    r0 = 0.0 + outer_p[z, y, x, 0]; r1 = 0.0 + outer_p[z, y, x, 1]; r2 = 0.0 + outer_p[z, y, x, 2]
                    scale = _clip_factor64(r0, r1, r2, sp0, sp1, sp2, limit, use_fast, inv0, inv1, inv2, bsq) * epsilon
                    nu0 = -r0 * scale; nu1 = -r1 * scale; nu2 = -r2 * scale
                    out_cur_p[z, y, x, 0] = nu0; out_cur_p[z, y, x, 1] = nu1; out_cur_p[z, y, x, 2] = nu2
                    i0 = x + (inv00 * nu0 + inv01 * nu1 + inv02 * nu2)
                    i1 = fy + (inv10 * nu0 + inv11 * nu1 + inv12 * nu2)
                    i2 = fz + (inv20 * nu0 + inv21 * nu1 + inv22 * nu2)
                    d0, d1, d2 = _sample_outer_packed64(outer_p, flat, i0, i1, i2, nz, ny, nx, ny_nx)
                    v0 = nu0 + d0; v1 = nu1 + d1; v2 = nu2 + d2
                    out_res_p[z, y, x, 0] = v0; out_res_p[z, y, x, 1] = v1; out_res_p[z, y, x, 2] = v2
                    q0 = v0 / sp0; q1 = v1 / sp1; q2 = v2 / sp2
                    val = math.sqrt(q0 * q0 + q1 * q1 + q2 * q2)
                    tot += val
                    if val > mx: mx = val
            else:
                val = _fused_edge_zero_p64(outer_p, z, y, 0, sp0, sp1, sp2, out_cur_p, out_res_p)
                tot += val
                if val > mx: mx = val
                for x in range(1, nx - 1):
                    r0 = 0.0 + outer_p[z, y, x, 0]; r1 = 0.0 + outer_p[z, y, x, 1]; r2 = 0.0 + outer_p[z, y, x, 2]
                    scale = _clip_factor64(r0, r1, r2, sp0, sp1, sp2, limit, use_fast, inv0, inv1, inv2, bsq) * epsilon
                    nu0 = -r0 * scale; nu1 = -r1 * scale; nu2 = -r2 * scale
                    out_cur_p[z, y, x, 0] = nu0; out_cur_p[z, y, x, 1] = nu1; out_cur_p[z, y, x, 2] = nu2
                    i0 = x + (inv00 * nu0 + inv01 * nu1 + inv02 * nu2)
                    i1 = fy + (inv10 * nu0 + inv11 * nu1 + inv12 * nu2)
                    i2 = fz + (inv20 * nu0 + inv21 * nu1 + inv22 * nu2)
                    d0, d1, d2 = _sample_outer_packed64(outer_p, flat, i0, i1, i2, nz, ny, nx, ny_nx)
                    v0 = nu0 + d0; v1 = nu1 + d1; v2 = nu2 + d2
                    out_res_p[z, y, x, 0] = v0; out_res_p[z, y, x, 1] = v1; out_res_p[z, y, x, 2] = v2
                    q0 = v0 / sp0; q1 = v1 / sp1; q2 = v2 / sp2
                    val = math.sqrt(q0 * q0 + q1 * q1 + q2 * q2)
                    tot += val
                    if val > mx: mx = val
                if nx > 1:
                    val = _fused_edge_zero_p64(outer_p, z, y, nx - 1, sp0, sp1, sp2, out_cur_p, out_res_p)
                    tot += val
                    if val > mx: mx = val
            finite[z, y] = True if (sp_ok and math.isfinite(tot)) else _row_all_finite_p64(out_cur_p, out_res_p, z, y, nx, True)
            partials[row, 0] = tot; partials[row, 1] = mx
    else:
        for row in range(count):
            z, y = row // ny, row % ny
            fy = float(y); fz = float(z)
            tot = 0.0; mx = 0.0
            if boundary and (y == 0 or z == 0 or y == ny - 1 or z == nz - 1):
                for x in range(nx):
                    val = _fused_edge_zero_p64(outer_p, z, y, x, sp0, sp1, sp2, out_cur_p, out_res_p)
                    tot += val
                    if val > mx: mx = val
            else:
                for x in range(nx):
                    if boundary and (x == 0 or x == nx - 1):
                        val = _fused_edge_zero_p64(outer_p, z, y, x, sp0, sp1, sp2, out_cur_p, out_res_p)
                    else:
                        r0 = 0.0 + outer_p[z, y, x, 0]; r1 = 0.0 + outer_p[z, y, x, 1]; r2 = 0.0 + outer_p[z, y, x, 2]
                        scale = _clip_factor64(r0, r1, r2, sp0, sp1, sp2, limit, use_fast, inv0, inv1, inv2, bsq) * epsilon
                        nu0 = -r0 * scale; nu1 = -r1 * scale; nu2 = -r2 * scale
                        out_cur_p[z, y, x, 0] = nu0; out_cur_p[z, y, x, 1] = nu1; out_cur_p[z, y, x, 2] = nu2
                        i0 = x + (inv00 * nu0 + inv01 * nu1 + inv02 * nu2)
                        i1 = fy + (inv10 * nu0 + inv11 * nu1 + inv12 * nu2)
                        i2 = fz + (inv20 * nu0 + inv21 * nu1 + inv22 * nu2)
                        d0, d1, d2 = _sample_outer_packed64(outer_p, flat, i0, i1, i2, nz, ny, nx, ny_nx)
                        v0 = nu0 + d0; v1 = nu1 + d1; v2 = nu2 + d2
                        out_res_p[z, y, x, 0] = v0; out_res_p[z, y, x, 1] = v1; out_res_p[z, y, x, 2] = v2
                        q0 = v0 / sp0; q1 = v1 / sp1; q2 = v2 / sp2
                        val = math.sqrt(q0 * q0 + q1 * q1 + q2 * q2)
                    tot += val
                    if val > mx: mx = val
            finite[z, y] = True if (sp_ok and math.isfinite(tot)) else _row_all_finite_p64(out_cur_p, out_res_p, z, y, nx, True)
            partials[row, 0] = tot; partials[row, 1] = mx
    total, new_max = _reduce_partials64(partials, count, use_parallel)
    return total / (nz * ny * nx), new_max, finite


@njit(cache=True, fastmath=False, error_model="numpy", parallel=True)
def fused_soa_update_res_packed64_into(cur_soa, res_p, outer_p, inverse_linear, spacing, maximum, epsilon,
                                       boundary, out_cur_p, out_res_p, partials, finite, use_parallel):
    nz, ny, nx, _ = outer_p.shape
    ny_nx = np.int64(ny) * np.int64(nx)
    flat = outer_p.reshape(-1)
    inv00, inv01, inv02 = inverse_linear[0, 0], inverse_linear[0, 1], inverse_linear[0, 2]
    inv10, inv11, inv12 = inverse_linear[1, 0], inverse_linear[1, 1], inverse_linear[1, 2]
    inv20, inv21, inv22 = inverse_linear[2, 0], inverse_linear[2, 1], inverse_linear[2, 2]
    sp0, sp1, sp2 = spacing[0], spacing[1], spacing[2]
    sp_ok = (math.isfinite(sp0) and math.isfinite(sp1) and math.isfinite(sp2) and sp0 > 0.0 and sp1 > 0.0 and sp2 > 0.0)
    limit = epsilon * maximum
    use_fast, inv0, inv1, inv2, bsq = _fast_clip_setup64(sp0, sp1, sp2, limit)
    count = nz * ny
    if use_parallel:
        for task in prange(count):
            row = np.int64(task); z, y = row // ny, row % ny
            fy = float(y); fz = float(z)
            tot = 0.0; mx = 0.0
            if boundary and (y == 0 or z == 0 or y == ny - 1 or z == nz - 1):
                for x in range(nx):
                    val = _fused_edge_zero_p64(outer_p, z, y, x, sp0, sp1, sp2, out_cur_p, out_res_p)
                    tot += val
                    if val > mx: mx = val
            elif not boundary:
                for x in range(nx):
                    u0 = cur_soa[0, z, y, x]; u1 = cur_soa[1, z, y, x]; u2 = cur_soa[2, z, y, x]
                    r0 = res_p[z, y, x, 0]; r1 = res_p[z, y, x, 1]; r2 = res_p[z, y, x, 2]
                    scale = _clip_factor64(r0, r1, r2, sp0, sp1, sp2, limit, use_fast, inv0, inv1, inv2, bsq) * epsilon
                    nu0 = u0 - r0 * scale; nu1 = u1 - r1 * scale; nu2 = u2 - r2 * scale
                    out_cur_p[z, y, x, 0] = nu0; out_cur_p[z, y, x, 1] = nu1; out_cur_p[z, y, x, 2] = nu2
                    i0 = x + (inv00 * nu0 + inv01 * nu1 + inv02 * nu2)
                    i1 = fy + (inv10 * nu0 + inv11 * nu1 + inv12 * nu2)
                    i2 = fz + (inv20 * nu0 + inv21 * nu1 + inv22 * nu2)
                    d0, d1, d2 = _sample_outer_packed64(outer_p, flat, i0, i1, i2, nz, ny, nx, ny_nx)
                    v0 = nu0 + d0; v1 = nu1 + d1; v2 = nu2 + d2
                    out_res_p[z, y, x, 0] = v0; out_res_p[z, y, x, 1] = v1; out_res_p[z, y, x, 2] = v2
                    q0 = v0 / sp0; q1 = v1 / sp1; q2 = v2 / sp2
                    val = math.sqrt(q0 * q0 + q1 * q1 + q2 * q2)
                    tot += val
                    if val > mx: mx = val
            else:
                val = _fused_edge_zero_p64(outer_p, z, y, 0, sp0, sp1, sp2, out_cur_p, out_res_p)
                tot += val
                if val > mx: mx = val
                for x in range(1, nx - 1):
                    u0 = cur_soa[0, z, y, x]; u1 = cur_soa[1, z, y, x]; u2 = cur_soa[2, z, y, x]
                    r0 = res_p[z, y, x, 0]; r1 = res_p[z, y, x, 1]; r2 = res_p[z, y, x, 2]
                    scale = _clip_factor64(r0, r1, r2, sp0, sp1, sp2, limit, use_fast, inv0, inv1, inv2, bsq) * epsilon
                    nu0 = u0 - r0 * scale; nu1 = u1 - r1 * scale; nu2 = u2 - r2 * scale
                    out_cur_p[z, y, x, 0] = nu0; out_cur_p[z, y, x, 1] = nu1; out_cur_p[z, y, x, 2] = nu2
                    i0 = x + (inv00 * nu0 + inv01 * nu1 + inv02 * nu2)
                    i1 = fy + (inv10 * nu0 + inv11 * nu1 + inv12 * nu2)
                    i2 = fz + (inv20 * nu0 + inv21 * nu1 + inv22 * nu2)
                    d0, d1, d2 = _sample_outer_packed64(outer_p, flat, i0, i1, i2, nz, ny, nx, ny_nx)
                    v0 = nu0 + d0; v1 = nu1 + d1; v2 = nu2 + d2
                    out_res_p[z, y, x, 0] = v0; out_res_p[z, y, x, 1] = v1; out_res_p[z, y, x, 2] = v2
                    q0 = v0 / sp0; q1 = v1 / sp1; q2 = v2 / sp2
                    val = math.sqrt(q0 * q0 + q1 * q1 + q2 * q2)
                    tot += val
                    if val > mx: mx = val
                if nx > 1:
                    val = _fused_edge_zero_p64(outer_p, z, y, nx - 1, sp0, sp1, sp2, out_cur_p, out_res_p)
                    tot += val
                    if val > mx: mx = val
            finite[z, y] = True if (sp_ok and math.isfinite(tot)) else _row_all_finite_p64(out_cur_p, out_res_p, z, y, nx, True)
            partials[row, 0] = tot; partials[row, 1] = mx
    else:
        for row in range(count):
            z, y = row // ny, row % ny
            fy = float(y); fz = float(z)
            tot = 0.0; mx = 0.0
            if boundary and (y == 0 or z == 0 or y == ny - 1 or z == nz - 1):
                for x in range(nx):
                    val = _fused_edge_zero_p64(outer_p, z, y, x, sp0, sp1, sp2, out_cur_p, out_res_p)
                    tot += val
                    if val > mx: mx = val
            else:
                for x in range(nx):
                    if boundary and (x == 0 or x == nx - 1):
                        val = _fused_edge_zero_p64(outer_p, z, y, x, sp0, sp1, sp2, out_cur_p, out_res_p)
                    else:
                        u0 = cur_soa[0, z, y, x]; u1 = cur_soa[1, z, y, x]; u2 = cur_soa[2, z, y, x]
                        r0 = res_p[z, y, x, 0]; r1 = res_p[z, y, x, 1]; r2 = res_p[z, y, x, 2]
                        scale = _clip_factor64(r0, r1, r2, sp0, sp1, sp2, limit, use_fast, inv0, inv1, inv2, bsq) * epsilon
                        nu0 = u0 - r0 * scale; nu1 = u1 - r1 * scale; nu2 = u2 - r2 * scale
                        out_cur_p[z, y, x, 0] = nu0; out_cur_p[z, y, x, 1] = nu1; out_cur_p[z, y, x, 2] = nu2
                        i0 = x + (inv00 * nu0 + inv01 * nu1 + inv02 * nu2)
                        i1 = fy + (inv10 * nu0 + inv11 * nu1 + inv12 * nu2)
                        i2 = fz + (inv20 * nu0 + inv21 * nu1 + inv22 * nu2)
                        d0, d1, d2 = _sample_outer_packed64(outer_p, flat, i0, i1, i2, nz, ny, nx, ny_nx)
                        v0 = nu0 + d0; v1 = nu1 + d1; v2 = nu2 + d2
                        out_res_p[z, y, x, 0] = v0; out_res_p[z, y, x, 1] = v1; out_res_p[z, y, x, 2] = v2
                        q0 = v0 / sp0; q1 = v1 / sp1; q2 = v2 / sp2
                        val = math.sqrt(q0 * q0 + q1 * q1 + q2 * q2)
                    tot += val
                    if val > mx: mx = val
            finite[z, y] = True if (sp_ok and math.isfinite(tot)) else _row_all_finite_p64(out_cur_p, out_res_p, z, y, nx, True)
            partials[row, 0] = tot; partials[row, 1] = mx
    total, new_max = _reduce_partials64(partials, count, use_parallel)
    return total / (nz * ny * nx), new_max, finite


@njit(cache=True, fastmath=False, error_model="numpy", parallel=True)
def fused_inplace_update_res_packed64_into(cur_p, res_p, outer_p, inverse_linear, spacing, maximum, epsilon,
                                           boundary, partials, finite, use_parallel):
    nz, ny, nx, _ = outer_p.shape
    ny_nx = np.int64(ny) * np.int64(nx)
    flat = outer_p.reshape(-1)
    inv00, inv01, inv02 = inverse_linear[0, 0], inverse_linear[0, 1], inverse_linear[0, 2]
    inv10, inv11, inv12 = inverse_linear[1, 0], inverse_linear[1, 1], inverse_linear[1, 2]
    inv20, inv21, inv22 = inverse_linear[2, 0], inverse_linear[2, 1], inverse_linear[2, 2]
    sp0, sp1, sp2 = spacing[0], spacing[1], spacing[2]
    sp_ok = (math.isfinite(sp0) and math.isfinite(sp1) and math.isfinite(sp2) and sp0 > 0.0 and sp1 > 0.0 and sp2 > 0.0)
    limit = epsilon * maximum
    use_fast, inv0, inv1, inv2, bsq = _fast_clip_setup64(sp0, sp1, sp2, limit)
    count = nz * ny
    if use_parallel:
        for task in prange(count):
            row = np.int64(task); z, y = row // ny, row % ny
            fy = float(y); fz = float(z)
            tot = 0.0; mx = 0.0
            if boundary and (y == 0 or z == 0 or y == ny - 1 or z == nz - 1):
                for x in range(nx):
                    val = _fused_edge_zero_p64(outer_p, z, y, x, sp0, sp1, sp2, cur_p, res_p)
                    tot += val
                    if val > mx: mx = val
            elif not boundary:
                for x in range(nx):
                    u0 = cur_p[z, y, x, 0]; u1 = cur_p[z, y, x, 1]; u2 = cur_p[z, y, x, 2]
                    r0 = res_p[z, y, x, 0]; r1 = res_p[z, y, x, 1]; r2 = res_p[z, y, x, 2]
                    scale = _clip_factor64(r0, r1, r2, sp0, sp1, sp2, limit, use_fast, inv0, inv1, inv2, bsq) * epsilon
                    nu0 = u0 - r0 * scale; nu1 = u1 - r1 * scale; nu2 = u2 - r2 * scale
                    cur_p[z, y, x, 0] = nu0; cur_p[z, y, x, 1] = nu1; cur_p[z, y, x, 2] = nu2
                    i0 = x + (inv00 * nu0 + inv01 * nu1 + inv02 * nu2)
                    i1 = fy + (inv10 * nu0 + inv11 * nu1 + inv12 * nu2)
                    i2 = fz + (inv20 * nu0 + inv21 * nu1 + inv22 * nu2)
                    d0, d1, d2 = _sample_outer_packed64(outer_p, flat, i0, i1, i2, nz, ny, nx, ny_nx)
                    v0 = nu0 + d0; v1 = nu1 + d1; v2 = nu2 + d2
                    res_p[z, y, x, 0] = v0; res_p[z, y, x, 1] = v1; res_p[z, y, x, 2] = v2
                    q0 = v0 / sp0; q1 = v1 / sp1; q2 = v2 / sp2
                    val = math.sqrt(q0 * q0 + q1 * q1 + q2 * q2)
                    tot += val
                    if val > mx: mx = val
            else:
                val = _fused_edge_zero_p64(outer_p, z, y, 0, sp0, sp1, sp2, cur_p, res_p)
                tot += val
                if val > mx: mx = val
                for x in range(1, nx - 1):
                    u0 = cur_p[z, y, x, 0]; u1 = cur_p[z, y, x, 1]; u2 = cur_p[z, y, x, 2]
                    r0 = res_p[z, y, x, 0]; r1 = res_p[z, y, x, 1]; r2 = res_p[z, y, x, 2]
                    scale = _clip_factor64(r0, r1, r2, sp0, sp1, sp2, limit, use_fast, inv0, inv1, inv2, bsq) * epsilon
                    nu0 = u0 - r0 * scale; nu1 = u1 - r1 * scale; nu2 = u2 - r2 * scale
                    cur_p[z, y, x, 0] = nu0; cur_p[z, y, x, 1] = nu1; cur_p[z, y, x, 2] = nu2
                    i0 = x + (inv00 * nu0 + inv01 * nu1 + inv02 * nu2)
                    i1 = fy + (inv10 * nu0 + inv11 * nu1 + inv12 * nu2)
                    i2 = fz + (inv20 * nu0 + inv21 * nu1 + inv22 * nu2)
                    d0, d1, d2 = _sample_outer_packed64(outer_p, flat, i0, i1, i2, nz, ny, nx, ny_nx)
                    v0 = nu0 + d0; v1 = nu1 + d1; v2 = nu2 + d2
                    res_p[z, y, x, 0] = v0; res_p[z, y, x, 1] = v1; res_p[z, y, x, 2] = v2
                    q0 = v0 / sp0; q1 = v1 / sp1; q2 = v2 / sp2
                    val = math.sqrt(q0 * q0 + q1 * q1 + q2 * q2)
                    tot += val
                    if val > mx: mx = val
                if nx > 1:
                    val = _fused_edge_zero_p64(outer_p, z, y, nx - 1, sp0, sp1, sp2, cur_p, res_p)
                    tot += val
                    if val > mx: mx = val
            finite[z, y] = True if (sp_ok and math.isfinite(tot)) else _row_all_finite_p64(cur_p, res_p, z, y, nx, True)
            partials[row, 0] = tot; partials[row, 1] = mx
    else:
        for row in range(count):
            z, y = row // ny, row % ny
            fy = float(y); fz = float(z)
            tot = 0.0; mx = 0.0
            if boundary and (y == 0 or z == 0 or y == ny - 1 or z == nz - 1):
                for x in range(nx):
                    val = _fused_edge_zero_p64(outer_p, z, y, x, sp0, sp1, sp2, cur_p, res_p)
                    tot += val
                    if val > mx: mx = val
            else:
                for x in range(nx):
                    if boundary and (x == 0 or x == nx - 1):
                        val = _fused_edge_zero_p64(outer_p, z, y, x, sp0, sp1, sp2, cur_p, res_p)
                    else:
                        u0 = cur_p[z, y, x, 0]; u1 = cur_p[z, y, x, 1]; u2 = cur_p[z, y, x, 2]
                        r0 = res_p[z, y, x, 0]; r1 = res_p[z, y, x, 1]; r2 = res_p[z, y, x, 2]
                        scale = _clip_factor64(r0, r1, r2, sp0, sp1, sp2, limit, use_fast, inv0, inv1, inv2, bsq) * epsilon
                        nu0 = u0 - r0 * scale; nu1 = u1 - r1 * scale; nu2 = u2 - r2 * scale
                        cur_p[z, y, x, 0] = nu0; cur_p[z, y, x, 1] = nu1; cur_p[z, y, x, 2] = nu2
                        i0 = x + (inv00 * nu0 + inv01 * nu1 + inv02 * nu2)
                        i1 = fy + (inv10 * nu0 + inv11 * nu1 + inv12 * nu2)
                        i2 = fz + (inv20 * nu0 + inv21 * nu1 + inv22 * nu2)
                        d0, d1, d2 = _sample_outer_packed64(outer_p, flat, i0, i1, i2, nz, ny, nx, ny_nx)
                        v0 = nu0 + d0; v1 = nu1 + d1; v2 = nu2 + d2
                        res_p[z, y, x, 0] = v0; res_p[z, y, x, 1] = v1; res_p[z, y, x, 2] = v2
                        q0 = v0 / sp0; q1 = v1 / sp1; q2 = v2 / sp2
                        val = math.sqrt(q0 * q0 + q1 * q1 + q2 * q2)
                    tot += val
                    if val > mx: mx = val
            finite[z, y] = True if (sp_ok and math.isfinite(tot)) else _row_all_finite_p64(cur_p, res_p, z, y, nx, True)
            partials[row, 0] = tot; partials[row, 1] = mx
    total, new_max = _reduce_partials64(partials, count, use_parallel)
    return total / (nz * ny * nx), new_max, finite


@njit(cache=True, fastmath=False, error_model="numpy", inline="always")
def _update_row_p64_to_soa(cur_mode, cur_p, cur_soa, res_p, sp0, sp1, sp2, limit, epsilon,
                           use_fast, inv0, inv1, inv2, bsq, boundary, out_soa, out_p, write_p, z, y, nz, ny, nx):
    if boundary and (y == 0 or z == 0 or y == ny - 1 or z == nz - 1):
        for x in range(nx):
            out_soa[0, z, y, x] = 0.0; out_soa[1, z, y, x] = 0.0; out_soa[2, z, y, x] = 0.0
        if write_p:
            for x in range(nx):
                out_p[z, y, x, 0] = 0.0; out_p[z, y, x, 1] = 0.0; out_p[z, y, x, 2] = 0.0
        return True
    ok = True
    x_lo = 1 if boundary else 0
    x_hi = nx - 1 if boundary else nx
    if boundary:
        out_soa[0, z, y, 0] = 0.0; out_soa[1, z, y, 0] = 0.0; out_soa[2, z, y, 0] = 0.0
        if nx > 1:
            out_soa[0, z, y, nx - 1] = 0.0; out_soa[1, z, y, nx - 1] = 0.0; out_soa[2, z, y, nx - 1] = 0.0
        if write_p:
            out_p[z, y, 0, 0] = 0.0; out_p[z, y, 0, 1] = 0.0; out_p[z, y, 0, 2] = 0.0
            if nx > 1:
                out_p[z, y, nx - 1, 0] = 0.0; out_p[z, y, nx - 1, 1] = 0.0; out_p[z, y, nx - 1, 2] = 0.0
    if write_p:
        for x in range(x_lo, x_hi):
            if cur_mode == 0:
                r0 = 0.0 + res_p[z, y, x, 0]; r1 = 0.0 + res_p[z, y, x, 1]; r2 = 0.0 + res_p[z, y, x, 2]
                u0 = 0.0; u1 = 0.0; u2 = 0.0
            elif cur_mode == 1:
                r0 = res_p[z, y, x, 0]; r1 = res_p[z, y, x, 1]; r2 = res_p[z, y, x, 2]
                u0 = cur_soa[0, z, y, x]; u1 = cur_soa[1, z, y, x]; u2 = cur_soa[2, z, y, x]
            else:
                r0 = res_p[z, y, x, 0]; r1 = res_p[z, y, x, 1]; r2 = res_p[z, y, x, 2]
                u0 = cur_p[z, y, x, 0]; u1 = cur_p[z, y, x, 1]; u2 = cur_p[z, y, x, 2]
            scale = _clip_factor64(r0, r1, r2, sp0, sp1, sp2, limit, use_fast, inv0, inv1, inv2, bsq) * epsilon
            v0 = u0 - r0 * scale; v1 = u1 - r1 * scale; v2 = u2 - r2 * scale
            if not (math.isfinite(v0) and math.isfinite(v1) and math.isfinite(v2)):
                ok = False
            out_soa[0, z, y, x] = v0; out_soa[1, z, y, x] = v1; out_soa[2, z, y, x] = v2
            out_p[z, y, x, 0] = v0; out_p[z, y, x, 1] = v1; out_p[z, y, x, 2] = v2
    else:
        for x in range(x_lo, x_hi):
            if cur_mode == 0:
                r0 = 0.0 + res_p[z, y, x, 0]; r1 = 0.0 + res_p[z, y, x, 1]; r2 = 0.0 + res_p[z, y, x, 2]
                u0 = 0.0; u1 = 0.0; u2 = 0.0
            elif cur_mode == 1:
                r0 = res_p[z, y, x, 0]; r1 = res_p[z, y, x, 1]; r2 = res_p[z, y, x, 2]
                u0 = cur_soa[0, z, y, x]; u1 = cur_soa[1, z, y, x]; u2 = cur_soa[2, z, y, x]
            else:
                r0 = res_p[z, y, x, 0]; r1 = res_p[z, y, x, 1]; r2 = res_p[z, y, x, 2]
                u0 = cur_p[z, y, x, 0]; u1 = cur_p[z, y, x, 1]; u2 = cur_p[z, y, x, 2]
            scale = _clip_factor64(r0, r1, r2, sp0, sp1, sp2, limit, use_fast, inv0, inv1, inv2, bsq) * epsilon
            v0 = u0 - r0 * scale; v1 = u1 - r1 * scale; v2 = u2 - r2 * scale
            if not (math.isfinite(v0) and math.isfinite(v1) and math.isfinite(v2)):
                ok = False
            out_soa[0, z, y, x] = v0; out_soa[1, z, y, x] = v1; out_soa[2, z, y, x] = v2
    return ok


@njit(cache=True, fastmath=False, error_model="numpy", parallel=True)
def update_from_packed64_to_soa(cur_mode, cur_p, cur_soa, res_p, spacing, maximum, epsilon,
                                boundary, out_soa, out_p, write_p, finite, use_parallel):
    nz, ny, nx, _ = res_p.shape
    sp0, sp1, sp2 = spacing[0], spacing[1], spacing[2]
    limit = epsilon * maximum
    use_fast, inv0, inv1, inv2, bsq = _fast_clip_setup64(sp0, sp1, sp2, limit)
    count = nz * ny
    if use_parallel:
        for task in prange(count):
            row = np.int64(task); z, y = row // ny, row % ny
            finite[z, y] = _update_row_p64_to_soa(cur_mode, cur_p, cur_soa, res_p, sp0, sp1, sp2,
                limit, epsilon, use_fast, inv0, inv1, inv2, bsq, boundary, out_soa, out_p, write_p, z, y, nz, ny, nx)
    else:
        for row in range(count):
            z, y = row // ny, row % ny
            finite[z, y] = _update_row_p64_to_soa(cur_mode, cur_p, cur_soa, res_p, sp0, sp1, sp2,
                limit, epsilon, use_fast, inv0, inv1, inv2, bsq, boundary, out_soa, out_p, write_p, z, y, nz, ny, nx)
    return finite


@njit(cache=True, fastmath=False, error_model="numpy", parallel=True)
def residual_packed64_from_soa_to_res_into(outer_p, cur_soa, inverse_linear, spacing,
                                           out_res_p, finite, partials, use_parallel):
    nz, ny, nx, _ = outer_p.shape
    ny_nx = np.int64(ny) * np.int64(nx)
    flat = outer_p.reshape(-1)
    inv00, inv01, inv02 = inverse_linear[0, 0], inverse_linear[0, 1], inverse_linear[0, 2]
    inv10, inv11, inv12 = inverse_linear[1, 0], inverse_linear[1, 1], inverse_linear[1, 2]
    inv20, inv21, inv22 = inverse_linear[2, 0], inverse_linear[2, 1], inverse_linear[2, 2]
    sp0, sp1, sp2 = spacing[0], spacing[1], spacing[2]
    sp_ok = (math.isfinite(sp0) and math.isfinite(sp1) and math.isfinite(sp2) and sp0 > 0.0 and sp1 > 0.0 and sp2 > 0.0)
    count = nz * ny
    if use_parallel:
        for task in prange(count):
            row = np.int64(task); z, y = row // ny, row % ny
            fy = float(y); fz = float(z)
            total = 0.0; maximum = 0.0
            for x in range(nx):
                u0 = cur_soa[0, z, y, x]; u1 = cur_soa[1, z, y, x]; u2 = cur_soa[2, z, y, x]
                i0 = x + (inv00 * u0 + inv01 * u1 + inv02 * u2)
                i1 = fy + (inv10 * u0 + inv11 * u1 + inv12 * u2)
                i2 = fz + (inv20 * u0 + inv21 * u1 + inv22 * u2)
                d0, d1, d2 = _sample_outer_packed64(outer_p, flat, i0, i1, i2, nz, ny, nx, ny_nx)
                v0, v1, v2 = u0 + d0, u1 + d1, u2 + d2
                out_res_p[z, y, x, 0] = v0; out_res_p[z, y, x, 1] = v1; out_res_p[z, y, x, 2] = v2
                q0, q1, q2 = v0 / sp0, v1 / sp1, v2 / sp2
                val = math.sqrt(q0 * q0 + q1 * q1 + q2 * q2)
                total += val
                if val > maximum:
                    maximum = val
            finite[z, y] = True if (sp_ok and math.isfinite(total)) else _row_all_finite_p64(out_res_p, out_res_p, z, y, nx, False)
            partials[row, 0] = total
            partials[row, 1] = maximum
    else:
        for row in range(count):
            z, y = row // ny, row % ny
            fy = float(y); fz = float(z)
            total = 0.0; maximum = 0.0
            for x in range(nx):
                u0 = cur_soa[0, z, y, x]; u1 = cur_soa[1, z, y, x]; u2 = cur_soa[2, z, y, x]
                i0 = x + (inv00 * u0 + inv01 * u1 + inv02 * u2)
                i1 = fy + (inv10 * u0 + inv11 * u1 + inv12 * u2)
                i2 = fz + (inv20 * u0 + inv21 * u1 + inv22 * u2)
                d0, d1, d2 = _sample_outer_packed64(outer_p, flat, i0, i1, i2, nz, ny, nx, ny_nx)
                v0, v1, v2 = u0 + d0, u1 + d1, u2 + d2
                out_res_p[z, y, x, 0] = v0; out_res_p[z, y, x, 1] = v1; out_res_p[z, y, x, 2] = v2
                q0, q1, q2 = v0 / sp0, v1 / sp1, v2 / sp2
                val = math.sqrt(q0 * q0 + q1 * q1 + q2 * q2)
                total += val
                if val > maximum:
                    maximum = val
            finite[z, y] = True if (sp_ok and math.isfinite(total)) else _row_all_finite_p64(out_res_p, out_res_p, z, y, nx, False)
            partials[row, 0] = total
            partials[row, 1] = maximum
    total, maximum = _reduce_partials64(partials, count, use_parallel)
    return total / (nz * ny * nx), maximum, finite
