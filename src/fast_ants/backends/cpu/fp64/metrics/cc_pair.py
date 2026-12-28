"""Two source-order FP64 CC updates from separable z-strip ring buffers.

Statistics along x, y and z use local coordinate anchors and Chan's parallel
merge without sliding-window variance subtraction or full-volume score arrays.
Supports arbitrary 3D radii, axial 7-load central differences and buffer reuse.
"""

import math
import numpy as np
from numba import get_num_threads, njit, prange

from fast_ants.backends.cpu.fp64.sampling_kernels import inside
from fast_ants.core.arithmetic64 import fma64


def _axial_shift_info64(geometry, origin, inverse, spacing):
    """Return ((ax0, ax1, ax2), (sgn0, sgn1, sgn2)) when geometry is unrotated axial."""
    lin = np.asarray(geometry[:3, :3], dtype=np.float64)
    if np.max(np.abs(origin)) > 1e9 or np.max(np.abs(lin)) > 1e6:
        return None
    shift = inverse @ np.diag(0.5 * np.asarray(spacing, dtype=np.float64))
    if shift.shape != (3, 3):
        return None
    axes = []
    signs = []
    for c in range(3):
        col = shift[:, c]
        nz = np.flatnonzero(np.abs(col) > 1e-12)
        if nz.size != 1:
            return None
        ax = int(nz[0])
        val = col[ax]
        if abs(val - 0.5) <= 1e-12:
            sgn = 1
        elif abs(val + 0.5) <= 1e-12:
            sgn = -1
        else:
            return None
        # Confirm grid axes align with physical axes so p ± offset[c] maps cleanly.
        if not np.allclose(lin[:, ax] * np.array([1.0 if i == c else 0.0 for i in range(3)]), lin[:, ax], atol=1e-12, rtol=0):
            return None
        axes.append(ax)
        signs.append(sgn)
    if sorted(axes) != [0, 1, 2]:
        return None
    return tuple(axes), tuple(signs)


@njit(cache=True, fastmath=False, inline="always")
def _pair_value(fixed, moving, x, y, z):
    nz, ny, nx = fixed.shape
    x, y, z = min(max(x, 0.0), nx - 1), min(max(y, 0.0), ny - 1), min(max(z, 0.0), nz - 1)
    x0, y0, z0 = int(math.floor(x)), int(math.floor(y)), int(math.floor(z))
    x1, y1, z1 = min(x0 + 1, nx - 1), min(y0 + 1, ny - 1), min(z0 + 1, nz - 1)
    dx, dy, dz = x - x0, y - y0, z - z0
    fa0, fb0 = fixed[z0, y0, x0], fixed[z0, y1, x0]
    fc0, fd0 = fixed[z1, y0, x0], fixed[z1, y1, x0]
    fa = fma64(fixed[z0, y0, x1] - fa0, dx, fa0)
    fb = fma64(fixed[z0, y1, x1] - fb0, dx, fb0)
    fc = fma64(fixed[z1, y0, x1] - fc0, dx, fc0)
    fd = fma64(fixed[z1, y1, x1] - fd0, dx, fd0)
    flo, fhi = fma64(fb - fa, dy, fa), fma64(fd - fc, dy, fc)
    fvalue = fma64(fhi - flo, dz, flo)
    ma0, mb0 = moving[z0, y0, x0], moving[z0, y1, x0]
    mc0, md0 = moving[z1, y0, x0], moving[z1, y1, x0]
    ma = fma64(moving[z0, y0, x1] - ma0, dx, ma0)
    mb = fma64(moving[z0, y1, x1] - mb0, dx, mb0)
    mc = fma64(moving[z1, y0, x1] - mc0, dx, mc0)
    md = fma64(moving[z1, y1, x1] - md0, dx, md0)
    mlo, mhi = fma64(mb - ma, dy, ma), fma64(md - mc, dy, mc)
    mvalue = fma64(mhi - mlo, dz, mlo)
    return fvalue, mvalue


@njit(cache=True, fastmath=False, inline="always")
def _x_window64(fixed, moving, z, y, x0, x1, x_out, out_1d):
    af = fixed[z, y, x0]
    am = moving[z, y, x0]
    count = x1 - x0
    sf = 0.0
    sm = 0.0
    for xx in range(x0 + 1, x1):
        sf += fixed[z, y, xx] - af
        sm += moving[z, y, xx] - am
    inv = 1.0 / float(count)
    mf = sf * inv
    mm = sm * inv
    ff = 0.0
    mm2 = 0.0
    fm = 0.0
    for xx in range(x0, x1):
        df = (fixed[z, y, xx] - af) - mf
        dm = (moving[z, y, xx] - am) - mm
        ff += df * df
        mm2 += dm * dm
        fm += df * dm
    out_1d[0, x_out] = af
    out_1d[1, x_out] = am
    out_1d[2, x_out] = mf
    out_1d[3, x_out] = mm
    out_1d[4, x_out] = ff
    out_1d[5, x_out] = mm2
    out_1d[6, x_out] = fm


@njit(cache=True, fastmath=False)
def _compute_x_row64(fixed, moving, z, y, nx, rx, out_1d):
    if rx == 2 and nx >= 5:
        for x in (0, 1):
            _x_window64(fixed, moving, z, y, 0, x + 3, x, out_1d)
        inv5 = 0.2
        for x in range(2, nx - 2):
            ux = np.uint64(x)
            af = fixed[z, y, ux - np.uint64(2)]
            am = moving[z, y, ux - np.uint64(2)]
            f1 = fixed[z, y, ux - np.uint64(1)] - af
            f2 = fixed[z, y, ux] - af
            f3 = fixed[z, y, ux + np.uint64(1)] - af
            f4 = fixed[z, y, ux + np.uint64(2)] - af
            m1 = moving[z, y, ux - np.uint64(1)] - am
            m2 = moving[z, y, ux] - am
            m3 = moving[z, y, ux + np.uint64(1)] - am
            m4 = moving[z, y, ux + np.uint64(2)] - am
            mf = (f1 + f2 + f3 + f4) * inv5
            mm = (m1 + m2 + m3 + m4) * inv5
            d0f = -mf
            d1f = f1 - mf
            d2f = f2 - mf
            d3f = f3 - mf
            d4f = f4 - mf
            d0m = -mm
            d1m = m1 - mm
            d2m = m2 - mm
            d3m = m3 - mm
            d4m = m4 - mm
            out_1d[0, ux] = af
            out_1d[1, ux] = am
            out_1d[2, ux] = mf
            out_1d[3, ux] = mm
            out_1d[4, ux] = d0f * d0f + d1f * d1f + d2f * d2f + d3f * d3f + d4f * d4f
            out_1d[5, ux] = d0m * d0m + d1m * d1m + d2m * d2m + d3m * d3m + d4m * d4m
            out_1d[6, ux] = d0f * d0m + d1f * d1m + d2f * d2m + d3f * d3m + d4f * d4m
        for x in (nx - 2, nx - 1):
            _x_window64(fixed, moving, z, y, x - 2, nx, x, out_1d)
        return
    for x in range(nx):
        _x_window64(fixed, moving, z, y, max(0, x - rx), min(nx, x + rx + 1), x, out_1d)


def _build_antisym_stencil64(shift, spacing):
    """Precompute at most 8 nonzero antisymmetric trilinear difference pairs per channel."""
    offsets = np.zeros((3, 8, 3), dtype=np.int32)
    weights = np.zeros((3, 8), dtype=np.float64)
    counts = np.zeros(3, dtype=np.int32)
    max_dx = 0; max_dy = 0; max_dz = 0
    for c in range(3):
        sx, sy, sz = float(shift[0, c]), float(shift[1, c]), float(shift[2, c])
        sp = float(spacing[c])
        if not (math.isfinite(sx) and math.isfinite(sy) and math.isfinite(sz) and math.isfinite(sp) and sp > 0.0):
            return offsets, weights, counts, 1 << 20, 1 << 20, 1 << 20, False
        # Snap near-integer shift noise from matrix inversion before floor().
        if abs(sx - round(sx)) <= 1e-14:
            sx = float(round(sx))
        if abs(sy - round(sy)) <= 1e-14:
            sy = float(round(sy))
        if abs(sz - round(sz)) <= 1e-14:
            sz = float(round(sz))
        ix = int(math.floor(sx)); fx = sx - ix
        iy = int(math.floor(sy)); fy = sy - iy
        iz = int(math.floor(sz)); fz = sz - iz
        n = 0
        for dz_b in (0, 1):
            wz = fz if dz_b else (1.0 - fz)
            dz = iz + dz_b
            for dy_b in (0, 1):
                wy = fy if dy_b else (1.0 - fy)
                dy = iy + dy_b
                for dx_b in (0, 1):
                    wx = fx if dx_b else (1.0 - fx)
                    dx = ix + dx_b
                    if dx == 0 and dy == 0 and dz == 0:
                        continue
                    w = (wx * wy * wz) / sp
                    if w != 0.0:
                        offsets[c, n, 0] = dz
                        offsets[c, n, 1] = dy
                        offsets[c, n, 2] = dx
                        weights[c, n] = w
                        n += 1
                        if abs(dx) > max_dx: max_dx = abs(dx)
                        if abs(dy) > max_dy: max_dy = abs(dy)
                        if abs(dz) > max_dz: max_dz = abs(dz)
        counts[c] = n
    return offsets, weights, counts, max_dx, max_dy, max_dz, True


@njit(cache=True, fastmath=False, error_model="numpy")
def _build_xy_strip64(fixed, moving, z, rx, ry, x_counts_f, ring_y, yf, ym, mf, mm, ff, mm2, fm, out_strip, yb, ye):
    _, ny, nx = fixed.shape
    ring_y_len = 2 * ry + 1
    pre_lo = max(0, yb - ry)
    pre_hi = min(ny - 1, yb + ry)
    for yy in range(pre_lo, pre_hi + 1):
        _compute_x_row64(fixed, moving, z, yy, nx, rx, ring_y[yy % ring_y_len])
    for y in range(yb, ye):
        yy_in = y + ry
        if yy_in < ny and yy_in > pre_hi:
            _compute_x_row64(fixed, moving, z, yy_in, nx, rx, ring_y[yy_in % ring_y_len])
        dy_out = y - yb
        y0 = max(0, y - ry)
        y1 = min(ny, y + ry + 1)
        s0 = y0 % ring_y_len
        for x in range(nx):
            ux = np.uint64(x)
            yf[ux] = ring_y[s0, 0, ux]
            ym[ux] = ring_y[s0, 1, ux]
            mf[ux] = ring_y[s0, 2, ux]
            mm[ux] = ring_y[s0, 3, ux]
            ff[ux] = ring_y[s0, 4, ux]
            mm2[ux] = ring_y[s0, 5, ux]
            fm[ux] = ring_y[s0, 6, ux]
        k = 1
        for yy in range(y0 + 1, y1):
            k += 1
            sy = yy % ring_y_len
            frac = 1.0 / float(k)
            scale_y = float(k - 1) * frac
            for x in range(nx):
                ux = np.uint64(x)
                cw = x_counts_f[ux] * scale_y
                df = (ring_y[sy, 0, ux] - yf[ux]) + (ring_y[sy, 2, ux] - mf[ux])
                dm = (ring_y[sy, 1, ux] - ym[ux]) + (ring_y[sy, 3, ux] - mm[ux])
                mf[ux] += df * frac
                mm[ux] += dm * frac
                ff[ux] = ff[ux] + ring_y[sy, 4, ux] + df * df * cw
                mm2[ux] = mm2[ux] + ring_y[sy, 5, ux] + dm * dm * cw
                fm[ux] = fm[ux] + ring_y[sy, 6, ux] + df * dm * cw
        for x in range(nx):
            ux = np.uint64(x)
            out_strip[0, dy_out, ux] = yf[ux]
            out_strip[1, dy_out, ux] = ym[ux]
            out_strip[2, dy_out, ux] = mf[ux]
            out_strip[3, dy_out, ux] = mm[ux]
            out_strip[4, dy_out, ux] = ff[ux]
            out_strip[5, dy_out, ux] = mm2[ux]
            out_strip[6, dy_out, ux] = fm[ux]


@njit(cache=True, fastmath=False, inline="always")
def _fast_floor64(x):
    i = int(x)
    return i - 1 if x < float(i) else i


@njit(cache=True, fastmath=False, inline="always")
def _pair_value_interior64(fixed, moving, x, y, z):
    x0, y0, z0 = _fast_floor64(x), _fast_floor64(y), _fast_floor64(z)
    x1, y1, z1 = x0 + 1, y0 + 1, z0 + 1
    dx, dy, dz = x - x0, y - y0, z - z0
    fa0, fb0 = fixed[z0, y0, x0], fixed[z0, y1, x0]
    fc0, fd0 = fixed[z1, y0, x0], fixed[z1, y1, x0]
    fa = fma64(fixed[z0, y0, x1] - fa0, dx, fa0)
    fb = fma64(fixed[z0, y1, x1] - fb0, dx, fb0)
    fc = fma64(fixed[z1, y0, x1] - fc0, dx, fc0)
    fd = fma64(fixed[z1, y1, x1] - fd0, dx, fd0)
    flo, fhi = fma64(fb - fa, dy, fa), fma64(fd - fc, dy, fc)
    fvalue = fma64(fhi - flo, dz, flo)
    ma0, mb0 = moving[z0, y0, x0], moving[z0, y1, x0]
    mc0, md0 = moving[z1, y0, x0], moving[z1, y1, x0]
    ma = fma64(moving[z0, y0, x1] - ma0, dx, ma0)
    mb = fma64(moving[z0, y1, x1] - mb0, dx, mb0)
    mc = fma64(moving[z1, y0, x1] - mc0, dx, mc0)
    md = fma64(moving[z1, y1, x1] - md0, dx, md0)
    mlo, mhi = fma64(mb - ma, dy, ma), fma64(md - mc, dy, mc)
    mvalue = fma64(mhi - mlo, dz, mlo)
    return fvalue, mvalue


@njit(cache=True, fastmath=False, inline="always")
def _oblique_shift_interior64(fixed, moving, z, y, x,
                              s00, s10, s20, s01, s11, s21, s02, s12, s22,
                              inv_sp0, inv_sp1, inv_sp2, fw, rw, forward, reverse):
    fx, fy, fz = float(x), float(y), float(z)
    pf0, pm0 = _pair_value_interior64(fixed, moving, fx + s00, fy + s10, fz + s20)
    nf0, nm0 = _pair_value_interior64(fixed, moving, fx - s00, fy - s10, fz - s20)
    forward[0, z, y, x] = fw * ((pm0 - nm0) * inv_sp0)
    reverse[0, z, y, x] = rw * ((pf0 - nf0) * inv_sp0)
    pf1, pm1 = _pair_value_interior64(fixed, moving, fx + s01, fy + s11, fz + s21)
    nf1, nm1 = _pair_value_interior64(fixed, moving, fx - s01, fy - s11, fz - s21)
    forward[1, z, y, x] = fw * ((pm1 - nm1) * inv_sp1)
    reverse[1, z, y, x] = rw * ((pf1 - nf1) * inv_sp1)
    pf2, pm2 = _pair_value_interior64(fixed, moving, fx + s02, fy + s12, fz + s22)
    nf2, nm2 = _pair_value_interior64(fixed, moving, fx - s02, fy - s12, fz - s22)
    forward[2, z, y, x] = fw * ((pm2 - nm2) * inv_sp2)
    reverse[2, z, y, x] = rw * ((pf2 - nf2) * inv_sp2)


@njit(cache=True, fastmath=False, inline="always")
def _oblique_shift_boundary64(fixed, moving, z, y, x, nz, ny, nx,
                              s00, s10, s20, s01, s11, s21, s02, s12, s22,
                              inv_sp0, inv_sp1, inv_sp2, fw, rw, forward, reverse):
    fx, fy, fz = float(x), float(y), float(z)
    px, py, pz = fx + s00, fy + s10, fz + s20
    mx, my, mz = fx - s00, fy - s10, fz - s20
    if inside(mx, my, mz, nx, ny, nz) and inside(px, py, pz, nx, ny, nz):
        pf, pm = _pair_value(fixed, moving, px, py, pz)
        nf, nm = _pair_value(fixed, moving, mx, my, mz)
        forward[0, z, y, x] = fw * ((pm - nm) * inv_sp0)
        reverse[0, z, y, x] = rw * ((pf - nf) * inv_sp0)
    else:
        forward[0, z, y, x] = 0.0
        reverse[0, z, y, x] = 0.0
    px, py, pz = fx + s01, fy + s11, fz + s21
    mx, my, mz = fx - s01, fy - s11, fz - s21
    if inside(mx, my, mz, nx, ny, nz) and inside(px, py, pz, nx, ny, nz):
        pf, pm = _pair_value(fixed, moving, px, py, pz)
        nf, nm = _pair_value(fixed, moving, mx, my, mz)
        forward[1, z, y, x] = fw * ((pm - nm) * inv_sp1)
        reverse[1, z, y, x] = rw * ((pf - nf) * inv_sp1)
    else:
        forward[1, z, y, x] = 0.0
        reverse[1, z, y, x] = 0.0
    px, py, pz = fx + s02, fy + s12, fz + s22
    mx, my, mz = fx - s02, fy - s12, fz - s22
    if inside(mx, my, mz, nx, ny, nz) and inside(px, py, pz, nx, ny, nz):
        pf, pm = _pair_value(fixed, moving, px, py, pz)
        nf, nm = _pair_value(fixed, moving, mx, my, mz)
        forward[2, z, y, x] = fw * ((pm - nm) * inv_sp2)
        reverse[2, z, y, x] = rw * ((pf - nf) * inv_sp2)
    else:
        forward[2, z, y, x] = 0.0
        reverse[2, z, y, x] = 0.0


@njit(cache=True, fastmath=False, inline="always")
def _axis_grad64(arr, anchor, z, y, x, nz, ny, nx, ax, sgn, inv_sp):
    if ax == 0:
        if nx < 2 or x >= nx - 1:
            return 0.0
        pos = (arr[z, y, x + 1] - anchor) * 0.5
        neg = ((arr[z, y, x - 1] - anchor) + (anchor - arr[z, y, x - 1]) * 0.5) if x > 0 else 0.0
    elif ax == 1:
        if ny < 2 or y >= ny - 1:
            return 0.0
        pos = (arr[z, y + 1, x] - anchor) * 0.5
        neg = ((arr[z, y - 1, x] - anchor) + (anchor - arr[z, y - 1, x]) * 0.5) if y > 0 else 0.0
    else:
        if nz < 2 or z >= nz - 1:
            return 0.0
        pos = (arr[z + 1, y, x] - anchor) * 0.5
        neg = ((arr[z - 1, y, x] - anchor) + (anchor - arr[z - 1, y, x]) * 0.5) if z > 0 else 0.0
    diff = (pos - neg) if sgn > 0 else (neg - pos)
    return diff * inv_sp


@njit(cache=True, fastmath=False, inline="always")
def _oblique_gradients64(fixed, moving, z, y, x, geometry, origin, inverse, spacing,
                         point, negative, positive, grad_f, grad_m):
    nz, ny, nx = fixed.shape
    eps10 = 10.0 * np.finfo(np.float64).eps
    for i in range(3):
        point[i] = geometry[i, 3] + geometry[i, 0] * x + geometry[i, 1] * y + geometry[i, 2] * z
    for c in range(3):
        offset = 0.5 * spacing[c]
        for i in range(3):
            minus = 0.0
            plus = 0.0
            for j in range(3):
                coord = point[j] - origin[j]
                minus += inverse[i, j] * (coord - (offset if c == j else 0.0))
                plus += inverse[i, j] * (coord + (offset if c == j else 0.0))
            negative[i] = minus
            positive[i] = plus
        delta = (point[c] + offset) - (point[c] - offset)
        if (inside(negative[0], negative[1], negative[2], nx, ny, nz) and
                inside(positive[0], positive[1], positive[2], nx, ny, nz) and
                delta > eps10):
            pf, pm = _pair_value(fixed, moving, positive[0], positive[1], positive[2])
            nf, nm = _pair_value(fixed, moving, negative[0], negative[1], negative[2])
            grad_f[c] = (pf - nf) / delta
            grad_m[c] = (pm - nm) / delta
        else:
            grad_f[c] = 0.0
            grad_m[c] = 0.0


@njit(cache=True, fastmath=False, inline="always")
def _oblique_stencil_interior64(f_flat, m_flat, idx, z, y, x,
                                deltas, weights, cnt0, cnt1, cnt2,
                                fw, rw, forward, reverse):
    gm = 0.0; gf = 0.0
    for k in range(cnt0):
        d = deltas[0, k]; w = weights[0, k]
        gm += w * (m_flat[idx + d] - m_flat[idx - d])
        gf += w * (f_flat[idx + d] - f_flat[idx - d])
    forward[0, z, y, x] = fw * gm
    reverse[0, z, y, x] = rw * gf
    gm = 0.0; gf = 0.0
    for k in range(cnt1):
        d = deltas[1, k]; w = weights[1, k]
        gm += w * (m_flat[idx + d] - m_flat[idx - d])
        gf += w * (f_flat[idx + d] - f_flat[idx - d])
    forward[1, z, y, x] = fw * gm
    reverse[1, z, y, x] = rw * gf
    gm = 0.0; gf = 0.0
    for k in range(cnt2):
        d = deltas[2, k]; w = weights[2, k]
        gm += w * (m_flat[idx + d] - m_flat[idx - d])
        gf += w * (f_flat[idx + d] - f_flat[idx - d])
    forward[2, z, y, x] = fw * gm
    reverse[2, z, y, x] = rw * gf


@njit(cache=True, fastmath=False, error_model="numpy", parallel=True)
def _work_separable64(fixed, moving, radii, geometry, origin, inverse, spacing,
                      fast_shift, shift, forward, reverse, is_axial, ax0, ax1, ax2, s0, s1, s2,
                      stencil_ok, st_offsets, st_weights, st_counts, st_mx, st_my, st_mz,
                      nz_slabs, ny_strips, strip_ny):
    nz, ny, nx = fixed.shape
    ny_nx = np.int64(ny) * np.int64(nx)
    f_flat = fixed.reshape(-1)
    m_flat = moving.reshape(-1)
    rx = min(int(radii[0]), nx - 1)
    ry = min(int(radii[1]), ny - 1)
    rz = min(int(radii[2]), nz - 1)
    ring_y_len = 2 * ry + 1
    ring_z_len = 2 * rz + 1
    x_counts_f = np.empty(nx, np.float64)
    for x in range(nx):
        x_counts_f[x] = float(min(nx, x + rx + 1) - max(0, x - rx))
    y_counts_f = np.empty(ny, np.float64)
    for y in range(ny):
        y_counts_f[y] = float(min(ny, y + ry + 1) - max(0, y - ry))

    inv_sp0 = 1.0 / spacing[0]
    inv_sp1 = 1.0 / spacing[1]
    inv_sp2 = 1.0 / spacing[2]
    epsilon = np.finfo(np.float64).eps

    s00, s10, s20 = shift[0, 0], shift[1, 0], shift[2, 0]
    s01, s11, s21 = shift[0, 1], shift[1, 1], shift[2, 1]
    s02, s12, s22 = shift[0, 2], shift[1, 2], shift[2, 2]
    mx = nx; my = ny; mz = nz
    if fast_shift and stencil_ok and nx <= 1048576 and ny <= 1048576 and nz <= 1048576:
        mx = max(st_mx, int(math.ceil(max(abs(s00), max(abs(s01), abs(s02)))))) + 1
        my = max(st_my, int(math.ceil(max(abs(s10), max(abs(s11), abs(s12)))))) + 1
        mz = max(st_mz, int(math.ceil(max(abs(s20), max(abs(s21), abs(s22)))))) + 1
    ix_lo, ix_hi = mx, nx - 1 - mx
    iy_lo, iy_hi = my, ny - 1 - my
    iz_lo, iz_hi = mz, nz - 1 - mz
    deltas = np.zeros((3, 8), np.int64)
    for c in range(3):
        for k in range(st_counts[c]):
            deltas[c, k] = (np.int64(st_offsets[c, k, 0]) * ny_nx +
                            np.int64(st_offsets[c, k, 1]) * nx +
                            np.int64(st_offsets[c, k, 2]))
    cnt0, cnt1, cnt2 = st_counts[0], st_counts[1], st_counts[2]

    tasks = nz_slabs * ny_strips
    row_scores = np.zeros((nz, ny), np.float64)

    for task in prange(tasks):
        t = np.int64(task)
        tz = t // ny_strips
        ty = t - tz * ny_strips
        z_begin = (nz * tz) // nz_slabs
        z_end = (nz * (tz + 1)) // nz_slabs
        yb = ty * strip_ny
        ye = min(ny, yb + strip_ny)
        if z_begin >= z_end or yb >= ye:
            continue
        sy_len = ye - yb
        ring_y = np.empty((ring_y_len, 7, nx), np.float64)
        ring_2d = np.empty((ring_z_len, 7, sy_len, nx), np.float64)
        yf = np.empty(nx, np.float64); ym = np.empty(nx, np.float64)
        mf = np.empty(nx, np.float64); mm = np.empty(nx, np.float64)
        ff = np.empty(nx, np.float64); mm2 = np.empty(nx, np.float64); fm = np.empty(nx, np.float64)
        zaf = np.empty(nx, np.float64); zam = np.empty(nx, np.float64)
        zmf = np.empty(nx, np.float64); zmm = np.empty(nx, np.float64)
        zff = np.empty(nx, np.float64); zmm2 = np.empty(nx, np.float64); zfm = np.empty(nx, np.float64)
        point = np.empty(3, np.float64)
        negative = np.empty(3, np.float64)
        positive = np.empty(3, np.float64)
        grad_f = np.empty(3, np.float64)
        grad_m = np.empty(3, np.float64)

        z_pre_lo = max(0, z_begin - rz)
        z_pre_hi = min(nz - 1, z_begin + rz)
        for zz in range(z_pre_lo, z_pre_hi + 1):
            _build_xy_strip64(fixed, moving, zz, rx, ry, x_counts_f, ring_y,
                              yf, ym, mf, mm, ff, mm2, fm, ring_2d[zz % ring_z_len], yb, ye)
        cur_z_hi = z_pre_hi
        for z in range(z_begin, z_end):
            z_in = z + rz
            if z_in < nz and z_in > cur_z_hi:
                _build_xy_strip64(fixed, moving, z_in, rx, ry, x_counts_f, ring_y,
                                  yf, ym, mf, mm, ff, mm2, fm, ring_2d[z_in % ring_z_len], yb, ye)
                cur_z_hi = z_in
            z_interior = not is_axial and fast_shift and stencil_ok and iz_lo <= z < iz_hi
            z0 = max(0, z - rz)
            z1 = min(nz, z + rz + 1)
            sz0 = z0 % ring_z_len
            for y in range(yb, ye):
                sy_idx = y - yb
                yc_f = y_counts_f[y]
                row_sc = 0.0
                row_int = z_interior and iy_lo <= y < iy_hi
                row_base = np.int64(z) * ny_nx + np.int64(y) * nx
                for x in range(nx):
                    ux = np.uint64(x)
                    zaf[ux] = ring_2d[sz0, 0, sy_idx, ux]; zam[ux] = ring_2d[sz0, 1, sy_idx, ux]
                    zmf[ux] = ring_2d[sz0, 2, sy_idx, ux]; zmm[ux] = ring_2d[sz0, 3, sy_idx, ux]
                    zff[ux] = ring_2d[sz0, 4, sy_idx, ux]; zmm2[ux] = ring_2d[sz0, 5, sy_idx, ux]; zfm[ux] = ring_2d[sz0, 6, sy_idx, ux]
                k = 1
                for zz in range(z0 + 1, z1):
                    k += 1
                    sz = zz % ring_z_len
                    frac = 1.0 / float(k)
                    scale_z = yc_f * float(k - 1) * frac
                    for x in range(nx):
                        ux = np.uint64(x)
                        cw = x_counts_f[ux] * scale_z
                        df = (ring_2d[sz, 0, sy_idx, ux] - zaf[ux]) + (ring_2d[sz, 2, sy_idx, ux] - zmf[ux])
                        dm = (ring_2d[sz, 1, sy_idx, ux] - zam[ux]) + (ring_2d[sz, 3, sy_idx, ux] - zmm[ux])
                        zmf[ux] += df * frac; zmm[ux] += dm * frac
                        zff[ux] = zff[ux] + ring_2d[sz, 4, sy_idx, ux] + df * df * cw
                        zmm2[ux] = zmm2[ux] + ring_2d[sz, 5, sy_idx, ux] + dm * dm * cw
                        zfm[ux] = zfm[ux] + ring_2d[sz, 6, sy_idx, ux] + df * dm * cw
                for x in range(nx):
                    ff_v = zff[x]; mm2_v = zmm2[x]; fm_v = zfm[x]
                    product = ff_v * mm2_v
                    score = 1.0
                    if abs(product) > epsilon:
                        score = fm_v * fm_v / product
                    row_sc -= score
                    if ff_v > epsilon and mm2_v > epsilon:
                        anchor_f = fixed[z, y, x]
                        anchor_m = moving[z, y, x]
                        centre_f = (anchor_f - zaf[x]) - zmf[x]
                        centre_m = (anchor_m - zam[x]) - zmm[x]
                        fw = 2.0 * fm_v / product * (centre_f - fm_v / mm2_v * centre_m)
                        rw = 2.0 * fm_v / product * (centre_m - fm_v / ff_v * centre_f)
                        if is_axial:
                            gf0 = _axis_grad64(fixed, anchor_f, z, y, x, nz, ny, nx, ax0, s0, inv_sp0)
                            gf1 = _axis_grad64(fixed, anchor_f, z, y, x, nz, ny, nx, ax1, s1, inv_sp1)
                            gf2 = _axis_grad64(fixed, anchor_f, z, y, x, nz, ny, nx, ax2, s2, inv_sp2)
                            gm0 = _axis_grad64(moving, anchor_m, z, y, x, nz, ny, nx, ax0, s0, inv_sp0)
                            gm1 = _axis_grad64(moving, anchor_m, z, y, x, nz, ny, nx, ax1, s1, inv_sp1)
                            gm2 = _axis_grad64(moving, anchor_m, z, y, x, nz, ny, nx, ax2, s2, inv_sp2)
                            forward[0, z, y, x] = fw * gm0; forward[1, z, y, x] = fw * gm1; forward[2, z, y, x] = fw * gm2
                            reverse[0, z, y, x] = rw * gf0; reverse[1, z, y, x] = rw * gf1; reverse[2, z, y, x] = rw * gf2
                        elif row_int and ix_lo <= x < ix_hi:
                            _oblique_stencil_interior64(
                                f_flat, m_flat, row_base + x, z, y, x,
                                deltas, st_weights, cnt0, cnt1, cnt2,
                                fw, rw, forward, reverse)
                        elif fast_shift:
                            _oblique_shift_boundary64(fixed, moving, z, y, x, nz, ny, nx,
                                                      s00, s10, s20, s01, s11, s21, s02, s12, s22,
                                                      inv_sp0, inv_sp1, inv_sp2, fw, rw, forward, reverse)
                        else:
                            _oblique_gradients64(fixed, moving, z, y, x, geometry, origin, inverse,
                                                 spacing, point, negative, positive, grad_f, grad_m)
                            forward[0, z, y, x] = fw * grad_m[0]; forward[1, z, y, x] = fw * grad_m[1]; forward[2, z, y, x] = fw * grad_m[2]
                            reverse[0, z, y, x] = rw * grad_f[0]; reverse[1, z, y, x] = rw * grad_f[1]; reverse[2, z, y, x] = rw * grad_f[2]
                    else:
                        forward[0, z, y, x] = 0.0; forward[1, z, y, x] = 0.0; forward[2, z, y, x] = 0.0
                        reverse[0, z, y, x] = 0.0; reverse[1, z, y, x] = 0.0; reverse[2, z, y, x] = 0.0
                row_scores[z, y] = row_sc

    fs = 0.0
    for z in range(nz):
        for y in range(ny):
            fs += row_scores[z, y]
    return fs, fs


def local_cc_pair(fixed, moving, radii, geometry, origin, inverse, spacing, *,
                  out_forward=None, out_reverse=None):
    shape = (3, *fixed.shape)
    forward = np.empty(shape, np.float64) if out_forward is None else out_forward
    reverse = np.empty(shape, np.float64) if out_reverse is None else out_reverse
    if forward.shape != shape or reverse.shape != shape:
        raise ValueError("Reusable CC update buffers must match (3, *image.shape)")
    axial = _axial_shift_info64(geometry, origin, inverse, spacing)
    if axial is not None:
        (ax0, ax1, ax2), (s0, s1, s2) = axial
        is_axial = True
    else:
        ax0, ax1, ax2, s0, s1, s2 = 0, 1, 2, 1, 1, 1
        is_axial = False
    fast_shift = (
        not is_axial
        and np.isfinite(origin).all()
        and np.isfinite(geometry).all()
        and np.isfinite(inverse).all()
        and np.isfinite(spacing).all()
        and np.max(np.abs(origin)) <= 1e7
        and np.max(np.abs(geometry[:3, :3])) <= 1e4
        and np.all(spacing > 1e-6)
    )
    shift = (
        np.ascontiguousarray(inverse @ np.diag(0.5 * np.asarray(spacing, dtype=np.float64)), dtype=np.float64)
        if fast_shift else np.zeros((3, 3), dtype=np.float64)
    )
    if fast_shift and not (np.isfinite(shift).all() and np.max(np.abs(shift)) <= 16.0):
        fast_shift = False
    if fast_shift:
        st_offsets, st_weights, st_counts, st_mx, st_my, st_mz, stencil_ok = _build_antisym_stencil64(shift, spacing)
    else:
        st_offsets = np.zeros((3, 8, 3), np.int32)
        st_weights = np.zeros((3, 8), np.float64)
        st_counts = np.zeros(3, np.int32)
        st_mx = st_my = st_mz = 0
        stencil_ok = False
    if not fixed.flags.c_contiguous:
        fixed = np.ascontiguousarray(fixed, np.float64)
    if not moving.flags.c_contiguous:
        moving = np.ascontiguousarray(moving, np.float64)
    nz, ny, _ = fixed.shape
    use_parallel = fixed.size >= 16384 and get_num_threads() > 1
    if use_parallel:
        target_tasks = max(1, get_num_threads() * 2)
        strip_ny = min(64 if ny >= 64 else 32, ny)
        ny_strips = max(1, (ny + strip_ny - 1) // strip_ny)
        nz_slabs = min(nz, max(1, (target_tasks + ny_strips - 1) // ny_strips))
    else:
        strip_ny = ny
        ny_strips = 1
        nz_slabs = 1
    fs, rs = _work_separable64(
        fixed, moving, radii, geometry, origin, inverse, spacing,
        fast_shift, shift, forward, reverse, is_axial, ax0, ax1, ax2, s0, s1, s2,
        stencil_ok, st_offsets, st_weights, st_counts, st_mx, st_my, st_mz,
        nz_slabs, ny_strips, strip_ny,
    )
    return fs, rs, forward, reverse
