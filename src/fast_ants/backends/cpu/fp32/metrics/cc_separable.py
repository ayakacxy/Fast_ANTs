"""Separable z-strip ring-buffer unmasked FP32 CC without sliding-window subtraction.

Each z slab maintains a rolling buffer of 2D (x, y) centered statistics along z
and a tiny 1D ring buffer along y per new z slice. Statistics along x, y and z
combine via Chan's parallel pairwise formula from local coordinate anchors,
preserving large-DC cancellation and zero-variance guards. Score reduction stays
per-slab in registers, avoiding a full-volume score allocation.
"""

import numpy as np
from numba import get_num_threads, njit, prange

from fast_ants.backends.cpu.fp32.kernels import CC_EPS, HALF, ONE, TWO, ZERO, add32
from fast_ants.backends.cpu.fp32.metrics.cc_queue import _gradient_updates32


def _axial_shift_info(shift):
    """Return ((axis_c...), (sign_c...)) if shift is an exact axial half-voxel map."""
    s = np.asarray(shift, np.float32)
    if s.shape != (3, 3):
        return None
    axes = []
    signs = []
    for c in range(3):
        col = s[:, c]
        nz = np.flatnonzero(col != np.float32(0))
        if nz.size != 1:
            return None
        ax = int(nz[0])
        val = col[ax]
        if val == np.float32(0.5):
            sgn = 1
        elif val == np.float32(-0.5):
            sgn = -1
        else:
            return None
        axes.append(ax)
        signs.append(sgn)
    if sorted(axes) != [0, 1, 2]:
        return None
    return tuple(axes), tuple(signs)


@njit(cache=True, fastmath=False, inline='always')
def _x_window_scalar(fixed, moving, z, y, x0, x1, x_out, out_1d):
    """Centered 1D statistics on [x0, x1) anchored at x0."""
    af = fixed[z, y, x0]
    am = moving[z, y, x0]
    count = x1 - x0
    sf = ZERO
    sm = ZERO
    for xx in range(x0 + 1, x1):
        sf += fixed[z, y, xx] - af
        sm += moving[z, y, xx] - am
    inv = ONE / np.float32(count)
    mf = sf * inv
    mm = sm * inv
    ff = ZERO
    mm2 = ZERO
    fm = ZERO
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


@njit(cache=True, fastmath=False, error_model='numpy')
def _compute_x_row_r2(fixed, moving, z, y, nx, out_1d):
    """Fast path for radius==2 along x with unrolled width-5 interior."""
    if nx <= 4:
        for x in range(nx):
            x0 = max(0, x - 2)
            x1 = min(nx, x + 3)
            _x_window_scalar(fixed, moving, z, y, x0, x1, x, out_1d)
        return
    for x in (0, 1):
        _x_window_scalar(fixed, moving, z, y, 0, x + 3, x, out_1d)
    inv5 = np.float32(0.2)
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
        _x_window_scalar(fixed, moving, z, y, x - 2, nx, x, out_1d)


@njit(cache=True, fastmath=False)
def _compute_x_row_generic(fixed, moving, z, y, nx, rx, out_1d):
    if rx == 2:
        _compute_x_row_r2(fixed, moving, z, y, nx, out_1d)
        return
    for x in range(nx):
        x0 = max(0, x - rx)
        x1 = min(nx, x + rx + 1)
        _x_window_scalar(fixed, moving, z, y, x0, x1, x, out_1d)


def _build_antisym_stencil32(shift, spacing):
    """Precompute at most 8 nonzero antisymmetric trilinear difference pairs per channel."""
    offsets = np.zeros((3, 8, 3), dtype=np.int32)
    weights = np.zeros((3, 8), dtype=np.float32)
    counts = np.zeros(3, dtype=np.int32)
    max_dx = 0; max_dy = 0; max_dz = 0
    for c in range(3):
        sx, sy, sz = float(shift[0, c]), float(shift[1, c]), float(shift[2, c])
        sp = float(spacing[c])
        if not (np.isfinite(sx) and np.isfinite(sy) and np.isfinite(sz) and np.isfinite(sp) and sp > 0.0):
            return offsets, weights, counts, 1 << 20, 1 << 20, 1 << 20, False
        # Snap near-integer shift noise from matrix inversion before floor().
        if abs(sx - round(sx)) <= 1e-7:
            sx = float(round(sx))
        if abs(sy - round(sy)) <= 1e-7:
            sy = float(round(sy))
        if abs(sz - round(sz)) <= 1e-7:
            sz = float(round(sz))
        ix = int(np.floor(sx)); fx = sx - ix
        iy = int(np.floor(sy)); fy = sy - iy
        iz = int(np.floor(sz)); fz = sz - iz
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
                    w = np.float32((wx * wy * wz) / sp)
                    if w != np.float32(0.0):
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


@njit(cache=True, fastmath=False, error_model='numpy')
def _build_xy_strip(fixed, moving, z, rx, ry, x_counts_f, ring_y, yf, ym, mf, mm, ff, mm2, fm, out_strip, yb, ye):
    """Build 2D (y, x) window statistics for slice z over [yb, ye) with vectorized y-merge."""
    _, ny, nx = fixed.shape
    ring_y_len = 2 * ry + 1
    pre_lo = max(0, yb - ry)
    pre_hi = min(ny - 1, yb + ry)
    for yy in range(pre_lo, pre_hi + 1):
        _compute_x_row_generic(fixed, moving, z, yy, nx, rx, ring_y[yy % ring_y_len])
    for y in range(yb, ye):
        yy_in = y + ry
        if yy_in < ny and yy_in > pre_hi:
            _compute_x_row_generic(fixed, moving, z, yy_in, nx, rx, ring_y[yy_in % ring_y_len])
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
            frac = ONE / np.float32(k)
            scale_y = np.float32(k - 1) * frac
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


@njit(cache=True, fastmath=False, inline='always')
def _fast_floor32(x):
    i = int(x)
    return i - 1 if x < np.float32(i) else i


@njit(cache=True, fastmath=False, inline='always')
def _pair_shift_interior32(fixed, moving, x, y, z, fixed_anchor, moving_anchor):
    x0 = _fast_floor32(x); y0 = _fast_floor32(y); z0 = _fast_floor32(z)
    x1 = x0 + 1; y1 = y0 + 1; z1 = z0 + 1
    dx = x - np.float32(x0); dy = y - np.float32(y0); dz = z - np.float32(z0)
    f000 = fixed[z0, y0, x0]; f010 = fixed[z0, y1, x0]
    f001 = fixed[z1, y0, x0]; f011 = fixed[z1, y1, x0]
    a = (f000 - fixed_anchor) + (fixed[z0, y0, x1] - f000) * dx
    b = (f010 - fixed_anchor) + (fixed[z0, y1, x1] - f010) * dx
    c = (f001 - fixed_anchor) + (fixed[z1, y0, x1] - f001) * dx
    d = (f011 - fixed_anchor) + (fixed[z1, y1, x1] - f011) * dx
    lo, hi = a + (b - a) * dy, c + (d - c) * dy
    fvalue = lo + (hi - lo) * dz
    m000 = moving[z0, y0, x0]; m010 = moving[z0, y1, x0]
    m001 = moving[z1, y0, x0]; m011 = moving[z1, y1, x0]
    a = (m000 - moving_anchor) + (moving[z0, y0, x1] - m000) * dx
    b = (m010 - moving_anchor) + (moving[z0, y1, x1] - m010) * dx
    c = (m001 - moving_anchor) + (moving[z1, y0, x1] - m001) * dx
    d = (m011 - moving_anchor) + (moving[z1, y1, x1] - m011) * dx
    lo, hi = a + (b - a) * dy, c + (d - c) * dy
    mvalue = lo + (hi - lo) * dz
    return fvalue, mvalue


@njit(cache=True, fastmath=False, inline='always')
def _oblique_interior32(fixed, moving, z, y, x, anchor_f, anchor_m,
                        s00, s10, s20, s01, s11, s21, s02, s12, s22,
                        inv_sp0, inv_sp1, inv_sp2, fwd_w, rev_w, forward, reverse):
    fx, fy, fz = np.float32(x), np.float32(y), np.float32(z)
    pf0, pm0 = _pair_shift_interior32(fixed, moving, fx + s00, fy + s10, fz + s20, anchor_f, anchor_m)
    nf0, nm0 = _pair_shift_interior32(fixed, moving, fx - s00, fy - s10, fz - s20, anchor_f, anchor_m)
    forward[0, z, y, x] = fwd_w * ((pm0 - nm0) * inv_sp0)
    reverse[0, z, y, x] = rev_w * ((pf0 - nf0) * inv_sp0)
    pf1, pm1 = _pair_shift_interior32(fixed, moving, fx + s01, fy + s11, fz + s21, anchor_f, anchor_m)
    nf1, nm1 = _pair_shift_interior32(fixed, moving, fx - s01, fy - s11, fz - s21, anchor_f, anchor_m)
    forward[1, z, y, x] = fwd_w * ((pm1 - nm1) * inv_sp1)
    reverse[1, z, y, x] = rev_w * ((pf1 - nf1) * inv_sp1)
    pf2, pm2 = _pair_shift_interior32(fixed, moving, fx + s02, fy + s12, fz + s22, anchor_f, anchor_m)
    nf2, nm2 = _pair_shift_interior32(fixed, moving, fx - s02, fy - s12, fz - s22, anchor_f, anchor_m)
    forward[2, z, y, x] = fwd_w * ((pm2 - nm2) * inv_sp2)
    reverse[2, z, y, x] = rev_w * ((pf2 - nf2) * inv_sp2)


@njit(cache=True, fastmath=False, inline='always')
def _axis_grad(arr, anchor, z, y, x, nz, ny, nx, ax, sgn, inv_sp):
    if ax == 0:
        if nx < 2 or x >= nx - 1:
            return ZERO
        pos = (arr[z, y, x + 1] - anchor) * HALF
        neg = ((arr[z, y, x - 1] - anchor) + (anchor - arr[z, y, x - 1]) * HALF) if x > 0 else ZERO
    elif ax == 1:
        if ny < 2 or y >= ny - 1:
            return ZERO
        pos = (arr[z, y + 1, x] - anchor) * HALF
        neg = ((arr[z, y - 1, x] - anchor) + (anchor - arr[z, y - 1, x]) * HALF) if y > 0 else ZERO
    else:
        if nz < 2 or z >= nz - 1:
            return ZERO
        pos = (arr[z + 1, y, x] - anchor) * HALF
        neg = ((arr[z - 1, y, x] - anchor) + (anchor - arr[z - 1, y, x]) * HALF) if z > 0 else ZERO
    diff = (pos - neg) if sgn > 0 else (neg - pos)
    return diff * inv_sp


@njit(cache=True, fastmath=False, inline='always')
def _oblique_stencil_interior32(f_flat, m_flat, idx, z, y, x,
                                deltas, weights, cnt0, cnt1, cnt2,
                                fwd_w, rev_w, forward, reverse):
    gm = ZERO; gf = ZERO
    for k in range(cnt0):
        d = deltas[0, k]; w = weights[0, k]
        gm += w * (m_flat[idx + d] - m_flat[idx - d])
        gf += w * (f_flat[idx + d] - f_flat[idx - d])
    forward[0, z, y, x] = fwd_w * gm
    reverse[0, z, y, x] = rev_w * gf
    gm = ZERO; gf = ZERO
    for k in range(cnt1):
        d = deltas[1, k]; w = weights[1, k]
        gm += w * (m_flat[idx + d] - m_flat[idx - d])
        gf += w * (f_flat[idx + d] - f_flat[idx - d])
    forward[1, z, y, x] = fwd_w * gm
    reverse[1, z, y, x] = rev_w * gf
    gm = ZERO; gf = ZERO
    for k in range(cnt2):
        d = deltas[2, k]; w = weights[2, k]
        gm += w * (m_flat[idx + d] - m_flat[idx - d])
        gf += w * (f_flat[idx + d] - f_flat[idx - d])
    forward[2, z, y, x] = fwd_w * gm
    reverse[2, z, y, x] = rev_w * gf


@njit(cache=True, fastmath=False, parallel=True, error_model='numpy')
def _work_separable(fixed, moving, radius, shift, spacing, forward, reverse,
                    is_axial, ax0, ax1, ax2, s0, s1, s2,
                    stencil_ok, st_offsets, st_weights, st_counts, st_mx, st_my, st_mz,
                    nz_slabs, ny_strips, strip_ny):
    nz, ny, nx = fixed.shape
    ny_nx = np.int64(ny) * np.int64(nx)
    f_flat = fixed.reshape(-1)
    m_flat = moving.reshape(-1)
    rx, ry, rz = min(radius, nx - 1), min(radius, ny - 1), min(radius, nz - 1)
    ring_y_len = 2 * ry + 1
    ring_z_len = 2 * rz + 1
    x_counts_f = np.empty(nx, np.float32)
    for x in range(nx):
        x_counts_f[x] = np.float32(min(nx, x + rx + 1) - max(0, x - rx))
    y_counts = np.empty(ny, np.int32)
    for y in range(ny):
        y_counts[y] = min(ny, y + ry + 1) - max(0, y - ry)

    inv_sp0 = ONE / spacing[0]
    inv_sp1 = ONE / spacing[1]
    inv_sp2 = ONE / spacing[2]

    s00, s10, s20 = shift[0, 0], shift[1, 0], shift[2, 0]
    s01, s11, s21 = shift[0, 1], shift[1, 1], shift[2, 1]
    s02, s12, s22 = shift[0, 2], shift[1, 2], shift[2, 2]
    shift_ok = (
        stencil_ok
        and np.isfinite(s00) and np.isfinite(s10) and np.isfinite(s20)
        and np.isfinite(s01) and np.isfinite(s11) and np.isfinite(s21)
        and np.isfinite(s02) and np.isfinite(s12) and np.isfinite(s22)
        and nx <= 4194304 and ny <= 4194304 and nz <= 4194304
    )
    mx = nx; my = ny; mz = nz
    if shift_ok:
        mx = max(st_mx, int(np.ceil(max(abs(s00), max(abs(s01), abs(s02)))))) + 1
        my = max(st_my, int(np.ceil(max(abs(s10), max(abs(s11), abs(s12)))))) + 1
        mz = max(st_mz, int(np.ceil(max(abs(s20), max(abs(s21), abs(s22)))))) + 1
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
    row_scores = np.zeros((nz, ny), np.float32)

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
        ring_y = np.empty((ring_y_len, 7, nx), np.float32)
        ring_2d = np.empty((ring_z_len, 7, sy_len, nx), np.float32)
        yf = np.empty(nx, np.float32); ym = np.empty(nx, np.float32)
        mf = np.empty(nx, np.float32); mm = np.empty(nx, np.float32)
        ff = np.empty(nx, np.float32); mm2 = np.empty(nx, np.float32); fm = np.empty(nx, np.float32)
        zaf = np.empty(nx, np.float32); zam = np.empty(nx, np.float32)
        zmf = np.empty(nx, np.float32); zmm = np.empty(nx, np.float32)
        zff = np.empty(nx, np.float32); zmm2 = np.empty(nx, np.float32); zfm = np.empty(nx, np.float32)
        z_pre_lo = max(0, z_begin - rz)
        z_pre_hi = min(nz - 1, z_begin + rz)
        for zz in range(z_pre_lo, z_pre_hi + 1):
            _build_xy_strip(fixed, moving, zz, rx, ry, x_counts_f, ring_y,
                            yf, ym, mf, mm, ff, mm2, fm, ring_2d[zz % ring_z_len], yb, ye)
        cur_z_hi = z_pre_hi
        for z in range(z_begin, z_end):
            z_in = z + rz
            if z_in < nz and z_in > cur_z_hi:
                _build_xy_strip(fixed, moving, z_in, rx, ry, x_counts_f, ring_y,
                                yf, ym, mf, mm, ff, mm2, fm, ring_2d[z_in % ring_z_len], yb, ye)
                cur_z_hi = z_in
            z_interior = not is_axial and shift_ok and iz_lo <= z < iz_hi
            z0 = max(0, z - rz)
            z1 = min(nz, z + rz + 1)
            sz0 = z0 % ring_z_len
            for y in range(yb, ye):
                sy_idx = y - yb
                yc_f = np.float32(y_counts[y])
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
                    frac = ONE / np.float32(k)
                    scale_z = yc_f * np.float32(k - 1) * frac
                    for x in range(nx):
                        ux = np.uint64(x)
                        cw = x_counts_f[ux] * scale_z
                        df = (ring_2d[sz, 0, sy_idx, ux] - zaf[ux]) + (ring_2d[sz, 2, sy_idx, ux] - zmf[ux])
                        dm = (ring_2d[sz, 1, sy_idx, ux] - zam[ux]) + (ring_2d[sz, 3, sy_idx, ux] - zmm[ux])
                        zmf[ux] += df * frac; zmm[ux] += dm * frac
                        zff[ux] = zff[ux] + ring_2d[sz, 4, sy_idx, ux] + df * df * cw
                        zmm2[ux] = zmm2[ux] + ring_2d[sz, 5, sy_idx, ux] + dm * dm * cw
                        zfm[ux] = zfm[ux] + ring_2d[sz, 6, sy_idx, ux] + df * dm * cw
                row_sc = ZERO
                row_cc = ZERO
                for x in range(nx):
                    ff_v = zff[x]; mm2_v = zmm2[x]; fm_v = zfm[x]
                    product = ff_v * mm2_v
                    score = ONE
                    if abs(product) > CC_EPS:
                        score = fm_v * fm_v / product
                    row_sc, row_cc = add32(row_sc, row_cc, -score)
                    if ff_v > CC_EPS and mm2_v > CC_EPS:
                        anchor_f = fixed[z, y, x]
                        anchor_m = moving[z, y, x]
                        centre_f = (anchor_f - zaf[x]) - zmf[x]
                        centre_m = (anchor_m - zam[x]) - zmm[x]
                        fwd_w = TWO * fm_v / product * (centre_f - fm_v / mm2_v * centre_m)
                        rev_w = TWO * fm_v / product * (centre_m - fm_v / ff_v * centre_f)
                        if is_axial:
                            gf0 = _axis_grad(fixed, anchor_f, z, y, x, nz, ny, nx, ax0, s0, inv_sp0)
                            gf1 = _axis_grad(fixed, anchor_f, z, y, x, nz, ny, nx, ax1, s1, inv_sp1)
                            gf2 = _axis_grad(fixed, anchor_f, z, y, x, nz, ny, nx, ax2, s2, inv_sp2)
                            gm0 = _axis_grad(moving, anchor_m, z, y, x, nz, ny, nx, ax0, s0, inv_sp0)
                            gm1 = _axis_grad(moving, anchor_m, z, y, x, nz, ny, nx, ax1, s1, inv_sp1)
                            gm2 = _axis_grad(moving, anchor_m, z, y, x, nz, ny, nx, ax2, s2, inv_sp2)
                            forward[0, z, y, x] = fwd_w * gm0; forward[1, z, y, x] = fwd_w * gm1; forward[2, z, y, x] = fwd_w * gm2
                            reverse[0, z, y, x] = rev_w * gf0; reverse[1, z, y, x] = rev_w * gf1; reverse[2, z, y, x] = rev_w * gf2
                        elif row_int and ix_lo <= x < ix_hi:
                            _oblique_stencil_interior32(
                                f_flat, m_flat, row_base + x, z, y, x,
                                deltas, st_weights, cnt0, cnt1, cnt2,
                                fwd_w, rev_w, forward, reverse)
                        else:
                            _gradient_updates32(fixed, moving, shift, spacing, z, y, x,
                                                fwd_w, rev_w, forward, reverse)
                    else:
                        forward[0, z, y, x] = ZERO; forward[1, z, y, x] = ZERO; forward[2, z, y, x] = ZERO
                        reverse[0, z, y, x] = ZERO; reverse[1, z, y, x] = ZERO; reverse[2, z, y, x] = ZERO
                row_scores[z, y] = row_sc

    total = ZERO
    corr = ZERO
    for z in range(nz):
        for y in range(ny):
            total, corr = add32(total, corr, row_scores[z, y])
    count = np.int64(nz) * np.int64(ny) * np.int64(nx)
    return total / np.float32(count) if count else ZERO, count


def cc_separable_gradient32(fixed, moving, radius, shift, spacing, *,
                            out_forward=None, out_reverse=None):
    """Evaluate unmasked paired CC with z-strip separable ring buffers."""
    shape = (3, *fixed.shape)
    forward = np.empty(shape, np.float32) if out_forward is None else out_forward
    reverse = np.empty(shape, np.float32) if out_reverse is None else out_reverse
    if forward.shape != shape or reverse.shape != shape:
        raise ValueError('Reusable CC update buffers must match (3, *image.shape)')
    axial = _axial_shift_info(shift)
    if axial is not None:
        (ax0, ax1, ax2), (s0, s1, s2) = axial
        is_axial = True
        st_offsets = np.zeros((3, 8, 3), np.int32)
        st_weights = np.zeros((3, 8), np.float32)
        st_counts = np.zeros(3, np.int32)
        st_mx = st_my = st_mz = 0
        stencil_ok = False
    else:
        ax0, ax1, ax2, s0, s1, s2 = 0, 1, 2, 1, 1, 1
        is_axial = False
        st_offsets, st_weights, st_counts, st_mx, st_my, st_mz, stencil_ok = _build_antisym_stencil32(shift, spacing)
    if not fixed.flags.c_contiguous:
        fixed = np.ascontiguousarray(fixed, np.float32)
    if not moving.flags.c_contiguous:
        moving = np.ascontiguousarray(moving, np.float32)
    nz, ny, _ = fixed.shape
    target_tasks = max(1, get_num_threads() * 2)
    strip_ny = min(64 if ny >= 64 else 32, ny)
    ny_strips = max(1, (ny + strip_ny - 1) // strip_ny)
    nz_slabs = min(nz, max(1, (target_tasks + ny_strips - 1) // ny_strips))
    value, count = _work_separable(
        fixed, moving, int(radius), shift, spacing, forward, reverse,
        is_axial, ax0, ax1, ax2, s0, s1, s2,
        stencil_ok, st_offsets, st_weights, st_counts, st_mx, st_my, st_mz,
        nz_slabs, ny_strips, strip_ny)
    return value, count, forward, reverse
