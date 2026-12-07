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
        af = fixed[z, y, x - 2]
        am = moving[z, y, x - 2]
        f1 = fixed[z, y, x - 1] - af
        f2 = fixed[z, y, x] - af
        f3 = fixed[z, y, x + 1] - af
        f4 = fixed[z, y, x + 2] - af
        m1 = moving[z, y, x - 1] - am
        m2 = moving[z, y, x] - am
        m3 = moving[z, y, x + 1] - am
        m4 = moving[z, y, x + 2] - am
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
        out_1d[0, x] = af
        out_1d[1, x] = am
        out_1d[2, x] = mf
        out_1d[3, x] = mm
        out_1d[4, x] = d0f * d0f + d1f * d1f + d2f * d2f + d3f * d3f + d4f * d4f
        out_1d[5, x] = d0m * d0m + d1m * d1m + d2m * d2m + d3m * d3m + d4m * d4m
        out_1d[6, x] = d0f * d0m + d1f * d1m + d2f * d2m + d3f * d3m + d4f * d4m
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
        y0 = max(0, y - ry)
        y1 = min(ny, y + ry + 1)
        s0 = y0 % ring_y_len
        for x in range(nx):
            yf[x] = ring_y[s0, 0, x]
            ym[x] = ring_y[s0, 1, x]
            mf[x] = ring_y[s0, 2, x]
            mm[x] = ring_y[s0, 3, x]
            ff[x] = ring_y[s0, 4, x]
            mm2[x] = ring_y[s0, 5, x]
            fm[x] = ring_y[s0, 6, x]
        k = 1
        for yy in range(y0 + 1, y1):
            k += 1
            sy = yy % ring_y_len
            frac = ONE / np.float32(k)
            scale_y = np.float32(k - 1) * frac
            for x in range(nx):
                cw = x_counts_f[x] * scale_y
                df = (ring_y[sy, 0, x] - yf[x]) + (ring_y[sy, 2, x] - mf[x])
                dm = (ring_y[sy, 1, x] - ym[x]) + (ring_y[sy, 3, x] - mm[x])
                mf[x] += df * frac
                mm[x] += dm * frac
                ff[x] = ff[x] + ring_y[sy, 4, x] + df * df * cw
                mm2[x] = mm2[x] + ring_y[sy, 5, x] + dm * dm * cw
                fm[x] = fm[x] + ring_y[sy, 6, x] + df * dm * cw
        dy_out = y - yb
        for x in range(nx):
            out_strip[0, dy_out, x] = yf[x]
            out_strip[1, dy_out, x] = ym[x]
            out_strip[2, dy_out, x] = mf[x]
            out_strip[3, dy_out, x] = mm[x]
            out_strip[4, dy_out, x] = ff[x]
            out_strip[5, dy_out, x] = mm2[x]
            out_strip[6, dy_out, x] = fm[x]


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


@njit(cache=True, fastmath=False, parallel=True, error_model='numpy')
def _work_separable(fixed, moving, radius, shift, spacing, forward, reverse,
                    is_axial, ax0, ax1, ax2, s0, s1, s2, nz_slabs, ny_strips, strip_ny):
    nz, ny, nx = fixed.shape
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
        np.isfinite(s00) and np.isfinite(s10) and np.isfinite(s20)
        and np.isfinite(s01) and np.isfinite(s11) and np.isfinite(s21)
        and np.isfinite(s02) and np.isfinite(s12) and np.isfinite(s22)
        and nx <= 4194304 and ny <= 4194304 and nz <= 4194304
    )
    mx = nx; my = ny; mz = nz
    if shift_ok:
        mx = int(np.ceil(max(abs(s00), max(abs(s01), abs(s02))))) + 1
        my = int(np.ceil(max(abs(s10), max(abs(s11), abs(s12))))) + 1
        mz = int(np.ceil(max(abs(s20), max(abs(s21), abs(s22))))) + 1
    ix_lo, ix_hi = mx, nx - 1 - mx
    iy_lo, iy_hi = my, ny - 1 - my
    iz_lo, iz_hi = mz, nz - 1 - mz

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
        row_neg = np.empty(nx, np.float32)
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
            z0 = max(0, z - rz)
            z1 = min(nz, z + rz + 1)
            sz0 = z0 % ring_z_len
            z_interior = not is_axial and iz_lo <= z < iz_hi
            for y in range(yb, ye):
                sy_idx = y - yb
                yc_f = np.float32(y_counts[y])
                for x in range(nx):
                    zaf[x] = ring_2d[sz0, 0, sy_idx, x]
                    zam[x] = ring_2d[sz0, 1, sy_idx, x]
                    zmf[x] = ring_2d[sz0, 2, sy_idx, x]
                    zmm[x] = ring_2d[sz0, 3, sy_idx, x]
                    zff[x] = ring_2d[sz0, 4, sy_idx, x]
                    zmm2[x] = ring_2d[sz0, 5, sy_idx, x]
                    zfm[x] = ring_2d[sz0, 6, sy_idx, x]
                k = 1
                for zz in range(z0 + 1, z1):
                    k += 1
                    sz = zz % ring_z_len
                    frac = ONE / np.float32(k)
                    scale_z = yc_f * np.float32(k - 1) * frac
                    for x in range(nx):
                        cw = x_counts_f[x] * scale_z
                        df = (ring_2d[sz, 0, sy_idx, x] - zaf[x]) + (ring_2d[sz, 2, sy_idx, x] - zmf[x])
                        dm = (ring_2d[sz, 1, sy_idx, x] - zam[x]) + (ring_2d[sz, 3, sy_idx, x] - zmm[x])
                        zmf[x] += df * frac
                        zmm[x] += dm * frac
                        zff[x] = zff[x] + ring_2d[sz, 4, sy_idx, x] + df * df * cw
                        zmm2[x] = zmm2[x] + ring_2d[sz, 5, sy_idx, x] + dm * dm * cw
                        zfm[x] = zfm[x] + ring_2d[sz, 6, sy_idx, x] + df * dm * cw

                row_int = z_interior and iy_lo <= y < iy_hi
                for x in range(nx):
                    ff_v = zff[x]; mm2_v = zmm2[x]; fm_v = zfm[x]
                    product = ff_v * mm2_v
                    score = ONE
                    if abs(product) > CC_EPS:
                        score = fm_v * fm_v / product
                    row_neg[x] = -score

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
                            forward[0, z, y, x] = fwd_w * gm0
                            forward[1, z, y, x] = fwd_w * gm1
                            forward[2, z, y, x] = fwd_w * gm2
                            reverse[0, z, y, x] = rev_w * gf0
                            reverse[1, z, y, x] = rev_w * gf1
                            reverse[2, z, y, x] = rev_w * gf2
                        elif row_int and ix_lo <= x < ix_hi:
                            _oblique_interior32(fixed, moving, z, y, x, anchor_f, anchor_m,
                                                s00, s10, s20, s01, s11, s21, s02, s12, s22,
                                                inv_sp0, inv_sp1, inv_sp2, fwd_w, rev_w, forward, reverse)
                        else:
                            _gradient_updates32(fixed, moving, shift, spacing, z, y, x,
                                                fwd_w, rev_w, forward, reverse)
                    else:
                        forward[0, z, y, x] = ZERO
                        forward[1, z, y, x] = ZERO
                        forward[2, z, y, x] = ZERO
                        reverse[0, z, y, x] = ZERO
                        reverse[1, z, y, x] = ZERO
                        reverse[2, z, y, x] = ZERO
                s0_r = ZERO; c0_r = ZERO
                s1_r = ZERO; c1_r = ZERO
                s2_r = ZERO; c2_r = ZERO
                s3_r = ZERO; c3_r = ZERO
                vec_x = nx - (nx % 4)
                for x in range(0, vec_x, 4):
                    s0_r, c0_r = add32(s0_r, c0_r, row_neg[x])
                    s1_r, c1_r = add32(s1_r, c1_r, row_neg[x + 1])
                    s2_r, c2_r = add32(s2_r, c2_r, row_neg[x + 2])
                    s3_r, c3_r = add32(s3_r, c3_r, row_neg[x + 3])
                row_sc, row_cc = add32(s0_r, c0_r, s1_r)
                row_sc, row_cc = add32(row_sc, row_cc, s2_r)
                row_sc, row_cc = add32(row_sc, row_cc, s3_r)
                for x in range(vec_x, nx):
                    row_sc, row_cc = add32(row_sc, row_cc, row_neg[x])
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
    else:
        ax0, ax1, ax2, s0, s1, s2 = 0, 1, 2, 1, 1, 1
        is_axial = False
    nz, ny, _ = fixed.shape
    target_tasks = max(1, get_num_threads() * 2)
    strip_ny = min(16 if target_tasks >= 24 else 32, ny)
    ny_strips = max(1, (ny + strip_ny - 1) // strip_ny)
    nz_slabs = min(nz, max(1, (target_tasks + ny_strips - 1) // ny_strips))
    value, count = _work_separable(
        fixed, moving, int(radius), shift, spacing, forward, reverse,
        is_axial, ax0, ax1, ax2, s0, s1, s2, nz_slabs, ny_strips, strip_ny)
    return value, count, forward, reverse
