"""Thread independent FP32 output rows or slices without changing arithmetic.

Small arrays and single-thread execution use the existing serial kernels.
Each parallel task retains the serial operation and convolution tap order;
there are no shared accumulators or reductions across tasks.
"""

import numpy as np
from numba import get_num_threads, njit, prange, types
from numba.extending import intrinsic
from llvmlite import ir

from fast_ants.backends.cpu.fp32 import kernels as fp32
from fast_ants.backends.cpu.fp32.kernels import HALF
from fast_ants.backends.cpu.fp32.kernels import ONE
from fast_ants.backends.cpu.fp32.kernels import ZERO
from fast_ants.backends.cpu.fp32.kernels import add32
from fast_ants.backends.cpu.fp32.kernels import inside32
from fast_ants.backends.cpu.fp32.kernels import linear32
from fast_ants.backends.cpu.fp32.kernels import linear_shift32


_PARALLEL_POINTS = 16384


@njit(cache=True, fastmath=False, parallel=True)
def _convolve32(lines, kernel):
    output = np.empty(lines.shape, np.float32)
    radius = kernel.size // 2
    for task in prange(lines.shape[0]):
        line = np.int64(task)
        for i in range(lines.shape[1]):
            total, correction = ZERO, ZERO
            for k in range(kernel.size):
                value = kernel[k] * lines[line, min(max(i + k - radius, 0), lines.shape[1] - 1)]
                total, correction = add32(total, correction, value)
            output[line, i] = total
    return output


@njit(cache=True, fastmath=False, inline='always')
def _field_tap32(output, correction, c, z, y, x, value):
    # Same Kahan update as add32, with independent x positions available to
    # vectorize. Both arrays and every arithmetic operand remain FP32.
    x = np.uint64(x)
    total = output[c, z, y, x]
    corrected = value - correction[x]
    updated = total + corrected
    correction[x] = (updated - total) - corrected
    output[c, z, y, x] = updated


@njit(cache=True, fastmath=False, inline='always')
def _field_axis_row32(values, kernel, dimension, original, weight, mix, skip_original, c, z, y, output, correction):
    _, nz, ny, nx = values.shape
    correction.fill(ZERO)
    for x in range(nx):
        output[c, z, y, x] = ZERO
    radius = kernel.size // 2
    if dimension == 0:
        for k in range(kernel.size):
            shift = k - radius
            left_end = min(max(-shift, 0), nx)
            interior_end = min(max(nx - shift, 0), nx)
            coefficient = kernel[k]
            for x in range(left_end):
                _field_tap32(output, correction, c, z, y, x, coefficient * values[c, z, y, 0])
            for x in range(left_end, interior_end):
                _field_tap32(output, correction, c, z, y, x, coefficient * values[c, z, y, np.uint64(x + shift)])
            for x in range(interior_end, nx):
                _field_tap32(output, correction, c, z, y, x, coefficient * values[c, z, y, nx - 1])
    elif dimension == 1:
        for k in range(kernel.size):
            source_y = min(max(y + k - radius, 0), ny - 1)
            coefficient = kernel[k]
            for x in range(nx):
                _field_tap32(output, correction, c, z, y, x, coefficient * values[c, z, source_y, np.uint64(x)])
    else:
        for k in range(kernel.size):
            source_z = min(max(z + k - radius, 0), nz - 1)
            coefficient = kernel[k]
            for x in range(nx):
                _field_tap32(output, correction, c, z, y, x, coefficient * values[c, source_z, y, np.uint64(x)])
    if mix:
        if skip_original:
            edge_zy = y == 0 or z == 0 or y == ny - 1 or z == nz - 1
            if edge_zy:
                for x in range(nx):
                    output[c, z, y, x] = ZERO
            else:
                output[c, z, y, 0] = ZERO
                output[c, z, y, nx - 1] = ZERO
        else:
            one_minus_weight = ONE - weight
            for x in range(nx):
                boundary = x == 0 or y == 0 or z == 0 or x == nx - 1 or y == ny - 1 or z == nz - 1
                output[c, z, y, x] = (ZERO if boundary else
                    output[c, z, y, x] * weight + original[c, z, y, x] * one_minus_weight)


@njit(cache=True, fastmath=False)
def _convolve_field_axis32_serial(values, kernel, dimension, original, weight, mix, skip_original, output):
    correction = np.empty(values.shape[3], np.float32)
    for c in range(values.shape[0]):
        for z in range(values.shape[1]):
            for y in range(values.shape[2]):
                _field_axis_row32(values, kernel, dimension, original, weight, mix, skip_original, c, z, y, output, correction)
    return output


@njit(cache=True, fastmath=False, parallel=True)
def _convolve_field_axis32_parallel(values, kernel, dimension, original, weight, mix, skip_original, output):
    nz, ny, nx = values.shape[1:]
    for task in prange(values.shape[0] * nz):
        slice_id = np.int64(task)
        c, z = slice_id // nz, slice_id % nz
        correction = np.empty(nx, np.float32)
        for y in range(ny):
            _field_axis_row32(values, kernel, dimension, original, weight, mix, skip_original, c, z, y, output, correction)
    return output


def convolve_field_axis32(values, kernel, dimension, original=None, weight=None, *, output=None):
    """Convolve an x/y/z axis directly in FP32 C/Z/Y/X field storage.

    Supplying ``original`` and ``weight`` folds the existing zero-boundary and
    small-variance mix into this axis, normally the final z pass. Inputs remain
    unmodified and may be strided. By default the result is fresh; private
    sequential callers can provide separate contiguous FP32 output scratch.
    """
    if dimension not in (0, 1, 2):
        raise ValueError('Field convolution dimension must be x/y/z = 0/1/2')
    if values.dtype != np.float32 or values.ndim != 4 or values.shape[0] != 3:
        raise ValueError('Field convolution needs FP32 [3,z,y,x] values')
    if kernel.dtype != np.float32 or kernel.ndim != 1:
        raise ValueError('Field convolution needs a one-dimensional FP32 kernel')
    mix = original is not None
    if mix:
        if original.dtype != np.float32 or original.shape != values.shape:
            raise ValueError('Original field must have the same shape and FP32 dtype')
        if weight is None:
            raise ValueError('Boundary mixing needs a finite FP32 weight')
        weight = np.float32(weight)
        if not np.isfinite(weight):
            raise ValueError('Boundary mixing needs a finite FP32 weight')
        skip_original = bool(weight == ONE)
    else:
        original, weight, skip_original = values, ZERO, False
    if output is None:
        output = np.empty(values.shape, np.float32)
    elif (output.shape != values.shape or output.dtype != np.float32
          or not output.flags.c_contiguous or not output.flags.writeable):
        raise ValueError('Field convolution output must be writable contiguous FP32 on the same grid')
    if np.shares_memory(output, values) or (mix and np.shares_memory(output, original)):
        raise ValueError('Field convolution output must not overwrite its inputs')
    function = (_convolve_field_axis32_parallel
                if values.size >= _PARALLEL_POINTS and get_num_threads() > 1
                else _convolve_field_axis32_serial)
    return function(values, kernel, dimension, original, weight, mix, skip_original, output)


@intrinsic
def _kahan_v16_1d(typingctx, src, base_idx, karr, ksize, dst, dst_idx):
    """Strict no-FMA 16-wide (4x v4f32) Kahan 1D convolution along x."""
    sig = types.void(src, types.intp, karr, types.intp, dst, types.intp)

    def codegen(context, builder, signature, args):
        src_a, bidx, k_a, ksz, dst_a, didx = args
        f32 = ir.FloatType()
        v4 = ir.VectorType(f32, 4)
        p_v4 = v4.as_pointer()
        src_ptr = context.make_helper(builder, signature.args[0], src_a).data
        k_ptr = context.make_helper(builder, signature.args[2], k_a).data
        dst_ptr = context.make_helper(builder, signature.args[4], dst_a).data
        i64 = bidx.type
        i32 = ir.IntType(32)
        zero_v = ir.Constant(v4, [ir.Constant(f32, 0.0)] * 4)
        entry = builder.block
        loop = builder.append_basic_block('kloop')
        exit_bb = builder.append_basic_block('kexit')
        builder.branch(loop)

        builder.position_at_end(loop)
        k_phi = builder.phi(i64)
        k_phi.add_incoming(ir.Constant(i64, 0), entry)
        t_phis = [builder.phi(v4) for _ in range(4)]
        c_phis = [builder.phi(v4) for _ in range(4)]
        for i in range(4):
            t_phis[i].add_incoming(zero_v, entry)
            c_phis[i].add_incoming(zero_v, entry)
        kv = builder.load(builder.gep(k_ptr, [k_phi]))
        kvec = ir.Constant(v4, ir.Undefined)
        for lane in range(4):
            kvec = builder.insert_element(kvec, kv, ir.Constant(i32, lane))
        s_base = builder.add(bidx, k_phi)
        upds = []
        for i in range(4):
            off = s_base if i == 0 else builder.add(s_base, ir.Constant(i64, 4 * i))
            sv = builder.load(builder.bitcast(builder.gep(src_ptr, [off]), p_v4), align=4)
            val = builder.fmul(kvec, sv)
            adj = builder.fsub(val, c_phis[i])
            upd = builder.fadd(t_phis[i], adj)
            ncor = builder.fsub(builder.fsub(upd, t_phis[i]), adj)
            t_phis[i].add_incoming(upd, loop)
            c_phis[i].add_incoming(ncor, loop)
            upds.append(upd)
        k_next = builder.add(k_phi, ir.Constant(i64, 1))
        k_phi.add_incoming(k_next, loop)
        builder.cbranch(builder.icmp_signed('<', k_next, ksz), loop, exit_bb)

        builder.position_at_end(exit_bb)
        for i in range(4):
            doff = didx if i == 0 else builder.add(didx, ir.Constant(i64, 4 * i))
            builder.store(upds[i], builder.bitcast(builder.gep(dst_ptr, [doff]), p_v4), align=4)
        return context.get_dummy_value()

    return sig, codegen


@intrinsic
def _kahan_v16_strided(typingctx, src, offs, x_add, karr, ksize, dst, dst_idx):
    """Strict no-FMA 16-wide (4x v4f32) Kahan strided convolution over y or z."""
    sig = types.void(src, offs, types.intp, karr, types.intp, dst, types.intp)

    def codegen(context, builder, signature, args):
        src_a, off_a, xadd, k_a, ksz, dst_a, didx = args
        f32 = ir.FloatType()
        v4 = ir.VectorType(f32, 4)
        p_v4 = v4.as_pointer()
        src_ptr = context.make_helper(builder, signature.args[0], src_a).data
        off_ptr = context.make_helper(builder, signature.args[1], off_a).data
        k_ptr = context.make_helper(builder, signature.args[3], k_a).data
        dst_ptr = context.make_helper(builder, signature.args[5], dst_a).data
        i64 = ksz.type
        i32 = ir.IntType(32)
        zero_v = ir.Constant(v4, [ir.Constant(f32, 0.0)] * 4)
        entry = builder.block
        loop = builder.append_basic_block('kloop')
        exit_bb = builder.append_basic_block('kexit')
        builder.branch(loop)

        builder.position_at_end(loop)
        k_phi = builder.phi(i64)
        k_phi.add_incoming(ir.Constant(i64, 0), entry)
        t_phis = [builder.phi(v4) for _ in range(4)]
        c_phis = [builder.phi(v4) for _ in range(4)]
        for i in range(4):
            t_phis[i].add_incoming(zero_v, entry)
            c_phis[i].add_incoming(zero_v, entry)
        kv = builder.load(builder.gep(k_ptr, [k_phi]))
        kvec = ir.Constant(v4, ir.Undefined)
        for lane in range(4):
            kvec = builder.insert_element(kvec, kv, ir.Constant(i32, lane))
        s_base = builder.add(builder.load(builder.gep(off_ptr, [k_phi])), xadd)
        upds = []
        for i in range(4):
            off = s_base if i == 0 else builder.add(s_base, ir.Constant(i64, 4 * i))
            sv = builder.load(builder.bitcast(builder.gep(src_ptr, [off]), p_v4), align=4)
            val = builder.fmul(kvec, sv)
            adj = builder.fsub(val, c_phis[i])
            upd = builder.fadd(t_phis[i], adj)
            ncor = builder.fsub(builder.fsub(upd, t_phis[i]), adj)
            t_phis[i].add_incoming(upd, loop)
            c_phis[i].add_incoming(ncor, loop)
            upds.append(upd)
        k_next = builder.add(k_phi, ir.Constant(i64, 1))
        k_phi.add_incoming(k_next, loop)
        builder.cbranch(builder.icmp_signed('<', k_next, ksz), loop, exit_bb)

        builder.position_at_end(exit_bb)
        for i in range(4):
            doff = didx if i == 0 else builder.add(didx, ir.Constant(i64, 4 * i))
            builder.store(upds[i], builder.bitcast(builder.gep(dst_ptr, [doff]), p_v4), align=4)
        return context.get_dummy_value()

    return sig, codegen


@njit(cache=True, fastmath=False, error_model='numpy', inline='always')
def _kahan_x_row_v16_32(v_flat, sb, kx, ksize_x, rx, nx, ring_y, rb):
    left_lim = min(rx, nx)
    for x in range(left_lim):
        tot, cor = ZERO, ZERO
        for k in range(ksize_x):
            sx = x + k - rx
            sx = 0 if sx < 0 else (nx - 1 if sx >= nx else sx)
            val = kx[k] * v_flat[sb + sx]
            adj = val - cor
            upd = tot + adj
            cor = (upd - tot) - adj
            tot = upd
        ring_y[rb + x] = tot
    x = left_lim
    lim = nx - rx - 15
    while x < lim:
        _kahan_v16_1d(v_flat, sb + x - rx, kx, ksize_x, ring_y, rb + x)
        x += 16
    while x < nx:
        tot, cor = ZERO, ZERO
        for k in range(ksize_x):
            sx = x + k - rx
            sx = 0 if sx < 0 else (nx - 1 if sx >= nx else sx)
            val = kx[k] * v_flat[sb + sx]
            adj = val - cor
            upd = tot + adj
            cor = (upd - tot) - adj
            tot = upd
        ring_y[rb + x] = tot
        x += 1


@njit(cache=True, fastmath=False, error_model='numpy')
def _smooth_field_p1_xy_slice32(v_flat, t_flat, kx, ky, c, z, ny, nx, ny_nx, nz_ny_nx,
                                rx, ry, ring_len, ring_y, y_offs):
    ksize_x = kx.size
    ksize_y = ky.size
    cz_base = np.int64(c) * nz_ny_nx + np.int64(z) * ny_nx
    pre_hi = min(ny - 1, ry)
    for yy in range(pre_hi + 1):
        rb = np.int64(yy % ring_len) * nx
        sb = cz_base + np.int64(yy) * nx
        _kahan_x_row_v16_32(v_flat, sb, kx, ksize_x, rx, nx, ring_y, rb)
    cur_hi = pre_hi
    for y in range(ny):
        yy_in = y + ry
        if yy_in < ny and yy_in > cur_hi:
            rb = np.int64(yy_in % ring_len) * nx
            sb = cz_base + np.int64(yy_in) * nx
            _kahan_x_row_v16_32(v_flat, sb, kx, ksize_x, rx, nx, ring_y, rb)
            cur_hi = yy_in
        for k in range(ksize_y):
            sy = y + k - ry
            sy = 0 if sy < 0 else (ny - 1 if sy >= ny else sy)
            y_offs[k] = np.int64(sy % ring_len) * nx
        db = cz_base + np.int64(y) * nx
        x = 0
        while x + 15 < nx:
            _kahan_v16_strided(ring_y, y_offs, x, ky, ksize_y, t_flat, db + x)
            x += 16
        while x < nx:
            tot, cor = ZERO, ZERO
            for k in range(ksize_y):
                val = ky[k] * ring_y[y_offs[k] + x]
                adj = val - cor
                upd = tot + adj
                cor = (upd - tot) - adj
                tot = upd
            t_flat[db + x] = tot
            x += 1


@njit(cache=True, fastmath=False, error_model='numpy')
def _smooth_field_p2_z_strip32(t_flat, v_flat, o_flat, kz, weight, omw, skip_original,
                               c, ys, ye, nz, ny, nx, ny_nx, nz_ny_nx, rz, ring_len,
                               ring_z, z_offs, z_row):
    ksize_z = kz.size
    sy_len = ye - ys
    strip_len = sy_len * nx
    cb = np.int64(c) * nz_ny_nx
    for y in range(ys, ye):
        db0 = cb + np.int64(y) * nx
        dbl = cb + np.int64(nz - 1) * ny_nx + np.int64(y) * nx
        for x in range(nx):
            ux = np.uint64(x)
            o_flat[db0 + ux] = ZERO
            o_flat[dbl + ux] = ZERO
    pre_hi = min(nz - 1, 1 + rz)
    for zz in range(pre_hi + 1):
        rb = np.int64(zz % ring_len) * strip_len
        sb = cb + np.int64(zz) * ny_nx + np.int64(ys) * nx
        for i in range(strip_len):
            ui = np.uint64(i)
            ring_z[rb + ui] = t_flat[sb + ui]
    cur_hi = pre_hi
    for z in range(1, nz - 1):
        z_in = z + rz
        if z_in < nz and z_in > cur_hi:
            rb = np.int64(z_in % ring_len) * strip_len
            sb = cb + np.int64(z_in) * ny_nx + np.int64(ys) * nx
            for i in range(strip_len):
                ui = np.uint64(i)
                ring_z[rb + ui] = t_flat[sb + ui]
            cur_hi = z_in
        for dy in range(sy_len):
            y = ys + dy
            db = cb + np.int64(z) * ny_nx + np.int64(y) * nx
            if y == 0 or y == ny - 1:
                for x in range(nx):
                    o_flat[db + np.uint64(x)] = ZERO
                continue
            dy_off = np.int64(dy) * nx
            for k in range(ksize_z):
                sz = z + k - rz
                sz = 0 if sz < 0 else (nz - 1 if sz >= nz else sz)
                z_offs[k] = np.int64(sz % ring_len) * strip_len + dy_off
            o_flat[db] = ZERO
            if skip_original:
                x = 1
                while x + 15 < nx - 1:
                    _kahan_v16_strided(ring_z, z_offs, x, kz, ksize_z, o_flat, db + x)
                    x += 16
                while x < nx - 1:
                    tot, cor = ZERO, ZERO
                    for k in range(ksize_z):
                        val = kz[k] * ring_z[z_offs[k] + x]
                        adj = val - cor
                        upd = tot + adj
                        cor = (upd - tot) - adj
                        tot = upd
                    o_flat[db + x] = tot
                    x += 1
            else:
                x = 1
                while x + 15 < nx - 1:
                    _kahan_v16_strided(ring_z, z_offs, x, kz, ksize_z, z_row, x)
                    x += 16
                while x < nx - 1:
                    tot, cor = ZERO, ZERO
                    for k in range(ksize_z):
                        val = kz[k] * ring_z[z_offs[k] + x]
                        adj = val - cor
                        upd = tot + adj
                        cor = (upd - tot) - adj
                        tot = upd
                    z_row[x] = tot
                    x += 1
                for x in range(1, nx - 1):
                    ux = np.uint64(x)
                    o_flat[db + ux] = z_row[ux] * weight + v_flat[db + ux] * omw
            o_flat[db + nx - 1] = ZERO


@njit(cache=True, fastmath=False, error_model='numpy', parallel=True)
def _smooth_field_xy_z32_parallel(values, kx, ky, kz, weight, skip_original, tmp, output):
    _, nz, ny, nx = values.shape
    v_flat = values.reshape(-1)
    t_flat = tmp.reshape(-1)
    o_flat = output.reshape(-1)
    if nz <= 2 or ny <= 2 or nx <= 2:
        for i in prange(o_flat.size):
            o_flat[i] = ZERO
        return output
    ny_nx = np.int64(ny) * np.int64(nx)
    nz_ny_nx = np.int64(nz) * ny_nx
    rx, ry, rz = kx.size // 2, ky.size // 2, kz.size // 2
    ring_y_len = min(ny, 2 * ry + 1)
    ksize_y = ky.size
    for task in prange(3 * nz):
        tid = np.int64(task)
        c, z = tid // nz, tid % nz
        ring_y = np.empty(ring_y_len * nx, np.float32)
        y_offs = np.empty(ksize_y, np.int64)
        _smooth_field_p1_xy_slice32(v_flat, t_flat, kx, ky, c, z, ny, nx, ny_nx, nz_ny_nx,
                                    rx, ry, ring_y_len, ring_y, y_offs)
    by = 4
    nby = (ny + by - 1) // by
    ring_z_len = min(nz, 2 * rz + 1)
    ksize_z = kz.size
    omw = ONE - weight
    for task in prange(3 * nby):
        tid = np.int64(task)
        c, yb_id = tid // nby, tid % nby
        ys = yb_id * by
        ye = min(ny, ys + by)
        sy_len = ye - ys
        ring_z = np.empty(ring_z_len * sy_len * nx, np.float32)
        z_offs = np.empty(ksize_z, np.int64)
        z_row = np.empty(nx, np.float32)
        _smooth_field_p2_z_strip32(t_flat, v_flat, o_flat, kz, weight, omw, skip_original,
                                   c, ys, ye, nz, ny, nx, ny_nx, nz_ny_nx, rz, ring_z_len,
                                   ring_z, z_offs, z_row)
    return output


@njit(cache=True, fastmath=False, error_model='numpy')
def _smooth_field_xy_z32_serial(values, kx, ky, kz, weight, skip_original, tmp, output):
    _, nz, ny, nx = values.shape
    v_flat = values.reshape(-1)
    t_flat = tmp.reshape(-1)
    o_flat = output.reshape(-1)
    if nz <= 2 or ny <= 2 or nx <= 2:
        for i in range(o_flat.size):
            o_flat[i] = ZERO
        return output
    ny_nx = np.int64(ny) * np.int64(nx)
    nz_ny_nx = np.int64(nz) * ny_nx
    rx, ry, rz = kx.size // 2, ky.size // 2, kz.size // 2
    ring_y_len = min(ny, 2 * ry + 1)
    ring_y = np.empty(ring_y_len * nx, np.float32)
    y_offs = np.empty(ky.size, np.int64)
    for c in range(3):
        for z in range(nz):
            _smooth_field_p1_xy_slice32(v_flat, t_flat, kx, ky, c, z, ny, nx, ny_nx, nz_ny_nx,
                                        rx, ry, ring_y_len, ring_y, y_offs)
    by = 4
    nby = (ny + by - 1) // by
    ring_z_len = min(nz, 2 * rz + 1)
    ring_z = np.empty(ring_z_len * by * nx, np.float32)
    z_offs = np.empty(kz.size, np.int64)
    z_row = np.empty(nx, np.float32)
    omw = ONE - weight
    for c in range(3):
        for yb_id in range(nby):
            ys = yb_id * by
            ye = min(ny, ys + by)
            _smooth_field_p2_z_strip32(t_flat, v_flat, o_flat, kz, weight, omw, skip_original,
                                       c, ys, ye, nz, ny, nx, ny_nx, nz_ny_nx, rz, ring_z_len,
                                       ring_z, z_offs, z_row)
    return output


def smooth_field_xy_z_32(values, kx, ky, kz, weight, *, tmp=None, output=None):
    """Two-pass fused X+Y then Z+boundary+mix preserving exact Kahan tap order."""
    weight = np.float32(weight)
    skip_original = bool(weight == ONE)
    if not values.flags.c_contiguous:
        values = np.ascontiguousarray(values, np.float32)
    if tmp is None:
        tmp = np.empty(values.shape, np.float32)
    if output is None:
        output = np.empty(values.shape, np.float32)
    if values.shape[1] == 0 or values.shape[2] == 0 or values.shape[3] == 0:
        return output
    fn = (_smooth_field_xy_z32_parallel
          if values.size >= _PARALLEL_POINTS and get_num_threads() > 1
          else _smooth_field_xy_z32_serial)
    return fn(values, kx, ky, kz, weight, skip_original, tmp, output)


@njit(cache=True, fastmath=False, parallel=True)
def _gradient32(data, half_spacing_to_index, spacing):
    nz, ny, nx = data.shape
    output = np.zeros((3, nz, ny, nx), dtype=np.float32)
    for task in prange(nz):
        z = np.int64(task)
        for y in range(ny):
            for x in range(nx):
                for c in range(3):
                    dx, dy, dz = half_spacing_to_index[0, c], half_spacing_to_index[1, c], half_spacing_to_index[2, c]
                    px, py, pz = np.float32(x) + dx, np.float32(y) + dy, np.float32(z) + dz
                    mx, my, mz = np.float32(x) - dx, np.float32(y) - dy, np.float32(z) - dz
                    if inside32(px, py, pz, nx, ny, nz) and inside32(mx, my, mz, nx, ny, nz):
                        anchor = data[z, y, x]
                        output[c, z, y, x] = (linear_shift32(data, px, py, pz, anchor) - linear_shift32(data, mx, my, mz, anchor)) / spacing[c]
    return output


@njit(cache=True, fastmath=False, parallel=True)
def _warp32(data, field, index_linear, index_offset, field_to_index, nearest=False):
    _, nz, ny, nx = field.shape
    output = np.zeros((nz, ny, nx), dtype=np.float32)
    iz, iy, ix = data.shape
    l00, l01, l02 = index_linear[0, 0], index_linear[0, 1], index_linear[0, 2]
    l10, l11, l12 = index_linear[1, 0], index_linear[1, 1], index_linear[1, 2]
    l20, l21, l22 = index_linear[2, 0], index_linear[2, 1], index_linear[2, 2]
    f00, f01, f02 = field_to_index[0, 0], field_to_index[0, 1], field_to_index[0, 2]
    f10, f11, f12 = field_to_index[1, 0], field_to_index[1, 1], field_to_index[1, 2]
    f20, f21, f22 = field_to_index[2, 0], field_to_index[2, 1], field_to_index[2, 2]
    o0, o1, o2 = index_offset[0], index_offset[1], index_offset[2]
    for task in prange(nz):
        z = np.int64(task)
        fz = np.float32(z)
        for y in range(ny):
            fy = np.float32(y)
            for x in range(nx):
                fx = np.float32(x)
                v0 = ((o0 + l00 * fx + l01 * fy + l02 * fz)
                      + f00 * field[0, z, y, x] + f01 * field[1, z, y, x] + f02 * field[2, z, y, x])
                v1 = ((o1 + l10 * fx + l11 * fy + l12 * fz)
                      + f10 * field[0, z, y, x] + f11 * field[1, z, y, x] + f12 * field[2, z, y, x])
                v2 = ((o2 + l20 * fx + l21 * fy + l22 * fz)
                      + f20 * field[0, z, y, x] + f21 * field[1, z, y, x] + f22 * field[2, z, y, x])
                if inside32(v0, v1, v2, ix, iy, iz):
                    if nearest:
                        output[z, y, x] = data[int(np.floor(v2 + HALF)), int(np.floor(v1 + HALF)), int(np.floor(v0 + HALF))]
                    else:
                        output[z, y, x] = linear32(data, v0, v1, v2)
    return output


@njit(cache=True, fastmath=False, error_model='numpy', parallel=True)
def _warp32_linear_bricks(data, field, index_linear, index_offset, field_to_index):
    _, nz, ny, nx = field.shape
    output = np.zeros((nz, ny, nx), dtype=np.float32)
    if nz == 0 or ny == 0 or nx == 0:
        return output
    iz, iy, ix = data.shape
    iy_ix = np.int64(iy) * np.int64(ix)
    flat = data.reshape(-1)
    ix_m1 = np.float32(ix - 1); iy_m1 = np.float32(iy - 1); iz_m1 = np.float32(iz - 1)
    l00, l01, l02 = index_linear[0, 0], index_linear[0, 1], index_linear[0, 2]
    l10, l11, l12 = index_linear[1, 0], index_linear[1, 1], index_linear[1, 2]
    l20, l21, l22 = index_linear[2, 0], index_linear[2, 1], index_linear[2, 2]
    f00, f01, f02 = field_to_index[0, 0], field_to_index[0, 1], field_to_index[0, 2]
    f10, f11, f12 = field_to_index[1, 0], field_to_index[1, 1], field_to_index[1, 2]
    f20, f21, f22 = field_to_index[2, 0], field_to_index[2, 1], field_to_index[2, 2]
    o0, o1, o2 = index_offset[0], index_offset[1], index_offset[2]
    bz = 8; by = 16; bx = 32
    nbz = (nz + bz - 1) // bz; nby = (ny + by - 1) // by; nbx = (nx + bx - 1) // bx
    for bid in prange(nbz * nby * nbx):
        b = np.int64(bid)
        tz = b // (nby * nbx); rem = b - tz * (nby * nbx)
        ty = rem // nbx; tx = rem - ty * nbx
        zs = tz * bz; ze = min(nz, zs + bz)
        ys = ty * by; ye = min(ny, ys + by)
        xs = tx * bx; xe = min(nx, xs + bx)
        for z in range(zs, ze):
            fz = np.float32(z)
            for y in range(ys, ye):
                fy = np.float32(y)
                for x in range(xs, xe):
                    fx = np.float32(x)
                    d0 = field[0, z, y, x]; d1 = field[1, z, y, x]; d2 = field[2, z, y, x]
                    v0 = ((o0 + l00 * fx + l01 * fy + l02 * fz) + f00 * d0 + f01 * d1 + f02 * d2)
                    v1 = ((o1 + l10 * fx + l11 * fy + l12 * fz) + f10 * d0 + f11 * d1 + f12 * d2)
                    v2 = ((o2 + l20 * fx + l21 * fy + l22 * fz) + f20 * d0 + f21 * d1 + f22 * d2)
                    if ZERO <= v0 < ix_m1 and ZERO <= v1 < iy_m1 and ZERO <= v2 < iz_m1:
                        x0 = int(v0); y0 = int(v1); z0 = int(v2)
                        dx = v0 - np.float32(x0); dy = v1 - np.float32(y0); dz = v2 - np.float32(z0)
                        b00 = np.int64(z0) * iy_ix + np.int64(y0) * ix + np.int64(x0)
                        b01 = b00 + ix; b10 = b00 + iy_ix; b11 = b10 + ix
                        v000 = flat[b00]; v010 = flat[b01]; v100 = flat[b10]; v110 = flat[b11]
                        a = v000 + (flat[b00 + 1] - v000) * dx
                        bb = v010 + (flat[b01 + 1] - v010) * dx
                        c = v100 + (flat[b10 + 1] - v100) * dx
                        dd = v110 + (flat[b11 + 1] - v110) * dx
                        lo = a + (bb - a) * dy
                        hi = c + (dd - c) * dy
                        output[z, y, x] = lo + (hi - lo) * dz
                    elif inside32(v0, v1, v2, ix, iy, iz):
                        output[z, y, x] = linear32(data, v0, v1, v2)
    return output


@njit(cache=True, fastmath=False, parallel=True)
def _inverse_step32(inverse, residual, norms, maximum, epsilon, enforce_boundary):
    _, nz, ny, nx = inverse.shape
    output = np.empty(inverse.shape, np.float32)
    limit = epsilon * maximum
    for task in prange(nz * ny):
        row = np.int64(task)
        z, y = row // ny, row % ny
        for x in range(nx):
            factor = ONE
            if norms[z, y, x] > limit:
                factor = limit / norms[z, y, x]
            boundary = x == 0 or y == 0 or z == 0 or x == nx - 1 or y == ny - 1 or z == nz - 1
            for c in range(3):
                value = inverse[c, z, y, x] - residual[c, z, y, x] * factor * epsilon
                output[c, z, y, x] = ZERO if enforce_boundary and boundary else value
    return output


def convolve32(lines, kernel):
    """Apply the serial FP32 convolution formula, threading independent rows."""
    if lines.size >= _PARALLEL_POINTS and get_num_threads() > 1:
        return _convolve32(lines, kernel)
    return fp32.convolve32(lines, kernel)


def gradient32(data, half_spacing_to_index, spacing):
    """Apply the serial FP32 gradient formula, threading independent z slices."""
    if data.size >= _PARALLEL_POINTS and get_num_threads() > 1:
        return _gradient32(data, half_spacing_to_index, spacing)
    return fp32.gradient32(data, half_spacing_to_index, spacing)


def warp32(data, field, index_linear, index_offset, field_to_index, nearest=False):
    """Apply the serial FP32 pull formula, threading independent output slices."""
    if field.shape[1] * field.shape[2] * field.shape[3] >= _PARALLEL_POINTS and get_num_threads() > 1:
        if not nearest and data.flags.c_contiguous and field.flags.c_contiguous:
            return _warp32_linear_bricks(data, field, index_linear, index_offset, field_to_index)
        return _warp32(data, field, index_linear, index_offset, field_to_index, nearest)
    return fp32.warp32(data, field, index_linear, index_offset, field_to_index, nearest)


def inverse_step32(inverse, residual, norms, maximum, epsilon, enforce_boundary):
    """Thread independent inverse updates after the shared scalar norm control."""
    if norms.size >= _PARALLEL_POINTS and get_num_threads() > 1:
        return _inverse_step32(inverse, residual, norms, maximum, epsilon, enforce_boundary)
    return fp32.inverse_step32(inverse, residual, norms, maximum, epsilon, enforce_boundary)
