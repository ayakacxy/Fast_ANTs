"""Fixed-order reference reductions; no parallel reordering or fast-math."""

import math
import numpy as np
from numba import njit,prange,get_num_threads


@njit(cache=True, fastmath=False)
def sum_values(values, compensated=True):
    total, correction = 0.0, 0.0
    for i in range(values.size):
        value = values[i]
        updated = total + value
        if compensated:
            if abs(total) >= abs(value):
                correction += (total-updated)+value
            else:
                correction += (value-updated)+total
        total = updated
    return total + correction


@njit(cache=True, fastmath=False)
def _maximum_norm_serial(field, spacing_xyz):
    sx, sy, sz = spacing_xyz[0], spacing_xyz[1], spacing_xyz[2]
    nz, ny, nx = field.shape[1], field.shape[2], field.shape[3]
    maximum = 0.0
    for z in range(nz):
        for y in range(ny):
            for x in range(nx):
                c0 = field[0, z, y, x] / sx
                c1 = field[1, z, y, x] / sy
                c2 = field[2, z, y, x] / sz
                norm = c0 * c0 + c1 * c1 + c2 * c2
                maximum = max(maximum, math.sqrt(norm))
    return maximum


@njit(cache=True, fastmath=False, parallel=True)
def _maximum_norm_sq_slices(field, spacing_xyz, slice_max, has_nonfinite):
    sx, sy, sz = spacing_xyz[0], spacing_xyz[1], spacing_xyz[2]
    nz, ny, nx = field.shape[1], field.shape[2], field.shape[3]
    for task in prange(nz):
        z = np.int64(task)
        local_max = 0.0
        bad = False
        for y in range(ny):
            for x in range(nx):
                c0 = field[0, z, y, x] / sx
                c1 = field[1, z, y, x] / sy
                c2 = field[2, z, y, x] / sz
                norm_sq = c0 * c0 + c1 * c1 + c2 * c2
                if math.isnan(norm_sq) or math.isinf(norm_sq):
                    bad = True
                elif norm_sq > local_max:
                    local_max = norm_sq
        slice_max[z] = local_max
        has_nonfinite[z] = bad


def maximum_norm(field, spacing_xyz):
    nz, ny, nx = field.shape[1], field.shape[2], field.shape[3]
    if nz * ny * nx >= 49152 and nz >= 4 and get_num_threads() > 1:
        slice_max = np.empty(nz, dtype=np.float64)
        has_nonfinite = np.empty(nz, dtype=np.bool_)
        _maximum_norm_sq_slices(field, spacing_xyz, slice_max, has_nonfinite)
        best = 0.0
        for z in range(nz):
            if has_nonfinite[z]:
                return _maximum_norm_serial(field, spacing_xyz)
            if slice_max[z] > best:
                best = slice_max[z]
        return math.sqrt(best)
    return _maximum_norm_serial(field, spacing_xyz)


@njit(cache=True, fastmath=False)
def _minmax_serial(values):
    minimum, maximum = values[0], values[0]
    for i in range(1, values.size):
        v = values[i]
        minimum, maximum = min(minimum, v), max(maximum, v)
    return minimum, maximum


@njit(cache=True, fastmath=False, parallel=True)
def _minmax_chunks(values, block, chunk_min, chunk_max, chunk_nan):
    n = values.size
    chunks = chunk_min.size
    for task in prange(chunks):
        c = np.int64(task)
        start = c * block
        end = min(start + block, n)
        lo = values[start]
        hi = lo
        nan_seen = math.isnan(lo)
        for i in range(start + 1, end):
            v = values[i]
            if math.isnan(v):
                nan_seen = True
            else:
                if v < lo:
                    lo = v
                if v > hi:
                    hi = v
        chunk_min[c] = lo
        chunk_max[c] = hi
        chunk_nan[c] = nan_seen


def minmax(values):
    n = values.size
    if n >= 49152 and get_num_threads() > 1:
        chunks = min(256, max(get_num_threads() * 4, 16))
        block = (n + chunks - 1) // chunks
        actual_chunks = (n + block - 1) // block
        chunk_min = np.empty(actual_chunks, dtype=values.dtype)
        chunk_max = np.empty(actual_chunks, dtype=values.dtype)
        chunk_nan = np.empty(actual_chunks, dtype=np.bool_)
        _minmax_chunks(values, block, chunk_min, chunk_max, chunk_nan)
        for c in range(actual_chunks):
            if chunk_nan[c]:
                return _minmax_serial(values)
        lo = chunk_min[0]
        hi = chunk_max[0]
        for c in range(1, actual_chunks):
            if chunk_min[c] < lo:
                lo = chunk_min[c]
            if chunk_max[c] > hi:
                hi = chunk_max[c]
        return lo, hi
    return _minmax_serial(values)


@njit(cache=True, fastmath=False)
def _rescale_serial(values, minimum, maximum):
    output = np.empty(values.shape, dtype=np.float64)
    flat_in, flat_out = values.ravel(), output.ravel()
    span = maximum - minimum
    for i in range(values.size):
        flat_out[i] = (flat_in[i] - minimum) / span if maximum > minimum else 0.0
    return output


@njit(cache=True, fastmath=False, parallel=True)
def _rescale_parallel(values, minimum, maximum):
    output = np.empty(values.shape, dtype=np.float64)
    flat_in, flat_out = values.ravel(), output.ravel()
    span = maximum - minimum
    for i in prange(values.size):
        flat_out[i] = (flat_in[i] - minimum) / span if maximum > minimum else 0.0
    return output


def rescale(values):
    minimum, maximum = minmax(values.ravel())
    if values.size >= 49152 and get_num_threads() > 1:
        return _rescale_parallel(values, minimum, maximum)
    return _rescale_serial(values, minimum, maximum)


@njit(cache=True,fastmath=False,parallel=True)
def _finite_blocks(values):
    src=values.ravel()
    width=16384
    flags=np.empty((src.size+width-1)//width,np.bool_)
    for block in prange(flags.size):
        good=True
        for i in range(block*width,min((block+1)*width,src.size)):
            good=good & math.isfinite(src[i])
        flags[block]=good
    return flags


def all_finite(values):
    # Values arrive C-contiguous. Only boolean flags are reduced; no floating
    # arithmetic or error threshold changes, and no full boolean volume.
    if values.size >= 49152 and get_num_threads() > 1:
        return bool(_finite_blocks(values).all())
    return bool(np.isfinite(values).all())
