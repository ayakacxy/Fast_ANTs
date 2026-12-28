"""Self-written stencil and recurrence loops.

Recursive Gaussian recurrence adapted to Python/Numba from ITK 5.4.7
itkRecursiveSeparableImageFilter.hxx (Copyright NumFOCUS, Apache-2.0).
This translation replaces ITK pipelines/iterators with arrays and explicit loops.
See licenses/LICENSE-ITK and licenses/NOTICE.md for the original notice and fixed source version.
"""

import numpy as np
from numba import get_num_threads, njit, prange, types
from numba.extending import intrinsic
from llvmlite import ir
from fast_ants.backends.cpu.fp64.sampling_kernels import inside
from fast_ants.backends.cpu.fp64.sampling_kernels import linear_value
from fast_ants.core.arithmetic64 import fma64


# Parallelise only independent points/lines. Small requests and one-thread
# execution retain the original serial loops without a thread-pool launch.
# Serial and parallel functions have separate names and source locations so
# Numba disk caches cannot confuse their different compilation flags.
# Dispatch stays in Python: a jitted wrapper that references a parallel kernel
# embeds dynamic runtime globals and cannot itself be cached by Numba.
_PARALLEL_POINTS = 16384
_PARALLEL_VALUES = 16384


@njit(cache=True, fastmath=False)
def _physical_point_gradient_serial(data, points, origin, inverse_linear, spacing):
    output = np.zeros(points.shape, dtype=np.float64)
    nz, ny, nx = data.shape
    # A single serial worker can reuse these six temporary coordinates.
    negative, positive = np.empty(3, np.float64), np.empty(3, np.float64)
    for n in range(points.shape[0]):
        for c in range(3):
            offset = .5*spacing[c]
            for i in range(3):
                minus, plus = 0.0, 0.0
                for j in range(3):
                    # ITK offsets the physical neighbour before subtracting origin.
                    negative_coordinate = (points[n, j]-offset if c == j else points[n, j])-origin[j]
                    positive_coordinate = (points[n, j]+offset if c == j else points[n, j])-origin[j]
                    minus = fma64(inverse_linear[i, j], negative_coordinate, minus)
                    plus = fma64(inverse_linear[i, j], positive_coordinate, plus)
                negative[i], positive[i] = minus, plus
            delta = (points[n, c]+offset)-(points[n, c]-offset)
            if (inside(negative[0], negative[1], negative[2], nx, ny, nz) and
                    inside(positive[0], positive[1], positive[2], nx, ny, nz) and delta > 10*np.finfo(np.float64).eps):
                output[n, c] = (linear_value(data, positive[0], positive[1], positive[2])-
                                  linear_value(data, negative[0], negative[1], negative[2]))/delta
    return output


@njit(cache=True, fastmath=False, parallel=True)
def _physical_point_gradient_parallel(data, points, origin, inverse_linear, spacing):
    output = np.zeros(points.shape, dtype=np.float64)
    nz, ny, nx = data.shape
    for n in prange(points.shape[0]):
        # Keep scratch private to each parallel iteration; Numba can hoist
        # these fixed-size allocations into worker-local storage.
        negative, positive = np.empty(3, np.float64), np.empty(3, np.float64)
        for c in range(3):
            offset = .5*spacing[c]
            for i in range(3):
                minus, plus = 0.0, 0.0
                for j in range(3):
                    # ITK offsets the physical neighbour before subtracting origin.
                    negative_coordinate = (points[n, j]-offset if c == j else points[n, j])-origin[j]
                    positive_coordinate = (points[n, j]+offset if c == j else points[n, j])-origin[j]
                    minus = fma64(inverse_linear[i, j], negative_coordinate, minus)
                    plus = fma64(inverse_linear[i, j], positive_coordinate, plus)
                negative[i], positive[i] = minus, plus
            delta = (points[n, c]+offset)-(points[n, c]-offset)
            if (inside(negative[0], negative[1], negative[2], nx, ny, nz) and
                    inside(positive[0], positive[1], positive[2], nx, ny, nz) and delta > 10*np.finfo(np.float64).eps):
                output[n, c] = (linear_value(data, positive[0], positive[1], positive[2])-
                                  linear_value(data, negative[0], negative[1], negative[2]))/delta
    return output


def physical_point_gradient(data, points, origin, inverse_linear, spacing):
    if points.shape[0] >= _PARALLEL_POINTS and get_num_threads() > 1:
        return _physical_point_gradient_parallel(data, points, origin, inverse_linear, spacing)
    return _physical_point_gradient_serial(data, points, origin, inverse_linear, spacing)


@njit(cache=True, fastmath=False)
def _recursive_lines_serial(lines, numerator, denominator, anticausal, causal_boundary, anti_boundary):
    output = np.empty(lines.shape, dtype=np.float64)
    # Every line has the same length, so serial recurrence scratch is reusable.
    forward = np.empty(lines.shape[1], np.float64)
    backward = np.empty(lines.shape[1], np.float64)
    for line_number in range(lines.shape[0]):
        values = lines[line_number]
        length = values.size
        for i in range(length):
            feed = 0.0
            feedback = 0.0
            for k in range(4):
                feed += numerator[k] * values[max(0, i-k)]
                if i-k-1 >= 0:
                    feedback += denominator[k] * forward[i-k-1]
                else:
                    feedback += causal_boundary[k] * values[0]
            forward[i] = feed - feedback
        for i in range(length-1, -1, -1):
            feed = 0.0
            feedback = 0.0
            for k in range(4):
                feed += anticausal[k] * values[min(length-1, i+k+1)]
                if i+k+1 < length:
                    feedback += denominator[k] * backward[i+k+1]
                else:
                    feedback += anti_boundary[k] * values[length-1]
            backward[i] = feed - feedback
        for i in range(length):
            output[line_number, i] = forward[i] + backward[i]
    return output


@njit(cache=True, fastmath=False, error_model="numpy", parallel=True)
def _recursive_lines_parallel(lines, numerator, denominator, anticausal, causal_boundary, anti_boundary, tasks):
    output = np.empty(lines.shape, dtype=np.float64)
    total_lines, length = lines.shape
    n0, n1, n2, n3 = numerator[0], numerator[1], numerator[2], numerator[3]
    d0, d1, d2, d3 = denominator[0], denominator[1], denominator[2], denominator[3]
    ac0, ac1, ac2, ac3 = anticausal[0], anticausal[1], anticausal[2], anticausal[3]
    cb0, cb1, cb2, cb3 = causal_boundary[0], causal_boundary[1], causal_boundary[2], causal_boundary[3]
    ab0, ab1, ab2, ab3 = anti_boundary[0], anti_boundary[1], anti_boundary[2], anti_boundary[3]
    for task in prange(tasks):
        t = np.int64(task)
        start = (total_lines * t) // tasks
        end = (total_lines * (t + 1)) // tasks
        if start >= end:
            continue
        forward = np.empty(length, np.float64)
        backward = np.empty(length, np.float64)
        for line_number in range(start, end):
            values = lines[line_number]
            v0 = values[0]; vl = values[length - 1]
            b_lim = min(4, length)
            for i in range(b_lim):
                feed = (n0 * values[i] + n1 * values[max(0, i - 1)]
                        + n2 * values[max(0, i - 2)] + n3 * values[max(0, i - 3)])
                feedback = ((d0 * forward[i - 1] if i >= 1 else cb0 * v0)
                            + (d1 * forward[i - 2] if i >= 2 else cb1 * v0)
                            + (d2 * forward[i - 3] if i >= 3 else cb2 * v0)
                            + cb3 * v0)
                forward[i] = feed - feedback
            for i in range(4, length):
                feed = n0 * values[i] + n1 * values[i - 1] + n2 * values[i - 2] + n3 * values[i - 3]
                feedback = d0 * forward[i - 1] + d1 * forward[i - 2] + d2 * forward[i - 3] + d3 * forward[i - 4]
                forward[i] = feed - feedback
            r_lim = max(-1, length - 5)
            for i in range(length - 1, r_lim, -1):
                feed = (ac0 * values[min(length - 1, i + 1)] + ac1 * values[min(length - 1, i + 2)]
                        + ac2 * values[min(length - 1, i + 3)] + ac3 * values[min(length - 1, i + 4)])
                feedback = ((d0 * backward[i + 1] if i + 1 < length else ab0 * vl)
                            + (d1 * backward[i + 2] if i + 2 < length else ab1 * vl)
                            + (d2 * backward[i + 3] if i + 3 < length else ab2 * vl)
                            + ab3 * vl)
                backward[i] = feed - feedback
            for i in range(length - 5, -1, -1):
                feed = ac0 * values[i + 1] + ac1 * values[i + 2] + ac2 * values[i + 3] + ac3 * values[i + 4]
                feedback = d0 * backward[i + 1] + d1 * backward[i + 2] + d2 * backward[i + 3] + d3 * backward[i + 4]
                backward[i] = feed - feedback
            for i in range(length):
                output[line_number, i] = forward[i] + backward[i]
    return output


@njit(cache=True, fastmath=False, error_model="numpy", parallel=True)
def recursive_axis2_3d_64(src, dst, numerator, denominator, anticausal, causal_boundary, anti_boundary,
                          cast_f32, use_parallel):
    nz, ny, nx = src.shape
    total_lines = nz * ny
    n0, n1, n2, n3 = numerator[0], numerator[1], numerator[2], numerator[3]
    d0, d1, d2, d3 = denominator[0], denominator[1], denominator[2], denominator[3]
    ac0, ac1, ac2, ac3 = anticausal[0], anticausal[1], anticausal[2], anticausal[3]
    cb0, cb1, cb2, cb3 = causal_boundary[0], causal_boundary[1], causal_boundary[2], causal_boundary[3]
    ab0, ab1, ab2, ab3 = anti_boundary[0], anti_boundary[1], anti_boundary[2], anti_boundary[3]
    if use_parallel:
        for row in prange(total_lines):
            r = np.int64(row); z = r // ny; y = r - z * ny
            forward = np.empty(nx, np.float64)
            backward = np.empty(nx, np.float64)
            v0 = src[z, y, 0]; vl = src[z, y, nx - 1]
            for i in range(4):
                feed = (n0 * src[z, y, i] + n1 * src[z, y, max(0, i - 1)]
                        + n2 * src[z, y, max(0, i - 2)] + n3 * src[z, y, max(0, i - 3)])
                feedback = ((d0 * forward[i - 1] if i >= 1 else cb0 * v0)
                            + (d1 * forward[i - 2] if i >= 2 else cb1 * v0)
                            + (d2 * forward[i - 3] if i >= 3 else cb2 * v0)
                            + cb3 * v0)
                forward[i] = feed - feedback
            for i in range(4, nx):
                feed = n0 * src[z, y, i] + n1 * src[z, y, i - 1] + n2 * src[z, y, i - 2] + n3 * src[z, y, i - 3]
                feedback = d0 * forward[i - 1] + d1 * forward[i - 2] + d2 * forward[i - 3] + d3 * forward[i - 4]
                forward[i] = feed - feedback
            for i in range(nx - 1, nx - 5, -1):
                feed = (ac0 * src[z, y, min(nx - 1, i + 1)] + ac1 * src[z, y, min(nx - 1, i + 2)]
                        + ac2 * src[z, y, min(nx - 1, i + 3)] + ac3 * src[z, y, min(nx - 1, i + 4)])
                feedback = ((d0 * backward[i + 1] if i + 1 < nx else ab0 * vl)
                            + (d1 * backward[i + 2] if i + 2 < nx else ab1 * vl)
                            + (d2 * backward[i + 3] if i + 3 < nx else ab2 * vl)
                            + ab3 * vl)
                backward[i] = feed - feedback
            for i in range(nx - 5, -1, -1):
                feed = ac0 * src[z, y, i + 1] + ac1 * src[z, y, i + 2] + ac2 * src[z, y, i + 3] + ac3 * src[z, y, i + 4]
                feedback = d0 * backward[i + 1] + d1 * backward[i + 2] + d2 * backward[i + 3] + d3 * backward[i + 4]
                backward[i] = feed - feedback
            if cast_f32:
                for i in range(nx):
                    dst[z, y, i] = np.float64(np.float32(forward[i] + backward[i]))
            else:
                for i in range(nx):
                    dst[z, y, i] = forward[i] + backward[i]
    else:
        forward = np.empty(nx, np.float64)
        backward = np.empty(nx, np.float64)
        for z in range(nz):
            for y in range(ny):
                v0 = src[z, y, 0]; vl = src[z, y, nx - 1]
                for i in range(4):
                    feed = (n0 * src[z, y, i] + n1 * src[z, y, max(0, i - 1)]
                            + n2 * src[z, y, max(0, i - 2)] + n3 * src[z, y, max(0, i - 3)])
                    feedback = ((d0 * forward[i - 1] if i >= 1 else cb0 * v0)
                                + (d1 * forward[i - 2] if i >= 2 else cb1 * v0)
                                + (d2 * forward[i - 3] if i >= 3 else cb2 * v0)
                                + cb3 * v0)
                    forward[i] = feed - feedback
                for i in range(4, nx):
                    feed = n0 * src[z, y, i] + n1 * src[z, y, i - 1] + n2 * src[z, y, i - 2] + n3 * src[z, y, i - 3]
                    feedback = d0 * forward[i - 1] + d1 * forward[i - 2] + d2 * forward[i - 3] + d3 * forward[i - 4]
                    forward[i] = feed - feedback
                for i in range(nx - 1, nx - 5, -1):
                    feed = (ac0 * src[z, y, min(nx - 1, i + 1)] + ac1 * src[z, y, min(nx - 1, i + 2)]
                            + ac2 * src[z, y, min(nx - 1, i + 3)] + ac3 * src[z, y, min(nx - 1, i + 4)])
                    feedback = ((d0 * backward[i + 1] if i + 1 < nx else ab0 * vl)
                                + (d1 * backward[i + 2] if i + 2 < nx else ab1 * vl)
                                + (d2 * backward[i + 3] if i + 3 < nx else ab2 * vl)
                                + ab3 * vl)
                    backward[i] = feed - feedback
                for i in range(nx - 5, -1, -1):
                    feed = ac0 * src[z, y, i + 1] + ac1 * src[z, y, i + 2] + ac2 * src[z, y, i + 3] + ac3 * src[z, y, i + 4]
                    feedback = d0 * backward[i + 1] + d1 * backward[i + 2] + d2 * backward[i + 3] + d3 * backward[i + 4]
                    backward[i] = feed - feedback
                if cast_f32:
                    for i in range(nx):
                        dst[z, y, i] = np.float64(np.float32(forward[i] + backward[i]))
                else:
                    for i in range(nx):
                        dst[z, y, i] = forward[i] + backward[i]


@njit(cache=True, fastmath=False, error_model="numpy", parallel=True)
def recursive_axis1_3d_64(src, dst, numerator, denominator, anticausal, causal_boundary, anti_boundary,
                          cast_f32, use_parallel):
    nz, ny, nx = src.shape
    bw = 16
    nxb = (nx + bw - 1) // bw
    n0, n1, n2, n3 = numerator[0], numerator[1], numerator[2], numerator[3]
    d0, d1, d2, d3 = denominator[0], denominator[1], denominator[2], denominator[3]
    ac0, ac1, ac2, ac3 = anticausal[0], anticausal[1], anticausal[2], anticausal[3]
    cb0, cb1, cb2, cb3 = causal_boundary[0], causal_boundary[1], causal_boundary[2], causal_boundary[3]
    ab0, ab1, ab2, ab3 = anti_boundary[0], anti_boundary[1], anti_boundary[2], anti_boundary[3]
    if use_parallel:
        for tid in prange(nz * nxb):
            t = np.int64(tid); z = t // nxb; xb = t - z * nxb
            xs = xb * bw; bx = min(bw, nx - xs)
            fwd = np.empty((ny, bw), np.float64)
            bwd = np.empty((ny, bw), np.float64)
            for i in range(4):
                i1 = max(0, i - 1); i2 = max(0, i - 2); i3 = max(0, i - 3)
                for j in range(bx):
                    x = xs + j; v0 = src[z, 0, x]
                    feed = n0 * src[z, i, x] + n1 * src[z, i1, x] + n2 * src[z, i2, x] + n3 * src[z, i3, x]
                    feedback = ((d0 * fwd[i - 1, j] if i >= 1 else cb0 * v0)
                                + (d1 * fwd[i - 2, j] if i >= 2 else cb1 * v0)
                                + (d2 * fwd[i - 3, j] if i >= 3 else cb2 * v0)
                                + cb3 * v0)
                    fwd[i, j] = feed - feedback
            for i in range(4, ny):
                for j in range(bx):
                    x = xs + j
                    feed = n0 * src[z, i, x] + n1 * src[z, i - 1, x] + n2 * src[z, i - 2, x] + n3 * src[z, i - 3, x]
                    feedback = d0 * fwd[i - 1, j] + d1 * fwd[i - 2, j] + d2 * fwd[i - 3, j] + d3 * fwd[i - 4, j]
                    fwd[i, j] = feed - feedback
            for i in range(ny - 1, ny - 5, -1):
                p1 = min(ny - 1, i + 1); p2 = min(ny - 1, i + 2); p3 = min(ny - 1, i + 3); p4 = min(ny - 1, i + 4)
                for j in range(bx):
                    x = xs + j; vl = src[z, ny - 1, x]
                    feed = ac0 * src[z, p1, x] + ac1 * src[z, p2, x] + ac2 * src[z, p3, x] + ac3 * src[z, p4, x]
                    feedback = ((d0 * bwd[i + 1, j] if i + 1 < ny else ab0 * vl)
                                + (d1 * bwd[i + 2, j] if i + 2 < ny else ab1 * vl)
                                + (d2 * bwd[i + 3, j] if i + 3 < ny else ab2 * vl)
                                + ab3 * vl)
                    bwd[i, j] = feed - feedback
            for i in range(ny - 5, -1, -1):
                for j in range(bx):
                    x = xs + j
                    feed = ac0 * src[z, i + 1, x] + ac1 * src[z, i + 2, x] + ac2 * src[z, i + 3, x] + ac3 * src[z, i + 4, x]
                    feedback = d0 * bwd[i + 1, j] + d1 * bwd[i + 2, j] + d2 * bwd[i + 3, j] + d3 * bwd[i + 4, j]
                    bwd[i, j] = feed - feedback
            if cast_f32:
                for i in range(ny):
                    for j in range(bx):
                        dst[z, i, xs + j] = np.float64(np.float32(fwd[i, j] + bwd[i, j]))
            else:
                for i in range(ny):
                    for j in range(bx):
                        dst[z, i, xs + j] = fwd[i, j] + bwd[i, j]
    else:
        fwd = np.empty((ny, bw), np.float64)
        bwd = np.empty((ny, bw), np.float64)
        for z in range(nz):
            for xb in range(nxb):
                xs = xb * bw; bx = min(bw, nx - xs)
                for i in range(4):
                    i1 = max(0, i - 1); i2 = max(0, i - 2); i3 = max(0, i - 3)
                    for j in range(bx):
                        x = xs + j; v0 = src[z, 0, x]
                        feed = n0 * src[z, i, x] + n1 * src[z, i1, x] + n2 * src[z, i2, x] + n3 * src[z, i3, x]
                        feedback = ((d0 * fwd[i - 1, j] if i >= 1 else cb0 * v0)
                                    + (d1 * fwd[i - 2, j] if i >= 2 else cb1 * v0)
                                    + (d2 * fwd[i - 3, j] if i >= 3 else cb2 * v0)
                                    + cb3 * v0)
                        fwd[i, j] = feed - feedback
                for i in range(4, ny):
                    for j in range(bx):
                        x = xs + j
                        feed = n0 * src[z, i, x] + n1 * src[z, i - 1, x] + n2 * src[z, i - 2, x] + n3 * src[z, i - 3, x]
                        feedback = d0 * fwd[i - 1, j] + d1 * fwd[i - 2, j] + d2 * fwd[i - 3, j] + d3 * fwd[i - 4, j]
                        fwd[i, j] = feed - feedback
                for i in range(ny - 1, ny - 5, -1):
                    p1 = min(ny - 1, i + 1); p2 = min(ny - 1, i + 2); p3 = min(ny - 1, i + 3); p4 = min(ny - 1, i + 4)
                    for j in range(bx):
                        x = xs + j; vl = src[z, ny - 1, x]
                        feed = ac0 * src[z, p1, x] + ac1 * src[z, p2, x] + ac2 * src[z, p3, x] + ac3 * src[z, p4, x]
                        feedback = ((d0 * bwd[i + 1, j] if i + 1 < ny else ab0 * vl)
                                    + (d1 * bwd[i + 2, j] if i + 2 < ny else ab1 * vl)
                                    + (d2 * bwd[i + 3, j] if i + 3 < ny else ab2 * vl)
                                    + ab3 * vl)
                        bwd[i, j] = feed - feedback
                for i in range(ny - 5, -1, -1):
                    for j in range(bx):
                        x = xs + j
                        feed = ac0 * src[z, i + 1, x] + ac1 * src[z, i + 2, x] + ac2 * src[z, i + 3, x] + ac3 * src[z, i + 4, x]
                        feedback = d0 * bwd[i + 1, j] + d1 * bwd[i + 2, j] + d2 * bwd[i + 3, j] + d3 * bwd[i + 4, j]
                        bwd[i, j] = feed - feedback
                if cast_f32:
                    for i in range(ny):
                        for j in range(bx):
                            dst[z, i, xs + j] = np.float64(np.float32(fwd[i, j] + bwd[i, j]))
                else:
                    for i in range(ny):
                        for j in range(bx):
                            dst[z, i, xs + j] = fwd[i, j] + bwd[i, j]


@njit(cache=True, fastmath=False, error_model="numpy", parallel=True)
def recursive_axis0_3d_64(src, dst, numerator, denominator, anticausal, causal_boundary, anti_boundary,
                          cast_f32, use_parallel):
    nz, ny, nx = src.shape
    bw = 16
    nxb = (nx + bw - 1) // bw
    n0, n1, n2, n3 = numerator[0], numerator[1], numerator[2], numerator[3]
    d0, d1, d2, d3 = denominator[0], denominator[1], denominator[2], denominator[3]
    ac0, ac1, ac2, ac3 = anticausal[0], anticausal[1], anticausal[2], anticausal[3]
    cb0, cb1, cb2, cb3 = causal_boundary[0], causal_boundary[1], causal_boundary[2], causal_boundary[3]
    ab0, ab1, ab2, ab3 = anti_boundary[0], anti_boundary[1], anti_boundary[2], anti_boundary[3]
    if use_parallel:
        for tid in prange(ny * nxb):
            t = np.int64(tid); y = t // nxb; xb = t - y * nxb
            xs = xb * bw; bx = min(bw, nx - xs)
            fwd = np.empty((nz, bw), np.float64)
            bwd = np.empty((nz, bw), np.float64)
            for i in range(4):
                i1 = max(0, i - 1); i2 = max(0, i - 2); i3 = max(0, i - 3)
                for j in range(bx):
                    x = xs + j; v0 = src[0, y, x]
                    feed = n0 * src[i, y, x] + n1 * src[i1, y, x] + n2 * src[i2, y, x] + n3 * src[i3, y, x]
                    feedback = ((d0 * fwd[i - 1, j] if i >= 1 else cb0 * v0)
                                + (d1 * fwd[i - 2, j] if i >= 2 else cb1 * v0)
                                + (d2 * fwd[i - 3, j] if i >= 3 else cb2 * v0)
                                + cb3 * v0)
                    fwd[i, j] = feed - feedback
            for i in range(4, nz):
                for j in range(bx):
                    x = xs + j
                    feed = n0 * src[i, y, x] + n1 * src[i - 1, y, x] + n2 * src[i - 2, y, x] + n3 * src[i - 3, y, x]
                    feedback = d0 * fwd[i - 1, j] + d1 * fwd[i - 2, j] + d2 * fwd[i - 3, j] + d3 * fwd[i - 4, j]
                    fwd[i, j] = feed - feedback
            for i in range(nz - 1, nz - 5, -1):
                p1 = min(nz - 1, i + 1); p2 = min(nz - 1, i + 2); p3 = min(nz - 1, i + 3); p4 = min(nz - 1, i + 4)
                for j in range(bx):
                    x = xs + j; vl = src[nz - 1, y, x]
                    feed = ac0 * src[p1, y, x] + ac1 * src[p2, y, x] + ac2 * src[p3, y, x] + ac3 * src[p4, y, x]
                    feedback = ((d0 * bwd[i + 1, j] if i + 1 < nz else ab0 * vl)
                                + (d1 * bwd[i + 2, j] if i + 2 < nz else ab1 * vl)
                                + (d2 * bwd[i + 3, j] if i + 3 < nz else ab2 * vl)
                                + ab3 * vl)
                    bwd[i, j] = feed - feedback
            for i in range(nz - 5, -1, -1):
                for j in range(bx):
                    x = xs + j
                    feed = ac0 * src[i + 1, y, x] + ac1 * src[i + 2, y, x] + ac2 * src[i + 3, y, x] + ac3 * src[i + 4, y, x]
                    feedback = d0 * bwd[i + 1, j] + d1 * bwd[i + 2, j] + d2 * bwd[i + 3, j] + d3 * bwd[i + 4, j]
                    bwd[i, j] = feed - feedback
            if cast_f32:
                for i in range(nz):
                    for j in range(bx):
                        dst[i, y, xs + j] = np.float64(np.float32(fwd[i, j] + bwd[i, j]))
            else:
                for i in range(nz):
                    for j in range(bx):
                        dst[i, y, xs + j] = fwd[i, j] + bwd[i, j]
    else:
        fwd = np.empty((nz, bw), np.float64)
        bwd = np.empty((nz, bw), np.float64)
        for y in range(ny):
            for xb in range(nxb):
                xs = xb * bw; bx = min(bw, nx - xs)
                for i in range(4):
                    i1 = max(0, i - 1); i2 = max(0, i - 2); i3 = max(0, i - 3)
                    for j in range(bx):
                        x = xs + j; v0 = src[0, y, x]
                        feed = n0 * src[i, y, x] + n1 * src[i1, y, x] + n2 * src[i2, y, x] + n3 * src[i3, y, x]
                        feedback = ((d0 * fwd[i - 1, j] if i >= 1 else cb0 * v0)
                                    + (d1 * fwd[i - 2, j] if i >= 2 else cb1 * v0)
                                    + (d2 * fwd[i - 3, j] if i >= 3 else cb2 * v0)
                                    + cb3 * v0)
                        fwd[i, j] = feed - feedback
                for i in range(4, nz):
                    for j in range(bx):
                        x = xs + j
                        feed = n0 * src[i, y, x] + n1 * src[i - 1, y, x] + n2 * src[i - 2, y, x] + n3 * src[i - 3, y, x]
                        feedback = d0 * fwd[i - 1, j] + d1 * fwd[i - 2, j] + d2 * fwd[i - 3, j] + d3 * fwd[i - 4, j]
                        fwd[i, j] = feed - feedback
                for i in range(nz - 1, nz - 5, -1):
                    p1 = min(nz - 1, i + 1); p2 = min(nz - 1, i + 2); p3 = min(nz - 1, i + 3); p4 = min(nz - 1, i + 4)
                    for j in range(bx):
                        x = xs + j; vl = src[nz - 1, y, x]
                        feed = ac0 * src[p1, y, x] + ac1 * src[p2, y, x] + ac2 * src[p3, y, x] + ac3 * src[p4, y, x]
                        feedback = ((d0 * bwd[i + 1, j] if i + 1 < nz else ab0 * vl)
                                    + (d1 * bwd[i + 2, j] if i + 2 < nz else ab1 * vl)
                                    + (d2 * bwd[i + 3, j] if i + 3 < nz else ab2 * vl)
                                    + ab3 * vl)
                        bwd[i, j] = feed - feedback
                for i in range(nz - 5, -1, -1):
                    for j in range(bx):
                        x = xs + j
                        feed = ac0 * src[i + 1, y, x] + ac1 * src[i + 2, y, x] + ac2 * src[i + 3, y, x] + ac3 * src[i + 4, y, x]
                        feedback = d0 * bwd[i + 1, j] + d1 * bwd[i + 2, j] + d2 * bwd[i + 3, j] + d3 * bwd[i + 4, j]
                        bwd[i, j] = feed - feedback
                if cast_f32:
                    for i in range(nz):
                        for j in range(bx):
                            dst[i, y, xs + j] = np.float64(np.float32(fwd[i, j] + bwd[i, j]))
                else:
                    for i in range(nz):
                        for j in range(bx):
                            dst[i, y, xs + j] = fwd[i, j] + bwd[i, j]


def recursive_lines(lines, numerator, denominator, anticausal, causal_boundary, anti_boundary):
    if lines.size >= _PARALLEL_VALUES and lines.shape[0] >= 8 and get_num_threads() > 1:
        tasks = min(lines.shape[0], max(1, get_num_threads() * 4))
        return _recursive_lines_parallel(lines, numerator, denominator, anticausal, causal_boundary, anti_boundary, tasks)
    return _recursive_lines_serial(lines, numerator, denominator, anticausal, causal_boundary, anti_boundary)


@njit(cache=True, fastmath=False)
def _convolve_lines_serial(lines, kernel):
    output = np.empty(lines.shape, dtype=np.float64)
    radius = kernel.size // 2
    for line in range(lines.shape[0]):
        for i in range(lines.shape[1]):
            total = 0.0
            for k in range(kernel.size):
                total += kernel[k] * lines[line, min(max(i+k-radius, 0), lines.shape[1]-1)]
            output[line, i] = total
    return output


@njit(cache=True, fastmath=False, parallel=True)
def _convolve_lines_parallel(lines, kernel):
    output = np.empty(lines.shape, dtype=np.float64)
    radius = kernel.size // 2
    for line in prange(lines.shape[0]):
        for i in range(lines.shape[1]):
            total = 0.0
            for k in range(kernel.size):
                total += kernel[k] * lines[line, min(max(i+k-radius, 0), lines.shape[1]-1)]
            output[line, i] = total
    return output


def convolve_lines(lines, kernel):
    if lines.size >= _PARALLEL_VALUES and lines.shape[0] >= 8 and get_num_threads() > 1:
        return _convolve_lines_parallel(lines, kernel)
    return _convolve_lines_serial(lines, kernel)


@njit(cache=True, fastmath=False, inline="always")
def _field_axis_row(data, kernel, dimension, c, z, y, output):
    """Keep tap order, but stream native x-contiguous field rows directly."""
    nz, ny, nx = data.shape[1:]
    radius = kernel.size//2
    for x in range(nx):
        output[c, z, y, np.uint64(x)] = 0.0
    if dimension == 0:
        for k in range(kernel.size):
            shift = k-radius
            left_end = min(max(-shift, 0), nx)
            interior_end = min(max(nx-shift, 0), nx)
            coefficient = kernel[k]
            for x in range(left_end):
                output[c, z, y, np.uint64(x)] += coefficient*data[c, z, y, 0]
            for x in range(left_end, interior_end):
                output[c, z, y, np.uint64(x)] += coefficient*data[c, z, y, np.uint64(x+shift)]
            for x in range(interior_end, nx):
                output[c, z, y, np.uint64(x)] += coefficient*data[c, z, y, nx-1]
    elif dimension == 1:
        for k in range(kernel.size):
            source_y = min(max(y+k-radius, 0), ny-1)
            coefficient = kernel[k]
            for x in range(nx):
                output[c, z, y, np.uint64(x)] += coefficient*data[c, z, source_y, np.uint64(x)]
    else:
        for k in range(kernel.size):
            source_z = min(max(z+k-radius, 0), nz-1)
            coefficient = kernel[k]
            for x in range(nx):
                output[c, z, y, np.uint64(x)] += coefficient*data[c, source_z, y, np.uint64(x)]


@njit(cache=True, fastmath=False)
def _convolve_field_axis_serial(data, kernel, dimension):
    output = np.empty(data.shape, np.float64)
    for c in range(data.shape[0]):
        for z in range(data.shape[1]):
            for y in range(data.shape[2]):
                _field_axis_row(data, kernel, dimension, c, z, y, output)
    return output


@njit(cache=True, fastmath=False, parallel=True)
def _convolve_field_axis_parallel(data, kernel, dimension):
    output = np.empty(data.shape, np.float64)
    nz, ny = data.shape[1:3]
    for task in prange(data.shape[0]*nz*ny):
        row = np.int64(task)
        c, z, y = row//(nz*ny), (row//ny) % nz, row % ny
        _field_axis_row(data, kernel, dimension, c, z, y, output)
    return output


def convolve_field_axis(data, kernel, dimension):
    if dimension not in (0, 1, 2):
        raise ValueError("Field convolution dimension must be x/y/z = 0/1/2")
    function = (_convolve_field_axis_parallel if data.size >= _PARALLEL_VALUES
                and get_num_threads() > 1 else _convolve_field_axis_serial)
    return function(data, kernel, dimension)


@njit(cache=True, fastmath=False)
def _central_gradient_serial(data, inverse_index_to_lps):
    nz, ny, nx = data.shape
    gradient = np.zeros((3, nz, ny, nx), dtype=np.float64)
    for z in range(nz):
        for y in range(ny):
            for x in range(nx):
                gx, gy, gz = 0.0, 0.0, 0.0
                if 0 < x < nx-1:
                    gx = .5 * (data[z, y, x+1] - data[z, y, x-1])
                if 0 < y < ny-1:
                    gy = .5 * (data[z, y+1, x] - data[z, y-1, x])
                if 0 < z < nz-1:
                    gz = .5 * (data[z+1, y, x] - data[z-1, y, x])
                for c in range(3):
                    gradient[c, z, y, x] = (inverse_index_to_lps[0, c]*gx +
                                             inverse_index_to_lps[1, c]*gy + inverse_index_to_lps[2, c]*gz)
    return gradient


@njit(cache=True, fastmath=False, parallel=True)
def _central_gradient_parallel(data, inverse_index_to_lps):
    nz, ny, nx = data.shape
    gradient = np.zeros((3, nz, ny, nx), dtype=np.float64)
    for z in prange(nz):
        for y in range(ny):
            for x in range(nx):
                gx, gy, gz = 0.0, 0.0, 0.0
                if 0 < x < nx-1:
                    gx = .5 * (data[z, y, x+1] - data[z, y, x-1])
                if 0 < y < ny-1:
                    gy = .5 * (data[z, y+1, x] - data[z, y-1, x])
                if 0 < z < nz-1:
                    gz = .5 * (data[z+1, y, x] - data[z-1, y, x])
                for c in range(3):
                    gradient[c, z, y, x] = (inverse_index_to_lps[0, c]*gx +
                                             inverse_index_to_lps[1, c]*gy + inverse_index_to_lps[2, c]*gz)
    return gradient


def central_gradient(data, inverse_index_to_lps):
    if data.size >= _PARALLEL_VALUES and get_num_threads() > 1:
        return _central_gradient_parallel(data, inverse_index_to_lps)
    return _central_gradient_serial(data, inverse_index_to_lps)


@njit(cache=True, fastmath=False)
def _mix_field_and_zero_boundary_serial(smoothed, original, weight):
    output = np.empty(smoothed.shape, dtype=np.float64)
    _, nz, ny, nx = original.shape
    for c in range(3):
        for z in range(nz):
            for y in range(ny):
                for x in range(nx):
                    if x == 0 or y == 0 or z == 0 or x == nx-1 or y == ny-1 or z == nz-1:
                        output[c, z, y, x] = 0.0
                    else:
                        output[c, z, y, x] = smoothed[c, z, y, x]*weight + original[c, z, y, x]*(1-weight)
    return output


@njit(cache=True, fastmath=False, parallel=True)
def _mix_field_and_zero_boundary_parallel(smoothed, original, weight):
    output = np.empty(smoothed.shape, dtype=np.float64)
    _, nz, ny, nx = original.shape
    for task in prange(3 * nz):
        c = np.int64(task) // nz
        z = np.int64(task) % nz
        for y in range(ny):
            for x in range(nx):
                if x == 0 or y == 0 or z == 0 or x == nx-1 or y == ny-1 or z == nz-1:
                    output[c, z, y, x] = 0.0
                else:
                    output[c, z, y, x] = smoothed[c, z, y, x]*weight + original[c, z, y, x]*(1-weight)
    return output


def mix_field_and_zero_boundary(smoothed, original, weight):
    if original.size >= _PARALLEL_VALUES and get_num_threads() > 1:
        return _mix_field_and_zero_boundary_parallel(smoothed, original, weight)
    return _mix_field_and_zero_boundary_serial(smoothed, original, weight)


@njit(cache=True,fastmath=False,parallel=True)
def convolve_field_into(data,kernel,dimension,output,use_parallel):
    nz,ny=data.shape[1:3]
    if use_parallel:
        for task in prange(data.shape[0]*nz*ny):
            row=np.int64(task)
            _field_axis_row(data,kernel,dimension,row//(nz*ny),(row//ny)%nz,row%ny,output)
    else:
        for c in range(data.shape[0]):
            for z in range(nz):
                for y in range(ny):
                    _field_axis_row(data,kernel,dimension,c,z,y,output)
    return output


@njit(cache=True,fastmath=False,inline="always")
def _mix_owned_row(data,original,weight,c,z,y,output):
    _,nz,ny,nx=data.shape
    for x in range(nx):
        if x==0 or y==0 or z==0 or x==nx-1 or y==ny-1 or z==nz-1:
            output[c,z,y,x]=0.0
        else:
            output[c,z,y,x]=data[c,z,y,x]*weight+original[c,z,y,x]*(1-weight)


@njit(cache=True,fastmath=False,parallel=True)
def mix_field_inplace(data,original,weight,use_parallel):
    _,nz,ny,nx=data.shape
    if use_parallel:
        for task in prange(3*nz*ny):
            row=np.int64(task)
            _mix_owned_row(data,original,weight,row//(nz*ny),(row//ny)%nz,row%ny,data)
    else:
        for c in range(3):
            for z in range(nz):
                for y in range(ny):
                    _mix_owned_row(data,original,weight,c,z,y,data)
    return data


@njit(cache=True, fastmath=False, inline="always")
def _field_z_mix_row(data, kernel, original, weight, c, z, y, output):
    _, nz, ny, nx = data.shape
    if z == 0 or z == nz - 1 or y == 0 or y == ny - 1:
        for x in range(nx):
            output[c, z, y, x] = 0.0
        return
    radius = kernel.size // 2
    for x in range(nx):
        output[c, z, y, x] = 0.0
    for k in range(kernel.size):
        source_z = min(max(z + k - radius, 0), nz - 1)
        coefficient = kernel[k]
        for x in range(1, nx - 1):
            output[c, z, y, x] += coefficient * data[c, source_z, y, x]
    if weight == 1.0:
        if nx >= 1:
            output[c, z, y, 0] = 0.0
            output[c, z, y, nx - 1] = 0.0
    else:
        one_minus_w = 1.0 - weight
        output[c, z, y, 0] = 0.0
        for x in range(1, nx - 1):
            output[c, z, y, x] = output[c, z, y, x] * weight + original[c, z, y, x] * one_minus_w
        if nx > 1:
            output[c, z, y, nx - 1] = 0.0


@njit(cache=True, fastmath=False, parallel=True)
def convolve_field_z_mix_into(data, kernel, original, weight, output, use_parallel):
    nz, ny = data.shape[1:3]
    if use_parallel:
        for task in prange(data.shape[0] * nz * ny):
            row = np.int64(task)
            _field_z_mix_row(data, kernel, original, weight, row // (nz * ny), (row // ny) % nz, row % ny, output)
    else:
        for c in range(data.shape[0]):
            for z in range(nz):
                for y in range(ny):
                    _field_z_mix_row(data, kernel, original, weight, c, z, y, output)
    return output


@intrinsic
def _sym_v8_64_x(typingctx, src, base_idx, karr, rx, dst, dst_idx):
    """Strict no-FMA 8-wide (4x v2f64) symmetric 1D convolution along x."""
    sig = types.void(src, types.intp, karr, types.intp, dst, types.intp)

    def codegen(context, builder, signature, args):
        src_a, bidx, k_a, rx_v, dst_a, didx = args
        f64 = ir.DoubleType()
        v2 = ir.VectorType(f64, 2)
        p_v2 = v2.as_pointer()
        src_ptr = context.make_helper(builder, signature.args[0], src_a).data
        k_ptr = context.make_helper(builder, signature.args[2], k_a).data
        dst_ptr = context.make_helper(builder, signature.args[4], dst_a).data
        i64 = rx_v.type
        i32 = ir.IntType(32)

        def splat2(scalar):
            vec = ir.Constant(v2, ir.Undefined)
            vec = builder.insert_element(vec, scalar, ir.Constant(i32, 0))
            return builder.insert_element(vec, scalar, ir.Constant(i32, 1))

        c0 = splat2(builder.load(builder.gep(k_ptr, [rx_v])))
        inits = [
            builder.fmul(
                c0,
                builder.load(
                    builder.bitcast(
                        builder.gep(src_ptr, [bidx if i == 0 else builder.add(bidx, ir.Constant(i64, 2 * i))]),
                        p_v2,
                    ),
                    align=8,
                ),
            )
            for i in range(4)
        ]
        entry = builder.block
        loop = builder.append_basic_block('dloop')
        exit_bb = builder.append_basic_block('dexit')
        builder.cbranch(builder.icmp_signed('>=', rx_v, ir.Constant(i64, 1)), loop, exit_bb)

        builder.position_at_end(loop)
        d_phi = builder.phi(i64)
        d_phi.add_incoming(ir.Constant(i64, 1), entry)
        phis = [builder.phi(v2) for _ in range(4)]
        for i in range(4):
            phis[i].add_incoming(inits[i], entry)
        cf = splat2(builder.load(builder.gep(k_ptr, [builder.sub(rx_v, d_phi)])))
        lo0 = builder.sub(bidx, d_phi)
        hi0 = builder.add(bidx, d_phi)
        nas = []
        for i in range(4):
            lo = lo0 if i == 0 else builder.add(lo0, ir.Constant(i64, 2 * i))
            hi = hi0 if i == 0 else builder.add(hi0, ir.Constant(i64, 2 * i))
            vl = builder.load(builder.bitcast(builder.gep(src_ptr, [lo]), p_v2), align=8)
            vr = builder.load(builder.bitcast(builder.gep(src_ptr, [hi]), p_v2), align=8)
            na = builder.fadd(phis[i], builder.fmul(cf, builder.fadd(vl, vr)))
            phis[i].add_incoming(na, loop)
            nas.append(na)
        d_next = builder.add(d_phi, ir.Constant(i64, 1))
        d_phi.add_incoming(d_next, loop)
        builder.cbranch(builder.icmp_signed('<=', d_next, rx_v), loop, exit_bb)

        builder.position_at_end(exit_bb)
        # Emit all PHI nodes before any store instruction in exit_bb.
        res = [builder.phi(v2) for _ in range(4)]
        for i in range(4):
            res[i].add_incoming(inits[i], entry)
            res[i].add_incoming(nas[i], loop)
        for i in range(4):
            doff = didx if i == 0 else builder.add(didx, ir.Constant(i64, 2 * i))
            builder.store(res[i], builder.bitcast(builder.gep(dst_ptr, [doff]), p_v2), align=8)
        return context.get_dummy_value()

    return sig, codegen


@intrinsic
def _sym_v8_64_strided(typingctx, src, c0_off, lo_offs, hi_offs, x_add, karr, r_val, dst, dst_idx):
    """Strict no-FMA 8-wide (4x v2f64) symmetric strided convolution over y or z."""
    sig = types.void(src, types.intp, lo_offs, hi_offs, types.intp, karr, types.intp, dst, types.intp)

    def codegen(context, builder, signature, args):
        src_a, c0o, lo_a, hi_a, xadd, k_a, rv, dst_a, didx = args
        f64 = ir.DoubleType()
        v2 = ir.VectorType(f64, 2)
        p_v2 = v2.as_pointer()
        src_ptr = context.make_helper(builder, signature.args[0], src_a).data
        lo_ptr = context.make_helper(builder, signature.args[2], lo_a).data
        hi_ptr = context.make_helper(builder, signature.args[3], hi_a).data
        k_ptr = context.make_helper(builder, signature.args[5], k_a).data
        dst_ptr = context.make_helper(builder, signature.args[7], dst_a).data
        i64 = rv.type
        i32 = ir.IntType(32)

        def splat2(scalar):
            vec = ir.Constant(v2, ir.Undefined)
            vec = builder.insert_element(vec, scalar, ir.Constant(i32, 0))
            return builder.insert_element(vec, scalar, ir.Constant(i32, 1))

        c0 = splat2(builder.load(builder.gep(k_ptr, [rv])))
        c0x = builder.add(c0o, xadd)
        inits = [
            builder.fmul(
                c0,
                builder.load(
                    builder.bitcast(
                        builder.gep(src_ptr, [c0x if i == 0 else builder.add(c0x, ir.Constant(i64, 2 * i))]),
                        p_v2,
                    ),
                    align=8,
                ),
            )
            for i in range(4)
        ]
        entry = builder.block
        loop = builder.append_basic_block('dloop')
        exit_bb = builder.append_basic_block('dexit')
        builder.cbranch(builder.icmp_signed('>=', rv, ir.Constant(i64, 1)), loop, exit_bb)

        builder.position_at_end(loop)
        d_phi = builder.phi(i64)
        d_phi.add_incoming(ir.Constant(i64, 1), entry)
        phis = [builder.phi(v2) for _ in range(4)]
        for i in range(4):
            phis[i].add_incoming(inits[i], entry)
        dm1 = builder.sub(d_phi, ir.Constant(i64, 1))
        cf = splat2(builder.load(builder.gep(k_ptr, [builder.sub(rv, d_phi)])))
        lo0 = builder.add(builder.load(builder.gep(lo_ptr, [dm1])), xadd)
        hi0 = builder.add(builder.load(builder.gep(hi_ptr, [dm1])), xadd)
        nas = []
        for i in range(4):
            lo = lo0 if i == 0 else builder.add(lo0, ir.Constant(i64, 2 * i))
            hi = hi0 if i == 0 else builder.add(hi0, ir.Constant(i64, 2 * i))
            vl = builder.load(builder.bitcast(builder.gep(src_ptr, [lo]), p_v2), align=8)
            vr = builder.load(builder.bitcast(builder.gep(src_ptr, [hi]), p_v2), align=8)
            na = builder.fadd(phis[i], builder.fmul(cf, builder.fadd(vl, vr)))
            phis[i].add_incoming(na, loop)
            nas.append(na)
        d_next = builder.add(d_phi, ir.Constant(i64, 1))
        d_phi.add_incoming(d_next, loop)
        builder.cbranch(builder.icmp_signed('<=', d_next, rv), loop, exit_bb)

        builder.position_at_end(exit_bb)
        # Emit all PHI nodes before any store instruction in exit_bb.
        res = [builder.phi(v2) for _ in range(4)]
        for i in range(4):
            res[i].add_incoming(inits[i], entry)
            res[i].add_incoming(nas[i], loop)
        for i in range(4):
            doff = didx if i == 0 else builder.add(didx, ir.Constant(i64, 2 * i))
            builder.store(res[i], builder.bitcast(builder.gep(dst_ptr, [doff]), p_v2), align=8)
        return context.get_dummy_value()

    return sig, codegen


@njit(cache=True, fastmath=False, error_model="numpy", inline="always")
def _sym_x_row_v8_64(v_flat, sb, kx, c0x, rx, nx, ring_y, rb):
    left_lim = min(rx, nx)
    for x in range(left_lim):
        v = c0x * v_flat[sb + x]
        for d in range(1, rx + 1):
            lx = 0 if x < d else x - d
            rx_i = nx - 1 if x + d >= nx else x + d
            v += kx[rx - d] * (v_flat[sb + lx] + v_flat[sb + rx_i])
        ring_y[rb + x] = v
    x = left_lim
    lim = nx - rx - 7
    while x < lim:
        _sym_v8_64_x(v_flat, sb + x, kx, rx, ring_y, rb + x)
        x += 8
    while x < nx:
        v = c0x * v_flat[sb + x]
        for d in range(1, rx + 1):
            lx = 0 if x < d else x - d
            rx_i = nx - 1 if x + d >= nx else x + d
            v += kx[rx - d] * (v_flat[sb + lx] + v_flat[sb + rx_i])
        ring_y[rb + x] = v
        x += 1


@njit(cache=True, fastmath=False, error_model="numpy")
def _smooth_field_p1_xy_slice64(v_flat, t_flat, kx, ky, c0x, c0y, c, z, ny, nx, ny_nx, nz_ny_nx,
                                rx, ry, ring_len, ring_y, lo_o, hi_o):
    cz_base = np.int64(c) * nz_ny_nx + np.int64(z) * ny_nx
    pre_hi = min(ny - 1, ry)
    for yy in range(pre_hi + 1):
        rb = np.int64(yy % ring_len) * nx
        sb = cz_base + np.int64(yy) * nx
        _sym_x_row_v8_64(v_flat, sb, kx, c0x, rx, nx, ring_y, rb)
    cur_hi = pre_hi
    for y in range(ny):
        yy_in = y + ry
        if yy_in < ny and yy_in > cur_hi:
            rb = np.int64(yy_in % ring_len) * nx
            sb = cz_base + np.int64(yy_in) * nx
            _sym_x_row_v8_64(v_flat, sb, kx, c0x, rx, nx, ring_y, rb)
            cur_hi = yy_in
        c0o = np.int64(y % ring_len) * nx
        for d in range(1, ry + 1):
            yl = 0 if y < d else y - d
            yh = ny - 1 if y + d >= ny else y + d
            lo_o[d - 1] = np.int64(yl % ring_len) * nx
            hi_o[d - 1] = np.int64(yh % ring_len) * nx
        db = cz_base + np.int64(y) * nx
        x = 0
        while x + 7 < nx:
            _sym_v8_64_strided(ring_y, c0o, lo_o, hi_o, x, ky, ry, t_flat, db + x)
            x += 8
        while x < nx:
            v = c0y * ring_y[c0o + x]
            for d in range(1, ry + 1):
                v += ky[ry - d] * (ring_y[lo_o[d - 1] + x] + ring_y[hi_o[d - 1] + x])
            t_flat[db + x] = v
            x += 1


@njit(cache=True, fastmath=False, error_model="numpy")
def _smooth_field_p2_z_strip64(t_flat, v_flat, o_flat, kz, c0z, weight, omw, skip_orig,
                               c, ys, ye, nz, ny, nx, ny_nx, nz_ny_nx, rz, ring_len,
                               ring_z, lo_o, hi_o, z_row):
    sy_len = ye - ys
    strip_len = sy_len * nx
    cb = np.int64(c) * nz_ny_nx
    for y in range(ys, ye):
        db0 = cb + np.int64(y) * nx
        dbl = cb + np.int64(nz - 1) * ny_nx + np.int64(y) * nx
        for x in range(nx):
            ux = np.uint64(x)
            o_flat[db0 + ux] = 0.0
            o_flat[dbl + ux] = 0.0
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
                    o_flat[db + np.uint64(x)] = 0.0
                continue
            dy_off = np.int64(dy) * nx
            c0o = np.int64(z % ring_len) * strip_len + dy_off
            for d in range(1, rz + 1):
                zl = 0 if z < d else z - d
                zh = nz - 1 if z + d >= nz else z + d
                lo_o[d - 1] = np.int64(zl % ring_len) * strip_len + dy_off
                hi_o[d - 1] = np.int64(zh % ring_len) * strip_len + dy_off
            o_flat[db] = 0.0
            if skip_orig:
                x = 1
                while x + 7 < nx - 1:
                    _sym_v8_64_strided(ring_z, c0o, lo_o, hi_o, x, kz, rz, o_flat, db + x)
                    x += 8
                while x < nx - 1:
                    v = c0z * ring_z[c0o + x]
                    for d in range(1, rz + 1):
                        v += kz[rz - d] * (ring_z[lo_o[d - 1] + x] + ring_z[hi_o[d - 1] + x])
                    o_flat[db + x] = v
                    x += 1
            else:
                x = 1
                while x + 7 < nx - 1:
                    _sym_v8_64_strided(ring_z, c0o, lo_o, hi_o, x, kz, rz, z_row, x)
                    x += 8
                while x < nx - 1:
                    v = c0z * ring_z[c0o + x]
                    for d in range(1, rz + 1):
                        v += kz[rz - d] * (ring_z[lo_o[d - 1] + x] + ring_z[hi_o[d - 1] + x])
                    z_row[x] = v
                    x += 1
                for x in range(1, nx - 1):
                    ux = np.uint64(x)
                    o_flat[db + ux] = z_row[ux] * weight + v_flat[db + ux] * omw
            o_flat[db + nx - 1] = 0.0


@njit(cache=True, fastmath=False, error_model="numpy", parallel=True)
def _smooth_field_xy_z_sym64(data, kx, ky, kz, weight, tmp, output, use_parallel):
    _, nz, ny, nx = data.shape
    v_flat = data.reshape(-1)
    t_flat = tmp.reshape(-1)
    o_flat = output.reshape(-1)
    if nz <= 2 or ny <= 2 or nx <= 2:
        if use_parallel:
            for i in prange(o_flat.size):
                o_flat[i] = 0.0
        else:
            for i in range(o_flat.size):
                o_flat[i] = 0.0
        return output
    ny_nx = np.int64(ny) * np.int64(nx)
    nz_ny_nx = np.int64(nz) * ny_nx
    rx, ry, rz = kx.size // 2, ky.size // 2, kz.size // 2
    c0x, c0y, c0z = kx[rx], ky[ry], kz[rz]
    ring_y_len = min(ny, 2 * ry + 1)
    ring_z_len = min(nz, 2 * rz + 1)
    by = 4
    nby = (ny + by - 1) // by
    omw = 1.0 - weight
    skip_orig = weight == 1.0
    if use_parallel:
        for task in prange(3 * nz):
            tid = np.int64(task)
            c, z = tid // nz, tid % nz
            ring_y = np.empty(ring_y_len * nx, np.float64)
            lo_o = np.empty(max(1, ry), np.int64)
            hi_o = np.empty(max(1, ry), np.int64)
            _smooth_field_p1_xy_slice64(v_flat, t_flat, kx, ky, c0x, c0y, c, z, ny, nx, ny_nx, nz_ny_nx,
                                        rx, ry, ring_y_len, ring_y, lo_o, hi_o)
        for task in prange(3 * nby):
            tid = np.int64(task)
            c, yb_id = tid // nby, tid % nby
            ys = yb_id * by
            ye = min(ny, ys + by)
            sy_len = ye - ys
            ring_z = np.empty(ring_z_len * sy_len * nx, np.float64)
            lo_o = np.empty(max(1, rz), np.int64)
            hi_o = np.empty(max(1, rz), np.int64)
            z_row = np.empty(nx, np.float64)
            _smooth_field_p2_z_strip64(t_flat, v_flat, o_flat, kz, c0z, weight, omw, skip_orig,
                                       c, ys, ye, nz, ny, nx, ny_nx, nz_ny_nx, rz, ring_z_len,
                                       ring_z, lo_o, hi_o, z_row)
    else:
        ring_y = np.empty(ring_y_len * nx, np.float64)
        lo_y = np.empty(max(1, ry), np.int64)
        hi_y = np.empty(max(1, ry), np.int64)
        for c in range(3):
            for z in range(nz):
                _smooth_field_p1_xy_slice64(v_flat, t_flat, kx, ky, c0x, c0y, c, z, ny, nx, ny_nx, nz_ny_nx,
                                            rx, ry, ring_y_len, ring_y, lo_y, hi_y)
        ring_z = np.empty(ring_z_len * by * nx, np.float64)
        lo_z = np.empty(max(1, rz), np.int64)
        hi_z = np.empty(max(1, rz), np.int64)
        z_row = np.empty(nx, np.float64)
        for c in range(3):
            for yb_id in range(nby):
                ys = yb_id * by
                ye = min(ny, ys + by)
                _smooth_field_p2_z_strip64(t_flat, v_flat, o_flat, kz, c0z, weight, omw, skip_orig,
                                           c, ys, ye, nz, ny, nx, ny_nx, nz_ny_nx, rz, ring_z_len,
                                           ring_z, lo_z, hi_z, z_row)
    return output


def smooth_field_xy_z_64(data, kx, ky, kz, kx_sym, ky_sym, kz_sym, weight, tmp, output, use_parallel):
    _, nz, ny, nx = data.shape
    if nz == 0 or ny == 0 or nx == 0:
        return output
    if (kx_sym and ky_sym and kz_sym
            and data.flags.c_contiguous and tmp.flags.c_contiguous and output.flags.c_contiguous):
        return _smooth_field_xy_z_sym64(data, kx, ky, kz, weight, tmp, output, use_parallel)
    convolve_field_into(data, kx, 0, output, use_parallel)
    convolve_field_into(output, ky, 1, tmp, use_parallel)
    return convolve_field_z_mix_into(tmp, kz, data, weight, output, use_parallel)
