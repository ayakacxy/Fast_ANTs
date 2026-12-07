"""FP64 linear-Mattes fusion with deterministic block PDF accumulation.

The affine, physical sampling, central-difference, and parameter-Jacobian
expressions deliberately retain the established CPU reference operation order.
Heavily occupied fixed-bin rows are split into private sample blocks. Their
compensated merge permits load-balanced workers without data races or atomic
updates. This changes reduction rounding, not the Mattes objective/derivative.
"""

import math

import numpy as np
from numba import get_num_threads, njit, prange

from fast_ants.backends.cpu.fp64.metrics.mattes_kernels import _mattes_finish
from fast_ants.backends.cpu.fp64.metrics.mattes_kernels import cubic_bspline
from fast_ants.backends.cpu.fp64.metrics.mattes_kernels import cubic_bspline_derivative
from fast_ants.backends.cpu.fp64.sampling_kernels import inside
from fast_ants.backends.cpu.fp64.sampling_kernels import linear_value
from fast_ants.core.arithmetic64 import fma64


_PARALLEL_SAMPLES = 16384
_HISTOGRAM_TILE = 32768


@njit(cache=True, fastmath=False)
def fixed_bin_order(fixed, bins, fixed_min, fixed_max):
    """Cache a stable ordering; each PDF cell sees its original sample order."""
    fixed_width = (fixed_max-fixed_min)/(bins-4)
    fixed_normalized_min = fixed_min/fixed_width-2
    sample_bins = np.empty(fixed.size, np.int32)
    counts = np.zeros(bins, np.int64)
    for n in range(fixed.size):
        fbin = min(max(int(fixed[n]/fixed_width-fixed_normalized_min), 2), bins-3)
        sample_bins[n] = fbin
        counts[fbin] += 1
    offsets = np.zeros(bins+1, np.int64)
    for fbin in range(bins):
        offsets[fbin+1] = offsets[fbin]+counts[fbin]
    ordered = np.empty(fixed.size, np.int64)
    next_sample = offsets[:-1].copy()
    for n in range(fixed.size):
        fbin = sample_bins[n]
        ordered[next_sample[fbin]] = n
        next_sample[fbin] += 1
    return offsets, ordered


@njit(cache=True, fastmath=False, inline="always")
def _gradient_component(data, mapped_x, mapped_y, mapped_z, origin, inverse_linear, spacing, component):
    """ITK physical neighbours, explicit hardware FMA, scalar scratch only."""
    offset = .5*spacing[component]
    coordinate_x = mapped_x-origin[0]
    coordinate_y = mapped_y-origin[1]
    coordinate_z = mapped_z-origin[2]
    minus_x = (mapped_x-offset if component == 0 else mapped_x)-origin[0]
    plus_x = (mapped_x+offset if component == 0 else mapped_x)-origin[0]
    minus_y = (mapped_y-offset if component == 1 else mapped_y)-origin[1]
    plus_y = (mapped_y+offset if component == 1 else mapped_y)-origin[1]
    minus_z = (mapped_z-offset if component == 2 else mapped_z)-origin[2]
    plus_z = (mapped_z+offset if component == 2 else mapped_z)-origin[2]

    negative_x, positive_x = 0.0, 0.0
    negative_x = fma64(inverse_linear[0, 0], minus_x, negative_x)
    positive_x = fma64(inverse_linear[0, 0], plus_x, positive_x)
    negative_x = fma64(inverse_linear[0, 1], minus_y, negative_x)
    positive_x = fma64(inverse_linear[0, 1], plus_y, positive_x)
    negative_x = fma64(inverse_linear[0, 2], minus_z, negative_x)
    positive_x = fma64(inverse_linear[0, 2], plus_z, positive_x)
    negative_y, positive_y = 0.0, 0.0
    negative_y = fma64(inverse_linear[1, 0], minus_x, negative_y)
    positive_y = fma64(inverse_linear[1, 0], plus_x, positive_y)
    negative_y = fma64(inverse_linear[1, 1], minus_y, negative_y)
    positive_y = fma64(inverse_linear[1, 1], plus_y, positive_y)
    negative_y = fma64(inverse_linear[1, 2], minus_z, negative_y)
    positive_y = fma64(inverse_linear[1, 2], plus_z, positive_y)
    negative_z, positive_z = 0.0, 0.0
    negative_z = fma64(inverse_linear[2, 0], minus_x, negative_z)
    positive_z = fma64(inverse_linear[2, 0], plus_x, positive_z)
    negative_z = fma64(inverse_linear[2, 1], minus_y, negative_z)
    positive_z = fma64(inverse_linear[2, 1], plus_y, positive_z)
    negative_z = fma64(inverse_linear[2, 2], minus_z, negative_z)
    positive_z = fma64(inverse_linear[2, 2], plus_z, positive_z)

    mapped_component = mapped_x if component == 0 else (mapped_y if component == 1 else mapped_z)
    delta = (mapped_component+offset)-(mapped_component-offset)
    nz, ny, nx = data.shape
    if (inside(negative_x, negative_y, negative_z, nx, ny, nz) and
            inside(positive_x, positive_y, positive_z, nx, ny, nz) and
            delta > 10*np.finfo(np.float64).eps):
        return (linear_value(data, positive_x, positive_y, positive_z)-
                linear_value(data, negative_x, negative_y, negative_z))/delta
    return 0.0


@njit(cache=True, fastmath=False, inline="always")
def _sample_one(data, point, linear, center, translation, origin, inverse_linear, spacing, derivative):
    # Keep each original three-term sum, including its initial value, while
    # avoiding per-sample NRT allocations for mapped/index/gradient scratch.
    relative_x = point[0]-center[0]
    relative_y = point[1]-center[1]
    relative_z = point[2]-center[2]
    mapped_x = center[0]+translation[0]
    mapped_x += linear[0, 0]*relative_x
    mapped_x += linear[0, 1]*relative_y
    mapped_x += linear[0, 2]*relative_z
    if not math.isfinite(mapped_x):
        return 0.0, 2, 0.0, 0.0, 0.0
    mapped_y = center[1]+translation[1]
    mapped_y += linear[1, 0]*relative_x
    mapped_y += linear[1, 1]*relative_y
    mapped_y += linear[1, 2]*relative_z
    if not math.isfinite(mapped_y):
        return 0.0, 2, 0.0, 0.0, 0.0
    mapped_z = center[2]+translation[2]
    mapped_z += linear[2, 0]*relative_x
    mapped_z += linear[2, 1]*relative_y
    mapped_z += linear[2, 2]*relative_z
    if not math.isfinite(mapped_z):
        return 0.0, 2, 0.0, 0.0, 0.0

    coordinate_x = mapped_x-origin[0]
    coordinate_y = mapped_y-origin[1]
    coordinate_z = mapped_z-origin[2]
    index_x = 0.0
    index_x = fma64(inverse_linear[0, 0], coordinate_x, index_x)
    index_x = fma64(inverse_linear[0, 1], coordinate_y, index_x)
    index_x = fma64(inverse_linear[0, 2], coordinate_z, index_x)
    index_y = 0.0
    index_y = fma64(inverse_linear[1, 0], coordinate_x, index_y)
    index_y = fma64(inverse_linear[1, 1], coordinate_y, index_y)
    index_y = fma64(inverse_linear[1, 2], coordinate_z, index_y)
    index_z = 0.0
    index_z = fma64(inverse_linear[2, 0], coordinate_x, index_z)
    index_z = fma64(inverse_linear[2, 1], coordinate_y, index_z)
    index_z = fma64(inverse_linear[2, 2], coordinate_z, index_z)
    nz, ny, nx = data.shape
    if not inside(index_x, index_y, index_z, nx, ny, nz):
        return 0.0, 0, 0.0, 0.0, 0.0
    value = linear_value(data, index_x, index_y, index_z)
    if not math.isfinite(value):
        return value, 3, 0.0, 0.0, 0.0
    if not derivative:
        return value, 1, 0.0, 0.0, 0.0

    gradient_x = _gradient_component(data, mapped_x, mapped_y, mapped_z, origin, inverse_linear, spacing, 0)
    gradient_y = _gradient_component(data, mapped_x, mapped_y, mapped_z, origin, inverse_linear, spacing, 1)
    gradient_z = _gradient_component(data, mapped_x, mapped_y, mapped_z, origin, inverse_linear, spacing, 2)
    return value, 1, gradient_x, gradient_y, gradient_z


@njit(cache=True, fastmath=False)
def _values_serial(data, points, linear, center, translation, origin, inverse_linear, spacing):
    values, states = np.empty(points.shape[0], np.float64), np.empty(points.shape[0], np.int8)
    for n in range(points.shape[0]):
        value, state, _, _, _ = _sample_one(data, points[n], linear, center, translation,
                                           origin, inverse_linear, spacing, False)
        values[n], states[n] = value, state
    return values, states


@njit(cache=True, fastmath=False, parallel=True)
def _values_parallel(data, points, linear, center, translation, origin, inverse_linear, spacing):
    values, states = np.empty(points.shape[0], np.float64), np.empty(points.shape[0], np.int8)
    for n in prange(points.shape[0]):
        value, state, _, _, _ = _sample_one(data, points[n], linear, center, translation,
                                           origin, inverse_linear, spacing, False)
        values[n], states[n] = value, state
    return values, states


@njit(cache=True, fastmath=False)
def _gradients_serial(data, points, linear, center, translation, origin, inverse_linear, spacing):
    values, states = np.empty(points.shape[0], np.float64), np.empty(points.shape[0], np.int8)
    gradients = np.empty((points.shape[0], 3), np.float64)
    for n in range(points.shape[0]):
        value, state, gx, gy, gz = _sample_one(data, points[n], linear, center, translation,
                                             origin, inverse_linear, spacing, True)
        values[n], states[n] = value, state
        gradients[n, 0], gradients[n, 1], gradients[n, 2] = gx, gy, gz
    return values, states, gradients


@njit(cache=True, fastmath=False, parallel=True)
def _gradients_parallel(data, points, linear, center, translation, origin, inverse_linear, spacing):
    values, states = np.empty(points.shape[0], np.float64), np.empty(points.shape[0], np.int8)
    gradients = np.empty((points.shape[0], 3), np.float64)
    for n in prange(points.shape[0]):
        value, state, gx, gy, gz = _sample_one(data, points[n], linear, center, translation,
                                             origin, inverse_linear, spacing, True)
        values[n], states[n] = value, state
        gradients[n, 0], gradients[n, 1], gradients[n, 2] = gx, gy, gz
    return values, states, gradients


@njit(cache=True, fastmath=False)
def _sample_status(states, fixed_values):
    count, bad_mapped, bad_values = 0, False, False
    for n in range(states.size):
        count += states[n] == 1
        bad_mapped |= states[n] == 2
        bad_values |= states[n] == 3
        if states[n] == 1 and not math.isfinite(fixed_values[n]):
            bad_values = True
    return count, bad_mapped, bad_values


@njit(cache=True, fastmath=False, parallel=True)
def _sample_status_parallel(states, fixed_values):
    # Only integer counts and flags are combined. No FP64 sum is reordered.
    chunk = 16384
    summaries = np.zeros(((states.size+chunk-1)//chunk, 3), np.int64)
    for block in prange(summaries.shape[0]):
        count, bad_mapped, bad_values = 0, False, False
        for n in range(block*chunk, min((block+1)*chunk, states.size)):
            count += states[n] == 1
            bad_mapped |= states[n] == 2
            bad_values |= states[n] == 3
            if states[n] == 1 and not math.isfinite(fixed_values[n]):
                bad_values = True
        summaries[block, 0] = count
        summaries[block, 1] = bad_mapped
        summaries[block, 2] = bad_values
    count, bad_mapped, bad_values = 0, False, False
    for block in range(summaries.shape[0]):
        count += summaries[block, 0]
        bad_mapped |= summaries[block, 1] != 0
        bad_values |= summaries[block, 2] != 0
    return count, bad_mapped, bad_values


@njit(cache=True, fastmath=False, inline="always")
def _value_row(fbin, offsets, ordered, values, states, bins, moving_min, moving_max, joint, fixed_pdf):
    moving_width = (moving_max-moving_min)/(bins-4)
    moving_normalized_min = moving_min/moving_width-2
    valid = 0
    for position in range(offsets[fbin], offsets[fbin+1]):
        n = ordered[position]
        if states[n] != 1 or values[n] < moving_min or values[n] > moving_max:
            continue
        moving_term = values[n]/moving_width-moving_normalized_min
        mbin = min(max(int(moving_term), 2), bins-3)
        fixed_pdf[fbin] += 1
        valid += 1
        for j in range(mbin-1, mbin+3):
            joint[fbin, j] += cubic_bspline(j-moving_term)
    return valid


@njit(cache=True, fastmath=False)
def _value_histogram_serial(offsets, ordered, values, states, bins, moving_min, moving_max):
    joint, fixed_pdf = np.zeros((bins, bins), np.float64), np.zeros(bins, np.float64)
    valid = 0
    for fbin in range(bins):
        valid += _value_row(fbin, offsets, ordered, values, states, bins, moving_min, moving_max, joint, fixed_pdf)
    return joint, fixed_pdf, valid


@njit(cache=True, fastmath=False, parallel=True)
def _value_histogram_parallel(offsets, ordered, values, states, bins, moving_min, moving_max):
    joint, fixed_pdf = np.zeros((bins, bins), np.float64), np.zeros(bins, np.float64)
    counts = np.empty(bins, np.int64)
    for fbin in prange(bins):
        counts[fbin] = _value_row(fbin, offsets, ordered, values, states, bins, moving_min, moving_max, joint, fixed_pdf)
    valid = 0
    for fbin in range(bins):
        valid += counts[fbin]
    return joint, fixed_pdf, valid


@njit(cache=True, fastmath=False, inline="always")
def _zero_coefficients_safe(linear_derivatives, translation_derivatives):
    # With |coefficient| and |point-center| <= 1e100, each spatial
    # intermediate is bounded by 3e200+1e100, far below FP64 overflow.
    # This is an eligibility bound, never a threshold for treating a nonzero
    # gradient as zero. Extreme/nonfinite inputs retain the original loop.
    for parameter in range(linear_derivatives.shape[0]):
        for c in range(3):
            value = translation_derivatives[parameter, c]
            if not math.isfinite(value) or abs(value) > 1e100:
                return False
            for j in range(3):
                value = linear_derivatives[parameter, c, j]
                if not math.isfinite(value) or abs(value) > 1e100:
                    return False
    return True


@njit(cache=True, fastmath=False, inline="always")
def _zero_sample_safe(gradients, points, center, n, safe_coefficients):
    if (not safe_coefficients or gradients[n, 0] != 0.0 or
            gradients[n, 1] != 0.0 or gradients[n, 2] != 0.0):
        return False
    for j in range(3):
        coordinate = points[n, j]-center[j]
        if not math.isfinite(coordinate) or abs(coordinate) > 1e100:
            return False
    return True


@njit(cache=True, fastmath=False, inline="always")
def _derivative_row(fbin, offsets, ordered, values, states, gradients, points, center,
                    linear_derivatives, translation_derivatives, bins, moving_min, moving_max,
                    joint, fixed_pdf, pdf_derivatives):
    moving_width = (moving_max-moving_min)/(bins-4)
    moving_normalized_min = moving_min/moving_width-2
    parameter_count = linear_derivatives.shape[0]
    parameter_gradient = np.empty(parameter_count, np.float64)
    safe_coefficients = _zero_coefficients_safe(linear_derivatives, translation_derivatives)
    valid, bad_derivative = 0, False
    for position in range(offsets[fbin], offsets[fbin+1]):
        n = ordered[position]
        if states[n] != 1:
            continue
        skip_zero = _zero_sample_safe(gradients, points, center, n, safe_coefficients)
        if not skip_zero:
            # Preserve the complete sample Jacobian even for an intensity
            # outside the allowed moving range. In particular an exact-zero
            # gradient with extreme spatial terms must still expose 0*inf.
            for parameter in range(parameter_count):
                total = 0.0
                for c in range(3):
                    spatial = translation_derivatives[parameter, c]
                    for j in range(3):
                        spatial += linear_derivatives[parameter, c, j]*(points[n, j]-center[j])
                    total += gradients[n, c]*spatial
                parameter_gradient[parameter] = total
                if not math.isfinite(total):
                    bad_derivative = True
        if values[n] < moving_min or values[n] > moving_max:
            continue
        moving_term = values[n]/moving_width-moving_normalized_min
        mbin = min(max(int(moving_term), 2), bins-3)
        fixed_pdf[fbin] += 1
        valid += 1
        for j in range(mbin-1, mbin+3):
            argument = j-moving_term
            joint[fbin, j] += cubic_bspline(argument)
            if not skip_zero:
                derivative = cubic_bspline_derivative(argument)
                for p in range(parameter_count):
                    pdf_derivatives[fbin, j, p] += parameter_gradient[p]*derivative
    return valid, bad_derivative


@njit(cache=True, fastmath=False)
def _derivative_histogram_serial(offsets, ordered, values, states, gradients, points, center,
                                 linear_derivatives, translation_derivatives, bins, moving_min, moving_max):
    joint, fixed_pdf = np.zeros((bins, bins), np.float64), np.zeros(bins, np.float64)
    pdf_derivatives = np.zeros((bins, bins, linear_derivatives.shape[0]), np.float64)
    valid, bad_derivative = 0, False
    for fbin in range(bins):
        count, bad = _derivative_row(fbin, offsets, ordered, values, states, gradients, points, center,
                                     linear_derivatives, translation_derivatives, bins, moving_min, moving_max,
                                     joint, fixed_pdf, pdf_derivatives)
        valid += count
        bad_derivative |= bad
    return joint, fixed_pdf, pdf_derivatives, valid, bad_derivative


@njit(cache=True, fastmath=False, parallel=True)
def _derivative_histogram_parallel(offsets, ordered, values, states, gradients, points, center,
                                   linear_derivatives, translation_derivatives, bins, moving_min, moving_max):
    joint, fixed_pdf = np.zeros((bins, bins), np.float64), np.zeros(bins, np.float64)
    pdf_derivatives = np.zeros((bins, bins, linear_derivatives.shape[0]), np.float64)
    counts, bad_derivatives = np.empty(bins, np.int64), np.empty(bins, np.bool_)
    for fbin in prange(bins):
        count, bad = _derivative_row(fbin, offsets, ordered, values, states, gradients, points, center,
                                     linear_derivatives, translation_derivatives, bins, moving_min, moving_max,
                                     joint, fixed_pdf, pdf_derivatives)
        counts[fbin], bad_derivatives[fbin] = count, bad
    valid, bad_derivative = 0, False
    for fbin in range(bins):
        valid += counts[fbin]
        bad_derivative |= bad_derivatives[fbin]
    return joint, fixed_pdf, pdf_derivatives, valid, bad_derivative


@njit(cache=True, fastmath=False, inline="always")
def _derivative_channel_row(fbin, first_parameter, last_parameter, write_value,
                            offsets, ordered, values, states, gradients, points, center,
                            linear_derivatives, translation_derivatives, bins, moving_min,
                            moving_max, joint, fixed_pdf, pdf_derivatives):
    moving_width = (moving_max-moving_min)/(bins-4)
    moving_normalized_min = moving_min/moving_width-2
    parameter_gradient = np.empty(linear_derivatives.shape[0], np.float64)
    safe_coefficients = _zero_coefficients_safe(linear_derivatives, translation_derivatives)
    valid, bad_derivative = 0, False
    for position in range(offsets[fbin], offsets[fbin+1]):
        n = ordered[position]
        if states[n] != 1:
            continue
        skip_zero = _zero_sample_safe(gradients, points, center, n, safe_coefficients)
        if not skip_zero:
            for parameter in range(first_parameter, last_parameter):
                total = 0.0
                for c in range(3):
                    spatial = translation_derivatives[parameter, c]
                    for j in range(3):
                        spatial += linear_derivatives[parameter, c, j]*(points[n, j]-center[j])
                    total += gradients[n, c]*spatial
                parameter_gradient[parameter] = total
                if not math.isfinite(total):
                    bad_derivative = True
        if values[n] < moving_min or values[n] > moving_max:
            continue
        moving_term = values[n]/moving_width-moving_normalized_min
        mbin = min(max(int(moving_term), 2), bins-3)
        if write_value:
            fixed_pdf[fbin] += 1
            valid += 1
        for j in range(mbin-1, mbin+3):
            argument = j-moving_term
            if write_value:
                joint[fbin, j] += cubic_bspline(argument)
            if not skip_zero:
                derivative = cubic_bspline_derivative(argument)
                for p in range(first_parameter, last_parameter):
                    pdf_derivatives[fbin, j, p] += parameter_gradient[p]*derivative
    return valid, bad_derivative


@njit(cache=True, fastmath=False, parallel=True)
def _derivative_histogram_channels(offsets, ordered, values, states, gradients, points, center,
                                   linear_derivatives, translation_derivatives, bins,
                                   moving_min, moving_max):
    """Each PDF cell/parameter has one owner and its original sample order.

    A heavily occupied fixed bin can use several workers. Lane-private planes
    avoid false sharing; assembling the result only copies cells, never sums
    partial floating-point accumulators.
    """
    parameters = linear_derivatives.shape[0]
    lanes = 3 if parameters == 6 else max(1, min(4, parameters))
    width = (parameters+lanes-1)//lanes
    joint, fixed_pdf = np.zeros((bins, bins), np.float64), np.zeros(bins, np.float64)
    private = np.zeros((lanes, bins, bins, parameters), np.float64)
    counts, bad = np.zeros(lanes*bins, np.int64), np.zeros(lanes*bins, np.bool_)
    for task in prange(lanes*bins):
        index = np.int64(task)
        fbin, lane = index % bins, index//bins
        first, last = lane*width, min((lane+1)*width, parameters)
        counts[index], bad[index] = _derivative_channel_row(
            fbin, first, last, lane == 0, offsets, ordered, values, states, gradients,
            points, center, linear_derivatives, translation_derivatives, bins,
            moving_min, moving_max, joint, fixed_pdf, private[lane])
    pdf_derivatives = np.empty((bins, bins, parameters), np.float64)
    valid, bad_derivative = 0, False
    for fbin in range(bins):
        valid += counts[fbin]
        for j in range(bins):
            for p in range(parameters):
                pdf_derivatives[fbin, j, p] = private[p//width, fbin, j, p]
    for task in range(lanes*bins):
        bad_derivative |= bad[task]
    return joint, fixed_pdf, pdf_derivatives, valid, bad_derivative


@njit(cache=True, fastmath=False)
def _histogram_tasks(offsets):
    """Fixed sample partitions, independent of worker count or scheduling."""
    bins = offsets.size-1
    tasks = 0
    for fbin in range(bins):
        tasks += (offsets[fbin+1]-offsets[fbin]+_HISTOGRAM_TILE-1)//_HISTOGRAM_TILE
    starts, owners = np.empty((tasks, 2), np.int64), np.empty(tasks, np.int64)
    task = 0
    for fbin in range(bins):
        for first in range(offsets[fbin], offsets[fbin+1], _HISTOGRAM_TILE):
            starts[task, 0] = first
            starts[task, 1] = min(first+_HISTOGRAM_TILE, offsets[fbin+1])
            owners[task] = fbin
            task += 1
    return starts, owners


@njit(cache=True, fastmath=False, inline="always")
def _merge_add64(total, correction, value):
    """Neumaier correction for the short merge of signed derivative blocks."""
    updated = total+value
    if abs(total) >= abs(value):
        correction += (total-updated)+value
    else:
        correction += (value-updated)+total
    return updated, correction


@njit(cache=True, fastmath=False, parallel=True)
def _value_histogram_blocks(offsets, ordered, values, states, bins, moving_min, moving_max):
    starts, owners = _histogram_tasks(offsets)
    # Each task needs a single fixed-bin row, not a full bins-by-bins PDF.
    private = np.zeros((owners.size, 1, bins), np.float64)
    counts = np.zeros((owners.size, 1), np.float64)
    valid = np.empty(owners.size, np.int64)
    for task in prange(owners.size):
        valid[task] = _value_row(0, starts[task], ordered, values, states, bins,
                                moving_min, moving_max, private[task], counts[task])
    joint, fixed_pdf = np.zeros((bins, bins), np.float64), np.zeros(bins, np.float64)
    correction = np.zeros((bins, bins), np.float64)
    total = 0
    for task in range(owners.size):
        fbin = owners[task]
        total += valid[task]
        fixed_pdf[fbin] += counts[task, 0]
        for j in range(bins):
            joint[fbin, j], correction[fbin, j] = _merge_add64(
                joint[fbin, j], correction[fbin, j], private[task, 0, j])
    for fbin in range(bins):
        for j in range(bins):
            joint[fbin, j] += correction[fbin, j]
    return joint, fixed_pdf, total


@njit(cache=True, fastmath=False, parallel=True)
def _derivative_histogram_blocks(offsets, ordered, values, states, gradients, points, center,
                                  linear_derivatives, translation_derivatives, bins,
                                  moving_min, moving_max):
    starts, owners = _histogram_tasks(offsets)
    parameters = linear_derivatives.shape[0]
    private = np.zeros((owners.size, 1, bins), np.float64)
    counts = np.zeros((owners.size, 1), np.float64)
    derivatives = np.zeros((owners.size, 1, bins, parameters), np.float64)
    valid, bad = np.empty(owners.size, np.int64), np.empty(owners.size, np.bool_)
    for task in prange(owners.size):
        # Reuse the established one-sample formula and invalid-derivative
        # handling. Each sample's Parzen terms and full Jacobian are computed
        # once, instead of scanning a heavy row separately for each lane.
        valid[task], bad[task] = _derivative_row(
            0, starts[task], ordered, values, states, gradients, points, center,
            linear_derivatives, translation_derivatives, bins, moving_min, moving_max,
            private[task], counts[task], derivatives[task])
    joint, fixed_pdf = np.zeros((bins, bins), np.float64), np.zeros(bins, np.float64)
    pdf_derivatives = np.zeros((bins, bins, parameters), np.float64)
    joint_correction = np.zeros((bins, bins), np.float64)
    derivative_correction = np.zeros((bins, bins, parameters), np.float64)
    total, bad_derivative = 0, False
    for task in range(owners.size):
        fbin = owners[task]
        total += valid[task]
        bad_derivative |= bad[task]
        fixed_pdf[fbin] += counts[task, 0]
        for j in range(bins):
            joint[fbin, j], joint_correction[fbin, j] = _merge_add64(
                joint[fbin, j], joint_correction[fbin, j], private[task, 0, j])
            for p in range(parameters):
                pdf_derivatives[fbin, j, p], derivative_correction[fbin, j, p] = _merge_add64(
                    pdf_derivatives[fbin, j, p], derivative_correction[fbin, j, p],
                    derivatives[task, 0, j, p])
    for fbin in range(bins):
        for j in range(bins):
            joint[fbin, j] += joint_correction[fbin, j]
            for p in range(parameters):
                pdf_derivatives[fbin, j, p] += derivative_correction[fbin, j, p]
    return joint, fixed_pdf, pdf_derivatives, total, bad_derivative


def evaluate_linear_mattes(data, points, transform, origin, inverse_linear, spacing,
                           fixed_values, offsets, ordered, bins, moving_range, derivative_center=None,
                           linear_derivatives=None, translation_derivatives=None):
    """Python dispatch keeps the independent compiled kernels disk-cacheable."""
    parallel = len(points) >= _PARALLEL_SAMPLES and get_num_threads() > 1
    largest_row = int(np.max(np.diff(offsets))) if parallel else 0
    use_blocks = parallel and largest_row > _HISTOGRAM_TILE
    split_heavy_bin = parallel and len(points) >= 32768 and largest_row >= len(points)/4
    status_function = _sample_status_parallel if parallel else _sample_status
    args = (data, points, transform.matrix[:3, :3], transform.center, transform.translation,
            origin, inverse_linear, spacing)
    if linear_derivatives is None:
        values, states = (_values_parallel if parallel else _values_serial)(*args)
        geometric_count, bad_mapped, bad_values = status_function(states, fixed_values)
        if bad_mapped:
            raise ValueError("Points must be finite (..., 3) physical or index coordinates")
        if bad_values:
            raise ValueError("Invalid Mattes sample values or histogram bin count")
        histogram = (_value_histogram_blocks if use_blocks else
                     (_value_histogram_parallel if parallel else _value_histogram_serial))
        joint, fixed_pdf, valid = histogram(
            offsets, ordered, values, states, bins, *moving_range)
        pdf_derivatives = np.zeros((bins, bins, 0), np.float64)
    else:
        values, states, gradients = (_gradients_parallel if parallel else _gradients_serial)(*args)
        geometric_count, bad_mapped, bad_values = status_function(states, fixed_values)
        if bad_mapped:
            raise ValueError("Points must be finite (..., 3) physical or index coordinates")
        if bad_values:
            raise ValueError("Invalid Mattes sample values or histogram bin count")
        histogram = (_derivative_histogram_blocks if use_blocks else
                     _derivative_histogram_channels if split_heavy_bin else
                     (_derivative_histogram_parallel if parallel else _derivative_histogram_serial))
        joint, fixed_pdf, pdf_derivatives, valid, bad_derivative = histogram(
                offsets, ordered, values, states, gradients, points, derivative_center,
                linear_derivatives, translation_derivatives, bins, *moving_range)
        if bad_derivative:
            raise ValueError("Intensity derivatives must have shape [samples, parameters]")
    return _mattes_finish(joint, fixed_pdf, pdf_derivatives, valid, bins, *moving_range), geometric_count


@njit(cache=True, fastmath=False, parallel=True)
def zero_support64(data):
    """Mark cells whose full [i-1,i+2]^3 trilinear gradient support is exact zero."""
    nz, ny, nx = data.shape
    along_x = np.empty(data.shape, np.bool_)
    along_y = np.empty(data.shape, np.bool_)
    result = np.empty(data.shape, np.bool_)
    for task in prange(nz * ny):
        row = np.int64(task)
        z, y = row // ny, row % ny
        for x in range(nx):
            empty = True
            for xx in range(max(0, x - 1), min(nx, x + 3)):
                if data[z, y, xx] != 0.0:
                    empty = False
                    break
            along_x[z, y, x] = empty
    for task in prange(nz * ny):
        row = np.int64(task)
        z, y = row // ny, row % ny
        for x in range(nx):
            empty = True
            for yy in range(max(0, y - 1), min(ny, y + 3)):
                if not along_x[z, yy, x]:
                    empty = False
                    break
            along_y[z, y, x] = empty
    for task in prange(nz * ny):
        row = np.int64(task)
        z, y = row // ny, row % ny
        for x in range(nx):
            empty = True
            for zz in range(max(0, z - 1), min(nz, z + 3)):
                if not along_y[zz, y, x]:
                    empty = False
                    break
            result[z, y, x] = empty
    return result


@njit(cache=True, fastmath=False)
def _fixed_bins64_u8(fixed, bins, fixed_min, fixed_max):
    fixed_width = (fixed_max - fixed_min) / (bins - 4)
    fixed_normalized_min = fixed_min / fixed_width - 2.0
    out = np.empty(fixed.size, np.uint8)
    for n in range(fixed.size):
        out[n] = min(max(int(fixed[n] / fixed_width - fixed_normalized_min), 2), bins - 3)
    return out


@njit(cache=True, fastmath=False)
def _fixed_bins64_i32(fixed, bins, fixed_min, fixed_max):
    fixed_width = (fixed_max - fixed_min) / (bins - 4)
    fixed_normalized_min = fixed_min / fixed_width - 2.0
    out = np.empty(fixed.size, np.int32)
    for n in range(fixed.size):
        out[n] = min(max(int(fixed[n] / fixed_width - fixed_normalized_min), 2), bins - 3)
    return out


def fixed_bins64(fixed, bins, fixed_min, fixed_max):
    """Precompute per-sample fixed histogram bin indices."""
    if bins <= 255:
        return _fixed_bins64_u8(fixed, bins, fixed_min, fixed_max)
    return _fixed_bins64_i32(fixed, bins, fixed_min, fixed_max)


@njit(cache=True, fastmath=False, inline="always")
def _fast_floor64(x):
    w = int(x)
    return w - 1 if x < float(w) else w


@njit(cache=True, fastmath={"contract"}, inline="always")
def _linear_interior64(data, x, y, z):
    x0, y0, z0 = _fast_floor64(x), _fast_floor64(y), _fast_floor64(z)
    x1, y1, z1 = x0 + 1, y0 + 1, z0 + 1
    dx, dy, dz = x - x0, y - y0, z - z0
    a = data[z0, y0, x0] + (data[z0, y0, x1] - data[z0, y0, x0]) * dx
    b = data[z0, y1, x0] + (data[z0, y1, x1] - data[z0, y1, x0]) * dx
    c = data[z1, y0, x0] + (data[z1, y0, x1] - data[z1, y0, x0]) * dx
    d = data[z1, y1, x0] + (data[z1, y1, x1] - data[z1, y1, x0]) * dx
    lower, upper = a + (b - a) * dy, c + (d - c) * dy
    return lower + (upper - lower) * dz


@njit(cache=True, fastmath=False, inline="always")
def _gradient_interior64(data, ix, iy, iz, inv_sp0, inv_sp1, inv_sp2,
                         s00, s10, s20, s01, s11, s21, s02, s12, s22):
    g0 = (_linear_interior64(data, ix + s00, iy + s10, iz + s20)
          - _linear_interior64(data, ix - s00, iy - s10, iz - s20)) * inv_sp0
    g1 = (_linear_interior64(data, ix + s01, iy + s11, iz + s21)
          - _linear_interior64(data, ix - s01, iy - s11, iz - s21)) * inv_sp1
    g2 = (_linear_interior64(data, ix + s02, iy + s12, iz + s22)
          - _linear_interior64(data, ix - s02, iy - s12, iz - s22)) * inv_sp2
    return g0, g1, g2


@njit(cache=True, fastmath=False, inline="always")
def _parzen_value_add64(joint, fb, mbin, moving_term):
    f = moving_term - mbin
    if 0.0 <= f < 1.0:
        omf = 1.0 - f
        omf2 = omf * omf
        f2 = f * f
        joint[fb, mbin - 1] += (omf2 * omf) / 6.0
        joint[fb, mbin] += (4.0 - 6.0 * f2 + 3.0 * f2 * f) / 6.0
        joint[fb, mbin + 1] += (4.0 - 6.0 * omf2 + 3.0 * omf2 * omf) / 6.0
        joint[fb, mbin + 2] += (f2 * f) / 6.0
    else:
        for j in range(mbin - 1, mbin + 3):
            joint[fb, j] += cubic_bspline(j - moving_term)


@njit(cache=True, fastmath=False, inline="always")
def _parzen_deriv_add64(joint, derivative, fb, mbin, moving_term, skip_zero, P, pgrad):
    f = moving_term - mbin
    if 0.0 <= f < 1.0:
        omf = 1.0 - f
        omf2 = omf * omf
        f2 = f * f
        joint[fb, mbin - 1] += (omf2 * omf) / 6.0
        joint[fb, mbin] += (4.0 - 6.0 * f2 + 3.0 * f2 * f) / 6.0
        joint[fb, mbin + 1] += (4.0 - 6.0 * omf2 + 3.0 * omf2 * omf) / 6.0
        joint[fb, mbin + 2] += (f2 * f) / 6.0
        if not skip_zero:
            dw0 = 0.5 * omf2
            dw1 = 2.0 * f - 1.5 * f2
            dw2 = -2.0 * omf + 1.5 * omf2
            dw3 = -0.5 * f2
            for p in range(P):
                pv = pgrad[p]
                derivative[fb, mbin - 1, p] += pv * dw0
                derivative[fb, mbin, p] += pv * dw1
                derivative[fb, mbin + 1, p] += pv * dw2
                derivative[fb, mbin + 2, p] += pv * dw3
    else:
        for j in range(mbin - 1, mbin + 3):
            arg = j - moving_term
            joint[fb, j] += cubic_bspline(arg)
            if not skip_zero:
                d_w = cubic_bspline_derivative(arg)
                for p in range(P):
                    derivative[fb, j, p] += pgrad[p] * d_w


class MattesWorkspace64:
    """Reusable streaming FP64 Mattes workspace with bounded chunk count (<= 64)."""

    def __init__(self, count, bins, max_parameters=12):
        self.count = int(count)
        self.bins = int(bins)
        self.max_parameters = int(max_parameters)
        target = min(256, max(get_num_threads() * 4, 32))
        self.block = max(4096, (self.count + target - 1) // target)
        self.chunks = max(1, (self.count + self.block - 1) // self.block)
        self.partial_joint = np.empty((self.chunks, self.bins, self.bins), np.float64)
        self.partial_counts = np.empty((self.chunks, self.bins), np.int64)
        self.partial_derivative = np.empty(
            (self.chunks, self.bins, self.bins, self.max_parameters), np.float64
        )
        self.sizes = np.empty((self.chunks, 2), np.int64)
        self.flags = np.empty((self.chunks, 3), np.bool_)
        self.empty_zero = np.empty((0, 0, 0), np.bool_)


@njit(cache=True, fastmath=False)
def _jacobian_plan64(linear_derivatives, translation_derivatives):
    """Recognize exact coordinate bases for FP64 parameter Jacobians."""
    plan = np.zeros((linear_derivatives.shape[0], 3), np.int32)
    for p in range(linear_derivatives.shape[0]):
        linear_count = translation_count = 0
        columns = 0
        linear_unit = translation_unit = True
        linear_component = linear_coordinate = translation_component = 0
        for c in range(3):
            value = translation_derivatives[p, c]
            if value != 0.0:
                translation_count += 1
                translation_component = c
                if value != 1.0:
                    translation_unit = False
            for j in range(3):
                value = linear_derivatives[p, c, j]
                if value != 0.0:
                    linear_count += 1
                    linear_component = c
                    linear_coordinate = j
                    columns |= 1 << j
                    if value != 1.0:
                        linear_unit = False
        if linear_count == 1 and linear_unit and translation_count == 0:
            plan[p, 0] = 1
            plan[p, 1] = linear_component
            plan[p, 2] = linear_coordinate
        elif linear_count == 0 and translation_count == 1 and translation_unit:
            plan[p, 0] = 2
            plan[p, 1] = translation_component
        elif translation_count == 0 and columns in (1, 2, 4):
            plan[p, 0] = 3
            plan[p, 2] = 0 if columns == 1 else (1 if columns == 2 else 2)
        elif linear_count == 0:
            plan[p, 0] = 4
    return plan


@njit(cache=True, fastmath=False, inline="always")
def _zero_bin_info64(bins, moving_min, moving_max):
    if not (moving_min <= 0.0 <= moving_max):
        return False, 2, np.zeros(4, np.float64)
    width = (moving_max - moving_min) / (bins - 4)
    norm_min = moving_min / width - 2.0
    term = -norm_min
    if not math.isfinite(term):
        return False, 2, np.zeros(4, np.float64)
    mbin = min(max(int(term), 2), bins - 3)
    w = np.empty(4, np.float64)
    for slot in range(4):
        w[slot] = cubic_bspline((mbin - 1 + slot) - term)
    return True, mbin, w


@njit(cache=True, fastmath=False, inline="always")
def _gradient_fast64(data, index_x, index_y, index_z, inv_spacing, shift, nx, ny, nz, grad_out):
    for c in range(3):
        sx = shift[0, c]
        sy = shift[1, c]
        sz = shift[2, c]
        px, py, pz = index_x + sx, index_y + sy, index_z + sz
        mx, my, mz = index_x - sx, index_y - sy, index_z - sz
        if inside(mx, my, mz, nx, ny, nz) and inside(px, py, pz, nx, ny, nz):
            grad_out[c] = (linear_value(data, px, py, pz) - linear_value(data, mx, my, mz)) * inv_spacing[c]
        else:
            grad_out[c] = 0.0


@njit(cache=True, fastmath=False, inline="always")
def _gradient_shifted64(data, index_x, index_y, index_z, mapped_x, mapped_y, mapped_z,
                        half_spacing, shift, nx, ny, nz, grad_out):
    eps10 = 10.0 * np.finfo(np.float64).eps
    for c in range(3):
        sx = shift[0, c]
        sy = shift[1, c]
        sz = shift[2, c]
        px, py, pz = index_x + sx, index_y + sy, index_z + sz
        mx, my, mz = index_x - sx, index_y - sy, index_z - sz
        mc = mapped_x if c == 0 else (mapped_y if c == 1 else mapped_z)
        off = half_spacing[c]
        delta = (mc + off) - (mc - off)
        if inside(mx, my, mz, nx, ny, nz) and inside(px, py, pz, nx, ny, nz) and delta > eps10:
            grad_out[c] = (linear_value(data, px, py, pz) - linear_value(data, mx, my, mz)) / delta
        else:
            grad_out[c] = 0.0


@njit(cache=True, fastmath=False)
def _all_local_safe64(points, center, use_dense, dnx, dny, dnz, da):
    for j in range(3):
        if not math.isfinite(center[j]) or abs(center[j]) > 1e50:
            return False
    if use_dense:
        if not np.isfinite(da).all() or np.max(np.abs(da[:3, 3])) > 1e50 or np.max(np.abs(da[:3, :3])) > 1e20:
            return False
        if max(dnx, dny, dnz) > 1e10:
            return False
        return True
    n = points.shape[0]
    for i in range(n):
        for j in range(3):
            v = points[i, j] - center[j]
            if not math.isfinite(v) or abs(v) > 1e100:
                return False
    return True


@njit(cache=True, fastmath=False)
def _stream_value_chunk64(
    data, points, use_dense, use_merged_affine, dnz, dny, dnx, da, a_idx, b_idx,
    linear, center, translation, origin, inverse_linear,
    fixed_values, fixed_bins, fixed_values_finite, bins, moving_min, moving_max,
    zero_support, zero_in_range, zero_mbin, zero_weights,
    start, end, joint, counts,
):
    joint.fill(0.0)
    counts.fill(0)
    zero_counts = np.zeros(bins, np.int64)
    has_zero = zero_support.size > 0
    nz, ny, nx = data.shape
    moving_width = (moving_max - moving_min) / (bins - 4)
    moving_normalized_min = moving_min / moving_width - 2.0

    geometric = 0
    valid = 0
    bad_mapped = False
    bad_values = False

    if use_dense and use_merged_affine:
        a00, a01, a02 = a_idx[0, 0], a_idx[0, 1], a_idx[0, 2]
        a10, a11, a12 = a_idx[1, 0], a_idx[1, 1], a_idx[1, 2]
        a20, a21, a22 = a_idx[2, 0], a_idx[2, 1], a_idx[2, 2]
        b0, b1, b2 = b_idx[0], b_idx[1], b_idx[2]
        plane = dny * dnx
        n = start
        while n < end:
            z = n // plane
            rem = n - z * plane
            y = rem // dnx
            x0 = rem - y * dnx
            seg_len = min(dnx - x0, end - n)
            x1 = x0 + seg_len
            rix0 = b0 + a01 * y + a02 * z
            riy0 = b1 + a11 * y + a12 * z
            riz0 = b2 + a21 * y + a22 * z
            ix_a = rix0 + a00 * x0
            iy_a = riy0 + a10 * x0
            iz_a = riz0 + a20 * x0
            ix_b = rix0 + a00 * (x1 - 1)
            iy_b = riy0 + a10 * (x1 - 1)
            iz_b = riz0 + a20 * (x1 - 1)
            interior = (
                seg_len >= 4
                and math.isfinite(ix_a) and math.isfinite(iy_a) and math.isfinite(iz_a)
                and math.isfinite(ix_b) and math.isfinite(iy_b) and math.isfinite(iz_b)
                and 1.0 <= ix_a <= nx - 2.0 and 1.0 <= ix_b <= nx - 2.0
                and 1.0 <= iy_a <= ny - 2.0 and 1.0 <= iy_b <= ny - 2.0
                and 1.0 <= iz_a <= nz - 2.0 and 1.0 <= iz_b <= nz - 2.0
            )
            cur_n = n
            if interior:
                for bx0 in range(x0, x1, 64):
                    bx1 = min(bx0 + 64, x1)
                    cnt = bx1 - bx0
                    for k in range(cnt):
                        x = bx0 + k
                        ix = rix0 + a00 * x
                        iy = riy0 + a10 * x
                        iz = riz0 + a20 * x
                        if has_zero:
                            bx = _fast_floor64(ix)
                            by = _fast_floor64(iy)
                            bz = _fast_floor64(iz)
                            if zero_support[bz, by, bx]:
                                if not fixed_values_finite and not math.isfinite(fixed_values[cur_n + k]):
                                    bad_values = True
                                else:
                                    geometric += 1
                                    if zero_in_range:
                                        zero_counts[int(fixed_bins[cur_n + k])] += 1
                                        valid += 1
                                continue
                        pixel = _linear_interior64(data, ix, iy, iz)
                        if not math.isfinite(pixel) or (not fixed_values_finite and not math.isfinite(fixed_values[cur_n + k])):
                            bad_values = True
                        else:
                            geometric += 1
                            if moving_min <= pixel <= moving_max:
                                moving_term = pixel / moving_width - moving_normalized_min
                                mbin = min(max(int(moving_term), 2), bins - 3)
                                fb = int(fixed_bins[cur_n + k])
                                counts[fb] += 1
                                valid += 1
                                _parzen_value_add64(joint, fb, mbin, moving_term)
                    cur_n += cnt
            else:
                for x in range(x0, x1):
                    ix = rix0 + a00 * x
                    iy = riy0 + a10 * x
                    iz = riz0 + a20 * x
                    if inside(ix, iy, iz, nx, ny, nz):
                        skip = False
                        if has_zero:
                            bx = int(math.floor(ix))
                            by = int(math.floor(iy))
                            bz = int(math.floor(iz))
                            if 0 <= bx < nx - 1 and 0 <= by < ny - 1 and 0 <= bz < nz - 1 and zero_support[bz, by, bx]:
                                if not fixed_values_finite and not math.isfinite(fixed_values[cur_n]):
                                    bad_values = True
                                else:
                                    geometric += 1
                                    if zero_in_range:
                                        zero_counts[int(fixed_bins[cur_n])] += 1
                                        valid += 1
                                skip = True
                        if not skip:
                            pixel = linear_value(data, ix, iy, iz)
                            if not math.isfinite(pixel) or (not fixed_values_finite and not math.isfinite(fixed_values[cur_n])):
                                bad_values = True
                            else:
                                geometric += 1
                                if moving_min <= pixel <= moving_max:
                                    moving_term = pixel / moving_width - moving_normalized_min
                                    mbin = min(max(int(moving_term), 2), bins - 3)
                                    fb = int(fixed_bins[cur_n])
                                    counts[fb] += 1
                                    valid += 1
                                    _parzen_value_add64(joint, fb, mbin, moving_term)
                    cur_n += 1
            n += seg_len
        if has_zero and zero_in_range:
            for fb in range(bins):
                zc = zero_counts[fb]
                if zc > 0:
                    counts[fb] += zc
                    cnt_f = float(zc)
                    for slot in range(4):
                        joint[fb, zero_mbin - 1 + slot] += cnt_f * zero_weights[slot]
        return geometric, valid, bad_mapped, bad_values

    c0 = center[0]
    c1 = center[1]
    c2 = center[2]
    ct0 = c0 + translation[0]
    ct1 = c1 + translation[1]
    ct2 = c2 + translation[2]
    o0 = origin[0]
    o1 = origin[1]
    o2 = origin[2]

    for n in range(start, end):
        if use_dense:
            z = n // (dny * dnx)
            rem = n % (dny * dnx)
            y = rem // dnx
            x = rem % dnx
            pt0 = da[0, 3] + da[0, 0] * x + da[0, 1] * y + da[0, 2] * z
            pt1 = da[1, 3] + da[1, 0] * x + da[1, 1] * y + da[1, 2] * z
            pt2 = da[2, 3] + da[2, 0] * x + da[2, 1] * y + da[2, 2] * z
        else:
            pt0 = points[n, 0]
            pt1 = points[n, 1]
            pt2 = points[n, 2]
            if not (math.isfinite(pt0) and math.isfinite(pt1) and math.isfinite(pt2)):
                bad_mapped = True
                continue

        rx = pt0 - c0
        ry = pt1 - c1
        rz = pt2 - c2
        mx = ct0 + linear[0, 0] * rx + linear[0, 1] * ry + linear[0, 2] * rz
        if not math.isfinite(mx):
            bad_mapped = True
            continue
        my = ct1 + linear[1, 0] * rx + linear[1, 1] * ry + linear[1, 2] * rz
        if not math.isfinite(my):
            bad_mapped = True
            continue
        mz = ct2 + linear[2, 0] * rx + linear[2, 1] * ry + linear[2, 2] * rz
        if not math.isfinite(mz):
            bad_mapped = True
            continue

        cx = mx - o0
        cy = my - o1
        cz = mz - o2
        ix = fma64(inverse_linear[0, 2], cz, fma64(inverse_linear[0, 1], cy, fma64(inverse_linear[0, 0], cx, 0.0)))
        iy = fma64(inverse_linear[1, 2], cz, fma64(inverse_linear[1, 1], cy, fma64(inverse_linear[1, 0], cx, 0.0)))
        iz = fma64(inverse_linear[2, 2], cz, fma64(inverse_linear[2, 1], cy, fma64(inverse_linear[2, 0], cx, 0.0)))

        if not inside(ix, iy, iz, nx, ny, nz):
            continue

        if has_zero:
            bx = int(math.floor(ix))
            by = int(math.floor(iy))
            bz = int(math.floor(iz))
            if 0 <= bx < nx - 1 and 0 <= by < ny - 1 and 0 <= bz < nz - 1 and zero_support[bz, by, bx]:
                if not fixed_values_finite and not math.isfinite(fixed_values[n]):
                    bad_values = True
                    continue
                geometric += 1
                if zero_in_range:
                    zero_counts[int(fixed_bins[n])] += 1
                    valid += 1
                continue

        pixel = linear_value(data, ix, iy, iz)
        if not math.isfinite(pixel) or (not fixed_values_finite and not math.isfinite(fixed_values[n])):
            bad_values = True
            continue
        geometric += 1
        if pixel < moving_min or pixel > moving_max:
            continue
        moving_term = pixel / moving_width - moving_normalized_min
        mbin = min(max(int(moving_term), 2), bins - 3)
        fb = int(fixed_bins[n])
        counts[fb] += 1
        valid += 1
        for j in range(mbin - 1, mbin + 3):
            joint[fb, j] += cubic_bspline(j - moving_term)

    if has_zero and zero_in_range:
        for fb in range(bins):
            zc = zero_counts[fb]
            if zc > 0:
                counts[fb] += zc
                cnt_f = float(zc)
                for slot in range(4):
                    joint[fb, zero_mbin - 1 + slot] += cnt_f * zero_weights[slot]
    return geometric, valid, bad_mapped, bad_values


@njit(cache=True, fastmath=False)
def _stream_deriv_chunk64(
    data, points, use_dense, use_merged_affine, fast_delta, dnz, dny, dnx, da, a_idx, b_idx,
    linear, center, translation, origin, inverse_linear, half_spacing, inv_spacing, shift,
    fixed_values, fixed_bins, fixed_values_finite, bins, moving_min, moving_max,
    dcenter, linear_derivatives, translation_derivatives, jacobian_plan,
    safe_coefficients, all_local_safe,
    zero_support, zero_in_range, zero_mbin, zero_weights,
    start, end, joint, counts, derivative,
):
    joint.fill(0.0)
    counts.fill(0)
    derivative.fill(0.0)
    zero_counts = np.zeros(bins, np.int64)
    has_zero = zero_support.size > 0
    fast_zero = has_zero and safe_coefficients and all_local_safe
    nz, ny, nx = data.shape
    moving_width = (moving_max - moving_min) / (bins - 4)
    moving_normalized_min = moving_min / moving_width - 2.0
    P = linear_derivatives.shape[0]
    grad = np.empty(3, np.float64)
    pgrad = np.empty(P, np.float64)
    local_rel = np.empty(3, np.float64)

    geometric = 0
    valid = 0
    bad_mapped = False
    bad_values = False
    bad_derivative = False

    is_affine_plan = False
    if P == 12:
        ok = True
        for p in range(9):
            if jacobian_plan[p, 0] != 1 or jacobian_plan[p, 1] != (p // 3) or jacobian_plan[p, 2] != (p % 3):
                ok = False
                break
        if ok:
            for p in range(9, 12):
                if jacobian_plan[p, 0] != 2 or jacobian_plan[p, 1] != (p - 9):
                    ok = False
                    break
        is_affine_plan = ok
    is_rigid_unit_t = (
        P == 6
        and jacobian_plan[3, 0] == 2 and jacobian_plan[3, 1] == 0
        and jacobian_plan[4, 0] == 2 and jacobian_plan[4, 1] == 1
        and jacobian_plan[5, 0] == 2 and jacobian_plan[5, 1] == 2
    )

    if use_dense and use_merged_affine and fast_delta:
        a00, a01, a02 = a_idx[0, 0], a_idx[0, 1], a_idx[0, 2]
        a10, a11, a12 = a_idx[1, 0], a_idx[1, 1], a_idx[1, 2]
        a20, a21, a22 = a_idx[2, 0], a_idx[2, 1], a_idx[2, 2]
        b0, b1, b2 = b_idx[0], b_idx[1], b_idx[2]
        da00, da01, da02, da03 = da[0, 0], da[0, 1], da[0, 2], da[0, 3] - dcenter[0]
        da10, da11, da12, da13 = da[1, 0], da[1, 1], da[1, 2], da[1, 3] - dcenter[1]
        da20, da21, da22, da23 = da[2, 0], da[2, 1], da[2, 2], da[2, 3] - dcenter[2]
        s00, s10, s20 = shift[0, 0], shift[1, 0], shift[2, 0]
        s01, s11, s21 = shift[0, 1], shift[1, 1], shift[2, 1]
        s02, s12, s22 = shift[0, 2], shift[1, 2], shift[2, 2]
        inv_sp0, inv_sp1, inv_sp2 = inv_spacing[0], inv_spacing[1], inv_spacing[2]
        shift_finite = (
            math.isfinite(s00) and math.isfinite(s10) and math.isfinite(s20)
            and math.isfinite(s01) and math.isfinite(s11) and math.isfinite(s21)
            and math.isfinite(s02) and math.isfinite(s12) and math.isfinite(s22)
        )
        mx = float(nx)
        my = float(ny)
        mz = float(nz)
        if shift_finite:
            mx = max(abs(s00), max(abs(s01), abs(s02))) + 2.0
            my = max(abs(s10), max(abs(s11), abs(s12))) + 2.0
            mz = max(abs(s20), max(abs(s21), abs(s22))) + 2.0
        plane = dny * dnx
        n = start
        while n < end:
            z = n // plane
            rem = n - z * plane
            y = rem // dnx
            x0 = rem - y * dnx
            seg_len = min(dnx - x0, end - n)
            x1 = x0 + seg_len
            rix0 = b0 + a01 * y + a02 * z
            riy0 = b1 + a11 * y + a12 * z
            riz0 = b2 + a21 * y + a22 * z
            rlr0 = da03 + da01 * y + da02 * z
            rlr1 = da13 + da11 * y + da12 * z
            rlr2 = da23 + da21 * y + da22 * z
            ix_a = rix0 + a00 * x0
            iy_a = riy0 + a10 * x0
            iz_a = riz0 + a20 * x0
            ix_b = rix0 + a00 * (x1 - 1)
            iy_b = riy0 + a10 * (x1 - 1)
            iz_b = riz0 + a20 * (x1 - 1)
            lr0_a = rlr0 + da00 * x0; lr1_a = rlr1 + da10 * x0; lr2_a = rlr2 + da20 * x0
            lr0_b = rlr0 + da00 * (x1 - 1); lr1_b = rlr1 + da10 * (x1 - 1); lr2_b = rlr2 + da20 * (x1 - 1)
            row_bounded_local = (
                safe_coefficients
                and math.isfinite(lr0_a) and abs(lr0_a) <= 1e100
                and math.isfinite(lr1_a) and abs(lr1_a) <= 1e100
                and math.isfinite(lr2_a) and abs(lr2_a) <= 1e100
                and math.isfinite(lr0_b) and abs(lr0_b) <= 1e100
                and math.isfinite(lr1_b) and abs(lr1_b) <= 1e100
                and math.isfinite(lr2_b) and abs(lr2_b) <= 1e100
            )
            interior = (
                seg_len >= 4
                and shift_finite
                and (not has_zero or fast_zero)
                and math.isfinite(ix_a) and math.isfinite(iy_a) and math.isfinite(iz_a)
                and math.isfinite(ix_b) and math.isfinite(iy_b) and math.isfinite(iz_b)
                and mx <= ix_a <= nx - 1.0 - mx and mx <= ix_b <= nx - 1.0 - mx
                and my <= iy_a <= ny - 1.0 - my and my <= iy_b <= ny - 1.0 - my
                and mz <= iz_a <= nz - 1.0 - mz and mz <= iz_b <= nz - 1.0 - mz
            )
            cur_n = n
            if interior:
                for x in range(x0, x1):
                    ix = rix0 + a00 * x
                    iy = riy0 + a10 * x
                    iz = riz0 + a20 * x
                    if fast_zero:
                        bx = int(math.floor(ix))
                        by = int(math.floor(iy))
                        bz = int(math.floor(iz))
                        if zero_support[bz, by, bx]:
                            if not fixed_values_finite and not math.isfinite(fixed_values[cur_n]):
                                bad_values = True
                            else:
                                geometric += 1
                                if zero_in_range:
                                    zero_counts[int(fixed_bins[cur_n])] += 1
                                    valid += 1
                            cur_n += 1
                            continue
                    pixel = _linear_interior64(data, ix, iy, iz)
                    if not math.isfinite(pixel) or (not fixed_values_finite and not math.isfinite(fixed_values[cur_n])):
                        bad_values = True
                        cur_n += 1
                        continue
                    geometric += 1
                    g0, g1, g2 = _gradient_interior64(
                        data, ix, iy, iz, inv_sp0, inv_sp1, inv_sp2,
                        s00, s10, s20, s01, s11, s21, s02, s12, s22,
                    )
                    lr0 = rlr0 + da00 * x; lr1 = rlr1 + da10 * x; lr2 = rlr2 + da20 * x
                    bounded_local = row_bounded_local or (
                        math.isfinite(lr0) and abs(lr0) <= 1e100
                        and math.isfinite(lr1) and abs(lr1) <= 1e100
                        and math.isfinite(lr2) and abs(lr2) <= 1e100
                    )
                    skip_zero = safe_coefficients and bounded_local and g0 == 0.0 and g1 == 0.0 and g2 == 0.0
                    if not skip_zero:
                        planned = (
                            safe_coefficients and bounded_local
                            and math.isfinite(g0) and math.isfinite(g1) and math.isfinite(g2)
                        )
                        if planned and is_affine_plan:
                            pgrad[0] = g0 * lr0; pgrad[1] = g0 * lr1; pgrad[2] = g0 * lr2
                            pgrad[3] = g1 * lr0; pgrad[4] = g1 * lr1; pgrad[5] = g1 * lr2
                            pgrad[6] = g2 * lr0; pgrad[7] = g2 * lr1; pgrad[8] = g2 * lr2
                            pgrad[9] = g0;       pgrad[10] = g1;      pgrad[11] = g2
                            if not (abs(g0) < 1e150 and abs(g1) < 1e150 and abs(g2) < 1e150):
                                for p in range(12):
                                    if not math.isfinite(pgrad[p]):
                                        bad_derivative = True
                        elif planned and is_rigid_unit_t:
                            grad[0] = g0; grad[1] = g1; grad[2] = g2
                            for p in range(3):
                                total = 0.0
                                for c in range(3):
                                    sp = (translation_derivatives[p, c]
                                          + linear_derivatives[p, c, 0] * lr0
                                          + linear_derivatives[p, c, 1] * lr1
                                          + linear_derivatives[p, c, 2] * lr2)
                                    total += grad[c] * sp
                                pgrad[p] = total
                                if not math.isfinite(total):
                                    bad_derivative = True
                            pgrad[3] = g0; pgrad[4] = g1; pgrad[5] = g2
                        else:
                            grad[0] = g0; grad[1] = g1; grad[2] = g2
                            local_rel[0] = lr0; local_rel[1] = lr1; local_rel[2] = lr2
                            for p in range(P):
                                kind = jacobian_plan[p, 0]
                                if planned and kind == 1:
                                    total = grad[jacobian_plan[p, 1]] * local_rel[jacobian_plan[p, 2]]
                                elif planned and kind == 2:
                                    total = grad[jacobian_plan[p, 1]]
                                elif planned and kind == 3:
                                    col = jacobian_plan[p, 2]
                                    coord = local_rel[col]
                                    total = 0.0
                                    for c in range(3):
                                        total += grad[c] * (linear_derivatives[p, c, col] * coord)
                                elif planned and kind == 4:
                                    total = 0.0
                                    for c in range(3):
                                        total += grad[c] * translation_derivatives[p, c]
                                else:
                                    total = 0.0
                                    for c in range(3):
                                        sp = translation_derivatives[p, c]
                                        for j in range(3):
                                            sp += linear_derivatives[p, c, j] * local_rel[j]
                                        total += grad[c] * sp
                                pgrad[p] = total
                                if not math.isfinite(total):
                                    bad_derivative = True
                    if moving_min <= pixel <= moving_max:
                        moving_term = pixel / moving_width - moving_normalized_min
                        mbin = min(max(int(moving_term), 2), bins - 3)
                        fb = int(fixed_bins[cur_n])
                        counts[fb] += 1
                        valid += 1
                        _parzen_deriv_add64(joint, derivative, fb, mbin, moving_term, skip_zero, P, pgrad)
                    cur_n += 1
            else:
                for x in range(x0, x1):
                    ix = rix0 + a00 * x
                    iy = riy0 + a10 * x
                    iz = riz0 + a20 * x
                    if inside(ix, iy, iz, nx, ny, nz):
                        skip = False
                        if fast_zero:
                            bx = int(math.floor(ix))
                            by = int(math.floor(iy))
                            bz = int(math.floor(iz))
                            if 0 <= bx < nx - 1 and 0 <= by < ny - 1 and 0 <= bz < nz - 1 and zero_support[bz, by, bx]:
                                if not fixed_values_finite and not math.isfinite(fixed_values[cur_n]):
                                    bad_values = True
                                else:
                                    geometric += 1
                                    if zero_in_range:
                                        zero_counts[int(fixed_bins[cur_n])] += 1
                                        valid += 1
                                skip = True
                        if not skip:
                            pixel = linear_value(data, ix, iy, iz)
                            if not math.isfinite(pixel) or (not fixed_values_finite and not math.isfinite(fixed_values[cur_n])):
                                bad_values = True
                            else:
                                geometric += 1
                                known_zero = False
                                if has_zero:
                                    bx = min(max(int(math.floor(ix)), 0), nx - 1)
                                    by = min(max(int(math.floor(iy)), 0), ny - 1)
                                    bz = min(max(int(math.floor(iz)), 0), nz - 1)
                                    known_zero = zero_support[bz, by, bx]
                                if known_zero:
                                    grad[0] = 0.0; grad[1] = 0.0; grad[2] = 0.0
                                else:
                                    _gradient_fast64(data, ix, iy, iz, inv_spacing, shift, nx, ny, nz, grad)
                                lr0 = rlr0 + da00 * x; lr1 = rlr1 + da10 * x; lr2 = rlr2 + da20 * x
                                local_rel[0] = lr0; local_rel[1] = lr1; local_rel[2] = lr2
                                bounded_local = (
                                    math.isfinite(lr0) and abs(lr0) <= 1e100
                                    and math.isfinite(lr1) and abs(lr1) <= 1e100
                                    and math.isfinite(lr2) and abs(lr2) <= 1e100
                                )
                                skip_zero = safe_coefficients and bounded_local and grad[0] == 0.0 and grad[1] == 0.0 and grad[2] == 0.0
                                if not skip_zero:
                                    planned = (
                                        safe_coefficients and bounded_local
                                        and math.isfinite(grad[0]) and math.isfinite(grad[1]) and math.isfinite(grad[2])
                                    )
                                    for p in range(P):
                                        kind = jacobian_plan[p, 0]
                                        if planned and kind == 1:
                                            total = grad[jacobian_plan[p, 1]] * local_rel[jacobian_plan[p, 2]]
                                        elif planned and kind == 2:
                                            total = grad[jacobian_plan[p, 1]]
                                        elif planned and kind == 3:
                                            col = jacobian_plan[p, 2]
                                            coord = local_rel[col]
                                            total = 0.0
                                            for c in range(3):
                                                total += grad[c] * (linear_derivatives[p, c, col] * coord)
                                        elif planned and kind == 4:
                                            total = 0.0
                                            for c in range(3):
                                                total += grad[c] * translation_derivatives[p, c]
                                        else:
                                            total = 0.0
                                            for c in range(3):
                                                sp = translation_derivatives[p, c]
                                                for j in range(3):
                                                    sp += linear_derivatives[p, c, j] * local_rel[j]
                                                total += grad[c] * sp
                                        pgrad[p] = total
                                        if not math.isfinite(total):
                                            bad_derivative = True
                                if moving_min <= pixel <= moving_max:
                                    moving_term = pixel / moving_width - moving_normalized_min
                                    mbin = min(max(int(moving_term), 2), bins - 3)
                                    fb = int(fixed_bins[cur_n])
                                    counts[fb] += 1
                                    valid += 1
                                    _parzen_deriv_add64(joint, derivative, fb, mbin, moving_term, skip_zero, P, pgrad)
                    cur_n += 1
            n += seg_len
        if fast_zero and zero_in_range:
            for fb in range(bins):
                zc = zero_counts[fb]
                if zc > 0:
                    counts[fb] += zc
                    cnt_f = float(zc)
                    for slot in range(4):
                        joint[fb, zero_mbin - 1 + slot] += cnt_f * zero_weights[slot]
        return geometric, valid, bad_mapped, bad_values, bad_derivative

    c0 = center[0]
    c1 = center[1]
    c2 = center[2]
    ct0 = c0 + translation[0]
    ct1 = c1 + translation[1]
    ct2 = c2 + translation[2]
    o0 = origin[0]
    o1 = origin[1]
    o2 = origin[2]
    dc0 = dcenter[0]
    dc1 = dcenter[1]
    dc2 = dcenter[2]

    for n in range(start, end):
        if use_dense:
            z = n // (dny * dnx)
            rem = n % (dny * dnx)
            y = rem // dnx
            x = rem % dnx
            pt0 = da[0, 3] + da[0, 0] * x + da[0, 1] * y + da[0, 2] * z
            pt1 = da[1, 3] + da[1, 0] * x + da[1, 1] * y + da[1, 2] * z
            pt2 = da[2, 3] + da[2, 0] * x + da[2, 1] * y + da[2, 2] * z
        else:
            pt0 = points[n, 0]
            pt1 = points[n, 1]
            pt2 = points[n, 2]
            if not (math.isfinite(pt0) and math.isfinite(pt1) and math.isfinite(pt2)):
                bad_mapped = True
                continue

        rx = pt0 - c0
        ry = pt1 - c1
        rz = pt2 - c2
        mx = ct0 + linear[0, 0] * rx + linear[0, 1] * ry + linear[0, 2] * rz
        if not math.isfinite(mx):
            bad_mapped = True
            continue
        my = ct1 + linear[1, 0] * rx + linear[1, 1] * ry + linear[1, 2] * rz
        if not math.isfinite(my):
            bad_mapped = True
            continue
        mz = ct2 + linear[2, 0] * rx + linear[2, 1] * ry + linear[2, 2] * rz
        if not math.isfinite(mz):
            bad_mapped = True
            continue

        cx = mx - o0
        cy = my - o1
        cz = mz - o2
        ix = fma64(inverse_linear[0, 2], cz, fma64(inverse_linear[0, 1], cy, fma64(inverse_linear[0, 0], cx, 0.0)))
        iy = fma64(inverse_linear[1, 2], cz, fma64(inverse_linear[1, 1], cy, fma64(inverse_linear[1, 0], cx, 0.0)))
        iz = fma64(inverse_linear[2, 2], cz, fma64(inverse_linear[2, 1], cy, fma64(inverse_linear[2, 0], cx, 0.0)))

        if not inside(ix, iy, iz, nx, ny, nz):
            continue

        if fast_zero:
            bx = int(math.floor(ix))
            by = int(math.floor(iy))
            bz = int(math.floor(iz))
            if 0 <= bx < nx - 1 and 0 <= by < ny - 1 and 0 <= bz < nz - 1 and zero_support[bz, by, bx]:
                if not fixed_values_finite and not math.isfinite(fixed_values[n]):
                    bad_values = True
                    continue
                geometric += 1
                if zero_in_range:
                    zero_counts[int(fixed_bins[n])] += 1
                    valid += 1
                continue

        pixel = linear_value(data, ix, iy, iz)
        if not math.isfinite(pixel) or (not fixed_values_finite and not math.isfinite(fixed_values[n])):
            bad_values = True
            continue
        geometric += 1

        known_zero = False
        if has_zero:
            bx = min(max(int(math.floor(ix)), 0), nx - 1)
            by = min(max(int(math.floor(iy)), 0), ny - 1)
            bz = min(max(int(math.floor(iz)), 0), nz - 1)
            known_zero = zero_support[bz, by, bx]
        if known_zero:
            grad[0] = 0.0
            grad[1] = 0.0
            grad[2] = 0.0
        else:
            _gradient_shifted64(data, ix, iy, iz, mx, my, mz, half_spacing, shift, nx, ny, nz, grad)

        local_rel[0] = pt0 - dc0
        local_rel[1] = pt1 - dc1
        local_rel[2] = pt2 - dc2
        bounded_local = (
            math.isfinite(local_rel[0]) and abs(local_rel[0]) <= 1e100
            and math.isfinite(local_rel[1]) and abs(local_rel[1]) <= 1e100
            and math.isfinite(local_rel[2]) and abs(local_rel[2]) <= 1e100
        )
        skip_zero = safe_coefficients and bounded_local and grad[0] == 0.0 and grad[1] == 0.0 and grad[2] == 0.0
        if not skip_zero:
            planned = (
                safe_coefficients and bounded_local
                and math.isfinite(grad[0]) and math.isfinite(grad[1]) and math.isfinite(grad[2])
            )
            for p in range(P):
                kind = jacobian_plan[p, 0]
                if planned and kind == 1:
                    total = grad[jacobian_plan[p, 1]] * local_rel[jacobian_plan[p, 2]]
                elif planned and kind == 2:
                    total = grad[jacobian_plan[p, 1]]
                elif planned and kind == 3:
                    col = jacobian_plan[p, 2]
                    coord = local_rel[col]
                    total = 0.0
                    for c in range(3):
                        total += grad[c] * (linear_derivatives[p, c, col] * coord)
                elif planned and kind == 4:
                    total = 0.0
                    for c in range(3):
                        total += grad[c] * translation_derivatives[p, c]
                else:
                    total = 0.0
                    for c in range(3):
                        sp = translation_derivatives[p, c]
                        for j in range(3):
                            sp += linear_derivatives[p, c, j] * local_rel[j]
                        total += grad[c] * sp
                pgrad[p] = total
                if not math.isfinite(total):
                    bad_derivative = True

        if pixel < moving_min or pixel > moving_max:
            continue
        moving_term = pixel / moving_width - moving_normalized_min
        mbin = min(max(int(moving_term), 2), bins - 3)
        fb = int(fixed_bins[n])
        counts[fb] += 1
        valid += 1
        for j in range(mbin - 1, mbin + 3):
            arg = j - moving_term
            joint[fb, j] += cubic_bspline(arg)
            if not skip_zero:
                d_w = cubic_bspline_derivative(arg)
                for p in range(P):
                    derivative[fb, j, p] += pgrad[p] * d_w

    if fast_zero and zero_in_range:
        for fb in range(bins):
            zc = zero_counts[fb]
            if zc > 0:
                counts[fb] += zc
                cnt_f = float(zc)
                for slot in range(4):
                    joint[fb, zero_mbin - 1 + slot] += cnt_f * zero_weights[slot]
    return geometric, valid, bad_mapped, bad_values, bad_derivative


@njit(cache=True, fastmath=False, parallel=True)
def _stream_mattes64_kernel(
    data, points, use_dense, use_merged_affine, fast_delta, dnz, dny, dnx, da, a_idx, b_idx,
    linear, center, translation, origin, inverse_linear, half_spacing, inv_spacing, shift,
    fixed_values, fixed_bins, fixed_values_finite, bins, moving_min, moving_max,
    is_deriv, dcenter, linear_derivatives, translation_derivatives,
    zero_support, parallel, block, chunks,
    partial_joint, partial_counts, partial_derivative, sizes, flags,
):
    zero_in_range, zero_mbin, zero_weights = _zero_bin_info64(bins, moving_min, moving_max)
    count = fixed_values.size
    if is_deriv:
        safe_coeff = _zero_coefficients_safe(linear_derivatives, translation_derivatives)
        all_safe = _all_local_safe64(points, dcenter, use_dense, dnx, dny, dnz, da)
        jplan = _jacobian_plan64(linear_derivatives, translation_derivatives)
        P = linear_derivatives.shape[0]
        if parallel:
            for task in prange(chunks):
                ch = np.int64(task)
                s, e = ch * block, min((ch + 1) * block, count)
                g, v, bm, bv, bd = _stream_deriv_chunk64(
                    data, points, use_dense, use_merged_affine, fast_delta, dnz, dny, dnx, da, a_idx, b_idx,
                    linear, center, translation, origin, inverse_linear, half_spacing, inv_spacing, shift,
                    fixed_values, fixed_bins, fixed_values_finite, bins, moving_min, moving_max,
                    dcenter, linear_derivatives, translation_derivatives, jplan,
                    safe_coeff, all_safe, zero_support, zero_in_range, zero_mbin, zero_weights,
                    s, e, partial_joint[ch], partial_counts[ch], partial_derivative[ch, :, :, :P],
                )
                sizes[ch, 0] = g
                sizes[ch, 1] = v
                flags[ch, 0] = bm
                flags[ch, 1] = bv
                flags[ch, 2] = bd
        else:
            for ch in range(chunks):
                s, e = ch * block, min((ch + 1) * block, count)
                g, v, bm, bv, bd = _stream_deriv_chunk64(
                    data, points, use_dense, use_merged_affine, fast_delta, dnz, dny, dnx, da, a_idx, b_idx,
                    linear, center, translation, origin, inverse_linear, half_spacing, inv_spacing, shift,
                    fixed_values, fixed_bins, fixed_values_finite, bins, moving_min, moving_max,
                    dcenter, linear_derivatives, translation_derivatives, jplan,
                    safe_coeff, all_safe, zero_support, zero_in_range, zero_mbin, zero_weights,
                    s, e, partial_joint[ch], partial_counts[ch], partial_derivative[ch, :, :, :P],
                )
                sizes[ch, 0] = g
                sizes[ch, 1] = v
                flags[ch, 0] = bm
                flags[ch, 1] = bv
                flags[ch, 2] = bd
    else:
        P = 0
        if parallel:
            for task in prange(chunks):
                ch = np.int64(task)
                s, e = ch * block, min((ch + 1) * block, count)
                g, v, bm, bv = _stream_value_chunk64(
                    data, points, use_dense, use_merged_affine, dnz, dny, dnx, da, a_idx, b_idx,
                    linear, center, translation, origin, inverse_linear,
                    fixed_values, fixed_bins, fixed_values_finite, bins, moving_min, moving_max,
                    zero_support, zero_in_range, zero_mbin, zero_weights,
                    s, e, partial_joint[ch], partial_counts[ch],
                )
                sizes[ch, 0] = g
                sizes[ch, 1] = v
                flags[ch, 0] = bm
                flags[ch, 1] = bv
                flags[ch, 2] = False
        else:
            for ch in range(chunks):
                s, e = ch * block, min((ch + 1) * block, count)
                g, v, bm, bv = _stream_value_chunk64(
                    data, points, use_dense, use_merged_affine, dnz, dny, dnx, da, a_idx, b_idx,
                    linear, center, translation, origin, inverse_linear,
                    fixed_values, fixed_bins, fixed_values_finite, bins, moving_min, moving_max,
                    zero_support, zero_in_range, zero_mbin, zero_weights,
                    s, e, partial_joint[ch], partial_counts[ch],
                )
                sizes[ch, 0] = g
                sizes[ch, 1] = v
                flags[ch, 0] = bm
                flags[ch, 1] = bv
                flags[ch, 2] = False

    geometric = 0
    valid = 0
    bad_mapped = False
    bad_values = False
    bad_derivative = False
    for ch in range(chunks):
        geometric += sizes[ch, 0]
        valid += sizes[ch, 1]
        bad_mapped |= flags[ch, 0]
        bad_values |= flags[ch, 1]
        bad_derivative |= flags[ch, 2]

    joint = np.zeros((bins, bins), np.float64)
    fixed_pdf = np.zeros(bins, np.float64)
    pdf_derivatives = np.zeros((bins, bins, P), np.float64)
    if parallel:
        for task in prange(bins):
            fb = np.int64(task)
            c = 0
            jc = np.zeros(bins, np.float64)
            for ch in range(chunks):
                c += partial_counts[ch, fb]
                for j in range(bins):
                    joint[fb, j], jc[j] = _merge_add64(joint[fb, j], jc[j], partial_joint[ch, fb, j])
            fixed_pdf[fb] = float(c)
            for j in range(bins):
                joint[fb, j] += jc[j]
            if is_deriv:
                dc = np.zeros((bins, P), np.float64)
                for ch in range(chunks):
                    for j in range(bins):
                        for p in range(P):
                            pdf_derivatives[fb, j, p], dc[j, p] = _merge_add64(
                                pdf_derivatives[fb, j, p], dc[j, p], partial_derivative[ch, fb, j, p]
                            )
                for j in range(bins):
                    for p in range(P):
                        pdf_derivatives[fb, j, p] += dc[j, p]
    else:
        for fb in range(bins):
            c = 0
            jc = np.zeros(bins, np.float64)
            for ch in range(chunks):
                c += partial_counts[ch, fb]
                for j in range(bins):
                    joint[fb, j], jc[j] = _merge_add64(joint[fb, j], jc[j], partial_joint[ch, fb, j])
            fixed_pdf[fb] = float(c)
            for j in range(bins):
                joint[fb, j] += jc[j]
            if is_deriv:
                dc = np.zeros((bins, P), np.float64)
                for ch in range(chunks):
                    for j in range(bins):
                        for p in range(P):
                            pdf_derivatives[fb, j, p], dc[j, p] = _merge_add64(
                                pdf_derivatives[fb, j, p], dc[j, p], partial_derivative[ch, fb, j, p]
                            )
                for j in range(bins):
                    for p in range(P):
                        pdf_derivatives[fb, j, p] += dc[j, p]
    return joint, fixed_pdf, pdf_derivatives, valid, geometric, bad_mapped, bad_values, bad_derivative


_EMPTY_DENSE_AFFINE = np.eye(4, dtype=np.float64)
_EMPTY_CENTER = np.zeros(3, dtype=np.float64)
_EMPTY_DERIV_LIN = np.zeros((1, 3, 3), dtype=np.float64)
_EMPTY_DERIV_TR = np.zeros((1, 3), dtype=np.float64)


_EMPTY_A_IDX = np.eye(3, dtype=np.float64)
_EMPTY_B_IDX = np.zeros(3, dtype=np.float64)


def stream_evaluate_linear_mattes64(
    data, points, transform, origin, inverse_linear, spacing,
    fixed_values, fixed_bins, bins, moving_range,
    *,
    dense_shape=None, dense_affine=None, zero_support=None, workspace=None,
    fixed_values_finite=False,
    derivative_center=None, linear_derivatives=None, translation_derivatives=None,
):
    """Single-pass streaming FP64 Mattes evaluation without volume-sized intermediates."""
    parallel = len(fixed_values) >= _PARALLEL_SAMPLES and get_num_threads() > 1
    is_deriv = linear_derivatives is not None
    parameters = linear_derivatives.shape[0] if is_deriv else 0
    if workspace is None or workspace.count != len(fixed_values) or workspace.bins != bins or workspace.max_parameters < parameters:
        workspace = MattesWorkspace64(len(fixed_values), bins, max(12, parameters))
    use_dense = dense_shape is not None and dense_affine is not None
    dnz, dny, dnx = (int(dense_shape[0]), int(dense_shape[1]), int(dense_shape[2])) if use_dense else (1, 1, 1)
    da = np.ascontiguousarray(dense_affine, dtype=np.float64) if use_dense else _EMPTY_DENSE_AFFINE
    lin_m = transform.matrix[:3, :3]
    tr_v = transform.translation
    ctr_v = transform.center
    use_merged_affine = False
    fast_delta = False
    a_idx = _EMPTY_A_IDX
    b_idx = _EMPTY_B_IDX
    if use_dense:
        m_map = lin_m @ da[:3, :3]
        t_map = lin_m @ (da[:3, 3] - ctr_v) + ctr_v + tr_v
        cand_a = np.ascontiguousarray(inverse_linear @ m_map, dtype=np.float64)
        cand_b = np.ascontiguousarray(inverse_linear @ (t_map - origin), dtype=np.float64)
        if np.isfinite(cand_a).all() and np.isfinite(cand_b).all():
            use_merged_affine = True
            a_idx = cand_a
            b_idx = cand_b
            max_mapped = (
                float(np.max(np.abs(t_map)))
                + float(np.sum(np.abs(m_map) * np.array([dnx, dny, dnz], dtype=np.float64)))
            )
            if max_mapped < 1e9 and np.all(spacing > 1e-6):
                fast_delta = True
    half_spacing = np.ascontiguousarray(0.5 * spacing, dtype=np.float64)
    inv_spacing = np.ascontiguousarray(1.0 / np.asarray(spacing, dtype=np.float64), dtype=np.float64)
    shift = np.ascontiguousarray(inverse_linear @ np.diag(half_spacing), dtype=np.float64)
    zs = workspace.empty_zero if zero_support is None else zero_support
    dc = np.ascontiguousarray(derivative_center, dtype=np.float64) if is_deriv else _EMPTY_CENTER
    dl = np.ascontiguousarray(linear_derivatives, dtype=np.float64) if is_deriv else _EMPTY_DERIV_LIN
    dt = np.ascontiguousarray(translation_derivatives, dtype=np.float64) if is_deriv else _EMPTY_DERIV_TR

    joint, fixed_pdf, pdf_derivatives, valid, geometric, bad_mapped, bad_values, bad_derivative = _stream_mattes64_kernel(
        data, points, use_dense, use_merged_affine, fast_delta, dnz, dny, dnx, da, a_idx, b_idx,
        lin_m, ctr_v, tr_v,
        origin, inverse_linear, half_spacing, inv_spacing, shift,
        fixed_values, fixed_bins, bool(fixed_values_finite), int(bins), float(moving_range[0]), float(moving_range[1]),
        is_deriv, dc, dl, dt,
        zs, parallel, workspace.block, workspace.chunks,
        workspace.partial_joint, workspace.partial_counts, workspace.partial_derivative,
        workspace.sizes, workspace.flags,
    )
    if bad_mapped:
        raise ValueError("Points must be finite (..., 3) physical or index coordinates")
    if bad_values:
        raise ValueError("Invalid Mattes sample values or histogram bin count")
    if bad_derivative:
        raise ValueError("Intensity derivatives must have shape [samples, parameters]")
    return _mattes_finish(joint, fixed_pdf, pdf_derivatives, valid, int(bins), *moving_range), geometric
