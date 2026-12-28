from fast_ants.core.results import InversionResult
"""Physical-mm field composition, ITK-style inversion and geometric QA."""

from dataclasses import dataclass
import numpy as np

from fast_ants.backends.cpu.fp64.field_kernels import compose_arrays
from fast_ants.backends.cpu.fp64.field_kernels import multiply_field
from fast_ants.backends.cpu.fp64.field_kernels import scaled_residual_norms
from fast_ants.backends.cpu.fp64.field_kernels import inverse_step
from fast_ants.backends.cpu.fp64.field_kernels import jacobian_determinants
from fast_ants.backends.cpu.fp64.field_kernels import _inversion_residual
from fast_ants.backends.cpu.fp64.field_kernels import _inversion_update
from fast_ants.backends.cpu.fp64.field_kernels import _inversion_residual_into
from fast_ants.backends.cpu.fp64.field_kernels import _inversion_update_into
from fast_ants.backends.cpu.fp64.field_kernels import _inversion_update_nonorm_into
from fast_ants.backends.cpu.fp64.field_kernels import compose_arrays_into
from fast_ants.backends.cpu.fp64.field_kernels import scaled_compose_arrays_into
from fast_ants.backends.cpu.fp64.field_kernels import scaled_compose_arrays_into_packed
from fast_ants.backends.cpu.fp64.field_kernels import multiply_field_inplace
from fast_ants.backends.cpu.fp64.field_kernels import pack_field_into
from fast_ants.backends.cpu.fp64.local_fields import inversion_residual_into as _local_inversion_residual_into
from fast_ants.backends.cpu.fp64.local_fields import (
    fused_inplace_update_res_packed64_into,
    fused_soa_update_res_packed64_into,
    fused_zero_update_res_packed64_into,
    residual_packed64_from_soa_to_res_into,
    residual_packed64_into,
    update_from_packed64_to_soa,
    zero_res_stats_packed64_into,
)
from numba import get_num_threads
from fast_ants.backends.cpu.common.reductions import maximum_norm
from fast_ants.core.fields import DisplacementField


def zero_field(grid):
    return DisplacementField(np.zeros((3, *grid.shape_zyx), dtype=np.float64), grid)


def compose_fields(outer, inner, *, return_valid=False, arithmetic="itk", _output=None, _valid=None):
    """Return T_outer o T_inner on inner.grid: inner(x)+outer(x+inner(x)).

    Outer samples outside its support are zero; the optional mask identifies
    those samples. Default FP64 arithmetic preserves ITK's world-coordinate
    additions/subtraction. ``local`` avoids cancellation for precision audits.
    """
    if arithmetic not in ("itk", "local"):
        raise ValueError("Composition arithmetic must be itk or local")
    if _output is None:
        values, valid = compose_arrays(np.asarray(outer.data, dtype=np.float64),
                                      np.asarray(inner.data, dtype=np.float64),
                                      inner.grid.index_to_lps[:3, :3], inner.grid.origin, outer.grid.origin,
                                      np.ascontiguousarray(outer.grid.lps_to_index[:3, :3]), arithmetic=="itk")
    else:
        values, valid = compose_arrays_into(np.asarray(outer.data, dtype=np.float64),
                                      np.asarray(inner.data, dtype=np.float64),
                                      inner.grid.index_to_lps[:3, :3], inner.grid.origin, outer.grid.origin,
                                      np.ascontiguousarray(outer.grid.lps_to_index[:3, :3]), arithmetic=="itk",_output,_valid,inner.data.size>=49152 and get_num_threads()>1)
    field = DisplacementField(values, inner.grid)
    return (field, valid) if return_valid else field


def scaled_compose_fields(outer, outer_scale, inner, *, arithmetic="itk", _output=None, _valid=None, _packed_output=None):
    """Compose ``(outer_scale * outer) o inner`` without scaling outer into DRAM."""
    if arithmetic not in ("itk", "local"):
        raise ValueError("Composition arithmetic must be itk or local")
    output = np.empty(inner.data.shape, dtype=np.float64) if _output is None else _output
    use_parallel = inner.data.size >= 49152 and get_num_threads() > 1
    if _packed_output is not None:
        values = scaled_compose_arrays_into_packed(
            np.asarray(outer.data, dtype=np.float64), float(outer_scale),
            np.asarray(inner.data, dtype=np.float64),
            inner.grid.index_to_lps[:3, :3], inner.grid.origin, outer.grid.origin,
            np.ascontiguousarray(outer.grid.lps_to_index[:3, :3]), arithmetic == "itk",
            output, _packed_output, use_parallel,
        )
    else:
        write_valid = _valid is not None
        valid = np.empty((0, 0, 0), dtype=np.bool_) if _valid is None else _valid
        values, valid = scaled_compose_arrays_into(
            np.asarray(outer.data, dtype=np.float64), float(outer_scale),
            np.asarray(inner.data, dtype=np.float64),
            inner.grid.index_to_lps[:3, :3], inner.grid.origin, outer.grid.origin,
            np.ascontiguousarray(outer.grid.lps_to_index[:3, :3]), arithmetic == "itk",
            output, valid, use_parallel, write_valid,
        )
    return DisplacementField(values, inner.grid)


def resample_field(field, reference_grid):
    """Resample LPS-mm components; a change of spacing does not scale vectors."""
    return compose_fields(field, zero_field(reference_grid), arithmetic="local")


def scale_update(field, learning_rate, *, _inplace=False):
    if not np.isfinite(learning_rate) or learning_rate < 0:
        raise ValueError("Learning rate must be finite and nonnegative")
    maximum = float(maximum_norm(field.data, field.grid.spacing_xyz))
    factor = float(learning_rate/maximum if maximum > 0 else learning_rate)
    return DisplacementField(multiply_field_inplace(field.data,factor,field.data.size>=49152 and get_num_threads()>1) if _inplace else multiply_field(field.data, factor), field.grid), {"maximum_spacing_scaled_norm":maximum, "scale":factor}




class _InversionWorkspace:
    """Private scratch; every value is overwritten before it is consumed."""
    def __init__(self,shape,packed=False):
        self.residual=np.empty((3,*shape),np.float64)
        self.norms=np.empty(shape,np.float64)
        self.finite=np.empty(shape[:2],np.bool_)
        self.partials=np.empty((shape[0]*shape[1],2),np.float64)
        if packed:
            self.packed=np.empty((*shape,3),np.float64)
            self.packed_cur=np.empty((*shape,3),np.float64)
            self.packed_res=np.empty((*shape,3),np.float64)
        else:
            self.packed=None
            self.packed_cur=None
            self.packed_res=None


def invert_field(field, initial=None, *, max_iterations=20, mean_tolerance=.001,
                 max_tolerance=.1, enforce_boundary=True, arithmetic="local",
                 _workspace=None, _output=None, _evaluate_final_residual=True,
                 _outer_already_packed=False, _return_packed_output=False):
    """Match InvertDisplacementFieldImageFilter, including its AND continuation.

    Error norms use LPS components divided by the corresponding image spacing,
    as in ITK, rather than Euclidean millimetres. History norms are measured
    *before* each update; final_residual is an explicit additional evaluation.
    The default uses local same-grid coordinates and a pairwise norm sum.
    ``arithmetic='itk'`` retains the historical world-rounding/serial-sum path
    for diagnostics; both paths use FP64 and the same inverse update rules.
    """
    if arithmetic not in ("local","itk"):
        raise ValueError("Inverse arithmetic must be local or itk")
    if not isinstance(max_iterations, int) or max_iterations < 0:
        raise ValueError("Inverse iteration limit must be a nonnegative integer")
    if not np.isfinite([mean_tolerance, max_tolerance]).all() or min(mean_tolerance, max_tolerance) < 0:
        raise ValueError("Inverse error tolerances must be finite and nonnegative")
    if initial is not None and not field.grid.same_geometry(initial.grid):
        raise ValueError("Initial inverse must share the forward field grid")
    outer = np.asarray(field.data, dtype=np.float64)
    linear, origin = field.grid.index_to_lps[:3, :3], field.grid.origin
    inverse_linear = np.ascontiguousarray(field.grid.lps_to_index[:3, :3])
    spacing = field.grid.spacing_xyz
    workspace=_InversionWorkspace(field.grid.shape_zyx) if _workspace is None else _workspace
    residual,norms,finite=workspace.residual,workspace.norms,workspace.finite
    packed=workspace.packed is not None
    parallel = outer.size >= 49152 and get_num_threads() > 1
    if packed and arithmetic == "local" and workspace.packed_cur is not None and workspace.packed_res is not None:
        history, reason = [], 'max_iterations'
        outer_p = workspace.packed if _outer_already_packed else pack_field_into(outer, workspace.packed)
        if initial is None:
            owned = np.zeros((3, *field.grid.shape_zyx), np.float64) if (max_iterations == 0 or _output is None) else _output
            if max_iterations == 0:
                if _return_packed_output:
                    workspace.packed_cur.fill(0.0)
                if _evaluate_final_residual:
                    mean, maximum, flags = zero_res_stats_packed64_into(outer_p, spacing, workspace.partials, finite, parallel)
                    if not flags.all():
                        raise ValueError("Displacement field must be finite")
                    final_residual = {'mean_spacing_scaled_norm': float(mean), 'max_spacing_scaled_norm': float(maximum)}
                else:
                    final_residual = {'evaluated': False}
                return InversionResult(DisplacementField(owned, field.grid), history, reason, final_residual)
            mean, maximum, flags = zero_res_stats_packed64_into(outer_p, spacing, workspace.partials, finite, parallel)
            if not flags.all():
                raise ValueError("Displacement field must be finite")
            cur_mode = 0
            cur_soa = owned
        elif max_iterations == 0:
            owned = np.asarray(initial.data, dtype=np.float64).copy()
            if _return_packed_output:
                pack_field_into(owned, workspace.packed_cur)
            if _evaluate_final_residual:
                mean, maximum, flags = residual_packed64_into(
                    outer_p, workspace.packed_cur, owned, False, inverse_linear, spacing, finite, workspace.partials, parallel)
                if not flags.all():
                    raise ValueError("Displacement field must be finite")
                final_residual = {'mean_spacing_scaled_norm': float(mean), 'max_spacing_scaled_norm': float(maximum)}
            else:
                final_residual = {'evaluated': False}
            return InversionResult(DisplacementField(owned, field.grid), history, reason, final_residual)
        else:
            cur_soa = np.asarray(initial.data, dtype=np.float64)
            owned = np.empty(cur_soa.shape, np.float64) if _output is None else _output
            mean, maximum, flags = residual_packed64_from_soa_to_res_into(
                outer_p, cur_soa, inverse_linear, spacing, workspace.packed_res, finite, workspace.partials, parallel)
            if not flags.all():
                raise ValueError("Displacement field must be finite")
            cur_mode = 1
        for i in range(max_iterations):
            epsilon = .75 if i == 0 else .5
            stop = (maximum <= max_tolerance) or (mean <= mean_tolerance)
            is_last = stop or (i == max_iterations - 1)
            history.append({'iteration': i + 1, 'mean_scaled_error_before_update': float(mean),
                            'max_scaled_error_before_update': float(maximum), 'epsilon': epsilon})
            if is_last:
                res_buf = outer_p if cur_mode == 0 else workspace.packed_res
                write_p = bool(_return_packed_output or _evaluate_final_residual)
                flags = update_from_packed64_to_soa(
                    cur_mode, workspace.packed_cur, cur_soa, res_buf, spacing, float(maximum),
                    epsilon, bool(enforce_boundary), owned, workspace.packed_cur, write_p, finite, parallel)
                if not flags.all():
                    raise ValueError("Displacement field must be finite")
                cur_mode = 2
                if stop:
                    reason = 'maximum_error_threshold' if maximum <= max_tolerance else 'mean_error_threshold'
                break
            if cur_mode == 0:
                mean, maximum, flags = fused_zero_update_res_packed64_into(
                    outer_p, inverse_linear, spacing, float(maximum), epsilon, bool(enforce_boundary),
                    workspace.packed_cur, workspace.packed_res, workspace.partials, finite, parallel)
            elif cur_mode == 1:
                mean, maximum, flags = fused_soa_update_res_packed64_into(
                    cur_soa, workspace.packed_res, outer_p, inverse_linear, spacing, float(maximum), epsilon,
                    bool(enforce_boundary), workspace.packed_cur, workspace.packed_res, workspace.partials, finite, parallel)
            else:
                mean, maximum, flags = fused_inplace_update_res_packed64_into(
                    workspace.packed_cur, workspace.packed_res, outer_p, inverse_linear, spacing, float(maximum),
                    epsilon, bool(enforce_boundary), workspace.partials, finite, parallel)
            if not flags.all():
                raise ValueError("Displacement field must be finite")
            cur_mode = 2
        result = DisplacementField(owned, field.grid)
        if _evaluate_final_residual:
            mean, maximum, flags = residual_packed64_into(
                outer_p, workspace.packed_cur, owned, True, inverse_linear, spacing, finite, workspace.partials, parallel)
            if not flags.all():
                raise ValueError("Displacement field must be finite")
            final_residual = {'mean_spacing_scaled_norm': float(mean), 'max_spacing_scaled_norm': float(maximum)}
        else:
            final_residual = {'evaluated': False}
        return InversionResult(result, history, reason, final_residual)
    if initial is None:
        inverse = np.zeros((3,*field.grid.shape_zyx),np.float64)
        owned = inverse
    elif max_iterations == 0:
        inverse = np.asarray(initial.data,dtype=np.float64).copy()
        owned = inverse
    else:
        inverse = np.asarray(initial.data,dtype=np.float64)
        owned = np.empty(inverse.shape,np.float64) if _output is None else _output
    if packed:
        outer = workspace.packed if _outer_already_packed else pack_field_into(outer, workspace.packed)
    def evaluate_residual(current, store_residual, store_norms=True):
        if arithmetic == "local":
            return _local_inversion_residual_into(
                outer, current, inverse_linear, spacing,
                residual, norms, finite, workspace.partials,
                store_residual, parallel, packed, store_norms,
            )
        return _inversion_residual_into(
            outer, current, linear, origin, inverse_linear, spacing,
            residual, norms, finite, store_residual, parallel, packed,
        )
    history, reason = [], 'max_iterations'
    use_nonorm = arithmetic == "local"
    for i in range(max_iterations):
        _, _, mean, maximum, flags = evaluate_residual(inverse, True, store_norms=not use_nonorm)
        if not flags.all():
            raise ValueError("Displacement field must be finite")
        epsilon = .75 if i == 0 else .5
        if use_nonorm:
            _, flags = _inversion_update_nonorm_into(
                inverse, residual, spacing, maximum,
                epsilon, bool(enforce_boundary), owned, finite, parallel,
            )
        else:
            _, flags = _inversion_update_into(
                inverse, residual, norms, maximum,
                epsilon, bool(enforce_boundary), owned, finite, parallel,
            )
        inverse = owned
        if not flags.all():
            raise ValueError("Displacement field must be finite")
        history.append({'iteration':i+1, 'mean_scaled_error_before_update':float(mean),
                        'max_scaled_error_before_update':float(maximum), 'epsilon':epsilon})
        if maximum <= max_tolerance or mean <= mean_tolerance:
            reason = 'maximum_error_threshold' if maximum <= max_tolerance else 'mean_error_threshold'
            break
    result = DisplacementField(inverse, field.grid)
    if _evaluate_final_residual:
        _, _, mean, maximum, flags = evaluate_residual(inverse, False, store_norms=not use_nonorm)
        if not flags.all():
            raise ValueError("Displacement field must be finite")
        final_residual = {'mean_spacing_scaled_norm':float(mean), 'max_spacing_scaled_norm':float(maximum)}
    else:
        final_residual = {'evaluated': False}
    return InversionResult(result, history, reason, final_residual)


def jacobian_determinant(field):
    """det(I+du/dx): central index differences, one-sided at boundary.

    A singleton axis has zero displacement derivative. This declared QA stencil
    is separate from registration gradients and ANTs' optional geometric stencil.
    """
    return jacobian_determinants(np.asarray(field.data, dtype=np.float64), np.ascontiguousarray(field.grid.lps_to_index[:3, :3]))


def inverse_consistency(forward, inverse):
    """Report both compositions on their mapped common support, in mm."""
    report = {}
    for name, outer, inner in (('forward_after_inverse',forward,inverse),
                                ('inverse_after_forward',inverse,forward)):
        residual, valid = compose_fields(outer, inner, return_valid=True)
        vectors = residual.data[:, valid].astype(np.float64)
        norms = np.sqrt(np.sum(vectors*vectors, axis=0))
        report[name] = {'common_valid_points':int(valid.sum()), 'total_points':int(valid.size),
                        'max_l2_mm':float(norms.max()) if norms.size else None,
                        'rms_l2_mm':float(np.sqrt(np.mean(norms*norms))) if norms.size else None,
                        'p99_l2_mm':float(np.percentile(norms,99)) if norms.size else None}
    return report
