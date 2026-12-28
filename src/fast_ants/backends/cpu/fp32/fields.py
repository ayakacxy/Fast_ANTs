"""Stage implementation extracted without changing numerical definitions."""
import numpy as np

from fast_ants.backends.cpu.fp32 import kernels as k

from fast_ants.backends.cpu.fp32.metrics.cc_queue import cc_pair_gradient32

from fast_ants.backends.cpu.fp32.norms import maximum_vector32

from fast_ants.backends.cpu.fp32.inverse import InverseWorkspace32
from fast_ants.backends.cpu.fp32.inverse import _fused_inplace_update_res_packed4_into32
from fast_ants.backends.cpu.fp32.inverse import _fused_soa_update_res_packed4_into32
from fast_ants.backends.cpu.fp32.inverse import _fused_zero_update_res_packed4_into32
from fast_ants.backends.cpu.fp32.inverse import _norms_from_packed4_32
from fast_ants.backends.cpu.fp32.inverse import _residual_packed4_from_p4_stats_into32
from fast_ants.backends.cpu.fp32.inverse import _residual_packed4_from_soa_to_p4_into32
from fast_ants.backends.cpu.fp32.inverse import _residual_packed4_into32
from fast_ants.backends.cpu.fp32.inverse import _update_from_packed4_to_soa32
from fast_ants.backends.cpu.fp32.inverse import _zero_res_stats_packed4_into32
from fast_ants.backends.cpu.fp32.inverse import maximum_vector_packed4_32
from fast_ants.backends.cpu.fp32.inverse import pack_field32_into
from fast_ants.backends.cpu.fp32.inverse import pack_field32_into4
from fast_ants.backends.cpu.fp32.inverse import residual32_into
from fast_ants.backends.cpu.fp32.inverse import update32_into
from fast_ants.backends.cpu.fp32.inverse import update32_nonorm_into
from fast_ants.backends.cpu.fp32.norms import _control32
from numba import get_num_threads

from fast_ants.backends.cpu.fp32.dense_kernels import warp32 as image_warp32
from fast_ants.backends.cpu.fp32.dense_kernels import gradient32 as image_gradient32
from fast_ants.backends.cpu.fp32.dense_kernels import convolve_field_axis32

from fast_ants.core.results import CCEvaluation

from fast_ants.core.results import InversionResult

from fast_ants.pipeline.gaussian import discrete_gaussian_kernel
from fast_ants.pipeline.gaussian import recursive_gaussian_coefficients

from fast_ants.core.types import Image

from fast_ants.core.results import NoValidSamplesError

from fast_ants.core.fields import DisplacementField

from fast_ants.core.state import SyNState
from fast_ants.core.results import SyNStepResult

from fast_ants.core.transforms import AffineTransform

from fast_ants.pipeline.preprocessing import window_parameters

from fast_ants.backends.cpu.fp32.filtering import _field_output32
from fast_ants.backends.cpu.fp32.images import array32
from fast_ants.backends.cpu.fp32.images import require32
from fast_ants.backends.cpu.fp32.images import zero32

def compose_fields32(outer,inner,*,_output=None):
    require32(outer.data);require32(inner.data)
    inverse=outer.grid.lps_to_index[:3,:3]
    index_linear=inverse@inner.grid.index_to_lps[:3,:3]
    offset=inverse@(inner.grid.origin-outer.grid.origin)
    if _output is None:
        values=k.compose32(outer.data,inner.data,array32(index_linear),array32(offset),array32(inverse))
    else:
        _field_output32(_output,inner.data.shape)
        if np.shares_memory(_output,outer.data) or np.shares_memory(_output,inner.data):
            raise ValueError('Composition output cannot overwrite an input field')
        values=k.compose_into32(outer.data,inner.data,array32(index_linear),array32(offset),array32(inverse),_output)
    return DisplacementField(values,inner.grid)


def scaled_compose_fields32(outer,outer_scale,inner,*,_output=None,_packed_output=None):
    """Compose ``(outer_scale * outer) o inner`` without scaling outer into DRAM."""
    require32(outer.data);require32(inner.data)
    inverse=outer.grid.lps_to_index[:3,:3]
    index_linear=inverse@inner.grid.index_to_lps[:3,:3]
    offset=inverse@(inner.grid.origin-outer.grid.origin)
    output=np.empty(inner.data.shape,np.float32) if _output is None else _field_output32(_output,inner.data.shape)
    if np.shares_memory(output,outer.data) or np.shares_memory(output,inner.data):
        raise ValueError('Composition output cannot overwrite an input field')
    if _packed_output is not None and _packed_output.shape==(*inner.grid.shape_zyx,4):
        values=k.scaled_compose_into32_packed4(
            outer.data,np.float32(outer_scale),inner.data,
            array32(index_linear),array32(offset),array32(inverse),output,_packed_output)
    else:
        values=k.scaled_compose_into32(outer.data,np.float32(outer_scale),inner.data,
                                       array32(index_linear),array32(offset),array32(inverse),output)
    return DisplacementField(values,inner.grid)


def resample_field32(field,grid):
    return compose_fields32(field,zero32(grid))


def scale_update32(field,learning_rate,*,_in_place=False):
    require32(field.data)
    if not np.isfinite(learning_rate) or learning_rate<0:raise ValueError("Invalid learning rate")
    maximum=_maximum_control32(field)
    target=float(np.float32(learning_rate))
    factor=np.float32(target/maximum) if maximum>0 else np.float32(target)
    # The source SyN algorithm computes one norm and one scalar factor. A
    # rounded stored norm need not equal/exceed the requested step; rescanning
    # and increasing the factor changes that algorithm and adds dense passes.
    if _in_place:
        _field_output32(field.data,field.data.shape)
        values=k.multiply_into32(field.data,factor,field.data)
    else:
        values=k.multiply32(field.data,factor)
    return DisplacementField(values,field.grid),{'maximum_spacing_scaled_norm':maximum,'scale':float(factor),
             'effective_target':target}


def invert_field32(field,initial=None,*,max_iterations=20,mean_tolerance=.001,max_tolerance=.1,enforce_boundary=True,
                   _workspace=None,_output=None,_evaluate_final_residual=True,
                   _outer_already_packed=False,_return_packed_output=False):
    require32(field.data)
    if not isinstance(max_iterations,int) or max_iterations<0:raise ValueError("Invalid inverse iteration count")
    if not np.isfinite([mean_tolerance,max_tolerance]).all() or min(mean_tolerance,max_tolerance)<0:raise ValueError("Invalid inverse tolerances")
    if initial is not None and not field.grid.same_geometry(initial.grid):raise ValueError("Initial inverse grid mismatch")
    workspace=InverseWorkspace32(field.grid.shape_zyx) if _workspace is None else _workspace
    owned=(workspace.output if _workspace is None else np.empty((3,*field.grid.shape_zyx),np.float32)) if _output is None else _field_output32(_output,field.data.shape)
    if (np.shares_memory(owned,field.data) or
        (initial is not None and np.shares_memory(owned,initial.data)) or
        np.shares_memory(owned,workspace.residual) or np.shares_memory(owned,workspace.norms)):
        raise ValueError('Inverse output must be separate from forward, initial and residual/norm arrays')
    history=[];reason='max_iterations'
    spacing=array32(field.grid.spacing_xyz)
    inverse_linear=array32(field.grid.lps_to_index[:3,:3])
    mean_limit,max_limit=float(mean_tolerance),float(max_tolerance)
    eps32=np.finfo(np.float32).eps
    tiny32=np.finfo(np.float32).tiny
    use_packed4=(workspace.packed is not None and workspace.packed_cur is not None and
                 workspace.packed_res is not None and workspace.packed.shape==(*field.grid.shape_zyx,4))
    if use_packed4:
        use_parallel=workspace.norms.size>=16384 and get_num_threads()>1
        workspace.serial_mean_guard_used=False
        outer_p4=None
        if max_iterations>0 or _evaluate_final_residual:
            outer_p4=workspace.packed if _outer_already_packed else pack_field32_into4(field.data,workspace.packed)
        if max_iterations==0:
            if initial is None:
                owned.fill(0)
                if _return_packed_output:workspace.packed_cur.fill(0)
            else:
                np.copyto(owned,require32(initial.data))
                if _return_packed_output:pack_field32_into4(owned,workspace.packed_cur)
            if _evaluate_final_residual:
                if initial is None:
                    mean,maximum=_zero_res_stats_packed4_into32(outer_p4,spacing,workspace.partials,workspace.finite,use_parallel)
                else:
                    mean,maximum=_residual_packed4_into32(
                        outer_p4,workspace.packed_cur,owned,False,inverse_linear,spacing,
                        workspace.packed_res,workspace.residual,False,False,
                        workspace.norms,workspace.partials,workspace.finite,False,use_parallel)
                if not workspace.finite.all():
                    raise ValueError('Displacement field must be finite')
                final_residual={'mean_spacing_scaled_norm':float(mean),'max_spacing_scaled_norm':float(maximum)}
            else:
                final_residual={'evaluated':False}
            return InversionResult(DisplacementField(owned,field.grid),history,reason,final_residual)
        if initial is None:
            mean,maximum=_zero_res_stats_packed4_into32(outer_p4,spacing,workspace.partials,workspace.finite,use_parallel)
            if not workspace.finite.all():
                raise ValueError('Displacement field must be finite')
            cur_mode=0
            current_soa=owned
        else:
            current_soa=require32(initial.data)
            mean,maximum=_residual_packed4_from_soa_to_p4_into32(
                outer_p4,current_soa,inverse_linear,spacing,workspace.packed_res,
                workspace.partials,workspace.finite,use_parallel)
            if not workspace.finite.all():
                raise ValueError('Displacement field must be finite')
            cur_mode=1
        for i in range(max_iterations):
            res_buf=outer_p4 if cur_mode==0 else workspace.packed_res
            mean_control,max_control=float(mean),float(maximum)
            if np.isfinite(mean):
                scale=max(mean_control,mean_limit,float(tiny32))
                if abs(mean_control-mean_limit)<=32*float(eps32)*scale:
                    _norms_from_packed4_32(res_buf,spacing,workspace.norms,cur_mode==0)
                    mean,maximum=_control32(workspace.norms)
                    mean_control,max_control=float(mean),float(maximum)
                    workspace.serial_mean_guard_used=True
            guard_mean=abs(mean_control-mean_limit)<=8*eps32*max(mean_control,mean_limit,tiny32)
            guard_max=abs(max_control-max_limit)<=8*eps32*max(max_control,max_limit,tiny32)
            if guard_max:
                candidate=maximum_vector_packed4_32(res_buf,spacing,cur_mode==0)
                scaled=candidate.astype(np.float64)/field.grid.spacing_xyz
                max_control=float(np.sqrt(scaled@scaled))
            epsilon=np.float32(.75 if i==0 else .5)
            stop=(max_control<=max_limit) or (mean_control<=mean_limit)
            is_last=stop or (i==max_iterations-1)
            history.append({'iteration':i+1,'mean_scaled_error_before_update':float(mean),
                            'max_scaled_error_before_update':float(maximum),'epsilon':float(epsilon),
                            'mean_control_error':mean_control,'max_control_error':max_control,
                            'distance_to_mean_threshold':abs(mean_control-mean_limit),
                            'distance_to_max_threshold':abs(max_control-max_limit),
                            'native_scalar_control_guard':{'mean':bool(guard_mean),'maximum':bool(guard_max)}})
            if is_last:
                write_p4=bool(_return_packed_output or _evaluate_final_residual)
                _update_from_packed4_to_soa32(
                    cur_mode,workspace.packed_cur,current_soa,res_buf,spacing,np.float32(maximum),
                    epsilon,bool(enforce_boundary),owned,workspace.packed_cur,write_p4,workspace.finite,use_parallel)
                if not workspace.finite.all():
                    raise ValueError('Displacement field must be finite')
                cur_mode=2
                if stop:
                    reason='maximum_error_threshold' if max_control<=max_limit else 'mean_error_threshold'
                break
            if cur_mode==0:
                mean,maximum=_fused_zero_update_res_packed4_into32(
                    outer_p4,inverse_linear,spacing,np.float32(maximum),epsilon,bool(enforce_boundary),
                    workspace.packed_cur,workspace.packed_res,workspace.partials,workspace.finite,use_parallel)
            elif cur_mode==1:
                mean,maximum=_fused_soa_update_res_packed4_into32(
                    current_soa,workspace.packed_res,outer_p4,inverse_linear,spacing,np.float32(maximum),
                    epsilon,bool(enforce_boundary),workspace.packed_cur,workspace.packed_res,
                    workspace.partials,workspace.finite,use_parallel)
            else:
                mean,maximum=_fused_inplace_update_res_packed4_into32(
                    workspace.packed_cur,workspace.packed_res,outer_p4,inverse_linear,spacing,np.float32(maximum),
                    epsilon,bool(enforce_boundary),workspace.partials,workspace.finite,use_parallel)
            if not workspace.finite.all():
                raise ValueError('Displacement field must be finite')
            cur_mode=2
        if _evaluate_final_residual:
            mean,maximum=_residual_packed4_from_p4_stats_into32(
                outer_p4,workspace.packed_cur,inverse_linear,spacing,
                workspace.partials,workspace.finite,use_parallel)
            if not workspace.finite.all():
                raise ValueError('Displacement field must be finite')
            final_residual={'mean_spacing_scaled_norm':float(mean),'max_spacing_scaled_norm':float(maximum)}
        else:
            final_residual={'evaluated':False}
        return InversionResult(DisplacementField(owned,field.grid),history,reason,final_residual)
    if initial is None:
        owned.fill(0);current=owned
    else:
        current=require32(initial.data)
        if max_iterations==0:
            np.copyto(owned,current);current=owned
    packed_outer=pack_field32_into(field.data,workspace.packed) if (max_iterations>0 and workspace.packed is not None) else None
    for i in range(max_iterations):
        residual,norms,mean,maximum=residual32_into(field.data,current,inverse_linear,
            spacing,workspace,mean_tolerance=mean_limit,store_norms=False,packed_outer=packed_outer)
        mean_control,max_control=float(mean),float(maximum)
        guard_mean=abs(mean_control-mean_limit)<=8*eps32*max(mean_control,mean_limit,tiny32)
        guard_max=abs(max_control-max_limit)<=8*eps32*max(max_control,max_limit,tiny32)
        if guard_mean or guard_max:
            if guard_max:max_control=_maximum_control32(DisplacementField(residual,field.grid))
        epsilon=np.float32(.75 if i==0 else .5)
        current=update32_nonorm_into(current,residual,spacing,np.float32(maximum),epsilon,
            bool(enforce_boundary),workspace,output=owned)
        history.append({'iteration':i+1,'mean_scaled_error_before_update':float(mean),
                        'max_scaled_error_before_update':float(maximum),'epsilon':float(epsilon),
                        'mean_control_error':mean_control,'max_control_error':max_control,
                        'distance_to_mean_threshold':abs(mean_control-mean_limit),
                        'distance_to_max_threshold':abs(max_control-max_limit),
                        'native_scalar_control_guard':{'mean':bool(guard_mean),'maximum':bool(guard_max)}})
        if max_control<=max_limit or mean_control<=mean_limit:
            reason='maximum_error_threshold' if max_control<=max_limit else 'mean_error_threshold'
            break
    if _evaluate_final_residual:
        if max_iterations==0 and workspace.packed is not None:
            packed_outer=pack_field32_into(field.data,workspace.packed)
        _,_,mean,maximum=residual32_into(field.data,current,inverse_linear,spacing,workspace,
                                         store_residual=False,store_norms=False,packed_outer=packed_outer)
        final_residual={'mean_spacing_scaled_norm':float(mean),'max_spacing_scaled_norm':float(maximum)}
    else:
        final_residual={'evaluated':False}
    return InversionResult(DisplacementField(current,field.grid),history,reason,final_residual)


def _maximum_control32(field):
    """One selected 3-vector is a native FP64 host control, not a dense pass."""
    candidate=maximum_vector32(field.data,array32(field.grid.spacing_xyz))
    scaled=candidate.astype(np.float64)/field.grid.spacing_xyz
    return float(np.sqrt(scaled@scaled))

