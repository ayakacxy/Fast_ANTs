"""Independent inverse fields advanced through one bounded control read.

Each active side owns its residual, norm and next-field arrays. Composition,
norm generation and tile reduction share one kernel; both sides are queued
before a small common control read. Finishing one side never advances it again.
"""

import numpy as np

from fast_ants._kernels import load_kernel
from fast_ants.backends.metal import dense
from fast_ants.core.results import InversionResult


TILE = 256

_RESIDUAL_TILES = load_kernel(__package__, 'residual_tiles_legacy.metal')


def residual_tiles(ctx, field, current, *, store_norms=True):
    """Device residual[/norm] arrays and positive-sum/max tile statistics."""
    inverse=field.grid.lps_to_index[:3,:3]
    same_grid=(field.grid is current.grid) or (
        field.grid.shape_zyx==current.grid.shape_zyx
        and np.array_equal(field.grid.index_to_lps,current.grid.index_to_lps))
    _,nz,ny,nx=current.data.shape
    _,oz,oy,ox=field.data.shape
    count=nx*ny*nz
    gx,gy,gz=(nx+15)//16,(ny+3)//4,(nz+3)//4
    blocks=gx*gy*gz
    inputs={'outer':field.data,'inner':current.data,
            'inverse':ctx.upload(inverse),'spacing':ctx.upload(field.grid.spacing_xyz),
            'meta':ctx.meta(nx,ny,nz,ox,oy,oz,gx,gy)}
    if not same_grid:
        inputs['linear']=ctx.upload(inverse@current.grid.index_to_lps[:3,:3])
        inputs['offset']=ctx.upload(inverse@(current.grid.origin-field.grid.origin))
    source=(f'#define SAME_GRID {1 if same_grid else 0}\n'
            f'#define STORE_NORMS {1 if store_norms else 0}\n'
            + load_kernel(__package__, 'inverse_residual_tiles32.metal'))
    shapes=([current.data.shape,current.data.shape[1:],(blocks,2)]
            if store_norms else [current.data.shape,(blocks,2)])
    name='inverse_residual_norm_tiles32' if store_norms else 'inverse_residual_tiles_nonorm32'
    if same_grid:
        name+='_same'
    res=ctx.call(name,source,inputs,shapes,count,
                 grid=(gx*16,gy*4,gz*4),threadgroup=(16,4,4))
    if store_norms:
        return res
    return res[0],None,res[1]


def _read_controls(ctx, pending, reason='inverse_pair_norms'):
    """Merge one or two queued tile arrays, then perform one 2/4-scalar read.

    Positive partial sums use lane-local compensation and a fixed tree. Near
    an inverse mean threshold the caller retains the existing serial guard.
    """
    if not 1<=len(pending)<=2:
        raise ValueError('Paired inverse controls need one or two active sides')
    inputs={};metadata=[]
    for index,(_,residual,norms,partial) in enumerate(pending):
        inputs['partial'+str(index)]=partial
        count=residual.size//3 if norms is None else norms.size
        metadata.extend((count,partial.shape[0]))
    inputs['meta']=ctx.meta(*metadata)
    source=(f'#define NUM_SIDES {len(pending)}\n'
            + load_kernel(__package__, 'inverse_pair_controls32.metal'))
    result=ctx.call('inverse_pair_controls32_'+str(len(pending)),source,inputs,
                    [(len(pending),2)],len(pending)*TILE)
    return ctx.control(result,reason,4)


def invert_pair(ops, fields, initials=(None,None), *, max_iterations=20,
                mean_tolerance=.001, max_tolerance=.1, enforce_boundary=True,
                _evaluate_final_residual=False):
    """Return two independently stopped inversions from shared control rounds.

    ``parallel_norms`` enables this fused implementation. Explicit serial-norm
    configurations retain the original independent operator, including its
    reference traversal. The ordinary public ``ops.invert`` is unchanged.
    """
    from fast_ants.backends.metal.types import MetalField

    if len(fields)!=2 or len(initials)!=2:
        raise ValueError('Paired inversion requires exactly two fields and initial values')
    if not isinstance(max_iterations,int) or max_iterations<0:
        raise ValueError('Invalid inverse iteration count')
    if (not np.isfinite([mean_tolerance,max_tolerance]).all()
            or min(mean_tolerance,max_tolerance)<0):
        raise ValueError('Invalid inverse tolerances')
    for field,initial in zip(fields,initials):
        if initial is not None and not initial.grid.same_geometry(field.grid):
            raise ValueError('Initial inverse grid mismatch')
    if 'parallel_norms' not in ops.context.optimizations:
        return tuple(ops.invert(field,initial,max_iterations=max_iterations,
            mean_tolerance=mean_tolerance,max_tolerance=max_tolerance,
            enforce_boundary=enforce_boundary,
            _evaluate_final_residual=_evaluate_final_residual)
            for field,initial in zip(fields,initials))

    ctx=ops.context
    current=[ops.zero(field.grid) if initial is None else initial
             for field,initial in zip(fields,initials)]
    histories=[[],[]];reasons=['max_iterations','max_iterations']
    active=[max_iterations>0,max_iterations>0]
    mean_limit,max_limit=float(mean_tolerance),float(max_tolerance)
    tiny=np.finfo(np.float32).tiny;eps=np.finfo(np.float32).eps
    while any(active):
        pending=[]
        for side in range(2):
            if active[side]:
                residual,norms,partial=residual_tiles(ctx,fields[side],current[side])
                pending.append((side,residual,norms,partial))
        controls=_read_controls(ctx,pending)
        for index,(side,residual,norms,_) in enumerate(pending):
            mean,maximum=(float(value) for value in controls[index])
            # Match dense.reduce_norms' existing near-threshold safeguard.
            scale=max(mean,mean_limit,tiny)
            if abs(mean-mean_limit)<=32*eps*scale:
                guarded=ctx.control(dense._serial_norms(ctx,norms,'norm_reduce_serial_guard'),
                                    'inverse_norms_guard',2)
                mean,maximum=(float(value) for value in guarded)
            mean_control,max_control=mean,maximum
            guard_mean=bool(abs(mean-mean_limit)<=8*eps*max(mean,mean_limit,tiny))
            guard_max=bool(abs(maximum-max_limit)<=8*eps*max(maximum,max_limit,tiny))
            if guard_max:
                max_control=dense.maximum_control(ctx,residual,fields[side].grid.spacing_xyz)
            iteration=len(histories[side])
            epsilon=np.float32(.75 if iteration==0 else .5)
            data=dense.inverse_step(ctx,current[side].data,residual,norms,maximum,epsilon,enforce_boundary)
            current[side]=MetalField(data,fields[side].grid)
            histories[side].append({'iteration':iteration+1,
                'mean_scaled_error_before_update':mean,'max_scaled_error_before_update':maximum,
                'epsilon':float(epsilon),'mean_control_error':mean_control,'max_control_error':max_control,
                'distance_to_mean_threshold':abs(mean_control-mean_limit),
                'distance_to_max_threshold':abs(max_control-max_limit),
                'native_scalar_control_guard':{'mean':guard_mean,'maximum':guard_max}})
            if max_control<=max_limit or mean_control<=mean_limit:
                reasons[side]='maximum_error_threshold' if max_control<=max_limit else 'mean_error_threshold'
                active[side]=False
            elif len(histories[side])>=max_iterations:
                active[side]=False
    if _evaluate_final_residual:
        pending=[]
        for side in range(2):
            residual,norms,partial=residual_tiles(ctx,fields[side],current[side])
            pending.append((side,residual,norms,partial))
        values=_read_controls(ctx,pending,'inverse_pair_final_norms')
        final=[{'mean_spacing_scaled_norm':float(values[side,0]),
                'max_spacing_scaled_norm':float(values[side,1])} for side in range(2)]
    else:
        final=[{'evaluated':False},{'evaluated':False}]
    return tuple(InversionResult(current[side],histories[side],reasons[side],final[side])
                 for side in range(2))
