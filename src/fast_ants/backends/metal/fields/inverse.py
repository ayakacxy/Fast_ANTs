"""Independent inverse fields advanced through one bounded control read.

Each active side owns its residual, norm and next-field arrays. Composition,
norm generation and tile reduction share one kernel; both sides are queued
before a small common control read. Finishing one side never advances it again.
"""

import numpy as np

from fast_ants.backends.metal import dense
from fast_ants.core.results import InversionResult


TILE = 256

_RESIDUAL_TILES = '''
  uint i=thread_position_in_grid.x,t=thread_index_in_threadgroup;
  uint count=meta[0]*meta[1]*meta[2];
  threadgroup float sums[256],maxima[256];
  float norm=0.0f;
  if(i<count){
''' + dense._COMPOSE_COORDINATES.replace('uint i=thread_position_in_grid.x;', '', 1) + '''
    float squared=0.0f;
    for(int c=0;c<3;c++){
      float residual=inner[c*N+i]+(valid?sample1(outer+c*O,q,src):0.0f);
      out0[c*N+i]=residual;
      float scaled=residual/spacing[c];squared+=scaled*scaled;
    }
    norm=metal::sqrt(squared);out1[i]=norm;
  }
  sums[t]=norm;maxima[t]=norm;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for(uint stride=128u;stride>0u;stride/=2u){
    if(t<stride){sums[t]+=sums[t+stride];maxima[t]=metal::max(maxima[t],maxima[t+stride]);}
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if(t==0u){out2[2u*(i/256u)]=sums[0];out2[2u*(i/256u)+1u]=maxima[0];}
'''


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
    coord_block=('''
        float3 q;
        for(int c=0;c<3;c++)
          q[c]=float(p[c])+inverse[c*3]*inner[i]+inverse[c*3+1]*inner[N+i]+inverse[c*3+2]*inner[2u*N+i];'''
        if same_grid else '''
        float3 q;
        for(int c=0;c<3;c++){
          float v=offset[c]+linear[c*3]*float(p.x)+linear[c*3+1]*float(p.y)+linear[c*3+2]*float(p.z);
          for(int j=0;j<3;j++)v+=inverse[c*3+j]*inner[j*N+i];
          q[c]=v;
        }''')
    if not same_grid:
        inputs['linear']=ctx.upload(inverse@current.grid.index_to_lps[:3,:3])
        inputs['offset']=ctx.upload(inverse@(current.grid.origin-field.grid.origin))
    norm_write='out1[i]=norm;' if store_norms else ''
    part_out='out2' if store_norms else 'out1'
    source='''
      uint3 p3=thread_position_in_grid,lt=thread_position_in_threadgroup;
      uint3 tgid=p3/uint3(16u,4u,4u);
      uint tid=(lt.z*4u+lt.y)*16u+lt.x;
      int3 n=int3(meta[0],meta[1],meta[2]),src=int3(meta[3],meta[4],meta[5]);
      threadgroup float sums[256],maxima[256];
      float norm=0.0f;
      if(int(p3.x)<n.x&&int(p3.y)<n.y&&int(p3.z)<n.z){
        int3 p=int3(p3);uint N=meta[0]*meta[1]*meta[2],O=meta[3]*meta[4]*meta[5];
        uint i=idx(p.x,p.y,p.z,n);
        '''+coord_block+'''
        bool valid=inside(q,src);
        uint o000=0,o100=0,o010=0,o110=0,o001=0,o101=0,o011=0,o111=0;
        float dx=0,dy=0,dz=0;
        if(valid){
          float3 pt=metal::clamp(q,float3(0),float3(src-1));
          int3 lo=int3(metal::floor(pt)),hi=metal::min(lo+1,src-1);
          float3 d=pt-float3(lo);dx=d.x;dy=d.y;dz=d.z;
          o000=idx(lo.x,lo.y,lo.z,src);o100=idx(hi.x,lo.y,lo.z,src);
          o010=idx(lo.x,hi.y,lo.z,src);o110=idx(hi.x,hi.y,lo.z,src);
          o001=idx(lo.x,lo.y,hi.z,src);o101=idx(hi.x,lo.y,hi.z,src);
          o011=idx(lo.x,hi.y,hi.z,src);o111=idx(hi.x,hi.y,hi.z,src);
        }
        float squared=0.0f;
        for(int c=0;c<3;c++){
          float sampled=0.0f;
          if(valid){
            uint base=uint(c)*O;
            float s000=outer[base+o000],s010=outer[base+o010],s001=outer[base+o001],s011=outer[base+o011];
            float aa=s000+(outer[base+o100]-s000)*dx;
            float bb=s010+(outer[base+o110]-s010)*dx;
            float cc=s001+(outer[base+o101]-s001)*dx;
            float dd=s011+(outer[base+o111]-s011)*dx;
            float l=aa+(bb-aa)*dy,h=cc+(dd-cc)*dy;
            sampled=l+(h-l)*dz;
          }
          float residual=inner[c*N+i]+sampled;
          out0[c*N+i]=residual;
          float scaled=residual/spacing[c];squared+=scaled*scaled;
        }
        norm=metal::sqrt(squared);
        '''+norm_write+'''
      }
      sums[tid]=norm;maxima[tid]=norm;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for(uint stride=128u;stride>0u;stride/=2u){
        if(tid<stride){sums[tid]+=sums[tid+stride];maxima[tid]=metal::max(maxima[tid],maxima[tid+stride]);}
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
      if(tid==0u){
        uint b=(tgid.z*meta[7]+tgid.y)*meta[6]+tgid.x;
        '''+part_out+'''[2u*b]=sums[0];'''+part_out+'''[2u*b+1u]=maxima[0];
      }'''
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
    inputs={};metadata=[];branches=[]
    for index,(_,residual,norms,partial) in enumerate(pending):
        inputs['partial'+str(index)]=partial
        count=residual.size//3 if norms is None else norms.size
        metadata.extend((count,partial.shape[0]))
        branches.append(('if' if index==0 else 'else if')+'(side=='+str(index)+'''u){
          count=meta['''+str(2*index)+'''];
          for(uint b=t;b<meta['''+str(2*index+1)+'''];b+=256u){
            total=compensated(total,partial'''+str(index)+'''[2u*b]);
            maximum=metal::max(maximum,partial'''+str(index)+'''[2u*b+1u]);
          }
        }''')
    inputs['meta']=ctx.meta(*metadata)
    source='''
      uint t=thread_index_in_threadgroup,side=thread_position_in_grid.x/256u,count=0u;
      float2 total=float2(0);float maximum=0.0f;
      threadgroup float sums[256],maxima[256];
      '''+'\n'.join(branches)+'''
      sums[t]=total.x;maxima[t]=maximum;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for(uint stride=128u;stride>0u;stride/=2u){
        if(t<stride){sums[t]+=sums[t+stride];maxima[t]=metal::max(maxima[t],maxima[t+stride]);}
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
      if(t==0u){out0[2u*side]=sums[0]/float(count);out0[2u*side+1u]=maxima[0];}
    '''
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
