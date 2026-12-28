"""Streaming FP32 local sampling, image gradients and Mattes derivatives.

Each fixed sample block owns bounded histogram scratch. No mapped-coordinate,
gradient or parameter-derivative array grows with the sample count. Per-sample
float1 formulas are retained; private Kahan sums are merged deterministically.
Returned arrays borrow the workspace and are overwritten by its next use.
"""
import numpy as np
from numba import get_num_threads,njit,prange,literal_unroll

from fast_ants.backends.cpu.fp32.kernels import ZERO
from fast_ants.backends.cpu.fp32.kernels import ONE
from fast_ants.backends.cpu.fp32.kernels import add32
from fast_ants.backends.cpu.fp32.metrics.mattes_kernels import (
    _interpolate_axes32,
    _interpolate_flat_anchor32,
    _interpolate_flat_interior32,
    _interpolate_idx_anchor32,
    _interpolate_idx_interior32,
    _interpolate_interior_noanchor32,
    _local_affine_integer_point32,
    _local_axis32,
    _sample_inside32,
)
from fast_ants.core.arithmetic32 import fma32
from fast_ants.backends.cpu.fp32.metrics.parzen import (
    derivative_add4,
    derivative_add4_plain,
    derivative_add_slots4_p6,
    derivative_add_slots4_p6_plain,
    derivative_add_slots4_p12,
    derivative_add_slots4_p12_plain,
    flush_kahan_row2d_f32,
    flush_kahan_row3d_f32,
    parzen_add4,
    parzen_value_add4_plain,
)
from fast_ants.backends.cpu.fp32.metrics.coordinates import map_integer4,integer_plan_kind
from fast_ants.backends.cpu.fp32.metrics.value import (
    _BRICK_X,
    _BRICK_Y,
    _BRICK_Z,
    _FOUR,
    _INV6,
    _ONE,
    _SIX,
    _THREE,
    _brick_bounds32,
    _zero_bin_info,
)

_SAFE_BOUND=np.float32(1e8)
_TWO=np.float32(2.0)
_HALF=np.float32(0.5)
_ONE_HALF=np.float32(1.5)


class DerivativeWorkspace32:
    """Reusable block PDFs and reductions, independent of voxel-sized arrays."""
    def __init__(self,count,bins,parameters):
        if count<0 or bins<5 or not 1<=parameters<=12:
            raise ValueError('Derivative workspace needs count>=0, bins>=5 and 1..12 parameters')
        self.count,self.bins,self.parameters=int(count),int(bins),int(parameters)
        threads=get_num_threads()
        if threads<=1:
            target=32
        elif threads<=16:
            target=threads*12 if self.count>=262144 else threads*4
        elif threads<=64:
            target=threads*2
        else:
            target=threads
        self.block=max(4096,(self.count+target-1)//target)
        self.chunks=(self.count+self.block-1)//self.block
        joint_shape=(self.chunks,self.bins,self.bins)
        derivative_shape=(*joint_shape,self.parameters)
        self.partial_joint=np.empty(joint_shape,np.float32)
        self.partial_joint_correction=np.empty(joint_shape,np.float32)
        self.partial_derivative=np.empty(derivative_shape,np.float32)
        self.partial_derivative_correction=np.empty(derivative_shape,np.float32)
        self.partial_counts=np.empty((self.chunks,self.bins),np.int64)
        self.sizes=np.empty((self.chunks,2),np.int64)
        self.bad=np.empty(self.chunks,np.bool_)
        self.joint=np.empty((self.bins,self.bins),np.float32)
        self.joint_correction=np.empty_like(self.joint)
        self.derivative=np.empty((self.bins,self.bins,self.parameters),np.float32)
        self.derivative_correction=np.empty_like(self.derivative)
        self.counts=np.empty(self.bins,np.int64)
        self.empty_zero_support=np.empty((0,0,0),np.bool_)


@njit(cache=True,fastmath=False,inline='always')
def _map_general(points,n,integer_linear,residual_linear,integer_offset,
                  residual_offset,origin,base,offset):
    for c in range(3):
        b=integer_offset[c];value=residual_offset[c]
        for j in range(3):
            q=points[n,j]-origin[j]
            whole=int(np.floor(q));fraction=q-np.float32(whole)
            b+=integer_linear[c,j]*whole
            value=fma32(residual_linear[c,j],np.float32(whole),value)
            value=fma32(np.float32(integer_linear[c,j])+residual_linear[c,j],fraction,value)
        base[c]=b;offset[c]=value


@njit(cache=True,fastmath=False,inline='always')
def _gradient(data,base,offset,pixel,shift,spacing,gradient):
    bx,by,bz=base;xx,yy,zz=offset
    for c in range(3):
        px,py,pz=xx+shift[0,c],yy+shift[1,c],zz+shift[2,c]
        mx,my,mz=xx-shift[0,c],yy-shift[1,c],zz-shift[2,c]
        xp0,xp1,fxp,v1=_local_axis32(bx,px,data.shape[2])
        yp0,yp1,fyp,v2=_local_axis32(by,py,data.shape[1])
        zp0,zp1,fzp,v3=_local_axis32(bz,pz,data.shape[0])
        xm0,xm1,fxm,v4=_local_axis32(bx,mx,data.shape[2])
        ym0,ym1,fym,v5=_local_axis32(by,my,data.shape[1])
        zm0,zm1,fzm,v6=_local_axis32(bz,mz,data.shape[0])
        gradient[c]=ZERO
        if v1 and v2 and v3 and v4 and v5 and v6:
            gradient[c]=(_interpolate_axes32(data,xp0,xp1,yp0,yp1,zp0,zp1,fxp,fyp,fzp,pixel)-
                         _interpolate_axes32(data,xm0,xm1,ym0,ym1,zm0,zm1,fxm,fym,fzm,pixel))/spacing[c]


@njit(cache=True,fastmath=False,inline='always')
def _fast_floor32(x):
    i=int(x)
    return i-1 if x<np.float32(i) else i


@njit(cache=True,fastmath=False,inline='always',error_model='numpy')
def _gradient_interior32(data,bx,by,bz,ox,oy,oz,pixel,
                         s00,s10,s20,s01,s11,s21,s02,s12,s22,sp0,sp1,sp2):
    px0=ox+s00;py0=oy+s10;pz0=oz+s20
    wpx=_fast_floor32(px0);wpy=_fast_floor32(py0);wpz=_fast_floor32(pz0)
    xp0=bx+wpx;yp0=by+wpy;zp0=bz+wpz
    vp0=_interpolate_axes32(data,xp0,xp0+1,yp0,yp0+1,zp0,zp0+1,
                            px0-np.float32(wpx),py0-np.float32(wpy),pz0-np.float32(wpz),pixel)
    mx0=ox-s00;my0=oy-s10;mz0=oz-s20
    wmx=_fast_floor32(mx0);wmy=_fast_floor32(my0);wmz=_fast_floor32(mz0)
    xm0=bx+wmx;ym0=by+wmy;zm0=bz+wmz
    vm0=_interpolate_axes32(data,xm0,xm0+1,ym0,ym0+1,zm0,zm0+1,
                            mx0-np.float32(wmx),my0-np.float32(wmy),mz0-np.float32(wmz),pixel)
    g0=(vp0-vm0)/sp0

    px1=ox+s01;py1=oy+s11;pz1=oz+s21
    wpx=_fast_floor32(px1);wpy=_fast_floor32(py1);wpz=_fast_floor32(pz1)
    xp0=bx+wpx;yp0=by+wpy;zp0=bz+wpz
    vp1=_interpolate_axes32(data,xp0,xp0+1,yp0,yp0+1,zp0,zp0+1,
                            px1-np.float32(wpx),py1-np.float32(wpy),pz1-np.float32(wpz),pixel)
    mx1=ox-s01;my1=oy-s11;mz1=oz-s21
    wmx=_fast_floor32(mx1);wmy=_fast_floor32(my1);wmz=_fast_floor32(mz1)
    xm0=bx+wmx;ym0=by+wmy;zm0=bz+wmz
    vm1=_interpolate_axes32(data,xm0,xm0+1,ym0,ym0+1,zm0,zm0+1,
                            mx1-np.float32(wmx),my1-np.float32(wmy),mz1-np.float32(wmz),pixel)
    g1=(vp1-vm1)/sp1

    px2=ox+s02;py2=oy+s12;pz2=oz+s22
    wpx=_fast_floor32(px2);wpy=_fast_floor32(py2);wpz=_fast_floor32(pz2)
    xp0=bx+wpx;yp0=by+wpy;zp0=bz+wpz
    vp2=_interpolate_axes32(data,xp0,xp0+1,yp0,yp0+1,zp0,zp0+1,
                            px2-np.float32(wpx),py2-np.float32(wpy),pz2-np.float32(wpz),pixel)
    mx2=ox-s02;my2=oy-s12;mz2=oz-s22
    wmx=_fast_floor32(mx2);wmy=_fast_floor32(my2);wmz=_fast_floor32(mz2)
    xm0=bx+wmx;ym0=by+wmy;zm0=bz+wmz
    vm2=_interpolate_axes32(data,xm0,xm0+1,ym0,ym0+1,zm0,zm0+1,
                            mx2-np.float32(wmx),my2-np.float32(wmy),mz2-np.float32(wmz),pixel)
    g2=(vp2-vm2)/sp2
    return g0,g1,g2


@njit(cache=True,fastmath=False,inline='always',error_model='numpy')
def _parzen_deriv_add32(pixel,width,normalized_min,bins,fb,zero_derivative,
                        parameters,parameter_vector_end,intensity,
                        joint,joint_correction,counts,derivative,derivative_correction):
    term=pixel/width-normalized_min
    moving_bin=min(max(int(term),2),bins-3);fraction=term-np.float32(moving_bin)
    counts[fb]+=1
    weights=parzen_add4(joint,joint_correction,fb,moving_bin,fraction)
    if not zero_derivative:
        if parameters==12:
            derivative_add_slots4_p12(derivative,derivative_correction,intensity,fb,moving_bin,
                                      weights[0],weights[1],weights[2],weights[3])
        elif parameters==6:
            derivative_add_slots4_p6(derivative,derivative_correction,intensity,fb,moving_bin,
                                     weights[0],weights[1],weights[2],weights[3])
        else:
            for slot in literal_unroll((0,1,2,3)):
                j=moving_bin-1+slot
                weight=weights[slot]
                for p in range(0,parameter_vector_end,4):
                    derivative_add4(derivative,derivative_correction,intensity,fb,j,p,weight)
                for p in range(parameter_vector_end,parameters):
                    derivative[fb,j,p],derivative_correction[fb,j,p]=add32(
                        derivative[fb,j,p],derivative_correction[fb,j,p],intensity[p]*weight)


@njit(cache=True,fastmath=False,inline='always')
def _jacobian_generic32(parameters,planned,jacobian_plan,linear_derivatives,translation_derivatives,
                        gradient,local,intensity):
    bad=False
    for p in range(parameters):
        kind=jacobian_plan[p,0]
        if planned and kind==1:
            total=gradient[jacobian_plan[p,1]]*local[jacobian_plan[p,2]]
        elif planned and kind==2:
            total=gradient[jacobian_plan[p,1]]
        elif planned and kind==3:
            column=jacobian_plan[p,2]
            coordinate=local[column]
            total=ZERO
            for c in range(3):
                spatial=fma32(linear_derivatives[p,c,column],coordinate,ZERO)
                total=fma32(gradient[c],spatial,total)
        elif planned and kind==4:
            total=ZERO
            for c in range(3):
                total=fma32(gradient[c],translation_derivatives[p,c],total)
        else:
            total=ZERO
            for c in range(3):
                spatial=translation_derivatives[p,c]
                for j in range(3):spatial=fma32(linear_derivatives[p,c,j],local[j],spatial)
                total=fma32(gradient[c],spatial,total)
        intensity[p]=total
        if not np.isfinite(total):bad=True
    return bad


@njit(cache=True,fastmath=False)
def _safe_coefficients(linear_derivatives,translation_derivatives):
    for p in range(linear_derivatives.shape[0]):
        for c in range(3):
            if not np.isfinite(translation_derivatives[p,c]) or abs(translation_derivatives[p,c])>_SAFE_BOUND:
                return False
            for j in range(3):
                if not np.isfinite(linear_derivatives[p,c,j]) or abs(linear_derivatives[p,c,j])>_SAFE_BOUND:
                    return False
    return True


@njit(cache=True,fastmath=False)
def _jacobian_plan32(linear_derivatives,translation_derivatives):
    """Recognize exact coordinate bases once per evaluation, in any order.

    Rows are (kind, component, coordinate): kinds 1/2 are unit linear and
    translation bases, kind 3 is one linear column, kind 4 is a translation
    vector, and kind 0 is generic.
    The plan is only a structural hint; per-sample finite/bounded guards in
    the chunk preserve the full expression for unsafe arithmetic.
    """
    plan=np.zeros((linear_derivatives.shape[0],3),np.int32)
    for p in range(linear_derivatives.shape[0]):
        linear_count=translation_count=0
        columns=0
        linear_unit=translation_unit=True
        linear_component=linear_coordinate=translation_component=0
        for c in range(3):
            value=translation_derivatives[p,c]
            if value!=ZERO:
                translation_count+=1;translation_component=c
                if value!=ONE:translation_unit=False
            for j in range(3):
                value=linear_derivatives[p,c,j]
                if value!=ZERO:
                    linear_count+=1;linear_component=c;linear_coordinate=j
                    columns|=1<<j
                    if value!=ONE:linear_unit=False
        if linear_count==1 and linear_unit and translation_count==0:
            plan[p,0]=1;plan[p,1]=linear_component;plan[p,2]=linear_coordinate
        elif linear_count==0 and translation_count==1 and translation_unit:
            plan[p,0]=2;plan[p,1]=translation_component
        elif translation_count==0 and columns in (1,2,4):
            plan[p,0]=3;plan[p,2]=0 if columns==1 else (1 if columns==2 else 2)
        elif linear_count==0:
            plan[p,0]=4
    return plan


@njit(cache=True,fastmath=False)
def _all_local_safe(points,local_linear,local_offset,local_center,points_are_integer):
    if not points_are_integer:
        return False
    # Check finite/bounded local offsets against safe bound for integer point grids.
    for c in range(3):
        if not np.isfinite(local_offset[c]) or abs(local_offset[c])>np.float32(1e7):
            return False
        if not np.isfinite(local_center[c]) or abs(local_center[c])>np.float32(1e7):
            return False
        for j in range(3):
            if not np.isfinite(local_linear[c,j]) or abs(local_linear[c,j])>np.float32(1e3):
                return False
    n=points.shape[0]
    if n>0:
        for idx in (0,n-1):
            for j in range(3):
                if not np.isfinite(points[idx,j]) or abs(points[idx,j])>np.float32(1e4):
                    return False
    return True


@njit(cache=True,fastmath=False,error_model='numpy')
def _chunk(data,points,fixed_bins,integer_linear,residual_linear,integer_offset,
           residual_offset,origin,bins,minimum,maximum,width,normalized_min,
           shift,spacing,local_linear,local_offset,local_center,linear_derivatives,
           translation_derivatives,jacobian_plan,points_are_integer,use_dense,dnz,dny,dnx,
           safe_coefficients,all_local_safe,start,end,joint,joint_correction,counts,derivative,
           derivative_correction,zero_support,zero_in_range,zero_mbin,zero_weights):
    joint.fill(ZERO);joint_correction.fill(ZERO);counts.fill(0)
    derivative.fill(ZERO);derivative_correction.fill(ZERO)
    zero_counts=np.zeros(bins,np.int64)
    has_zero=zero_support.size>0
    fast_zero=has_zero and safe_coefficients and all_local_safe
    nz,ny,nx=data.shape
    base=np.empty(3,np.int32);offset=np.empty(3,np.float32)
    batch_bases=np.empty((3,4),np.int32);batch_offsets=np.empty((3,4),np.float32)
    point_vector_end=end-(end-start)%4
    gradient=np.empty(3,np.float32);local=np.empty(3,np.float32)
    intensity=np.empty(linear_derivatives.shape[0],np.float32)
    geometric=valid=0;bad=False
    parameters=linear_derivatives.shape[0]
    parameter_vector_end=(parameters//4)*4
    is_affine_plan=False
    if parameters==12:
        ok=True
        for p in range(9):
            if jacobian_plan[p,0]!=1 or jacobian_plan[p,1]!=(p//3) or jacobian_plan[p,2]!=(p%3):
                ok=False;break
        if ok:
            for p in range(9,12):
                if jacobian_plan[p,0]!=2 or jacobian_plan[p,1]!=(p-9):
                    ok=False;break
        is_affine_plan=ok
    is_rigid_unit_t=(
        parameters==6
        and jacobian_plan[3,0]==2 and jacobian_plan[3,1]==0
        and jacobian_plan[4,0]==2 and jacobian_plan[4,1]==1
        and jacobian_plan[5,0]==2 and jacobian_plan[5,1]==2
    )
    if use_dense:
        ox=int(origin[0]);oy=int(origin[1]);oz=int(origin[2])
        il00,il01,il02=integer_linear[0,0],integer_linear[0,1],integer_linear[0,2]
        il10,il11,il12=integer_linear[1,0],integer_linear[1,1],integer_linear[1,2]
        il20,il21,il22=integer_linear[2,0],integer_linear[2,1],integer_linear[2,2]
        rl00,rl01,rl02=residual_linear[0,0],residual_linear[0,1],residual_linear[0,2]
        rl10,rl11,rl12=residual_linear[1,0],residual_linear[1,1],residual_linear[1,2]
        rl20,rl21,rl22=residual_linear[2,0],residual_linear[2,1],residual_linear[2,2]
        io0,io1,io2=integer_offset[0],integer_offset[1],integer_offset[2]
        ro0,ro1,ro2=residual_offset[0],residual_offset[1],residual_offset[2]
        ll00,ll01,ll02=local_linear[0,0],local_linear[0,1],local_linear[0,2]
        ll10,ll11,ll12=local_linear[1,0],local_linear[1,1],local_linear[1,2]
        ll20,ll21,ll22=local_linear[2,0],local_linear[2,1],local_linear[2,2]
        lo0,lo1,lo2=local_offset[0],local_offset[1],local_offset[2]
        lc0,lc1,lc2=local_center[0],local_center[1],local_center[2]
        s00,s10,s20=shift[0,0],shift[1,0],shift[2,0]
        s01,s11,s21=shift[0,1],shift[1,1],shift[2,1]
        s02,s12,s22=shift[0,2],shift[1,2],shift[2,2]
        sp0,sp1,sp2=spacing[0],spacing[1],spacing[2]
        shift_finite=(np.isfinite(s00) and np.isfinite(s10) and np.isfinite(s20)
                      and np.isfinite(s01) and np.isfinite(s11) and np.isfinite(s21)
                      and np.isfinite(s02) and np.isfinite(s12) and np.isfinite(s22))
        mx=ny+nx;my=mx;mz=mx
        if shift_finite:
            sx_lim=max(abs(s00),max(abs(s01),abs(s02)))
            sy_lim=max(abs(s10),max(abs(s11),abs(s12)))
            sz_lim=max(abs(s20),max(abs(s21),abs(s22)))
            if sx_lim<=np.float32(32.0) and sy_lim<=np.float32(32.0) and sz_lim<=np.float32(32.0):
                mx=int(np.ceil(sx_lim))+2
                my=int(np.ceil(sy_lim))+2
                mz=int(np.ceil(sz_lim))+2
        n=start
        plane=dny*dnx
        while n<end:
            z=n//plane
            rem=n-z*plane
            y=rem//dnx
            x0=rem-y*dnx
            seg_len=min(dnx-x0,end-n)
            x1=x0+seg_len
            q1=y-oy;q2=z-oz
            fq1=np.float32(q1);fq2=np.float32(q2)
            rb0=io0+il01*q1+il02*q2;rb1=io1+il11*q1+il12*q2;rb2=io2+il21*q1+il22*q2
            rv0=fma32(rl02,fq2,fma32(rl01,fq1,ro0))
            rv1=fma32(rl12,fq2,fma32(rl11,fq1,ro1))
            rv2=fma32(rl22,fq2,fma32(rl21,fq1,ro2))
            dy_l=np.float32(y)-lc1;dz_l=np.float32(z)-lc2
            rl_l0=lo0+ll01*dy_l+ll02*dz_l
            rl_l1=lo1+ll11*dy_l+ll12*dz_l
            rl_l2=lo2+ll21*dy_l+ll22*dz_l
            q0_a=x0-ox;fq0_a=np.float32(q0_a)
            q0_b=(x1-1)-ox;fq0_b=np.float32(q0_b)
            ox_a=fma32(rl00,fq0_a,rv0);oy_a=fma32(rl10,fq0_a,rv1);oz_a=fma32(rl20,fq0_a,rv2)
            ox_b=fma32(rl00,fq0_b,rv0);oy_b=fma32(rl10,fq0_b,rv1);oz_b=fma32(rl20,fq0_b,rv2)
            dx_la=np.float32(x0)-lc0;dx_lb=np.float32(x1-1)-lc0
            l0_a=rl_l0+ll00*dx_la;l1_a=rl_l1+ll10*dx_la;l2_a=rl_l2+ll20*dx_la
            l0_b=rl_l0+ll00*dx_lb;l1_b=rl_l1+ll10*dx_lb;l2_b=rl_l2+ll20*dx_lb
            row_bounded_local=(
                safe_coefficients
                and np.isfinite(l0_a) and abs(l0_a)<=_SAFE_BOUND
                and np.isfinite(l1_a) and abs(l1_a)<=_SAFE_BOUND
                and np.isfinite(l2_a) and abs(l2_a)<=_SAFE_BOUND
                and np.isfinite(l0_b) and abs(l0_b)<=_SAFE_BOUND
                and np.isfinite(l1_b) and abs(l1_b)<=_SAFE_BOUND
                and np.isfinite(l2_b) and abs(l2_b)<=_SAFE_BOUND
            )
            interior=False
            if (seg_len>=4 and shift_finite and (not has_zero or fast_zero)
                    and mx<=32 and my<=32 and mz<=32
                    and np.isfinite(ox_a) and np.isfinite(oy_a) and np.isfinite(oz_a)
                    and np.isfinite(ox_b) and np.isfinite(oy_b) and np.isfinite(oz_b)
                    and abs(ox_a)<=4194304.0 and abs(oy_a)<=4194304.0 and abs(oz_a)<=4194304.0
                    and abs(ox_b)<=4194304.0 and abs(oy_b)<=4194304.0 and abs(oz_b)<=4194304.0):
                ixa=rb0+il00*q0_a+int(np.floor(ox_a))
                iya=rb1+il10*q0_a+int(np.floor(oy_a))
                iza=rb2+il20*q0_a+int(np.floor(oz_a))
                ixb=rb0+il00*q0_b+int(np.floor(ox_b))
                iyb=rb1+il10*q0_b+int(np.floor(oy_b))
                izb=rb2+il20*q0_b+int(np.floor(oz_b))
                interior=(mx<=ixa<=nx-2-mx and mx<=ixb<=nx-2-mx
                          and my<=iya<=ny-2-my and my<=iyb<=ny-2-my
                          and mz<=iza<=nz-2-mz and mz<=izb<=nz-2-mz)
            cur_n=n
            if interior:
                for x in range(x0,x1):
                    q0=x-ox;fq0=np.float32(q0)
                    bx=rb0+il00*q0;by=rb1+il10*q0;bz=rb2+il20*q0
                    ox_=fma32(rl00,fq0,rv0)
                    oy_=fma32(rl10,fq0,rv1)
                    oz_=fma32(rl20,fq0,rv2)
                    wx=_fast_floor32(ox_);wy=_fast_floor32(oy_);wz=_fast_floor32(oz_)
                    ix=bx+wx;iy=by+wy;iz=bz+wz
                    fb=int(fixed_bins[cur_n])
                    cur_n+=1
                    if fast_zero and zero_support[iz,iy,ix]:
                        geometric+=1
                        if zero_in_range:
                            zero_counts[fb]+=1
                            valid+=1
                        continue
                    pixel=_interpolate_interior_noanchor32(data,ix,iy,iz,
                                                           ox_-np.float32(wx),oy_-np.float32(wy),oz_-np.float32(wz))
                    geometric+=1
                    if pixel<minimum or pixel>maximum:
                        continue
                    g0,g1,g2=_gradient_interior32(data,bx,by,bz,ox_,oy_,oz_,pixel,
                                                  s00,s10,s20,s01,s11,s21,s02,s12,s22,sp0,sp1,sp2)
                    if g0==ZERO and g1==ZERO and g2==ZERO and safe_coefficients and row_bounded_local:
                        zero_derivative=True
                    else:
                        dx_l=np.float32(x)-lc0
                        l0=rl_l0+ll00*dx_l;l1=rl_l1+ll10*dx_l;l2=rl_l2+ll20*dx_l
                        bounded_local=(row_bounded_local or (
                            np.isfinite(l0) and abs(l0)<=_SAFE_BOUND
                            and np.isfinite(l1) and abs(l1)<=_SAFE_BOUND
                            and np.isfinite(l2) and abs(l2)<=_SAFE_BOUND))
                        zero_derivative=(g0==ZERO and g1==ZERO and g2==ZERO
                                         and safe_coefficients and bounded_local)
                        if not zero_derivative:
                            planned=(safe_coefficients and bounded_local and
                                     np.isfinite(g0) and np.isfinite(g1) and np.isfinite(g2))
                            if planned and is_affine_plan:
                                intensity[0]=g0*l0;intensity[1]=g0*l1;intensity[2]=g0*l2
                                intensity[3]=g1*l0;intensity[4]=g1*l1;intensity[5]=g1*l2
                                intensity[6]=g2*l0;intensity[7]=g2*l1;intensity[8]=g2*l2
                                intensity[9]=g0;intensity[10]=g1;intensity[11]=g2
                                if not (abs(g0)<np.float32(1e29) and abs(g1)<np.float32(1e29) and abs(g2)<np.float32(1e29)):
                                    for p in range(12):
                                        if not np.isfinite(intensity[p]):bad=True
                            elif planned and is_rigid_unit_t:
                                gradient[0]=g0;gradient[1]=g1;gradient[2]=g2
                                local[0]=l0;local[1]=l1;local[2]=l2
                                for p in range(3):
                                    total=ZERO
                                    for c in range(3):
                                        spatial=fma32(linear_derivatives[p,c,0],l0,translation_derivatives[p,c])
                                        spatial=fma32(linear_derivatives[p,c,1],l1,spatial)
                                        spatial=fma32(linear_derivatives[p,c,2],l2,spatial)
                                        total=fma32(gradient[c],spatial,total)
                                    intensity[p]=total
                                    if not np.isfinite(total):bad=True
                                intensity[3]=g0;intensity[4]=g1;intensity[5]=g2
                                if not (np.isfinite(g0) and np.isfinite(g1) and np.isfinite(g2)):
                                    bad=True
                            else:
                                gradient[0]=g0;gradient[1]=g1;gradient[2]=g2
                                local[0]=l0;local[1]=l1;local[2]=l2
                                bad|=_jacobian_generic32(parameters,planned,jacobian_plan,linear_derivatives,
                                                          translation_derivatives,gradient,local,intensity)
                    _parzen_deriv_add32(pixel,width,normalized_min,bins,fb,zero_derivative,
                                        parameters,parameter_vector_end,intensity,
                                        joint,joint_correction,counts,derivative,derivative_correction)
                    valid+=1
            else:
                for x in range(x0,x1):
                    q0=x-ox;fq0=np.float32(q0)
                    base[0]=rb0+il00*q0;base[1]=rb1+il10*q0;base[2]=rb2+il20*q0
                    offset[0]=fma32(rl00,fq0,rv0)
                    offset[1]=fma32(rl10,fq0,rv1)
                    offset[2]=fma32(rl20,fq0,rv2)
                    dx_l=np.float32(x)-lc0
                    fb=int(fixed_bins[cur_n])
                    cur_n+=1
                    if fast_zero:
                        bx=base[0]+int(np.floor(offset[0]))
                        by=base[1]+int(np.floor(offset[1]))
                        bz=base[2]+int(np.floor(offset[2]))
                        if 0<=bx<nx-1 and 0<=by<ny-1 and 0<=bz<nz-1 and zero_support[bz,by,bx]:
                            geometric+=1
                            if zero_in_range:
                                zero_counts[fb]+=1
                                valid+=1
                            continue
                    pixel,inside=_sample_inside32(data,base,offset)
                    if not inside:continue
                    geometric+=1
                    if pixel<minimum or pixel>maximum:continue
                    known_zero=False
                    if has_zero:
                        xx=min(max(base[0]+int(np.floor(offset[0])),0),nx-1)
                        yy=min(max(base[1]+int(np.floor(offset[1])),0),ny-1)
                        zz=min(max(base[2]+int(np.floor(offset[2])),0),nz-1)
                        known_zero=zero_support[zz,yy,xx]
                    if known_zero:
                        gradient.fill(ZERO)
                    else:
                        _gradient(data,base,offset,pixel,shift,spacing,gradient)
                    local[0]=rl_l0+ll00*dx_l
                    local[1]=rl_l1+ll10*dx_l
                    local[2]=rl_l2+ll20*dx_l
                    bounded_local=(row_bounded_local or (
                        np.isfinite(local[0]) and abs(local[0])<=_SAFE_BOUND
                        and np.isfinite(local[1]) and abs(local[1])<=_SAFE_BOUND
                        and np.isfinite(local[2]) and abs(local[2])<=_SAFE_BOUND))
                    zero_derivative=(gradient[0]==ZERO and gradient[1]==ZERO and gradient[2]==ZERO
                                     and safe_coefficients and bounded_local)
                    if not zero_derivative:
                        planned=(safe_coefficients and bounded_local and
                                 np.isfinite(gradient[0]) and np.isfinite(gradient[1]) and
                                 np.isfinite(gradient[2]))
                        bad|=_jacobian_generic32(parameters,planned,jacobian_plan,linear_derivatives,
                                                  translation_derivatives,gradient,local,intensity)
                    _parzen_deriv_add32(pixel,width,normalized_min,bins,fb,zero_derivative,
                                        parameters,parameter_vector_end,intensity,
                                        joint,joint_correction,counts,derivative,derivative_correction)
                    valid+=1
            n+=seg_len
    else:
        for n in range(start,end):
            if points_are_integer:
                if points_are_integer==2 and n<point_vector_end:
                    lane=(n-start)%4
                    if lane==0:
                        map_integer4(points,n,integer_linear,residual_linear,integer_offset,
                                     residual_offset,origin,batch_bases,batch_offsets)
                    for c in range(3):base[c]=batch_bases[c,lane];offset[c]=batch_offsets[c,lane]
                else:
                    _local_affine_integer_point32(points,n,integer_linear,residual_linear,
                        integer_offset,residual_offset,origin,base,offset)
            else:
                _map_general(points,n,integer_linear,residual_linear,integer_offset,
                    residual_offset,origin,base,offset)
            if fast_zero:
                bx=base[0]+int(np.floor(offset[0]))
                by=base[1]+int(np.floor(offset[1]))
                bz=base[2]+int(np.floor(offset[2]))
                if 0<=bx<nx-1 and 0<=by<ny-1 and 0<=bz<nz-1 and zero_support[bz,by,bx]:
                    geometric+=1
                    if zero_in_range:
                        zero_counts[int(fixed_bins[n])]+=1
                        valid+=1
                    continue
            pixel,inside=_sample_inside32(data,base,offset)
            if not inside:continue
            geometric+=1
            # Match the existing FP32 path: out-of-range intensity samples never
            # contribute a derivative PDF and need no gradient/Jacobian work.
            if pixel<minimum or pixel>maximum:continue
            known_zero=False
            if has_zero:
                xx=min(max(base[0]+int(np.floor(offset[0])),0),nx-1)
                yy=min(max(base[1]+int(np.floor(offset[1])),0),ny-1)
                zz=min(max(base[2]+int(np.floor(offset[2])),0),nz-1)
                known_zero=zero_support[zz,yy,xx]
            if known_zero:
                gradient.fill(ZERO)
            else:
                _gradient(data,base,offset,pixel,shift,spacing,gradient)
            bounded_local=True
            for c in range(3):
                value=local_offset[c]
                # This local physical coordinate uses the half-voxel centre, not
                # the integer floor centre used by the sampling decomposition.
                for j in range(3):value+=local_linear[c,j]*(points[n,j]-local_center[j])
                local[c]=value
                if not np.isfinite(value) or abs(value)>_SAFE_BOUND:bounded_local=False
            zero_derivative=(gradient[0]==ZERO and gradient[1]==ZERO and gradient[2]==ZERO
                             and safe_coefficients and bounded_local)
            if not zero_derivative:
                # A nonselected infinite gradient still contributes 0*inf in the
                # full Jacobian expression. Do not hide it with a basis shortcut.
                planned=(safe_coefficients and bounded_local and
                         np.isfinite(gradient[0]) and np.isfinite(gradient[1]) and
                         np.isfinite(gradient[2]))
                bad|=_jacobian_generic32(parameters,planned,jacobian_plan,linear_derivatives,
                                          translation_derivatives,gradient,local,intensity)
            _parzen_deriv_add32(pixel,width,normalized_min,bins,int(fixed_bins[n]),zero_derivative,
                                parameters,parameter_vector_end,intensity,
                                joint,joint_correction,counts,derivative,derivative_correction)
            valid+=1
    if fast_zero and zero_in_range:
        for fb in range(bins):
            zc=zero_counts[fb]
            if zc>0:
                counts[fb]+=zc
                cnt_f=np.float32(zc)
                for slot in range(4):
                    j=zero_mbin-1+slot
                    joint[fb,j],joint_correction[fb,j]=add32(
                        joint[fb,j],joint_correction[fb,j],cnt_f*zero_weights[slot])
    return valid,geometric,bad


@njit(cache=True,fastmath=False,inline='always',error_model='numpy')
def _bspline_val_and_deriv4_32(f):
    omf=_ONE-f
    f2=f*f
    omf2=omf*omf
    w0=(omf2*omf)*_INV6
    w1=fma32(f2,fma32(_THREE,f,-_SIX),_FOUR)*_INV6
    w2=fma32(omf2,fma32(_THREE,omf,-_SIX),_FOUR)*_INV6
    w3=(f2*f)*_INV6
    dw0=_HALF*omf2
    dw1=fma32(-_ONE_HALF,f2,_TWO*f)
    dw2=fma32(_ONE_HALF,omf2,-_TWO*omf)
    dw3=-_HALF*f2
    return w0,w1,w2,w3,dw0,dw1,dw2,dw3


@njit(cache=True,fastmath=False,inline='always',error_model='numpy')
def _gradient_flat_interior32(data_flat,stride_z,stride_y,p_c,ox,oy,oz,
                              s00,s10,s20,s01,s11,s21,s02,s12,s22,
                              inv_sp0,inv_sp1,inv_sp2):
    px0=ox+s00;py0=oy+s10;pz0=oz+s20
    wpx=_fast_floor32(px0);wpy=_fast_floor32(py0);wpz=_fast_floor32(pz0)
    vp0=_interpolate_idx_interior32(data_flat,p_c+wpz*stride_z+wpy*stride_y+wpx,stride_z,stride_y,
                                    px0-np.float32(wpx),py0-np.float32(wpy),pz0-np.float32(wpz))
    mx0=ox-s00;my0=oy-s10;mz0=oz-s20
    wmx=_fast_floor32(mx0);wmy=_fast_floor32(my0);wmz=_fast_floor32(mz0)
    vm0=_interpolate_idx_interior32(data_flat,p_c+wmz*stride_z+wmy*stride_y+wmx,stride_z,stride_y,
                                    mx0-np.float32(wmx),my0-np.float32(wmy),mz0-np.float32(wmz))
    g0=(vp0-vm0)*inv_sp0

    px1=ox+s01;py1=oy+s11;pz1=oz+s21
    wpx=_fast_floor32(px1);wpy=_fast_floor32(py1);wpz=_fast_floor32(pz1)
    vp1=_interpolate_idx_interior32(data_flat,p_c+wpz*stride_z+wpy*stride_y+wpx,stride_z,stride_y,
                                    px1-np.float32(wpx),py1-np.float32(wpy),pz1-np.float32(wpz))
    mx1=ox-s01;my1=oy-s11;mz1=oz-s21
    wmx=_fast_floor32(mx1);wmy=_fast_floor32(my1);wmz=_fast_floor32(mz1)
    vm1=_interpolate_idx_interior32(data_flat,p_c+wmz*stride_z+wmy*stride_y+wmx,stride_z,stride_y,
                                    mx1-np.float32(wmx),my1-np.float32(wmy),mz1-np.float32(wmz))
    g1=(vp1-vm1)*inv_sp1

    px2=ox+s02;py2=oy+s12;pz2=oz+s22
    wpx=_fast_floor32(px2);wpy=_fast_floor32(py2);wpz=_fast_floor32(pz2)
    vp2=_interpolate_idx_interior32(data_flat,p_c+wpz*stride_z+wpy*stride_y+wpx,stride_z,stride_y,
                                    px2-np.float32(wpx),py2-np.float32(wpy),pz2-np.float32(wpz))
    mx2=ox-s02;my2=oy-s12;mz2=oz-s22
    wmx=_fast_floor32(mx2);wmy=_fast_floor32(my2);wmz=_fast_floor32(mz2)
    vm2=_interpolate_idx_interior32(data_flat,p_c+wmz*stride_z+wmy*stride_y+wmx,stride_z,stride_y,
                                    mx2-np.float32(wmx),my2-np.float32(wmy),mz2-np.float32(wmz))
    g2=(vp2-vm2)*inv_sp2
    return g0,g1,g2


@njit(cache=True,fastmath=False,inline='always',error_model='numpy')
def _gradient_flat_anchor32(data_flat,stride_z,stride_y,p_c,ox,oy,oz,anchor,
                            s00,s10,s20,s01,s11,s21,s02,s12,s22,
                            inv_sp0,inv_sp1,inv_sp2):
    px0=ox+s00;py0=oy+s10;pz0=oz+s20
    wpx=_fast_floor32(px0);wpy=_fast_floor32(py0);wpz=_fast_floor32(pz0)
    vp0=_interpolate_idx_anchor32(data_flat,p_c+wpz*stride_z+wpy*stride_y+wpx,stride_z,stride_y,
                                  px0-np.float32(wpx),py0-np.float32(wpy),pz0-np.float32(wpz),anchor)
    mx0=ox-s00;my0=oy-s10;mz0=oz-s20
    wmx=_fast_floor32(mx0);wmy=_fast_floor32(my0);wmz=_fast_floor32(mz0)
    vm0=_interpolate_idx_anchor32(data_flat,p_c+wmz*stride_z+wmy*stride_y+wmx,stride_z,stride_y,
                                  mx0-np.float32(wmx),my0-np.float32(wmy),mz0-np.float32(wmz),anchor)
    g0=(vp0-vm0)*inv_sp0

    px1=ox+s01;py1=oy+s11;pz1=oz+s21
    wpx=_fast_floor32(px1);wpy=_fast_floor32(py1);wpz=_fast_floor32(pz1)
    vp1=_interpolate_idx_anchor32(data_flat,p_c+wpz*stride_z+wpy*stride_y+wpx,stride_z,stride_y,
                                  px1-np.float32(wpx),py1-np.float32(wpy),pz1-np.float32(wpz),anchor)
    mx1=ox-s01;my1=oy-s11;mz1=oz-s21
    wmx=_fast_floor32(mx1);wmy=_fast_floor32(my1);wmz=_fast_floor32(mz1)
    vm1=_interpolate_idx_anchor32(data_flat,p_c+wmz*stride_z+wmy*stride_y+wmx,stride_z,stride_y,
                                  mx1-np.float32(wmx),my1-np.float32(wmy),mz1-np.float32(wmz),anchor)
    g1=(vp1-vm1)*inv_sp1

    px2=ox+s02;py2=oy+s12;pz2=oz+s22
    wpx=_fast_floor32(px2);wpy=_fast_floor32(py2);wpz=_fast_floor32(pz2)
    vp2=_interpolate_idx_anchor32(data_flat,p_c+wpz*stride_z+wpy*stride_y+wpx,stride_z,stride_y,
                                  px2-np.float32(wpx),py2-np.float32(wpy),pz2-np.float32(wpz),anchor)
    mx2=ox-s02;my2=oy-s12;mz2=oz-s22
    wmx=_fast_floor32(mx2);wmy=_fast_floor32(my2);wmz=_fast_floor32(mz2)
    vm2=_interpolate_idx_anchor32(data_flat,p_c+wmz*stride_z+wmy*stride_y+wmx,stride_z,stride_y,
                                  mx2-np.float32(wmx),my2-np.float32(wmy),mz2-np.float32(wmz),anchor)
    g2=(vp2-vm2)*inv_sp2
    return g0,g1,g2


@njit(cache=True,fastmath=False,inline='always')
def _flush_deriv_tile32(touched,bins,parameters,tile_joint,tile_deriv,
                        partial_joint,partial_joint_correction,
                        partial_derivative,partial_derivative_correction):
    mask=touched
    fb=0
    if ((bins*parameters)&3)==0 and (bins&3)==0:
        while mask!=np.uint64(0):
            if (mask&np.uint64(1))!=np.uint64(0):
                flush_kahan_row2d_f32(partial_joint,partial_joint_correction,tile_joint,fb)
                flush_kahan_row3d_f32(partial_derivative,partial_derivative_correction,tile_deriv,fb)
            mask>>=np.uint64(1)
            fb+=1
    else:
        while mask!=np.uint64(0):
            if (mask&np.uint64(1))!=np.uint64(0):
                for j in range(bins):
                    vj=tile_joint[fb,j]
                    if vj!=ZERO:
                        partial_joint[fb,j],partial_joint_correction[fb,j]=add32(
                            partial_joint[fb,j],partial_joint_correction[fb,j],vj)
                        tile_joint[fb,j]=ZERO
                        for p in range(parameters):
                            vd=tile_deriv[fb,j,p]
                            if vd!=ZERO:
                                partial_derivative[fb,j,p],partial_derivative_correction[fb,j,p]=add32(
                                    partial_derivative[fb,j,p],partial_derivative_correction[fb,j,p],vd)
                                tile_deriv[fb,j,p]=ZERO
            mask>>=np.uint64(1)
            fb+=1


@njit(cache=True,fastmath=False,inline='always',error_model='numpy')
def _parzen_deriv_plain32(pixel,inv_width,normalized_min,bins,fb,zero_derivative,
                          parameters,intensity,tile_joint,tile_deriv,counts):
    term=pixel*inv_width-normalized_min
    mbin=min(max(int(term),2),bins-3)
    f=term-np.float32(mbin)
    counts[fb]+=1
    if ZERO<=f<_ONE:
        w0,w1,w2,w3,dw0,dw1,dw2,dw3=_bspline_val_and_deriv4_32(f)
        parzen_value_add4_plain(tile_joint,fb,mbin,w0,w1,w2,w3)
        if not zero_derivative:
            if parameters==12:
                derivative_add_slots4_p12_plain(tile_deriv,intensity,fb,mbin,dw0,dw1,dw2,dw3)
            elif parameters==6:
                derivative_add_slots4_p6_plain(tile_deriv,intensity,fb,mbin,dw0,dw1,dw2,dw3)
            else:
                pve=(parameters//4)*4
                for slot,dw in ((0,dw0),(1,dw1),(2,dw2),(3,dw3)):
                    j=mbin-1+slot
                    for p in range(0,pve,4):
                        derivative_add4_plain(tile_deriv,intensity,fb,j,p,dw)
                    for p in range(pve,parameters):
                        tile_deriv[fb,j,p]=fma32(intensity[p],dw,tile_deriv[fb,j,p])
    else:
        for slot in range(4):
            arg=np.float32(slot-1)-f
            a=abs(arg)
            if a<_ONE:
                w=fma32(a*a,fma32(_THREE,a,-_SIX),_FOUR)*_INV6
                sgn=_ONE if arg>=ZERO else -_ONE
                dw=sgn*a*fma32(_ONE_HALF,a,-_TWO)
            elif a<_TWO:
                t=_TWO-a
                w=(t*t*t)*_INV6
                sgn=_ONE if arg>=ZERO else -_ONE
                dw=-_HALF*sgn*t*t
            else:
                w=ZERO;dw=ZERO
            j=mbin-1+slot
            tile_joint[fb,j]+=w
            if not zero_derivative:
                for p in range(parameters):
                    tile_deriv[fb,j,p]=fma32(intensity[p],dw,tile_deriv[fb,j,p])


@njit(cache=True,fastmath=False,error_model='numpy')
def _deriv_brick_affine12_32(data_flat,stride_z,stride_y,zero_flat,has_zero,zero_in_range,
                             use_noanchor,fixed_bins,dnx,dny,x0,x1,y0,y1,z0,z1,ox,oy,oz,
                             il00,il01,il02,il10,il11,il12,il20,il21,il22,
                             rl00,rl01,rl02,rl10,rl11,rl12,rl20,rl21,rl22,
                             io0,io1,io2,ro0,ro1,ro2,
                             ll00,ll01,ll02,ll10,ll11,ll12,ll20,ll21,ll22,
                             lo0,lo1,lo2,lc0,lc1,lc2,
                             s00,s10,s20,s01,s11,s21,s02,s12,s22,inv_sp0,inv_sp1,inv_sp2,
                             bins,minimum,maximum,inv_width,normalized_min,
                             intensity,tile_joint,tile_deriv,counts,zero_counts):
    plane=dny*dnx
    step_pc=il20*stride_z+il10*stride_y+il00
    valid=0;bad=False
    touched=np.uint64(0)
    q0_init=x0-ox
    for z in range(z0,z1):
        q2=z-oz;fq2=np.float32(q2)
        zb0=io0+il02*q2;zb1=io1+il12*q2;zb2=io2+il22*q2
        zv0=fma32(rl02,fq2,ro0);zv1=fma32(rl12,fq2,ro1);zv2=fma32(rl22,fq2,ro2)
        dz_l=np.float32(z)-lc2
        zl0=lo0+ll02*dz_l;zl1=lo1+ll12*dz_l;zl2=lo2+ll22*dz_l
        z_off=z*plane
        for y in range(y0,y1):
            q1=y-oy;fq1=np.float32(q1)
            rb0=zb0+il01*q1;rb1=zb1+il11*q1;rb2=zb2+il21*q1
            rv0=fma32(rl01,fq1,zv0);rv1=fma32(rl11,fq1,zv1);rv2=fma32(rl21,fq1,zv2)
            dy_l=np.float32(y)-lc1
            rl_l0=zl0+ll01*dy_l;rl_l1=zl1+ll11*dy_l;rl_l2=zl2+ll21*dy_l
            row_n=z_off+y*dnx
            p_c=(rb2+il20*q0_init)*stride_z+(rb1+il10*q0_init)*stride_y+(rb0+il00*q0_init)
            for x in range(x0,x1):
                fq0=np.float32(x-ox)
                ox_=fma32(rl00,fq0,rv0)
                oy_=fma32(rl10,fq0,rv1)
                oz_=fma32(rl20,fq0,rv2)
                wx=_fast_floor32(ox_);wy=_fast_floor32(oy_);wz=_fast_floor32(oz_)
                pc_cur=p_c
                p_c+=step_pc
                idx00=pc_cur+wz*stride_z+wy*stride_y+wx
                if has_zero and zero_flat[idx00]:
                    if zero_in_range:
                        zero_counts[int(fixed_bins[row_n+x])]+=1
                        valid+=1
                    continue
                if use_noanchor:
                    pixel=_interpolate_idx_interior32(
                        data_flat,idx00,stride_z,stride_y,
                        ox_-np.float32(wx),oy_-np.float32(wy),oz_-np.float32(wz))
                else:
                    pixel=_interpolate_idx_anchor32(
                        data_flat,idx00,stride_z,stride_y,
                        ox_-np.float32(wx),oy_-np.float32(wy),oz_-np.float32(wz),ZERO)
                if pixel<minimum or pixel>maximum:
                    continue
                fb=int(fixed_bins[row_n+x])
                if use_noanchor:
                    g0,g1,g2=_gradient_flat_interior32(
                        data_flat,stride_z,stride_y,pc_cur,ox_,oy_,oz_,
                        s00,s10,s20,s01,s11,s21,s02,s12,s22,inv_sp0,inv_sp1,inv_sp2)
                else:
                    g0,g1,g2=_gradient_flat_anchor32(
                        data_flat,stride_z,stride_y,pc_cur,ox_,oy_,oz_,pixel,
                        s00,s10,s20,s01,s11,s21,s02,s12,s22,inv_sp0,inv_sp1,inv_sp2)
                zero_derivative=(g0==ZERO and g1==ZERO and g2==ZERO)
                if not zero_derivative:
                    dx_l=np.float32(x)-lc0
                    l0=rl_l0+ll00*dx_l;l1=rl_l1+ll10*dx_l;l2=rl_l2+ll20*dx_l
                    intensity[0]=g0*l0;intensity[1]=g0*l1;intensity[2]=g0*l2
                    intensity[3]=g1*l0;intensity[4]=g1*l1;intensity[5]=g1*l2
                    intensity[6]=g2*l0;intensity[7]=g2*l1;intensity[8]=g2*l2
                    intensity[9]=g0;intensity[10]=g1;intensity[11]=g2
                    if not (abs(g0)<np.float32(1e29) and abs(g1)<np.float32(1e29) and abs(g2)<np.float32(1e29)):
                        for p in range(12):
                            if not np.isfinite(intensity[p]):
                                bad=True
                _parzen_deriv_plain32(pixel,inv_width,normalized_min,bins,fb,zero_derivative,
                                      12,intensity,tile_joint,tile_deriv,counts)
                touched|=np.uint64(1)<<np.uint64(fb)
                valid+=1
    return valid,bad,touched


@njit(cache=True,fastmath=False,error_model='numpy')
def _deriv_brick_rigid6_32(data_flat,stride_z,stride_y,zero_flat,has_zero,zero_in_range,
                           use_noanchor,fixed_bins,dnx,dny,x0,x1,y0,y1,z0,z1,ox,oy,oz,
                           il00,il01,il02,il10,il11,il12,il20,il21,il22,
                           rl00,rl01,rl02,rl10,rl11,rl12,rl20,rl21,rl22,
                           io0,io1,io2,ro0,ro1,ro2,
                           ll00,ll01,ll02,ll10,ll11,ll12,ll20,ll21,ll22,
                           lo0,lo1,lo2,lc0,lc1,lc2,
                           s00,s10,s20,s01,s11,s21,s02,s12,s22,inv_sp0,inv_sp1,inv_sp2,
                           linear_derivatives,translation_derivatives,
                           bins,minimum,maximum,inv_width,normalized_min,
                           intensity,tile_joint,tile_deriv,counts,zero_counts):
    a0_00,a0_01,a0_02=linear_derivatives[0,0,0],linear_derivatives[0,0,1],linear_derivatives[0,0,2]
    a0_10,a0_11,a0_12=linear_derivatives[0,1,0],linear_derivatives[0,1,1],linear_derivatives[0,1,2]
    a0_20,a0_21,a0_22=linear_derivatives[0,2,0],linear_derivatives[0,2,1],linear_derivatives[0,2,2]
    t0_0,t0_1,t0_2=translation_derivatives[0,0],translation_derivatives[0,1],translation_derivatives[0,2]
    a1_00,a1_01,a1_02=linear_derivatives[1,0,0],linear_derivatives[1,0,1],linear_derivatives[1,0,2]
    a1_10,a1_11,a1_12=linear_derivatives[1,1,0],linear_derivatives[1,1,1],linear_derivatives[1,1,2]
    a1_20,a1_21,a1_22=linear_derivatives[1,2,0],linear_derivatives[1,2,1],linear_derivatives[1,2,2]
    t1_0,t1_1,t1_2=translation_derivatives[1,0],translation_derivatives[1,1],translation_derivatives[1,2]
    a2_00,a2_01,a2_02=linear_derivatives[2,0,0],linear_derivatives[2,0,1],linear_derivatives[2,0,2]
    a2_10,a2_11,a2_12=linear_derivatives[2,1,0],linear_derivatives[2,1,1],linear_derivatives[2,1,2]
    a2_20,a2_21,a2_22=linear_derivatives[2,2,0],linear_derivatives[2,2,1],linear_derivatives[2,2,2]
    t2_0,t2_1,t2_2=translation_derivatives[2,0],translation_derivatives[2,1],translation_derivatives[2,2]
    plane=dny*dnx
    step_pc=il20*stride_z+il10*stride_y+il00
    valid=0;bad=False
    touched=np.uint64(0)
    q0_init=x0-ox
    for z in range(z0,z1):
        q2=z-oz;fq2=np.float32(q2)
        zb0=io0+il02*q2;zb1=io1+il12*q2;zb2=io2+il22*q2
        zv0=fma32(rl02,fq2,ro0);zv1=fma32(rl12,fq2,ro1);zv2=fma32(rl22,fq2,ro2)
        dz_l=np.float32(z)-lc2
        zl0=lo0+ll02*dz_l;zl1=lo1+ll12*dz_l;zl2=lo2+ll22*dz_l
        z_off=z*plane
        for y in range(y0,y1):
            q1=y-oy;fq1=np.float32(q1)
            rb0=zb0+il01*q1;rb1=zb1+il11*q1;rb2=zb2+il21*q1
            rv0=fma32(rl01,fq1,zv0);rv1=fma32(rl11,fq1,zv1);rv2=fma32(rl21,fq1,zv2)
            dy_l=np.float32(y)-lc1
            rl_l0=zl0+ll01*dy_l;rl_l1=zl1+ll11*dy_l;rl_l2=zl2+ll21*dy_l
            row_n=z_off+y*dnx
            p_c=(rb2+il20*q0_init)*stride_z+(rb1+il10*q0_init)*stride_y+(rb0+il00*q0_init)
            for x in range(x0,x1):
                fq0=np.float32(x-ox)
                ox_=fma32(rl00,fq0,rv0)
                oy_=fma32(rl10,fq0,rv1)
                oz_=fma32(rl20,fq0,rv2)
                wx=_fast_floor32(ox_);wy=_fast_floor32(oy_);wz=_fast_floor32(oz_)
                pc_cur=p_c
                p_c+=step_pc
                idx00=pc_cur+wz*stride_z+wy*stride_y+wx
                if has_zero and zero_flat[idx00]:
                    if zero_in_range:
                        zero_counts[int(fixed_bins[row_n+x])]+=1
                        valid+=1
                    continue
                if use_noanchor:
                    pixel=_interpolate_idx_interior32(
                        data_flat,idx00,stride_z,stride_y,
                        ox_-np.float32(wx),oy_-np.float32(wy),oz_-np.float32(wz))
                else:
                    pixel=_interpolate_idx_anchor32(
                        data_flat,idx00,stride_z,stride_y,
                        ox_-np.float32(wx),oy_-np.float32(wy),oz_-np.float32(wz),ZERO)
                if pixel<minimum or pixel>maximum:
                    continue
                fb=int(fixed_bins[row_n+x])
                if use_noanchor:
                    g0,g1,g2=_gradient_flat_interior32(
                        data_flat,stride_z,stride_y,pc_cur,ox_,oy_,oz_,
                        s00,s10,s20,s01,s11,s21,s02,s12,s22,inv_sp0,inv_sp1,inv_sp2)
                else:
                    g0,g1,g2=_gradient_flat_anchor32(
                        data_flat,stride_z,stride_y,pc_cur,ox_,oy_,oz_,pixel,
                        s00,s10,s20,s01,s11,s21,s02,s12,s22,inv_sp0,inv_sp1,inv_sp2)
                zero_derivative=(g0==ZERO and g1==ZERO and g2==ZERO)
                if not zero_derivative:
                    dx_l=np.float32(x)-lc0
                    l0=rl_l0+ll00*dx_l;l1=rl_l1+ll10*dx_l;l2=rl_l2+ll20*dx_l
                    sp0_=fma32(a0_02,l2,fma32(a0_01,l1,fma32(a0_00,l0,t0_0)))
                    sp1_=fma32(a0_12,l2,fma32(a0_11,l1,fma32(a0_10,l0,t0_1)))
                    sp2_=fma32(a0_22,l2,fma32(a0_21,l1,fma32(a0_20,l0,t0_2)))
                    p0=fma32(g2,sp2_,fma32(g1,sp1_,fma32(g0,sp0_,ZERO)))
                    sp0_=fma32(a1_02,l2,fma32(a1_01,l1,fma32(a1_00,l0,t1_0)))
                    sp1_=fma32(a1_12,l2,fma32(a1_11,l1,fma32(a1_10,l0,t1_1)))
                    sp2_=fma32(a1_22,l2,fma32(a1_21,l1,fma32(a1_20,l0,t1_2)))
                    p1=fma32(g2,sp2_,fma32(g1,sp1_,fma32(g0,sp0_,ZERO)))
                    sp0_=fma32(a2_02,l2,fma32(a2_01,l1,fma32(a2_00,l0,t2_0)))
                    sp1_=fma32(a2_12,l2,fma32(a2_11,l1,fma32(a2_10,l0,t2_1)))
                    sp2_=fma32(a2_22,l2,fma32(a2_21,l1,fma32(a2_20,l0,t2_2)))
                    p2=fma32(g2,sp2_,fma32(g1,sp1_,fma32(g0,sp0_,ZERO)))
                    intensity[0]=p0;intensity[1]=p1;intensity[2]=p2
                    intensity[3]=g0;intensity[4]=g1;intensity[5]=g2
                    if not (np.isfinite(p0) and np.isfinite(p1) and np.isfinite(p2)
                            and np.isfinite(g0) and np.isfinite(g1) and np.isfinite(g2)):
                        bad=True
                _parzen_deriv_plain32(pixel,inv_width,normalized_min,bins,fb,zero_derivative,
                                      6,intensity,tile_joint,tile_deriv,counts)
                touched|=np.uint64(1)<<np.uint64(fb)
                valid+=1
    return valid,bad,touched


@njit(cache=True,fastmath=False,error_model='numpy')
def _chunk_bricks32(data,data_flat,fixed_bins,integer_linear,residual_linear,integer_offset,
                    residual_offset,origin,bins,minimum,maximum,width,inv_width,normalized_min,
                    shift,spacing,inv_sp0,inv_sp1,inv_sp2,mx,my,mz,
                    local_linear,local_offset,local_center,linear_derivatives,
                    translation_derivatives,jacobian_plan,is_affine_plan,is_rigid_unit_t,
                    use_noanchor,b_start,b_end,nbx,nby,dnz,dny,dnx,
                    partial_joint,partial_joint_correction,partial_counts,
                    partial_derivative,partial_derivative_correction,
                    zero_support,zero_flat,zero_in_range,zero_mbin,zero_weights):
    partial_joint.fill(ZERO);partial_joint_correction.fill(ZERO);partial_counts.fill(0)
    partial_derivative.fill(ZERO);partial_derivative_correction.fill(ZERO)
    parameters=linear_derivatives.shape[0]
    pve=(parameters//4)*4
    tile_joint=np.zeros((bins,bins),np.float32)
    tile_deriv=np.zeros((bins,bins,parameters),np.float32)
    zero_counts=np.zeros(bins,np.int64)
    has_zero=zero_support.size>0
    nz,ny,nx=data.shape
    stride_y=nx;stride_z=ny*nx
    plane=dny*dnx
    ox=int(origin[0]);oy=int(origin[1]);oz=int(origin[2])
    il00,il01,il02=integer_linear[0,0],integer_linear[0,1],integer_linear[0,2]
    il10,il11,il12=integer_linear[1,0],integer_linear[1,1],integer_linear[1,2]
    il20,il21,il22=integer_linear[2,0],integer_linear[2,1],integer_linear[2,2]
    rl00,rl01,rl02=residual_linear[0,0],residual_linear[0,1],residual_linear[0,2]
    rl10,rl11,rl12=residual_linear[1,0],residual_linear[1,1],residual_linear[1,2]
    rl20,rl21,rl22=residual_linear[2,0],residual_linear[2,1],residual_linear[2,2]
    io0,io1,io2=integer_offset[0],integer_offset[1],integer_offset[2]
    ro0,ro1,ro2=residual_offset[0],residual_offset[1],residual_offset[2]
    ll00,ll01,ll02=local_linear[0,0],local_linear[0,1],local_linear[0,2]
    ll10,ll11,ll12=local_linear[1,0],local_linear[1,1],local_linear[1,2]
    ll20,ll21,ll22=local_linear[2,0],local_linear[2,1],local_linear[2,2]
    lo0,lo1,lo2=local_offset[0],local_offset[1],local_offset[2]
    lc0,lc1,lc2=local_center[0],local_center[1],local_center[2]
    s00,s10,s20=shift[0,0],shift[1,0],shift[2,0]
    s01,s11,s21=shift[0,1],shift[1,1],shift[2,1]
    s02,s12,s22=shift[0,2],shift[1,2],shift[2,2]
    base=np.empty(3,np.int32);offset=np.empty(3,np.float32)
    gradient=np.empty(3,np.float32);local=np.empty(3,np.float32)
    intensity=np.empty(parameters,np.float32)
    geometric=valid=0;bad=False
    nxy=nbx*nby
    nx_lo=np.float32(mx);nx_hi=np.float32(nx-1-mx)
    ny_lo=np.float32(my);ny_hi=np.float32(ny-1-my)
    nz_lo=np.float32(mz);nz_hi=np.float32(nz-1-mz)
    ix_lo=mx;ix_hi=nx-2-mx
    iy_lo=my;iy_hi=ny-2-my
    iz_lo=mz;iz_hi=nz-2-mz
    nx_out=np.float32(nx)-np.float32(0.5);ny_out=np.float32(ny)-np.float32(0.5);nz_out=np.float32(nz)-np.float32(0.5)
    touched_acc=np.uint64(0)
    since_flush=0
    for b in range(b_start,b_end):
        bz=b//nxy
        rem=b-bz*nxy
        by=rem//nbx
        bx=rem-by*nbx
        z0=bz*_BRICK_Z;z1=min(z0+_BRICK_Z,dnz)
        y0=by*_BRICK_Y;y1=min(y0+_BRICK_Y,dny)
        x0=bx*_BRICK_X;x1=min(x0+_BRICK_X,dnx)
        safe,lo0_,hi0_,lo1_,hi1_,lo2_,hi2_=_brick_bounds32(
            x0,x1,y0,y1,z0,z1,ox,oy,oz,
            il00,il01,il02,il10,il11,il12,il20,il21,il22,
            rl00,rl01,rl02,rl10,rl11,rl12,rl20,rl21,rl22,
            io0,io1,io2,ro0,ro1,ro2)
        if safe:
            if (hi0_<np.float32(-1.0) or lo0_>nx_out
                    or hi1_<np.float32(-1.0) or lo1_>ny_out
                    or hi2_<np.float32(-1.0) or lo2_>nz_out):
                continue
            if (lo0_>=nx_lo and hi0_<=nx_hi
                    and lo1_>=ny_lo and hi1_<=ny_hi
                    and lo2_>=nz_lo and hi2_<=nz_hi):
                if is_affine_plan:
                    bv,bb,touched=_deriv_brick_affine12_32(
                        data_flat,stride_z,stride_y,zero_flat,has_zero,zero_in_range,
                        use_noanchor,fixed_bins,dnx,dny,x0,x1,y0,y1,z0,z1,ox,oy,oz,
                        il00,il01,il02,il10,il11,il12,il20,il21,il22,
                        rl00,rl01,rl02,rl10,rl11,rl12,rl20,rl21,rl22,
                        io0,io1,io2,ro0,ro1,ro2,
                        ll00,ll01,ll02,ll10,ll11,ll12,ll20,ll21,ll22,
                        lo0,lo1,lo2,lc0,lc1,lc2,
                        s00,s10,s20,s01,s11,s21,s02,s12,s22,inv_sp0,inv_sp1,inv_sp2,
                        bins,minimum,maximum,inv_width,normalized_min,
                        intensity,tile_joint,tile_deriv,partial_counts,zero_counts)
                    valid+=bv;geometric+=(z1-z0)*(y1-y0)*(x1-x0);bad|=bb
                    touched_acc|=touched
                    if has_zero:
                        since_flush+=1
                        if since_flush>=8:
                            _flush_deriv_tile32(touched_acc,bins,12,tile_joint,tile_deriv,
                                                partial_joint,partial_joint_correction,
                                                partial_derivative,partial_derivative_correction)
                            touched_acc=np.uint64(0);since_flush=0
                    else:
                        _flush_deriv_tile32(touched_acc,bins,12,tile_joint,tile_deriv,
                                            partial_joint,partial_joint_correction,
                                            partial_derivative,partial_derivative_correction)
                        touched_acc=np.uint64(0)
                    continue
                if is_rigid_unit_t:
                    bv,bb,touched=_deriv_brick_rigid6_32(
                        data_flat,stride_z,stride_y,zero_flat,has_zero,zero_in_range,
                        use_noanchor,fixed_bins,dnx,dny,x0,x1,y0,y1,z0,z1,ox,oy,oz,
                        il00,il01,il02,il10,il11,il12,il20,il21,il22,
                        rl00,rl01,rl02,rl10,rl11,rl12,rl20,rl21,rl22,
                        io0,io1,io2,ro0,ro1,ro2,
                        ll00,ll01,ll02,ll10,ll11,ll12,ll20,ll21,ll22,
                        lo0,lo1,lo2,lc0,lc1,lc2,
                        s00,s10,s20,s01,s11,s21,s02,s12,s22,inv_sp0,inv_sp1,inv_sp2,
                        linear_derivatives,translation_derivatives,
                        bins,minimum,maximum,inv_width,normalized_min,
                        intensity,tile_joint,tile_deriv,partial_counts,zero_counts)
                    valid+=bv;geometric+=(z1-z0)*(y1-y0)*(x1-x0);bad|=bb
                    touched_acc|=touched
                    if has_zero:
                        since_flush+=1
                        if since_flush>=8:
                            _flush_deriv_tile32(touched_acc,bins,6,tile_joint,tile_deriv,
                                                partial_joint,partial_joint_correction,
                                                partial_derivative,partial_derivative_correction)
                            touched_acc=np.uint64(0);since_flush=0
                    else:
                        _flush_deriv_tile32(touched_acc,bins,6,tile_joint,tile_deriv,
                                            partial_joint,partial_joint_correction,
                                            partial_derivative,partial_derivative_correction)
                        touched_acc=np.uint64(0)
                    continue
        for z in range(z0,z1):
            q2=z-oz;fq2=np.float32(q2)
            zb0=io0+il02*q2;zb1=io1+il12*q2;zb2=io2+il22*q2
            zv0=fma32(rl02,fq2,ro0);zv1=fma32(rl12,fq2,ro1);zv2=fma32(rl22,fq2,ro2)
            dz_l=np.float32(z)-lc2
            zl0=lo0+ll02*dz_l;zl1=lo1+ll12*dz_l;zl2=lo2+ll22*dz_l
            z_off=z*plane
            for y in range(y0,y1):
                q1=y-oy;fq1=np.float32(q1)
                rb0=zb0+il01*q1;rb1=zb1+il11*q1;rb2=zb2+il21*q1
                rv0=fma32(rl01,fq1,zv0);rv1=fma32(rl11,fq1,zv1);rv2=fma32(rl21,fq1,zv2)
                dy_l=np.float32(y)-lc1
                rl_l0=zl0+ll01*dy_l;rl_l1=zl1+ll11*dy_l;rl_l2=zl2+ll21*dy_l
                row_n=z_off+y*dnx
                for x in range(x0,x1):
                    q0=x-ox;fq0=np.float32(q0)
                    b0=rb0+il00*q0;b1=rb1+il10*q0;b2=rb2+il20*q0
                    o0=fma32(rl00,fq0,rv0)
                    o1=fma32(rl10,fq0,rv1)
                    o2=fma32(rl20,fq0,rv2)
                    fb=int(fixed_bins[row_n+x])
                    if (safe or (np.isfinite(o0) and np.isfinite(o1) and np.isfinite(o2)
                                 and abs(o0)<=np.float32(4194304.0) and abs(o1)<=np.float32(4194304.0) and abs(o2)<=np.float32(4194304.0))):
                        wx=_fast_floor32(o0);wy=_fast_floor32(o1);wz=_fast_floor32(o2)
                        ix_=b0+wx;iy_=b1+wy;iz_=b2+wz
                        if ix_lo<=ix_<=ix_hi and iy_lo<=iy_<=iy_hi and iz_lo<=iz_<=iz_hi:
                            p_c=b2*stride_z+b1*stride_y+b0
                            idx00=p_c+wz*stride_z+wy*stride_y+wx
                            geometric+=1
                            if has_zero and zero_flat[idx00]:
                                if zero_in_range:
                                    zero_counts[fb]+=1
                                    valid+=1
                                continue
                            if use_noanchor:
                                pixel=_interpolate_idx_interior32(
                                    data_flat,idx00,stride_z,stride_y,
                                    o0-np.float32(wx),o1-np.float32(wy),o2-np.float32(wz))
                            else:
                                pixel=_interpolate_idx_anchor32(
                                    data_flat,idx00,stride_z,stride_y,
                                    o0-np.float32(wx),o1-np.float32(wy),o2-np.float32(wz),ZERO)
                            if pixel<minimum or pixel>maximum:
                                continue
                            if use_noanchor:
                                g0,g1,g2=_gradient_flat_interior32(
                                    data_flat,stride_z,stride_y,p_c,o0,o1,o2,
                                    s00,s10,s20,s01,s11,s21,s02,s12,s22,inv_sp0,inv_sp1,inv_sp2)
                            else:
                                g0,g1,g2=_gradient_flat_anchor32(
                                    data_flat,stride_z,stride_y,p_c,o0,o1,o2,pixel,
                                    s00,s10,s20,s01,s11,s21,s02,s12,s22,inv_sp0,inv_sp1,inv_sp2)
                            zero_derivative=(g0==ZERO and g1==ZERO and g2==ZERO)
                            if not zero_derivative:
                                dx_l=np.float32(x)-lc0
                                l0=rl_l0+ll00*dx_l;l1=rl_l1+ll10*dx_l;l2=rl_l2+ll20*dx_l
                                if is_affine_plan:
                                    intensity[0]=g0*l0;intensity[1]=g0*l1;intensity[2]=g0*l2
                                    intensity[3]=g1*l0;intensity[4]=g1*l1;intensity[5]=g1*l2
                                    intensity[6]=g2*l0;intensity[7]=g2*l1;intensity[8]=g2*l2
                                    intensity[9]=g0;intensity[10]=g1;intensity[11]=g2
                                    if not (abs(g0)<np.float32(1e29) and abs(g1)<np.float32(1e29) and abs(g2)<np.float32(1e29)):
                                        for p in range(12):
                                            if not np.isfinite(intensity[p]):bad=True
                                else:
                                    gradient[0]=g0;gradient[1]=g1;gradient[2]=g2
                                    local[0]=l0;local[1]=l1;local[2]=l2
                                    bad|=_jacobian_generic32(parameters,
                                        np.isfinite(g0) and np.isfinite(g1) and np.isfinite(g2),
                                        jacobian_plan,linear_derivatives,translation_derivatives,
                                        gradient,local,intensity)
                            _parzen_deriv_plain32(pixel,inv_width,normalized_min,bins,fb,zero_derivative,
                                                  parameters,intensity,tile_joint,tile_deriv,partial_counts)
                            touched_acc|=np.uint64(1)<<np.uint64(fb)
                            valid+=1
                            continue
                    base[0]=b0;base[1]=b1;base[2]=b2
                    offset[0]=o0;offset[1]=o1;offset[2]=o2
                    if has_zero:
                        ix_=b0+int(np.floor(o0))
                        iy_=b1+int(np.floor(o1))
                        iz_=b2+int(np.floor(o2))
                        if 0<=ix_<nx-1 and 0<=iy_<ny-1 and 0<=iz_<nz-1 and zero_support[iz_,iy_,ix_]:
                            geometric+=1
                            if zero_in_range:
                                zero_counts[fb]+=1
                                valid+=1
                            continue
                    pixel,inside=_sample_inside32(data,base,offset)
                    if not inside:continue
                    geometric+=1
                    if pixel<minimum or pixel>maximum:continue
                    _gradient(data,base,offset,pixel,shift,spacing,gradient)
                    dx_l=np.float32(x)-lc0
                    local[0]=rl_l0+ll00*dx_l
                    local[1]=rl_l1+ll10*dx_l
                    local[2]=rl_l2+ll20*dx_l
                    bounded_local=(
                        np.isfinite(local[0]) and abs(local[0])<=_SAFE_BOUND
                        and np.isfinite(local[1]) and abs(local[1])<=_SAFE_BOUND
                        and np.isfinite(local[2]) and abs(local[2])<=_SAFE_BOUND)
                    zero_derivative=(gradient[0]==ZERO and gradient[1]==ZERO and gradient[2]==ZERO and bounded_local)
                    if not zero_derivative:
                        planned=(bounded_local and np.isfinite(gradient[0])
                                 and np.isfinite(gradient[1]) and np.isfinite(gradient[2]))
                        bad|=_jacobian_generic32(parameters,planned,jacobian_plan,linear_derivatives,
                                                  translation_derivatives,gradient,local,intensity)
                    _parzen_deriv_add32(pixel,width,normalized_min,bins,fb,zero_derivative,
                                        parameters,pve,intensity,
                                        partial_joint,partial_joint_correction,partial_counts,
                                        partial_derivative,partial_derivative_correction)
                    valid+=1
        if touched_acc!=np.uint64(0):
            _flush_deriv_tile32(touched_acc,bins,parameters,tile_joint,tile_deriv,
                                partial_joint,partial_joint_correction,
                                partial_derivative,partial_derivative_correction)
            touched_acc=np.uint64(0)
    if has_zero and zero_in_range:
        for fb in range(bins):
            zc=zero_counts[fb]
            if zc>0:
                partial_counts[fb]+=zc
                cnt_f=np.float32(zc)
                for slot in range(4):
                    j=zero_mbin-1+slot
                    partial_joint[fb,j],partial_joint_correction[fb,j]=add32(
                        partial_joint[fb,j],partial_joint_correction[fb,j],cnt_f*zero_weights[slot])
    return valid,geometric,bad


@njit(cache=True,fastmath=False,parallel=True)
def _histograms_bricks32(data,data_flat,fixed_bins,integer_linear,residual_linear,integer_offset,
                         residual_offset,origin,bins,minimum,maximum,width,inv_width,normalized_min,
                         shift,spacing,inv_sp0,inv_sp1,inv_sp2,mx,my,mz,
                         local_linear,local_offset,local_center,linear_derivatives,
                         translation_derivatives,use_noanchor,dnz,dny,dnx,parallel,
                         partial_joint,partial_joint_correction,partial_counts,
                         partial_derivative,partial_derivative_correction,sizes,bad,
                         joint,joint_correction,counts,derivative,derivative_correction,zero_support,zero_flat):
    zero_in_range,zero_mbin,zero_weights=_zero_bin_info(bins,minimum,maximum,width,normalized_min)
    jacobian_plan=_jacobian_plan32(linear_derivatives,translation_derivatives)
    parameters=linear_derivatives.shape[0]
    is_affine_plan=False
    if parameters==12:
        ok=True
        for p in range(9):
            if jacobian_plan[p,0]!=1 or jacobian_plan[p,1]!=(p//3) or jacobian_plan[p,2]!=(p%3):
                ok=False;break
        if ok:
            for p in range(9,12):
                if jacobian_plan[p,0]!=2 or jacobian_plan[p,1]!=(p-9):
                    ok=False;break
        is_affine_plan=ok
    is_rigid_unit_t=(
        parameters==6
        and jacobian_plan[3,0]==2 and jacobian_plan[3,1]==0
        and jacobian_plan[4,0]==2 and jacobian_plan[4,1]==1
        and jacobian_plan[5,0]==2 and jacobian_plan[5,1]==2
    )
    chunks=partial_joint.shape[0]
    nbx=(dnx+_BRICK_X-1)//_BRICK_X
    nby=(dny+_BRICK_Y-1)//_BRICK_Y
    nbz=(dnz+_BRICK_Z-1)//_BRICK_Z
    n_bricks=nbx*nby*nbz
    if parallel:
        for task in prange(chunks):
            ch=np.int64(task)
            b_start=(ch*n_bricks)//chunks
            b_end=((ch+1)*n_bricks)//chunks
            sizes[ch,0],sizes[ch,1],bad[ch]=_chunk_bricks32(
                data,data_flat,fixed_bins,integer_linear,residual_linear,
                integer_offset,residual_offset,origin,bins,minimum,maximum,width,inv_width,normalized_min,
                shift,spacing,inv_sp0,inv_sp1,inv_sp2,mx,my,mz,
                local_linear,local_offset,local_center,linear_derivatives,
                translation_derivatives,jacobian_plan,is_affine_plan,is_rigid_unit_t,
                use_noanchor,b_start,b_end,nbx,nby,dnz,dny,dnx,
                partial_joint[ch],partial_joint_correction[ch],partial_counts[ch],
                partial_derivative[ch],partial_derivative_correction[ch],
                zero_support,zero_flat,zero_in_range,zero_mbin,zero_weights)
    else:
        for ch in range(chunks):
            b_start=(ch*n_bricks)//chunks
            b_end=((ch+1)*n_bricks)//chunks
            sizes[ch,0],sizes[ch,1],bad[ch]=_chunk_bricks32(
                data,data_flat,fixed_bins,integer_linear,residual_linear,
                integer_offset,residual_offset,origin,bins,minimum,maximum,width,inv_width,normalized_min,
                shift,spacing,inv_sp0,inv_sp1,inv_sp2,mx,my,mz,
                local_linear,local_offset,local_center,linear_derivatives,
                translation_derivatives,jacobian_plan,is_affine_plan,is_rigid_unit_t,
                use_noanchor,b_start,b_end,nbx,nby,dnz,dny,dnx,
                partial_joint[ch],partial_joint_correction[ch],partial_counts[ch],
                partial_derivative[ch],partial_derivative_correction[ch],
                zero_support,zero_flat,zero_in_range,zero_mbin,zero_weights)
    joint.fill(ZERO);joint_correction.fill(ZERO);counts.fill(0)
    derivative.fill(ZERO);derivative_correction.fill(ZERO)
    valid=geometric=0;bad_derivative=False
    for ch in range(chunks):
        valid+=sizes[ch,0];geometric+=sizes[ch,1];bad_derivative|=bad[ch]
    if parallel:
        for task in prange(bins):
            i=np.int64(task)
            c=0
            for ch in range(chunks):
                c+=partial_counts[ch,i]
                for j in range(bins):
                    joint[i,j],joint_correction[i,j]=add32(joint[i,j],joint_correction[i,j],partial_joint[ch,i,j])
                    for p in range(parameters):
                        derivative[i,j,p],derivative_correction[i,j,p]=add32(
                            derivative[i,j,p],derivative_correction[i,j,p],partial_derivative[ch,i,j,p])
            counts[i]=c
    else:
        for i in range(bins):
            c=0
            for ch in range(chunks):
                c+=partial_counts[ch,i]
                for j in range(bins):
                    joint[i,j],joint_correction[i,j]=add32(joint[i,j],joint_correction[i,j],partial_joint[ch,i,j])
                    for p in range(parameters):
                        derivative[i,j,p],derivative_correction[i,j,p]=add32(
                            derivative[i,j,p],derivative_correction[i,j,p],partial_derivative[ch,i,j,p])
            counts[i]=c
    return joint,counts,derivative,valid,geometric,bad_derivative


@njit(cache=True,fastmath=False,parallel=True)
def _histograms(data,points,fixed_bins,integer_linear,residual_linear,integer_offset,
                residual_offset,origin,bins,minimum,maximum,width,normalized_min,
                shift,spacing,local_linear,local_offset,local_center,linear_derivatives,
                translation_derivatives,points_are_integer,use_dense,dnz,dny,dnx,parallel,block,partial_joint,
                partial_joint_correction,partial_counts,partial_derivative,
                partial_derivative_correction,sizes,bad,joint,joint_correction,counts,
                derivative,derivative_correction,zero_support):
    safe=_safe_coefficients(linear_derivatives,translation_derivatives)
    all_local_safe=_all_local_safe(points,local_linear,local_offset,local_center,points_are_integer)
    zero_in_range,zero_mbin,zero_weights=_zero_bin_info(bins,minimum,maximum,width,normalized_min)
    jacobian_plan=_jacobian_plan32(linear_derivatives,translation_derivatives)
    chunks=partial_joint.shape[0]
    total_count=fixed_bins.size
    if parallel:
        for task in prange(chunks):
            chunk=np.int64(task)
            sizes[chunk,0],sizes[chunk,1],bad[chunk]=_chunk(data,points,fixed_bins,
                integer_linear,residual_linear,integer_offset,residual_offset,origin,
                bins,minimum,maximum,width,normalized_min,shift,spacing,local_linear,
                local_offset,local_center,linear_derivatives,translation_derivatives,
                jacobian_plan,points_are_integer,use_dense,dnz,dny,dnx,safe,all_local_safe,
                chunk*block,min((chunk+1)*block,total_count),
                partial_joint[chunk],partial_joint_correction[chunk],partial_counts[chunk],
                partial_derivative[chunk],partial_derivative_correction[chunk],zero_support,
                zero_in_range,zero_mbin,zero_weights)
    else:
        for chunk in range(chunks):
            sizes[chunk,0],sizes[chunk,1],bad[chunk]=_chunk(data,points,fixed_bins,
                integer_linear,residual_linear,integer_offset,residual_offset,origin,
                bins,minimum,maximum,width,normalized_min,shift,spacing,local_linear,
                local_offset,local_center,linear_derivatives,translation_derivatives,
                jacobian_plan,points_are_integer,use_dense,dnz,dny,dnx,safe,all_local_safe,
                chunk*block,min((chunk+1)*block,total_count),
                partial_joint[chunk],partial_joint_correction[chunk],partial_counts[chunk],
                partial_derivative[chunk],partial_derivative_correction[chunk],zero_support,
                zero_in_range,zero_mbin,zero_weights)
    joint.fill(ZERO);joint_correction.fill(ZERO);counts.fill(0)
    derivative.fill(ZERO);derivative_correction.fill(ZERO)
    valid=geometric=0;bad_derivative=False
    for chunk in range(chunks):
        valid+=sizes[chunk,0];geometric+=sizes[chunk,1];bad_derivative|=bad[chunk]
    parameters=linear_derivatives.shape[0]
    if parallel:
        for task in prange(bins):
            i=np.int64(task)
            c=0
            for chunk in range(chunks):
                c+=partial_counts[chunk,i]
                for j in range(bins):
                    joint[i,j],joint_correction[i,j]=add32(joint[i,j],joint_correction[i,j],partial_joint[chunk,i,j])
                    for p in range(parameters):
                        derivative[i,j,p],derivative_correction[i,j,p]=add32(
                            derivative[i,j,p],derivative_correction[i,j,p],partial_derivative[chunk,i,j,p])
            counts[i]=c
    else:
        for i in range(bins):
            c=0
            for chunk in range(chunks):
                c+=partial_counts[chunk,i]
                for j in range(bins):
                    joint[i,j],joint_correction[i,j]=add32(joint[i,j],joint_correction[i,j],partial_joint[chunk,i,j])
                    for p in range(parameters):
                        derivative[i,j,p],derivative_correction[i,j,p]=add32(
                            derivative[i,j,p],derivative_correction[i,j,p],partial_derivative[chunk,i,j,p])
            counts[i]=c
    return joint,counts,derivative,valid,geometric,bad_derivative


def derivative_histogram32(data,points,fixed_bins,mapping,bins,moving_range,width,normalized_min,
                           gradient_geometry,local_geometry,linear_derivatives,
                           translation_derivatives,*,points_are_integer=False,workspace=None,zero_support=None,dense_shape=None):
    """Consume validated FP32 samples; return borrowed PDFs and sample flags.

    ``gradient_geometry`` is (LPS half-spacing shift, spacing), while
    ``local_geometry`` is the exact centred-affine (linear, offset, half-centre)
    triple already used by the unfused FP32 parameter-Jacobian implementation.
    """
    parameters=linear_derivatives.shape[0]
    workspace=(DerivativeWorkspace32(len(fixed_bins),bins,parameters) if workspace is None else workspace)
    if (workspace.count,workspace.bins,workspace.parameters)!=(len(fixed_bins),bins,parameters):
        raise ValueError('Derivative workspace does not match samples, bins and parameters')
    if zero_support is None:
        zero_support=workspace.empty_zero_support
    elif (zero_support.shape!=data.shape or zero_support.dtype!=np.bool_
          or not zero_support.flags.c_contiguous or not np.isfinite(gradient_geometry[0]).all()
          or np.any(np.abs(gradient_geometry[0])>1)):
        raise ValueError('Zero support needs a matching Boolean volume and shifts within one voxel')
    origin=mapping[4]
    use_dense=(
        dense_shape is not None and points_are_integer
        and int(np.prod(dense_shape))==len(fixed_bins)
        and np.all(np.isfinite(origin)) and np.all(origin==np.floor(origin))
    )
    dnz,dny,dnx=(int(dense_shape[0]),int(dense_shape[1]),int(dense_shape[2])) if use_dense else (1,1,1)
    w32=np.float32(width)
    inv_w32=np.float32(np.float32(1.0)/w32)
    mmin=np.float32(moving_range[0]);mmax=np.float32(moving_range[1])
    shift,spacing=gradient_geometry
    local_linear,local_offset,local_center=local_geometry
    if (use_dense and len(fixed_bins)>=16384 and data.flags.c_contiguous and bins<=64 and parameters in (6,12)
            and np.isfinite(inv_w32)
            and np.all(np.isfinite(mapping[1])) and np.all(np.isfinite(mapping[3]))
            and np.all(np.isfinite(shift)) and np.all(np.isfinite(spacing))
            and np.all(np.isfinite(linear_derivatives)) and np.all(np.abs(linear_derivatives)<=_SAFE_BOUND)
            and np.all(np.isfinite(translation_derivatives)) and np.all(np.abs(translation_derivatives)<=_SAFE_BOUND)
            and np.all(np.isfinite(local_linear)) and np.all(np.isfinite(local_offset)) and np.all(np.isfinite(local_center))
            and np.max(np.abs(local_offset))<=1e7 and np.max(np.abs(local_center))<=1e7
            and np.max(np.abs(local_linear))<=1e3 and max(dnx,dny,dnz)<=10000):
        inv_sp0=np.float32(np.float32(1.0)/np.float32(spacing[0]))
        inv_sp1=np.float32(np.float32(1.0)/np.float32(spacing[1]))
        inv_sp2=np.float32(np.float32(1.0)/np.float32(spacing[2]))
        sx_lim=float(np.max(np.abs(shift[0])));sy_lim=float(np.max(np.abs(shift[1])));sz_lim=float(np.max(np.abs(shift[2])))
        # Bound local coordinates conservatively across the dense grid.
        local_max=(float(np.max(np.abs(local_offset)))
                   +float(np.sum(np.abs(local_linear)*np.array([dnx,dny,dnz],dtype=np.float64)))
                   +float(np.max(np.abs(local_center)))*float(np.max(np.sum(np.abs(local_linear),axis=1))))
        if (np.isfinite(inv_sp0) and np.isfinite(inv_sp1) and np.isfinite(inv_sp2)
                and sx_lim<=32.0 and sy_lim<=32.0 and sz_lim<=32.0
                and local_max<=float(_SAFE_BOUND)):
            mx=int(np.ceil(sx_lim))+2
            my=int(np.ceil(sy_lim))+2
            mz=int(np.ceil(sz_lim))+2
            span=float(mmax-mmin)
            use_noanchor=bool(max(abs(float(mmin)),abs(float(mmax)))<=16.0*span)
            return _histograms_bricks32(
                data,data.ravel(),fixed_bins,*mapping[:4],origin,bins,mmin,mmax,
                w32,inv_w32,np.float32(normalized_min),
                shift,spacing,inv_sp0,inv_sp1,inv_sp2,mx,my,mz,
                local_linear,local_offset,local_center,linear_derivatives,
                translation_derivatives,use_noanchor,dnz,dny,dnx,
                len(fixed_bins)>=16384 and get_num_threads()>1,
                workspace.partial_joint,workspace.partial_joint_correction,workspace.partial_counts,
                workspace.partial_derivative,workspace.partial_derivative_correction,
                workspace.sizes,workspace.bad,workspace.joint,workspace.joint_correction,
                workspace.counts,workspace.derivative,workspace.derivative_correction,
                zero_support,zero_support.ravel())
    return _histograms(data,points,fixed_bins,*mapping,bins,mmin,mmax,w32,np.float32(normalized_min),
        *gradient_geometry,*local_geometry,linear_derivatives,translation_derivatives,
        integer_plan_kind(points,mapping,points_are_integer),use_dense,dnz,dny,dnx,
        len(fixed_bins)>=16384 and get_num_threads()>1,workspace.block,
        workspace.partial_joint,workspace.partial_joint_correction,workspace.partial_counts,
        workspace.partial_derivative,workspace.partial_derivative_correction,workspace.sizes,
        workspace.bad,workspace.joint,workspace.joint_correction,workspace.counts,
        workspace.derivative,workspace.derivative_correction,zero_support)
