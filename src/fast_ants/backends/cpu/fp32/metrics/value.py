"""Fused ordinary-FP32 affine sampling and value-only Mattes histograms.

Only bounded per-chunk histograms and small sampling scratch are
allocated. Pixels and mapped coordinates never become full temporary arrays.
Private Kahan sums and their fixed-order Kahan merge retain FP32 storage;
partitioning follows input samples rather than the old compacted sample array.
"""
import numpy as np
from numba import get_num_threads,njit,prange

from fast_ants.backends.cpu.fp32.kernels import ZERO
from fast_ants.backends.cpu.fp32.kernels import TWO
from fast_ants.backends.cpu.fp32.kernels import add32
from fast_ants.backends.cpu.fp32.metrics.mattes_kernels import (
    _interpolate_flat_interior32,
    _interpolate_idx_interior32,
    _interpolate_interior_noanchor32,
    _local_affine_integer_point32,
    _sample_inside32,
)
from fast_ants.core.arithmetic32 import fma32
from fast_ants.backends.cpu.fp32.metrics.parzen import (
    flush_kahan_row2d_f32,
    parzen_add4,
    parzen_value_add4,
    parzen_value_add4_plain,
)
from fast_ants.backends.cpu.fp32.metrics.coordinates import map_integer4,integer_plan_kind

_ONE = np.float32(1.0)
_THREE = np.float32(3.0)
_FOUR = np.float32(4.0)
_SIX = np.float32(6.0)
_INV6 = np.float32(1.0 / 6.0)
_FLOOR_SAFE = np.float32(4194304.0)
_BRICK_X = 16
_BRICK_Y = 8
_BRICK_Z = 8


class ValueWorkspace32:
    """Private reusable PDFs with bounded block counts and deterministic merge."""
    def __init__(self,count,bins):
        if count<0 or bins<5:
            raise ValueError('Value workspace needs count>=0 and bins>=5')
        self.count,self.bins=int(count),int(bins)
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
        shape=(self.chunks,self.bins,self.bins)
        self.partial=np.empty(shape,np.float32)
        self.partial_correction=np.empty(shape,np.float32)
        self.counts=np.empty((self.chunks,self.bins),np.int64)
        self.sizes=np.empty((self.chunks,2),np.int64)
        self.joint=np.empty((self.bins,self.bins),np.float32)
        self.correction=np.empty_like(self.joint)
        self.total_counts=np.empty(self.bins,np.int64)
        self.empty_zero_support=np.empty((0,0,0),np.bool_)


@njit(cache=True,fastmath=False)
def fixed_bins32(values,bins,minimum,maximum):
    width=(maximum-minimum)/np.float32(bins-4)
    normalized_min=minimum/width-TWO
    output=np.empty(values.size,np.int32)
    for i in range(values.size):
        output[i]=min(max(int(values[i]/width-normalized_min),2),bins-3)
    return output


@njit(cache=True,fastmath=False,inline='always')
def _zero_bin_info(bins,minimum,maximum,width,normalized_min):
    zero_in_range=(minimum<=ZERO<=maximum)
    if not zero_in_range:
        return False,2,np.zeros(4,np.float32)
    term=ZERO/width-normalized_min
    if not np.isfinite(term):
        return False,2,np.zeros(4,np.float32)
    mbin=min(max(int(term),2),bins-3)
    frac=term-np.float32(mbin)
    weights=np.empty(4,np.float32)
    one=np.float32(1.0);two=np.float32(2.0);three=np.float32(3.0)
    four=np.float32(4.0);six=np.float32(6.0)
    for slot in range(4):
        arg=abs(np.float32(slot-1)-frac)
        if arg<one:
            weights[slot]=fma32(arg*arg,fma32(three,arg,-six),four)/six
        elif arg<two:
            t=two-arg
            weights[slot]=(t*t*t)/six
        else:
            weights[slot]=ZERO
    return True,mbin,weights


@njit(cache=True,fastmath=False,inline='always')
def _accumulate_sample(data,base,offset,fixed_bin,bins,minimum,maximum,width,normalized_min,
                       joint,correction,counts):
    pixel,inside=_sample_inside32(data,base,offset)
    if not inside:
        return 0,0
    if pixel<minimum or pixel>maximum:
        return 1,0
    term=pixel/width-normalized_min
    moving_bin=min(max(int(term),2),bins-3)
    fraction=term-np.float32(moving_bin)
    counts[fixed_bin]+=1
    parzen_add4(joint,correction,fixed_bin,moving_bin,fraction)
    return 1,1


@njit(cache=True,fastmath=False,inline='always')
def _fast_floor32(x):
    w=int(x)
    return w-1 if x<np.float32(w) else w


@njit(cache=True,fastmath=False,inline='always',error_model='numpy')
def _accumulate_interior32(data,ix,iy,iz,fx,fy,fz,fixed_bin,bins,minimum,maximum,width,
                           normalized_min,joint,correction,counts):
    pixel=_interpolate_interior_noanchor32(data,ix,iy,iz,fx,fy,fz)
    if pixel<minimum or pixel>maximum:
        return 0
    term=pixel/width-normalized_min
    moving_bin=min(max(int(term),2),bins-3)
    fraction=term-np.float32(moving_bin)
    counts[fixed_bin]+=1
    parzen_value_add4(joint,correction,fixed_bin,moving_bin,fraction)
    return 1


@njit(cache=True,fastmath=False,error_model='numpy')
def _chunk(data,points,fixed_bins,integer_linear,residual_linear,integer_offset,
           residual_offset,origin,bins,minimum,maximum,width,normalized_min,
           start,end,joint,correction,counts,points_are_integer,use_dense,dnz,dny,dnx,
           zero_support,zero_in_range,zero_mbin,zero_weights):
    joint.fill(ZERO);correction.fill(ZERO);counts.fill(0)
    zero_counts=np.zeros(bins,np.int64)
    has_zero=zero_support.size>0
    nz,ny,nx=data.shape
    base=np.empty(3,np.int32);offset=np.empty(3,np.float32)
    batch_bases=np.empty((3,4),np.int32);batch_offsets=np.empty((3,4),np.float32)
    vector_end=end-(end-start)%4
    geometric=valid=0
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
            q0_a=x0-ox;fq0_a=np.float32(q0_a)
            q0_b=(x1-1)-ox;fq0_b=np.float32(q0_b)
            ox_a=fma32(rl00,fq0_a,rv0);oy_a=fma32(rl10,fq0_a,rv1);oz_a=fma32(rl20,fq0_a,rv2)
            ox_b=fma32(rl00,fq0_b,rv0);oy_b=fma32(rl10,fq0_b,rv1);oz_b=fma32(rl20,fq0_b,rv2)
            interior=False
            if (seg_len>=4 and np.isfinite(ox_a) and np.isfinite(oy_a) and np.isfinite(oz_a)
                    and np.isfinite(ox_b) and np.isfinite(oy_b) and np.isfinite(oz_b)
                    and abs(ox_a)<=np.float32(4194304.0) and abs(ox_b)<=np.float32(4194304.0)
                    and abs(oy_a)<=np.float32(4194304.0) and abs(oy_b)<=np.float32(4194304.0)
                    and abs(oz_a)<=np.float32(4194304.0) and abs(oz_b)<=np.float32(4194304.0)):
                ixa=rb0+il00*q0_a+_fast_floor32(ox_a)
                iya=rb1+il10*q0_a+_fast_floor32(oy_a)
                iza=rb2+il20*q0_a+_fast_floor32(oz_a)
                ixb=rb0+il00*q0_b+_fast_floor32(ox_b)
                iyb=rb1+il10*q0_b+_fast_floor32(oy_b)
                izb=rb2+il20*q0_b+_fast_floor32(oz_b)
                interior=(1<=ixa<=nx-3 and 1<=ixb<=nx-3
                          and 1<=iya<=ny-3 and 1<=iyb<=ny-3
                          and 1<=iza<=nz-3 and 1<=izb<=nz-3)
            cur_n=n
            if interior:
                geometric+=seg_len
                if has_zero:
                    for x in range(x0,x1):
                        q0=x-ox;fq0=np.float32(q0)
                        ox_=fma32(rl00,fq0,rv0)
                        oy_=fma32(rl10,fq0,rv1)
                        oz_=fma32(rl20,fq0,rv2)
                        wx=_fast_floor32(ox_);wy=_fast_floor32(oy_);wz=_fast_floor32(oz_)
                        ix=rb0+il00*q0+wx;iy=rb1+il10*q0+wy;iz=rb2+il20*q0+wz
                        fb=int(fixed_bins[cur_n])
                        cur_n+=1
                        if zero_support[iz,iy,ix]:
                            if zero_in_range:
                                zero_counts[fb]+=1
                                valid+=1
                            continue
                        valid+=_accumulate_interior32(data,ix,iy,iz,
                            ox_-np.float32(wx),oy_-np.float32(wy),oz_-np.float32(wz),
                            fb,bins,minimum,maximum,width,normalized_min,joint,correction,counts)
                else:
                    for x in range(x0,x1):
                        q0=x-ox;fq0=np.float32(q0)
                        ox_=fma32(rl00,fq0,rv0)
                        oy_=fma32(rl10,fq0,rv1)
                        oz_=fma32(rl20,fq0,rv2)
                        wx=_fast_floor32(ox_);wy=_fast_floor32(oy_);wz=_fast_floor32(oz_)
                        ix=rb0+il00*q0+wx;iy=rb1+il10*q0+wy;iz=rb2+il20*q0+wz
                        fb=int(fixed_bins[cur_n])
                        cur_n+=1
                        valid+=_accumulate_interior32(data,ix,iy,iz,
                            ox_-np.float32(wx),oy_-np.float32(wy),oz_-np.float32(wz),
                            fb,bins,minimum,maximum,width,normalized_min,joint,correction,counts)
            else:
                for x in range(x0,x1):
                    q0=x-ox;fq0=np.float32(q0)
                    base[0]=rb0+il00*q0;base[1]=rb1+il10*q0;base[2]=rb2+il20*q0
                    offset[0]=fma32(rl00,fq0,rv0)
                    offset[1]=fma32(rl10,fq0,rv1)
                    offset[2]=fma32(rl20,fq0,rv2)
                    fb=int(fixed_bins[cur_n])
                    cur_n+=1
                    skip=False
                    if has_zero:
                        bx=base[0]+int(np.floor(offset[0]))
                        by=base[1]+int(np.floor(offset[1]))
                        bz=base[2]+int(np.floor(offset[2]))
                        if 0<=bx<nx-1 and 0<=by<ny-1 and 0<=bz<nz-1 and zero_support[bz,by,bx]:
                            geometric+=1
                            if zero_in_range:
                                zero_counts[fb]+=1
                                valid+=1
                            skip=True
                    if not skip:
                        g,sample_valid=_accumulate_sample(data,base,offset,fb,bins,minimum,maximum,
                            width,normalized_min,joint,correction,counts)
                        geometric+=g;valid+=sample_valid
            n+=seg_len
    # Select once per chunk, outside either point loop.
    elif points_are_integer:
        for n in range(start,end):
            if points_are_integer==2 and n<vector_end:
                lane=(n-start)%4
                if lane==0:
                    map_integer4(points,n,integer_linear,residual_linear,integer_offset,
                                 residual_offset,origin,batch_bases,batch_offsets)
                for c in range(3):base[c]=batch_bases[c,lane];offset[c]=batch_offsets[c,lane]
            else:
                _local_affine_integer_point32(points,n,integer_linear,residual_linear,
                                              integer_offset,residual_offset,origin,base,offset)
            fb=int(fixed_bins[n])
            if has_zero:
                bx=base[0]+int(np.floor(offset[0]))
                by=base[1]+int(np.floor(offset[1]))
                bz=base[2]+int(np.floor(offset[2]))
                if 0<=bx<nx-1 and 0<=by<ny-1 and 0<=bz<nz-1 and zero_support[bz,by,bx]:
                    geometric+=1
                    if zero_in_range:
                        zero_counts[fb]+=1
                        valid+=1
                    continue
            g,sample_valid=_accumulate_sample(data,base,offset,fb,bins,minimum,maximum,
                width,normalized_min,joint,correction,counts)
            geometric+=g;valid+=sample_valid
    else:
        for n in range(start,end):
            for c in range(3):
                b=integer_offset[c];v=residual_offset[c]
                for j in range(3):
                    q=points[n,j]-origin[j]
                    integer=int(np.floor(q));fraction=q-np.float32(integer)
                    b+=integer_linear[c,j]*integer
                    v=fma32(residual_linear[c,j],np.float32(integer),v)
                    v=fma32(np.float32(integer_linear[c,j])+residual_linear[c,j],fraction,v)
                base[c]=b;offset[c]=v
            fb=fixed_bins[n]
            if has_zero:
                bx=base[0]+int(np.floor(offset[0]))
                by=base[1]+int(np.floor(offset[1]))
                bz=base[2]+int(np.floor(offset[2]))
                if 0<=bx<nx-1 and 0<=by<ny-1 and 0<=bz<nz-1 and zero_support[bz,by,bx]:
                    geometric+=1
                    if zero_in_range:
                        zero_counts[fb]+=1
                        valid+=1
                    continue
            g,sample_valid=_accumulate_sample(data,base,offset,fb,bins,minimum,maximum,
                width,normalized_min,joint,correction,counts)
            geometric+=g;valid+=sample_valid
    if has_zero and zero_in_range:
        for fb in range(bins):
            zc=zero_counts[fb]
            if zc>0:
                counts[fb]+=zc
                cnt_f=np.float32(zc)
                for slot in range(4):
                    j=zero_mbin-1+slot
                    joint[fb,j],correction[fb,j]=add32(joint[fb,j],correction[fb,j],cnt_f*zero_weights[slot])
    return geometric,valid


@njit(cache=True,fastmath=False,inline='always',error_model='numpy')
def _bspline_weights4_32(f):
    omf=_ONE-f
    f2=f*f
    omf2=omf*omf
    w0=(omf2*omf)*_INV6
    w1=fma32(f2,fma32(_THREE,f,-np.float32(6.0)),_FOUR)*_INV6
    w2=fma32(omf2,fma32(_THREE,omf,-np.float32(6.0)),_FOUR)*_INV6
    w3=(f2*f)*_INV6
    return w0,w1,w2,w3


@njit(cache=True,fastmath=False)
def _brick_bounds32(x0,x1,y0,y1,z0,z1,ox,oy,oz,
                    il00,il01,il02,il10,il11,il12,il20,il21,il22,
                    rl00,rl01,rl02,rl10,rl11,rl12,rl20,rl21,rl22,
                    io0,io1,io2,ro0,ro1,ro2):
    """Compute conservative integer-plus-fraction coordinate bounds for one brick."""
    ex=x1-1-x0;ey=y1-1-y0;ez=z1-1-z0
    q0=x0-ox;q1=y0-oy;q2=z0-oz
    fq0=np.float32(q0);fq1=np.float32(q1);fq2=np.float32(q2)
    fex=np.float32(ex);fey=np.float32(ey);fez=np.float32(ez)
    # Exact min/max for each affine component across the 8 brick corners.
    sx0=np.float32(il00)+rl00;sy0=np.float32(il01)+rl01;sz0=np.float32(il02)+rl02
    sx1=np.float32(il10)+rl10;sy1=np.float32(il11)+rl11;sz1=np.float32(il12)+rl12
    sx2=np.float32(il20)+rl20;sy2=np.float32(il21)+rl21;sz2=np.float32(il22)+rl22
    rb0=io0+il01*q1+il02*q2+il00*q0
    rb1=io1+il11*q1+il12*q2+il10*q0
    rb2=io2+il21*q1+il22*q2+il20*q0
    rv0=fma32(rl02,fq2,fma32(rl01,fq1,fma32(rl00,fq0,ro0)))
    rv1=fma32(rl12,fq2,fma32(rl11,fq1,fma32(rl10,fq0,ro1)))
    rv2=fma32(rl22,fq2,fma32(rl21,fq1,fma32(rl20,fq0,ro2)))
    span_lo0=min(ZERO,sx0*fex)+min(ZERO,sy0*fey)+min(ZERO,sz0*fez)
    span_hi0=max(ZERO,sx0*fex)+max(ZERO,sy0*fey)+max(ZERO,sz0*fez)
    span_lo1=min(ZERO,sx1*fex)+min(ZERO,sy1*fey)+min(ZERO,sz1*fez)
    span_hi1=max(ZERO,sx1*fex)+max(ZERO,sy1*fey)+max(ZERO,sz1*fez)
    span_lo2=min(ZERO,sx2*fex)+min(ZERO,sy2*fey)+min(ZERO,sz2*fez)
    span_hi2=max(ZERO,sx2*fex)+max(ZERO,sy2*fey)+max(ZERO,sz2*fez)
    # Verify residual offsets remain within fast_floor32's safe integer range.
    rlo0=rv0+min(ZERO,rl00*fex)+min(ZERO,rl01*fey)+min(ZERO,rl02*fez)
    rhi0=rv0+max(ZERO,rl00*fex)+max(ZERO,rl01*fey)+max(ZERO,rl02*fez)
    rlo1=rv1+min(ZERO,rl10*fex)+min(ZERO,rl11*fey)+min(ZERO,rl12*fez)
    rhi1=rv1+max(ZERO,rl10*fex)+max(ZERO,rl11*fey)+max(ZERO,rl12*fez)
    rlo2=rv2+min(ZERO,rl20*fex)+min(ZERO,rl21*fey)+min(ZERO,rl22*fez)
    rhi2=rv2+max(ZERO,rl20*fex)+max(ZERO,rl21*fey)+max(ZERO,rl22*fez)
    safe=(np.isfinite(rlo0) and np.isfinite(rhi0) and np.isfinite(rlo1) and np.isfinite(rhi1)
          and np.isfinite(rlo2) and np.isfinite(rhi2)
          and abs(rlo0)<=_FLOOR_SAFE and abs(rhi0)<=_FLOOR_SAFE
          and abs(rlo1)<=_FLOOR_SAFE and abs(rhi1)<=_FLOOR_SAFE
          and abs(rlo2)<=_FLOOR_SAFE and abs(rhi2)<=_FLOOR_SAFE)
    lo0=np.float32(rb0)+rv0+span_lo0
    hi0=np.float32(rb0)+rv0+span_hi0
    lo1=np.float32(rb1)+rv1+span_lo1
    hi1=np.float32(rb1)+rv1+span_hi1
    lo2=np.float32(rb2)+rv2+span_lo2
    hi2=np.float32(rb2)+rv2+span_hi2
    return safe,lo0,hi0,lo1,hi1,lo2,hi2


@njit(cache=True,fastmath=False,inline='always')
def _flush_value_tile32(touched,bins,tile_joint,partial,partial_correction):
    mask=touched
    fb=0
    if (bins&3)==0:
        while mask!=np.uint64(0):
            if (mask&np.uint64(1))!=np.uint64(0):
                flush_kahan_row2d_f32(partial,partial_correction,tile_joint,fb)
            mask>>=np.uint64(1)
            fb+=1
    else:
        while mask!=np.uint64(0):
            if (mask&np.uint64(1))!=np.uint64(0):
                for j in range(bins):
                    v=tile_joint[fb,j]
                    if v!=ZERO:
                        partial[fb,j],partial_correction[fb,j]=add32(
                            partial[fb,j],partial_correction[fb,j],v)
                        tile_joint[fb,j]=ZERO
            mask>>=np.uint64(1)
            fb+=1


@njit(cache=True,fastmath=False,error_model='numpy')
def _value_brick_interior_z32(data_flat,stride_z,stride_y,zero_flat,fixed_bins,dnx,dny,
                              x0,x1,y0,y1,z0,z1,ox,oy,oz,
                              il00,il01,il02,il10,il11,il12,il20,il21,il22,
                              rl00,rl01,rl02,rl10,rl11,rl12,rl20,rl21,rl22,
                              io0,io1,io2,ro0,ro1,ro2,
                              bins,minimum,maximum,inv_width,normalized_min,
                              zero_in_range,tile_joint,counts,zero_counts):
    plane=dny*dnx
    step_pc=il20*stride_z+il10*stride_y+il00
    valid=0
    touched=np.uint64(0)
    q0_init=x0-ox
    for z in range(z0,z1):
        q2=z-oz;fq2=np.float32(q2)
        zb0=io0+il02*q2;zb1=io1+il12*q2;zb2=io2+il22*q2
        zv0=fma32(rl02,fq2,ro0);zv1=fma32(rl12,fq2,ro1);zv2=fma32(rl22,fq2,ro2)
        z_off=z*plane
        for y in range(y0,y1):
            q1=y-oy;fq1=np.float32(q1)
            rb0=zb0+il01*q1;rb1=zb1+il11*q1;rb2=zb2+il21*q1
            rv0=fma32(rl01,fq1,zv0);rv1=fma32(rl11,fq1,zv1);rv2=fma32(rl21,fq1,zv2)
            row_n=z_off+y*dnx
            p_c=(rb2+il20*q0_init)*stride_z+(rb1+il10*q0_init)*stride_y+(rb0+il00*q0_init)
            for x in range(x0,x1):
                fq0=np.float32(x-ox)
                ox_=fma32(rl00,fq0,rv0)
                oy_=fma32(rl10,fq0,rv1)
                oz_=fma32(rl20,fq0,rv2)
                wx=_fast_floor32(ox_);wy=_fast_floor32(oy_);wz=_fast_floor32(oz_)
                idx00=p_c+wz*stride_z+wy*stride_y+wx
                p_c+=step_pc
                if zero_flat[idx00]:
                    if zero_in_range:
                        zero_counts[int(fixed_bins[row_n+x])]+=1
                        valid+=1
                    continue
                pixel=_interpolate_idx_interior32(
                    data_flat,idx00,stride_z,stride_y,
                    ox_-np.float32(wx),oy_-np.float32(wy),oz_-np.float32(wz))
                if pixel<minimum or pixel>maximum:
                    continue
                fb=int(fixed_bins[row_n+x])
                term=pixel*inv_width-normalized_min
                mbin=min(max(int(term),2),bins-3)
                f=term-np.float32(mbin)
                counts[fb]+=1
                valid+=1
                if ZERO<=f<_ONE:
                    w0,w1,w2,w3=_bspline_weights4_32(f)
                    parzen_value_add4_plain(tile_joint,fb,mbin,w0,w1,w2,w3)
                    touched|=np.uint64(1)<<np.uint64(fb)
                else:
                    for slot in range(4):
                        arg=abs(np.float32(slot-1)-f)
                        if arg<_ONE:
                            w=fma32(arg*arg,fma32(_THREE,arg,-_SIX),_FOUR)*_INV6
                        elif arg<TWO:
                            t=TWO-arg
                            w=(t*t*t)*_INV6
                        else:
                            w=ZERO
                        tile_joint[fb,mbin-1+slot]+=w
                    touched|=np.uint64(1)<<np.uint64(fb)
    return valid,touched


@njit(cache=True,fastmath=False,error_model='numpy')
def _value_brick_interior_nz32(data_flat,stride_z,stride_y,fixed_bins,dnx,dny,
                               x0,x1,y0,y1,z0,z1,ox,oy,oz,
                               il00,il01,il02,il10,il11,il12,il20,il21,il22,
                               rl00,rl01,rl02,rl10,rl11,rl12,rl20,rl21,rl22,
                               io0,io1,io2,ro0,ro1,ro2,
                               bins,minimum,maximum,inv_width,normalized_min,
                               tile_joint,counts):
    plane=dny*dnx
    step_pc=il20*stride_z+il10*stride_y+il00
    valid=0
    touched=np.uint64(0)
    q0_init=x0-ox
    for z in range(z0,z1):
        q2=z-oz;fq2=np.float32(q2)
        zb0=io0+il02*q2;zb1=io1+il12*q2;zb2=io2+il22*q2
        zv0=fma32(rl02,fq2,ro0);zv1=fma32(rl12,fq2,ro1);zv2=fma32(rl22,fq2,ro2)
        z_off=z*plane
        for y in range(y0,y1):
            q1=y-oy;fq1=np.float32(q1)
            rb0=zb0+il01*q1;rb1=zb1+il11*q1;rb2=zb2+il21*q1
            rv0=fma32(rl01,fq1,zv0);rv1=fma32(rl11,fq1,zv1);rv2=fma32(rl21,fq1,zv2)
            row_n=z_off+y*dnx
            p_c=(rb2+il20*q0_init)*stride_z+(rb1+il10*q0_init)*stride_y+(rb0+il00*q0_init)
            for x in range(x0,x1):
                fq0=np.float32(x-ox)
                ox_=fma32(rl00,fq0,rv0)
                oy_=fma32(rl10,fq0,rv1)
                oz_=fma32(rl20,fq0,rv2)
                wx=_fast_floor32(ox_);wy=_fast_floor32(oy_);wz=_fast_floor32(oz_)
                idx00=p_c+wz*stride_z+wy*stride_y+wx
                p_c+=step_pc
                pixel=_interpolate_idx_interior32(
                    data_flat,idx00,stride_z,stride_y,
                    ox_-np.float32(wx),oy_-np.float32(wy),oz_-np.float32(wz))
                if pixel<minimum or pixel>maximum:
                    continue
                fb=int(fixed_bins[row_n+x])
                term=pixel*inv_width-normalized_min
                mbin=min(max(int(term),2),bins-3)
                f=term-np.float32(mbin)
                counts[fb]+=1
                valid+=1
                if ZERO<=f<_ONE:
                    w0,w1,w2,w3=_bspline_weights4_32(f)
                    parzen_value_add4_plain(tile_joint,fb,mbin,w0,w1,w2,w3)
                    touched|=np.uint64(1)<<np.uint64(fb)
                else:
                    for slot in range(4):
                        arg=abs(np.float32(slot-1)-f)
                        if arg<_ONE:
                            w=fma32(arg*arg,fma32(_THREE,arg,-_SIX),_FOUR)*_INV6
                        elif arg<TWO:
                            t=TWO-arg
                            w=(t*t*t)*_INV6
                        else:
                            w=ZERO
                        tile_joint[fb,mbin-1+slot]+=w
                    touched|=np.uint64(1)<<np.uint64(fb)
    return valid,touched


@njit(cache=True,fastmath=False,error_model='numpy')
def _chunk_bricks32(data,data_flat,fixed_bins,integer_linear,residual_linear,integer_offset,
                    residual_offset,origin,bins,minimum,maximum,width,inv_width,normalized_min,
                    b_start,b_end,nbx,nby,dnz,dny,dnx,
                    partial,partial_correction,counts,zero_support,zero_flat,zero_in_range,zero_mbin,zero_weights):
    partial.fill(ZERO);partial_correction.fill(ZERO);counts.fill(0)
    tile_joint=np.zeros((bins,bins),np.float32)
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
    base=np.empty(3,np.int32);offset=np.empty(3,np.float32)
    geometric=valid=0
    nxy=nbx*nby
    nx_lim=np.float32(nx)-np.float32(1.01)
    ny_lim=np.float32(ny)-np.float32(1.01)
    nz_lim=np.float32(nz)-np.float32(1.01)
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
        safe,lo0,hi0,lo1,hi1,lo2,hi2=_brick_bounds32(
            x0,x1,y0,y1,z0,z1,ox,oy,oz,
            il00,il01,il02,il10,il11,il12,il20,il21,il22,
            rl00,rl01,rl02,rl10,rl11,rl12,rl20,rl21,rl22,
            io0,io1,io2,ro0,ro1,ro2)
        if safe:
            if (hi0<np.float32(-1.0) or lo0>nx_out
                    or hi1<np.float32(-1.0) or lo1>ny_out
                    or hi2<np.float32(-1.0) or lo2>nz_out):
                continue
            if (lo0>=np.float32(0.01) and hi0<=nx_lim
                    and lo1>=np.float32(0.01) and hi1<=ny_lim
                    and lo2>=np.float32(0.01) and hi2<=nz_lim):
                geometric+=(z1-z0)*(y1-y0)*(x1-x0)
                if has_zero:
                    bv,touched=_value_brick_interior_z32(
                        data_flat,stride_z,stride_y,zero_flat,fixed_bins,dnx,dny,
                        x0,x1,y0,y1,z0,z1,ox,oy,oz,
                        il00,il01,il02,il10,il11,il12,il20,il21,il22,
                        rl00,rl01,rl02,rl10,rl11,rl12,rl20,rl21,rl22,
                        io0,io1,io2,ro0,ro1,ro2,
                        bins,minimum,maximum,inv_width,normalized_min,
                        zero_in_range,tile_joint,counts,zero_counts)
                else:
                    bv,touched=_value_brick_interior_nz32(
                        data_flat,stride_z,stride_y,fixed_bins,dnx,dny,
                        x0,x1,y0,y1,z0,z1,ox,oy,oz,
                        il00,il01,il02,il10,il11,il12,il20,il21,il22,
                        rl00,rl01,rl02,rl10,rl11,rl12,rl20,rl21,rl22,
                        io0,io1,io2,ro0,ro1,ro2,
                        bins,minimum,maximum,inv_width,normalized_min,
                        tile_joint,counts)
                valid+=bv
                touched_acc|=touched
                if has_zero:
                    since_flush+=1
                    if since_flush>=8:
                        _flush_value_tile32(touched_acc,bins,tile_joint,partial,partial_correction)
                        touched_acc=np.uint64(0);since_flush=0
                else:
                    _flush_value_tile32(touched_acc,bins,tile_joint,partial,partial_correction)
                    touched_acc=np.uint64(0)
                continue
        for z in range(z0,z1):
            q2=z-oz;fq2=np.float32(q2)
            zb0=io0+il02*q2;zb1=io1+il12*q2;zb2=io2+il22*q2
            zv0=fma32(rl02,fq2,ro0);zv1=fma32(rl12,fq2,ro1);zv2=fma32(rl22,fq2,ro2)
            z_off=z*plane
            for y in range(y0,y1):
                q1=y-oy;fq1=np.float32(q1)
                rb0=zb0+il01*q1;rb1=zb1+il11*q1;rb2=zb2+il21*q1
                rv0=fma32(rl01,fq1,zv0);rv1=fma32(rl11,fq1,zv1);rv2=fma32(rl21,fq1,zv2)
                row_n=z_off+y*dnx
                for x in range(x0,x1):
                    q0=x-ox;fq0=np.float32(q0)
                    b0=rb0+il00*q0;b1=rb1+il10*q0;b2=rb2+il20*q0
                    o0=fma32(rl00,fq0,rv0)
                    o1=fma32(rl10,fq0,rv1)
                    o2=fma32(rl20,fq0,rv2)
                    fb=int(fixed_bins[row_n+x])
                    if (safe or (np.isfinite(o0) and np.isfinite(o1) and np.isfinite(o2)
                                 and abs(o0)<=_FLOOR_SAFE and abs(o1)<=_FLOOR_SAFE and abs(o2)<=_FLOOR_SAFE)):
                        wx=_fast_floor32(o0);wy=_fast_floor32(o1);wz=_fast_floor32(o2)
                        ix_=b0+wx;iy_=b1+wy;iz_=b2+wz
                        if 0<=ix_<nx-1 and 0<=iy_<ny-1 and 0<=iz_<nz-1:
                            idx00=iz_*stride_z+iy_*stride_y+ix_
                            geometric+=1
                            if has_zero and zero_flat[idx00]:
                                if zero_in_range:
                                    zero_counts[fb]+=1
                                    valid+=1
                                continue
                            pixel=_interpolate_idx_interior32(
                                data_flat,idx00,stride_z,stride_y,
                                o0-np.float32(wx),o1-np.float32(wy),o2-np.float32(wz))
                            if pixel<minimum or pixel>maximum:
                                continue
                            term=pixel*inv_width-normalized_min
                            mbin=min(max(int(term),2),bins-3)
                            f=term-np.float32(mbin)
                            counts[fb]+=1
                            valid+=1
                            if ZERO<=f<_ONE:
                                w0,w1,w2,w3=_bspline_weights4_32(f)
                                parzen_value_add4_plain(tile_joint,fb,mbin,w0,w1,w2,w3)
                                touched_acc|=np.uint64(1)<<np.uint64(fb)
                            else:
                                for slot in range(4):
                                    arg=abs(np.float32(slot-1)-f)
                                    if arg<_ONE:
                                        w=fma32(arg*arg,fma32(_THREE,arg,-_SIX),_FOUR)*_INV6
                                    elif arg<TWO:
                                        t=TWO-arg
                                        w=(t*t*t)*_INV6
                                    else:
                                        w=ZERO
                                    tile_joint[fb,mbin-1+slot]+=w
                                touched_acc|=np.uint64(1)<<np.uint64(fb)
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
                    g,sample_valid=_accumulate_sample(
                        data,base,offset,fb,bins,minimum,maximum,
                        width,normalized_min,partial,partial_correction,counts)
                    geometric+=g;valid+=sample_valid
        if touched_acc!=np.uint64(0):
            _flush_value_tile32(touched_acc,bins,tile_joint,partial,partial_correction)
            touched_acc=np.uint64(0)
    if has_zero and zero_in_range:
        for fb in range(bins):
            zc=zero_counts[fb]
            if zc>0:
                counts[fb]+=zc
                cnt_f=np.float32(zc)
                for slot in range(4):
                    j=zero_mbin-1+slot
                    partial[fb,j],partial_correction[fb,j]=add32(
                        partial[fb,j],partial_correction[fb,j],cnt_f*zero_weights[slot])
    return geometric,valid


@njit(cache=True,fastmath=False,parallel=True)
def _histograms_bricks32(data,data_flat,fixed_bins,integer_linear,residual_linear,integer_offset,
                         residual_offset,origin,bins,minimum,maximum,width,inv_width,normalized_min,
                         parallel,dnz,dny,dnx,partial,partial_correction,counts,sizes,
                         joint,correction,total_counts,zero_support,zero_flat):
    zero_in_range,zero_mbin,zero_weights=_zero_bin_info(bins,minimum,maximum,width,normalized_min)
    chunks=partial.shape[0]
    nbx=(dnx+_BRICK_X-1)//_BRICK_X
    nby=(dny+_BRICK_Y-1)//_BRICK_Y
    nbz=(dnz+_BRICK_Z-1)//_BRICK_Z
    n_bricks=nbx*nby*nbz
    if parallel:
        for task in prange(chunks):
            ch=np.int64(task)
            b_start=(ch*n_bricks)//chunks
            b_end=((ch+1)*n_bricks)//chunks
            sizes[ch,0],sizes[ch,1]=_chunk_bricks32(
                data,data_flat,fixed_bins,integer_linear,residual_linear,
                integer_offset,residual_offset,origin,bins,minimum,maximum,
                width,inv_width,normalized_min,b_start,b_end,nbx,nby,dnz,dny,dnx,
                partial[ch],partial_correction[ch],counts[ch],
                zero_support,zero_flat,zero_in_range,zero_mbin,zero_weights)
    else:
        for ch in range(chunks):
            b_start=(ch*n_bricks)//chunks
            b_end=((ch+1)*n_bricks)//chunks
            sizes[ch,0],sizes[ch,1]=_chunk_bricks32(
                data,data_flat,fixed_bins,integer_linear,residual_linear,
                integer_offset,residual_offset,origin,bins,minimum,maximum,
                width,inv_width,normalized_min,b_start,b_end,nbx,nby,dnz,dny,dnx,
                partial[ch],partial_correction[ch],counts[ch],
                zero_support,zero_flat,zero_in_range,zero_mbin,zero_weights)
    joint.fill(ZERO);correction.fill(ZERO);total_counts.fill(0)
    geometric=valid=0
    for ch in range(chunks):
        geometric+=sizes[ch,0];valid+=sizes[ch,1]
    if parallel:
        for task in prange(bins):
            i=np.int64(task)
            c=0
            for ch in range(chunks):
                c+=counts[ch,i]
                for j in range(bins):
                    joint[i,j],correction[i,j]=add32(joint[i,j],correction[i,j],partial[ch,i,j])
            total_counts[i]=c
    else:
        for i in range(bins):
            c=0
            for ch in range(chunks):
                c+=counts[ch,i]
                for j in range(bins):
                    joint[i,j],correction[i,j]=add32(joint[i,j],correction[i,j],partial[ch,i,j])
            total_counts[i]=c
    return joint,total_counts,valid,geometric


@njit(cache=True,fastmath=False,parallel=True)
def _histograms(data,points,fixed_bins,integer_linear,residual_linear,integer_offset,
                residual_offset,origin,bins,minimum,maximum,width,normalized_min,parallel,points_are_integer,
                use_dense,dnz,dny,dnx,block,partial,partial_correction,counts,sizes,joint,correction,total_counts,zero_support):
    zero_in_range,zero_mbin,zero_weights=_zero_bin_info(bins,minimum,maximum,width,normalized_min)
    chunks=partial.shape[0]
    total_count=fixed_bins.size
    if parallel:
        for task in prange(chunks):
            chunk=np.int64(task)
            sizes[chunk,0],sizes[chunk,1]=_chunk(data,points,fixed_bins,integer_linear,
                residual_linear,integer_offset,residual_offset,origin,bins,minimum,maximum,
                width,normalized_min,chunk*block,min((chunk+1)*block,total_count),
                partial[chunk],partial_correction[chunk],counts[chunk],points_are_integer,
                use_dense,dnz,dny,dnx,zero_support,zero_in_range,zero_mbin,zero_weights)
    else:
        for chunk in range(chunks):
            sizes[chunk,0],sizes[chunk,1]=_chunk(data,points,fixed_bins,integer_linear,
                residual_linear,integer_offset,residual_offset,origin,bins,minimum,maximum,
                width,normalized_min,chunk*block,min((chunk+1)*block,total_count),
                partial[chunk],partial_correction[chunk],counts[chunk],points_are_integer,
                use_dense,dnz,dny,dnx,zero_support,zero_in_range,zero_mbin,zero_weights)
    joint.fill(ZERO);correction.fill(ZERO);total_counts.fill(0)
    geometric=valid=0
    for chunk in range(chunks):
        geometric+=sizes[chunk,0];valid+=sizes[chunk,1]
    if parallel:
        for task in prange(bins):
            i=np.int64(task)
            c=0
            for chunk in range(chunks):
                c+=counts[chunk,i]
                for j in range(bins):
                    joint[i,j],correction[i,j]=add32(joint[i,j],correction[i,j],partial[chunk,i,j])
            total_counts[i]=c
    else:
        for i in range(bins):
            c=0
            for chunk in range(chunks):
                c+=counts[chunk,i]
                for j in range(bins):
                    joint[i,j],correction[i,j]=add32(joint[i,j],correction[i,j],partial[chunk,i,j])
            total_counts[i]=c
    return joint,total_counts,valid,geometric


def value_histogram32(data,points,fixed_bins,mapping,bins,moving_range,width,normalized_min,*,points_are_integer=False,workspace=None,zero_support=None,dense_shape=None):
    """Return private borrowed PDFs when supplied with a reusable workspace."""
    parallel=len(fixed_bins)>=16384 and get_num_threads()>1
    workspace=ValueWorkspace32(len(fixed_bins),bins) if workspace is None else workspace
    if (workspace.count,workspace.bins)!=(len(fixed_bins),bins):
        raise ValueError('Value workspace must match sample count and bins')
    if zero_support is None:
        zero_support=workspace.empty_zero_support
    elif zero_support.shape!=data.shape or zero_support.dtype!=np.bool_ or not zero_support.flags.c_contiguous:
        raise ValueError('Zero support needs a matching contiguous Boolean volume')
    origin=mapping[4]
    use_dense=(
        dense_shape is not None and points_are_integer
        and int(np.prod(dense_shape))==len(fixed_bins)
        and np.all(np.isfinite(origin)) and np.all(origin==np.floor(origin))
    )
    dnz,dny,dnx=(int(dense_shape[0]),int(dense_shape[1]),int(dense_shape[2])) if use_dense else (1,1,1)
    w32=np.float32(width)
    inv_w32=np.float32(np.float32(1.0)/w32)
    if (use_dense and len(fixed_bins)>=16384 and data.flags.c_contiguous and bins<=64 and np.isfinite(inv_w32)
            and np.all(np.isfinite(mapping[1])) and np.all(np.isfinite(mapping[3]))):
        return _histograms_bricks32(
            data,data.ravel(),fixed_bins,*mapping[:4],origin,bins,
            np.float32(moving_range[0]),np.float32(moving_range[1]),
            w32,inv_w32,np.float32(normalized_min),parallel,dnz,dny,dnx,
            workspace.partial,workspace.partial_correction,workspace.counts,
            workspace.sizes,workspace.joint,workspace.correction,workspace.total_counts,
            zero_support,zero_support.ravel())
    return _histograms(data,points,fixed_bins,*mapping,bins,
        np.float32(moving_range[0]),np.float32(moving_range[1]),
        w32,np.float32(normalized_min),parallel,integer_plan_kind(points,mapping,points_are_integer),
        use_dense,dnz,dny,dnx,workspace.block,workspace.partial,workspace.partial_correction,workspace.counts,
        workspace.sizes,workspace.joint,workspace.correction,workspace.total_counts,zero_support)
