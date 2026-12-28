"""Reusable ordinary-FP32 inverse residual, norm and update kernels.

The two fields occupy the same grid. Integer voxel origins plus local FP32
offsets avoid world-coordinate cancellation and preserve small fractions.
Norms are accumulated with row-wise Kahan sums and a fixed pairwise merge.
No image-sized FP64 temporary or software-expanded floating point is used.
"""

import numpy as np
from llvmlite import ir
from numba import get_num_threads, njit, prange, types
from numba.core import cgutils
from numba.extending import intrinsic

from fast_ants.backends.cpu.fp32.kernels import ZERO
from fast_ants.backends.cpu.fp32.kernels import ONE
from fast_ants.backends.cpu.fp32.kernels import HALF
from fast_ants.backends.cpu.fp32.kernels import add32
from fast_ants.backends.cpu.fp32.norms import _control32


_F32 = ir.FloatType()
_V4F32 = ir.VectorType(_F32, 4)
_I32 = ir.IntType(32)
_SHUFFLE_SPLAT4 = ir.Constant(ir.VectorType(_I32, 4), [0, 0, 0, 0])


def _splat4(builder, value):
    vec = builder.insert_element(ir.Constant(_V4F32, ir.Undefined), value, ir.Constant(_I32, 0))
    return builder.shuffle_vector(vec, vec, _SHUFFLE_SPLAT4)


def _load4(builder, data_ptr, elem_offset):
    ptr = builder.bitcast(builder.gep(data_ptr, [elem_offset]), _V4F32.as_pointer())
    return builder.load(ptr, align=4)


def _lerp4(builder, a, b, t):
    # Strict IEEE-754 a + (b - a) * t without FMA contraction.
    return builder.fadd(a, builder.fmul(builder.fsub(b, a), t))


@intrinsic
def _trilinear_vec4_interior4(typingctx, data, base00, ny_nx, nx, dx, dy, dz):
    if (not isinstance(data, types.Array) or data.dtype != types.float32
            or data.ndim != 4 or data.layout != 'C'):
        raise TypeError('Packed4 SIMD trilinear requires contiguous FP32 (nz,ny,nx,4) array')
    result_type = types.UniTuple(types.float32, 3)

    def codegen(context, builder, signature, arguments):
        arr = context.make_array(signature.args[0])(context, builder, arguments[0])
        b00 = context.cast(builder, arguments[1], signature.args[1], types.intp)
        plane = context.cast(builder, arguments[2], signature.args[2], types.intp)
        width = context.cast(builder, arguments[3], signature.args[3], types.intp)
        four = ir.Constant(b00.type, 4)
        two = ir.Constant(b00.type, 2)
        b01 = builder.add(b00, width)
        b10 = builder.add(b00, plane)
        b11 = builder.add(b10, width)
        o00 = builder.shl(b00, two)
        o01 = builder.shl(b01, two)
        o10 = builder.shl(b10, two)
        o11 = builder.shl(b11, two)
        fdx = _splat4(builder, arguments[4])
        fdy = _splat4(builder, arguments[5])
        fdz = _splat4(builder, arguments[6])
        v000 = _load4(builder, arr.data, o00)
        v001 = _load4(builder, arr.data, builder.add(o00, four))
        v010 = _load4(builder, arr.data, o01)
        v011 = _load4(builder, arr.data, builder.add(o01, four))
        v100 = _load4(builder, arr.data, o10)
        v101 = _load4(builder, arr.data, builder.add(o10, four))
        v110 = _load4(builder, arr.data, o11)
        v111 = _load4(builder, arr.data, builder.add(o11, four))
        a = _lerp4(builder, v000, v001, fdx)
        b = _lerp4(builder, v010, v011, fdx)
        c = _lerp4(builder, v100, v101, fdx)
        d = _lerp4(builder, v110, v111, fdx)
        lo = _lerp4(builder, a, b, fdy)
        hi = _lerp4(builder, c, d, fdy)
        res = _lerp4(builder, lo, hi, fdz)
        vals = [builder.extract_element(res, ir.Constant(_I32, i)) for i in range(3)]
        return context.make_tuple(builder, result_type, vals)

    return result_type(data, base00, ny_nx, nx, dx, dy, dz), codegen


@intrinsic
def _trilinear_vec4_clamped4(typingctx, data, x0, x1, y0, y1, z0, z1, dx, dy, dz):
    if (not isinstance(data, types.Array) or data.dtype != types.float32
            or data.ndim != 4 or data.layout != 'C'):
        raise TypeError('Packed4 SIMD trilinear requires contiguous FP32 (nz,ny,nx,4) array')
    result_type = types.UniTuple(types.float32, 3)

    def codegen(context, builder, signature, arguments):
        arr = context.make_array(signature.args[0])(context, builder, arguments[0])
        _, ny, nx, _ = cgutils.unpack_tuple(builder, arr.shape, 4)
        ix0, ix1, iy0, iy1, iz0, iz1 = [
            context.cast(builder, arguments[i], signature.args[i], types.intp)
            for i in range(1, 7)
        ]
        two = ir.Constant(nx.type, 2)
        z0y0 = builder.mul(builder.add(builder.mul(iz0, ny), iy0), nx)
        z0y1 = builder.mul(builder.add(builder.mul(iz0, ny), iy1), nx)
        z1y0 = builder.mul(builder.add(builder.mul(iz1, ny), iy0), nx)
        z1y1 = builder.mul(builder.add(builder.mul(iz1, ny), iy1), nx)
        fdx = _splat4(builder, arguments[7])
        fdy = _splat4(builder, arguments[8])
        fdz = _splat4(builder, arguments[9])
        v000 = _load4(builder, arr.data, builder.shl(builder.add(z0y0, ix0), two))
        v001 = _load4(builder, arr.data, builder.shl(builder.add(z0y0, ix1), two))
        v010 = _load4(builder, arr.data, builder.shl(builder.add(z0y1, ix0), two))
        v011 = _load4(builder, arr.data, builder.shl(builder.add(z0y1, ix1), two))
        v100 = _load4(builder, arr.data, builder.shl(builder.add(z1y0, ix0), two))
        v101 = _load4(builder, arr.data, builder.shl(builder.add(z1y0, ix1), two))
        v110 = _load4(builder, arr.data, builder.shl(builder.add(z1y1, ix0), two))
        v111 = _load4(builder, arr.data, builder.shl(builder.add(z1y1, ix1), two))
        a = _lerp4(builder, v000, v001, fdx)
        b = _lerp4(builder, v010, v011, fdx)
        c = _lerp4(builder, v100, v101, fdx)
        d = _lerp4(builder, v110, v111, fdx)
        lo = _lerp4(builder, a, b, fdy)
        hi = _lerp4(builder, c, d, fdy)
        res = _lerp4(builder, lo, hi, fdz)
        vals = [builder.extract_element(res, ir.Constant(_I32, i)) for i in range(3)]
        return context.make_tuple(builder, result_type, vals)

    return result_type(data, x0, x1, y0, y1, z0, z1, dx, dy, dz), codegen


class InverseWorkspace32:
    """Private scratch; returned buffers are invalidated when reused.

    ``output`` can be updated in place within one inversion. A caller reusing
    this workspace for another inversion must provide a separately owned
    output if the previous result is still live or is the new forward field.
    """
    def __init__(self, shape, packed=False):
        shape=tuple(shape)
        if len(shape)!=3 or any(not isinstance(n,(int,np.integer)) or n<=0 for n in shape):
            raise ValueError('Inverse workspace needs three positive grid dimensions')
        self.shape=shape
        self.residual=np.empty((3,*shape),np.float32)
        self.norms=np.empty(shape,np.float32)
        self.partials=np.empty((shape[0]*shape[1],2),np.float32)
        self.finite=np.empty(shape[:2],np.bool_)
        self.output=np.empty((3,*shape),np.float32)
        if packed:
            self.packed=np.empty((*shape,4),np.float32)
            self.packed_cur=np.empty((*shape,4),np.float32)
            self.packed_res=np.empty((*shape,4),np.float32)
        else:
            self.packed=None
            self.packed_cur=None
            self.packed_res=None
        self.serial_mean_guard_used=False


@njit(cache=True,fastmath=False,parallel=True)
def _pack_field32_into3(values,packed):
    _,nz,ny,nx=values.shape
    for task in prange(nz*ny):
        row=np.int64(task)
        z,y=row//ny,row%ny
        for x in range(nx):
            packed[z,y,x,0]=values[0,z,y,x]
            packed[z,y,x,1]=values[1,z,y,x]
            packed[z,y,x,2]=values[2,z,y,x]
    return packed


@njit(cache=True,fastmath=False,parallel=True)
def pack_field32_into4(values,packed):
    _,nz,ny,nx=values.shape
    for task in prange(nz*ny):
        row=np.int64(task)
        z,y=row//ny,row%ny
        for x in range(nx):
            packed[z,y,x,0]=values[0,z,y,x]
            packed[z,y,x,1]=values[1,z,y,x]
            packed[z,y,x,2]=values[2,z,y,x]
            packed[z,y,x,3]=ZERO
    return packed


def pack_field32_into(values,packed):
    if packed.shape[3]==4:
        return pack_field32_into4(values,packed)
    return _pack_field32_into3(values,packed)


@njit(cache=True,fastmath=False,inline='always')
def _fast_floor32(x):
    i=int(x)
    return i-1 if x<np.float32(i) else i


@njit(cache=True,fastmath=False,inline='always')
def _axis32(base, offset, size):
    if not np.isfinite(offset):
        return 0,0,ZERO,False
    whole=_fast_floor32(offset) if abs(offset)<=4194304.0 else int(np.floor(offset))
    fraction=offset-np.float32(whole)
    index=base+whole
    if 0<=index<size-1:
        return index,index+1,fraction,True
    valid=not (index < -1 or (index == -1 and fraction < HALF) or
               index >= size or (index == size-1 and fraction >= HALF))
    if index<0:
        index,fraction=0,ZERO
    elif index>=size-1:
        index,fraction=size-1,ZERO
    return index,min(index+1,size-1),fraction,valid


@njit(cache=True,fastmath=False,inline='always')
def _sample_component32(data,c,x0,x1,y0,y1,z0,z1,dx,dy,dz):
    a=data[c,z0,y0,x0]+(data[c,z0,y0,x1]-data[c,z0,y0,x0])*dx
    b=data[c,z0,y1,x0]+(data[c,z0,y1,x1]-data[c,z0,y1,x0])*dx
    low=data[c,z1,y0,x0]+(data[c,z1,y0,x1]-data[c,z1,y0,x0])*dx
    high=data[c,z1,y1,x0]+(data[c,z1,y1,x1]-data[c,z1,y1,x0])*dx
    lo,hi=a+(b-a)*dy,low+(high-low)*dy
    return lo+(hi-lo)*dz


@njit(cache=True,fastmath=False,inline='always')
def _sample_component_packed32(data,c,x0,x1,y0,y1,z0,z1,dx,dy,dz):
    a=data[z0,y0,x0,c]+(data[z0,y0,x1,c]-data[z0,y0,x0,c])*dx
    b=data[z0,y1,x0,c]+(data[z0,y1,x1,c]-data[z0,y1,x0,c])*dx
    low=data[z1,y0,x0,c]+(data[z1,y0,x1,c]-data[z1,y0,x0,c])*dx
    high=data[z1,y1,x0,c]+(data[z1,y1,x1,c]-data[z1,y1,x0,c])*dx
    lo,hi=a+(b-a)*dy,low+(high-low)*dy
    return lo+(hi-lo)*dz


@njit(cache=True,fastmath=False,inline='always')
def _fast_clip_setup32(sp0,sp1,sp2,limit):
    if (np.isfinite(sp0) and np.isfinite(sp1) and np.isfinite(sp2)
            and 1e-20 <= sp0 <= 1e20 and 1e-20 <= sp1 <= 1e20 and 1e-20 <= sp2 <= 1e20
            and np.isfinite(limit) and 1e-20 <= limit <= 1e15):
        inv0=ONE/sp0;inv1=ONE/sp1;inv2=ONE/sp2
        b=limit*np.float32(0.999)
        bsq=b*b
        if np.isfinite(inv0) and np.isfinite(inv1) and np.isfinite(inv2) and np.isfinite(bsq) and bsq > ZERO:
            return True,inv0,inv1,inv2,bsq
    return False,ZERO,ZERO,ZERO,ZERO


@njit(cache=True,fastmath=False,inline='always')
def _clip_factor32(r0,r1,r2,sp0,sp1,sp2,limit,use_fast,inv0,inv1,inv2,bsq):
    if use_fast:
        q0=r0*inv0;q1=r1*inv1;q2=r2*inv2
        if q0*q0+q1*q1+q2*q2 < bsq:
            return ONE
    c0=r0/sp0;c1=r1/sp1;c2=r2/sp2
    norm=np.sqrt(c0*c0+c1*c1+c2*c2)
    return limit/norm if norm>limit else ONE


@njit(cache=True,fastmath=False,inline='always')
def _accum_block16_add32(total,correction,blk,cnt,norm):
    if np.isfinite(norm) and np.isfinite(blk):
        blk+=norm
        cnt+=1
        if cnt==16:
            if np.isfinite(total):
                total,correction=add32(total,correction,blk)
            else:
                total+=blk
                correction=ZERO
            blk=ZERO;cnt=0
    else:
        if cnt>0:
            if np.isfinite(total) and np.isfinite(blk):
                total,correction=add32(total,correction,blk)
            else:
                total+=blk
                correction=ZERO
            blk=ZERO;cnt=0
        total+=norm
        correction=ZERO
    return total,correction,blk,cnt


@njit(cache=True,fastmath=False,inline='always')
def _accum_block16_flush32(total,correction,blk,cnt):
    if cnt>0:
        if np.isfinite(total) and np.isfinite(blk):
            total,correction=add32(total,correction,blk)
        else:
            total+=blk
            correction=ZERO
    return total


@njit(cache=True,fastmath=False,parallel=True)
def _reduce_partials32(partials,count,use_parallel):
    stride=1
    while stride<count:
        step=2*stride
        n_pairs=0 if count<=stride else (count-stride+step-1)//step
        if use_parallel and n_pairs>=64:
            for p in prange(n_pairs):
                row=np.int64(p)*step
                other=row+stride
                partials[row,0]+=partials[other,0]
                partials[row,1]=max(partials[row,1],partials[other,1])
        else:
            for p in range(n_pairs):
                row=p*step
                other=row+stride
                partials[row,0]+=partials[other,0]
                partials[row,1]=max(partials[row,1],partials[other,1])
        stride=step
    return partials[0,0],partials[0,1]


@njit(cache=True,fastmath=False,error_model='numpy')
def _residual_row32(outer,current,inverse,spacing,residual,norms,store_residual,store_norms,z,y):
    _,nz,ny,nx=current.shape
    total,correction,blk,maximum=ZERO,ZERO,ZERO,ZERO
    cnt=0
    finite=True
    inv00,inv01,inv02=inverse[0,0],inverse[0,1],inverse[0,2]
    inv10,inv11,inv12=inverse[1,0],inverse[1,1],inverse[1,2]
    inv20,inv21,inv22=inverse[2,0],inverse[2,1],inverse[2,2]
    sp0,sp1,sp2=spacing[0],spacing[1],spacing[2]
    for x in range(nx):
        u0,u1,u2=current[0,z,y,x],current[1,z,y,x],current[2,z,y,x]
        dx=inv00*u0+inv01*u1+inv02*u2
        dy=inv10*u0+inv11*u1+inv12*u2
        dz=inv20*u0+inv21*u1+inv22*u2
        v0,v1,v2=u0,u1,u2
        if abs(dx)<=4194304.0 and abs(dy)<=4194304.0 and abs(dz)<=4194304.0:
            wx=_fast_floor32(dx);ix=x+wx
            wy=_fast_floor32(dy);iy=y+wy
            wz=_fast_floor32(dz);iz=z+wz
            if 0<=ix<nx-1 and 0<=iy<ny-1 and 0<=iz<nz-1:
                fx=dx-np.float32(wx);fy=dy-np.float32(wy);fz=dz-np.float32(wz)
                v0=u0+_sample_component32(outer,0,ix,ix+1,iy,iy+1,iz,iz+1,fx,fy,fz)
                v1=u1+_sample_component32(outer,1,ix,ix+1,iy,iy+1,iz,iz+1,fx,fy,fz)
                v2=u2+_sample_component32(outer,2,ix,ix+1,iy,iy+1,iz,iz+1,fx,fy,fz)
            else:
                x0,x1,fx,vx=_axis32(x,dx,nx)
                y0,y1,fy,vy=_axis32(y,dy,ny)
                z0,z1,fz,vz=_axis32(z,dz,nz)
                if vx and vy and vz:
                    v0=u0+_sample_component32(outer,0,x0,x1,y0,y1,z0,z1,fx,fy,fz)
                    v1=u1+_sample_component32(outer,1,x0,x1,y0,y1,z0,z1,fx,fy,fz)
                    v2=u2+_sample_component32(outer,2,x0,x1,y0,y1,z0,z1,fx,fy,fz)
        else:
            x0,x1,fx,vx=_axis32(x,dx,nx)
            y0,y1,fy,vy=_axis32(y,dy,ny)
            z0,z1,fz,vz=_axis32(z,dz,nz)
            if vx and vy and vz:
                v0=u0+_sample_component32(outer,0,x0,x1,y0,y1,z0,z1,fx,fy,fz)
                v1=u1+_sample_component32(outer,1,x0,x1,y0,y1,z0,z1,fx,fy,fz)
                v2=u2+_sample_component32(outer,2,x0,x1,y0,y1,z0,z1,fx,fy,fz)
        if store_residual:
            residual[0,z,y,x]=v0
            residual[1,z,y,x]=v1
            residual[2,z,y,x]=v2
        if not (np.isfinite(v0) and np.isfinite(v1) and np.isfinite(v2)):
            finite=False
        c0=v0/sp0;c1=v1/sp1;c2=v2/sp2
        norm=np.sqrt(c0*c0+c1*c1+c2*c2)
        if store_norms:
            norms[z,y,x]=norm
        maximum=max(maximum,norm)
        total,correction,blk,cnt=_accum_block16_add32(total,correction,blk,cnt,norm)
    total=_accum_block16_flush32(total,correction,blk,cnt)
    return finite,total,maximum


@njit(cache=True,fastmath=False,error_model='numpy')
def _residual_packed_row32(outer_packed,current,inverse,spacing,residual,norms,store_residual,store_norms,z,y):
    _,nz,ny,nx=current.shape
    total,correction,blk,maximum=ZERO,ZERO,ZERO,ZERO
    cnt=0
    finite=True
    inv00,inv01,inv02=inverse[0,0],inverse[0,1],inverse[0,2]
    inv10,inv11,inv12=inverse[1,0],inverse[1,1],inverse[1,2]
    inv20,inv21,inv22=inverse[2,0],inverse[2,1],inverse[2,2]
    sp0,sp1,sp2=spacing[0],spacing[1],spacing[2]
    for x in range(nx):
        u0,u1,u2=current[0,z,y,x],current[1,z,y,x],current[2,z,y,x]
        dx=inv00*u0+inv01*u1+inv02*u2
        dy=inv10*u0+inv11*u1+inv12*u2
        dz=inv20*u0+inv21*u1+inv22*u2
        x0,x1,fx,vx=_axis32(x,dx,nx)
        y0,y1,fy,vy=_axis32(y,dy,ny)
        z0,z1,fz,vz=_axis32(z,dz,nz)
        if vx and vy and vz:
            v0=u0+_sample_component_packed32(outer_packed,0,x0,x1,y0,y1,z0,z1,fx,fy,fz)
            v1=u1+_sample_component_packed32(outer_packed,1,x0,x1,y0,y1,z0,z1,fx,fy,fz)
            v2=u2+_sample_component_packed32(outer_packed,2,x0,x1,y0,y1,z0,z1,fx,fy,fz)
        else:
            v0,v1,v2=u0,u1,u2
        if store_residual:
            residual[0,z,y,x]=v0
            residual[1,z,y,x]=v1
            residual[2,z,y,x]=v2
        if not (np.isfinite(v0) and np.isfinite(v1) and np.isfinite(v2)):
            finite=False
        c0=v0/sp0;c1=v1/sp1;c2=v2/sp2
        norm=np.sqrt(c0*c0+c1*c1+c2*c2)
        if store_norms:
            norms[z,y,x]=norm
        maximum=max(maximum,norm)
        total,correction,blk,cnt=_accum_block16_add32(total,correction,blk,cnt,norm)
    total=_accum_block16_flush32(total,correction,blk,cnt)
    return finite,total,maximum


@njit(cache=True,fastmath=False,error_model='numpy',inline='always')
def _sample_outer_packed4_32(outer_p4,z,y,x,dx,dy,dz,nz,ny,nx,ny_nx):
    if abs(dx)<=4194304.0 and abs(dy)<=4194304.0 and abs(dz)<=4194304.0:
        wx=_fast_floor32(dx);ix=x+wx
        wy=_fast_floor32(dy);iy=y+wy
        wz=_fast_floor32(dz);iz=z+wz
        if 0<=ix<nx-1 and 0<=iy<ny-1 and 0<=iz<nz-1:
            fx=dx-np.float32(wx);fy=dy-np.float32(wy);fz=dz-np.float32(wz)
            base00=np.int64(iz)*ny_nx+np.int64(iy)*nx+np.int64(ix)
            return _trilinear_vec4_interior4(outer_p4,base00,ny_nx,nx,fx,fy,fz)
    x0,x1,fx,vx=_axis32(x,dx,nx)
    y0,y1,fy,vy=_axis32(y,dy,ny)
    z0,z1,fz,vz=_axis32(z,dz,nz)
    if vx and vy and vz:
        return _trilinear_vec4_clamped4(outer_p4,x0,x1,y0,y1,z0,z1,fx,fy,fz)
    return ZERO,ZERO,ZERO


@njit(cache=True,fastmath=False,error_model='numpy')
def _residual_packed4_row32(outer_p4,current_p4,current_soa,cur_is_packed,
                            inv00,inv01,inv02,inv10,inv11,inv12,inv20,inv21,inv22,
                            sp0,sp1,sp2,residual_p4,residual_soa,store_p4,store_soa,
                            norms,store_norms,z,y,nz,ny,nx,ny_nx):
    total,correction,blk,maximum=ZERO,ZERO,ZERO,ZERO
    cnt=0
    finite=True
    for x in range(nx):
        if cur_is_packed:
            u0=current_p4[z,y,x,0];u1=current_p4[z,y,x,1];u2=current_p4[z,y,x,2]
        else:
            u0=current_soa[0,z,y,x];u1=current_soa[1,z,y,x];u2=current_soa[2,z,y,x]
        dx=inv00*u0+inv01*u1+inv02*u2
        dy=inv10*u0+inv11*u1+inv12*u2
        dz=inv20*u0+inv21*u1+inv22*u2
        d0,d1,d2=_sample_outer_packed4_32(outer_p4,z,y,x,dx,dy,dz,nz,ny,nx,ny_nx)
        v0=u0+d0;v1=u1+d1;v2=u2+d2
        if store_p4:
            residual_p4[z,y,x,0]=v0
            residual_p4[z,y,x,1]=v1
            residual_p4[z,y,x,2]=v2
            residual_p4[z,y,x,3]=ZERO
        if store_soa:
            residual_soa[0,z,y,x]=v0
            residual_soa[1,z,y,x]=v1
            residual_soa[2,z,y,x]=v2
        if not (np.isfinite(v0) and np.isfinite(v1) and np.isfinite(v2)):
            finite=False
        c0=v0/sp0;c1=v1/sp1;c2=v2/sp2
        norm=np.sqrt(c0*c0+c1*c1+c2*c2)
        if store_norms:
            norms[z,y,x]=norm
        maximum=max(maximum,norm)
        total,correction,blk,cnt=_accum_block16_add32(total,correction,blk,cnt,norm)
    total=_accum_block16_flush32(total,correction,blk,cnt)
    return finite,total,maximum


@njit(cache=True,fastmath=False,parallel=True)
def _residual_into32(outer,current,inverse,spacing,residual,norms,partials,
                     finite,store_residual,store_norms,use_parallel):
    _,nz,ny,nx=current.shape
    count=nz*ny
    if use_parallel:
        for task in prange(count):
            row=np.int64(task);z,y=row//ny,row%ny
            finite[z,y],partials[row,0],partials[row,1]=_residual_row32(
                outer,current,inverse,spacing,residual,norms,store_residual,store_norms,z,y)
    else:
        for row in range(count):
            z,y=row//ny,row%ny
            finite[z,y],partials[row,0],partials[row,1]=_residual_row32(
                outer,current,inverse,spacing,residual,norms,store_residual,store_norms,z,y)
    total,maximum=_reduce_partials32(partials,count,use_parallel)
    return total/np.float32(nz*ny*nx),maximum


@njit(cache=True,fastmath=False,parallel=True)
def _residual_packed_into32(outer_packed,current,inverse,spacing,residual,norms,partials,
                            finite,store_residual,store_norms,use_parallel):
    _,nz,ny,nx=current.shape
    count=nz*ny
    if use_parallel:
        for task in prange(count):
            row=np.int64(task);z,y=row//ny,row%ny
            finite[z,y],partials[row,0],partials[row,1]=_residual_packed_row32(
                outer_packed,current,inverse,spacing,residual,norms,store_residual,store_norms,z,y)
    else:
        for row in range(count):
            z,y=row//ny,row%ny
            finite[z,y],partials[row,0],partials[row,1]=_residual_packed_row32(
                outer_packed,current,inverse,spacing,residual,norms,store_residual,store_norms,z,y)
    total,maximum=_reduce_partials32(partials,count,use_parallel)
    return total/np.float32(nz*ny*nx),maximum


@njit(cache=True,fastmath=False,parallel=True)
def _residual_packed4_into32(outer_p4,current_p4,current_soa,cur_is_packed,inverse,spacing,
                             residual_p4,residual_soa,store_p4,store_soa,norms,partials,
                             finite,store_norms,use_parallel):
    nz,ny,nx,_=outer_p4.shape
    ny_nx=np.int64(ny)*np.int64(nx)
    count=nz*ny
    inv00,inv01,inv02=inverse[0,0],inverse[0,1],inverse[0,2]
    inv10,inv11,inv12=inverse[1,0],inverse[1,1],inverse[1,2]
    inv20,inv21,inv22=inverse[2,0],inverse[2,1],inverse[2,2]
    sp0,sp1,sp2=spacing[0],spacing[1],spacing[2]
    if use_parallel:
        for task in prange(count):
            row=np.int64(task);z,y=row//ny,row%ny
            finite[z,y],partials[row,0],partials[row,1]=_residual_packed4_row32(
                outer_p4,current_p4,current_soa,cur_is_packed,
                inv00,inv01,inv02,inv10,inv11,inv12,inv20,inv21,inv22,
                sp0,sp1,sp2,residual_p4,residual_soa,store_p4,store_soa,
                norms,store_norms,z,y,nz,ny,nx,ny_nx)
    else:
        for row in range(count):
            z,y=row//ny,row%ny
            finite[z,y],partials[row,0],partials[row,1]=_residual_packed4_row32(
                outer_p4,current_p4,current_soa,cur_is_packed,
                inv00,inv01,inv02,inv10,inv11,inv12,inv20,inv21,inv22,
                sp0,sp1,sp2,residual_p4,residual_soa,store_p4,store_soa,
                norms,store_norms,z,y,nz,ny,nx,ny_nx)
    total,maximum=_reduce_partials32(partials,count,use_parallel)
    return total/np.float32(nz*ny*nx),maximum


@njit(cache=True,fastmath=False,error_model='numpy',inline='always')
def _flush_blk16(tot,corr,blk):
    if np.isfinite(blk) and np.isfinite(tot):
        return add32(tot,corr,blk)
    return tot+blk,ZERO


@njit(cache=True,fastmath=False,error_model='numpy',inline='always')
def _row_all_finite_p4(cur_p4,res_p4,z,y,nx,check_cur):
    for x in range(nx):
        if check_cur:
            if not (np.isfinite(cur_p4[z,y,x,0]) and np.isfinite(cur_p4[z,y,x,1]) and np.isfinite(cur_p4[z,y,x,2])):
                return False
        if not (np.isfinite(res_p4[z,y,x,0]) and np.isfinite(res_p4[z,y,x,1]) and np.isfinite(res_p4[z,y,x,2])):
            return False
    return True


@njit(cache=True,fastmath=False,error_model='numpy',parallel=True)
def _zero_res_stats_packed4_into32(outer_p4,spacing,partials,finite,use_parallel):
    nz,ny,nx,_=outer_p4.shape
    count=nz*ny
    sp0,sp1,sp2=spacing[0],spacing[1],spacing[2]
    sp_ok=(np.isfinite(sp0) and np.isfinite(sp1) and np.isfinite(sp2) and sp0>ZERO and sp1>ZERO and sp2>ZERO)
    if use_parallel:
        for task in prange(count):
            row=np.int64(task);z,y=row//ny,row%ny
            tot,corr,mx=ZERO,ZERO,ZERO
            for x0 in range(0,nx,16):
                x1=min(x0+16,nx)
                blk=ZERO
                for x in range(x0,x1):
                    v0=ZERO+outer_p4[z,y,x,0];v1=ZERO+outer_p4[z,y,x,1];v2=ZERO+outer_p4[z,y,x,2]
                    c0=v0/sp0;c1=v1/sp1;c2=v2/sp2
                    nm=np.sqrt(c0*c0+c1*c1+c2*c2)
                    blk+=nm
                    if nm>mx:mx=nm
                tot,corr=_flush_blk16(tot,corr,blk)
            finite[z,y]=True if (sp_ok and np.isfinite(tot)) else _row_all_finite_p4(outer_p4,outer_p4,z,y,nx,False)
            partials[row,0]=tot;partials[row,1]=mx
    else:
        for row in range(count):
            z,y=row//ny,row%ny
            tot,corr,mx=ZERO,ZERO,ZERO
            for x0 in range(0,nx,16):
                x1=min(x0+16,nx)
                blk=ZERO
                for x in range(x0,x1):
                    v0=ZERO+outer_p4[z,y,x,0];v1=ZERO+outer_p4[z,y,x,1];v2=ZERO+outer_p4[z,y,x,2]
                    c0=v0/sp0;c1=v1/sp1;c2=v2/sp2
                    nm=np.sqrt(c0*c0+c1*c1+c2*c2)
                    blk+=nm
                    if nm>mx:mx=nm
                tot,corr=_flush_blk16(tot,corr,blk)
            finite[z,y]=True if (sp_ok and np.isfinite(tot)) else _row_all_finite_p4(outer_p4,outer_p4,z,y,nx,False)
            partials[row,0]=tot;partials[row,1]=mx
    total,maximum=_reduce_partials32(partials,count,use_parallel)
    return total/np.float32(nz*ny*nx),maximum


@njit(cache=True,fastmath=False,error_model='numpy',parallel=True)
def _residual_packed4_from_soa_to_p4_into32(outer_p4,cur_soa,inverse,spacing,out_res_p4,
                                            partials,finite,use_parallel):
    nz,ny,nx,_=outer_p4.shape
    ny_nx=np.int64(ny)*np.int64(nx)
    count=nz*ny
    inv00,inv01,inv02=inverse[0,0],inverse[0,1],inverse[0,2]
    inv10,inv11,inv12=inverse[1,0],inverse[1,1],inverse[1,2]
    inv20,inv21,inv22=inverse[2,0],inverse[2,1],inverse[2,2]
    sp0,sp1,sp2=spacing[0],spacing[1],spacing[2]
    sp_ok=(np.isfinite(sp0) and np.isfinite(sp1) and np.isfinite(sp2) and sp0>ZERO and sp1>ZERO and sp2>ZERO)
    if use_parallel:
        for task in prange(count):
            row=np.int64(task);z,y=row//ny,row%ny
            tot,corr,mx=ZERO,ZERO,ZERO
            for x0 in range(0,nx,16):
                x1=min(x0+16,nx)
                blk=ZERO
                for x in range(x0,x1):
                    u0=cur_soa[0,z,y,x];u1=cur_soa[1,z,y,x];u2=cur_soa[2,z,y,x]
                    dx=inv00*u0+inv01*u1+inv02*u2
                    dy=inv10*u0+inv11*u1+inv12*u2
                    dz=inv20*u0+inv21*u1+inv22*u2
                    d0,d1,d2=_sample_outer_packed4_32(outer_p4,z,y,x,dx,dy,dz,nz,ny,nx,ny_nx)
                    v0=u0+d0;v1=u1+d1;v2=u2+d2
                    out_res_p4[z,y,x,0]=v0;out_res_p4[z,y,x,1]=v1;out_res_p4[z,y,x,2]=v2
                    c0=v0/sp0;c1=v1/sp1;c2=v2/sp2
                    nm=np.sqrt(c0*c0+c1*c1+c2*c2)
                    blk+=nm
                    if nm>mx:mx=nm
                tot,corr=_flush_blk16(tot,corr,blk)
            finite[z,y]=True if (sp_ok and np.isfinite(tot)) else _row_all_finite_p4(out_res_p4,out_res_p4,z,y,nx,False)
            partials[row,0]=tot;partials[row,1]=mx
    else:
        for row in range(count):
            z,y=row//ny,row%ny
            tot,corr,mx=ZERO,ZERO,ZERO
            for x0 in range(0,nx,16):
                x1=min(x0+16,nx)
                blk=ZERO
                for x in range(x0,x1):
                    u0=cur_soa[0,z,y,x];u1=cur_soa[1,z,y,x];u2=cur_soa[2,z,y,x]
                    dx=inv00*u0+inv01*u1+inv02*u2
                    dy=inv10*u0+inv11*u1+inv12*u2
                    dz=inv20*u0+inv21*u1+inv22*u2
                    d0,d1,d2=_sample_outer_packed4_32(outer_p4,z,y,x,dx,dy,dz,nz,ny,nx,ny_nx)
                    v0=u0+d0;v1=u1+d1;v2=u2+d2
                    out_res_p4[z,y,x,0]=v0;out_res_p4[z,y,x,1]=v1;out_res_p4[z,y,x,2]=v2
                    c0=v0/sp0;c1=v1/sp1;c2=v2/sp2
                    nm=np.sqrt(c0*c0+c1*c1+c2*c2)
                    blk+=nm
                    if nm>mx:mx=nm
                tot,corr=_flush_blk16(tot,corr,blk)
            finite[z,y]=True if (sp_ok and np.isfinite(tot)) else _row_all_finite_p4(out_res_p4,out_res_p4,z,y,nx,False)
            partials[row,0]=tot;partials[row,1]=mx
    total,maximum=_reduce_partials32(partials,count,use_parallel)
    return total/np.float32(nz*ny*nx),maximum


@njit(cache=True,fastmath=False,error_model='numpy',parallel=True)
def _residual_packed4_from_p4_stats_into32(outer_p4,cur_p4,inverse,spacing,
                                           partials,finite,use_parallel):
    nz,ny,nx,_=outer_p4.shape
    ny_nx=np.int64(ny)*np.int64(nx)
    count=nz*ny
    inv00,inv01,inv02=inverse[0,0],inverse[0,1],inverse[0,2]
    inv10,inv11,inv12=inverse[1,0],inverse[1,1],inverse[1,2]
    inv20,inv21,inv22=inverse[2,0],inverse[2,1],inverse[2,2]
    sp0,sp1,sp2=spacing[0],spacing[1],spacing[2]
    sp_ok=(np.isfinite(sp0) and np.isfinite(sp1) and np.isfinite(sp2) and sp0>ZERO and sp1>ZERO and sp2>ZERO)
    if use_parallel:
        for task in prange(count):
            row=np.int64(task);z,y=row//ny,row%ny
            tot,corr,mx=ZERO,ZERO,ZERO;ok_row=True
            for x0 in range(0,nx,16):
                x1=min(x0+16,nx)
                blk=ZERO
                for x in range(x0,x1):
                    u0=cur_p4[z,y,x,0];u1=cur_p4[z,y,x,1];u2=cur_p4[z,y,x,2]
                    dx=inv00*u0+inv01*u1+inv02*u2
                    dy=inv10*u0+inv11*u1+inv12*u2
                    dz=inv20*u0+inv21*u1+inv22*u2
                    d0,d1,d2=_sample_outer_packed4_32(outer_p4,z,y,x,dx,dy,dz,nz,ny,nx,ny_nx)
                    v0=u0+d0;v1=u1+d1;v2=u2+d2
                    if not (sp_ok and np.isfinite(v0) and np.isfinite(v1) and np.isfinite(v2)):
                        if not (np.isfinite(v0) and np.isfinite(v1) and np.isfinite(v2)):
                            ok_row=False
                    c0=v0/sp0;c1=v1/sp1;c2=v2/sp2
                    nm=np.sqrt(c0*c0+c1*c1+c2*c2)
                    blk+=nm
                    if nm>mx:mx=nm
                tot,corr=_flush_blk16(tot,corr,blk)
            finite[z,y]=ok_row
            partials[row,0]=tot;partials[row,1]=mx
    else:
        for row in range(count):
            z,y=row//ny,row%ny
            tot,corr,mx=ZERO,ZERO,ZERO;ok_row=True
            for x0 in range(0,nx,16):
                x1=min(x0+16,nx)
                blk=ZERO
                for x in range(x0,x1):
                    u0=cur_p4[z,y,x,0];u1=cur_p4[z,y,x,1];u2=cur_p4[z,y,x,2]
                    dx=inv00*u0+inv01*u1+inv02*u2
                    dy=inv10*u0+inv11*u1+inv12*u2
                    dz=inv20*u0+inv21*u1+inv22*u2
                    d0,d1,d2=_sample_outer_packed4_32(outer_p4,z,y,x,dx,dy,dz,nz,ny,nx,ny_nx)
                    v0=u0+d0;v1=u1+d1;v2=u2+d2
                    if not (np.isfinite(v0) and np.isfinite(v1) and np.isfinite(v2)):
                        ok_row=False
                    c0=v0/sp0;c1=v1/sp1;c2=v2/sp2
                    nm=np.sqrt(c0*c0+c1*c1+c2*c2)
                    blk+=nm
                    if nm>mx:mx=nm
                tot,corr=_flush_blk16(tot,corr,blk)
            finite[z,y]=ok_row
            partials[row,0]=tot;partials[row,1]=mx
    total,maximum=_reduce_partials32(partials,count,use_parallel)
    return total/np.float32(nz*ny*nx),maximum


@njit(cache=True,fastmath=False,error_model='numpy',inline='always')
def _fused_edge_zero_p4(outer_p4,z,y,x,sp0,sp1,sp2,out_cur_p4,out_res_p4):
    out_cur_p4[z,y,x,0]=ZERO;out_cur_p4[z,y,x,1]=ZERO;out_cur_p4[z,y,x,2]=ZERO
    v0=ZERO+outer_p4[z,y,x,0];v1=ZERO+outer_p4[z,y,x,1];v2=ZERO+outer_p4[z,y,x,2]
    out_res_p4[z,y,x,0]=v0;out_res_p4[z,y,x,1]=v1;out_res_p4[z,y,x,2]=v2
    c0=v0/sp0;c1=v1/sp1;c2=v2/sp2
    return np.sqrt(c0*c0+c1*c1+c2*c2)


@njit(cache=True,fastmath=False,error_model='numpy',parallel=True)
def _fused_zero_update_res_packed4_into32(outer_p4,inverse,spacing,maximum,epsilon,boundary,
                                          out_cur_p4,out_res_p4,partials,finite,use_parallel):
    nz,ny,nx,_=outer_p4.shape
    ny_nx=np.int64(ny)*np.int64(nx)
    count=nz*ny
    inv00,inv01,inv02=inverse[0,0],inverse[0,1],inverse[0,2]
    inv10,inv11,inv12=inverse[1,0],inverse[1,1],inverse[1,2]
    inv20,inv21,inv22=inverse[2,0],inverse[2,1],inverse[2,2]
    sp0,sp1,sp2=spacing[0],spacing[1],spacing[2]
    sp_ok=(np.isfinite(sp0) and np.isfinite(sp1) and np.isfinite(sp2) and sp0>ZERO and sp1>ZERO and sp2>ZERO)
    limit=epsilon*maximum
    use_fast,inv0,inv1,inv2,bsq=_fast_clip_setup32(sp0,sp1,sp2,limit)
    if use_parallel:
        for task in prange(count):
            row=np.int64(task);z,y=row//ny,row%ny
            tot,corr,mx=ZERO,ZERO,ZERO
            if boundary and (y==0 or z==0 or y==ny-1 or z==nz-1):
                for x0 in range(0,nx,16):
                    x1=min(x0+16,nx);blk=ZERO
                    for x in range(x0,x1):
                        nm=_fused_edge_zero_p4(outer_p4,z,y,x,sp0,sp1,sp2,out_cur_p4,out_res_p4)
                        blk+=nm
                        if nm>mx:mx=nm
                    tot,corr=_flush_blk16(tot,corr,blk)
            elif not boundary:
                for x0 in range(0,nx,16):
                    x1=min(x0+16,nx);blk=ZERO
                    for x in range(x0,x1):
                        r0=ZERO+outer_p4[z,y,x,0];r1=ZERO+outer_p4[z,y,x,1];r2=ZERO+outer_p4[z,y,x,2]
                        fe=_clip_factor32(r0,r1,r2,sp0,sp1,sp2,limit,use_fast,inv0,inv1,inv2,bsq)*epsilon
                        nu0=-r0*fe;nu1=-r1*fe;nu2=-r2*fe
                        out_cur_p4[z,y,x,0]=nu0;out_cur_p4[z,y,x,1]=nu1;out_cur_p4[z,y,x,2]=nu2
                        dx=inv00*nu0+inv01*nu1+inv02*nu2
                        dy=inv10*nu0+inv11*nu1+inv12*nu2
                        dz=inv20*nu0+inv21*nu1+inv22*nu2
                        d0,d1,d2=_sample_outer_packed4_32(outer_p4,z,y,x,dx,dy,dz,nz,ny,nx,ny_nx)
                        v0=nu0+d0;v1=nu1+d1;v2=nu2+d2
                        out_res_p4[z,y,x,0]=v0;out_res_p4[z,y,x,1]=v1;out_res_p4[z,y,x,2]=v2
                        c0=v0/sp0;c1=v1/sp1;c2=v2/sp2
                        nm=np.sqrt(c0*c0+c1*c1+c2*c2)
                        blk+=nm
                        if nm>mx:mx=nm
                    tot,corr=_flush_blk16(tot,corr,blk)
            else:
                nm=_fused_edge_zero_p4(outer_p4,z,y,0,sp0,sp1,sp2,out_cur_p4,out_res_p4)
                blk=nm
                if nm>mx:mx=nm
                b1=min(16,nx-1)
                for x in range(1,b1):
                    r0=ZERO+outer_p4[z,y,x,0];r1=ZERO+outer_p4[z,y,x,1];r2=ZERO+outer_p4[z,y,x,2]
                    fe=_clip_factor32(r0,r1,r2,sp0,sp1,sp2,limit,use_fast,inv0,inv1,inv2,bsq)*epsilon
                    nu0=-r0*fe;nu1=-r1*fe;nu2=-r2*fe
                    out_cur_p4[z,y,x,0]=nu0;out_cur_p4[z,y,x,1]=nu1;out_cur_p4[z,y,x,2]=nu2
                    dx=inv00*nu0+inv01*nu1+inv02*nu2
                    dy=inv10*nu0+inv11*nu1+inv12*nu2
                    dz=inv20*nu0+inv21*nu1+inv22*nu2
                    d0,d1,d2=_sample_outer_packed4_32(outer_p4,z,y,x,dx,dy,dz,nz,ny,nx,ny_nx)
                    v0=nu0+d0;v1=nu1+d1;v2=nu2+d2
                    out_res_p4[z,y,x,0]=v0;out_res_p4[z,y,x,1]=v1;out_res_p4[z,y,x,2]=v2
                    c0=v0/sp0;c1=v1/sp1;c2=v2/sp2
                    nm=np.sqrt(c0*c0+c1*c1+c2*c2)
                    blk+=nm
                    if nm>mx:mx=nm
                if nx<=16:
                    if nx>1:
                        nm=_fused_edge_zero_p4(outer_p4,z,y,nx-1,sp0,sp1,sp2,out_cur_p4,out_res_p4)
                        blk+=nm
                        if nm>mx:mx=nm
                    tot,corr=_flush_blk16(tot,corr,blk)
                else:
                    tot,corr=_flush_blk16(tot,corr,blk)
                    last_full=((nx-1)//16)*16
                    for x0 in range(16,last_full,16):
                        blk=ZERO
                        for x in range(x0,x0+16):
                            r0=ZERO+outer_p4[z,y,x,0];r1=ZERO+outer_p4[z,y,x,1];r2=ZERO+outer_p4[z,y,x,2]
                            fe=_clip_factor32(r0,r1,r2,sp0,sp1,sp2,limit,use_fast,inv0,inv1,inv2,bsq)*epsilon
                            nu0=-r0*fe;nu1=-r1*fe;nu2=-r2*fe
                            out_cur_p4[z,y,x,0]=nu0;out_cur_p4[z,y,x,1]=nu1;out_cur_p4[z,y,x,2]=nu2
                            dx=inv00*nu0+inv01*nu1+inv02*nu2
                            dy=inv10*nu0+inv11*nu1+inv12*nu2
                            dz=inv20*nu0+inv21*nu1+inv22*nu2
                            d0,d1,d2=_sample_outer_packed4_32(outer_p4,z,y,x,dx,dy,dz,nz,ny,nx,ny_nx)
                            v0=nu0+d0;v1=nu1+d1;v2=nu2+d2
                            out_res_p4[z,y,x,0]=v0;out_res_p4[z,y,x,1]=v1;out_res_p4[z,y,x,2]=v2
                            c0=v0/sp0;c1=v1/sp1;c2=v2/sp2
                            nm=np.sqrt(c0*c0+c1*c1+c2*c2)
                            blk+=nm
                            if nm>mx:mx=nm
                        tot,corr=_flush_blk16(tot,corr,blk)
                    blk=ZERO
                    for x in range(last_full,nx-1):
                        r0=ZERO+outer_p4[z,y,x,0];r1=ZERO+outer_p4[z,y,x,1];r2=ZERO+outer_p4[z,y,x,2]
                        fe=_clip_factor32(r0,r1,r2,sp0,sp1,sp2,limit,use_fast,inv0,inv1,inv2,bsq)*epsilon
                        nu0=-r0*fe;nu1=-r1*fe;nu2=-r2*fe
                        out_cur_p4[z,y,x,0]=nu0;out_cur_p4[z,y,x,1]=nu1;out_cur_p4[z,y,x,2]=nu2
                        dx=inv00*nu0+inv01*nu1+inv02*nu2
                        dy=inv10*nu0+inv11*nu1+inv12*nu2
                        dz=inv20*nu0+inv21*nu1+inv22*nu2
                        d0,d1,d2=_sample_outer_packed4_32(outer_p4,z,y,x,dx,dy,dz,nz,ny,nx,ny_nx)
                        v0=nu0+d0;v1=nu1+d1;v2=nu2+d2
                        out_res_p4[z,y,x,0]=v0;out_res_p4[z,y,x,1]=v1;out_res_p4[z,y,x,2]=v2
                        c0=v0/sp0;c1=v1/sp1;c2=v2/sp2
                        nm=np.sqrt(c0*c0+c1*c1+c2*c2)
                        blk+=nm
                        if nm>mx:mx=nm
                    nm=_fused_edge_zero_p4(outer_p4,z,y,nx-1,sp0,sp1,sp2,out_cur_p4,out_res_p4)
                    blk+=nm
                    if nm>mx:mx=nm
                    tot,corr=_flush_blk16(tot,corr,blk)
            finite[z,y]=True if (sp_ok and np.isfinite(tot)) else _row_all_finite_p4(out_cur_p4,out_res_p4,z,y,nx,True)
            partials[row,0]=tot;partials[row,1]=mx
    else:
        for row in range(count):
            z,y=row//ny,row%ny
            tot,corr,mx=ZERO,ZERO,ZERO
            if boundary and (y==0 or z==0 or y==ny-1 or z==nz-1):
                for x0 in range(0,nx,16):
                    x1=min(x0+16,nx);blk=ZERO
                    for x in range(x0,x1):
                        nm=_fused_edge_zero_p4(outer_p4,z,y,x,sp0,sp1,sp2,out_cur_p4,out_res_p4)
                        blk+=nm
                        if nm>mx:mx=nm
                    tot,corr=_flush_blk16(tot,corr,blk)
            else:
                for x0 in range(0,nx,16):
                    x1=min(x0+16,nx);blk=ZERO
                    for x in range(x0,x1):
                        if boundary and (x==0 or x==nx-1):
                            nm=_fused_edge_zero_p4(outer_p4,z,y,x,sp0,sp1,sp2,out_cur_p4,out_res_p4)
                        else:
                            r0=ZERO+outer_p4[z,y,x,0];r1=ZERO+outer_p4[z,y,x,1];r2=ZERO+outer_p4[z,y,x,2]
                            fe=_clip_factor32(r0,r1,r2,sp0,sp1,sp2,limit,use_fast,inv0,inv1,inv2,bsq)*epsilon
                            nu0=-r0*fe;nu1=-r1*fe;nu2=-r2*fe
                            out_cur_p4[z,y,x,0]=nu0;out_cur_p4[z,y,x,1]=nu1;out_cur_p4[z,y,x,2]=nu2
                            dx=inv00*nu0+inv01*nu1+inv02*nu2
                            dy=inv10*nu0+inv11*nu1+inv12*nu2
                            dz=inv20*nu0+inv21*nu1+inv22*nu2
                            d0,d1,d2=_sample_outer_packed4_32(outer_p4,z,y,x,dx,dy,dz,nz,ny,nx,ny_nx)
                            v0=nu0+d0;v1=nu1+d1;v2=nu2+d2
                            out_res_p4[z,y,x,0]=v0;out_res_p4[z,y,x,1]=v1;out_res_p4[z,y,x,2]=v2
                            c0=v0/sp0;c1=v1/sp1;c2=v2/sp2
                            nm=np.sqrt(c0*c0+c1*c1+c2*c2)
                        blk+=nm
                        if nm>mx:mx=nm
                    tot,corr=_flush_blk16(tot,corr,blk)
            finite[z,y]=True if (sp_ok and np.isfinite(tot)) else _row_all_finite_p4(out_cur_p4,out_res_p4,z,y,nx,True)
            partials[row,0]=tot;partials[row,1]=mx
    total,new_max=_reduce_partials32(partials,count,use_parallel)
    return total/np.float32(nz*ny*nx),new_max


@njit(cache=True,fastmath=False,error_model='numpy',parallel=True)
def _fused_soa_update_res_packed4_into32(cur_soa,res_p4,outer_p4,inverse,spacing,maximum,epsilon,boundary,
                                         out_cur_p4,out_res_p4,partials,finite,use_parallel):
    nz,ny,nx,_=outer_p4.shape
    ny_nx=np.int64(ny)*np.int64(nx)
    count=nz*ny
    inv00,inv01,inv02=inverse[0,0],inverse[0,1],inverse[0,2]
    inv10,inv11,inv12=inverse[1,0],inverse[1,1],inverse[1,2]
    inv20,inv21,inv22=inverse[2,0],inverse[2,1],inverse[2,2]
    sp0,sp1,sp2=spacing[0],spacing[1],spacing[2]
    sp_ok=(np.isfinite(sp0) and np.isfinite(sp1) and np.isfinite(sp2) and sp0>ZERO and sp1>ZERO and sp2>ZERO)
    limit=epsilon*maximum
    use_fast,inv0,inv1,inv2,bsq=_fast_clip_setup32(sp0,sp1,sp2,limit)
    if use_parallel:
        for task in prange(count):
            row=np.int64(task);z,y=row//ny,row%ny
            tot,corr,mx=ZERO,ZERO,ZERO
            if boundary and (y==0 or z==0 or y==ny-1 or z==nz-1):
                for x0 in range(0,nx,16):
                    x1=min(x0+16,nx);blk=ZERO
                    for x in range(x0,x1):
                        nm=_fused_edge_zero_p4(outer_p4,z,y,x,sp0,sp1,sp2,out_cur_p4,out_res_p4)
                        blk+=nm
                        if nm>mx:mx=nm
                    tot,corr=_flush_blk16(tot,corr,blk)
            elif not boundary:
                for x0 in range(0,nx,16):
                    x1=min(x0+16,nx);blk=ZERO
                    for x in range(x0,x1):
                        u0=cur_soa[0,z,y,x];u1=cur_soa[1,z,y,x];u2=cur_soa[2,z,y,x]
                        r0=res_p4[z,y,x,0];r1=res_p4[z,y,x,1];r2=res_p4[z,y,x,2]
                        fe=_clip_factor32(r0,r1,r2,sp0,sp1,sp2,limit,use_fast,inv0,inv1,inv2,bsq)*epsilon
                        nu0=u0-r0*fe;nu1=u1-r1*fe;nu2=u2-r2*fe
                        out_cur_p4[z,y,x,0]=nu0;out_cur_p4[z,y,x,1]=nu1;out_cur_p4[z,y,x,2]=nu2
                        dx=inv00*nu0+inv01*nu1+inv02*nu2
                        dy=inv10*nu0+inv11*nu1+inv12*nu2
                        dz=inv20*nu0+inv21*nu1+inv22*nu2
                        d0,d1,d2=_sample_outer_packed4_32(outer_p4,z,y,x,dx,dy,dz,nz,ny,nx,ny_nx)
                        v0=nu0+d0;v1=nu1+d1;v2=nu2+d2
                        out_res_p4[z,y,x,0]=v0;out_res_p4[z,y,x,1]=v1;out_res_p4[z,y,x,2]=v2
                        c0=v0/sp0;c1=v1/sp1;c2=v2/sp2
                        nm=np.sqrt(c0*c0+c1*c1+c2*c2)
                        blk+=nm
                        if nm>mx:mx=nm
                    tot,corr=_flush_blk16(tot,corr,blk)
            else:
                nm=_fused_edge_zero_p4(outer_p4,z,y,0,sp0,sp1,sp2,out_cur_p4,out_res_p4)
                blk=nm
                if nm>mx:mx=nm
                b1=min(16,nx-1)
                for x in range(1,b1):
                    u0=cur_soa[0,z,y,x];u1=cur_soa[1,z,y,x];u2=cur_soa[2,z,y,x]
                    r0=res_p4[z,y,x,0];r1=res_p4[z,y,x,1];r2=res_p4[z,y,x,2]
                    fe=_clip_factor32(r0,r1,r2,sp0,sp1,sp2,limit,use_fast,inv0,inv1,inv2,bsq)*epsilon
                    nu0=u0-r0*fe;nu1=u1-r1*fe;nu2=u2-r2*fe
                    out_cur_p4[z,y,x,0]=nu0;out_cur_p4[z,y,x,1]=nu1;out_cur_p4[z,y,x,2]=nu2
                    dx=inv00*nu0+inv01*nu1+inv02*nu2
                    dy=inv10*nu0+inv11*nu1+inv12*nu2
                    dz=inv20*nu0+inv21*nu1+inv22*nu2
                    d0,d1,d2=_sample_outer_packed4_32(outer_p4,z,y,x,dx,dy,dz,nz,ny,nx,ny_nx)
                    v0=nu0+d0;v1=nu1+d1;v2=nu2+d2
                    out_res_p4[z,y,x,0]=v0;out_res_p4[z,y,x,1]=v1;out_res_p4[z,y,x,2]=v2
                    c0=v0/sp0;c1=v1/sp1;c2=v2/sp2
                    nm=np.sqrt(c0*c0+c1*c1+c2*c2)
                    blk+=nm
                    if nm>mx:mx=nm
                if nx<=16:
                    if nx>1:
                        nm=_fused_edge_zero_p4(outer_p4,z,y,nx-1,sp0,sp1,sp2,out_cur_p4,out_res_p4)
                        blk+=nm
                        if nm>mx:mx=nm
                    tot,corr=_flush_blk16(tot,corr,blk)
                else:
                    tot,corr=_flush_blk16(tot,corr,blk)
                    last_full=((nx-1)//16)*16
                    for x0 in range(16,last_full,16):
                        blk=ZERO
                        for x in range(x0,x0+16):
                            u0=cur_soa[0,z,y,x];u1=cur_soa[1,z,y,x];u2=cur_soa[2,z,y,x]
                            r0=res_p4[z,y,x,0];r1=res_p4[z,y,x,1];r2=res_p4[z,y,x,2]
                            fe=_clip_factor32(r0,r1,r2,sp0,sp1,sp2,limit,use_fast,inv0,inv1,inv2,bsq)*epsilon
                            nu0=u0-r0*fe;nu1=u1-r1*fe;nu2=u2-r2*fe
                            out_cur_p4[z,y,x,0]=nu0;out_cur_p4[z,y,x,1]=nu1;out_cur_p4[z,y,x,2]=nu2
                            dx=inv00*nu0+inv01*nu1+inv02*nu2
                            dy=inv10*nu0+inv11*nu1+inv12*nu2
                            dz=inv20*nu0+inv21*nu1+inv22*nu2
                            d0,d1,d2=_sample_outer_packed4_32(outer_p4,z,y,x,dx,dy,dz,nz,ny,nx,ny_nx)
                            v0=nu0+d0;v1=nu1+d1;v2=nu2+d2
                            out_res_p4[z,y,x,0]=v0;out_res_p4[z,y,x,1]=v1;out_res_p4[z,y,x,2]=v2
                            c0=v0/sp0;c1=v1/sp1;c2=v2/sp2
                            nm=np.sqrt(c0*c0+c1*c1+c2*c2)
                            blk+=nm
                            if nm>mx:mx=nm
                        tot,corr=_flush_blk16(tot,corr,blk)
                    blk=ZERO
                    for x in range(last_full,nx-1):
                        u0=cur_soa[0,z,y,x];u1=cur_soa[1,z,y,x];u2=cur_soa[2,z,y,x]
                        r0=res_p4[z,y,x,0];r1=res_p4[z,y,x,1];r2=res_p4[z,y,x,2]
                        fe=_clip_factor32(r0,r1,r2,sp0,sp1,sp2,limit,use_fast,inv0,inv1,inv2,bsq)*epsilon
                        nu0=u0-r0*fe;nu1=u1-r1*fe;nu2=u2-r2*fe
                        out_cur_p4[z,y,x,0]=nu0;out_cur_p4[z,y,x,1]=nu1;out_cur_p4[z,y,x,2]=nu2
                        dx=inv00*nu0+inv01*nu1+inv02*nu2
                        dy=inv10*nu0+inv11*nu1+inv12*nu2
                        dz=inv20*nu0+inv21*nu1+inv22*nu2
                        d0,d1,d2=_sample_outer_packed4_32(outer_p4,z,y,x,dx,dy,dz,nz,ny,nx,ny_nx)
                        v0=nu0+d0;v1=nu1+d1;v2=nu2+d2
                        out_res_p4[z,y,x,0]=v0;out_res_p4[z,y,x,1]=v1;out_res_p4[z,y,x,2]=v2
                        c0=v0/sp0;c1=v1/sp1;c2=v2/sp2
                        nm=np.sqrt(c0*c0+c1*c1+c2*c2)
                        blk+=nm
                        if nm>mx:mx=nm
                    nm=_fused_edge_zero_p4(outer_p4,z,y,nx-1,sp0,sp1,sp2,out_cur_p4,out_res_p4)
                    blk+=nm
                    if nm>mx:mx=nm
                    tot,corr=_flush_blk16(tot,corr,blk)
            finite[z,y]=True if (sp_ok and np.isfinite(tot)) else _row_all_finite_p4(out_cur_p4,out_res_p4,z,y,nx,True)
            partials[row,0]=tot;partials[row,1]=mx
    else:
        for row in range(count):
            z,y=row//ny,row%ny
            tot,corr,mx=ZERO,ZERO,ZERO
            if boundary and (y==0 or z==0 or y==ny-1 or z==nz-1):
                for x0 in range(0,nx,16):
                    x1=min(x0+16,nx);blk=ZERO
                    for x in range(x0,x1):
                        nm=_fused_edge_zero_p4(outer_p4,z,y,x,sp0,sp1,sp2,out_cur_p4,out_res_p4)
                        blk+=nm
                        if nm>mx:mx=nm
                    tot,corr=_flush_blk16(tot,corr,blk)
            else:
                for x0 in range(0,nx,16):
                    x1=min(x0+16,nx);blk=ZERO
                    for x in range(x0,x1):
                        if boundary and (x==0 or x==nx-1):
                            nm=_fused_edge_zero_p4(outer_p4,z,y,x,sp0,sp1,sp2,out_cur_p4,out_res_p4)
                        else:
                            u0=cur_soa[0,z,y,x];u1=cur_soa[1,z,y,x];u2=cur_soa[2,z,y,x]
                            r0=res_p4[z,y,x,0];r1=res_p4[z,y,x,1];r2=res_p4[z,y,x,2]
                            fe=_clip_factor32(r0,r1,r2,sp0,sp1,sp2,limit,use_fast,inv0,inv1,inv2,bsq)*epsilon
                            nu0=u0-r0*fe;nu1=u1-r1*fe;nu2=u2-r2*fe
                            out_cur_p4[z,y,x,0]=nu0;out_cur_p4[z,y,x,1]=nu1;out_cur_p4[z,y,x,2]=nu2
                            dx=inv00*nu0+inv01*nu1+inv02*nu2
                            dy=inv10*nu0+inv11*nu1+inv12*nu2
                            dz=inv20*nu0+inv21*nu1+inv22*nu2
                            d0,d1,d2=_sample_outer_packed4_32(outer_p4,z,y,x,dx,dy,dz,nz,ny,nx,ny_nx)
                            v0=nu0+d0;v1=nu1+d1;v2=nu2+d2
                            out_res_p4[z,y,x,0]=v0;out_res_p4[z,y,x,1]=v1;out_res_p4[z,y,x,2]=v2
                            c0=v0/sp0;c1=v1/sp1;c2=v2/sp2
                            nm=np.sqrt(c0*c0+c1*c1+c2*c2)
                        blk+=nm
                        if nm>mx:mx=nm
                    tot,corr=_flush_blk16(tot,corr,blk)
            finite[z,y]=True if (sp_ok and np.isfinite(tot)) else _row_all_finite_p4(out_cur_p4,out_res_p4,z,y,nx,True)
            partials[row,0]=tot;partials[row,1]=mx
    total,new_max=_reduce_partials32(partials,count,use_parallel)
    return total/np.float32(nz*ny*nx),new_max


@njit(cache=True,fastmath=False,error_model='numpy',parallel=True)
def _fused_inplace_update_res_packed4_into32(cur_p4,res_p4,outer_p4,inverse,spacing,maximum,epsilon,boundary,
                                             partials,finite,use_parallel):
    nz,ny,nx,_=outer_p4.shape
    ny_nx=np.int64(ny)*np.int64(nx)
    count=nz*ny
    inv00,inv01,inv02=inverse[0,0],inverse[0,1],inverse[0,2]
    inv10,inv11,inv12=inverse[1,0],inverse[1,1],inverse[1,2]
    inv20,inv21,inv22=inverse[2,0],inverse[2,1],inverse[2,2]
    sp0,sp1,sp2=spacing[0],spacing[1],spacing[2]
    sp_ok=(np.isfinite(sp0) and np.isfinite(sp1) and np.isfinite(sp2) and sp0>ZERO and sp1>ZERO and sp2>ZERO)
    limit=epsilon*maximum
    use_fast,inv0,inv1,inv2,bsq=_fast_clip_setup32(sp0,sp1,sp2,limit)
    if use_parallel:
        for task in prange(count):
            row=np.int64(task);z,y=row//ny,row%ny
            tot,corr,mx=ZERO,ZERO,ZERO
            if boundary and (y==0 or z==0 or y==ny-1 or z==nz-1):
                for x0 in range(0,nx,16):
                    x1=min(x0+16,nx);blk=ZERO
                    for x in range(x0,x1):
                        nm=_fused_edge_zero_p4(outer_p4,z,y,x,sp0,sp1,sp2,cur_p4,res_p4)
                        blk+=nm
                        if nm>mx:mx=nm
                    tot,corr=_flush_blk16(tot,corr,blk)
            elif not boundary:
                for x0 in range(0,nx,16):
                    x1=min(x0+16,nx);blk=ZERO
                    for x in range(x0,x1):
                        u0=cur_p4[z,y,x,0];u1=cur_p4[z,y,x,1];u2=cur_p4[z,y,x,2]
                        r0=res_p4[z,y,x,0];r1=res_p4[z,y,x,1];r2=res_p4[z,y,x,2]
                        fe=_clip_factor32(r0,r1,r2,sp0,sp1,sp2,limit,use_fast,inv0,inv1,inv2,bsq)*epsilon
                        nu0=u0-r0*fe;nu1=u1-r1*fe;nu2=u2-r2*fe
                        cur_p4[z,y,x,0]=nu0;cur_p4[z,y,x,1]=nu1;cur_p4[z,y,x,2]=nu2
                        dx=inv00*nu0+inv01*nu1+inv02*nu2
                        dy=inv10*nu0+inv11*nu1+inv12*nu2
                        dz=inv20*nu0+inv21*nu1+inv22*nu2
                        d0,d1,d2=_sample_outer_packed4_32(outer_p4,z,y,x,dx,dy,dz,nz,ny,nx,ny_nx)
                        v0=nu0+d0;v1=nu1+d1;v2=nu2+d2
                        res_p4[z,y,x,0]=v0;res_p4[z,y,x,1]=v1;res_p4[z,y,x,2]=v2
                        c0=v0/sp0;c1=v1/sp1;c2=v2/sp2
                        nm=np.sqrt(c0*c0+c1*c1+c2*c2)
                        blk+=nm
                        if nm>mx:mx=nm
                    tot,corr=_flush_blk16(tot,corr,blk)
            else:
                nm=_fused_edge_zero_p4(outer_p4,z,y,0,sp0,sp1,sp2,cur_p4,res_p4)
                blk=nm
                if nm>mx:mx=nm
                b1=min(16,nx-1)
                for x in range(1,b1):
                    u0=cur_p4[z,y,x,0];u1=cur_p4[z,y,x,1];u2=cur_p4[z,y,x,2]
                    r0=res_p4[z,y,x,0];r1=res_p4[z,y,x,1];r2=res_p4[z,y,x,2]
                    fe=_clip_factor32(r0,r1,r2,sp0,sp1,sp2,limit,use_fast,inv0,inv1,inv2,bsq)*epsilon
                    nu0=u0-r0*fe;nu1=u1-r1*fe;nu2=u2-r2*fe
                    cur_p4[z,y,x,0]=nu0;cur_p4[z,y,x,1]=nu1;cur_p4[z,y,x,2]=nu2
                    dx=inv00*nu0+inv01*nu1+inv02*nu2
                    dy=inv10*nu0+inv11*nu1+inv12*nu2
                    dz=inv20*nu0+inv21*nu1+inv22*nu2
                    d0,d1,d2=_sample_outer_packed4_32(outer_p4,z,y,x,dx,dy,dz,nz,ny,nx,ny_nx)
                    v0=nu0+d0;v1=nu1+d1;v2=nu2+d2
                    res_p4[z,y,x,0]=v0;res_p4[z,y,x,1]=v1;res_p4[z,y,x,2]=v2
                    c0=v0/sp0;c1=v1/sp1;c2=v2/sp2
                    nm=np.sqrt(c0*c0+c1*c1+c2*c2)
                    blk+=nm
                    if nm>mx:mx=nm
                if nx<=16:
                    if nx>1:
                        nm=_fused_edge_zero_p4(outer_p4,z,y,nx-1,sp0,sp1,sp2,cur_p4,res_p4)
                        blk+=nm
                        if nm>mx:mx=nm
                    tot,corr=_flush_blk16(tot,corr,blk)
                else:
                    tot,corr=_flush_blk16(tot,corr,blk)
                    last_full=((nx-1)//16)*16
                    for x0 in range(16,last_full,16):
                        blk=ZERO
                        for x in range(x0,x0+16):
                            u0=cur_p4[z,y,x,0];u1=cur_p4[z,y,x,1];u2=cur_p4[z,y,x,2]
                            r0=res_p4[z,y,x,0];r1=res_p4[z,y,x,1];r2=res_p4[z,y,x,2]
                            fe=_clip_factor32(r0,r1,r2,sp0,sp1,sp2,limit,use_fast,inv0,inv1,inv2,bsq)*epsilon
                            nu0=u0-r0*fe;nu1=u1-r1*fe;nu2=u2-r2*fe
                            cur_p4[z,y,x,0]=nu0;cur_p4[z,y,x,1]=nu1;cur_p4[z,y,x,2]=nu2
                            dx=inv00*nu0+inv01*nu1+inv02*nu2
                            dy=inv10*nu0+inv11*nu1+inv12*nu2
                            dz=inv20*nu0+inv21*nu1+inv22*nu2
                            d0,d1,d2=_sample_outer_packed4_32(outer_p4,z,y,x,dx,dy,dz,nz,ny,nx,ny_nx)
                            v0=nu0+d0;v1=nu1+d1;v2=nu2+d2
                            res_p4[z,y,x,0]=v0;res_p4[z,y,x,1]=v1;res_p4[z,y,x,2]=v2
                            c0=v0/sp0;c1=v1/sp1;c2=v2/sp2
                            nm=np.sqrt(c0*c0+c1*c1+c2*c2)
                            blk+=nm
                            if nm>mx:mx=nm
                        tot,corr=_flush_blk16(tot,corr,blk)
                    blk=ZERO
                    for x in range(last_full,nx-1):
                        u0=cur_p4[z,y,x,0];u1=cur_p4[z,y,x,1];u2=cur_p4[z,y,x,2]
                        r0=res_p4[z,y,x,0];r1=res_p4[z,y,x,1];r2=res_p4[z,y,x,2]
                        fe=_clip_factor32(r0,r1,r2,sp0,sp1,sp2,limit,use_fast,inv0,inv1,inv2,bsq)*epsilon
                        nu0=u0-r0*fe;nu1=u1-r1*fe;nu2=u2-r2*fe
                        cur_p4[z,y,x,0]=nu0;cur_p4[z,y,x,1]=nu1;cur_p4[z,y,x,2]=nu2
                        dx=inv00*nu0+inv01*nu1+inv02*nu2
                        dy=inv10*nu0+inv11*nu1+inv12*nu2
                        dz=inv20*nu0+inv21*nu1+inv22*nu2
                        d0,d1,d2=_sample_outer_packed4_32(outer_p4,z,y,x,dx,dy,dz,nz,ny,nx,ny_nx)
                        v0=nu0+d0;v1=nu1+d1;v2=nu2+d2
                        res_p4[z,y,x,0]=v0;res_p4[z,y,x,1]=v1;res_p4[z,y,x,2]=v2
                        c0=v0/sp0;c1=v1/sp1;c2=v2/sp2
                        nm=np.sqrt(c0*c0+c1*c1+c2*c2)
                        blk+=nm
                        if nm>mx:mx=nm
                    nm=_fused_edge_zero_p4(outer_p4,z,y,nx-1,sp0,sp1,sp2,cur_p4,res_p4)
                    blk+=nm
                    if nm>mx:mx=nm
                    tot,corr=_flush_blk16(tot,corr,blk)
            finite[z,y]=True if (sp_ok and np.isfinite(tot)) else _row_all_finite_p4(cur_p4,res_p4,z,y,nx,True)
            partials[row,0]=tot;partials[row,1]=mx
    else:
        for row in range(count):
            z,y=row//ny,row%ny
            tot,corr,mx=ZERO,ZERO,ZERO
            if boundary and (y==0 or z==0 or y==ny-1 or z==nz-1):
                for x0 in range(0,nx,16):
                    x1=min(x0+16,nx);blk=ZERO
                    for x in range(x0,x1):
                        nm=_fused_edge_zero_p4(outer_p4,z,y,x,sp0,sp1,sp2,cur_p4,res_p4)
                        blk+=nm
                        if nm>mx:mx=nm
                    tot,corr=_flush_blk16(tot,corr,blk)
            else:
                for x0 in range(0,nx,16):
                    x1=min(x0+16,nx);blk=ZERO
                    for x in range(x0,x1):
                        if boundary and (x==0 or x==nx-1):
                            nm=_fused_edge_zero_p4(outer_p4,z,y,x,sp0,sp1,sp2,cur_p4,res_p4)
                        else:
                            u0=cur_p4[z,y,x,0];u1=cur_p4[z,y,x,1];u2=cur_p4[z,y,x,2]
                            r0=res_p4[z,y,x,0];r1=res_p4[z,y,x,1];r2=res_p4[z,y,x,2]
                            fe=_clip_factor32(r0,r1,r2,sp0,sp1,sp2,limit,use_fast,inv0,inv1,inv2,bsq)*epsilon
                            nu0=u0-r0*fe;nu1=u1-r1*fe;nu2=u2-r2*fe
                            cur_p4[z,y,x,0]=nu0;cur_p4[z,y,x,1]=nu1;cur_p4[z,y,x,2]=nu2
                            dx=inv00*nu0+inv01*nu1+inv02*nu2
                            dy=inv10*nu0+inv11*nu1+inv12*nu2
                            dz=inv20*nu0+inv21*nu1+inv22*nu2
                            d0,d1,d2=_sample_outer_packed4_32(outer_p4,z,y,x,dx,dy,dz,nz,ny,nx,ny_nx)
                            v0=nu0+d0;v1=nu1+d1;v2=nu2+d2
                            res_p4[z,y,x,0]=v0;res_p4[z,y,x,1]=v1;res_p4[z,y,x,2]=v2
                            c0=v0/sp0;c1=v1/sp1;c2=v2/sp2
                            nm=np.sqrt(c0*c0+c1*c1+c2*c2)
                        blk+=nm
                        if nm>mx:mx=nm
                    tot,corr=_flush_blk16(tot,corr,blk)
            finite[z,y]=True if (sp_ok and np.isfinite(tot)) else _row_all_finite_p4(cur_p4,res_p4,z,y,nx,True)
            partials[row,0]=tot;partials[row,1]=mx
    total,new_max=_reduce_partials32(partials,count,use_parallel)
    return total/np.float32(nz*ny*nx),new_max


@njit(cache=True,fastmath=False,error_model='numpy',inline='always')
def _update_row_p4_to_soa(cur_mode,cur_p4,cur_soa,res_p4,sp0,sp1,sp2,limit,epsilon,
                          use_fast,inv0,inv1,inv2,bsq,boundary,out_soa,out_p4,write_p4,z,y,nz,ny,nx):
    ok=True
    if boundary and (y==0 or z==0 or y==ny-1 or z==nz-1):
        for x in range(nx):
            out_soa[0,z,y,x]=ZERO;out_soa[1,z,y,x]=ZERO;out_soa[2,z,y,x]=ZERO
        if write_p4:
            for x in range(nx):
                out_p4[z,y,x,0]=ZERO;out_p4[z,y,x,1]=ZERO;out_p4[z,y,x,2]=ZERO;out_p4[z,y,x,3]=ZERO
        return True
    x_lo=1 if boundary else 0
    x_hi=nx-1 if boundary else nx
    if boundary:
        out_soa[0,z,y,0]=ZERO;out_soa[1,z,y,0]=ZERO;out_soa[2,z,y,0]=ZERO
        if nx>1:
            out_soa[0,z,y,nx-1]=ZERO;out_soa[1,z,y,nx-1]=ZERO;out_soa[2,z,y,nx-1]=ZERO
        if write_p4:
            out_p4[z,y,0,0]=ZERO;out_p4[z,y,0,1]=ZERO;out_p4[z,y,0,2]=ZERO;out_p4[z,y,0,3]=ZERO
            if nx>1:
                out_p4[z,y,nx-1,0]=ZERO;out_p4[z,y,nx-1,1]=ZERO;out_p4[z,y,nx-1,2]=ZERO;out_p4[z,y,nx-1,3]=ZERO
    if write_p4:
        for x in range(x_lo,x_hi):
            if cur_mode==0:
                r0=ZERO+res_p4[z,y,x,0];r1=ZERO+res_p4[z,y,x,1];r2=ZERO+res_p4[z,y,x,2]
                u0=ZERO;u1=ZERO;u2=ZERO
            elif cur_mode==1:
                r0=res_p4[z,y,x,0];r1=res_p4[z,y,x,1];r2=res_p4[z,y,x,2]
                u0=cur_soa[0,z,y,x];u1=cur_soa[1,z,y,x];u2=cur_soa[2,z,y,x]
            else:
                r0=res_p4[z,y,x,0];r1=res_p4[z,y,x,1];r2=res_p4[z,y,x,2]
                u0=cur_p4[z,y,x,0];u1=cur_p4[z,y,x,1];u2=cur_p4[z,y,x,2]
            fe=_clip_factor32(r0,r1,r2,sp0,sp1,sp2,limit,use_fast,inv0,inv1,inv2,bsq)*epsilon
            v0=u0-r0*fe;v1=u1-r1*fe;v2=u2-r2*fe
            if not (np.isfinite(v0) and np.isfinite(v1) and np.isfinite(v2)):
                ok=False
            out_soa[0,z,y,x]=v0;out_soa[1,z,y,x]=v1;out_soa[2,z,y,x]=v2
            out_p4[z,y,x,0]=v0;out_p4[z,y,x,1]=v1;out_p4[z,y,x,2]=v2;out_p4[z,y,x,3]=ZERO
    else:
        for x in range(x_lo,x_hi):
            if cur_mode==0:
                r0=ZERO+res_p4[z,y,x,0];r1=ZERO+res_p4[z,y,x,1];r2=ZERO+res_p4[z,y,x,2]
                u0=ZERO;u1=ZERO;u2=ZERO
            elif cur_mode==1:
                r0=res_p4[z,y,x,0];r1=res_p4[z,y,x,1];r2=res_p4[z,y,x,2]
                u0=cur_soa[0,z,y,x];u1=cur_soa[1,z,y,x];u2=cur_soa[2,z,y,x]
            else:
                r0=res_p4[z,y,x,0];r1=res_p4[z,y,x,1];r2=res_p4[z,y,x,2]
                u0=cur_p4[z,y,x,0];u1=cur_p4[z,y,x,1];u2=cur_p4[z,y,x,2]
            fe=_clip_factor32(r0,r1,r2,sp0,sp1,sp2,limit,use_fast,inv0,inv1,inv2,bsq)*epsilon
            v0=u0-r0*fe;v1=u1-r1*fe;v2=u2-r2*fe
            if not (np.isfinite(v0) and np.isfinite(v1) and np.isfinite(v2)):
                ok=False
            out_soa[0,z,y,x]=v0;out_soa[1,z,y,x]=v1;out_soa[2,z,y,x]=v2
    return ok


@njit(cache=True,fastmath=False,error_model='numpy',parallel=True)
def _update_from_packed4_to_soa32(cur_mode,cur_p4,cur_soa,res_p4,spacing,maximum,epsilon,
                                  boundary,out_soa,out_p4,write_p4,finite,use_parallel):
    nz,ny,nx,_=res_p4.shape
    sp0,sp1,sp2=spacing[0],spacing[1],spacing[2]
    limit=epsilon*maximum
    use_fast,inv0,inv1,inv2,bsq=_fast_clip_setup32(sp0,sp1,sp2,limit)
    count=nz*ny
    if use_parallel:
        for task in prange(count):
            row=np.int64(task);z,y=row//ny,row%ny
            finite[z,y]=_update_row_p4_to_soa(cur_mode,cur_p4,cur_soa,res_p4,sp0,sp1,sp2,
                limit,epsilon,use_fast,inv0,inv1,inv2,bsq,boundary,out_soa,out_p4,write_p4,z,y,nz,ny,nx)
    else:
        for row in range(count):
            z,y=row//ny,row%ny
            finite[z,y]=_update_row_p4_to_soa(cur_mode,cur_p4,cur_soa,res_p4,sp0,sp1,sp2,
                limit,epsilon,use_fast,inv0,inv1,inv2,bsq,boundary,out_soa,out_p4,write_p4,z,y,nz,ny,nx)


@njit(cache=True,fastmath=False,error_model='numpy')
def _norms_from_packed4_32(res_p4,spacing,norms,add_zero):
    nz,ny,nx,_=res_p4.shape
    sp0,sp1,sp2=spacing[0],spacing[1],spacing[2]
    for z in range(nz):
        for y in range(ny):
            for x in range(nx):
                v0=res_p4[z,y,x,0];v1=res_p4[z,y,x,1];v2=res_p4[z,y,x,2]
                if add_zero:
                    v0=ZERO+v0;v1=ZERO+v1;v2=ZERO+v2
                c0=v0/sp0;c1=v1/sp1;c2=v2/sp2
                norms[z,y,x]=np.sqrt(c0*c0+c1*c1+c2*c2)


@njit(cache=True,fastmath=False,error_model='numpy')
def maximum_vector_packed4_32(res_p4,spacing,add_zero):
    nz,ny,nx,_=res_p4.shape
    sp0,sp1,sp2=spacing[0],spacing[1],spacing[2]
    maximum=ZERO
    best0=ZERO;best1=ZERO;best2=ZERO
    for z in range(nz):
        for y in range(ny):
            for x in range(nx):
                v0=res_p4[z,y,x,0];v1=res_p4[z,y,x,1];v2=res_p4[z,y,x,2]
                if add_zero:
                    v0=ZERO+v0;v1=ZERO+v1;v2=ZERO+v2
                c0=v0/sp0;c1=v1/sp1;c2=v2/sp2
                sq=c0*c0+c1*c1+c2*c2
                if sq>maximum:
                    maximum=sq;best0=v0;best1=v1;best2=v2
    out=np.empty(3,np.float32)
    out[0]=best0;out[1]=best1;out[2]=best2
    return out


@njit(cache=True,fastmath=False)
def _update_row32(current,residual,norms,maximum,epsilon,boundary,z,y,output):
    _,nz,ny,nx=current.shape
    limit=epsilon*maximum
    finite=True
    for x in range(nx):
        factor=ONE
        if norms[z,y,x]>limit:
            factor=limit/norms[z,y,x]
        edge=x==0 or y==0 or z==0 or x==nx-1 or y==ny-1 or z==nz-1
        for c in range(3):
            value=current[c,z,y,x]-residual[c,z,y,x]*factor*epsilon
            value=ZERO if boundary and edge else value
            output[c,z,y,x]=value
            if not np.isfinite(value):
                finite=False
    return finite


@njit(cache=True,fastmath=False,parallel=True)
def _update_into32(current,residual,norms,maximum,epsilon,boundary,output,finite,use_parallel):
    nz,ny=current.shape[1:3]
    if use_parallel:
        for task in prange(nz*ny):
            row=np.int64(task);z,y=row//ny,row%ny
            finite[z,y]=_update_row32(current,residual,norms,maximum,epsilon,boundary,z,y,output)
    else:
        for row in range(nz*ny):
            z,y=row//ny,row%ny
            finite[z,y]=_update_row32(current,residual,norms,maximum,epsilon,boundary,z,y,output)


@njit(cache=True,fastmath=False,error_model='numpy')
def _update_nonorm_row32(current,residual,sp0,sp1,sp2,limit,use_fast,inv0,inv1,inv2,bsq,
                         epsilon,boundary,z,y,output):
    _,nz,ny,nx=current.shape
    finite=True
    edge_yz=y==0 or z==0 or y==ny-1 or z==nz-1
    for x in range(nx):
        r0,r1,r2=residual[0,z,y,x],residual[1,z,y,x],residual[2,z,y,x]
        if boundary and (edge_yz or x==0 or x==nx-1):
            output[0,z,y,x]=ZERO
            output[1,z,y,x]=ZERO
            output[2,z,y,x]=ZERO
        else:
            factor=_clip_factor32(r0,r1,r2,sp0,sp1,sp2,limit,use_fast,inv0,inv1,inv2,bsq)
            fe=factor*epsilon
            v0=current[0,z,y,x]-r0*fe
            v1=current[1,z,y,x]-r1*fe
            v2=current[2,z,y,x]-r2*fe
            output[0,z,y,x]=v0
            output[1,z,y,x]=v1
            output[2,z,y,x]=v2
            if not (np.isfinite(v0) and np.isfinite(v1) and np.isfinite(v2)):
                finite=False
    return finite


@njit(cache=True,fastmath=False,error_model='numpy',parallel=True)
def _update_nonorm_into32(current,residual,spacing,maximum,epsilon,boundary,output,finite,use_parallel):
    nz,ny=current.shape[1:3]
    sp0,sp1,sp2=spacing[0],spacing[1],spacing[2]
    limit=epsilon*maximum
    use_fast,inv0,inv1,inv2,bsq=_fast_clip_setup32(sp0,sp1,sp2,limit)
    if use_parallel:
        for task in prange(nz*ny):
            row=np.int64(task);z,y=row//ny,row%ny
            finite[z,y]=_update_nonorm_row32(current,residual,sp0,sp1,sp2,limit,use_fast,inv0,inv1,inv2,bsq,epsilon,boundary,z,y,output)
    else:
        for row in range(nz*ny):
            z,y=row//ny,row%ny
            finite[z,y]=_update_nonorm_row32(current,residual,sp0,sp1,sp2,limit,use_fast,inv0,inv1,inv2,bsq,epsilon,boundary,z,y,output)


def _field32(values,shape):
    if values.shape!=(3,*shape) or values.dtype!=np.float32 or not values.flags.c_contiguous:
        raise ValueError('Inverse fields must be contiguous FP32 arrays on the workspace grid')


def residual32_into(outer,current,inverse_linear,spacing,workspace,*,
                    store_residual=True,mean_tolerance=None,store_norms=True,packed_outer=None):
    """Return borrowed residual/norm buffers and FP32 mean/maximum controls.

    The mean threshold is a native host control, not a quantized FP32 limit.
    Close to it, repeat the established serial compensated sum of the same
    norms. The caller retains the existing maximum-vector threshold guard.
    """
    _field32(outer,workspace.shape);_field32(current,workspace.shape)
    if (inverse_linear.shape!=(3,3) or spacing.shape!=(3,) or
            inverse_linear.dtype!=np.float32 or spacing.dtype!=np.float32):
        raise ValueError('Inverse geometry must be explicitly supplied as FP32')
    workspace.serial_mean_guard_used=False
    use_parallel=workspace.norms.size>=16384 and get_num_threads()>1
    if packed_outer is not None:
        if packed_outer.shape[3]==4:
            mean,maximum=_residual_packed4_into32(
                packed_outer,workspace.packed_cur if workspace.packed_cur is not None else packed_outer,
                current,False,inverse_linear,spacing,
                workspace.packed_res if workspace.packed_res is not None else packed_outer,
                workspace.residual,False,bool(store_residual),
                workspace.norms,workspace.partials,workspace.finite,bool(store_norms),use_parallel)
        else:
            mean,maximum=_residual_packed_into32(packed_outer,current,inverse_linear,spacing,
                workspace.residual,workspace.norms,workspace.partials,workspace.finite,
                bool(store_residual),bool(store_norms),use_parallel)
    else:
        mean,maximum=_residual_into32(outer,current,inverse_linear,spacing,
            workspace.residual,workspace.norms,workspace.partials,workspace.finite,
            bool(store_residual),bool(store_norms),use_parallel)
    if not workspace.finite.all():
        raise ValueError('Displacement field must be finite')
    if mean_tolerance is not None and np.isfinite(mean):
        scale=max(float(mean),float(mean_tolerance),float(np.finfo(np.float32).tiny))
        if abs(float(mean)-float(mean_tolerance))<=32*np.finfo(np.float32).eps*scale:
            if not store_norms:
                if packed_outer is not None:
                    if packed_outer.shape[3]==4:
                        _residual_packed4_into32(
                            packed_outer,workspace.packed_cur if workspace.packed_cur is not None else packed_outer,
                            current,False,inverse_linear,spacing,
                            workspace.packed_res if workspace.packed_res is not None else packed_outer,
                            workspace.residual,False,False,
                            workspace.norms,workspace.partials,workspace.finite,True,use_parallel)
                    else:
                        _residual_packed_into32(packed_outer,current,inverse_linear,spacing,
                            workspace.residual,workspace.norms,workspace.partials,workspace.finite,
                            False,True,use_parallel)
                else:
                    _residual_into32(outer,current,inverse_linear,spacing,
                        workspace.residual,workspace.norms,workspace.partials,workspace.finite,
                        False,True,use_parallel)
            mean,maximum=_control32(workspace.norms)
            workspace.serial_mean_guard_used=True
    return workspace.residual,workspace.norms,mean,maximum


def update32_into(current,residual,norms,maximum,epsilon,enforce_boundary,
                  workspace,*,output=None):
    """Write the clipped inverse update; output may alias current only.

    The caller must also keep this output separate from its forward field.
    All current samples are local, so updating an owned current buffer in
    place is safe after the complete residual pass has finished.
    """
    output=workspace.output if output is None else output
    for array in (current,residual,output):
        _field32(array,workspace.shape)
    if norms.shape!=workspace.shape or norms.dtype!=np.float32 or not norms.flags.c_contiguous:
        raise ValueError('Inverse norms must be contiguous FP32 on the workspace grid')
    if np.shares_memory(output,residual) or np.shares_memory(output,norms):
        raise ValueError('Inverse update output cannot overwrite residual or norm scratch')
    _update_into32(current,residual,norms,np.float32(maximum),np.float32(epsilon),
        bool(enforce_boundary),output,workspace.finite,
        norms.size>=16384 and get_num_threads()>1)
    if not workspace.finite.all():
        raise ValueError('Displacement field must be finite')
    return output


def update32_nonorm_into(current,residual,spacing,maximum,epsilon,enforce_boundary,
                         workspace,*,output=None):
    """Write clipped inverse update recomputing residual norms in registers."""
    output=workspace.output if output is None else output
    for array in (current,residual,output):
        _field32(array,workspace.shape)
    if np.shares_memory(output,residual):
        raise ValueError('Inverse update output cannot overwrite residual scratch')
    _update_nonorm_into32(current,residual,spacing,np.float32(maximum),np.float32(epsilon),
        bool(enforce_boundary),output,workspace.finite,
        workspace.norms.size>=16384 and get_num_threads()>1)
    if not workspace.finite.all():
        raise ValueError('Displacement field must be finite')
    return output
