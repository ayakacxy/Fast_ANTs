"""Ordinary FP32 Gaussian candidate using two parallel second-order sections.

Derived from ITK recursive Gaussian coefficients (NumFOCUS, Apache-2.0).

The existing fourth-order transfer function is a sum of two damped sinusoids.
Keeping the conjugate pole pairs separate reduces feedback cancellation.
Only the bounded coefficient table is constructed in native CPU double.
The states are driven by neighboring-pixel differences and the output is
input plus a symmetric correction; constant signals are preserved exactly.
All per-image data, residuals, products and recurrence states stay float32.
The ordinary-FP32 image smoothing wrappers use these sections by default.
"""
import math
from functools import lru_cache
import numpy as np
from numba import get_num_threads, njit, prange
from fast_ants.core.arithmetic32 import fma32
from fast_ants.pipeline.gaussian import recursive_gaussian_coefficients


@lru_cache(maxsize=64)
def coefficients32(sigma):
    if not np.isfinite(sigma) or not 0 < sigma <= 64:
        raise ValueError("Section Gaussian sigma must lie in (0,64] voxels")
    numerator,denominator,*_=recursive_gaussian_coefficients(sigma)
    normalization=(1.3530-.3531)/numerator[0]
    rows=[]
    for a,b,w,decay in ((1.3530,1.8151,.6681,1.3932),(-.3531,.0902,2.0787,1.3732)):
        e=math.exp(-decay/sigma);c=math.cos(w/sigma);s=math.sin(w/sigma)
        d1,d2=-2*e*c,e*e
        n0,n1=a/normalization,e*(b*s-a*c)/normalization
        m1,m2=n1-d1*n0,-d2*n0
        reverse_gain=(m1+m2)/(1+d1+d2)
        rows.append([n0,n1,d1,d2,m1,m2,reverse_gain])
    # Verify the algebra before quantizing the small table, independently of
    # the recurrence implementation and without a polynomial root solver.
    first,second=rows
    reconstructed=(np.convolve(first[:2],[1,*second[2:4]])+
                   np.convolve(second[:2],[1,*first[2:4]]))
    if (not np.allclose(reconstructed,numerator,rtol=5e-13,atol=5e-15) or
        not np.allclose(np.convolve([1,*first[2:4]],[1,*second[2:4]])[1:],denominator,rtol=5e-13,atol=5e-15)):
        raise ArithmeticError("Section factorization did not reconstruct the transfer function")
    # For each causal section H(q), G=H(1). Its residual H-G has a
    # difference-input realization A*(x_i-x_{i-1})+B*(x_{i-1}-x_{i-2}).
    # The anti-causal residual is the same H-G applied in reverse. The two
    # symmetric sections have total DC gain one, so output=x+sum(residuals).
    table=[]
    for n0,n1,d1,d2,_,_,_ in rows:
        gain=(n0+n1)/(1+d1+d2)
        table.append([d1,d2,n0-gain,d2*gain])
    table=np.asarray(table,np.float32)
    if not np.isfinite(table).all() or np.any(np.float32(1)+table[:,0]+table[:,1]<=0):
        raise ArithmeticError("Section coefficients are not stable in float32")
    table.setflags(write=False)
    return table


@njit(cache=True,fastmath=False,inline='always')
def _section_one_line32(lines,coefficients,forward,output,line,length):
    c00,c01,c02,c03=coefficients[0,0],coefficients[0,1],coefficients[0,2],coefficients[0,3]
    c10,c11,c12,c13=coefficients[1,0],coefficients[1,1],coefficients[1,2],coefficients[1,3]
    p1=p12=p2=p22=old_delta=np.float32(0)
    old=lines[line,0]
    for i in range(length):
        current=lines[line,i];delta=current-old
        v1=c02*delta
        v1=fma32(c03,old_delta,v1)
        v1=fma32(-c00,p1,v1)
        v1=fma32(-c01,p12,v1)
        v2=c12*delta
        v2=fma32(c13,old_delta,v2)
        v2=fma32(-c10,p2,v2)
        v2=fma32(-c11,p22,v2)
        forward[0,i]=v1;forward[1,i]=v2
        p12,p1=p1,v1;p22,p2=p2,v2
        old_delta,old=delta,current
    reverse1=reverse2=reverse12=reverse22=old_delta=np.float32(0)
    old=lines[line,length-1]
    for i in range(length-1,-1,-1):
        current=lines[line,i];delta=current-old
        value1=c02*delta
        value1=fma32(c03,old_delta,value1)
        value1=fma32(-c00,reverse1,value1)
        value1=fma32(-c01,reverse12,value1)
        value2=c12*delta
        value2=fma32(c13,old_delta,value2)
        value2=fma32(-c10,reverse2,value2)
        value2=fma32(-c11,reverse22,value2)
        reverse12,reverse1=reverse1,value1;reverse22,reverse2=reverse2,value2
        old_delta,old=delta,current
        correction=np.float32(forward[0,i]+value1)+np.float32(forward[1,i]+value2)
        output[line,i]=current+correction


@njit(cache=True,fastmath=False,parallel=True)
def _section_lines32_parallel(lines,coefficients,workers):
    n_lines,length=lines.shape
    output=np.empty(lines.shape,np.float32)
    scratch=np.empty((workers,2,length),np.float32)
    block=(n_lines+workers-1)//workers
    for w in prange(workers):
        start=w*block
        end=min(start+block,n_lines)
        forward=scratch[w]
        for line in range(start,end):
            _section_one_line32(lines,coefficients,forward,output,line,length)
    return output


@njit(cache=True,fastmath=False)
def _section_lines32_serial(lines,coefficients):
    n_lines,length=lines.shape
    output=np.empty(lines.shape,np.float32)
    forward=np.empty((2,length),np.float32)
    for line in range(n_lines):
        _section_one_line32(lines,coefficients,forward,output,line,length)
    return output


def section_lines32(lines,coefficients):
    """Apply the two sections to FP32 rows; CPU voxel arithmetic stays FP32."""
    if not isinstance(lines,np.ndarray) or lines.dtype!=np.float32 or lines.ndim!=2:
        raise ValueError('Section filter requires a two-dimensional float32 array')
    if not isinstance(coefficients,np.ndarray) or coefficients.dtype!=np.float32 or coefficients.shape!=(2,4):
        raise ValueError('Section filter requires a (2,4) float32 coefficient table')
    if not lines.size:return lines.copy()
    c_lines=np.ascontiguousarray(lines)
    threads=get_num_threads()
    if lines.size>=16384 and lines.shape[0]>=4 and threads>1:
        workers=min(lines.shape[0],max(threads*2,32),256)
        return _section_lines32_parallel(c_lines,coefficients,workers)
    return _section_lines32_serial(c_lines,coefficients)


@njit(cache=True,fastmath=False,error_model='numpy',parallel=True)
def _section_axis2_3d32(src,dst,coefficients,workers):
    nz,ny,nx=src.shape
    n_lines=nz*ny
    scratch=np.empty((workers,2,nx),np.float32)
    block=(n_lines+workers-1)//workers
    c00,c01,c02,c03=coefficients[0,0],coefficients[0,1],coefficients[0,2],coefficients[0,3]
    c10,c11,c12,c13=coefficients[1,0],coefficients[1,1],coefficients[1,2],coefficients[1,3]
    nc00,nc01,nc10,nc11=-c00,-c01,-c10,-c11
    for w in prange(workers):
        start=w*block;end=min(start+block,n_lines)
        forward=scratch[w]
        for row in range(start,end):
            z=row//ny;y=row-z*ny
            p1=p12=p2=p22=old_delta=np.float32(0)
            old=src[z,y,0]
            for x in range(nx):
                cur=src[z,y,x];delta=cur-old
                v1=c02*delta;v1=fma32(c03,old_delta,v1);v1=fma32(nc00,p1,v1);v1=fma32(nc01,p12,v1)
                v2=c12*delta;v2=fma32(c13,old_delta,v2);v2=fma32(nc10,p2,v2);v2=fma32(nc11,p22,v2)
                forward[0,x]=v1;forward[1,x]=v2
                p12,p1=p1,v1;p22,p2=p2,v2
                old_delta,old=delta,cur
            r1=r12=r2=r22=old_delta=np.float32(0)
            old=src[z,y,nx-1]
            for x in range(nx-1,-1,-1):
                cur=src[z,y,x];delta=cur-old
                v1=c02*delta;v1=fma32(c03,old_delta,v1);v1=fma32(nc00,r1,v1);v1=fma32(nc01,r12,v1)
                v2=c12*delta;v2=fma32(c13,old_delta,v2);v2=fma32(nc10,r2,v2);v2=fma32(nc11,r22,v2)
                r12,r1=r1,v1;r22,r2=r2,v2
                old_delta,old=delta,cur
                corr=np.float32(forward[0,x]+v1)+np.float32(forward[1,x]+v2)
                dst[z,y,x]=cur+corr


@njit(cache=True,fastmath=False,error_model='numpy',parallel=True)
def _section_axis1_3d32(src,dst,coefficients):
    nz,ny,nx=src.shape
    bw=32
    nxb=(nx+bw-1)//bw
    c00,c01,c02,c03=coefficients[0,0],coefficients[0,1],coefficients[0,2],coefficients[0,3]
    c10,c11,c12,c13=coefficients[1,0],coefficients[1,1],coefficients[1,2],coefficients[1,3]
    nc00,nc01,nc10,nc11=-c00,-c01,-c10,-c11
    for tid in prange(nz*nxb):
        t=np.int64(tid);z=t//nxb;xb=t-z*nxb
        xs=xb*bw;bx=min(bw,nx-xs)
        fwd0=np.empty((ny,bw),np.float32)
        fwd1=np.empty((ny,bw),np.float32)
        p1=np.zeros(bw,np.float32);p12=np.zeros(bw,np.float32)
        p2=np.zeros(bw,np.float32);p22=np.zeros(bw,np.float32)
        old_d=np.zeros(bw,np.float32);old=np.empty(bw,np.float32)
        for j in range(bx):
            old[j]=src[z,0,xs+j]
        for y in range(ny):
            for j in range(bx):
                cur=src[z,y,xs+j];delta=cur-old[j];od=old_d[j]
                v1=c02*delta;v1=fma32(c03,od,v1);v1=fma32(nc00,p1[j],v1);v1=fma32(nc01,p12[j],v1)
                v2=c12*delta;v2=fma32(c13,od,v2);v2=fma32(nc10,p2[j],v2);v2=fma32(nc11,p22[j],v2)
                fwd0[y,j]=v1;fwd1[y,j]=v2
                p12[j]=p1[j];p1[j]=v1;p22[j]=p2[j];p2[j]=v2
                old_d[j]=delta;old[j]=cur
        p1.fill(np.float32(0));p12.fill(np.float32(0))
        p2.fill(np.float32(0));p22.fill(np.float32(0))
        old_d.fill(np.float32(0))
        for j in range(bx):
            old[j]=src[z,ny-1,xs+j]
        for y in range(ny-1,-1,-1):
            for j in range(bx):
                cur=src[z,y,xs+j];delta=cur-old[j];od=old_d[j]
                v1=c02*delta;v1=fma32(c03,od,v1);v1=fma32(nc00,p1[j],v1);v1=fma32(nc01,p12[j],v1)
                v2=c12*delta;v2=fma32(c13,od,v2);v2=fma32(nc10,p2[j],v2);v2=fma32(nc11,p22[j],v2)
                p12[j]=p1[j];p1[j]=v1;p22[j]=p2[j];p2[j]=v2
                old_d[j]=delta;old[j]=cur
                corr=np.float32(fwd0[y,j]+v1)+np.float32(fwd1[y,j]+v2)
                dst[z,y,xs+j]=cur+corr


@njit(cache=True,fastmath=False,error_model='numpy',parallel=True)
def _section_axis0_3d32(src,dst,coefficients):
    nz,ny,nx=src.shape
    bw=32
    nxb=(nx+bw-1)//bw
    c00,c01,c02,c03=coefficients[0,0],coefficients[0,1],coefficients[0,2],coefficients[0,3]
    c10,c11,c12,c13=coefficients[1,0],coefficients[1,1],coefficients[1,2],coefficients[1,3]
    nc00,nc01,nc10,nc11=-c00,-c01,-c10,-c11
    for tid in prange(ny*nxb):
        t=np.int64(tid);y=t//nxb;xb=t-y*nxb
        xs=xb*bw;bx=min(bw,nx-xs)
        fwd0=np.empty((nz,bw),np.float32)
        fwd1=np.empty((nz,bw),np.float32)
        p1=np.zeros(bw,np.float32);p12=np.zeros(bw,np.float32)
        p2=np.zeros(bw,np.float32);p22=np.zeros(bw,np.float32)
        old_d=np.zeros(bw,np.float32);old=np.empty(bw,np.float32)
        for j in range(bx):
            old[j]=src[0,y,xs+j]
        for z in range(nz):
            for j in range(bx):
                cur=src[z,y,xs+j];delta=cur-old[j];od=old_d[j]
                v1=c02*delta;v1=fma32(c03,od,v1);v1=fma32(nc00,p1[j],v1);v1=fma32(nc01,p12[j],v1)
                v2=c12*delta;v2=fma32(c13,od,v2);v2=fma32(nc10,p2[j],v2);v2=fma32(nc11,p22[j],v2)
                fwd0[z,j]=v1;fwd1[z,j]=v2
                p12[j]=p1[j];p1[j]=v1;p22[j]=p2[j];p2[j]=v2
                old_d[j]=delta;old[j]=cur
        p1.fill(np.float32(0));p12.fill(np.float32(0))
        p2.fill(np.float32(0));p22.fill(np.float32(0))
        old_d.fill(np.float32(0))
        for j in range(bx):
            old[j]=src[nz-1,y,xs+j]
        for z in range(nz-1,-1,-1):
            for j in range(bx):
                cur=src[z,y,xs+j];delta=cur-old[j];od=old_d[j]
                v1=c02*delta;v1=fma32(c03,od,v1);v1=fma32(nc00,p1[j],v1);v1=fma32(nc01,p12[j],v1)
                v2=c12*delta;v2=fma32(c13,od,v2);v2=fma32(nc10,p2[j],v2);v2=fma32(nc11,p22[j],v2)
                p12[j]=p1[j];p1[j]=v1;p22[j]=p2[j];p2[j]=v2
                old_d[j]=delta;old[j]=cur
                corr=np.float32(fwd0[z,j]+v1)+np.float32(fwd1[z,j]+v2)
                dst[z,y,xs+j]=cur+corr


def smooth_sections32(image,sigma,units='vox'):
    from fast_ants.core.types import Image
    sigmas=np.full(3,float(sigma)) if np.ndim(sigma)==0 else np.asarray(sigma,np.float64)
    if sigmas.shape!=(3,) or not np.isfinite(sigmas).all() or np.any(sigmas<0):raise ValueError('Invalid sigmas')
    if units=='mm':sigmas=sigmas/image.grid.spacing_xyz
    elif units!='vox':raise ValueError('Invalid units')
    if image.data.dtype!=np.float32:raise ValueError('Ordinary float32 image required')
    active=[d for d in (2,0,1) if sigmas[d]!=0]
    if not active:
        return Image(image.data.copy(),image.grid,image.metadata)
    for d in active:
        if image.data.shape[2-d]<4:raise ValueError('Four pixels required along filtered axes')
    threads=get_num_threads()
    if image.data.size>=16384 and image.data.flags.c_contiguous and threads>1:
        src=image.data
        buf_a=np.empty(src.shape,np.float32)
        buf_b=np.empty(src.shape,np.float32) if len(active)>1 else None
        cur_src=src
        cur_dst=buf_a
        for step,dimension in enumerate(active):
            axis=2-dimension
            coeff=coefficients32(float(sigmas[dimension]))
            if axis==2:
                workers=min(src.shape[0]*src.shape[1],max(threads*2,32),256)
                _section_axis2_3d32(cur_src,cur_dst,coeff,workers)
            elif axis==1:
                _section_axis1_3d32(cur_src,cur_dst,coeff)
            else:
                _section_axis0_3d32(cur_src,cur_dst,coeff)
            if step+1<len(active):
                cur_src=cur_dst
                cur_dst=buf_b if cur_dst is buf_a else buf_a
        return Image(cur_dst,image.grid,image.metadata)
    values=image.data.copy()
    for dimension in active:
        axis=2-dimension
        moved=np.moveaxis(values,axis,-1);shape=moved.shape
        lines=np.ascontiguousarray(moved.reshape(-1,shape[-1]))
        filtered=section_lines32(lines,coefficients32(float(sigmas[dimension])))
        values=np.ascontiguousarray(np.moveaxis(filtered.reshape(shape),-1,axis))
    return Image(values,image.grid,image.metadata)
