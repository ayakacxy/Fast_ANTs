"""Recursive image and discrete displacement-field Gaussian kernels."""
import numpy as np


def recursive(ctx,lines,coefficients):
    coeff=np.asarray(coefficients,np.float32);count,length=lines.shape
    outputs=ctx.call('recursive', '''uint line=thread_position_in_grid.x;int L=int(meta[0]);uint base=line*L;
      float anchor=data[base];
      for(int i=0;i<L;i++){float2 feed=float2(0),back=float2(0);
        for(int j=0;j<4;j++){
          feed=compensated(feed,coeff[j]*(data[base+metal::max(0,i-j)]-anchor));
          float v=i-j-1>=0?coeff[4+j]*out1[base+i-j-1]:coeff[12+j]*(data[base]-anchor);
          back=compensated(back,v);}
        out1[base+i]=feed.x-back.x;}
      for(int i=L-1;i>=0;i--){float2 feed=float2(0),back=float2(0);
        for(int j=0;j<4;j++){
          feed=compensated(feed,coeff[8+j]*(data[base+metal::min(L-1,i+j+1)]-anchor));
          float v=i+j+1<L?coeff[4+j]*out2[base+i+j+1]:coeff[16+j]*(data[base+L-1]-anchor);
          back=compensated(back,v);}
        out2[base+i]=feed.x-back.x;}
      for(int i=0;i<L;i++)out0[base+i]=out1[base+i]+out2[base+i]+anchor;''',
      {'data':lines,'coeff':ctx.upload(coeff),'meta':ctx.meta(length)},[lines.shape]*3,count)
    return outputs[0]


def convolve(ctx,lines,kernel):
    count,length=lines.shape
    return ctx.call('convolve', '''uint i=thread_position_in_grid.x;int L=int(meta[0]),K=int(meta[1]);
       uint base=(i/L)*L;int p=i%L;float2 total=float2(0);
       for(int k=0;k<K;k++) total=compensated(total,coeff[k]*data[base+metal::clamp(p+k-K/2,0,L-1)]);
       out0[i]=total.x;''',{'data':lines,'coeff':ctx.upload(kernel),'meta':ctx.meta(length,len(kernel))},[lines.shape],lines.size)


from fast_ants.backends.metal.runtime import mx


def convolve_field(ctx,values,kernel,dimension,original=None,weight=None,*,return_max_tiles=False,spacing=None):
    """Convolve native (component,z,y,x) storage without axis-copy buffers.

    Adjacent GPU threads write adjacent voxels for every axis. On the last
    axis, the optional original field folds in the existing boundary/mix pass
    and optionally reduces per-tile maximum-norm candidates in the same pass.
    """
    _,nz,ny,nx=values.shape
    N=nx*ny*nz
    K=len(kernel)
    if dimension==0 and nx>=32 and K<=65 and not return_max_tiles:
        gx=(nx+255)//256
        source='''
          uint3 p3=thread_position_in_grid,lt=thread_position_in_threadgroup,tgp=p3/uint3(256u,1u,1u);
          int L=int(meta[0]),K=int(meta[1]),rad=K/2;
          uint row=(p3.z*meta[2]+p3.y)*meta[0];
          int gx_base=int(tgp.x)*256;
          threadgroup float sh[256+64];
          uint total_load=uint(256+2*rad);
          for(uint u=lt.x;u<total_load;u+=256u){
            int sx=metal::clamp(gx_base+int(u)-rad,0,L-1);
            sh[u]=data[row+uint(sx)];
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
          int x=gx_base+int(lt.x);
          if(x<L){
            float2 total=float2(0);
            for(int k=0;k<K;k++)total=compensated(total,coeff[k]*sh[int(lt.x)+k]);
            out0[row+uint(x)]=total.x;
          }'''
        return ctx.call('convolve_field_x_tiled32',source,
            {'data':values,'coeff':ctx.upload(kernel),'meta':ctx.meta(nx,K,ny)},
            [values.shape],values.size,grid=(gx*256,ny,3*nz),threadgroup=(256,1,1))

    if dimension in (1,2):
        stride=(1,nx,nx*ny)[dimension]
        length=(nx,ny,nz)[dimension]
        inputs={'data':values,'coeff':ctx.upload(kernel)}
        need_mix=original is not None
        skip_orig=need_mix and float(np.float32(weight))==1.0
        axis_char='y' if dimension==1 else 'z'
        if return_max_tiles and spacing is not None:
            gx,gy,gz=(nx+15)//16,(ny+3)//4,(nz+3)//4
            blocks=gx*gy*gz
            inputs['spacing']=ctx.upload(spacing)
            inputs['meta']=ctx.meta(length,K,stride,nx,ny,nz,gx,gy)
            body='''
              uint3 p3=thread_position_in_grid,lt=thread_position_in_threadgroup;
              uint3 tgid=p3/uint3(16u,4u,4u);
              uint tid=(lt.z*4u+lt.y)*16u+lt.x;
              int nx=int(meta[3]),ny=int(meta[4]),nz=int(meta[5]);
              int L=int(meta[0]),K=int(meta[1]);uint S=meta[2],N=uint(nx*ny*nz);
              threadgroup float s_scores[256];threadgroup uint s_indices[256];
              float best_sq=0.0f;uint best_idx=0xffffffffu;
              if(int(p3.x)<nx&&int(p3.y)<ny&&int(p3.z)<nz){
                int3 q3=int3(p3);
                uint i=idx(q3.x,q3.y,q3.z,int3(nx,ny,nz));
                int p=q3.'''+axis_char+''';
                uint base=i-uint(p)*S;
                bool is_edge=edge(q3,int3(nx,ny,nz));
                float sq=0.0f;
                for(int c=0;c<3;c++){
                  uint cbase=uint(c)*N+base;
                  float2 total=float2(0);
                  for(int k=0;k<K;k++){
                    uint j=cbase+uint(metal::clamp(p+k-K/2,0,L-1))*S;
                    total=compensated(total,coeff[k]*data[j]);
                  }'''
            if need_mix and not skip_orig:
                inputs['original']=original;inputs['weight']=ctx.upload([weight])
                body+='''
                  float v=is_edge?0.0f:(total.x*weight[0]+original[uint(c)*N+i]*(1.0f-weight[0]));'''
                name='convolve_field_axis_mix_max32'
            elif need_mix:
                body+='''
                  float v=is_edge?0.0f:total.x;'''
                name='convolve_field_axis_zb_max32'
            else:
                body+='''
                  float v=total.x;'''
                name='convolve_field_axis_max32'
            body+='''
                  out0[uint(c)*N+i]=v;
                  float sv=v/spacing[c];sq+=sv*sv;
                }
                best_sq=sq>0.0f?sq:0.0f;best_idx=i;
              }
              s_scores[tid]=best_sq;s_indices[tid]=best_idx;
              threadgroup_barrier(mem_flags::mem_threadgroup);
              for(uint st=128u;st>0u;st/=2u){
                if(tid<st){
                  float other=s_scores[tid+st];uint oidx=s_indices[tid+st];
                  if(other>s_scores[tid]||(other==s_scores[tid]&&oidx<s_indices[tid])){
                    s_scores[tid]=other;s_indices[tid]=oidx;
                  }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
              }
              if(tid==0u){
                uint b=(tgid.z*meta[7]+tgid.y)*meta[6]+tgid.x;
                out1[b]=s_scores[0];out2[b]=s_indices[0];
              }'''
            return ctx.call(name,body,inputs,[values.shape,(blocks,),(blocks,)],N,
                [mx.float32,mx.float32,mx.uint32],
                grid=(gx*16,gy*4,gz*4),threadgroup=(16,4,4))

        inputs['meta']=ctx.meta(length,K,stride,nx,ny,nz)
        body='''
          uint3 p3=thread_position_in_grid;
          int nx=int(meta[3]),ny=int(meta[4]),nz=int(meta[5]);
          if(int(p3.x)>=nx||int(p3.y)>=ny||int(p3.z)>=nz)return;
          int3 q3=int3(p3);
          uint i=idx(q3.x,q3.y,q3.z,int3(nx,ny,nz));
          int L=int(meta[0]),K=int(meta[1]);uint S=meta[2],N=uint(nx*ny*nz);
          int p=q3.'''+axis_char+''';
          uint base=i-uint(p)*S;'''
        if need_mix and not skip_orig:
            inputs['original']=original;inputs['weight']=ctx.upload([weight])
            body+='''
              bool is_edge=edge(q3,int3(nx,ny,nz));
              for(int c=0;c<3;c++){
                uint cbase=uint(c)*N+base;
                float2 total=float2(0);
                for(int k=0;k<K;k++)total=compensated(total,coeff[k]*data[cbase+uint(metal::clamp(p+k-K/2,0,L-1))*S]);
                out0[uint(c)*N+i]=is_edge?0.0f:(total.x*weight[0]+original[uint(c)*N+i]*(1.0f-weight[0]));
              }'''
            name='convolve_field_axis_mix'
        elif need_mix:
            body+='''
              bool is_edge=edge(q3,int3(nx,ny,nz));
              for(int c=0;c<3;c++){
                uint cbase=uint(c)*N+base;
                float2 total=float2(0);
                for(int k=0;k<K;k++)total=compensated(total,coeff[k]*data[cbase+uint(metal::clamp(p+k-K/2,0,L-1))*S]);
                out0[uint(c)*N+i]=is_edge?0.0f:total.x;
              }'''
            name='convolve_field_axis_zb'
        else:
            body+='''
              for(int c=0;c<3;c++){
                uint cbase=uint(c)*N+base;
                float2 total=float2(0);
                for(int k=0;k<K;k++)total=compensated(total,coeff[k]*data[cbase+uint(metal::clamp(p+k-K/2,0,L-1))*S]);
                out0[uint(c)*N+i]=total.x;
              }'''
            name='convolve_field_axis'
        return ctx.call(name,body,inputs,[values.shape],N,
            grid=(nx,ny,nz),threadgroup=(min(nx,16),min(ny,4),min(nz,4)))

    stride=(1,nx,nx*ny)[dimension]
    length=(nx,ny,nz)[dimension]
    inputs={'data':values,'coeff':ctx.upload(kernel),
            'meta':ctx.meta(length,len(kernel),stride,nx,ny,nz)}
    source='''uint i=thread_position_in_grid.x;
      int L=int(meta[0]),K=int(meta[1]),S=int(meta[2]);
      int p=int(i/uint(S))%L;uint base=i-uint(p*S);float2 total=float2(0);
      for(int k=0;k<K;k++){
        uint j=base+uint(metal::clamp(p+k-K/2,0,L-1)*S);
        total=compensated(total,coeff[k]*data[j]);
      }
    '''
    if original is None:
        source+='out0[i]=total.x;'
        name='convolve_field_axis'
    elif float(np.float32(weight))==1.0:
        source+='''int3 n=int3(meta[3],meta[4],meta[5]);
          int3 p3=xyz(i%(meta[3]*meta[4]*meta[5]),n);
          out0[i]=edge(p3,n)?0.0f:total.x;'''
        name='convolve_field_axis_zb'
    else:
        inputs.update(original=original,weight=ctx.upload([weight]))
        source+='''int3 n=int3(meta[3],meta[4],meta[5]);
          int3 p3=xyz(i%(meta[3]*meta[4]*meta[5]),n);
          out0[i]=edge(p3,n)?0.0f:total.x*weight[0]+original[i]*(1.0f-weight[0]);'''
        name='convolve_field_axis_mix'
    return ctx.call(name,source,inputs,[values.shape],values.size)


def mix_boundary(ctx,smoothed,original,weight):
    _,nz,ny,nx=original.shape
    return ctx.call('mix_boundary', '''uint i=thread_position_in_grid.x;int3 n=int3(meta[0],meta[1],meta[2]);
       int3 p=xyz(i%(meta[0]*meta[1]*meta[2]),n);
       out0[i]=edge(p,n)?0.0f:smoothed[i]*weight[0]+original[i]*(1.0f-weight[0]);''',
       {'smoothed':smoothed,'original':original,'weight':ctx.upload([weight]),'meta':ctx.meta(nx,ny,nz)},[original.shape],original.size)
