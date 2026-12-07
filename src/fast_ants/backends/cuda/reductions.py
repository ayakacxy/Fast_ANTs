"""Deterministic parallel reductions for ordinary FP32 device arrays.

Extrema preserve the earliest squared-norm argmax. Positive norm sums use a
fixed tree and a compensated block merge. Near an inverse stopping threshold,
the caller repeats the reference serial compensated reduction on the GPU.
"""

from fast_ants.backends.cuda.runtime import cp

TILE = 256


def range32(ctx, data):
    blocks = (data.size + TILE - 1) // TILE
    partial = ctx.call('range_tiles', '''
      unsigned int t=threadIdx.x;
      __shared__ float lo[256],hi[256];
      lo[t]=i<meta[0]?data[i]:INFINITY;hi[t]=i<meta[0]?data[i]:-INFINITY;
      __syncthreads();
      for(unsigned int stride=128;stride>0;stride/=2){
        if(t<stride){lo[t]=min(lo[t],lo[t+stride]);hi[t]=max(hi[t],hi[t+stride]);}
        __syncthreads();
      }
      if(t==0){out0[2*(i/256)]=lo[0];out0[2*(i/256)+1]=hi[0];}''',
      {'data': data, 'meta': ctx.meta(data.size)}, [(blocks, 2)], blocks*TILE)
    return ctx.call('range_merge', '''float lo=data[0],hi=data[1];
      for(unsigned int b=1;b<meta[0];b++){lo=min(lo,data[2*b]);hi=max(hi,data[2*b+1]);}
      out0[0]=lo;out0[1]=hi;''',
      {'data': partial, 'meta': ctx.meta(blocks)}, [(2,)], 1)


def maximum_vector(ctx, field, spacing):
    n = field.size // 3
    blocks = (n + TILE - 1) // TILE
    scores, indices = ctx.call('maximum_vector_tiles', '''
      unsigned int t=threadIdx.x, lane=t&31u, warp=t>>5, N=meta[0];
      __shared__ float warp_scores[8];__shared__ unsigned int warp_indices[8];
      float squared=0;
      if(i<N)for(int c=0;c<3;c++){float v=field[c*N+i]/spacing[c];squared+=v*v;}
      float best=squared>0?squared:0.0f;
      unsigned int best_idx=i<N?i:0xffffffffu;
      for(int shift=16;shift>0;shift>>=1){
        float other=__shfl_down_sync(0xffffffffu,best,shift);
        unsigned int oidx=__shfl_down_sync(0xffffffffu,best_idx,shift);
        if(other>best||(other==best&&oidx<best_idx)){best=other;best_idx=oidx;}
      }
      if(lane==0u){warp_scores[warp]=best;warp_indices[warp]=best_idx;}
      __syncthreads();
      if(t<32u){
        float bs=t<8u?warp_scores[t]:0.0f;
        unsigned int bi=t<8u?warp_indices[t]:0xffffffffu;
        for(int shift=4;shift>0;shift>>=1){
          float other=__shfl_down_sync(0xffffffffu,bs,shift);
          unsigned int oidx=__shfl_down_sync(0xffffffffu,bi,shift);
          if(other>bs||(other==bs&&oidx<bi)){bs=other;bi=oidx;}
        }
        if(t==0u){out0[blockIdx.x]=bs;out1[blockIdx.x]=bi;}
      }''',
      {'field': field, 'spacing': ctx.geometry(spacing), 'meta': ctx.meta(n)},
      [(blocks,), (blocks,)], blocks*TILE, [cp.float32, cp.uint32])
    return ctx.call('maximum_vector_merge', '''unsigned int t=threadIdx.x, lane=t&31u, warp=t>>5;
      float maximum=0;unsigned int selected=0;
      __shared__ float warp_maxima[8];__shared__ unsigned int warp_selected[8];
      for(unsigned int b=t;b<meta[1];b+=256){
        if(scores[b]>maximum||(scores[b]==maximum&&indices[b]<selected)){
          maximum=scores[b];selected=indices[b];}}
      for(int shift=16;shift>0;shift>>=1){
        float other=__shfl_down_sync(0xffffffffu,maximum,shift);
        unsigned int oidx=__shfl_down_sync(0xffffffffu,selected,shift);
        if(other>maximum||(other==maximum&&oidx<selected)){maximum=other;selected=oidx;}
      }
      if(lane==0u){warp_maxima[warp]=maximum;warp_selected[warp]=selected;}
      __syncthreads();
      if(t<32u){
        float fm=t<8u?warp_maxima[t]:0.0f;
        unsigned int fs=t<8u?warp_selected[t]:0xffffffffu;
        for(int shift=4;shift>0;shift>>=1){
          float other=__shfl_down_sync(0xffffffffu,fm,shift);
          unsigned int oidx=__shfl_down_sync(0xffffffffu,fs,shift);
          if(other>fm||(other==fm&&oidx<fs)){fm=other;fs=oidx;}
        }
        if(t==0u)warp_selected[0]=fs;
      }
      __syncthreads();
      if(t<3u)out0[t]=field[t*meta[0]+warp_selected[0]];''',
      {'field': field, 'scores': scores, 'indices': indices, 'meta': ctx.meta(n, blocks)}, [(3,)], TILE)


def norms(ctx, values):
    blocks = (values.size + TILE - 1) // TILE
    partial = ctx.call('norm_reduce_tiles', '''
      unsigned int t=threadIdx.x;
      __shared__ float sums[256],maxima[256];float v=i<meta[0]?data[i]:0.0f;
      sums[t]=v;maxima[t]=v;__syncthreads();
      for(unsigned int stride=128;stride>0;stride/=2){
        if(t<stride){sums[t]+=sums[t+stride];maxima[t]=max(maxima[t],maxima[t+stride]);}
        __syncthreads();
      }
      if(t==0){out0[2*(i/256)]=sums[0];out0[2*(i/256)+1]=maxima[0];}''',
      {'data': values, 'meta': ctx.meta(values.size)}, [(blocks, 2)], blocks*TILE)
    return ctx.call('norm_reduce_merge', '''float2 total=make_float2(0.0f,0.0f);float maximum=0;
      for(unsigned int b=0;b<meta[1];b++){total=compensated(total,data[2*b]);maximum=max(maximum,data[2*b+1]);}
      out0[0]=total.x/float(meta[0]);out0[1]=maximum;''',
      {'data': partial, 'meta': ctx.meta(values.size, blocks)}, [(2,)], 1)


def cc_score(ctx,score,valid):
    blocks=(score.size+TILE-1)//TILE
    sums,counts=ctx.call('cc_reduce_tiles','''
      unsigned int t=threadIdx.x;
      __shared__ float sums[256];__shared__ unsigned int counts[256];
      bool take=i<meta[0]&&valid[i];sums[t]=take?score[i]:0.0f;counts[t]=static_cast<unsigned int>(take);
      __syncthreads();
      for(unsigned int stride=128;stride>0;stride/=2){
        if(t<stride){sums[t]+=sums[t+stride];counts[t]+=counts[t+stride];}
        __syncthreads();
      }
      if(t==0){out0[i/256]=sums[0];out1[i/256]=counts[0];}''',
      {'score':score,'valid':valid,'meta':ctx.meta(score.size)},[(blocks,),(blocks,)],blocks*TILE,[cp.float32,cp.uint32])
    return ctx.call('cc_reduce_merge','''float2 total=make_float2(0.0f,0.0f);unsigned int count=0;
      for(unsigned int b=0;b<meta[0];b++){total=compensated(total,sums[b]);count+=counts[b];}
      out0[0]=count?total.x/float(count):0.0f;out1[0]=count;''',
      {'sums':sums,'counts':counts,'meta':ctx.meta(blocks)},[(1,),(1,)],1,[cp.float32,cp.uint32])


def _row_norm_partials(ctx,values):
    nz,ny,nx=values.shape;rows=nz*ny;blocks=(rows+TILE-1)//TILE
    partial=ctx.call('inverse_norm_rows','''float2 total=make_float2(0.0f,0.0f);float maximum=0.0f;
      if(i<meta[1])for(unsigned int x=0;x<meta[0];x++){
        float v=data[i*meta[0]+x];maximum=max(maximum,v);
        if(isfinite(v)&&isfinite(total.x))total=compensated(total,v);
        else total=make_float2(total.x+v,0.0f);
      }
      __shared__ float sums[256],maxima[256];unsigned int t=threadIdx.x;
      sums[t]=total.x;maxima[t]=maximum;__syncthreads();
      for(unsigned int stride=1;stride<256;stride*=2){
        if(t%(2*stride)==0&&i+stride<meta[1]){
          sums[t]+=sums[t+stride];maxima[t]=max(maxima[t],maxima[t+stride]);
        }
        __syncthreads();
      }
      if(t==0){out0[2*blockIdx.x]=sums[0];out0[2*blockIdx.x+1]=maxima[0];}''',
      {'data':values,'meta':ctx.meta(nx,rows)},[(blocks,2)],blocks*TILE)
    return partial


def row_norms(ctx,values):
    """Match CPU inverse row-wise Kahan sums and the fixed pairwise merge."""
    partial=_row_norm_partials(ctx,values);blocks=partial.shape[0]
    # A 256-row subtree in each block retains the CPU's first eight levels.
    # One block owns the scratch so every tree level can share one barrier.
    # Retaining the left row of each pair preserves the CPU addition order
    # without overwriting a row another thread still needs in this level.
    merged=ctx.call('inverse_norm_row_merge','''
      for(unsigned int row=i;row<meta[0];row+=256){out0[2*row]=data[2*row];out0[2*row+1]=data[2*row+1];}
      __syncthreads();
      for(unsigned int stride=1;stride<meta[0];stride*=2){
        for(unsigned int row=2*stride*i;row<meta[0];row+=2*stride*256){
          unsigned int other=row+stride;
          if(other<meta[0]){out0[2*row]+=out0[2*other];out0[2*row+1]=max(out0[2*row+1],out0[2*other+1]);}
        }
        __syncthreads();
      }
      if(i==0)out0[0]/=float(meta[1]);''',
      {'data':partial,'meta':ctx.meta(blocks,values.size)},[(blocks,2)],TILE)
    return merged.reshape(-1)[:2]


def row_norms_pair(ctx,first,second):
    """Merge two unchanged row trees in independent blocks and one packet."""
    a,b=_row_norm_partials(ctx,first),_row_norm_partials(ctx,second)
    blocks=max(a.shape[0],b.shape[0])
    _,controls=ctx.call('inverse_norm_pair_merge','''
      unsigned int side=blockIdx.x,t=threadIdx.x,count=meta[2*side];
      const float* data=side==0?first:second;float* scratch=out0+2*side*meta[4];
      for(unsigned int row=t;row<count;row+=256){scratch[2*row]=data[2*row];scratch[2*row+1]=data[2*row+1];}
      __syncthreads();
      for(unsigned int stride=1;stride<count;stride*=2){
        for(unsigned int row=2*stride*t;row<count;row+=2*stride*256){
          unsigned int other=row+stride;
          if(other<count){scratch[2*row]+=scratch[2*other];scratch[2*row+1]=max(scratch[2*row+1],scratch[2*other+1]);}
        }
        __syncthreads();
      }
      if(t==0){out1[2*side]=scratch[0]/float(meta[2*side+1]);out1[2*side+1]=scratch[1];}''',
      {'first':a,'second':b,'meta':ctx.meta(a.shape[0],first.size,b.shape[0],second.size,blocks)},
      [(2,blocks,2),(2,2)],2*TILE)
    return controls


def serial_norms(ctx,values):
    return ctx.call('norm_reduce_serial_guard','''float2 total=make_float2(0.0f,0.0f);float maximum=0.0f;
      for(unsigned int j=0;j<meta[0];j++){total=compensated(total,data[j]);maximum=max(maximum,data[j]);}
      out0[0]=total.x/float(meta[0]);out0[1]=maximum;''',
      {'data':values,'meta':ctx.meta(values.size)},[(2,)],1)


def serial_cc_score(ctx,score,valid):
    return ctx.call('cc_reduce_serial_guard','''float2 total=make_float2(0.0f,0.0f);unsigned int count=0;
      for(unsigned int j=0;j<meta[0];j++)if(valid[j]){total=compensated(total,score[j]);count++;}
      out0[0]=count?total.x/float(count):0.0f;out1[0]=count;''',
      {'score':score,'valid':valid,'meta':ctx.meta(score.size)},[(1,),(1,)],1,[cp.float32,cp.uint32])


def nonorm_pair_merge(ctx, pending_blocks):
    """Merge 1 or 2 sides of per-block norm sums and maxima into (sides, 2) controls."""
    if len(pending_blocks) == 1:
        b_sum, b_max, nvox = pending_blocks[0]
        nb = b_sum.size
        return ctx.call('nonorm_single_merge', '''
          unsigned int t=threadIdx.x, lane=t&31u, warp=t>>5;
          float2 total=make_float2(0.0f,0.0f); float mx=0.0f;
          for(unsigned int b=t;b<meta[0];b+=256u){
            float s=sums[b], m=maxes[b];
            total=(isfinite(s)&&isfinite(total.x))?compensated(total,s):make_float2(total.x+s,0.0f);
            mx=(!isfinite(m)||!isfinite(mx))?(mx+m):fmaxf(mx,m);
          }
          float s=total.x;
          for(int shift=16;shift>0;shift>>=1){
            float os=__shfl_down_sync(0xffffffffu,s,shift);
            float om=__shfl_down_sync(0xffffffffu,mx,shift);
            s+=os;
            mx=(!isfinite(om)||!isfinite(mx))?(mx+om):fmaxf(mx,om);
          }
          __shared__ float ws[8], wm[8];
          if(lane==0u){ws[warp]=s;wm[warp]=mx;}
          __syncthreads();
          if(t<32u){
            float fs=t<8u?ws[t]:0.0f, fm=t<8u?wm[t]:0.0f;
            for(int shift=4;shift>0;shift>>=1){
              float os=__shfl_down_sync(0xffffffffu,fs,shift);
              float om=__shfl_down_sync(0xffffffffu,fm,shift);
              fs+=os;
              fm=(!isfinite(om)||!isfinite(fm))?(fm+om):fmaxf(fm,om);
            }
            if(t==0u){out0[0]=fs/float(meta[1]);out0[1]=fm;}
          }''',
          {'sums': b_sum, 'maxes': b_max, 'meta': ctx.meta(nb, nvox)},
          [(1, 2)], 256, [cp.float32], grid=(1,), block=(256,))
    (s0, m0, n0), (s1, m1, n1) = pending_blocks
    return ctx.call('nonorm_pair_merge', '''
      unsigned int side=blockIdx.x, t=threadIdx.x, lane=t&31u, warp=t>>5;
      const float* sums=side==0u?s0:s1;
      const float* maxes=side==0u?m0:m1;
      unsigned int nb=side==0u?meta[0]:meta[2];
      unsigned int nvox=side==0u?meta[1]:meta[3];
      float2 total=make_float2(0.0f,0.0f); float mx=0.0f;
      for(unsigned int b=t;b<nb;b+=256u){
        float s=sums[b], m=maxes[b];
        total=(isfinite(s)&&isfinite(total.x))?compensated(total,s):make_float2(total.x+s,0.0f);
        mx=(!isfinite(m)||!isfinite(mx))?(mx+m):fmaxf(mx,m);
      }
      float s=total.x;
      for(int shift=16;shift>0;shift>>=1){
        float os=__shfl_down_sync(0xffffffffu,s,shift);
        float om=__shfl_down_sync(0xffffffffu,mx,shift);
        s+=os;
        mx=(!isfinite(om)||!isfinite(mx))?(mx+om):fmaxf(mx,om);
      }
      __shared__ float ws[8], wm[8];
      if(lane==0u){ws[warp]=s;wm[warp]=mx;}
      __syncthreads();
      if(t<32u){
        float fs=t<8u?ws[t]:0.0f, fm=t<8u?wm[t]:0.0f;
        for(int shift=4;shift>0;shift>>=1){
          float os=__shfl_down_sync(0xffffffffu,fs,shift);
          float om=__shfl_down_sync(0xffffffffu,fm,shift);
          fs+=os;
          fm=(!isfinite(om)||!isfinite(fm))?(fm+om):fmaxf(fm,om);
        }
        if(t==0u){out0[2u*side]=fs/float(nvox);out0[2u*side+1u]=fm;}
      }''',
      {'s0': s0, 'm0': m0, 's1': s1, 'm1': m1, 'meta': ctx.meta(s0.size, n0, s1.size, n1)},
      [(2, 2)], 512, [cp.float32], grid=(2,), block=(256,))


def residual_serial_norms(ctx, residual, spacing):
    """Exact serial compensated norm guard computed from a residual field without norms scratch."""
    nvox = residual.size // 3
    return ctx.call('residual_serial_norms_guard', '''
      unsigned int N=meta[0];
      float2 total=make_float2(0.0f,0.0f); float maximum=0.0f;
      for(unsigned int j=0;j<N;j++){
        float v0=residual[j]/spacing[0], v1=residual[N+j]/spacing[1], v2=residual[2u*N+j]/spacing[2];
        float v=sqrtf(v0*v0+v1*v1+v2*v2);
        total=(isfinite(v)&&isfinite(total.x))?compensated(total,v):make_float2(total.x+v,0.0f);
        maximum=(!isfinite(v)||!isfinite(maximum))?(maximum+v):fmaxf(maximum,v);
      }
      out0[0]=total.x/float(N); out0[1]=maximum;''',
      {'residual': residual, 'spacing': ctx.geometry(spacing), 'meta': ctx.meta(nvox)}, [(2,)], 1)
