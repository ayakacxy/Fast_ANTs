uint gid=thread_position_in_grid.x,lane=gid%32u,task=gid/32u;
uint B=meta[1],P=meta[2],K=P+1,channel=task%K;
#if FIXED_ROWS
uint row=task/(128u*K),chunk=(task/K)%128u,N=meta[0],block=meta[3];
#else
uint row=(task/K)%B,chunk=task/(B*K),N=meta[0],block=meta[3];
#endif
uint S=B*B*K,base=chunk*S,cb=chunk*(B+1);
float2 accum[NB];for(uint j=0;j<NB;j++)accum[j]=float2(0);
uint row_count=0,total_count=0,bad=0;
#if FIXED_ROWS
uint row_begin=fixed_offsets[row];
uint length=fixed_offsets[row+1]-row_begin;
uint row_block=length/128u+uint(length%128u!=0);
uint begin=metal::min(length,chunk*row_block);
uint part_size=metal::min(row_block,length-begin);
for(uint logical=lane;logical<part_size;logical+=32u){
  uint n=fixed_indices[row_begin+begin+logical];
#else
for(uint n=chunk*block+lane;n<metal::min(N,(chunk+1)*block);n+=32u){
#endif
  uint state=states[n];if(!(state&1u))continue;
#if FIXED_ROWS
  if(!metal::isfinite(moving[n])){if(channel==0)bad++;continue;}
  if(moving[n]<ranges[0]||moving[n]>ranges[1])continue;
  if(channel==0)row_count++;
#else
  if(!metal::isfinite(moving[n])){if(row==0&&channel==0)bad++;continue;}
  if(moving[n]<ranges[0]||moving[n]>ranges[1])continue;
  if(channel==0)total_count++;
  uint fi=uint(fixed_bins[n]);if(fi!=row)continue;
  if(channel==0)row_count++;
#endif
  float intensity=0;
  if(channel>0){
    uint parameter=channel-1;
    bool planned=meta[4]&&meta[5]&&(state&2u);
    if(planned&&(state&4u))continue;
    float3 grad=float3(gradients[3*n],gradients[3*n+1],gradients[3*n+2]);
    int kind=plan[parameter*3];
    if(planned&&kind==2){
      intensity=grad[plan[parameter*3+1]];
    }else if(planned&&kind==1){
      int c=plan[parameter*3+1],j=plan[parameter*3+2];
      float local=local_offset[j];
      for(int k=0;k<3;k++)local+=local_linear[j*3+k]*(points[3*n+k]-local_center[k]);
      intensity=grad[c]*local;
    }else if(planned&&kind==3){
      int j=plan[parameter*3+1];
      float local=local_offset[j];
      for(int k=0;k<3;k++)local+=local_linear[j*3+k]*(points[3*n+k]-local_center[k]);
      for(int c=0;c<3;c++){
        float spatial=linear[parameter*9+c*3+j]*local;
        intensity=metal::fma(grad[c],spatial,intensity);
      }
    }else if(planned&&kind==4){
      for(int c=0;c<3;c++)
        intensity=metal::fma(grad[c],translation[parameter*3+c],intensity);
    }else{
      float local[3];
      for(int c=0;c<3;c++){
        float v=local_offset[c];
        for(int j=0;j<3;j++)v+=local_linear[c*3+j]*(points[3*n+j]-local_center[j]);
        local[c]=v;
      }
      for(int c=0;c<3;c++){
        float spatial=translation[parameter*3+c];
        for(int j=0;j<3;j++)spatial=metal::fma(linear[parameter*9+c*3+j],local[j],spatial);
        intensity=metal::fma(grad[c],spatial,intensity);
      }
    }
    if(!metal::isfinite(intensity)){bad++;continue;}
  }
  int mi=bin_indices[n];
  for(int j=mi-1;j<mi+3;j++){
    float argument=float(j-mi)-fractions[n];
    float value=channel==0?cubic(argument):intensity*cubic_derivative(argument);
    accum[j]=compensated(accum[j],value);
  }
}
for(uint j=0;j<NB;j++){
  float value=metal::simd_sum(accum[j].x);
  if(lane==0)out0[base+(row*B+j)*K+channel]=value;
}
#if FIXED_ROWS
uint selected=metal::simd_sum(row_count);
uint invalid=metal::simd_sum(bad);
if(lane==0){
  out2[task]=invalid;
  if(channel==0){out1[cb+row]=selected;if(row==0)out1[cb+B]=0u;}
}
#else
uint selected=metal::simd_sum(row_count),total=metal::simd_sum(total_count);
uint invalid=metal::simd_sum(bad);
if(lane==0){
  out2[task]=invalid;
  if(channel==0){out1[cb+row]=selected;if(row==0)out1[cb+B]=total;}
}
#endif
