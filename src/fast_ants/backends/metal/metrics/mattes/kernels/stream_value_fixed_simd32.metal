uint gid=thread_position_in_grid.x,lane=gid%32u,task=gid/32u;
uint B=meta[3],parts=meta[4],row=task/parts,part=task%parts;
uint row_begin=offsets[row],length=offsets[row+1]-row_begin;
uint block=length/parts+uint(length%parts!=0);
uint begin=row_begin+metal::min(length,part*block);
uint end=begin+metal::min(block,row_begin+length-begin);
int3 dimensions=int3(meta[0],meta[1],meta[2]);
float2 accum[NB];for(uint j=0;j<NB;j++)accum[j]=float2(0);
uint count=0,bad=0;
for(uint logical=begin+lane;logical<end;logical+=32u){
  uint n=indices[logical];bool finite_point=true;
  for(int j=0;j<3;j++)finite_point=finite_point&&metal::isfinite(points[3*n+j]);
  if(!finite_point){bad++;continue;}
  int3 base=int3(0);float3 position=float3(0);
  for(int c=0;c<3;c++){
    int b=bo[c];float value=offset[c];
    for(int j=0;j<3;j++){
      float q=points[3*n+j]-center[j];
      int whole=int(metal::floor(q));float fraction=q-float(whole);
      b+=integer[3*c+j]*whole;
      value=metal::fma(residual[3*c+j],float(whole),value);
      value=metal::fma(float(integer[3*c+j])+residual[3*c+j],fraction,value);
    }
    base[c]=b;position[c]=value;
  }
  if(!local_inside(base,position,dimensions))continue;
  float pixel=local_at(data,base,position,dimensions);
  if(!metal::isfinite(pixel)){bad++;continue;}
  if(pixel<ranges[0]||pixel>ranges[1])continue;
  // Preserve the rounded FP32 interpolated pixel and float1 division.
  float term=pixel/params[0]-params[1];
  if(!metal::isfinite(term)){bad++;continue;}
  int moving_bin=metal::clamp(int(term),2,int(B)-3);
  float fraction=term-float(moving_bin);count++;
  for(int j=moving_bin-1;j<moving_bin+3;j++)
    accum[j]=compensated(accum[j],cubic(float(j-moving_bin)-fraction));
}
for(uint j=0;j<NB;j++){
  float value=metal::simd_sum(accum[j].x);
  if(lane==0)out0[part*B*B+row*B+j]=value;
}
uint selected=metal::simd_sum(count),invalid=metal::simd_sum(bad);
if(lane==0){
  out1[part*(B+1u)+row]=selected;
  if(row==0)out1[part*(B+1u)+B]=0;
  out2[task]=invalid;
}
