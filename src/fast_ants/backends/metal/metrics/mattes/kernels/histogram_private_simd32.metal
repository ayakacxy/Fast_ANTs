uint gid=thread_position_in_grid.x,lane=gid%32u,task=gid/32u;
uint B=meta[1],P=meta[2],K=P+1,channel=task%K,row=(task/K)%B,chunk=task/(B*K);
uint N=meta[0],block=meta[3],S=B*B*K,base=chunk*S,cb=chunk*(B+1);
float2 accum[NB];
for(uint j=0;j<NB;j++)accum[j]=float2(0);
uint row_count=0,total_count=0;
for(uint n=chunk*block+lane;n<metal::min(N,(chunk+1)*block);n+=32u){
  if(moving[n]<ranges[2]||moving[n]>ranges[3])continue;
  int fi=metal::clamp(int(fixed[n]/fixed_params[0]-fixed_params[1]),2,int(B)-3);
  if(channel==0)total_count++;if(uint(fi)!=row)continue;if(channel==0)row_count++;
  int mi=bin_indices[n];
  for(int j=mi-1;j<mi+3;j++){
    float argument=float(j-mi)-bin_fractions[n];
    uint parameter=channel>0?channel-1:0;
    float value=channel==0?cubic(argument):intensity[n*P+parameter]*cubic_derivative(argument);
    accum[j]=compensated(accum[j],value);
  }
}
// Every lane participates, including lanes with no valid samples.
// Per-lane compensated sums are combined with the SIMD reduction;
// this changes grouping, not the per-sample PDF/derivative formula.
for(uint j=0;j<NB;j++){
  float total=metal::simd_sum(accum[j].x);
  if(lane==0){uint q=base+(row*B+j)*K+channel;out0[q]=total;out1[q]=0.0f;}
}
uint selected=metal::simd_sum(row_count),all_selected=metal::simd_sum(total_count);
if(lane==0&&channel==0){out2[cb+row]=selected;if(row==0)out2[cb+B]=all_selected;}
