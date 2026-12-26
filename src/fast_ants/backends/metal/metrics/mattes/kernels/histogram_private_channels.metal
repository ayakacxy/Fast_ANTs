uint task=thread_position_in_grid.x,B=meta[1],P=meta[2],K=P+1,channel=task%K,row=(task/K)%B,chunk=task/(B*K);
uint N=meta[0],block=meta[3],S=B*B*K,base=chunk*S,cb=chunk*(B+1);
for(uint j=0;j<B;j++){out0[base+(row*B+j)*K+channel]=0;out1[base+(row*B+j)*K+channel]=0;}
uint row_count=0,total_count=0;
for(uint n=chunk*block;n<metal::min(N,(chunk+1)*block);n++){
  if(moving[n]<ranges[2]||moving[n]>ranges[3])continue;
  int fi=metal::clamp(int(fixed[n]/fixed_params[0]-fixed_params[1]),2,int(B)-3);
  if(channel==0)total_count++;if(uint(fi)!=row)continue;if(channel==0)row_count++;
  int mi=bin_indices[n];
  for(int j=mi-1;j<mi+3;j++){float argument=float(j-mi)-bin_fractions[n];uint q=base+(fi*B+j)*K+channel;
    uint parameter=channel>0?channel-1:0;
    float value=channel==0?cubic(argument):intensity[n*P+parameter]*cubic_derivative(argument);
    float2 total=compensated(float2(out0[q],out1[q]),value);out0[q]=total.x;out1[q]=total.y;}
}
if(channel==0){out2[cb+row]=row_count;if(row==0)out2[cb+B]=total_count;}
