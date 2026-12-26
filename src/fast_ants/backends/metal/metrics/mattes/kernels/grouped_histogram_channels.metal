uint task=thread_position_in_grid.x,B=meta[0],P=meta[1],K=P+1;
uint channel=task%K,part=(task/K)%meta[2],row=task/(meta[2]*K);
uint base=part*B*B*K;
for(uint j=0;j<B;j++){
  uint q=base+(row*B+j)*K+channel;out0[q]=0;out1[q]=0;
}
uint row_begin=offsets[row],length=offsets[row+1]-row_begin;
uint block=length/meta[2]+uint(length%meta[2]!=0);
uint begin=row_begin+metal::min(length,part*block);
uint end=begin+metal::min(block,row_begin+length-begin),count=0;
for(uint logical=begin;logical<end;logical++){
  uint n=indices[logical];
  if(!valid[n]||moving[n]<ranges[0]||moving[n]>ranges[1])continue;
  if(channel==0)count++;
  int mi=bin_indices[n];
  for(int j=mi-1;j<mi+3;j++){
    float argument=float(j-mi)-bin_fractions[n];
    float value;
    if(channel==0)value=cubic(argument);
    else value=intensity[n*P+channel-1]*cubic_derivative(argument);
    uint q=base+(row*B+uint(j))*K+channel;
    float2 total=compensated(float2(out0[q],out1[q]),value);
    out0[q]=total.x;out1[q]=total.y;
  }
}
if(channel==0)out2[part*B+row]=count;
