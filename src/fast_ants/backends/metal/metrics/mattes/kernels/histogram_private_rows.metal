uint task=thread_position_in_grid.x,B=meta[1],row=task%B,chunk=task/B;
uint N=meta[0],P=meta[2],K=P+1,block=meta[3],S=B*B*K,base=chunk*S,cb=chunk*(B+1);
for(uint i=0;i<B*K;i++){out0[base+row*B*K+i]=0;out1[base+row*B*K+i]=0;}
uint row_count=0,total_count=0;
for(uint n=chunk*block;n<metal::min(N,(chunk+1)*block);n++){
  if(moving[n]<ranges[2]||moving[n]>ranges[3])continue;
  int fi=metal::clamp(int(fixed[n]/fixed_params[0]-fixed_params[1]),2,int(B)-3);
  total_count++;if(uint(fi)!=row)continue;row_count++;
  int mi=bin_indices[n];
  for(int j=mi-1;j<mi+3;j++){float argument=float(j-mi)-bin_fractions[n];uint q=base+(fi*B+j)*K;
    float2 v=compensated(float2(out0[q],out1[q]),cubic(argument));out0[q]=v.x;out1[q]=v.y;
    float weight=cubic_derivative(argument);
    for(uint p=0;p<P;p++){uint k=q+1+p;v=compensated(float2(out0[k],out1[k]),intensity[n*P+p]*weight);out0[k]=v.x;out1[k]=v.y;}}
}
out2[cb+row]=row_count;if(row==0)out2[cb+B]=total_count;
