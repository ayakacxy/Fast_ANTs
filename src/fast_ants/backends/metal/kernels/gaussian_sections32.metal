uint line=thread_position_in_grid.x;uint L=meta[0],base=line*L;
for(uint section=0;section<2;section++){
  uint c=section*4;float previous=0,previous2=0,old_delta=0,old=data[base];
  for(uint i=0;i<L;i++){
    float current=data[base+i],delta=current-old;
    float value=coeff[c+2]*delta;
    value=metal::fma(coeff[c+3],old_delta,value);
    value=metal::fma(-coeff[c],previous,value);
    value=metal::fma(-coeff[c+1],previous2,value);
    out1[(line*2+section)*L+i]=value;
    previous2=previous;previous=value;old_delta=delta;old=current;
  }
}
float reverse1=0,reverse2=0,reverse12=0,reverse22=0,old_delta=0,old=data[base+L-1];
for(int i=int(L)-1;i>=0;i--){
  float current=data[base+i],delta=current-old;
  float value1=coeff[2]*delta;
  value1=metal::fma(coeff[3],old_delta,value1);
  value1=metal::fma(-coeff[0],reverse1,value1);
  value1=metal::fma(-coeff[1],reverse12,value1);
  float value2=coeff[6]*delta;
  value2=metal::fma(coeff[7],old_delta,value2);
  value2=metal::fma(-coeff[4],reverse2,value2);
  value2=metal::fma(-coeff[5],reverse22,value2);
  reverse12=reverse1;reverse1=value1;reverse22=reverse2;reverse2=value2;
  old_delta=delta;old=current;
  float correction=(out1[line*2*L+i]+value1)+(out1[(line*2+1)*L+i]+value2);
  out0[base+i]=current+correction;
}
