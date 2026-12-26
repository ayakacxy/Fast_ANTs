unsigned int line=i,L=meta[0],S=meta[1],N=meta[2];
unsigned int base=(line/S)*(L*S)+line%S;
float previous1=0,previous2=0,previous12=0,previous22=0,old_delta=0,old=data[base];
for(unsigned int p=0;p<L;p++){
  float current=data[base+p*S],delta=current-old;
  float value1=coeff[2]*delta;
  value1=fmaf(coeff[3],old_delta,value1);
  value1=fmaf(-coeff[0],previous1,value1);
  value1=fmaf(-coeff[1],previous12,value1);
  float value2=coeff[6]*delta;
  value2=fmaf(coeff[7],old_delta,value2);
  value2=fmaf(-coeff[4],previous2,value2);
  value2=fmaf(-coeff[5],previous22,value2);
  out1[p*N+line]=value1;out1[(L+p)*N+line]=value2;
  previous12=previous1;previous1=value1;previous22=previous2;previous2=value2;
  old_delta=delta;old=current;
}
float reverse1=0,reverse2=0,reverse12=0,reverse22=0;old_delta=0;old=data[base+(L-1)*S];
for(int p=int(L)-1;p>=0;p--){
  float current=data[base+p*S],delta=current-old;
  float value1=coeff[2]*delta;
  value1=fmaf(coeff[3],old_delta,value1);
  value1=fmaf(-coeff[0],reverse1,value1);
  value1=fmaf(-coeff[1],reverse12,value1);
  float value2=coeff[6]*delta;
  value2=fmaf(coeff[7],old_delta,value2);
  value2=fmaf(-coeff[4],reverse2,value2);
  value2=fmaf(-coeff[5],reverse22,value2);
  reverse12=reverse1;reverse1=value1;reverse22=reverse2;reverse2=value2;
  old_delta=delta;old=current;
  float correction=(out1[p*N+line]+value1)+(out1[(L+p)*N+line]+value2);
  out0[base+p*S]=current+correction;
}
