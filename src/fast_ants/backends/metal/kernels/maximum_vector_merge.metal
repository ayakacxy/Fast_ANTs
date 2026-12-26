float maximum=0;uint selected=0;
for(uint b=0;b<meta[1];b++){
  if(scores[b]>maximum||(scores[b]==maximum&&indices[b]<selected)){
    maximum=scores[b];selected=indices[b];}}
for(int c=0;c<3;c++)out0[c]=field[c*meta[0]+selected];
