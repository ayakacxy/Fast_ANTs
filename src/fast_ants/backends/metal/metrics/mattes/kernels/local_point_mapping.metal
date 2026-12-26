uint i=thread_position_in_grid.x;
for(int c=0;c<3;c++){int base=bo[c];float v=offset[c];
  for(int j=0;j<3;j++){float q=points[3*i+j]-center[j];int whole=int(metal::floor(q));float fraction=q-float(whole);
    base+=integer[3*c+j]*whole;v=metal::fma(residual[3*c+j],float(whole),v);
    v=metal::fma(float(integer[3*c+j])+residual[3*c+j],fraction,v);}
  out0[3*i+c]=base;out1[3*i+c]=v;}
