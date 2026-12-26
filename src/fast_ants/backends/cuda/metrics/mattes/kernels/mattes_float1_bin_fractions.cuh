float term=values[i]/params[0]-params[1];int index=min(max(int(term),2),int(meta[0])-3);
out0[i]=index;out1[i]=term-float(index);
