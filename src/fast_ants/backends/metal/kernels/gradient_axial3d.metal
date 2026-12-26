uint3 p3=thread_position_in_grid;
int3 n=int3(meta[0],meta[1],meta[2]);
if(int(p3.x)>=n.x||int(p3.y)>=n.y||int(p3.z)>=n.z)return;
int3 p=int3(p3);
uint i=idx(p.x,p.y,p.z,n), count=meta[0]*meta[1]*meta[2];
float anchor=data[i];
int coords[3]={p.x,p.y,p.z};
int dims[3]={n.x,n.y,n.z};
uint strides[3]={1u,meta[0],meta[0]*meta[1]};
int axes[3]={AX0,AX1,AX2};
float sgns[3]={S0,S1,S2};
for(int c=0;c<3;c++){
  int ax=axes[c];
  int k=coords[ax], d=dims[ax];
  float g=0.0f;
  if(k<d-1&&d>=2){
    uint st=strides[ax];
    float pos=(data[i+st]-anchor)*0.5f;
    float neg=(k>0)?((data[i-st]-anchor)+(anchor-data[i-st])*0.5f):0.0f;
    g=(sgns[c]>0.0f?(pos-neg):(neg-pos))/spacing[c];
  }
  out0[c*count+i]=g;
}
