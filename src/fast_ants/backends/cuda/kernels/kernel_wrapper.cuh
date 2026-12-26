extern "C" __global__ void fastants___NAME__(__ARGS__) {
    unsigned int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=nwork)return;
    __BODY__
}
