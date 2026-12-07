"""ANTs default endpoint-histogram windowing, without optional winsorization.

ANTs PreprocessImage uses ITK's 256-bin histogram with marginal scale 10 even
when the quantiles are 0 and 1. Its upper endpoint includes the histogram
margin, and both endpoint quantiles are stored as float before windowing.
This differs from dividing by the observed image min/max.
"""

import numpy as np
from numba import njit
from fast_ants.backends.cpu.common.reductions import minmax


def window_parameters(minimum,maximum):
    minimum,maximum=float(minimum),float(maximum)
    if maximum<=minimum:return minimum,maximum,0.,0.
    low=float(np.float32(minimum))
    high=float(np.float32(maximum+(maximum-minimum)/256./10.))
    if not np.isfinite([low,high]).all() or high<=low:raise ValueError("ANTs default window endpoints are not representable")
    scale=1./(high-low)
    return low,high,scale,-low*scale


@njit(cache=True,fastmath=False)
def window64(values,low,high,scale,offset):
    output=np.empty(values.shape,np.float64)
    src,dst=values.ravel(),output.ravel()
    for i in range(src.size):
        value=src[i]
        if scale==0.:dst[i]=0.
        elif value<low:dst[i]=0.
        elif value>high:dst[i]=1.
        else:dst[i]=value*scale+offset
    return output


class PreparationCache:
    """Bounded reuse of identical positive-sigma image smoothing in one fit."""

    def __init__(self,maximum_bytes=256*1024**2):
        self.maximum_bytes=int(maximum_bytes)
        self.bytes=0
        self.hits=0
        self.misses=0
        self.entries={}

    def smooth(self,smooth_fn,image,sigma,units):
        """Return a cached smoothed image for positive sigma, or smooth directly."""
        sigmas=np.full(3,float(sigma)) if np.ndim(sigma)==0 else np.asarray(sigma,np.float64)
        if sigmas.shape!=(3,) or not np.isfinite(sigmas).all() or np.any(sigmas<0):
            return smooth_fn(image,sigma,units)
        key=(id(image.data),id(image.grid),tuple(sigmas),units)
        if key in self.entries:
            self.hits+=1
            return self.entries[key][1]
        self.misses+=1
        result=smooth_fn(image,sigma,units)
        if np.any(sigmas>0) and result.data.nbytes<=self.maximum_bytes-self.bytes:
            self.entries[key]=(image,result)
            self.bytes+=result.data.nbytes
        return result
