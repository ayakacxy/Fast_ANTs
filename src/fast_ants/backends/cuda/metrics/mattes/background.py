"""GPU zero-gradient support volume for ordinary-FP32 CUDA Mattes."""

from fast_ants.backends.cuda.runtime import cp


def _launch3d(nx, ny, nz):
    bx = min(nx, 32)
    by = min(ny, 4)
    bz = min(nz, 2)
    gx = (nx + bx - 1) // bx
    gy = (ny + by - 1) // by
    gz = (nz + bz - 1) // bz
    return (gx, gy, gz), (bx, by, bz)


def zero_support32(ctx, data):
    """Mark cells whose full [i-1,i+2]^3 trilinear gradient support is exact zero.

    Matches CPU FP32 and Metal zero_support32 semantics: NaN, infinity and
    nonzero finite values clear the flag; exact zero (including -0.0) retains it.
    """
    if not isinstance(data, cp.ndarray) or data.dtype != cp.float32 or data.ndim != 3 or min(data.shape) < 1:
        raise ValueError('CUDA zero support needs a nonempty 3D FP32 device image')
    nz, ny, nx = data.shape
    grid, block = _launch3d(nx, ny, nz)
    meta = ctx.meta(nx, ny, nz)
    along_x = ctx.call('zero_support_x32', '''
      int nx = int(meta[0]), ny = int(meta[1]), nz = int(meta[2]);
      int x = int(blockIdx.x * blockDim.x + threadIdx.x);
      int y = int(blockIdx.y * blockDim.y + threadIdx.y);
      int z = int(blockIdx.z * blockDim.z + threadIdx.z);
      if (x >= nx || y >= ny || z >= nz) return;
      unsigned int row = (static_cast<unsigned int>(z) * ny + y) * nx;
      int lo = max(0, x - 1), hi = min(nx, x + 3);
      bool empty = true;
      for (int xx = lo; xx < hi; xx++) {
        if (data[row + static_cast<unsigned int>(xx)] != 0.0f) { empty = false; break; }
      }
      out0[row + static_cast<unsigned int>(x)] = empty;''',
      {'data': data, 'meta': meta}, [data.shape], data.size, [cp.bool_], grid=grid, block=block)
    along_y = ctx.call('zero_support_y32', '''
      int nx = int(meta[0]), ny = int(meta[1]), nz = int(meta[2]);
      int x = int(blockIdx.x * blockDim.x + threadIdx.x);
      int y = int(blockIdx.y * blockDim.y + threadIdx.y);
      int z = int(blockIdx.z * blockDim.z + threadIdx.z);
      if (x >= nx || y >= ny || z >= nz) return;
      int lo = max(0, y - 1), hi = min(ny, y + 3);
      bool empty = true;
      for (int yy = lo; yy < hi; yy++) {
        if (!data[(static_cast<unsigned int>(z) * ny + yy) * nx + x]) { empty = false; break; }
      }
      out0[(static_cast<unsigned int>(z) * ny + y) * nx + x] = empty;''',
      {'data': along_x, 'meta': meta}, [data.shape], data.size, [cp.bool_], grid=grid, block=block)
    del along_x
    return ctx.call('zero_support_z32', '''
      int nx = int(meta[0]), ny = int(meta[1]), nz = int(meta[2]);
      int x = int(blockIdx.x * blockDim.x + threadIdx.x);
      int y = int(blockIdx.y * blockDim.y + threadIdx.y);
      int z = int(blockIdx.z * blockDim.z + threadIdx.z);
      if (x >= nx || y >= ny || z >= nz) return;
      int lo = max(0, z - 1), hi = min(nz, z + 3);
      bool empty = true;
      for (int zz = lo; zz < hi; zz++) {
        if (!data[(static_cast<unsigned int>(zz) * ny + y) * nx + x]) { empty = false; break; }
      }
      out0[(static_cast<unsigned int>(z) * ny + y) * nx + x] = empty;''',
      {'data': along_y, 'meta': meta}, [data.shape], data.size, [cp.bool_], grid=grid, block=block)
