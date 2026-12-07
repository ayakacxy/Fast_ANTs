"""GPU zero-gradient support volume for ordinary-FP32 Metal Mattes."""

from fast_ants.backends.metal.runtime import mx


def _tg3d(nx, ny, nz):
    return (min(nx, 16), min(ny, 4), min(nz, 4))


def zero_support32(ctx, data):
    """Mark cells whose full [i-1,i+2]^3 trilinear gradient support is exact zero.

    Matches CPU FP32 ``zero_support32`` semantics: NaN, infinity and nonzero
    finite values clear the flag; exact zero (including -0.0) retains it.
    """
    if not isinstance(data, mx.array) or data.dtype != mx.float32 or data.ndim != 3 or min(data.shape) < 1:
        raise ValueError('Metal zero support needs a nonempty 3D FP32 device image')
    nz, ny, nx = data.shape
    grid = (nx, ny, nz)
    tg = _tg3d(nx, ny, nz)
    meta = ctx.meta(nx, ny, nz)
    along_x = ctx.call('zero_support_x32', '''
      uint3 p = thread_position_in_grid;
      int nx = int(meta[0]), ny = int(meta[1]), nz = int(meta[2]);
      int x = int(p.x), y = int(p.y), z = int(p.z);
      if (x >= nx || y >= ny || z >= nz) return;
      uint row = uint((z * ny + y) * nx);
      int lo = metal::max(0, x - 1), hi = metal::min(nx, x + 3);
      bool empty = true;
      for (int xx = lo; xx < hi; xx++) {
        if (data[row + uint(xx)] != 0.0f) { empty = false; break; }
      }
      out0[row + uint(x)] = empty;''',
      {'data': data, 'meta': meta}, [data.shape], data.size, [mx.bool_], grid=grid, threadgroup=tg)
    along_y = ctx.call('zero_support_y32', '''
      uint3 p = thread_position_in_grid;
      int nx = int(meta[0]), ny = int(meta[1]), nz = int(meta[2]);
      int x = int(p.x), y = int(p.y), z = int(p.z);
      if (x >= nx || y >= ny || z >= nz) return;
      int lo = metal::max(0, y - 1), hi = metal::min(ny, y + 3);
      bool empty = true;
      for (int yy = lo; yy < hi; yy++) {
        if (!data[uint((z * ny + yy) * nx + x)]) { empty = false; break; }
      }
      out0[uint((z * ny + y) * nx + x)] = empty;''',
      {'data': along_x, 'meta': meta}, [data.shape], data.size, [mx.bool_], grid=grid, threadgroup=tg)
    del along_x
    return ctx.call('zero_support_z32', '''
      uint3 p = thread_position_in_grid;
      int nx = int(meta[0]), ny = int(meta[1]), nz = int(meta[2]);
      int x = int(p.x), y = int(p.y), z = int(p.z);
      if (x >= nx || y >= ny || z >= nz) return;
      int lo = metal::max(0, z - 1), hi = metal::min(nz, z + 3);
      bool empty = true;
      for (int zz = lo; zz < hi; zz++) {
        if (!data[uint((zz * ny + y) * nx + x)]) { empty = false; break; }
      }
      out0[uint((z * ny + y) * nx + x)] = empty;''',
      {'data': along_y, 'meta': meta}, [data.shape], data.size, [mx.bool_], grid=grid, threadgroup=tg)
