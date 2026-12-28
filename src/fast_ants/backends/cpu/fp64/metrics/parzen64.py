"""Portable v2f64 SIMD updates for the FP64 Mattes Parzen histogram."""

from llvmlite import ir
from numba import types
from numba.core import cgutils
from numba.extending import intrinsic


_DOUBLE = ir.DoubleType()
_VECTOR2 = ir.VectorType(_DOUBLE, 2)


def _splat2(builder, value):
    vec = builder.insert_element(
        ir.Constant(_VECTOR2, ir.Undefined), value, ir.Constant(ir.IntType(32), 0)
    )
    mask = ir.Constant(ir.VectorType(ir.IntType(32), 2), [0, 0])
    return builder.shuffle_vector(vec, vec, mask)


def _pack2(builder, v0, v1):
    vec = builder.insert_element(
        ir.Constant(_VECTOR2, ir.Undefined), v0, ir.Constant(ir.IntType(32), 0)
    )
    return builder.insert_element(vec, v1, ir.Constant(ir.IntType(32), 1))


def _function(builder, name, arguments):
    fn = builder.module.globals.get(name)
    if fn is None:
        fn = ir.Function(builder.module, ir.FunctionType(_VECTOR2, arguments), name=name)
    return fn


def _load2(builder, data, offset):
    ptr = builder.bitcast(builder.gep(data, [offset]), _VECTOR2.as_pointer())
    return builder.load(ptr, align=8)


def _store2(builder, data, offset, value):
    ptr = builder.bitcast(builder.gep(data, [offset]), _VECTOR2.as_pointer())
    builder.store(value, ptr, align=8)


@intrinsic
def parzen_value_add4_f64(typingctx, joint, fixed_bin, moving_bin, w0, w1, w2, w3):
    """Accumulate four FP64 Parzen weights using two v2f64 vector updates."""
    if (not isinstance(joint, types.Array) or joint.dtype != types.float64
            or joint.ndim != 2 or joint.layout != 'C'
            or any(w != types.float64 for w in (w0, w1, w2, w3))):
        raise TypeError('FP64 Parzen SIMD needs contiguous float64 joint buffer and weights')

    def codegen(context, builder, signature, arguments):
        histogram = context.make_array(signature.args[0])(context, builder, arguments[0])
        bins = cgutils.unpack_tuple(builder, histogram.shape, 2)[1]
        fi = context.cast(builder, arguments[1], signature.args[1], types.intp)
        mi = context.cast(builder, arguments[2], signature.args[2], types.intp)
        start = builder.sub(builder.add(builder.mul(fi, bins), mi), ir.Constant(bins.type, 1))
        start2 = builder.add(start, ir.Constant(bins.type, 2))
        v01 = _pack2(builder, arguments[3], arguments[4])
        v23 = _pack2(builder, arguments[5], arguments[6])
        _store2(builder, histogram.data, start, builder.fadd(_load2(builder, histogram.data, start), v01))
        _store2(builder, histogram.data, start2, builder.fadd(_load2(builder, histogram.data, start2), v23))
        return context.get_dummy_value()

    return types.void(joint, fixed_bin, moving_bin, w0, w1, w2, w3), codegen


@intrinsic
def derivative_add_slots4_p12_f64(typingctx, derivative, pgrad, fixed_bin, moving_bin,
                                  dw0, dw1, dw2, dw3):
    """Accumulate 4 Parzen slots x 12 Affine FP64 derivative channels via v2f64 FMA."""
    if (not isinstance(derivative, types.Array) or derivative.dtype != types.float64
            or derivative.ndim != 3 or derivative.layout not in ('C', 'A')
            or not isinstance(pgrad, types.Array) or pgrad.dtype != types.float64
            or pgrad.ndim != 1 or pgrad.layout != 'C'
            or any(w != types.float64 for w in (dw0, dw1, dw2, dw3))):
        raise TypeError('FP64 derivative P12 SIMD needs row-contiguous float64 buffers')

    def codegen(context, builder, signature, arguments):
        target = context.make_array(signature.args[0])(context, builder, arguments[0])
        values = context.make_array(signature.args[1])(context, builder, arguments[1])
        stride0, stride1, _ = cgutils.unpack_tuple(builder, target.strides, 3)
        fi = context.cast(builder, arguments[2], signature.args[2], types.intp)
        mi = context.cast(builder, arguments[3], signature.args[3], types.intp)
        c8_bytes = ir.Constant(stride0.type, 8)
        s0 = builder.sdiv(stride0, c8_bytes)
        s1 = builder.sdiv(stride1, c8_bytes)
        offs = [ir.Constant(fi.type, i) for i in (0, 2, 4, 6, 8, 10)]
        ivs = [_load2(builder, values.data, o) for o in offs]
        fma2 = _function(builder, 'llvm.fma.v2f64', [_VECTOR2] * 3)
        row_off = builder.add(
            builder.mul(fi, s0),
            builder.mul(builder.sub(mi, ir.Constant(fi.type, 1)), s1),
        )
        for slot in range(4):
            ws = _splat2(builder, arguments[4 + slot])
            for c_off, iv in zip(offs, ivs):
                off = builder.add(row_off, c_off)
                cur = _load2(builder, target.data, off)
                _store2(builder, target.data, off, builder.call(fma2, [iv, ws, cur]))
            if slot < 3:
                row_off = builder.add(row_off, s1)
        return context.get_dummy_value()

    return types.void(derivative, pgrad, fixed_bin, moving_bin, dw0, dw1, dw2, dw3), codegen


@intrinsic
def derivative_add_slots4_p6_f64(typingctx, derivative, pgrad, fixed_bin, moving_bin,
                                 dw0, dw1, dw2, dw3):
    """Accumulate 4 Parzen slots x 6 Rigid FP64 derivative channels via v2f64 FMA."""
    if (not isinstance(derivative, types.Array) or derivative.dtype != types.float64
            or derivative.ndim != 3 or derivative.layout not in ('C', 'A')
            or not isinstance(pgrad, types.Array) or pgrad.dtype != types.float64
            or pgrad.ndim != 1 or pgrad.layout != 'C'
            or any(w != types.float64 for w in (dw0, dw1, dw2, dw3))):
        raise TypeError('FP64 derivative P6 SIMD needs row-contiguous float64 buffers')

    def codegen(context, builder, signature, arguments):
        target = context.make_array(signature.args[0])(context, builder, arguments[0])
        values = context.make_array(signature.args[1])(context, builder, arguments[1])
        stride0, stride1, _ = cgutils.unpack_tuple(builder, target.strides, 3)
        fi = context.cast(builder, arguments[2], signature.args[2], types.intp)
        mi = context.cast(builder, arguments[3], signature.args[3], types.intp)
        c8_bytes = ir.Constant(stride0.type, 8)
        s0 = builder.sdiv(stride0, c8_bytes)
        s1 = builder.sdiv(stride1, c8_bytes)
        offs = [ir.Constant(fi.type, i) for i in (0, 2, 4)]
        ivs = [_load2(builder, values.data, o) for o in offs]
        fma2 = _function(builder, 'llvm.fma.v2f64', [_VECTOR2] * 3)
        row_off = builder.add(
            builder.mul(fi, s0),
            builder.mul(builder.sub(mi, ir.Constant(fi.type, 1)), s1),
        )
        for slot in range(4):
            ws = _splat2(builder, arguments[4 + slot])
            for c_off, iv in zip(offs, ivs):
                off = builder.add(row_off, c_off)
                cur = _load2(builder, target.data, off)
                _store2(builder, target.data, off, builder.call(fma2, [iv, ws, cur]))
            if slot < 3:
                row_off = builder.add(row_off, s1)
        return context.get_dummy_value()

    return types.void(derivative, pgrad, fixed_bin, moving_bin, dw0, dw1, dw2, dw3), codegen
