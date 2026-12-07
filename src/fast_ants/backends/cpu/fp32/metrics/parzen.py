"""Four-bin SIMD updates for the FP32 Mattes Parzen histogram.

The cubic B-spline formulas follow ITK (NumFOCUS, Apache-2.0). Four adjacent
bins are independent Kahan accumulators, so vector lanes preserve each bin's
scalar operation order. LLVM lowers the portable vectors to the host ISA.
"""

from llvmlite import ir
from numba import types
from numba.core import cgutils
from numba.extending import intrinsic


_FLOAT = ir.FloatType()
_VECTOR = ir.VectorType(_FLOAT, 4)


_VECTOR2 = ir.VectorType(_FLOAT, 2)


def _constant(value):
    return ir.Constant(_VECTOR, [ir.Constant(_FLOAT, value)] * 4)


def _splat(builder, value):
    vector = builder.insert_element(ir.Constant(_VECTOR, ir.Undefined), value,
                                    ir.Constant(ir.IntType(32), 0))
    mask = ir.Constant(ir.VectorType(ir.IntType(32), 4), [0, 0, 0, 0])
    return builder.shuffle_vector(vector, vector, mask)


def _splat2(builder, value):
    vector = builder.insert_element(ir.Constant(_VECTOR2, ir.Undefined), value,
                                    ir.Constant(ir.IntType(32), 0))
    mask = ir.Constant(ir.VectorType(ir.IntType(32), 2), [0, 0])
    return builder.shuffle_vector(vector, vector, mask)


def _function(builder, name, arguments):
    function = builder.module.globals.get(name)
    if function is None:
        function = ir.Function(builder.module, ir.FunctionType(_VECTOR, arguments), name=name)
    return function


def _load(builder, data, offset):
    pointer = builder.bitcast(builder.gep(data, [offset]), _VECTOR.as_pointer())
    return builder.load(pointer, align=4)


def _store(builder, data, offset, value):
    pointer = builder.bitcast(builder.gep(data, [offset]), _VECTOR.as_pointer())
    builder.store(value, pointer, align=4)


def _load2(builder, data, offset):
    pointer = builder.bitcast(builder.gep(data, [offset]), _VECTOR2.as_pointer())
    return builder.load(pointer, align=4)


def _store2(builder, data, offset, value):
    pointer = builder.bitcast(builder.gep(data, [offset]), _VECTOR2.as_pointer())
    builder.store(value, pointer, align=4)


def _add(builder, total, correction, value):
    adjusted = builder.fsub(value, correction)
    updated = builder.fadd(total, adjusted)
    return updated, builder.fsub(builder.fsub(updated, total), adjusted)


@intrinsic
def parzen_add4(typingctx, joint, correction, fixed_bin, moving_bin, fraction):
    """Accumulate four weights and return their four scalar-order derivatives."""
    if (not isinstance(joint, types.Array) or joint.dtype != types.float32
            or joint.ndim != 2 or joint.layout != 'C'
            or correction != joint or fraction != types.float32):
        raise TypeError('Parzen SIMD needs contiguous FP32 histogram buffers')
    result_type = types.UniTuple(types.float32, 4)

    def codegen(context, builder, signature, arguments):
        histogram = context.make_array(signature.args[0])(context, builder, arguments[0])
        compensation = context.make_array(signature.args[1])(context, builder, arguments[1])
        bins = cgutils.unpack_tuple(builder, histogram.shape, 2)[1]
        fi = context.cast(builder, arguments[2], signature.args[2], types.intp)
        mi = context.cast(builder, arguments[3], signature.args[3], types.intp)
        start = builder.sub(builder.add(builder.mul(fi, bins), mi), ir.Constant(bins.type, 1))
        offsets = ir.Constant(_VECTOR, [ir.Constant(_FLOAT, x) for x in (-1., 0., 1., 2.)])
        argument = builder.fsub(offsets, _splat(builder, arguments[4]))
        absolute = builder.call(_function(builder, 'llvm.fabs.v4f32', [_VECTOR]), [argument])
        fma = _function(builder, 'llvm.fma.v4f32', [_VECTOR] * 3)
        inner = builder.call(fma, [_constant(3.), absolute, _constant(-6.)])
        inner = builder.call(fma, [builder.fmul(absolute, absolute), inner, _constant(4.)])
        tail = builder.fsub(_constant(2.), absolute)
        outer = builder.fmul(builder.fmul(tail, tail), tail)
        below_one = builder.fcmp_ordered('<', absolute, _constant(1.))
        below_two = builder.fcmp_ordered('<', absolute, _constant(2.))
        numerator = builder.select(below_one, inner,
                                   builder.select(below_two, outer, _constant(0.)))
        weights = builder.fdiv(numerator, _constant(6.))
        total, remaining = _add(builder, _load(builder, histogram.data, start),
                                _load(builder, compensation.data, start), weights)
        _store(builder, histogram.data, start, total)
        _store(builder, compensation.data, start, remaining)

        # Unused derivative arithmetic is eliminated from value-only calls.
        sign = builder.select(builder.fcmp_ordered('>=', argument, _constant(0.)),
                              _constant(1.), _constant(-1.))
        inner_d = builder.fmul(builder.fmul(sign, absolute),
            builder.call(fma, [_constant(1.5), absolute, _constant(-2.)]))
        outer_d = builder.fmul(builder.fmul(builder.fmul(_constant(-.5), sign), tail), tail)
        gradient = builder.select(below_one, inner_d,
                                  builder.select(below_two, outer_d, _constant(0.)))
        values = [builder.extract_element(gradient, ir.Constant(ir.IntType(32), i))
                  for i in range(4)]
        return context.make_tuple(builder, result_type, values)

    return result_type(joint, correction, fixed_bin, moving_bin, fraction), codegen


@intrinsic
def derivative_add4(typingctx, derivative, correction, intensity, fixed_bin, moving_bin, channel, weight):
    """Update four contiguous parameter channels without reordering a sum."""
    if (not isinstance(derivative, types.Array) or derivative.dtype != types.float32
            or derivative.ndim != 3 or derivative.layout != 'C'
            or correction != derivative or not isinstance(intensity, types.Array)
            or intensity.dtype != types.float32 or intensity.ndim != 1
            or intensity.layout != 'C' or weight != types.float32):
        raise TypeError('Derivative SIMD needs contiguous FP32 buffers')

    def codegen(context, builder, signature, arguments):
        target = context.make_array(signature.args[0])(context, builder, arguments[0])
        compensation = context.make_array(signature.args[1])(context, builder, arguments[1])
        values = context.make_array(signature.args[2])(context, builder, arguments[2])
        _, bins, parameters = cgutils.unpack_tuple(builder, target.shape, 3)
        fi, mi, first = [context.cast(builder, arguments[i], signature.args[i], types.intp)
                         for i in (3, 4, 5)]
        offset = builder.add(builder.mul(builder.add(builder.mul(fi, bins), mi), parameters), first)
        terms = builder.fmul(_load(builder, values.data, first), _splat(builder, arguments[6]))
        total, remaining = _add(builder, _load(builder, target.data, offset),
                                _load(builder, compensation.data, offset), terms)
        _store(builder, target.data, offset, total)
        _store(builder, compensation.data, offset, remaining)
        return context.get_dummy_value()

    return types.void(derivative, correction, intensity, fixed_bin, moving_bin, channel, weight), codegen


@intrinsic
def parzen_value_add4(typingctx, joint, correction, fixed_bin, moving_bin, fraction):
    """Value-only four-bin SIMD update without computing derivative weights."""
    if (not isinstance(joint, types.Array) or joint.dtype != types.float32
            or joint.ndim != 2 or joint.layout != 'C'
            or correction != joint or fraction != types.float32):
        raise TypeError('Parzen SIMD needs contiguous FP32 histogram buffers')

    def codegen(context, builder, signature, arguments):
        histogram = context.make_array(signature.args[0])(context, builder, arguments[0])
        compensation = context.make_array(signature.args[1])(context, builder, arguments[1])
        bins = cgutils.unpack_tuple(builder, histogram.shape, 2)[1]
        fi = context.cast(builder, arguments[2], signature.args[2], types.intp)
        mi = context.cast(builder, arguments[3], signature.args[3], types.intp)
        start = builder.sub(builder.add(builder.mul(fi, bins), mi), ir.Constant(bins.type, 1))
        offsets = ir.Constant(_VECTOR, [ir.Constant(_FLOAT, x) for x in (-1., 0., 1., 2.)])
        argument = builder.fsub(offsets, _splat(builder, arguments[4]))
        absolute = builder.call(_function(builder, 'llvm.fabs.v4f32', [_VECTOR]), [argument])
        fma = _function(builder, 'llvm.fma.v4f32', [_VECTOR] * 3)
        inner = builder.call(fma, [_constant(3.), absolute, _constant(-6.)])
        inner = builder.call(fma, [builder.fmul(absolute, absolute), inner, _constant(4.)])
        tail = builder.fsub(_constant(2.), absolute)
        outer = builder.fmul(builder.fmul(tail, tail), tail)
        below_one = builder.fcmp_ordered('<', absolute, _constant(1.))
        below_two = builder.fcmp_ordered('<', absolute, _constant(2.))
        numerator = builder.select(below_one, inner,
                                   builder.select(below_two, outer, _constant(0.)))
        weights = builder.fdiv(numerator, _constant(6.))
        total, remaining = _add(builder, _load(builder, histogram.data, start),
                                _load(builder, compensation.data, start), weights)
        _store(builder, histogram.data, start, total)
        _store(builder, compensation.data, start, remaining)
        return context.get_dummy_value()

    return types.void(joint, correction, fixed_bin, moving_bin, fraction), codegen


@intrinsic
def derivative_add_slots4_p12(typingctx, derivative, correction, intensity, fixed_bin, moving_bin,
                              w0, w1, w2, w3):
    """Accumulate all 4 Parzen bins for 12 Affine channels in one pass."""
    if (not isinstance(derivative, types.Array) or derivative.dtype != types.float32
            or derivative.ndim != 3 or derivative.layout != 'C'
            or correction != derivative or not isinstance(intensity, types.Array)
            or intensity.dtype != types.float32 or intensity.ndim != 1
            or intensity.layout != 'C'
            or any(w != types.float32 for w in (w0, w1, w2, w3))):
        raise TypeError('Derivative P12 SIMD needs contiguous FP32 buffers')

    def codegen(context, builder, signature, arguments):
        target = context.make_array(signature.args[0])(context, builder, arguments[0])
        compensation = context.make_array(signature.args[1])(context, builder, arguments[1])
        values = context.make_array(signature.args[2])(context, builder, arguments[2])
        _, bins, parameters = cgutils.unpack_tuple(builder, target.shape, 3)
        fi = context.cast(builder, arguments[3], signature.args[3], types.intp)
        mi = context.cast(builder, arguments[4], signature.args[4], types.intp)
        zero_idx = ir.Constant(fi.type, 0)
        c4 = ir.Constant(fi.type, 4)
        c8 = ir.Constant(fi.type, 8)
        iv0 = _load(builder, values.data, zero_idx)
        iv1 = _load(builder, values.data, c4)
        iv2 = _load(builder, values.data, c8)
        row_off = builder.mul(builder.sub(builder.add(builder.mul(fi, bins), mi), ir.Constant(fi.type, 1)), parameters)
        for slot in range(4):
            ws = _splat(builder, arguments[5 + slot])
            for c_off, iv in ((zero_idx, iv0), (c4, iv1), (c8, iv2)):
                off = builder.add(row_off, c_off)
                terms = builder.fmul(iv, ws)
                total, remaining = _add(builder, _load(builder, target.data, off),
                                        _load(builder, compensation.data, off), terms)
                _store(builder, target.data, off, total)
                _store(builder, compensation.data, off, remaining)
            if slot < 3:
                row_off = builder.add(row_off, parameters)
        return context.get_dummy_value()

    return types.void(derivative, correction, intensity, fixed_bin, moving_bin, w0, w1, w2, w3), codegen


@intrinsic
def derivative_add_slots4_p6(typingctx, derivative, correction, intensity, fixed_bin, moving_bin,
                             w0, w1, w2, w3):
    """Accumulate all 4 Parzen bins for 6 Rigid channels in one pass."""
    if (not isinstance(derivative, types.Array) or derivative.dtype != types.float32
            or derivative.ndim != 3 or derivative.layout != 'C'
            or correction != derivative or not isinstance(intensity, types.Array)
            or intensity.dtype != types.float32 or intensity.ndim != 1
            or intensity.layout != 'C'
            or any(w != types.float32 for w in (w0, w1, w2, w3))):
        raise TypeError('Derivative P6 SIMD needs contiguous FP32 buffers')

    def codegen(context, builder, signature, arguments):
        target = context.make_array(signature.args[0])(context, builder, arguments[0])
        compensation = context.make_array(signature.args[1])(context, builder, arguments[1])
        values = context.make_array(signature.args[2])(context, builder, arguments[2])
        _, bins, parameters = cgutils.unpack_tuple(builder, target.shape, 3)
        fi = context.cast(builder, arguments[3], signature.args[3], types.intp)
        mi = context.cast(builder, arguments[4], signature.args[4], types.intp)
        zero_idx = ir.Constant(fi.type, 0)
        c4 = ir.Constant(fi.type, 4)
        iv0 = _load(builder, values.data, zero_idx)
        iv1 = _load2(builder, values.data, c4)
        row_off = builder.mul(builder.sub(builder.add(builder.mul(fi, bins), mi), ir.Constant(fi.type, 1)), parameters)
        for slot in range(4):
            w = arguments[5 + slot]
            ws4 = _splat(builder, w)
            ws2 = _splat2(builder, w)
            t0 = builder.fmul(iv0, ws4)
            tot0, rem0 = _add(builder, _load(builder, target.data, row_off),
                              _load(builder, compensation.data, row_off), t0)
            _store(builder, target.data, row_off, tot0)
            _store(builder, compensation.data, row_off, rem0)
            off4 = builder.add(row_off, c4)
            t1 = builder.fmul(iv1, ws2)
            tot1, rem1 = _add(builder, _load2(builder, target.data, off4),
                              _load2(builder, compensation.data, off4), t1)
            _store2(builder, target.data, off4, tot1)
            _store2(builder, compensation.data, off4, rem1)
            if slot < 3:
                row_off = builder.add(row_off, parameters)
        return context.get_dummy_value()

    return types.void(derivative, correction, intensity, fixed_bin, moving_bin, w0, w1, w2, w3), codegen
