# Licensed to the Apache Software Foundation (ASF) under one
# or more contributor license agreements.  See the NOTICE file
# distributed with this work for additional information
# regarding copyright ownership.  The ASF licenses this file
# to you under the Apache License, Version 2.0 (the
# "License"); you may not use this file except in compliance
# with the License.  You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing,
# software distributed under the License is distributed on an
# "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
# KIND, either express or implied.  See the License for the
# specific language governing permissions and limitations
# under the License.

"""Array builders: bulk append, a whole array in one call.

A bulk append reserves the batch once and walks the payload cursors in
loop-carried locals. Fixed-width batches move as one ``memcpy``;
var-width batches are one span copy plus an offset rebase. The bitmap packing
those need is in ``builder_bitmap``.
"""

from __future__ import annotations

from llvmlite import ir
from numba import extending as nbext
from numba import types as nbt
from numba.core import cgutils
from numba.core.base import BaseContext
from numba.core.typing.templates import Signature

import pyarrow as pa

from ._utils import _is_var_width, get_pyarrow_cpp_func, int64_t
from .array import PyArrowArrayType
from .builder_bitmap import (
    _append_bitmap_ll,
    _append_bits_ll,
    _append_constant_bits_ll,
)
from .builder_types import ArrayBuilderType, _offsets_buffer_type
from .poolbuffer import (
    CAPACITY,
    DATA,
    FINISHED,
    POOL,
    SIZE,
    TypedBufferBuilderType,
    _make_room_ll,
    _refresh_ll,
    append_bit_ll,
    get_byte_capacity,
    state_ptr,
)


def _bulk_values(context: BaseContext, builder: ir.IRBuilder,
                 nb_type: nbt.Array,
                 values: ir.Value) -> tuple[ir.Value, ir.Value]:
    """``(length, data pointer)`` of a 1-D Numba array."""
    ary = context.make_helper(builder, nb_type, values)
    return ary.nitems, builder.bitcast(
        ary.data, context.get_value_type(nb_type.dtype).as_pointer())


def _reserve_ll(context: BaseContext, builder: ir.IRBuilder,
                buffer_type: TypedBufferBuilderType, state: ir.Value,
                count: ir.Value) -> ir.Value:
    """Room for *count* more items in the buffer at *state*; returns its size.

    A bulk append grows every buffer it touches before writing to any of
    them, so a failed allocation leaves the builder as it was rather than
    with one buffer longer than the others.
    """
    start = builder.load(cgutils.gep(builder, state, 0, SIZE))
    _make_room_ll(context, builder, buffer_type.arrow_type, state,
                  builder.add(start, count))
    return start


def _bulk_values_ll(context: BaseContext, builder: ir.IRBuilder,
                    typ: ArrayBuilderType, array_builder: ir.Value,
                    length: ir.Value, source: ir.Value) -> None:
    """Copy the values themselves into the data buffer.

    Every type but ``bool`` stores one element per element in Arrow too, so a
    ``memcpy`` is exact. A bool buffer is bit-packed: a ``memcpy`` there would
    write one byte per element into a buffer that holds one bit, which stays
    in bounds and passes validation while producing wrong values.
    """
    data_state = state_ptr(context, builder, typ.buffers[-1][1],
                           array_builder.data_builder)
    if pa.types.is_boolean(typ.arrow_type):
        _append_bits_ll(context, builder, data_state, length,
                        lambda j: builder.load(builder.gep(source, [j])))
        return
    start = _reserve_ll(context, builder, typ.buffers[-1][1], data_state,
                        length)
    destination = builder.load(cgutils.gep(builder, data_state, 0, DATA))
    destination = builder.bitcast(destination, cgutils.int8_t.as_pointer())
    # destination is i8*, so its offset is in bytes, not elements
    width = context.get_abi_sizeof(context.get_value_type(typ.numba_type))
    cgutils.raw_memcpy(
        builder,
        builder.gep(destination, [builder.mul(start, int64_t(width))]),
        builder.bitcast(source, destination.type),
        length, width)
    builder.store(builder.add(start, length),
                  cgutils.gep(builder, data_state, 0, SIZE))


@nbext.lower_builtin('ArrayBuilder.append_many', ArrayBuilderType,
                     nbt.Array)
@nbext.lower_builtin('ArrayBuilder.append_many', ArrayBuilderType,
                     nbt.Array, nbt.Array)
def builder_append_many(context: BaseContext, builder: ir.IRBuilder,
                        sig: Signature, args: tuple[ir.Value, ...]) -> ir.Value:
    """Append a 1-D array; an optional boolean array marks nulls with False.

    Parameters
    ----------
    context : BaseContext
        Numba target context.
    builder : ir.IRBuilder
        LLVM IR builder at the insertion point.
    sig : Signature
        Signature of the lowered call.
    args : tuple[ir.Value, ...]
        LLVM values of the call's arguments.
    """
    typ = sig.args[0]
    array_builder = context.make_helper(builder, typ, value=args[0])
    length, source = _bulk_values(context, builder, sig.args[1], args[1])
    if len(args) == 3:
        mask_length, mask = _bulk_values(context, builder, sig.args[2],
                                         args[2])
        # checked before any write, so a refused batch leaves no trace
        with builder.if_then(builder.icmp_signed('!=', mask_length, length),
                             likely=False):
            context.call_conv.return_user_exc(
                builder, ValueError,
                ("append_many(): the mask and the values differ in length",))
    null_state = state_ptr(context, builder, typ.buffers[0][1],
                           array_builder.null_bitmap_builder)
    data_type = typ.buffers[-1][1]
    _reserve_ll(context, builder, typ.buffers[0][1], null_state, length)
    _reserve_ll(context, builder, data_type,
                state_ptr(context, builder, data_type,
                          array_builder.data_builder), length)
    _bulk_values_ll(context, builder, typ, array_builder, length, source)

    if len(args) == 2:
        _append_constant_bits_ll(context, builder, null_state, length, True)
        return context.get_dummy_value()
    valid = _append_bits_ll(context, builder, null_state, length,
                            lambda j: builder.load(builder.gep(mask, [j])))
    nulls = builder.load(array_builder.null_count_ptr)
    builder.store(builder.add(nulls, builder.sub(length, valid)),
                  array_builder.null_count_ptr)
    return context.get_dummy_value()


@nbext.lower_builtin('ArrayBuilder.append_many_nulls', ArrayBuilderType,
                     nbt.intp)
def builder_append_many_nulls(context: BaseContext, builder: ir.IRBuilder,
                              sig: Signature,
                              args: tuple[ir.Value, ...]) -> ir.Value:
    """Append *count* nulls: the validity bits cleared, the data zeroed.

    Parameters
    ----------
    context : BaseContext
        Numba target context.
    builder : ir.IRBuilder
        LLVM IR builder at the insertion point.
    sig : Signature
        Signature of the lowered call.
    args : tuple[ir.Value, ...]
        LLVM values of the call's arguments.
    """
    typ = sig.args[0]
    count = args[1]
    array_builder = context.make_helper(builder, typ, value=args[0])
    with builder.if_then(builder.icmp_signed('<', count, count.type(0)),
                         likely=False):
        context.call_conv.return_user_exc(
            builder, ValueError,
            ("append_many_nulls(): the count must not be negative",))
    # a finished builder's capacity is -1, so the first reserve raises
    null_state = state_ptr(context, builder, typ.buffers[0][1],
                           array_builder.null_bitmap_builder)
    _, data_buffer_type, _ = typ.buffers[-1]
    data_state = state_ptr(context, builder, data_buffer_type,
                           array_builder.data_builder)
    _reserve_ll(context, builder, typ.buffers[0][1], null_state, count)
    _reserve_ll(context, builder, data_buffer_type, data_state, count)
    _append_constant_bits_ll(context, builder, null_state, count, False)

    # the data buffer needs a placeholder of the element's own width; the
    # slots of a null are undefined, so one memset covers them
    if pa.types.is_boolean(typ.arrow_type):
        # bit-packed, and bool has no byte width to memset by
        _append_constant_bits_ll(context, builder, data_state, count, False)
    else:
        width = int64_t(typ.arrow_type.byte_width)
        data_start = _reserve_ll(context, builder, data_buffer_type,
                                 data_state, count)
        values = builder.load(cgutils.gep(builder, data_state, 0, DATA))
        values = builder.bitcast(values, cgutils.int8_t.as_pointer())
        cgutils.memset(
            builder, builder.gep(values, [builder.mul(data_start, width)]),
            builder.mul(count, width), 0)
        builder.store(builder.add(data_start, count),
                      cgutils.gep(builder, data_state, 0, SIZE))

    nulls = builder.load(array_builder.null_count_ptr)
    builder.store(builder.add(nulls, count), array_builder.null_count_ptr)
    return context.get_dummy_value()


@nbext.overload_method(ArrayBuilderType, 'append_generated', inline="always")
def builder_append_generated(b, count, kernel, args):
    def impl(b, count, kernel, args):
        code, info, in_try = _generate_batch(b, count, kernel, args)
        if code:
            if in_try:
                _raise_generated(code, info)
            else:
                # The terminating IR branch releases caller locals first.
                _raise_generated(code, info)
                raise RuntimeError("unreachable after native exception")
    return impl


@nbext.intrinsic
def _raise_generated(typingctx, code, info):
    def codegen(context, builder, sig, args):
        call_conv = context.call_conv
        excptr = call_conv._get_excinfo_argument(builder.function)
        store = builder.store(builder.bitcast(args[1], excptr.type.pointee),
                              excptr)
        store.set_metadata("numba_exception_output",
                           builder.module.add_metadata([ir.IntType(1)(1)]))
        with builder.if_then(builder.not_(
                call_conv.check_try_status(builder).in_try)):
            builder.ret(args[0])
        return context.get_dummy_value()
    return nbt.none(code, info), codegen


@nbext.intrinsic
def _generate_batch(typingctx, typ, count, kernel_type, kernel_args_type):
    if (not isinstance(typ, ArrayBuilderType) or _is_var_width(typ.arrow_type)
            or not isinstance(count, nbt.Integer)
            or not isinstance(kernel_type, nbt.Dispatcher)
            or not isinstance(kernel_args_type, nbt.BaseTuple)):
        return
    kernel_sig = kernel_type.get_call_type(
        typingctx, (nbt.intp, *kernel_args_type.types), {})
    result = kernel_sig.return_type
    if (not isinstance(result, nbt.BaseTuple) or len(result) != 2
            or not isinstance(result[0], (nbt.Integer, nbt.Float, nbt.Boolean))
            or not isinstance(result[1], nbt.Boolean)):
        return
    signature = nbt.Tuple((nbt.int32, nbt.voidptr, nbt.boolean))(
        typ, nbt.intp, kernel_type, kernel_args_type)

    def codegen(context, builder, sig, args):
        out = context.make_helper(builder, typ, value=args[0])
        length = args[1]
        code_ptr = cgutils.alloca_once_value(builder, cgutils.int32_t(0))
        info_ptr = cgutils.alloca_once_value(
            builder, ir.Constant(cgutils.voidptr_t, None))
        done = builder.append_basic_block("generated.done")

        def stop(code, info):
            builder.store(code, code_ptr)
            builder.store(builder.bitcast(info, cgutils.voidptr_t), info_ptr)
            builder.branch(done)

        def invalid(exc, message):
            call_conv = context.call_conv
            call_conv.set_static_user_exc(builder, exc, (message,))
            excptr = call_conv._get_excinfo_argument(builder.function)
            info = builder.load(excptr)
            builder.store(ir.Constant(excptr.type.pointee, None), excptr)
            stop(cgutils.int32_t(1), info)

        with builder.if_then(builder.icmp_signed('<', length, int64_t(0)),
                             likely=False):
            invalid(ValueError, "append_generated(): negative count")
        null_type = typ.buffers[0][1]
        data_type = typ.buffers[-1][1]
        null_state = state_ptr(context, builder, null_type,
                               out.null_bitmap_builder)
        data_state = state_ptr(context, builder, data_type, out.data_builder)
        start = builder.load(cgutils.gep(builder, data_state, 0, SIZE))
        is_bool = pa.types.is_boolean(typ.arrow_type)
        width = 1 if is_bool else typ.arrow_type.byte_width
        maximum = int64_t(((1 << 63) - 8) // width)
        with builder.if_then(builder.icmp_signed(
                '>', length, builder.sub(maximum, start)), likely=False):
            invalid(ValueError, "append_generated(): batch too large")
        end = builder.add(start, length)
        for buffer_type, state in ((null_type, null_state),
                                   (data_type, data_state)):
            pool = builder.load(cgutils.gep(builder, state, 0, POOL))
            with builder.if_then(cgutils.is_null(builder, pool), likely=False):
                invalid(RuntimeError, FINISHED)
            capacity = builder.load(cgutils.gep(builder, state, 0, CAPACITY))
            with builder.if_then(builder.icmp_signed('<', capacity, end),
                                 likely=False):
                fn = get_pyarrow_cpp_func(builder, 'PyArrow_PoolBufferReserve')
                status = builder.call(fn, [
                    pool, get_byte_capacity(builder, buffer_type.arrow_type, end)])
                with builder.if_then(builder.icmp_signed(
                        '<', status, cgutils.int32_t(0)), likely=False):
                    stop(cgutils.int32_t(-1),
                         ir.Constant(cgutils.voidptr_t, None))
                _refresh_ll(builder, buffer_type.arrow_type, state)
        data = builder.load(cgutils.gep(builder, data_state, 0, DATA))
        if not is_bool:
            data = builder.bitcast(
                data, context.get_data_type(typ.numba_type).as_pointer())
        compiled = kernel_type.dispatcher.overloads[kernel_sig.args]
        context.active_code_library.add_linking_library(compiled.library)
        kernel_args = cgutils.unpack_tuple(builder, args[3], len(kernel_args_type))
        kernel_args = tuple(
            context.cast(builder, value, source, target)
            for value, source, target in zip(
                kernel_args, kernel_args_type.types, kernel_sig.args[1:]))
        # Only the destination is private: callback inputs may alias each
        # other and callbacks may have side effects on those inputs.
        domain = ir.MDValue(builder.module, (), str(len(builder.module.metadata)))
        domain.operands = (domain,)
        scope = ir.MDValue(builder.module, (), str(len(builder.module.metadata)))
        scope.operands = (scope, domain)
        output_scope = ir.MDValue(builder.module, (scope,),
                                  str(len(builder.module.metadata)))

        def compute(j):
            index = context.cast(builder, j, nbt.intp, kernel_sig.args[0])
            status, result = context.call_internal_no_propagate(
                builder, compiled.fndesc, kernel_sig, (index, *kernel_args))
            status.code.set_metadata("noalias", output_scope)
            with builder.if_then(status.is_error, likely=False):
                stop(status.code, status.excinfoptr)
            value, valid = cgutils.unpack_tuple(builder, result, 2)
            value = context.cast(builder, value, kernel_sig.return_type[0],
                                 typ.numba_type)
            return value, valid

        def bit(j):
            value, valid = compute(j)
            position = builder.add(start, j)
            if is_bool:
                append_bit_ll(builder, data, position, value)
            else:
                store = builder.store(value, builder.gep(data, [position]))
                store.set_metadata("alias.scope", output_scope)
            return valid

        def byte(j):
            packed_data = cgutils.int8_t(0)
            packed_valid = cgutils.int8_t(0)
            for k in range(8):
                value, valid = compute(builder.add(j, int64_t(k)))
                packed_data = builder.or_(packed_data, builder.shl(
                    builder.zext(value, cgutils.int8_t), cgutils.int8_t(k)))
                packed_valid = builder.or_(packed_valid, builder.shl(
                    builder.zext(valid, cgutils.int8_t), cgutils.int8_t(k)))
            position = builder.lshr(builder.add(start, j), int64_t(3))
            builder.store(packed_data, builder.gep(data, [position]))
            return packed_valid

        def numeric_byte(j):
            flags = cgutils.alloca_once(builder, ir.ArrayType(cgutils.int8_t, 8))
            with cgutils.for_range(builder, int64_t(8)) as loop:
                valid = builder.zext(bit(builder.add(
                    j, loop.index, flags=('nuw', 'nsw'))), cgutils.int8_t)
                builder.store(valid, builder.gep(flags, [int64_t(0), loop.index]))
                latch = builder.block
            # Vectorize before unrolling, then remove the tiny vector loop.
            loop_id = ir.MDValue(builder.module, (),
                                 str(len(builder.module.metadata)))
            loop_id.operands = (
                loop_id,
                builder.module.add_metadata(["llvm.loop.unroll.disable"]),
                builder.module.add_metadata([
                    "llvm.loop.vectorize.followup_vectorized",
                    builder.module.add_metadata(["llvm.loop.unroll.full"])]))
            latch.terminator.set_metadata("llvm.loop", loop_id)
            # Keep predicates as lanes so LLVM can use native mask extraction.
            lanes = builder.load(builder.bitcast(
                flags, ir.VectorType(cgutils.int8_t, 8).as_pointer()), align=1)
            mask = builder.trunc(lanes, ir.VectorType(ir.IntType(1), 8))
            packed = builder.bitcast(mask, cgutils.int8_t)
            if str(context.target_data).startswith("E"):
                packed = builder.bitreverse(packed)
            return packed

        valid = _append_bits_ll(context, builder, null_state, length,
                                bit, byte if is_bool else numeric_byte)
        builder.store(end, cgutils.gep(builder, data_state, 0, SIZE))
        nulls = builder.load(out.null_count_ptr)
        builder.store(builder.add(nulls, builder.sub(length, valid)),
                      out.null_count_ptr)
        builder.branch(done)
        builder.position_at_end(done)
        return context.make_tuple(
            builder, sig.return_type,
            (builder.load(code_ptr), builder.load(info_ptr),
             context.call_conv.check_try_status(builder).in_try))

    return signature, codegen


@nbext.lower_builtin('ArrayBuilder.append_many', ArrayBuilderType,
                     PyArrowArrayType)
def builder_append_many_var_width(context: BaseContext, builder: ir.IRBuilder,
                                  sig: Signature,
                                  args: tuple[ir.Value, ...]) -> ir.Value:
    """Append a whole string or binary array: a span copy plus an offset rebase.

    A var-width array's data is contiguous and its offsets are monotone, so
    the batch is one ``memcpy`` of the byte span and one linear pass over the
    offsets. That pass is not the append loop in disguise: it reads a buffer
    of fixed width and writes another, with no cursor update on shared state
    per element.

    Parameters
    ----------
    context : BaseContext
        Numba target context.
    builder : ir.IRBuilder
        LLVM IR builder at the insertion point.
    sig : Signature
        Signature of the lowered call.
    args : tuple[ir.Value, ...]
        LLVM values of the call's arguments.
    """
    typ = sig.args[0]
    array_builder = context.make_helper(builder, typ, value=args[0])
    array = cgutils.create_struct_proxy(sig.args[1])(context, builder,
                                                     value=args[1])
    length, src_offset = array.length, array.offset
    src_bitmap, src_offsets, src_chars = [
        builder.load(cgutils.gep(builder, array.buffers, k, inbounds=True))
        for k in range(3)]

    offsets_type = _offsets_buffer_type(typ)
    off_t = context.get_value_type(offsets_type.numba_type)
    offsets_in = builder.bitcast(src_offsets, off_t.as_pointer())
    # a sliced source reads its offsets starting at the array's own offset
    first = builder.sext(
        builder.load(cgutils.gep(builder, offsets_in, src_offset)), int64_t)
    last = builder.sext(builder.load(cgutils.gep(
        builder, offsets_in, builder.add(src_offset, length))), int64_t)
    total_bytes = builder.sub(last, first)

    data_type = typ.buffers[-1][1]
    data_state = state_ptr(context, builder, data_type,
                           array_builder.data_builder)
    offsets_state = state_ptr(context, builder, offsets_type,
                              array_builder.offsets_builder)

    start = _reserve_ll(context, builder, data_type, data_state, total_bytes)
    destination = builder.load(cgutils.gep(builder, data_state, 0, DATA))
    destination = builder.bitcast(destination, cgutils.int8_t.as_pointer())
    # the offsets buffer keeps its Arrow width; reserve for the new entries
    entry_offsets = _reserve_ll(context, builder, offsets_type, offsets_state,
                                length)
    null_state = state_ptr(context, builder, typ.buffers[0][1],
                           array_builder.null_bitmap_builder)
    _reserve_ll(context, builder, typ.buffers[0][1], null_state, length)

    # the batch is contiguous in the source: copy it in one call
    cgutils.raw_memcpy(
        builder, builder.gep(destination, [start]),
        builder.gep(builder.bitcast(src_chars, cgutils.int8_t.as_pointer()),
                    [first]),
        total_bytes, 1)

    # the leading offset is already present, so write one per element
    offsets_out = builder.load(cgutils.gep(builder, offsets_state, 0, DATA))
    offsets_out = builder.bitcast(offsets_out, off_t.as_pointer())
    with cgutils.for_range(builder, length) as loop:
        k = loop.index
        # out[entry + k] = start + (in[k + 1] - first)
        rebased = builder.add(start, builder.sub(builder.sext(builder.load(
            cgutils.gep(builder, offsets_in, builder.add(
                builder.add(src_offset, k), int64_t(1)))), int64_t), first))
        builder.store(builder.trunc(rebased, off_t),
                      builder.gep(offsets_out, [builder.add(entry_offsets, k)]))

    builder.store(builder.add(start, total_bytes),
                  cgutils.gep(builder, data_state, 0, SIZE))
    builder.store(builder.add(entry_offsets, length),
                  cgutils.gep(builder, offsets_state, 0, SIZE))

    with builder.if_then(cgutils.is_not_null(builder, src_bitmap)):
        _append_bitmap_ll(context, builder, null_state, src_bitmap,
                          src_offset, length)
        nulls = builder.load(array_builder.null_count_ptr)
        builder.store(builder.add(nulls, array.null_count),
                      array_builder.null_count_ptr)
    return context.get_dummy_value()
