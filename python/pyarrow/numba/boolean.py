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

"""Boolean reductions over Arrow's packed data and validity bitmaps."""

from __future__ import annotations

from collections.abc import Callable

from llvmlite import ir
from numba import extending as nbext
from numba import types as nbt
from numba.core import cgutils
from numba.core.base import BaseContext
from numba.core.typing.context import BaseContext as TypingContext
from numba.core.typing.templates import Signature

import pyarrow as pa

from ._utils import int64_t
from .array import PyArrowArrayType
from .chunked import PyArrowChunkedType


def _bitmap_reduce_ll(builder: ir.IRBuilder, data: ir.Value,
                      validity: ir.Value | None, offset: ir.Value,
                      length: ir.Value, operation: str,
                      track_valid: bool = False) -> tuple[ir.Value, ir.Value]:
    """Reduce only logical bytes; optionally fuse unknown validity discovery."""
    result = cgutils.alloca_once_value(builder, int64_t(0))
    valid = cgutils.alloca_once_value(builder, int64_t(0))
    done = builder.append_basic_block("boolean.done")

    def horizontal(
        word: ir.Value, combine: Callable[[ir.Value, ir.Value], ir.Value]
    ) -> ir.Value:
        if isinstance(word.type, ir.VectorType):
            lanes = [builder.extract_element(word, ir.IntType(32)(i)) for i in range(4)]
            return combine(combine(lanes[0], lanes[1]), combine(lanes[2], lanes[3]))
        return word

    def nonzero(word: ir.Value) -> ir.Value:
        predicate = builder.icmp_unsigned("!=", word, ir.Constant(word.type, None))
        if isinstance(word.type, ir.VectorType):
            fn = cgutils.get_or_insert_function(
                builder.module,
                ir.FunctionType(ir.IntType(1), [predicate.type]),
                f"llvm.vector.reduce.or.v{word.type.count}i1",
            )
            return builder.call(fn, [predicate])
        return predicate

    def block(byte_index: ir.Value, width: int, mask: ir.Value | None = None) -> None:
        word_type = (
            ir.VectorType(int64_t, width // 64) if width > 64 else ir.IntType(width)
        )

        def load(pointer: ir.Value) -> ir.Value:
            address = builder.gep(pointer, [byte_index])
            return builder.load(
                builder.bitcast(address, word_type.as_pointer()), align=1
            )

        bits = load(validity) if validity is not None else None
        if bits is not None and mask is not None:
            bits = builder.and_(bits, mask)

        def consume() -> None:
            word = load(data)
            if operation == "all":
                word = builder.not_(word)
            if bits is not None:
                word = builder.and_(word, bits)
            elif mask is not None:
                word = builder.and_(word, mask)
            if operation == "sum":
                if width == 256:
                    fn = cgutils.get_or_insert_function(
                        builder.module,
                        ir.FunctionType(word_type, [word_type]),
                        "llvm.ctpop.v4i64",
                    )
                    count = horizontal(builder.call(fn, [word]), builder.add)
                else:
                    count = builder.ctpop(word)
                    if width != 64:
                        count = builder.zext(count, int64_t)
                builder.store(builder.add(builder.load(result), count), result)
            else:
                with builder.if_then(nonzero(word)):
                    builder.store(int64_t(1), result)
                    builder.branch(done)

        if track_valid:
            live = nonzero(bits)
            builder.store(
                builder.or_(builder.load(valid), builder.zext(live, int64_t)), valid
            )
            # An all-null producer may omit data entirely. Never read a block
            # until its validity proves that a data buffer must exist.
            with builder.if_then(live):
                consume()
        else:
            consume()

    byte_start = builder.lshr(offset, int64_t(3))
    shift = builder.and_(offset, int64_t(7))
    head = builder.and_(builder.neg(offset), int64_t(7))
    head = builder.select(builder.icmp_signed("<", length, head), length, head)
    with builder.if_then(builder.icmp_unsigned("!=", head, int64_t(0))):
        mask = builder.sub(
            builder.shl(cgutils.int8_t(1), builder.trunc(head, cgutils.int8_t)),
            cgutils.int8_t(1),
        )
        mask = builder.shl(mask, builder.trunc(shift, cgutils.int8_t))
        block(byte_start, 8, mask)
    byte_start = builder.add(
        byte_start, builder.zext(builder.icmp_unsigned("!=", head, int64_t(0)), int64_t)
    )
    remaining = builder.sub(length, head)
    words = builder.lshr(remaining, int64_t(6))
    if operation != "sum" or track_valid:
        # Four early scalar checks align dense groups on 32-byte boundaries.
        first = builder.select(
            builder.icmp_unsigned("<", words, int64_t(4)), words, int64_t(4)
        )
        with cgutils.for_range(builder, first) as loop:
            block(builder.add(byte_start, builder.shl(loop.index, int64_t(3))), 64)
        group_shift = 2 if operation == "sum" else 4
        groups = builder.lshr(builder.sub(words, first), int64_t(group_shift))
        with cgutils.for_range(builder, groups) as loop:
            index = builder.add(first, builder.shl(loop.index, int64_t(group_shift)))
            block(
                builder.add(byte_start, builder.shl(index, int64_t(3))),
                64 << group_shift,
            )
        first = builder.add(first, builder.shl(groups, int64_t(group_shift)))
    else:
        first = int64_t(0)
    with cgutils.for_range(builder, builder.sub(words, first)) as loop:
        index = builder.add(first, loop.index)
        block(builder.add(byte_start, builder.shl(index, int64_t(3))), 64)
    byte_start = builder.add(byte_start, builder.shl(words, int64_t(3)))
    tail_bytes = builder.lshr(builder.and_(remaining, int64_t(63)), int64_t(3))
    with cgutils.for_range(builder, tail_bytes) as loop:
        block(builder.add(byte_start, loop.index), 8)
    tail = builder.and_(remaining, int64_t(7))
    with builder.if_then(builder.icmp_unsigned("!=", tail, int64_t(0))):
        mask = builder.sub(
            builder.shl(cgutils.int8_t(1), builder.trunc(tail, cgutils.int8_t)),
            cgutils.int8_t(1),
        )
        block(builder.add(byte_start, tail_bytes), 8, mask)
    builder.branch(done)
    builder.position_at_end(done)
    # Non-count callers only need to distinguish empty/all-null from nonempty.
    nonempty = builder.zext(
        builder.icmp_unsigned("!=", builder.load(valid), int64_t(0)), int64_t
    )
    return builder.load(result), nonempty


@nbext.intrinsic
def _packed_reduce(
    typingctx: TypingContext, arr_type: nbt.Type, operation: nbt.Type
) -> tuple[Signature, Callable[..., ir.Value]] | None:
    if (not isinstance(arr_type, PyArrowArrayType)
            or not pa.types.is_boolean(arr_type.arrow_type)
            or not isinstance(operation, nbt.StringLiteral)):
        return
    mode = operation.literal_value
    assert mode in ("sum", "count", "any", "all")
    sig = nbt.UniTuple(nbt.int64, 2)(arr_type, operation)

    def codegen(context: BaseContext, builder: ir.IRBuilder, sig: Signature,
                args: tuple[ir.Value, ...]) -> ir.Value:
        array = context.make_helper(builder, arr_type, value=args[0])
        length, offset = array.length, array.offset
        valid = cgutils.alloca_once_value(builder, length)
        result = cgutils.alloca_once_value(builder, int64_t(0))

        def known_count(bitmap: ir.Value | None, valid_count: ir.Value) -> None:
            builder.store(valid_count, valid)
            if mode == "count":
                return
            with builder.if_then(
                    builder.icmp_unsigned("!=", valid_count, int64_t(0))):
                data = builder.load(builder.gep(array.buffers, [int64_t(1)]))

                def reduce(bits: ir.Value | None) -> None:
                    value, _ = _bitmap_reduce_ll(builder, data, bits, offset,
                                                 length, mode)
                    builder.store(value, result)

                if bitmap is None:
                    reduce(None)
                else:
                    with builder.if_else(builder.icmp_unsigned(
                            "!=", valid_count, length)) as (nullable, dense):
                        with nullable:
                            reduce(bitmap)
                        with dense:
                            reduce(None)

        if arr_type.nullable:
            bitmap = builder.load(builder.gep(array.buffers, [int64_t(0)]))
            with builder.if_else(
                builder.icmp_signed("<", array.null_count, int64_t(0)), likely=False
            ) as (unknown, known):
                with unknown:
                    if mode == "count":
                        count, _ = _bitmap_reduce_ll(
                            builder, bitmap, None, offset, length, "sum"
                        )
                        builder.store(count, valid)
                    else:
                        data = builder.load(builder.gep(array.buffers, [int64_t(1)]))
                        value, nonempty = _bitmap_reduce_ll(
                            builder, data, bitmap, offset, length, mode,
                            track_valid=True)
                        builder.store(value, result)
                        builder.store(nonempty, valid)
                with known:
                    known_count(bitmap, builder.sub(length, array.null_count))
        else:
            known_count(None, length)
        return context.make_tuple(
            builder, sig.return_type, (builder.load(result), builder.load(valid))
        )

    return sig, codegen


def _reduction_method(mode: str) -> Callable[..., Callable[..., object] | None]:
    def typer(arr) -> Callable[..., int | bool | None] | None:
        if not pa.types.is_boolean(arr.arrow_type):
            return
        if mode == "sum":

            def impl(arr) -> int | None:
                total = 0
                valid = 0
                for k in range(arr.num_chunks):
                    value, count = _packed_reduce(arr.chunk(k), "sum")
                    total += value
                    valid += count
                if valid:
                    return total
                return None
        elif mode == "count":

            def impl(arr) -> int:
                total = 0
                for k in range(arr.num_chunks):
                    _, count = _packed_reduce(arr.chunk(k), "count")
                    total += count
                return total
        else:

            def impl(arr) -> bool | None:
                valid = 0
                for k in range(arr.num_chunks):
                    found, count = _packed_reduce(arr.chunk(k), mode)
                    if found:
                        return mode == "any"
                    valid += count
                if valid:
                    return mode == "all"
                return None

        return impl

    return typer


for _type in (PyArrowArrayType, PyArrowChunkedType):
    for _mode in ("sum", "count", "any", "all"):
        nbext.overload_method(_type, _mode, inline="always")(_reduction_method(_mode))
