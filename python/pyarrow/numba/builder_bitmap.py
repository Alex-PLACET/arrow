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

"""Array builders: appending to a bitmap, eight bits to the byte.

A batch is written a bit at a time only for the partial bytes at either end;
every whole byte in between is assembled in a register and stored once.
"""

from __future__ import annotations

from collections.abc import Callable

from llvmlite import ir
from numba.core import cgutils
from numba.core.base import BaseContext

import pyarrow as pa

from ._utils import int64_t
from .poolbuffer import DATA, SIZE, _make_room_ll, append_bit_ll


def _append_bits_ll(context: BaseContext, builder: ir.IRBuilder,
                    state: ir.Value, length: ir.Value,
                    bit: Callable[[ir.Value], ir.Value],
                    byte: Callable[[ir.Value], ir.Value] | None = None
                    ) -> ir.Value:
    """Append *length* bits to the bitmap at *state*; returns how many are set.

    ``bit(j)`` is element *j* of the batch as an ``i1``; ``byte(j)`` is the
    byte holding elements ``j`` to ``j + 7``, by default eight ``bit`` calls
    packed.
    """
    if byte is None:
        def byte(j: ir.Value) -> ir.Value:
            packed = cgutils.int8_t(0)
            for k in range(8):
                value = builder.zext(bit(builder.add(j, int64_t(k))),
                                     cgutils.int8_t)
                packed = builder.or_(packed,
                                     builder.shl(value, cgutils.int8_t(k)))
            return packed

    start = builder.load(cgutils.gep(builder, state, 0, SIZE))
    _make_room_ll(context, builder, pa.bool_(), state,
                  builder.add(start, length))
    data = builder.load(cgutils.gep(builder, state, 0, DATA))
    count = cgutils.alloca_once_value(builder, int64_t(0))

    def one_at_a_time(first: ir.Value, n: ir.Value) -> None:
        with cgutils.for_range(builder, n) as loop:
            j = builder.add(first, loop.index)
            value = bit(j)
            append_bit_ll(builder, data, builder.add(start, j), value)
            builder.store(builder.add(builder.load(count),
                                      builder.zext(value, int64_t)), count)

    # up to the destination's next byte boundary, whole bytes, then the rest
    lead = builder.and_(builder.neg(start), int64_t(7))
    lead = builder.select(builder.icmp_signed('<', length, lead), length, lead)
    one_at_a_time(int64_t(0), lead)
    groups = builder.lshr(builder.sub(length, lead), int64_t(3))
    first_byte = builder.lshr(builder.add(start, lead), int64_t(3))
    with cgutils.for_range(builder, groups) as loop:
        # A full group ends before length: these batch indices cannot wrap.
        first = builder.add(lead, builder.shl(
            loop.index, int64_t(3), flags=('nuw', 'nsw')),
            flags=('nuw', 'nsw'))
        packed = byte(first)
        builder.store(packed,
                      builder.gep(data, [builder.add(first_byte, loop.index)]))
        builder.store(builder.add(builder.load(count), builder.zext(
            builder.ctpop(packed), int64_t)), count)
    tail = builder.add(lead, builder.shl(groups, int64_t(3)))
    one_at_a_time(tail, builder.sub(length, tail))

    builder.store(builder.add(start, length),
                  cgutils.gep(builder, state, 0, SIZE))
    return builder.load(count)


def _append_constant_bits_ll(context: BaseContext, builder: ir.IRBuilder,
                             state: ir.Value, length: ir.Value,
                             value: bool) -> None:
    """Append *length* copies of one bit: all valid, or all null."""
    _append_bits_ll(context, builder, state, length,
                    lambda j: cgutils.true_bit if value else cgutils.false_bit,
                    lambda j: cgutils.int8_t(-1 if value else 0))


def _append_bitmap_ll(context: BaseContext, builder: ir.IRBuilder,
                      state: ir.Value, bitmap: ir.Value, offset: ir.Value,
                      length: ir.Value) -> None:
    """Append *length* bits of *bitmap*, starting at bit *offset*.

    One ``memcpy`` when the destination start, *offset* and *length* all fall
    on byte boundaries.
    """
    src = builder.bitcast(bitmap, cgutils.int8_t.as_pointer())

    def bit(j: ir.Value) -> ir.Value:
        position = builder.add(offset, j)
        byte = builder.load(
            builder.gep(src, [builder.lshr(position, int64_t(3))]))
        shift = builder.trunc(builder.and_(position, int64_t(7)),
                              cgutils.int8_t)
        return builder.trunc(builder.lshr(byte, shift), ir.IntType(1))

    start = builder.load(cgutils.gep(builder, state, 0, SIZE))
    edges = builder.or_(builder.or_(start, offset), length)
    aligned = builder.icmp_unsigned('==', builder.and_(edges, int64_t(7)),
                                    int64_t(0))
    with builder.if_else(aligned) as (then, otherwise):
        with then:
            end = builder.add(start, length)
            _make_room_ll(context, builder, pa.bool_(), state, end)
            data = builder.load(cgutils.gep(builder, state, 0, DATA))
            cgutils.raw_memcpy(
                builder, builder.gep(data, [builder.lshr(start, int64_t(3))]),
                builder.gep(src, [builder.lshr(offset, int64_t(3))]),
                builder.lshr(length, int64_t(3)), 1)
            builder.store(end, cgutils.gep(builder, state, 0, SIZE))
        with otherwise:
            _append_bits_ll(context, builder, state, length, bit)
