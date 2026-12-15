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

"""Reading Arrow array elements in compiled code.

Indexing and ``is_valid``.
"""

from __future__ import annotations

import operator
from collections.abc import Callable

from llvmlite import ir
from numba import extending as nbext
from numba import types as nbt
from numba.core import cgutils
from numba.core.base import BaseContext
from numba.core.typing.context import BaseContext as TypingContext
from numba.core.typing.templates import Signature

import pyarrow as pa

from .array import PyArrowArrayType


@nbext.intrinsic
def ll_array_is_null(
    typingctx: TypingContext, arr_type: nbt.Type, index_type: nbt.Type
) -> tuple[Signature, Callable[..., ir.Value]] | None:
    if not isinstance(arr_type, PyArrowArrayType):
        return None
    arr_type.numba_type  # unsupported element types raise TypeError at typing

    def codegen(context, builder, signature, args):
        array = context.make_helper(builder, arr_type, value=args[0])
        return _array_is_null_ll(builder, arr_type, array, args[1])

    return nbt.bool_(arr_type, nbt.int64), codegen


def _bit_ll(builder: ir.IRBuilder, buffer: ir.Value, bit_index: ir.Value,
            guard: ir.Value | None = None, wide: bool = False) -> ir.Value:
    """True when bit *bit_index* of *buffer* is set.

    Never loads past the end of a producer's unpadded buffer. *wide* reads the
    8-byte-aligned 64-bit word holding the bit, which lets LLVM vectorize a
    numeric loop with gathers; an aligned word cannot cross into the next
    page, and its bytes past the bitmap are never tested. Otherwise it reads
    the one byte holding the bit: a bool loop runs faster scalar than with the
    masked gathers LLVM would pick for it.
    *guard* selects the first word or byte when false: it keeps the load
    inside the single zero word a missing bitmap was replaced with (itself
    8-byte aligned).
    """
    word_t = ir.IntType(64) if wide else cgutils.int8_t
    shift = word_t.width.bit_length() - 1    # 6 for u64, 3 for i8
    position = bit_index
    words = buffer
    if wide:
        misalign = builder.and_(builder.ptrtoint(buffer, bit_index.type),
                                bit_index.type(7))
        words = builder.gep(buffer, [builder.neg(misalign)])
        position = builder.add(bit_index, builder.shl(misalign, bit_index.type(3)))
    word_index = builder.lshr(position, position.type(shift))
    if guard is not None:
        word_index = builder.select(guard, word_index, word_index.type(0))
    word = builder.load(cgutils.gep(
        builder, builder.bitcast(words, word_t.as_pointer()), word_index))
    within = builder.and_(position, position.type(word_t.width - 1))
    if word_t.width < within.type.width:
        within = builder.trunc(within, word_t)
    mask = builder.shl(word_t(1), within)
    return builder.icmp_unsigned("!=", builder.and_(word, mask), word_t(0))


def _array_is_null_ll(builder, arr_type, array, index):
    """True when element *index* is null; straight-line, no branch.

    The validity pointer is never null here (unbox substitutes a zero word for
    the slot a dense array leaves empty), so the bit load is unconditional and
    the ``null_count`` gate is a plain ``and``. *array* is the
    struct proxy.
    """
    if not arr_type.nullable:
        # no nulls: no load, no test, no branch
        return cgutils.false_bit

    has_nulls = builder.icmp_unsigned("!=", array.null_count,
                                      array.null_count.type(0))
    bitmap = builder.load(cgutils.gep(builder, array.buffers, 0, inbounds=True))

    bit_index = builder.add(array.offset, index)
    wide = isinstance(arr_type.numba_type, nbt.Number)
    valid = _bit_ll(builder, bitmap, bit_index, guard=has_nulls, wide=wide)
    return builder.and_(has_nulls, builder.xor(valid, cgutils.true_bit))


def _load_value_ll(context: BaseContext, builder: ir.IRBuilder,
                   arr_type: PyArrowArrayType, array: type,
                   i: ir.Value) -> ir.Value:
    """The value at element *i* (offset already applied), read unconditionally."""
    data_buffer = builder.load(cgutils.gep(builder, array.buffers, 1, inbounds=True))
    numba_type = arr_type.numba_type

    if arr_type.arrow_type == pa.bool_():
        # bit-packed values: one bit per element, no byte per value
        return _bit_ll(builder, data_buffer, i)

    data_buffer = builder.bitcast(
        data_buffer, context.get_data_type(numba_type).as_pointer())
    return builder.load(cgutils.gep(builder, data_buffer, i))


@nbext.intrinsic
def ll_array_get(typingctx: TypingContext, arr_type: nbt.Type,
                 index_type: nbt.Type
                 ) -> tuple[Signature, Callable[..., ir.Value]] | None:
    """Element *index*, as an ``Optional`` value.

    A fixed-width data buffer has a slot per element whether or not that
    element is null, so the load can sit outside the null test.

    Parameters
    ----------
    typingctx : TypingContext
        Numba typing context.
    arr_type : nbt.Type
        Numba type of the array.
    index_type : nbt.Type
        Numba type of the index.
    """
    if not isinstance(arr_type, PyArrowArrayType):
        return None
    result_type = nbt.Optional(arr_type.numba_type)
    sig = result_type(arr_type, nbt.int64)

    def codegen(context, builder, signature, args):
        arr_val, index = args
        array = context.make_helper(builder, arr_type, value=arr_val)
        i = builder.add(array.offset, index)
        is_null = _array_is_null_ll(builder, arr_type, array, index)

        out = context.make_helper(builder, signature.return_type)
        out.valid = builder.xor(is_null, cgutils.true_bit)
        out.data = _load_value_ll(context, builder, arr_type, array, i)
        return out._getvalue()

    return sig, codegen


def _checked_index(index: int, length: int) -> int:
    """*index*, normalised and range-checked. Implemented in compiled code."""
    raise NotImplementedError("only callable from nopython code")


@nbext.overload(_checked_index, inline="always")
def _checked_index_impl(index, length):
    if not isinstance(index, nbt.Integer):
        raise nbt.TypingError("array indices must be integers")
    if not isinstance(length, nbt.Integer):
        return

    def impl(index, length):
        i = index if index >= 0 else index + length
        if i < 0 or i >= length:
            raise IndexError("Arrow array index out of range")
        return i

    return impl


@nbext.overload(operator.getitem, inline="always")
def array_getitem(arr, index):
    if not isinstance(arr, PyArrowArrayType):
        return

    def impl(arr, index):
        return ll_array_get(arr, _checked_index(index, arr.length))

    return impl


def is_valid(arr: object, index: int) -> bool:
    """True when element *index* is not null. Implemented in compiled code.

    Parameters
    ----------
    arr : object
        Arrow array.
    index : int
        Element index.
    """
    raise NotImplementedError("only callable from nopython code")


@nbext.overload(is_valid, inline="always")
def is_valid_impl(arr, index):
    if not isinstance(arr, PyArrowArrayType):
        return

    def impl(arr, index):
        return not ll_array_is_null(arr, _checked_index(index, arr.length))

    return impl
