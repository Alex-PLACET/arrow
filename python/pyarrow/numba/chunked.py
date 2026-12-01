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

"""``ChunkedArray`` support: one column, several ArrowArrays, no copy.

A chunked column keeps every chunk's ``ArrowArray`` in one block allocated per
call, and finds an element's chunk over the chunk starts (see ``_locate``).
The chunk count is not part of the type, so a column compiles once whatever
its chunking. ``Table`` is the same thing with the chunks one level deeper
(under ``column(0)``), so it shares this type with ``from_column=True``.
"""

from __future__ import annotations

import functools
import operator
from collections.abc import Callable
from typing import Any

from llvmlite import ir
from numba import extending as nbext
from numba import types as nbt
from numba.core import cgutils
from numba.core.datamodel.manager import DataModelManager
from numba.core.pythonapi import PythonAPI
from numba.core.typing.context import BaseContext as TypingContext

import pyarrow as pa

from ._capsule import num_buffers, take_chunks_into
from ._utils import int64_t
from .array import (
    _array_type,
    _call_ll,
    _checked_index,
    _release_ll,
    _safe_buffers_ll,
    is_valid,
    ll_array_get,
    ll_array_is_null,
)


class PyArrowChunkedType(nbt.Type):
    """A ``ChunkedArray``: several ArrowArrays read as one column.

    Chunks are never concatenated: ``getitem`` finds the chunk over the chunk
    starts. The count itself is read at call time; the type only records
    whether it exceeds ``_SCAN_LIMIT``, which picks a scan or a binary search,
    so a column compiles at most twice whatever its chunking.

    Parameters
    ----------
    arrow_type : pa.DataType
        Arrow type of the column.
    nullable : bool
        Whether any chunk may hold nulls.
    from_column : bool
        Whether the argument is a Table read as its first column.
    many : bool
        Whether the chunk count calls for a binary search.
    """

    def __init__(self, arrow_type: pa.DataType, nullable: bool,
                 from_column: bool = False, many: bool = False) -> None:
        self.arrow_type = arrow_type
        # a Table: the chunks live under ``column(0)``
        self.from_column = from_column
        # more than ``_SCAN_LIMIT`` chunks: binary search, not a scan
        self.many = many
        self.array_type = _array_type(arrow_type, nullable)
        suffix = ", many" if many else ""
        super().__init__(name=f"PyArrowChunked({arrow_type}{suffix})")

    @property
    def key(self) -> tuple[str, bool, bool]:
        # one nullable flag, not one per chunk: only "any nulls" is emitted
        return (self.name, self.array_type.nullable, self.from_column)


@functools.cache
def _chunked_type(arrow_type: pa.DataType, nullable: bool,
                  from_column: bool = False,
                  many: bool = False) -> PyArrowChunkedType:
    return PyArrowChunkedType(arrow_type, nullable, from_column, many)


# Up to this many chunks _locate scans the starts; above it, a binary search
_SCAN_LIMIT = 8


def _column_type(column: pa.ChunkedArray, from_column: bool) -> nbt.Type:
    """The type a column is read as: one array, or the chunk lookup."""
    nullable = column.null_count != 0
    if column.num_chunks <= 1:
        # nothing to look up: the plain array path handles 0 and 1 chunks
        return _array_type(column.type, nullable)
    return _chunked_type(column.type, nullable, from_column,
                         column.num_chunks > _SCAN_LIMIT)


@nbext.typeof_impl.register(pa.ChunkedArray)
def typeof_chunked(val: pa.ChunkedArray, c: TypingContext) -> nbt.Type:
    return _column_type(val, False)


@nbext.typeof_impl.register(pa.Table)
def typeof_table(val: pa.Table, c: TypingContext) -> nbt.Type:
    if not val.num_columns:
        raise nbt.TypingError("a Table needs at least one column")
    return _column_type(val.column(0), True)


@nbext.register_model(PyArrowChunkedType)
class ChunkedModel(nbext.models.StructModel):
    def __init__(self, dmm: DataModelManager, fe_type: PyArrowChunkedType) -> None:
        super().__init__(dmm, fe_type, [
            ("chunks", nbt.CPointer(fe_type.array_type)),
            ("starts", nbt.CPointer(nbt.int64)),
            ("n_chunks", nbt.int64), ("length", nbt.int64)])


for _field in ("length", "starts", "chunks", "n_chunks"):
    nbext.make_attribute_wrapper(PyArrowChunkedType, _field, _field)


@nbext.unbox(PyArrowChunkedType)
def unbox_chunked(typ: PyArrowChunkedType, obj: ir.Value,
                  c: PythonAPI) -> nbext.NativeValue:
    """Move every chunk's ArrowArray into one block; no concatenation.

    One Python call moves the column's ``ArrowArrayStream`` here; every chunk
    then comes through its ``get_next``, with no Python per chunk. Each chunk
    struct has its own release callback, so the stream is released as soon
    as the chunks are out. The block holds, per chunk, its struct, its start,
    and its buffer pointers (``_safe_buffers_ll``'s copy). It lives for the
    call: the cleanup releases the chunks and frees it, and so does a failed
    unbox, whose cleanup Numba never runs.

    Parameters
    ----------
    typ : PyArrowChunkedType
        Numba type of the argument.
    obj : ir.Value
        The Python object to unbox.
    c : PythonAPI
        Numba's boxing and unboxing helpers.
    """
    builder = c.builder
    voidptr = cgutils.voidptr_t
    is_error_ptr = cgutils.alloca_once_value(builder, cgutils.false_bit)
    length_ptr = cgutils.alloca_once_value(builder, int64_t(0))
    n_ptr = cgutils.alloca_once_value(builder, int64_t(0))
    block_ptr = cgutils.alloca_once_value(builder, ir.Constant(voidptr, None))
    # ArrowArrayStream: get_schema, get_next, get_last_error, release, private
    stream = cgutils.alloca_once(builder, ir.LiteralStructType([voidptr] * 5),
                                 zfill=True)
    builder.store(ir.Constant(stream.type.pointee, None), stream)

    count = _call_ll(c, take_chunks_into, stream, typ.arrow_type, obj)
    with builder.if_else(cgutils.is_null(builder, count)) as (failed, ok):
        with failed:
            builder.store(cgutils.true_bit, is_error_ptr)
        with ok:
            builder.store(builder.sext(c.pyapi.long_as_longlong(count),
                                       int64_t), n_ptr)
    c.pyapi.decref(count)     # Py_DecRef ignores NULL
    n = builder.load(n_ptr)

    struct_t = c.context.get_data_type(typ.array_type)
    ptr_t = c.context.get_value_type(nbt.uint8).as_pointer()
    n_buffers = num_buffers(typ.arrow_type)
    struct_size = c.context.get_abi_sizeof(struct_t)
    per_chunk = struct_size + 8 + 8 * n_buffers

    def areas(block):
        """``(chunks, starts, copies)`` inside *block*.

        Parameters
        ----------
        block : ir.Value
            Start of the chunk table.
        """
        return (builder.bitcast(block, struct_t.as_pointer()),
                builder.bitcast(builder.gep(block, [builder.mul(
                    n, int64_t(struct_size))]), int64_t.as_pointer()),
                builder.bitcast(builder.gep(block, [builder.mul(
                    n, int64_t(struct_size + 8))]), ptr_t.as_pointer()))

    with builder.if_then(builder.not_(builder.load(is_error_ptr))):
        # unchecked: the checked form raises through the native calling
        # convention, which the Python wrapper unboxing runs in does not have
        block = c.context.nrt.allocate_unchecked(
            builder, builder.mul(n, int64_t(per_chunk)))
        builder.store(block, block_ptr)
        with builder.if_else(cgutils.is_null(builder, block)) as (failed, ok):
            with failed:
                c.pyapi.err_set_string("PyExc_MemoryError",
                                       "cannot allocate the chunk table")
                builder.store(cgutils.true_bit, is_error_ptr)
            with ok:
                cgutils.memset(builder, block,
                               builder.mul(n, int64_t(per_chunk)), 0)
                chunks, starts, copies = areas(block)
                get_next = builder.bitcast(
                    builder.load(cgutils.gep(builder, stream, 0, 1)),
                    ir.FunctionType(ir.IntType(32),
                                    [voidptr, voidptr]).as_pointer())
                with cgutils.for_range(builder, n) as loop:
                    k = loop.index
                    slot = builder.gep(chunks, [k])
                    status = builder.call(get_next, [
                        builder.bitcast(stream, voidptr),
                        builder.bitcast(slot, voidptr)])
                    with builder.if_then(builder.icmp_signed(
                            '!=', status, status.type(0)), likely=False):
                        c.pyapi.err_set_string(
                            "PyExc_RuntimeError",
                            "cannot read a chunk of the Arrow column")
                        builder.store(cgutils.true_bit, is_error_ptr)
                    proxy = c.context.make_helper(builder, typ.array_type,
                                                  ref=slot)
                    _safe_buffers_ll(c.context, builder, proxy, n_buffers,
                                     builder.gep(copies, [builder.mul(
                                         k, int64_t(n_buffers))]))
                    # a chunk starts where the previous one ended; field 0 of
                    # the ArrowArray is its length
                    start = builder.load(length_ptr)
                    builder.store(start, builder.gep(starts, [k]))
                    builder.store(builder.add(start, builder.load(
                        cgutils.gep(builder, slot, 0, 0))), length_ptr)

    # the chunks outlive the stream: release it now, whatever happened
    release = builder.load(cgutils.gep(builder, stream, 0, 3))
    with builder.if_then(cgutils.is_not_null(builder, release)):
        builder.call(builder.bitcast(release, ir.FunctionType(
            ir.VoidType(), [voidptr]).as_pointer()),
            [builder.bitcast(stream, voidptr)])

    def release_all():
        block = builder.load(block_ptr)
        with builder.if_then(cgutils.is_not_null(builder, block)):
            chunks = builder.bitcast(block, struct_t.as_pointer())
            with cgutils.for_range(builder, n) as loop:
                # never-filled slots are zeroed: their release is a no-op
                _release_ll(builder, builder.gep(chunks, [loop.index]))
            c.context.nrt.free(builder, block)

    is_error = builder.load(is_error_ptr)
    with builder.if_then(is_error):
        release_all()

    chunks, starts, _ = areas(builder.load(block_ptr))
    model = cgutils.create_struct_proxy(typ)(c.context, builder)
    model.chunks = chunks
    model.starts = starts
    model.n_chunks = n
    model.length = builder.load(length_ptr)
    return nbext.NativeValue(model._getvalue(), cleanup=release_all,
                             is_error=is_error)


@nbext.overload(len)
def chunked_len(arr) -> Callable[[Any], int] | None:
    if not isinstance(arr, PyArrowChunkedType):
        return

    def impl(arr) -> int:
        return arr.length

    return impl


def _locate(arr: Any, i: int) -> tuple[int, int]:
    """``(chunk, offset within it)`` for a column-relative index.

    The last chunk starting at or before *i*: among empty chunks sharing a
    start, that is the one holding the element. Compiled code only.
    """
    raise NotImplementedError("only callable from nopython code")


@nbext.overload(_locate, inline="always")
def _locate_impl(arr, i) -> Callable[[Any, int], tuple[int, int]]:
    if not arr.many:

        def scan(arr, i) -> tuple[int, int]:
            k = 0
            while k < arr.n_chunks - 1 and i >= arr.starts[k + 1]:
                k += 1
            return k, i - arr.starts[k]

        return scan

    def search(arr, i) -> tuple[int, int]:
        k = 0
        n = arr.n_chunks
        while n > 1:
            half = n // 2
            if arr.starts[k + half] <= i:
                k += half
            n -= half
        return k, i - arr.starts[k]

    return search


@nbext.overload(operator.getitem, inline="always")
def chunked_getitem(arr, index) -> Callable[..., Any] | None:
    if not isinstance(arr, PyArrowChunkedType):
        return

    def impl(arr, index) -> Any:
        k, j = _locate(arr, _checked_index(index, arr.length))
        return ll_array_get(arr.chunks[k], j)

    return impl


@nbext.overload(is_valid, inline="always")
def chunked_is_valid(arr, index) -> Callable[[Any, int], bool] | None:
    if not isinstance(arr, PyArrowChunkedType):
        return

    def impl(arr, index) -> bool:
        k, j = _locate(arr, _checked_index(index, arr.length))
        return not ll_array_is_null(arr.chunks[k], j)

    return impl


@nbext.overload_attribute(PyArrowChunkedType, "num_chunks")
def chunked_num_chunks(arr) -> Callable[[Any], int]:
    def get(arr) -> int:
        return arr.n_chunks

    return get


@nbext.overload_method(PyArrowChunkedType, "chunk", inline="always")
def chunked_chunk(arr, k) -> Callable[..., Any] | None:
    if not isinstance(k, nbt.Integer):
        return

    def impl(arr, k) -> Any:
        return arr.chunks[_checked_index(k, arr.n_chunks)]

    return impl
