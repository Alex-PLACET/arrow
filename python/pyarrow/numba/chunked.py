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

A chunked column borrows every chunk's ``ArrowArray`` into one block allocated
per call (metadata and buffer addresses only: the argument owns the buffers),
and finds an element's chunk over the chunk starts (see ``_locate``). The chunk
count is not part of the type, so a column compiles once whatever its
chunking. ``Table`` is the same thing with the chunks one level deeper (under
``column(0)``), so it shares this type with ``from_column=True``.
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

from ._capsule import num_buffers
from ._utils import get_pyarrow_cpp_func, int64_t
from .array import (
    _array_type,
    _checked_index,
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
def unbox_chunked(
    typ: PyArrowChunkedType, obj: ir.Value, c: PythonAPI
) -> nbext.NativeValue:
    """Borrow every chunk's ArrowArray from the column, in one C call.

    ``PyArrow_BorrowChunks`` unwraps the ``ChunkedArray`` (or the Table's
    first column) and writes one descriptor per chunk into a single block:
    metadata plus buffer addresses, with ``release`` left NULL because the
    argument owns those buffers for the whole call. The cleanup only frees
    the block, once.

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
    chunks_ptr = cgutils.alloca_once(builder, voidptr)
    starts_ptr = cgutils.alloca_once(builder, voidptr)
    n_ptr = cgutils.alloca_once(builder, int64_t)
    length_ptr = cgutils.alloca_once(builder, int64_t)

    ret = builder.call(get_pyarrow_cpp_func(builder, "PyArrow_BorrowChunks"), [
        builder.bitcast(obj, voidptr),
        ir.Constant(cgutils.int32_t, num_buffers(typ.arrow_type)),
        *(builder.bitcast(slot, voidptr)
          for slot in (chunks_ptr, starts_ptr, n_ptr, length_ptr))])
    with builder.if_then(builder.icmp_signed("!=", ret, ret.type(1)), likely=False):
        builder.store(cgutils.true_bit, is_error_ptr)

    def free() -> None:
        block = builder.load(chunks_ptr)
        with builder.if_then(cgutils.is_not_null(builder, block)):
            builder.call(get_pyarrow_cpp_func(
                builder, "PyArrow_FreeBorrowedChunks"), [block])
            # a failed unbox raises after this: Numba may not run the cleanup,
            # and a second run must find nothing to free
            builder.store(ir.Constant(voidptr, None), chunks_ptr)

    with builder.if_then(builder.load(is_error_ptr)):
        free()

    model = cgutils.create_struct_proxy(typ)(c.context, builder)
    model.chunks = builder.bitcast(builder.load(chunks_ptr), c.context.get_data_type(
        typ.array_type).as_pointer())
    model.starts = builder.bitcast(builder.load(starts_ptr), int64_t.as_pointer())
    model.n_chunks = builder.load(n_ptr)
    model.length = builder.load(length_ptr)
    return nbext.NativeValue(model._getvalue(), cleanup=free,
                             is_error=builder.load(is_error_ptr))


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
