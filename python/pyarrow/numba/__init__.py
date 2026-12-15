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

"""Run Numba compiled code on Arrow arrays, and build Arrow arrays in it.

Reading is zero-copy: the producer's buffers are passed to the compiled code,
never copied. Building appends into pool-backed buffers and hands them to
Arrow on ``finish()``. The null test is emitted only for arrays that have
nulls.

>>> import numba as nb
>>> import pyarrow as pa
>>> @nb.njit
... def sum_and_nulls(a):
...     total = 0
...     nulls = 0
...     for i in range(len(a)):
...         if a[i] is None:
...             nulls += 1
...         else:
...             total += a[i]
...     return total, nulls
>>> sum_and_nulls(pa.array([2, 3, None] * 50))
(250, 50)

Element types
-------------
=====================  =================================================
Arrow type             ``a[i]`` in ``@njit``
=====================  =================================================
int8 .. int64          ``Optional[int]``
uint8 .. uint64        ``Optional[int]``
float32, float64       ``Optional[float]``
date32/64, time32/64   storage integer (days, ms, s, us)
timestamp, duration    storage integer
string, binary,        ``StringView``: ``string_len(v)``, ``v.valid``,
fixed_size_binary      boxes to bytes
decimal128             ``(high, low)``: the unscaled value, exact
bool                   ``Optional[bool]``, read from the bit-packed buffer
=====================  =================================================

Any other type (nested, dictionary, decimal256, …) can be passed: ``len(a)``,
``a.null_count``, ``a.offset`` and ``a.type`` work, while ``a[i]`` and
``is_valid`` raise ``TypeError`` at compile time.

Types and scalars
-----------------
A ``pa.DataType`` argument and ``a.type`` are compile-time constants: ``==``
and ``!=`` fold, and returning one gives back the same data type.

A ``pa.Scalar`` argument arrives as its value, or ``None`` when null, typed
like ``a[i]`` for the same type. Returning it gives a Python value. String and
binary scalars are not supported.

>>> @nb.njit
... def describe(a, t, s):
...     return len(a), a.null_count, a.type == t, s
>>> describe(pa.array([[1], None]), pa.list_(pa.int64()), pa.scalar(3))
(2, 1, True, 3)

Boolean reductions
------------------
Inside ``@njit``, boolean arrays and chunked columns provide ``sum()``,
``count()``, ``any()`` and ``all()``. They reduce packed bitmap words rather
than reading individual elements; chunks are not concatenated. Slices and
validity bitmaps are respected, and ``any``/``all`` stop when decided.

These methods skip nulls, matching Arrow's default reductions. ``sum``
counts true values, ``count`` counts non-null values. With no non-null
values, ``sum``, ``any`` and ``all`` return ``None``; ``count`` returns zero.
Only the no-argument forms are supported::

    >>> @nb.njit
    ... def boolean_stats(a):
    ...     return a.sum(), a.count(), a.any(), a.all()
    >>> boolean_stats(pa.array([True, None, False]))
    (1, 2, True, False)

Producers
---------
pyarrow arrays are accepted as they are. A ``ChunkedArray`` keeps its chunks,
so nothing is concatenated. ``len(c)`` and ``c[i]`` work on the whole column,
and ``c.chunk(k)`` returns chunk *k* as a plain array::

    >>> @nb.njit
    ... def column_total(c):
    ...     acc = 0
    ...     for k in range(c.num_chunks):
    ...         chunk = c.chunk(k)
    ...         for i in range(len(chunk)):
    ...             if chunk[i] is not None:
    ...                 acc += chunk[i]
    ...     return acc
    >>> column_total(pa.chunked_array([[1, None], [3]]))
    4

A plain array has ``num_chunks == 1`` and ``chunk(0)`` is the array itself,
so the same code takes either. A ``RecordBatch`` keeps every column:
``batch.column(k)`` with a literal *k* returns column *k* as a regular array,
and ``len(batch)`` is the row count::

    >>> @nb.njit
    ... def total(batch):
    ...     col = batch.column(1)
    ...     acc = 0
    ...     for i in range(len(batch)):
    ...         acc += col[i]
    ...     return acc

A ``Table`` is read as its first column, which keeps its chunks too. Anything
else implementing ``__arrow_c_array__`` or ``__arrow_c_stream__`` is accepted
once its class is registered, or per call through ``from_any()`` which needs
no registration::

    >>> from pyarrow.numba import register_producer
    >>> register_producer(polars.Series)      # doctest: +SKIP

Limits
------
* A ``StringView`` carries its own validity as ``v.valid``: a null element
  still yields a view, so nothing silently reads a null's offsets.
* A stream yielding more than one chunk raises; ``from_any()`` concatenates,
  which copies.
* ``decimal128`` has no 128-bit arithmetic in ``@njit``: the two words are
  exact; cast with ``pyarrow.compute.cast`` first when a double is what you
  want. ``+`` on two ``(high, low)`` pairs concatenates the tuples, it does
  not add the values.
* Returning an array *argument*, or a ``RecordBatch`` column, raises
  ``NotImplementedError`` at compile time: its buffers are released when the
  call returns. Return a built array instead.
* An array argument, and every ``StringView``, chunk or ``RecordBatch``
  column read from one, borrows the caller's buffers for the duration of the
  call only. Keeping one past the call, in a ``numba.typed.List``, a typed
  ``Dict`` or a jitclass, leaves it pointing at released memory: a later read
  returns garbage or crashes. Keep the values themselves, or build an array.

Building
--------
One builder per supported type: the eleven scalar builders plus
``StringBuilder``/``LargeStringBuilder``/``BinaryBuilder``/``LargeBinaryBuilder``.
A var-width builder keeps ``[validity, offsets, data]`` and copies each value
with one memcpy.

For a column computed under a condition, ``b.append(value, valid)`` appends
*value*, or a null when *valid* is false, without a branch: the value is
stored either way, since a null's slot is undefined. Fixed-width builders
only::

    >>> import numpy as np
    >>> from pyarrow.numba import Int64Builder
    >>> @nb.njit
    ... def squares_up_to(values, limit):
    ...     b = Int64Builder()
    ...     for v in values:
    ...         b.append(v * v, v <= limit)
    ...     return b.finish()
    >>> squares_up_to(np.arange(5), 2).to_pylist()
    [0, 1, 4, None, None]

For a fixed-size batch, ``b.append_generated(n, kernel, args)`` computes
directly into Arrow's buffers, with no intermediate value or mask arrays.
The ``@nb.njit`` kernel receives ``(i, *args)`` and returns ``(value, valid)``;
``i`` runs from zero to ``n - 1`` for each batch. Fixed-width builders only,
including booleans. Capacity is reserved before writing; lengths and null
count are published once on success, so a kernel exception leaves the
previous elements intact. The kernel must not mutate the destination builder.

>>> @nb.njit
... def square_at(i, values, limit):
...     v = values[i]
...     return v * v, v <= limit
>>> @nb.njit
... def squares_batch(values, limit):
...     b = Int64Builder()
...     b.append_generated(len(values), square_at, (values, limit))
...     return b.finish()
>>> squares_batch(np.arange(5), 2).to_pylist()
[0, 1, 4, None, None]

Builders and built arrays are reference-counted by Numba's runtime: an
unfinished builder, or a built array that is not returned, is freed with its
last reference, and a builder may be passed to or returned from other compiled
functions. ``finish()`` hands the buffers to the array and leaves the builder
spent: any later ``append``, ``reserve`` or ``finish`` raises ``RuntimeError``.
A built array can be returned to Python once.

>>> from pyarrow.numba import Float64Builder
>>> @nb.njit
... def build():
...     b = Float64Builder()
...     b.reserve(3)
...     b.append(1.5)
...     b.append(None)
...     return b.finish()
>>> build().to_pylist()
[1.5, None]
"""

from __future__ import annotations

from . import batch, chunked  # noqa: F401  (registers their types)
from . import boolean  # noqa: F401  (registers packed reductions)
from . import datatype, scalar  # noqa: F401  (registers their types)
from ._capsule import array_from as from_any
from .array import register_producer
from .array_access import is_valid, string_len
from .builder import (
    BinaryBuilder,
    BoolBuilder,
    Float32Builder,
    Float64Builder,
    Int8Builder,
    Int16Builder,
    Int32Builder,
    Int64Builder,
    LargeBinaryBuilder,
    LargeStringBuilder,
    StringBuilder,
    UInt8Builder,
    UInt16Builder,
    UInt32Builder,
    UInt64Builder,
)

__all__ = [
    "BinaryBuilder",
    "BoolBuilder",
    "Float32Builder",
    "Float64Builder",
    "Int8Builder",
    "Int16Builder",
    "Int32Builder",
    "Int64Builder",
    "LargeBinaryBuilder",
    "LargeStringBuilder",
    "StringBuilder",
    "UInt8Builder",
    "UInt16Builder",
    "UInt32Builder",
    "UInt64Builder",
    "from_any",
    "is_valid",
    "register_producer",
    "string_len",
]


def _register() -> bool:
    """Entry point: importing this module is what registers the extension."""
    return True
