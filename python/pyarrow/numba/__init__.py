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

"""Run Numba compiled code on Arrow arrays.

Reading is zero-copy: the producer's buffers are passed to the compiled code,
never copied. The null test is emitted only for arrays that have nulls.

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
like the matching Arrow type's value. Returning it gives a Python value.
String and binary scalars are not supported.

Limits
------
* Returning an array *argument* raises ``NotImplementedError`` at compile
  time: its buffers are released when the call returns.
* An array argument borrows the caller's buffers for the duration of the
  call only. Keeping one past the call, in a ``numba.typed.List``, a typed
  ``Dict`` or a jitclass, leaves it pointing at released memory: a later read
  returns garbage or crashes. Keep the values themselves.
"""

from __future__ import annotations

from . import datatype, scalar  # noqa: F401  (registers their types)
from .array_access import is_valid

__all__ = ["is_valid"]


def _register() -> bool:
    """Entry point: importing this module is what registers the extension."""
    return True
