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

"""Shared producers and compiled kernels for the numba tests.

Test modules import this only after ``pytest.importorskip("numba")``: importing
it imports numba and ``pyarrow.numba``.
"""

import numpy as np
from numba import njit

from pyarrow.numba import is_valid, string_len


@njit
def at(a, i):
    return a[i]


@njit
def valid_at(a, i):
    return is_valid(a, i)


@njit
def sum_and_nulls(a):
    total = 0
    nulls = 0
    for i in range(len(a)):
        if a[i] is None:
            nulls += 1
        else:
            total += a[i]
    return total, nulls


@njit
def total(a):
    acc = 0
    for i in range(len(a)):
        if a[i] is not None:
            acc += a[i]
    return acc


@njit
def valid_flags(a):
    out = np.zeros(len(a), np.bool_)
    for i in range(len(a)):
        out[i] = is_valid(a, i)
    return out


@njit
def sizes(a):
    """Byte length per element, -1 for a null (a string column)."""
    out = np.zeros(len(a), np.int64)
    for i in range(len(a)):
        valid = is_valid(a, i)
        if valid:
            out[i] = string_len(a[i])
        else:
            out[i] = -1
    return out
