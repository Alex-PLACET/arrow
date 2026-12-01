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

"""Packed Boolean reductions: slices, null semantics, and borrowed producers."""

import pytest
import pyarrow as pa
import pyarrow.compute as pc

nb = pytest.importorskip('numba')
import numpy as np  # noqa: E402  (numba requires numpy)
from numba.core.errors import TypingError  # noqa: E402

import pyarrow.numba as apn  # noqa: E402
from pyarrow.numba._capsule import ArrowArray, capsule_pointer  # noqa: E402


@nb.njit
def reduce_all(a):
    return a.sum(), a.count(), a.any(), a.all()


def expected(a):
    return tuple(op(a).as_py() for op in (pc.sum, pc.count, pc.any, pc.all))


@pytest.mark.parametrize('pattern', [
    [False], [True], [None], [False, True], [None, False, None, True],
    [None, True], [None, False],
])
def test_packed_boolean_slices(pattern):
    for offset in (0, 1, 7, 8, 63, 64, 65):
        for length in (0, 1, 7, 8, 9, 63, 64, 65, 127, 128, 129,
                       255, 256, 257, 319, 320, 321, 511, 512, 513,
                       1279, 1280, 1281, 1535, 1536, 1537):
            # Exact-sized buffers: no assumption that full words exist after
            # the last byte, or that high bits outside a slice are zero.
            n = offset + length
            values = [pattern[i % len(pattern)] for i in range(n)]
            a = pa.array(values, type=pa.bool_()).slice(offset, length)
            assert reduce_all(a) == expected(a)


def test_packed_boolean_masks_all_byte_patterns():
    values = np.unpackbits(np.arange(256, dtype=np.uint8), bitorder='little') != 0
    validity = np.roll(values, 3)
    for nullable in (False, True):
        a = pa.array(values, mask=~validity if nullable else None)
        for offset in (0, 1, 3, 7, 63):
            for length in (7, 64, 129, len(a) - offset):
                piece = a.slice(offset, length)
                assert reduce_all(piece) == expected(piece)


@pytest.mark.parametrize('chunks', [[], [[]], [[None], [], [None]],
                                    [[False], [], [True, None]],
                                    [[True, None], [], [True]],
                                    [[False, None], [False]]])
def test_packed_boolean_chunks(chunks):
    a = pa.chunked_array(chunks, type=pa.bool_())
    assert reduce_all(a) == expected(a)


def test_packed_boolean_many_sliced_chunks_and_table():
    source = pa.array([False, True, None, True, False] * 100)
    pieces = [source.slice(i, 17) for i in range(1, 200, 19)]
    pieces.insert(3, source.slice(3, 0))
    a = pa.chunked_array(pieces)
    assert reduce_all(a) == expected(a)
    assert reduce_all(pa.table({'x': a})) == expected(a)


@apn.register_producer
class UnknownCount:
    def __init__(self, source, omit_data=False):
        self.source = source
        self.omit_data = omit_data

    def __arrow_c_array__(self, requested_schema=None):
        schema, array = self.source.__arrow_c_array__()
        struct = ArrowArray.from_address(capsule_pointer(array, b'arrow_array'))
        struct.null_count = -1
        if self.omit_data:
            struct.buffers[1] = None
        return schema, array


def test_packed_boolean_unknown_null_count():
    for values in ([True, False], [None], [True, None, False],
                   [True, None], [False, None]):
        source = pa.array(values * 2000, type=pa.bool_())
        for offset in (0, 1, 7, 63):
            for length in (0, 1, 63, 64, 65, 255, 256, 257, 319, 320,
                           321, 511, 512, 513, 1025, 1279, 1280, 1281,
                           1535, 1536, 1537):
                a = source.slice(offset, length)
                assert reduce_all(UnknownCount(a)) == expected(a)
    source = pa.nulls(2048, type=pa.bool_())
    for offset in (0, 1, 7, 63):
        for length in (0, 1, 255, 256, 257, 511, 512, 513, 1025,
                       1279, 1280, 1281, 1535, 1536, 1537):
            a = source.slice(offset, length)
            assert reduce_all(UnknownCount(a, omit_data=True)) == expected(a)


@pytest.mark.parametrize('fill,hit', [(False, True), (True, False)])
def test_packed_boolean_grouped_early_exit(fill, hit):
    for offset in (0, 1, 7, 63):
        for position in (0, 63, 64, 255, 256, 319, 320, 511, 512,
                         1024, 1279, 1280, 1535, 2048):
            values = [fill] * (offset + 2049)
            values[offset + position] = hit
            for nullable in (False, True):
                if nullable:
                    values[offset + (position + 1) % 2049] = None
                a = pa.array(values, type=pa.bool_()).slice(offset, 2049)
                assert reduce_all(a) == expected(a)
                assert reduce_all(UnknownCount(a)) == expected(a)


@nb.njit
def reduce_built(n):
    b = apn.BoolBuilder()
    for i in range(n):
        b.append(i % 2 == 0, i % 3 != 0)
    a = b.finish()
    return a.sum(), a.count(), a.any(), a.all()


def test_packed_boolean_built_array():
    for n in (0, 1, 7, 64, 129):
        a = pa.array([i % 2 == 0 if i % 3 else None for i in range(n)],
                     type=pa.bool_())
        assert reduce_built(n) == expected(a)


def test_packed_boolean_methods_reject_numeric_arrays():
    with pytest.raises(TypingError):
        reduce_all(pa.array([1, 2, 3]))
