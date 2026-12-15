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

"""Reading Arrow arrays: element types, nulls, layouts."""

import datetime
from decimal import Decimal

import pytest

import pyarrow as pa

nb = pytest.importorskip("numba")
import numpy as np  # noqa: E402  (numba requires numpy)

from numba.core.errors import TypingError  # noqa: E402

from pyarrow.numba import _register, is_valid  # noqa: E402
from pyarrow.tests.numba_util import (  # noqa: E402
    at,
    sizes,
    sum_and_nulls,
    total,
    valid_at,
    valid_flags,
)

_register()


def test_doc_example_reads_a_pyarrow_array():
    arr = pa.array([2, 3, None] * 50)
    assert sum_and_nulls(arr) == (250, 50)


INDEX_TYPES = {
    "int64": ([10, None, 30], [10, None, 30], pa.int64()),
    "bool": ([True, None, False], [True, None, False], pa.bool_()),
    "string": (["ab", None, "c"], [b"ab", None, b"c"], pa.string()),
    "decimal128": ([Decimal("1.5"), None, Decimal("-2.5")],
                   [(0, 15), None, (-1, 2 ** 64 - 25)],
                   pa.decimal128(5, 1)),
}


@pytest.mark.parametrize("type_name", list(INDEX_TYPES))
def test_index_forms_and_bounds(type_name):
    """Positive, negative and out-of-range indexes on every element kind."""
    values, expected, pa_type = INDEX_TYPES[type_name]
    data = pa.array(values, type=pa_type)

    assert [at(data, i) for i in range(3)] == expected
    assert at(data, -1) == expected[-1]
    for bad in (3, -4):
        with pytest.raises(IndexError, match="out of range"):
            at(data, bad)
        with pytest.raises(IndexError, match="out of range"):
            valid_at(data, bad)

    assert valid_flags(data).tolist() == [value is not None for value in values]
    assert valid_at(data, -1) is (values[-1] is not None)


def test_non_integer_index_is_a_typing_error():
    array = pa.array([1, 2, 3])

    @nb.njit
    def frac_index(a, i):
        return a[i]

    for func in (frac_index, valid_at):
        with pytest.raises(TypingError, match="array indices must be integers"):
            func(array, 1.5)


def test_is_valid_matches_pyarrow():
    array = pa.array([1, None, 3, None])
    assert valid_flags(array).tolist() == array.is_valid().to_pylist()


SCALAR_TYPES = [
    pa.int8(), pa.int16(), pa.int32(), pa.int64(),
    pa.uint8(), pa.uint16(), pa.uint32(), pa.uint64(),
    pa.float32(), pa.float64(),
    pa.date32(), pa.date64(), pa.time32("s"), pa.time64("us"),
    pa.timestamp("us"), pa.duration("s"),
]


@pytest.mark.parametrize("pa_type", SCALAR_TYPES, ids=str)
@pytest.mark.parametrize("offset", [0, 1])
def test_scalar_types_read_values_and_nulls(pa_type, offset):
    values = [1, None, 3, 4]
    view = pa.array(values, type=pa_type).slice(offset)
    expected = values[offset:]

    @nb.njit
    def read(a):
        out = np.zeros(len(a), np.float64)
        valid = np.zeros(len(a), np.bool_)
        for i in range(len(a)):
            valid[i] = is_valid(a, i)
            v = a[i]
            if v is not None:
                out[i] = v
        return out, valid

    out, valid = read(view)
    assert valid.tolist() == [v is not None for v in expected]
    assert out.tolist() == [0.0 if v is None else float(v) for v in expected]


def test_array_attributes():
    view = pa.array([1, None, 3, None]).slice(1)

    @nb.njit
    def attributes(a):
        return a.length, a.null_count, a.offset

    assert attributes(view) == (3, 2, 1)


@pytest.mark.parametrize("array", [
    pa.array([[1], None, [2, 3], None], pa.list_(pa.int64())),
    pa.array(["a", None, "b", "a"]).dictionary_encode(),
    pa.array([{"x": 1}, None, {"x": 2}, None]),
    pa.nulls(4),
    pa.array([Decimal(1), None, Decimal(2), None], pa.decimal256(40, 2)),
], ids=["list", "dictionary", "struct", "null", "decimal256"])
def test_any_array_type_reads_its_metadata(array):
    """Typing accepts any array; a null array reports every element null."""
    view = array.slice(1)

    @nb.njit
    def metadata(a):
        return len(a), a.length, a.null_count, a.offset, a.type

    assert metadata(view) == (3, 3, view.null_count, 1, view.type)


def test_datatype_arguments_compare_at_compile_time():
    @nb.njit
    def compare(a, b):
        return a == b, a != b, a

    assert compare(pa.int64(), pa.int64()) == (True, False, pa.int64())
    assert compare(pa.timestamp("ms"), pa.timestamp("ms", "UTC")) == (
        False, True, pa.timestamp("ms"))


@pytest.mark.parametrize("pa_type", [
    pa.int8(), pa.int16(), pa.int32(), pa.int64(),
    pa.uint8(), pa.uint16(), pa.uint32(), pa.uint64(),
    pa.float32(), pa.float64(), pa.bool_(),
], ids=str)
def test_scalar_arguments_arrive_as_values(pa_type):
    @nb.njit
    def ident(s):
        return s

    value = True if pa_type == pa.bool_() else 1
    expected = pa.scalar(value, pa_type).as_py()
    assert ident(pa.scalar(value, pa_type)) == expected
    assert ident(pa.scalar(None, pa_type)) is None


def test_scalar_argument_is_refined_by_none_check():
    @nb.njit
    def increment(s):
        return s + 1 if s is not None else -1

    assert increment(pa.scalar(41)) == 42


def test_temporal_and_decimal_scalars():
    @nb.njit
    def ident(s):
        return s

    assert ident(pa.scalar(5, pa.timestamp("s"))) == 5
    assert ident(pa.scalar(datetime.date(2020, 1, 2))) == 18263
    assert ident(pa.scalar(Decimal("-2.5"), pa.decimal128(5, 1))) == (
        -1, 2 ** 64 - 25)


@pytest.mark.parametrize("scalar", [pa.scalar([1]), pa.scalar("a")],
                         ids=["list", "string"])
def test_unsupported_scalar_types_raise_at_typing(scalar):
    @nb.njit
    def ident(s):
        return s

    with pytest.raises((TypeError, TypingError),
                       match="Unsupported PyArrow type"):
        ident(scalar)


@pytest.mark.parametrize("pa_type,payloads", [
    (pa.string(), [b"abc", None, b"", b"de"]),
    (pa.large_string(), [b"abc", None, b"", b"de"]),
    (pa.binary(), [b"abc", None, b"", b"de"]),
    (pa.large_binary(), [b"abc", None, b"", b"de"]),
    (pa.binary(3), [b"abc", None, b"xyz", b"def"]),
], ids=["string", "large_string", "binary", "large_binary",
        "fixed_size_binary"])
@pytest.mark.parametrize("offset", [0, 1])
def test_string_types_read_views(pa_type, payloads, offset):
    view = pa.array(payloads, type=pa_type).slice(offset)
    expected = payloads[offset:]

    assert sizes(view).tolist() == [-1 if p is None else len(p) for p in expected]
    assert valid_flags(view).tolist() == [p is not None for p in expected]
    # a returned element boxes as bytes, and a null one as None
    assert [at(view, i) for i in range(len(expected))] == expected


BOOLEANS = [True, False, True, True, False, False, True, False,
            None, True, False, None, True, True, False, True, False]


@pytest.mark.parametrize("offset", range(8))
def test_boolean_read_every_bit_offset(offset):
    """Every bit position inside a byte, across the array's bytes."""
    view = pa.array(BOOLEANS, type=pa.bool_()).slice(offset)
    expected = BOOLEANS[offset:]

    @nb.njit
    def read(a):
        values = np.zeros(len(a), np.bool_)
        valid = np.zeros(len(a), np.bool_)
        missing = np.zeros(len(a), np.bool_)
        for i in range(len(a)):
            valid[i] = is_valid(a, i)
            missing[i] = a[i] is None
            v = a[i]
            if v is not None:
                values[i] = v
        return values, valid, missing

    values, valid, missing = read(view)
    assert missing.tolist() == [v is None for v in expected]
    assert valid.tolist() == [v is not None for v in expected]
    assert values.tolist() == [bool(v) if v is not None else False
                               for v in expected]


def test_boolean_read_without_a_null_bitmap():
    view = pa.array([True, False, True], type=pa.bool_())
    assert view.null_count == 0

    @nb.njit
    def read(a):
        out = np.zeros(len(a), np.int64)
        for i in range(len(a)):
            valid = 1 if is_valid(a, i) else 0
            present = 2 if a[i] is not None else 0
            out[i] = valid + present
        return out

    assert read(view).tolist() == [3, 3, 3]


def test_boolean_read_all_null():
    view = pa.nulls(5, type=pa.bool_())
    assert valid_flags(view).tolist() == [False] * 5
    assert total(view) == 0


def test_boolean_read_empty():
    view = pa.array([], type=pa.bool_())
    assert len(view) == 0
    assert sum_and_nulls(view) == (0, 0)


@pytest.mark.parametrize("pa_type", [pa.string(), pa.binary(),
                                     pa.binary(3)],
                         ids=["string", "binary", "fixed_size_binary"])
def test_string_view_carries_validity(pa_type):
    payloads = ([b"abc", None, b"", b"de"] if not pa.types.is_fixed_size_binary(
        pa_type) else [b"abc", None, b"xyz", b"def"])
    view = pa.array(payloads, type=pa_type).slice(1)

    @nb.njit
    def flags(a):
        out = np.zeros(len(a), np.bool_)
        for i in range(len(a)):
            out[i] = a[i].valid
        return out

    assert flags(view).tolist() == [p is not None for p in payloads[1:]]


@pytest.mark.parametrize("null_count", [0, -1], ids=["known_dense", "unknown"])
def test_validity_bitmap_with_no_nulls(null_count):
    """A bitmap that marks nothing null must not change the values."""
    data = pa.py_buffer(np.array([10, 20, 30], dtype=np.int64))
    bitmap = pa.py_buffer(np.array([0b111], dtype=np.uint8))   # all valid
    array = pa.Array.from_buffers(pa.int64(), 3, [bitmap, data],
                                  null_count=null_count)

    assert total(array) == 60
    assert valid_flags(array).tolist() == [True, True, True]


def test_decimal128_reads_exactly():
    values = [Decimal("12345.67"), None, Decimal("-0.01")]
    array = pa.array(values, type=pa.decimal128(20, 2))

    @nb.njit
    def ordered(a, i, j):
        return a[i] < a[j]

    def unscaled(i):
        raw = at(array, i)
        return None if raw is None else Decimal(raw[0] * 2 ** 64 + raw[1])

    assert [unscaled(i) for i in range(3)] == [Decimal(1234567), None, Decimal(-1)]
    assert ordered(array, 2, 0)          # -0.01 < 12345.67


@pytest.mark.parametrize("unscaled", [
    1234567, 2 ** 63 + 5, -1, -(2 ** 80) + 7, 2 ** 100,
], ids=["small", "high_bit", "minus_one", "wide_negative", "wide_positive"])
def test_decimal_words(unscaled):
    """The exact two-word value, for every sign and width."""
    array = pa.array([Decimal(unscaled)], type=pa.decimal128(38, 0))

    @nb.njit
    def words(a):
        return a[0]

    high, low = words(array)
    assert Decimal(high * 2 ** 64 + low) == Decimal(unscaled)


@pytest.mark.parametrize("unsupported,value", [
    (pa.list_(pa.int64()), [1]),
    (pa.dictionary(pa.int32(), pa.string()), "a"),
    (pa.decimal256(40, 2), Decimal(1)),
], ids=["list", "dictionary", "decimal256"])
def test_unsupported_types_raise_at_typing(unsupported, value):
    array = pa.array([value], type=unsupported)

    with pytest.raises((TypeError, TypingError),
                       match="Unsupported PyArrow type"):
        at(array, 0)


def test_returning_a_borrowed_array_is_refused():
    @nb.njit
    def ident(a):
        return a

    with pytest.raises(NotImplementedError,
                       match="cannot return an Arrow array argument"):
        ident(pa.array([1, 2]))
