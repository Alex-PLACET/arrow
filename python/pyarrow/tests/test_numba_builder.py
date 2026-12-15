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

"""Building Arrow arrays in compiled code: values, ownership, failures."""

import gc

import pytest

import pyarrow as pa

nb = pytest.importorskip("numba")

import pyarrow.numba as apn  # noqa: E402
from pyarrow.numba import is_valid  # noqa: E402

# the most memory a thousand builder calls may retain
LEAK_LIMIT = 1 << 16


def _grown(func, *args):
    """Bytes the Arrow pool grew by over 1000 calls of *func*."""
    pool = pa.default_memory_pool()
    before = pool.bytes_allocated()
    for _ in range(1000):
        try:
            func(*args)
        except Exception:
            pass
    gc.collect()
    return pool.bytes_allocated() - before


def test_many_builds_do_not_leak_pool_memory():
    @nb.njit
    def build(n):
        b = apn.Float64Builder()
        b.reserve(n)
        for i in range(n):
            b.append(i * 0.5)
        return b.finish()

    assert build(4).to_pylist() == [0.0, 0.5, 1.0, 1.5]   # warm up
    assert _grown(build, 16) < LEAK_LIMIT


@pytest.mark.parametrize("builder_name,pa_type,values", [
    ("Int8Builder", pa.int8(), [1, None, 3]),
    ("Int16Builder", pa.int16(), [1, None, 3]),
    ("Int32Builder", pa.int32(), [1, None, 3]),
    ("Int64Builder", pa.int64(), [1, None, 3]),
    ("UInt8Builder", pa.uint8(), [1, None, 3]),
    ("UInt16Builder", pa.uint16(), [1, None, 3]),
    ("UInt32Builder", pa.uint32(), [1, None, 3]),
    ("UInt64Builder", pa.uint64(), [1, None, 3]),
    ("Float32Builder", pa.float32(), [0.5, None, 1.5]),
    ("Float64Builder", pa.float64(), [0.5, None, 1.5]),
    ("BoolBuilder", pa.bool_(), [True, None, False]),
])
def test_every_builder_round_trips(builder_name, pa_type, values):
    builder_cls = getattr(apn, builder_name)

    # literals inside the compiled function: freevar lists do not lower
    if pa.types.is_boolean(pa_type):
        @nb.njit
        def build():
            b = builder_cls()
            b.reserve(3)
            b.append(True)
            b.append(None)
            b.append(False)
            return b.finish()
    elif pa.types.is_floating(pa_type):
        @nb.njit
        def build():
            b = builder_cls()
            b.reserve(3)
            b.append(0.5)
            b.append(None)
            b.append(1.5)
            return b.finish()
    else:
        @nb.njit
        def build():
            b = builder_cls()
            b.reserve(3)
            b.append(1)
            b.append(None)
            b.append(3)
            return b.finish()

    out = build()
    assert out.type == pa_type
    assert out.to_pylist() == values


def test_bool_builder_crosses_a_byte():
    @nb.njit
    def build():
        b = apn.BoolBuilder()
        b.reserve(10)
        for i in range(10):
            if i % 3 == 1:
                b.append(None)
            else:
                b.append(i % 2 == 0)
        return b.finish()

    out = build()
    assert out.type == pa.bool_()
    # nulls every third (i % 3 == 1), value is i % 2 == 0
    assert out.to_pylist() == [True, None, True, False, None, False, True,
                               None, True, False]


def test_unfinished_builder_frees_its_buffers():
    @nb.njit
    def unfinished(n):
        b = apn.Int64Builder()
        b.reserve(n)
        for i in range(n):
            b.append(i)
        return 0                   # the builder is dropped, never finished

    assert unfinished(4) == 0                    # warm up
    assert _grown(unfinished, 1000) < LEAK_LIMIT


def test_built_array_not_returned_is_released():
    @nb.njit
    def not_returned(n):
        b = apn.Int64Builder()
        for i in range(n):
            b.append(i)
        return len(b.finish())      # only the length escapes

    assert not_returned(4) == 4
    assert _grown(not_returned, 1000) < LEAK_LIMIT


def test_builder_freed_when_compiled_code_raises():
    @nb.njit
    def raises(n):
        b = apn.Int64Builder()
        for i in range(n):
            b.append(i)
        if n:
            raise ValueError("boom")
        return 0

    assert raises(0) == 0                        # warm up
    with pytest.raises(ValueError, match="boom"):
        raises(100)
    assert _grown(raises, 1000) < LEAK_LIMIT


def test_builder_refuses_use_after_finish_finish():
    """A spent builder must raise, not write through a freed pool."""
    @nb.njit
    def finish_again():
        b = apn.Int64Builder()
        b.append(1)
        b.finish()
        return b.finish()

    with pytest.raises(RuntimeError, match="after finish"):
        finish_again()


def test_builder_refuses_use_after_finish_append():
    @nb.njit
    def append_after():
        b = apn.Int64Builder()
        b.append(1)
        b.finish()
        b.append(2)
        return 0

    with pytest.raises(RuntimeError, match="after finish"):
        append_after()


def test_builder_refuses_use_after_finish_reserve():
    @nb.njit
    def reserve_after():
        b = apn.Int64Builder()
        b.append(1)
        b.finish()
        b.reserve(4)
        return 0

    with pytest.raises(RuntimeError, match="after finish"):
        reserve_after()


def test_reserve_failure_is_an_arrow_error():
    @nb.njit
    def huge():
        b = apn.Int64Builder()
        b.reserve(1 << 58)
        return 0

    @nb.njit
    def negative():
        b = apn.Int64Builder()
        b.reserve(-5)
        return 0

    @nb.njit
    def nested():
        return huge() + 1

    with pytest.raises(pa.ArrowMemoryError):
        huge()
    # the pending Arrow error survives a compiled call frame in between
    with pytest.raises(pa.ArrowMemoryError):
        nested()
    with pytest.raises(ValueError, match="negative capacity"):
        negative()
    assert _grown(negative) < LEAK_LIMIT


def test_builder_aliases_and_bound_methods_share_state():
    @nb.njit
    def make():
        b = apn.Int64Builder()
        b.append(1)
        return b

    @nb.njit
    def build():
        b = make()
        append = b.append
        alias = b
        append(2)
        alias.append(3)
        return alias.finish()

    assert build().to_pylist() == [1, 2, 3]
    assert _grown(build) < LEAK_LIMIT

    @nb.njit
    def append_through_saved_method_after_finish():
        b = apn.Int64Builder()
        b.append(1)
        append = b.append
        alias = b
        alias.finish()
        append(2)
        return 0

    with pytest.raises(RuntimeError, match="after finish"):
        append_through_saved_method_after_finish()


def test_builder_can_leave_the_function_that_made_it():
    @nb.njit
    def make():
        b = apn.Int64Builder()
        b.append(1)
        return b

    @nb.njit
    def use(b):
        b.append(2)
        return b.finish()

    @nb.njit
    def driver():
        return use(make())

    assert driver().to_pylist() == [1, 2]


def test_builder_shared_with_a_helper():
    @nb.njit
    def fill(b, n):
        for i in range(n):
            b.append(i)

    @nb.njit
    def shared():
        b = apn.Int64Builder()
        fill(b, 4)
        return b.finish()

    assert shared().to_pylist() == [0, 1, 2, 3]


def test_built_array_is_readable_in_compiled_code():
    @nb.njit
    def read_built():
        b = apn.Int64Builder()
        b.append(1)
        b.append(None)
        b.append(3)
        a = b.finish()
        return len(a), a[0], a[1] is None, is_valid(a, 2)

    assert read_built() == (3, 1, True, True)


def test_built_array_passes_through_compiled_calls():
    @nb.njit
    def ident(a):
        return a

    @nb.njit
    def outer():
        b = apn.Int64Builder()
        b.append(1)
        b.append(2)
        return ident(b.finish())

    assert outer().to_pylist() == [1, 2]


def test_built_array_can_be_returned_once():
    @nb.njit
    def twice():
        b = apn.Int64Builder()
        b.append(7)
        a = b.finish()
        return a, a

    with pytest.raises((SystemError, pa.ArrowInvalid)):
        twice()


def test_built_array_is_returned_once():
    @nb.njit
    def twice():
        b = apn.Int64Builder()
        b.append(1)
        a = b.finish()
        return a, a

    # Numba's tuple boxing reports a failed item as a SystemError
    with pytest.raises(SystemError) as info:
        twice()
    assert isinstance(info.value.__cause__, RuntimeError)
    assert "only once" in str(info.value.__cause__)
