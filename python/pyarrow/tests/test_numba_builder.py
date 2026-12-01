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
import sys

import pytest

import pyarrow as pa

nb = pytest.importorskip("numba")
import numpy as np  # noqa: E402  (numba requires numpy)

from numba.core.errors import TypingError  # noqa: E402

import pyarrow.numba as apn  # noqa: E402
from pyarrow.numba import is_valid, string_len  # noqa: E402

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


@pytest.mark.parametrize("builder_name,pa_type,expected", [
    ("StringBuilder", pa.string(), ["ab", None, "", "cde"]),
    ("LargeStringBuilder", pa.large_string(), ["ab", None, "", "cde"]),
    ("BinaryBuilder", pa.binary(), [b"ab", None, b"", b"cde"]),
    ("LargeBinaryBuilder", pa.large_binary(), [b"ab", None, b"", b"cde"]),
])
def test_var_width_builders(builder_name, pa_type, expected):
    builder_cls = getattr(apn, builder_name)

    @nb.njit
    def build():
        b = builder_cls()
        b.append(b"ab")
        b.append(None)
        b.append(b"")
        b.append(b"cde")
        return b.finish()

    out = build()
    assert out.type == pa_type
    assert out.to_pylist() == expected    # pyarrow decodes bytes to str
    assert out.null_count == 1
    out.validate(full=True)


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


def test_string_builder_appends_from_a_view():
    source = pa.array([b"abc", None, b"de"], type=pa.string())

    @nb.njit
    def copy_valid(a):
        b = apn.StringBuilder()
        for i in range(len(a)):
            v = a[i]
            if v.valid:
                b.append(v)
            else:
                b.append(None)
        return b.finish()

    out = copy_valid(source)
    assert out.to_pylist() == ["abc", None, "de"]
    out.validate(full=True)


def test_string_builder_copies_long_and_sliced_views():
    """One append can outgrow the buffer, and a slice starts mid-buffer."""
    source = pa.array([b"x" * 100, b"y", b"z" * 300], type=pa.string())[1:]

    @nb.njit
    def copy(a):
        b = apn.StringBuilder()
        for i in range(len(a)):
            b.append(a[i])
        return b.finish()

    out = copy(source)
    assert out.to_pylist() == ["y", "z" * 300]
    out.validate(full=True)


@pytest.mark.parametrize("builder_name,pa_type,expected", [
    ("StringBuilder", pa.string(), ["ab", None, "c"]),
    ("BinaryBuilder", pa.binary(), [b"ab", None, b"c"]),
])
def test_var_width_builder_appends_null_views_as_nulls(builder_name, pa_type,
                                                       expected):
    """A null view is a null, not an empty value."""
    builder_cls = getattr(apn, builder_name)
    source = pa.array([b"ab", None, b"c"], type=pa_type)

    @nb.njit
    def copy(a):
        b = builder_cls()
        for i in range(len(a)):
            b.append(a[i])          # no .valid check on purpose
        return b.finish()

    out = copy(source)
    assert out.null_count == 1
    assert out.to_pylist() == expected
    out.validate(full=True)


def test_string_builder_reserve_then_append():
    @nb.njit
    def build(n):
        b = apn.StringBuilder()
        b.reserve(n)
        for _ in range(n):
            b.append(b"xy")
        return b.finish()

    assert build(5).to_pylist() == ["xy"] * 5


@pytest.mark.parametrize("builder_name", ["StringBuilder",
                                          "LargeStringBuilder",
                                          "BinaryBuilder",
                                          "LargeBinaryBuilder"])
@pytest.mark.parametrize("n", [0, 4])
def test_var_width_offsets(builder_name, n):
    """One extra offset, seeded once: a second seed would shift them all."""
    builder_cls = getattr(apn, builder_name)
    is_binary = builder_name.endswith("BinaryBuilder")

    @nb.njit
    def build(count):
        b = builder_cls()
        for _ in range(count):
            b.append(b"xy")
        return b.finish()

    out = build(n)
    offsets = out.buffers()[1]
    width = 8 if "Large" in builder_name else 4
    assert len(offsets) == width * (n + 1)
    assert offsets.to_pybytes()[:width] == b"\x00" * width
    assert out.to_pylist() == ([b"xy"] * n if is_binary else ["xy"] * n)
    out.validate(full=True)


def test_pool_buffer_offsets_come_from_the_cpp_layout():
    """The offsets are read from numba.cc, not hardcoded: three sane fields."""
    from pyarrow.numba import poolbuffer

    offsets = poolbuffer._pool_buffer_offsets()
    assert len(set(offsets)) == 3, offsets
    assert all(0 < offset < 64 for offset in offsets), offsets
    assert offsets == (poolbuffer._pool_buffer_offsetof_data,
                       poolbuffer._pool_buffer_offsetof_size,
                       poolbuffer._pool_buffer_offsetof_capacity)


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


def test_builder_refuses_append_bytes_after_finish():
    @nb.njit
    def append_after():
        b = apn.StringBuilder()
        b.append(b"x")
        b.finish()
        b.append(b"y")
        return 0

    with pytest.raises(RuntimeError, match="after finish"):
        append_after()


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

    @nb.njit
    def string_len_of_built():
        b = apn.StringBuilder()
        b.append(b"ab")
        a = b.finish()
        return string_len(a[0])

    assert string_len_of_built() == 2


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


def test_var_width_append_rejects_other_values():
    @nb.njit
    def append_int():
        b = apn.StringBuilder()
        b.append(1)
        return b.finish()

    with pytest.raises(TypingError):
        append_int()


@pytest.mark.parametrize("builder_name,pa_type,dtype", [
    ("Int64Builder", pa.int64(), np.int64),
    ("Int32Builder", pa.int32(), np.int32),
    ("Float64Builder", pa.float64(), np.float64),
])
def test_append_many_copies_a_whole_array(builder_name, pa_type, dtype):
    builder_cls = getattr(apn, builder_name)

    @nb.njit
    def build(values):
        b = builder_cls()
        b.append_many(values)
        return b.finish()

    values = np.arange(37, dtype=dtype)
    out = build(values)
    assert out.type == pa_type
    assert out.to_pylist() == values.tolist()
    assert out.null_count == 0
    out.validate(full=True)


@pytest.mark.parametrize("n", [0, 1, 7, 8, 9, 16, 37, 64])
def test_append_many_mask_crosses_bitmap_bytes(n):
    """The lead, whole-byte and tail paths must agree on the null count."""
    @nb.njit
    def build(values, mask):
        b = apn.Int64Builder()
        b.append_many(values, mask)
        return b.finish()

    values = np.arange(n, dtype=np.int64)
    mask = (np.arange(n) % 3) != 0          # False every third: a null
    out = build(values, mask)
    assert out.to_pylist() == [int(v) if m else None
                               for v, m in zip(values, mask)]
    assert out.null_count == int((~mask).sum())
    out.validate(full=True)


def test_append_many_mixes_with_per_element_appends():
    """A bulk batch continues the existing cursors; it does not restart them."""
    @nb.njit
    def build(values, mask):
        b = apn.Int64Builder()
        b.append(99)
        b.append(None)
        b.append_many(values)
        b.append_many(values, mask)
        b.append(7)
        return b.finish()

    values = np.arange(5, dtype=np.int64)
    mask = np.array([True, False, True, True, False])
    out = build(values, mask)
    want = ([99, None] + values.tolist()
            + [int(v) if m else None for v, m in zip(values, mask)] + [7])
    assert out.to_pylist() == want
    assert out.null_count == 1 + int((~mask).sum())
    out.validate(full=True)


def test_append_many_nulls_fills_the_buffers():
    @nb.njit
    def build(n):
        b = apn.Int64Builder()
        b.append(1)
        b.append_many_nulls(n)
        return b.finish()

    out = build(13)
    assert out.to_pylist() == [1] + [None] * 13
    assert out.null_count == 13
    out.validate(full=True)


def test_append_many_refuses_a_flat_array_for_var_width():
    """A var-width bulk append takes another string array, not a value array."""
    @nb.njit
    def build(values):
        b = apn.StringBuilder()
        b.append_many(values)
        return b.finish()

    with pytest.raises(TypingError):
        build(np.arange(4, dtype=np.int64))


@pytest.mark.parametrize("n", [0, 1, 7, 8, 9, 37, 64])
def test_append_many_bool_packs_bits(n):
    """A bool buffer holds one bit per element; a flat copy would corrupt it.

    Getting this wrong stays in bounds and passes ``validate(full=True)``
    (the values are still valid booleans), so only comparing them catches it.
    """
    @nb.njit
    def build(values):
        b = apn.BoolBuilder()
        b.append_many(values)
        return b.finish()

    values = (np.arange(n) % 3) == 0
    out = build(values)
    assert out.to_pylist() == values.tolist()
    out.validate(full=True)


@pytest.mark.parametrize("prefix", [1, 3, 5, 7])
def test_append_many_bool_starts_mid_byte(prefix):
    """After ``prefix`` per-element appends the batch starts mid-byte."""
    @nb.njit
    def build(prefix, values):
        b = apn.BoolBuilder()
        for i in range(prefix):
            b.append(i % 2 == 0)
        b.append_many(values)
        return b.finish()

    values = (np.arange(20) % 3) == 0
    out = build(prefix, values)
    want = [i % 2 == 0 for i in range(prefix)] + values.tolist()
    assert out.to_pylist() == want
    out.validate(full=True)


def test_append_many_preserves_element_widths():
    """Every fixed-width type, at the lengths where a copy could drift."""
    @nb.njit
    def build(values):
        b = apn.Float64Builder()
        b.append_many(values)
        return b.finish()

    for n in (0, 1, 7, 8, 9, 37, 64):
        values = np.arange(n, dtype=np.float64) * 0.5
        out = build(values)
        assert out.to_pylist() == values.tolist()
        out.validate(full=True)


@pytest.mark.parametrize("builder_name,pa_type", [
    ("StringBuilder", pa.string()),
    ("LargeStringBuilder", pa.large_string()),
    ("BinaryBuilder", pa.binary()),
    ("LargeBinaryBuilder", pa.large_binary()),
])
def test_append_many_var_width_copies_a_whole_array(builder_name, pa_type):
    builder_cls = getattr(apn, builder_name)
    is_text = builder_name.endswith("StringBuilder")

    @nb.njit
    def build(values):
        b = builder_cls()
        b.append_many(values)
        return b.finish()

    for n in (0, 1, 7, 9, 37, 100):
        want = [None if i % 4 == 0 else
                (f"v{i}" if is_text else b"v%d" % i) for i in range(n)]
        source = pa.array(want, type=pa_type)
        out = build(source)
        assert out.to_pylist() == want
        assert out.null_count == source.null_count
        out.validate(full=True)


@pytest.mark.parametrize("builder_name,pa_type", [
    ("StringBuilder", pa.string()),
    ("LargeStringBuilder", pa.large_string()),
    ("BinaryBuilder", pa.binary()),
    ("LargeBinaryBuilder", pa.large_binary()),
])
def test_append_many_var_width_reads_a_slice(builder_name, pa_type):
    """A sliced source has a non-zero offset; the offsets must still rebase."""
    builder_cls = getattr(apn, builder_name)

    @nb.njit
    def build(values):
        b = builder_cls()
        b.append_many(values)
        return b.finish()

    source = pa.array(["aa", "bbb", None, "dddd", "ee"], type=pa_type)
    for piece in (source[1:4], source[2:], source[3:3]):
        out = build(piece)
        assert out.to_pylist() == piece.to_pylist()
        assert out.null_count == piece.null_count
        out.validate(full=True)


def test_append_many_var_width_continues_existing_values():
    """The offsets buffer already holds a leading offset; the batch appends."""
    @nb.njit
    def build(values):
        b = apn.StringBuilder()
        b.append(b"zz")
        b.append(None)
        b.append_many(values)
        return b.finish()

    values = pa.array(["a", None, "bb", "ccc"], type=pa.string())
    out = build(values)
    assert out.to_pylist() == ["zz", None] + values.to_pylist()
    assert out.null_count == 1 + values.null_count
    out.validate(full=True)


def test_append_many_var_width_packs_an_unaligned_bitmap():
    """Source and destination bits out of phase, across whole bytes."""
    @nb.njit
    def build(values):
        b = apn.StringBuilder()
        b.append(b"x")
        b.append(None)
        b.append_many(values)
        return b.finish()

    source = pa.array([None if i % 3 == 0 else str(i) for i in range(40)])
    piece = source[5:35]
    out = build(piece)
    assert out.to_pylist() == ["x", None] + piece.to_pylist()
    assert out.null_count == 1 + piece.null_count
    out.validate(full=True)


def test_append_many_var_width_rejects_a_mask():
    """A var-width array carries its own validity: a mask is not accepted."""
    @nb.njit
    def build(values, mask):
        b = apn.StringBuilder()
        b.append_many(values, mask)
        return b.finish()

    source = pa.array(["a", "b"], type=pa.string())
    with pytest.raises(TypingError):
        build(source, np.array([True, False]))


@pytest.mark.parametrize("values", [
    np.array([1, 2, 3], dtype=np.int8),        # narrower: read past the end
    np.array([1.0, 2.0]),                      # same width: bits misread
    np.arange(6, dtype=np.int64)[::2],         # strided: stride ignored
], ids=["int8", "float64", "strided"])
def test_append_many_refuses_values_it_would_misread(values):
    @nb.njit
    def build(values):
        b = apn.Int64Builder()
        b.append_many(values)
        return b.finish()

    with pytest.raises(TypingError):
        build(values)


def test_append_many_refuses_a_mask_of_another_length():
    @nb.njit
    def build(values, mask):
        b = apn.Int64Builder()
        b.append_many(values, mask)
        return b.finish()

    with pytest.raises(ValueError, match="differ in length"):
        build(np.arange(4, dtype=np.int64), np.array([True]))


def test_append_many_var_width_refuses_another_offset_width():
    @nb.njit
    def build(values):
        b = apn.StringBuilder()
        b.append_many(values)
        return b.finish()

    with pytest.raises(TypingError):
        build(pa.array(["a", "bb"], type=pa.large_string()))


def test_append_many_nulls_refuses_a_negative_count():
    @nb.njit
    def build(n):
        b = apn.Int64Builder()
        b.append(1)
        b.append_many_nulls(n)
        return b.finish()

    with pytest.raises(ValueError, match="must not be negative"):
        build(-1)


def test_append_many_nulls_bool():
    @nb.njit
    def build(n):
        b = apn.BoolBuilder()
        b.append(True)
        b.append_many_nulls(n)
        b.append(False)
        return b.finish()

    out = build(13)
    assert out.to_pylist() == [True] + [None] * 13 + [False]
    assert out.null_count == 13
    out.validate(full=True)


@pytest.mark.skipif(not sys.platform.startswith("linux"),
                    reason="caps the address space with RLIMIT_AS")
@pytest.mark.parametrize("generated", [False, True])
def test_failed_bulk_append_leaves_the_builder_unchanged(generated):
    """The validity grow fits, the data grow does not: neither may show.

    A builder held in a typed list outlives the failed call, so a batch
    written to one buffer before the other failed to grow would surface in
    ``finish()`` as an array longer than its data.
    """
    import resource
    from numba.typed import List

    @nb.njit
    def make():
        held = List()
        b = apn.Int64Builder()
        b.append(1)
        held.append(b)
        return held

    @nb.njit
    def kernel(i):
        return i, True

    @nb.njit
    def nulls(held, n):
        if generated:
            held[0].append_generated(n, kernel, ())
        else:
            held[0].append_many_nulls(n)

    @nb.njit
    def finish(held):
        return held[0].finish()

    nulls(make(), 1)                     # compile before capping memory
    finish(make())
    held = make()
    with open("/proc/self/status") as status:
        vm = 1024 * int(next(line for line in status
                             if line.startswith("VmSize")).split()[1])
    soft, hard = resource.getrlimit(resource.RLIMIT_AS)
    resource.setrlimit(resource.RLIMIT_AS, (vm + (4 << 30), hard))
    try:
        # validity: 512 MiB, fits; data: 32 GiB, does not
        with pytest.raises(pa.ArrowMemoryError):
            nulls(held, 1 << 31)
    finally:
        resource.setrlimit(resource.RLIMIT_AS, (soft, hard))

    out = finish(held)
    assert out.to_pylist() == [1]
    out.validate(full=True)


@pytest.mark.parametrize("builder_name", [
    "Int64Builder", "Float64Builder", "BoolBuilder"])
def test_append_with_a_validity_flag(builder_name):
    """``append(value, valid)`` builds a derived column without a branch."""
    builder_cls = getattr(apn, builder_name)

    if builder_name == "BoolBuilder":
        @nb.njit
        def derived(values):
            b = builder_cls()
            for i in range(len(values)):
                b.append(values[i] % 2 == 0, values[i] <= 5)
            return b.finish()

        def want(v):
            return v % 2 == 0
    else:
        @nb.njit
        def derived(values):
            b = builder_cls()
            for i in range(len(values)):
                b.append(values[i] * values[i], values[i] <= 5)
            return b.finish()

        def want(v):
            return v * v

    values = np.arange(20)
    out = derived(values)
    assert out.to_pylist() == [want(v) if v <= 5 else None for v in values]
    assert out.null_count == 14
    out.validate(full=True)


def test_append_with_a_flag_mixes_with_the_other_forms():
    @nb.njit
    def build():
        b = apn.Int64Builder()
        b.append(1)
        b.append(2, False)
        b.append(None)
        b.append(4, True)
        return b.finish()

    out = build()
    assert out.to_pylist() == [1, None, None, 4]
    assert out.null_count == 2
    out.validate(full=True)


@pytest.mark.parametrize("call", [
    lambda b: b.append(1, 1),              # the flag must be a boolean
    lambda b: b.append(None, True),        # a null has no value to flag
], ids=["int_flag", "none_value"])
def test_append_validity_flag_is_typed(call):
    append = nb.njit(call)

    @nb.njit
    def build():
        b = apn.Int64Builder()
        append(b)
        return b.finish()

    with pytest.raises(TypingError):
        build()


def test_append_validity_flag_is_fixed_width_only():
    @nb.njit
    def build():
        b = apn.StringBuilder()
        b.append(b"x", True)
        return b.finish()

    with pytest.raises(TypingError):
        build()


def test_bitmaps_are_right_in_reused_dirty_memory():
    """A bitmap built in freed memory full of ones must not let it show
    through: each bit write replaces its target bit.

    The system pool (glibc) hands freed blocks back with their old bytes,
    where the default pool does not. Whether a bitmap lands in one is up to
    the allocator, so the test tries 20 times.
    """
    @nb.njit
    def build(n):
        ints = apn.Int64Builder()
        bools = apn.BoolBuilder()
        for i in range(n):
            if i % 3 == 0:
                ints.append(None)
            else:
                ints.append(i)
            bools.append(i % 2 == 0, i % 5 != 0)
        return ints.finish(), bools.finish()

    n = 1000        # a bitmap this size lands in a dirtied block; 9 rows do not
    want_ints = [None if i % 3 == 0 else i for i in range(n)]
    want_bools = [None if i % 5 == 0 else i % 2 == 0 for i in range(n)]
    build(1)                                      # compile first
    previous = pa.default_memory_pool()
    pa.set_memory_pool(pa.system_memory_pool())
    try:
        for _ in range(20):
            dirty = [pa.allocate_buffer(size)
                     for size in range(64, 8192, 64) for _ in range(3)]
            for buf in dirty:
                memoryview(buf).cast("B")[:] = b"\xff" * buf.size
            del dirty, buf
            ints, bools = build(n)
            assert ints.to_pylist() == want_ints
            assert bools.to_pylist() == want_bools
    finally:
        pa.set_memory_pool(previous)


@pytest.mark.parametrize("builder_name,dtype", [
    ("Int8Builder", "int8"), ("Int16Builder", "int16"),
    ("Int32Builder", "int32"), ("Int64Builder", "int64"),
    ("UInt8Builder", "uint8"), ("UInt16Builder", "uint16"),
    ("UInt32Builder", "uint32"), ("UInt64Builder", "uint64"),
    ("Float32Builder", "float32"), ("Float64Builder", "float64"),
    ("BoolBuilder", "bool"),
])
def test_append_generated(builder_name, dtype):
    builder_cls = getattr(apn, builder_name)

    @nb.njit
    def kernel(i, values, limit):
        v = values[i]
        return v + v, v <= limit

    @nb.njit
    def build(values, prefix, limit):
        b = builder_cls()
        for _ in range(prefix):
            b.append(None)
        b.append_generated(len(values), kernel, (values, limit))
        b.append_generated(len(values), kernel, (values, limit))
        b.append(1)
        return b.finish()

    for n in (0, 1, 7, 8, 9, 17):
        # Strided inputs work because the kernel, not a raw memcpy, reads them.
        values = np.arange(n * 2).astype(dtype)[::2]
        for prefix in (0, 3, 8):
            for limit in (-1, 5, 1000):
                out = build(values, prefix, limit)
                expected = [None] * prefix
                for _ in range(2):
                    expected += [float(v) * 2 if v <= limit else None
                                 for v in values]
                expected += [1]
                if dtype == "bool":
                    expected = [bool(v) if v is not None else None
                                for v in expected]
                assert out.to_pylist() == expected
                out.validate(full=True)


def test_append_generated_failure_leaves_builder_usable():
    from numba.typed import List

    @nb.njit
    def kernel(i):
        if i == 10:
            raise ValueError("kernel failed")
        return i * i, i % 2 == 0

    @nb.njit
    def make():
        b = apn.Int64Builder()
        b.append(77)
        b.append(None)
        held = List()
        held.append(b)
        return held

    @nb.njit
    def fill(held, count):
        held[0].append_generated(count, kernel, ())

    @nb.njit
    def finish(held):
        b = held[0]
        b.append(88)
        return b.finish()

    for count, message in ((-1, "negative count"),
                           (1 << 62, "batch too large"),
                           (17, "kernel failed")):
        held = make()
        with pytest.raises(ValueError, match=message):
            fill(held, count)
        out = finish(held)
        assert out.to_pylist() == [77, None, 88]
        out.validate(full=True)


@pytest.mark.parametrize("kind", ["value", "flag", "var_width"])
def test_append_generated_rejects_invalid_kernel(kind):
    @nb.njit
    def bad_value(i):
        return b"x", True

    @nb.njit
    def bad_flag(i):
        return i, 1

    kernel = bad_value if kind != "flag" else bad_flag
    builder_cls = apn.StringBuilder if kind == "var_width" else apn.Int64Builder

    @nb.njit
    def build():
        b = builder_cls()
        b.append_generated(1, kernel, ())
        return b.finish()

    with pytest.raises(TypingError):
        build()


def test_append_generated_refuses_finished_builder():
    @nb.njit
    def kernel(i):
        return i, True

    @nb.njit
    def build(n):
        b = apn.Int64Builder()
        b.finish()
        b.append_generated(n, kernel, ())

    for n in (0, 1):
        with pytest.raises(RuntimeError, match="after finish"):
            build(n)


def test_append_generated_converts_explicit_kernel_arguments():
    signature = nb.types.Tuple((nb.int32, nb.boolean))(nb.int32, nb.int32)

    @nb.njit(signature)
    def kernel(i, offset):
        return i + offset, i % 2 == 0

    @nb.njit
    def build(offset):
        b = apn.Int16Builder()
        b.append_generated(9, kernel, (offset,))
        return b.finish()

    out = build(10)
    assert out.to_pylist() == [10, None, 12, None, 14, None, 16, None, 18]
    out.validate(full=True)


def test_append_generated_kernel_error_cleanup():
    @nb.njit
    def kernel(i, values):
        if i == 10:
            raise ValueError("kernel failed")
        return values[i] * values[i], True

    @nb.njit
    def fail(values):
        b = apn.Int64Builder()
        b.append_generated(17, kernel, (values,))
        return b.finish()

    @nb.njit
    def catch(values):
        b = apn.Int64Builder()
        b.append(77)
        try:
            b.append_generated(17, kernel, (values,))
        except Exception:
            b.append(88)
        return b.finish()

    values = np.arange(17)
    references = sys.getrefcount(values)
    with pytest.raises(ValueError, match="kernel failed"):
        fail(values)
    assert _grown(fail, values) < LEAK_LIMIT
    assert sys.getrefcount(values) == references
    out = catch(values)
    assert out.to_pylist() == [77, 88]
    out.validate(full=True)


@pytest.mark.parametrize("fail_at", [-1, 3, 10, 31])
def test_append_generated_preserves_aliased_input_side_effects(fail_at):
    @nb.njit
    def kernel(i, source, alias, fail_at):
        if i == fail_at:
            raise ValueError("stop")
        alias[i + 1] = source[i] + 1
        return source[i], i % 3 != 0

    @nb.njit
    def build(source, alias, fail_at):
        b = apn.Int64Builder()
        b.append(-1)
        try:
            b.append_generated(32, kernel, (source, alias, fail_at))
        except Exception:
            b.append(-2)
        return b.finish()

    values = np.zeros(33, dtype=np.int64)
    values[0] = 7
    out = build(values, values.view(), fail_at)
    count = 32 if fail_at == -1 else fail_at
    assert values.tolist() == list(range(7, 8 + count)) + [0] * (32 - count)
    expected = ([-1] + [7 + i if i % 3 else None for i in range(32)]
                if fail_at == -1 else [-1, -2])
    assert out.to_pylist() == expected
    out.validate(full=True)


def test_append_generated_preserves_kernel_negative_indexing():
    @nb.njit
    def kernel(i, values):
        return values[i - 1] * 2, values[i] % 3 != 1

    @nb.njit
    def build(values):
        b = apn.Int64Builder()
        b.append(99)
        b.append_generated(len(values), kernel, (values,))
        return b.finish()

    values = np.arange(35)
    out = build(values)
    assert out.to_pylist() == [99] + [
        int(values[i - 1] * 2) if values[i] % 3 != 1 else None
        for i in range(len(values))]
    out.validate(full=True)


def test_append_generated_reads_previous_generated_array():
    @nb.njit
    def kernel(i, values):
        v = values[i]
        if v is None:
            return 0, False
        return v * 2, v % 3 != 0

    @nb.njit
    def build(values):
        first = apn.Int64Builder()
        first.append_generated(len(values), kernel, (values,))
        intermediate = first.finish()
        second = apn.Int64Builder()
        second.append_generated(len(intermediate), kernel, (intermediate,))
        return second.finish()

    values = np.arange(35)
    out = build(values)
    assert out.to_pylist() == [int(v) * 4 if v % 3 else None for v in values]
    out.validate(full=True)


@pytest.mark.parametrize("prefix", [0, 3])
def test_append_generated_preserves_all_bitmap_bytes(prefix):
    @nb.njit
    def kernel(i, patterns):
        return i, (patterns[i // 8] & (1 << (i % 8))) != 0

    @nb.njit
    def build(patterns, prefix):
        b = apn.Int64Builder()
        for _ in range(prefix):
            b.append(None)
        b.append_generated(len(patterns) * 8, kernel, (patterns,))
        return b.finish()

    patterns = np.arange(256, dtype=np.uint8)
    out = build(patterns, prefix)
    expected = [None] * prefix + [
        i if int(patterns[i // 8]) & (1 << (i % 8)) else None
        for i in range(len(patterns) * 8)]
    assert out.to_pylist() == expected
    assert out.null_count == expected.count(None)
    out.validate(full=True)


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
