// Licensed to the Apache Software Foundation (ASF) under one
// or more contributor license agreements.  See the NOTICE file
// distributed with this work for additional information
// regarding copyright ownership.  The ASF licenses this file
// to you under the Apache License, Version 2.0 (the
// "License"); you may not use this file except in compliance
// with the License.  You may obtain a copy of the License at
//
//   http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing,
// software distributed under the License is distributed on an
// "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
// KIND, either express or implied.  See the License for the
// specific language governing permissions and limitations
// under the License.

#include "arrow/python/numba.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>

#include "arrow/array/array_base.h"
#include "arrow/array/data.h"
#include "arrow/array/util.h"
#include "arrow/array/validate.h"
#include "arrow/buffer.h"
#include "arrow/c/bridge.h"
#include "arrow/c/helpers.h"
#include "arrow/status.h"
#include "arrow/table.h"
#include "arrow/type.h"
#include "arrow/util/macros.h"

#include "arrow/python/common.h"
#include "arrow/python/pyarrow.h"

namespace {

// What the compiled code reads where Arrow has no buffer: a word of zeros.
// A dense array leaves its validity slot null, and the null test loads that
// word unconditionally (see _safe_buffers_ll).
alignas(8) const unsigned char kZeroBuffer[8] = {};

// One array's buffers into the caller's word array. The compiled code reads
// the validity, offsets and data pointers by index; a missing slot points at
// the zero word, and a producer that exported fewer buffers cannot make it
// read past the copy. False when a buffer is not CPU-resident: ``data()`` is
// then not dereferenceable, and the caller must use the exporting path.
bool BorrowBuffers(const arrow::ArrayData& data, int32_t n_buffers, const void** out) {
  const int64_t available = static_cast<int64_t>(data.buffers.size());
  const int64_t count = std::min<int64_t>(available, n_buffers);
  for (int64_t i = 0; i < count; ++i) {
    const auto& buffer = data.buffers[i];
    if (!buffer) {
      out[i] = kZeroBuffer;
      continue;
    }
    if (!buffer->is_cpu()) {
      return false;
    }
    out[i] = buffer->data();
  }
  for (int64_t i = count; i < n_buffers; ++i) {
    out[i] = kZeroBuffer;
  }
  return true;
}

// The compiled code dereferences buffers on the CPU; an array that is not
// CPU-resident must not be borrowed (the exporting path never was a copy, but
// ``data()`` would be null, so reading it would crash).
int32_t NonCpuError() {
  PyErr_SetString(PyExc_TypeError, "cannot read a non-CPU Arrow array in compiled code");
  return -1;
}

// A descriptor that borrows the buffers: no release callback, so the compiled
// cleanup's ArrowArrayRelease is a no-op. The Python argument owns the data
// for the whole call. False for a non-CPU array (see ``BorrowBuffers``).
bool BorrowOne(const arrow::ArrayData& data, struct ArrowArray* out, const void** buffers,
               int32_t n_buffers) {
  std::memset(out, 0, sizeof(*out));
  if (!BorrowBuffers(data, n_buffers, buffers)) {
    return false;
  }
  out->length = data.length;
  // no validity bitmap means no nulls: a producer may leave null_count -1
  // (or stale), and the compiled null test must not read past the zero word
  out->null_count = (!data.buffers.empty() && data.buffers[0]) ? data.GetNullCount() : 0;
  out->offset = data.offset;
  out->n_buffers = n_buffers;
  out->buffers = buffers;
  // release, children, dictionary and private_data stay null
  return true;
}

int32_t BorrowChunks(const arrow::ChunkedArray& column, int32_t n_buffers,
                     struct ArrowArray** out_chunks, int64_t** out_starts, int64_t* out_n,
                     int64_t* out_length) {
  const int64_t n = column.num_chunks();
  const size_t struct_bytes = static_cast<size_t>(n) * sizeof(ArrowArray);
  const size_t starts_bytes = static_cast<size_t>(n) * sizeof(int64_t);
  const size_t copies_bytes =
      static_cast<size_t>(n) * static_cast<size_t>(n_buffers) * sizeof(void*);
  // the +1 keeps malloc(0) out of the picture for an empty column
  auto* block = static_cast<unsigned char*>(
      std::malloc(struct_bytes + starts_bytes + copies_bytes + 1));
  if (block == nullptr) {
    PyErr_NoMemory();
    return -1;
  }
  auto* chunks = reinterpret_cast<struct ArrowArray*>(block);
  auto* starts = reinterpret_cast<int64_t*>(block + struct_bytes);
  auto* copies = reinterpret_cast<const void**>(block + struct_bytes + starts_bytes);
  int64_t total = 0;
  for (int64_t k = 0; k < n; ++k) {
    const auto& data = *column.chunk(k)->data();
    starts[k] = total;
    total += data.length;
    if (!BorrowOne(data, chunks + k, copies + k * n_buffers, n_buffers)) {
      std::free(block);
      return NonCpuError();
    }
  }
  *out_chunks = chunks;
  *out_starts = starts;
  *out_n = n;
  *out_length = total;
  return 1;
}

// A column read as one array: a ``ChunkedArray`` or ``Table`` of at most one
// chunk (more than that is typed as the chunked path), or an empty column.
int32_t BorrowColumn(const arrow::ChunkedArray& column, int32_t n_buffers,
                     struct ArrowArray* out, const void** buffers) {
  if (column.num_chunks() > 1) {
    return 0;  // the generic path reads its first chunk
  }
  if (column.num_chunks() == 0) {
    for (int32_t i = 0; i < n_buffers; ++i) {
      buffers[i] = kZeroBuffer;
    }
    std::memset(out, 0, sizeof(*out));
    out->n_buffers = n_buffers;
    out->buffers = buffers;
    return 1;
  }
  if (!BorrowOne(*column.chunk(0)->data(), out, buffers, n_buffers)) {
    return NonCpuError();
  }
  return 1;
}
}  // namespace

namespace arrow::py::internal {
namespace {

static_assert(sizeof(std::unique_ptr<ResizableBuffer>) == sizeof(ResizableBuffer*));

class DummyBuffer : public ResizableBuffer {
 public:
  DummyBuffer() : ResizableBuffer(nullptr, 0) {}

  Status Resize(const int64_t new_size, bool shrink_to_fit) override {
    return Status::OK();
  }

  Status Reserve(const int64_t new_capacity) override { return Status::OK(); }

  PyArrow_PoolBufferMeta GetInstanceMeta() const {
    // HACK because we are not able to call offsetof on a protected member field.
#define CUSTOM_OFFSETOF(_member)                                          \
  static_cast<int32_t>(reinterpret_cast<const uint8_t*>(&this->_member) - \
                       reinterpret_cast<const uint8_t*>(this))

    return PyArrow_PoolBufferMeta{
        .offset_of_data = CUSTOM_OFFSETOF(data_),
        .offset_of_size = CUSTOM_OFFSETOF(size_),
        .offset_of_capacity = CUSTOM_OFFSETOF(capacity_),
    };

#undef CUSTOM_OFFSETOF
  }

  static PyArrow_PoolBufferMeta GetMeta() {
    static const auto meta = DummyBuffer().GetInstanceMeta();
    return meta;
  }
};

}  // namespace
}  // namespace arrow::py::internal

void PyArrow_GetPoolBufferMeta(PyArrow_PoolBufferMeta* out) {
  using namespace arrow;
  *out = py::internal::DummyBuffer::GetMeta();
}

PyArrow_PoolBufferPtr PyArrow_AllocatePoolBuffer(int64_t size) {
  using namespace arrow;
  // Will raise an exception and returning a null unique_ptr on error
  auto buffer = py::GetResultValue(AllocateResizableBuffer(size));
  return reinterpret_cast<PyArrow_PoolBufferPtr>(buffer.release());
}

int32_t PyArrow_PoolBufferReserve(PyArrow_PoolBufferPtr buf_ptr, int64_t capacity) {
  using namespace arrow;
  auto buf = reinterpret_cast<ResizableBuffer*>(buf_ptr);
  return py::internal::check_status(buf->Reserve(capacity));
}

int32_t PyArrow_PoolBufferResizeExactly(PyArrow_PoolBufferPtr buf_ptr, int64_t size) {
  using namespace arrow;
  auto buf = reinterpret_cast<ResizableBuffer*>(buf_ptr);
  return py::internal::check_status(buf->Resize(size, /*shrink_to_fit=*/true));
}

void PyArrow_PoolBufferDestroy(PyArrow_PoolBufferPtr buf_ptr) {
  using namespace arrow;
  auto to_destroy =
      std::unique_ptr<ResizableBuffer>(reinterpret_cast<ResizableBuffer*>(buf_ptr));
  ARROW_UNUSED(to_destroy);
}

int32_t PyArrow_MakeAndExportArray(int32_t type_id, int64_t length, int64_t null_count,
                                   int32_t num_buffers,
                                   PyArrow_PoolBufferPtr* buffer_ptrs, ArrowArray* out) {
  using namespace arrow;
  // owned from here: on any error below they are freed with the vector
  BufferVector buffers(num_buffers);
  for (int32_t i = 0; i < num_buffers; ++i) {
    if (buffer_ptrs[i] != nullptr) {
      auto buf = reinterpret_cast<ResizableBuffer*>(buffer_ptrs[i]);
      buffers[i] = std::shared_ptr(std::unique_ptr<ResizableBuffer>(buf));
    }
  }
  return py::internal::check_status([&]() -> Status {
    ARROW_ASSIGN_OR_RAISE(auto type, type_singleton(static_cast<Type::type>(type_id)));
    auto data = ArrayData::Make(std::move(type), length, std::move(buffers), null_count);
    // buffer sizes against the length: catches a builder whose buffers
    // disagree
    RETURN_NOT_OK(internal::ValidateArray(*data));
    return ExportArray(std::move(data), out);
  }());
}

void PyArrow_ReleaseArray(ArrowArray* array) { ArrowArrayRelease(array); }

int32_t PyArrow_BorrowArray(PyObject* obj, int32_t n_buffers, ArrowArray* out,
                            const void** buffers) {
  using namespace arrow;
  std::memset(out, 0, sizeof(*out));
  // A built array or an explicit pa.Array: its buffers outlive the call.
  if (py::is_array(obj)) {
    auto array = py::GetResultValue(py::unwrap_array(obj));
    if (!BorrowOne(*array->data(), out, buffers, n_buffers)) {
      return NonCpuError();
    }
    return 1;
  }
  if (py::is_chunked_array(obj)) {
    return BorrowColumn(*py::GetResultValue(py::unwrap_chunked_array(obj)), n_buffers,
                        out, buffers);
  }
  if (py::is_table(obj)) {
    auto table = py::GetResultValue(py::unwrap_table(obj));
    if (table->num_columns() == 0) {
      return 0;
    }
    return BorrowColumn(*table->column(0), n_buffers, out, buffers);
  }
  return 0;  // a generic producer: the caller keeps the ownership path
}

void PyArrow_FreeBorrowedChunks(ArrowArray* chunks) { std::free(chunks); }

int32_t PyArrow_BorrowChunks(PyObject* obj, int32_t n_buffers, ArrowArray** out_chunks,
                             int64_t** out_starts, int64_t* out_n, int64_t* out_length) {
  using namespace arrow;
  *out_chunks = nullptr;
  *out_starts = nullptr;
  *out_n = 0;
  *out_length = 0;
  // Every chunk's data stays alive in *obj*; the descriptors borrow it.
  if (py::is_chunked_array(obj)) {
    auto column = py::GetResultValue(py::unwrap_chunked_array(obj));
    return BorrowChunks(*column, n_buffers, out_chunks, out_starts, out_n, out_length);
  }
  if (py::is_table(obj)) {
    auto table = py::GetResultValue(py::unwrap_table(obj));
    if (table->num_columns() == 0) {
      return 0;
    }
    return BorrowChunks(*table->column(0), n_buffers, out_chunks, out_starts, out_n,
                        out_length);
  }
  return 0;
}
