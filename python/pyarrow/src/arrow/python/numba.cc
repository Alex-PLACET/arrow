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
#include <cstring>

#include "arrow/array/array_base.h"
#include "arrow/array/data.h"
#include "arrow/array/validate.h"
#include "arrow/buffer.h"
#include "arrow/c/bridge.h"
#include "arrow/c/helpers.h"
#include "arrow/status.h"
#include "arrow/type.h"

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
// then not dereferenceable, and the caller raises ``TypeError``.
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
  const bool has_bitmap = !data.buffers.empty() && data.buffers[0];
  out->null_count =
      (has_bitmap || data.type->id() == arrow::Type::NA) ? data.GetNullCount() : 0;
  out->offset = data.offset;
  out->n_buffers = n_buffers;
  out->buffers = buffers;
  // release, children, dictionary and private_data stay null
  return true;
}

using arrow::ResizableBuffer;

ResizableBuffer* Get(PyArrow_PoolBufferPtr pool) {
  return static_cast<ResizableBuffer*>(pool->buffer);
}

// Take the buffer out of *pool* and free the wrapper.
std::shared_ptr<arrow::Buffer> Take(PyArrow_PoolBufferPtr pool) {
  std::shared_ptr<arrow::Buffer> buffer(Get(pool));
  delete pool;
  return buffer;
}

int32_t Sync(PyArrow_PoolBufferPtr pool, const arrow::Status& status) {
  int32_t code = arrow::py::internal::check_status(status);
  if (code >= 0) {
    pool->data = Get(pool)->mutable_data();
    pool->capacity = Get(pool)->capacity();
  }
  return code;
}

}  // namespace

PyArrow_PoolBufferPtr PyArrow_AllocatePoolBuffer(int64_t size) {
  using namespace arrow;
  // Will raise an exception and returning a null unique_ptr on error
  auto buffer = py::GetResultValue(AllocateResizableBuffer(size));
  if (!buffer) return nullptr;
  auto pool = new PyArrow_PoolBuffer{nullptr, 0, buffer.release()};
  Sync(pool, Status::OK());
  return pool;
}

int32_t PyArrow_PoolBufferReserve(PyArrow_PoolBufferPtr pool, int64_t capacity) {
  return Sync(pool, Get(pool)->Reserve(capacity));
}

int32_t PyArrow_PoolBufferResizeExactly(PyArrow_PoolBufferPtr pool, int64_t size) {
  return Sync(pool, Get(pool)->Resize(size, /*shrink_to_fit=*/true));
}

void PyArrow_PoolBufferDestroy(PyArrow_PoolBufferPtr pool) { Take(pool); }

int32_t PyArrow_MakeAndExportArray(int32_t type_id, int64_t length, int64_t null_count,
                                   int32_t num_buffers,
                                   PyArrow_PoolBufferPtr* buffer_ptrs, ArrowArray* out) {
  using namespace arrow;
  // owned from here: on any error below they are freed with the vector
  BufferVector buffers(num_buffers);
  for (int32_t i = 0; i < num_buffers; ++i) {
    buffers[i] = Take(buffer_ptrs[i]);
  }
  return py::internal::check_status([&]() -> Status {
    ARROW_ASSIGN_OR_RAISE(auto type, type_singleton(static_cast<Type::type>(type_id)));
    auto data = ArrayData::Make(std::move(type), length, std::move(buffers), null_count);
    RETURN_NOT_OK(internal::ValidateArray(*data));
    return ExportArray(std::move(data), out);
  }());
}

void PyArrow_ReleaseArray(ArrowArray* array) { ArrowArrayRelease(array); }

int32_t PyArrow_BorrowArray(PyObject* obj, int32_t n_buffers, ArrowArray* out,
                            const void** buffers) {
  using namespace arrow;
  std::memset(out, 0, sizeof(*out));
  if (py::is_array(obj)) {
    auto array = py::GetResultValue(py::unwrap_array(obj));
    if (!BorrowOne(*array->data(), out, buffers, n_buffers)) {
      return NonCpuError();
    }
    return 1;
  }
  return 0;
}
