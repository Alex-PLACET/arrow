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

#pragma once

#include <memory>
#include <mutex>

#include "arrow/flight/type_fwd.h"
#include "arrow/flight/types.h"
#include "arrow/ipc/options.h"
#include "arrow/type_fwd.h"
#include "arrow/util/future.h"

namespace arrow::flight {

/// \defgroup flight-async Async Flight Types
/// Common types used for asynchronous Flight APIs.
/// @{

/// \brief Non-templated state for an async RPC.
class ARROW_FLIGHT_EXPORT AsyncListenerBase {
 public:
  AsyncListenerBase();
  virtual ~AsyncListenerBase();

  /// \brief Request cancellation of the RPC.
  ///
  /// The RPC is not cancelled until AsyncListener::OnFinish is called.
  /// Non-blocking, and may be called from any thread, including from inside a
  /// callback. The call then finishes without another request or server
  /// message: OnFinish reports Cancelled unless the call had already ended.
  /// A callback that is already running still completes. Does nothing once
  /// the call has finished.
  void TryCancel();

 protected:
  /// \brief Request another message from the transport.
  Status RequestNextImpl();

 private:
  friend class arrow::flight::internal::ClientTransport;

  /// Guards rpc_state_. It may be held while calling into the AsyncRpc;
  /// transports never take it (via SetAsyncRpc/ReleaseAsyncRpc) while
  /// holding their own lock or from inside a user callback.
  std::mutex rpc_mutex_;

  /// Transport-specific state for this RPC.  Transport
  /// implementations may store and retrieve state here via
  /// ClientTransport::SetAsyncRpc and ClientTransport::GetAsyncRpc.
  std::unique_ptr<internal::AsyncRpc> rpc_state_;
};

/// \brief The write side of a DoPut or DoExchange: the messages this side sends.
/// Await each returned future before writing again.
class ARROW_FLIGHT_EXPORT AsyncFlightMessageWriter {
 public:
  virtual ~AsyncFlightMessageWriter();

  /// \brief Start the writer with the schema of the messages it will write.
  /// Must be called before any record batch is written.
  /// \param schema The schema of the messages to be written.
  /// \return A future that completes once the writer is ready to accept messages.
  virtual arrow::Future<> BeginAsync(std::shared_ptr<Schema> schema) = 0;

  /// \brief Write one record batch.
  /// \param batch The record batch to write.
  /// \return A future that completes once the batch has been written.
  virtual arrow::Future<> WriteRecordBatchAsync(const RecordBatch& batch) = 0;

  /// \brief Write one application-metadata-only message.
  /// \param app_metadata The application metadata to write.
  /// \return A future that completes once the metadata has been written.
  virtual arrow::Future<> WriteMetadataAsync(std::shared_ptr<Buffer> app_metadata) = 0;

  /// \brief Write one record batch with application metadata attached.
  /// \param batch The record batch to write.
  /// \param app_metadata The application metadata to attach.
  /// \return A future that completes once the batch and metadata have been written.
  virtual arrow::Future<> WriteWithMetadataAsync(
      const RecordBatch& batch, std::shared_ptr<Buffer> app_metadata) = 0;

  /// \brief Finish the write side: end the IPC stream.
  ///
  /// Call once after the last message.
  /// \return A future that completes once the write side has been closed.
  virtual arrow::Future<> CloseAsync() = 0;
};

/// \brief Callbacks for results from async RPCs.
///
/// A single listener may not be used for multiple concurrent RPC
/// calls.  The application MUST hold the listener alive until
/// OnFinish() is called and has finished.
template <typename T>
class ARROW_FLIGHT_EXPORT AsyncListener : public AsyncListenerBase {
 public:
  /// \brief Get the next server result.
  ///
  /// This will never be called concurrently with itself or OnFinish.
  virtual void OnNext(T message) = 0;
  /// \brief Get the final status.
  ///
  /// This will never be called concurrently with itself or OnNext.  For unary
  /// calls, if the error comes from the remote server, then a
  /// TransportStatusDetail will be attached; otherwise, the error is generated
  /// by the client-side transport and will not have a TransportStatusDetail.
  /// Streaming listeners document their statuses themselves.
  virtual void OnFinish(Status status) = 0;
};

/// \brief Callbacks for an async DoPut.
///
/// writer() sends the upload, OnNext() receives each PutResult's app_metadata
/// as the server sends it (unpaced), and OnFinish() reports the final status.
/// The call ends once writer()->CloseAsync() completes and the server finishes,
/// or on TryCancel().
class ARROW_FLIGHT_EXPORT AsyncFlightPutListener
    : public AsyncListener<std::shared_ptr<Buffer>> {
 public:
  /// \brief The upload writer, null until DoPutAsync() and usable until OnFinish().
  const std::shared_ptr<AsyncFlightMessageWriter>& writer() const { return writer_; }

 private:
  friend class FlightClient;
  std::shared_ptr<AsyncFlightMessageWriter> writer_;
};

/// \brief A listener whose messages are requested one at a time.
///
/// Nothing is read until RequestNext(). Each accepted request is answered by
/// exactly one OnNext() or by OnFinish(). The end of the stream is
/// OnFinish(Status::OK()), not an empty message.
///
/// Callbacks run on gRPC threads, one at a time and never nested, and may run
/// before the call's entry point or RequestNext() returns. They must return
/// promptly, must not wait for another callback of this listener, and must not
/// throw. RequestNext() and TryCancel() may be called from any thread once the
/// call's entry point has returned or a callback has run, including from inside
/// a callback. The transport keeps the listener alive until OnFinish() has
/// returned; a thread calling RequestNext() or TryCancel() must hold its own
/// reference.
///
/// OnFinish() receives the status the synchronous reader would return for a
/// server error. After TryCancel() it is Cancelled, with a FlightStatusDetail
/// of FlightStatusCode::Cancelled. Once FlightCallOptions::timeout passes, even
/// with no read requested, it is IOError with a FlightStatusDetail of
/// FlightStatusCode::TimedOut. Either way, messages not yet delivered are
/// dropped. A stream that is neither read to the end nor cancelled stays open:
/// call TryCancel() to abandon it.
template <typename T>
class AsyncStreamListener : public AsyncListener<T> {
 public:
  /// \brief Request the next message.
  ///
  /// Returns Invalid, leaving any pending request untouched, if a request is
  /// already pending, once the stream has ended or was cancelled, or when no
  /// call is in progress.
  Status RequestNext() { return this->RequestNextImpl(); }
};

/// \brief Callbacks for an async DoGet, paced as described for
/// AsyncStreamListener.
///
/// Each accepted request is answered by exactly one OnNext() (a record batch, a
/// metadata-only chunk with data == nullptr, or both) or by OnFinish().
/// OnSchema() reports the schema once, from inside the read that reaches it,
/// before any batch and before a schema-only stream finishes; the request stays
/// pending. The schema message's own app_metadata, if any, is the next
/// metadata-only chunk. Dictionary messages are read along with the batch that
/// needs them: one without app_metadata never answers a request.
///
/// Read-ahead: one FlightData message is read at a time, but one request may
/// read several (the schema, dictionaries), dictionaries are held until their
/// batch arrives, and gRPC buffers incoming bytes up to its flow-control
/// window whether or not a read is requested.
class ARROW_FLIGHT_EXPORT AsyncFlightStreamListener
    : public AsyncStreamListener<FlightStreamChunk> {
 public:
  /// \brief Called once with the stream's schema. Does nothing by default.
  virtual void OnSchema(std::shared_ptr<Schema> schema) {}
};

/// \brief Callbacks for an async DoExchange.
///
/// Reads are paced like DoGet. An exchange may carry only metadata, without a
/// schema.
class ARROW_FLIGHT_EXPORT AsyncFlightExchangeListener : public AsyncFlightStreamListener {
 public:
  /// \brief The exchange writer, null until DoExchangeAsync() and usable until
  /// OnFinish().
  const std::shared_ptr<AsyncFlightMessageWriter>& writer() const { return writer_; }

 private:
  friend class FlightClient;
  std::shared_ptr<AsyncFlightMessageWriter> writer_;
};

/// @}

}  // namespace arrow::flight
