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

#include "arrow/flight/transport/grpc/grpc_client.h"

#include <chrono>
#include <condition_variable>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <sstream>
#include <string>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <utility>

#include "arrow/flight/transport/grpc/customize_grpc.h"

#include <grpcpp/alarm.h>
#include <grpcpp/grpcpp.h>
#include <grpcpp/support/client_callback.h>
#if defined(GRPC_NAMESPACE_FOR_TLS_CREDENTIALS_OPTIONS)
#  include <grpcpp/security/tls_credentials_options.h>
#endif

#include <grpc/grpc_security_constants.h>

#include "arrow/buffer.h"
#include "arrow/device.h"
#include "arrow/result.h"
#include "arrow/status.h"
#include "arrow/util/base64.h"
#include "arrow/util/logging_internal.h"
#include "arrow/util/string.h"
#include "arrow/util/uri.h"

#include "arrow/flight/client.h"
#include "arrow/flight/client_auth.h"
#include "arrow/flight/client_middleware.h"
#include "arrow/flight/cookie_internal.h"
#include "arrow/flight/flight_data_decoder.h"
#include "arrow/flight/middleware.h"
#include "arrow/flight/serialization_internal.h"
#include "arrow/flight/transport.h"
#include "arrow/flight/transport/grpc/serialization_internal.h"
#include "arrow/flight/transport/grpc/util_internal.h"
#include "arrow/flight/types.h"
#include "arrow/flight/types_async.h"

namespace arrow {

namespace flight {
namespace transport {
namespace grpc {

namespace {
namespace pb = arrow::flight::protocol;

struct ClientRpc {
  ::grpc::ClientContext context;

  explicit ClientRpc(const FlightCallOptions& options) {
    if (options.timeout.count() >= 0) {
      std::chrono::system_clock::time_point deadline =
          std::chrono::time_point_cast<std::chrono::system_clock::time_point::duration>(
              std::chrono::system_clock::now() + options.timeout);
      context.set_deadline(deadline);
    }
    for (auto header : options.headers) {
      context.AddMetadata(header.first, header.second);
    }
  }

  /// \brief Add an auth token via an auth handler
  Status SetToken(ClientAuthHandler* auth_handler) {
    if (auth_handler) {
      std::string token;
      RETURN_NOT_OK(auth_handler->GetToken(&token));
      context.AddMetadata(kGrpcAuthHeader, token);
    }
    return Status::OK();
  }
};

class GrpcAddClientHeaders : public AddCallHeaders {
 public:
  explicit GrpcAddClientHeaders(std::multimap<::grpc::string, ::grpc::string>* metadata)
      : metadata_(metadata) {}
  ~GrpcAddClientHeaders() override = default;

  void AddHeader(const std::string& key, const std::string& value) override {
    metadata_->insert(std::make_pair(key, value));
  }

 private:
  std::multimap<::grpc::string, ::grpc::string>* metadata_;
};

class GrpcClientInterceptorAdapter : public ::grpc::experimental::Interceptor {
 public:
  explicit GrpcClientInterceptorAdapter(
      std::vector<std::unique_ptr<ClientMiddleware>> middleware)
      : middleware_(std::move(middleware)) {}

  void Intercept(::grpc::experimental::InterceptorBatchMethods* methods) override {
    using InterceptionHookPoints = ::grpc::experimental::InterceptionHookPoints;
    if (methods->QueryInterceptionHookPoint(
            InterceptionHookPoints::PRE_SEND_INITIAL_METADATA)) {
      GrpcAddClientHeaders add_headers(methods->GetSendInitialMetadata());
      for (const auto& middleware : middleware_) {
        middleware->SendingHeaders(&add_headers);
      }
    }

    if (methods->QueryInterceptionHookPoint(
            InterceptionHookPoints::POST_RECV_INITIAL_METADATA)) {
      if (!methods->GetRecvInitialMetadata()->empty()) {
        ReceivedHeaders(*methods->GetRecvInitialMetadata());
      }
    }

    if (methods->QueryInterceptionHookPoint(InterceptionHookPoints::POST_RECV_STATUS)) {
      DCHECK_NE(nullptr, methods->GetRecvStatus());
      DCHECK_NE(nullptr, methods->GetRecvTrailingMetadata());
      ReceivedHeaders(*methods->GetRecvTrailingMetadata());
      const Status status = FromGrpcStatus(*methods->GetRecvStatus());
      for (const auto& middleware : middleware_) {
        middleware->CallCompleted(status);
      }
    }

    methods->Proceed();
  }

 private:
  void ReceivedHeaders(
      const std::multimap<::grpc::string_ref, ::grpc::string_ref>& metadata) {
    CallHeaders headers;
    for (const auto& entry : metadata) {
      headers.insert({std::string_view(entry.first.data(), entry.first.length()),
                      std::string_view(entry.second.data(), entry.second.length())});
    }
    for (const auto& middleware : middleware_) {
      middleware->ReceivedHeaders(headers);
    }
  }

  std::vector<std::unique_ptr<ClientMiddleware>> middleware_;
};

class GrpcClientInterceptorAdapterFactory
    : public ::grpc::experimental::ClientInterceptorFactoryInterface {
 public:
  explicit GrpcClientInterceptorAdapterFactory(
      std::vector<std::shared_ptr<ClientMiddlewareFactory>> middleware)
      : middleware_(std::move(middleware)) {}

  ::grpc::experimental::Interceptor* CreateClientInterceptor(
      ::grpc::experimental::ClientRpcInfo* info) override {
    std::vector<std::unique_ptr<ClientMiddleware>> middleware;

    FlightMethod flight_method = FlightMethod::Invalid;
    std::string_view method(info->method());
    if (method.ends_with("/Handshake")) {
      flight_method = FlightMethod::Handshake;
    } else if (method.ends_with("/ListFlights")) {
      flight_method = FlightMethod::ListFlights;
    } else if (method.ends_with("/GetFlightInfo")) {
      flight_method = FlightMethod::GetFlightInfo;
    } else if (method.ends_with("/PollFlightInfo")) {
      flight_method = FlightMethod::PollFlightInfo;
    } else if (method.ends_with("/GetSchema")) {
      flight_method = FlightMethod::GetSchema;
    } else if (method.ends_with("/DoGet")) {
      flight_method = FlightMethod::DoGet;
    } else if (method.ends_with("/DoPut")) {
      flight_method = FlightMethod::DoPut;
    } else if (method.ends_with("/DoExchange")) {
      flight_method = FlightMethod::DoExchange;
    } else if (method.ends_with("/DoAction")) {
      flight_method = FlightMethod::DoAction;
    } else if (method.ends_with("/ListActions")) {
      flight_method = FlightMethod::ListActions;
    } else {
      ARROW_LOG(WARNING) << "Unknown Flight method: " << info->method();
      flight_method = FlightMethod::Invalid;
    }

    const CallInfo flight_info{flight_method};
    for (auto& factory : middleware_) {
      std::unique_ptr<ClientMiddleware> instance;
      factory->StartCall(flight_info, &instance);
      if (instance) {
        middleware.push_back(std::move(instance));
      }
    }
    return new GrpcClientInterceptorAdapter(std::move(middleware));
  }

 private:
  std::vector<std::shared_ptr<ClientMiddlewareFactory>> middleware_;
};

/// \brief A Handshake stream that calls Finish() at most once.
///
/// gRPC aborts the process if Finish() is called twice on the same call.
class GrpcClientHandshakeStream {
 public:
  explicit GrpcClientHandshakeStream(
      std::shared_ptr<
          ::grpc::ClientReaderWriter<pb::HandshakeRequest, pb::HandshakeResponse>>
          stream)
      : stream_(std::move(stream)) {}

  bool finished() const { return finished_; }

  bool Write(const pb::HandshakeRequest& request) {
    return !finished_ && stream_->Write(request);
  }

  bool Read(pb::HandshakeResponse* response) {
    return !finished_ && stream_->Read(response);
  }

  bool WritesDone() { return !finished_ && stream_->WritesDone(); }

  const ::grpc::Status& Finish() {
    if (!finished_) {
      status_ = stream_->Finish();
      finished_ = true;
    }
    return status_;
  }

 private:
  std::shared_ptr<::grpc::ClientReaderWriter<pb::HandshakeRequest, pb::HandshakeResponse>>
      stream_;
  bool finished_ = false;
  ::grpc::Status status_;
};

class GrpcClientAuthSender : public ClientAuthSender {
 public:
  explicit GrpcClientAuthSender(GrpcClientHandshakeStream* stream) : stream_(stream) {}

  Status Write(const std::string& token) override {
    pb::HandshakeRequest response;
    response.set_payload(token);
    if (stream_->Write(response)) {
      return Status::OK();
    }
    return FromGrpcStatus(stream_->Finish());
  }

 private:
  GrpcClientHandshakeStream* stream_;
};

class GrpcClientAuthReader : public ClientAuthReader {
 public:
  explicit GrpcClientAuthReader(GrpcClientHandshakeStream* stream) : stream_(stream) {}

  Status Read(std::string* token) override {
    pb::HandshakeResponse request;
    if (stream_->Read(&request)) {
      *token = std::move(*request.mutable_payload());
      return Status::OK();
    }
    return FromGrpcStatus(stream_->Finish());
  }

 private:
  GrpcClientHandshakeStream* stream_;
};

/// \brief The base of the ClientDataStream implementation for gRPC.
template <typename Stream, typename ReadPayloadType>
class FinishableDataStream : public internal::ClientDataStream {
 public:
  FinishableDataStream(std::shared_ptr<ClientRpc> rpc, std::shared_ptr<Stream> stream)
      : rpc_(std::move(rpc)), stream_(std::move(stream)), finished_(false) {}

  void TryCancel() override { rpc_->context.TryCancel(); }

 protected:
  Status DoFinish() override {
    if (finished_) {
      return server_status_;
    }

    // Drain the read side, as otherwise gRPC Finish() will hang. We
    // only call Finish() when the client closes the writer or the
    // reader finishes, so it's OK to assume the client no longer
    // wants to read and drain the read side. (If the client wants to
    // indicate that it is done writing, but not done reading, it
    // should use DoneWriting.)
    ReadPayloadType message;
    while (ReadPayload(stream_.get(), &message)) {
      // Drain the read side to avoid gRPC hanging in Finish()
    }

    server_status_ = FromGrpcStatus(stream_->Finish(), &rpc_->context);
    if (!server_status_.ok()) {
      server_status_ = Status::FromDetailAndArgs(
          server_status_.code(), server_status_.detail(), server_status_.message(),
          ". gRPC client debug context: ", rpc_->context.debug_error_string());
    }
    if (!transport_status_.ok()) {
      if (server_status_.ok()) {
        server_status_ = transport_status_;
      } else {
        server_status_ = Status::FromDetailAndArgs(
            server_status_.code(), server_status_.detail(), server_status_.message(),
            ". gRPC client debug context: ", rpc_->context.debug_error_string(),
            ". Additional context: ", transport_status_.ToString());
      }
    }
    finished_ = true;

    return server_status_;
  }

  std::shared_ptr<ClientRpc> rpc_;
  std::shared_ptr<Stream> stream_;
  bool finished_;
  Status server_status_;
  // A transport-side error that needs to get combined with the server status
  Status transport_status_;
};

/// \brief A ClientDataStream implementation for gRPC that manages a
///   mutex to protect from concurrent reads/writes, and drains the
///   read side on finish.
template <typename Stream, typename ReadPayload>
class WritableDataStream : public FinishableDataStream<Stream, ReadPayload> {
 public:
  using Base = FinishableDataStream<Stream, ReadPayload>;
  WritableDataStream(std::shared_ptr<ClientRpc> rpc, std::shared_ptr<Stream> stream)
      : Base(std::move(rpc), std::move(stream)), read_mutex_(), done_writing_(false) {}

  Status WritesDone() override {
    // This is only used by the writer side of a stream, so it need
    // not be protected with a lock.
    if (done_writing_) {
      return Status::OK();
    }
    done_writing_ = true;
    if (!stream_->WritesDone()) {
      // Error happened, try to close the stream to get more detailed info
      return this->Finish(MakeFlightError(FlightStatusCode::Internal,
                                          "Could not flush pending record batches"));
    }
    return Status::OK();
  }

 protected:
  Status DoFinish() override {
    // This may be used concurrently by reader/writer side of a
    // stream, so it needs to be protected.
    std::lock_guard<std::mutex> guard(read_mutex_);

    // Try to flush pending writes. Don't use our WritesDone() to
    // avoid recursion.
    bool finished_writes = done_writing_ || stream_->WritesDone();
    done_writing_ = true;

    Status st = Base::DoFinish();
    if (!finished_writes) {
      return Status::FromDetailAndArgs(
          st.code(), st.detail(), st.message(),
          ". Additionally, could not finish writing record batches before closing");
    }
    return st;
  }

  using Base::stream_;
  std::mutex read_mutex_;
  bool done_writing_;
};

class GrpcClientGetStream
    : public FinishableDataStream<::grpc::ClientReader<pb::FlightData>,
                                  internal::FlightData> {
 public:
  using FinishableDataStream::FinishableDataStream;

  bool ReadData(internal::FlightData* data) override {
    return ReadPayload(stream_.get(), data);
  }
  Status WritesDone() override { return Status::NotImplemented("NYI"); }
};

class GrpcClientPutStream
    : public WritableDataStream<::grpc::ClientReaderWriter<pb::FlightData, pb::PutResult>,
                                pb::PutResult> {
 public:
  using Stream = ::grpc::ClientReaderWriter<pb::FlightData, pb::PutResult>;
  using WritableDataStream::WritableDataStream;

  bool ReadPutMetadata(std::shared_ptr<Buffer>* out) override {
    std::lock_guard<std::mutex> guard(read_mutex_);
    if (finished_) return false;
    pb::PutResult message;
    if (stream_->Read(&message)) {
      *out = Buffer::FromString(std::move(*message.mutable_app_metadata()));
    } else {
      // Stream finished
      *out = nullptr;
    }
    return true;
  }
  arrow::Result<bool> WriteData(const FlightPayload& payload) override {
    return WritePayload(payload, this->stream_.get());
  }
};

class GrpcClientExchangeStream
    : public WritableDataStream<
          ::grpc::ClientReaderWriter<pb::FlightData, pb::FlightData>,
          internal::FlightData> {
 public:
  using Stream = ::grpc::ClientReaderWriter<pb::FlightData, pb::FlightData>;
  GrpcClientExchangeStream(std::shared_ptr<ClientRpc> rpc, std::shared_ptr<Stream> stream)
      : WritableDataStream(std::move(rpc), std::move(stream)) {}

  bool ReadData(internal::FlightData* data) override {
    std::lock_guard<std::mutex> guard(read_mutex_);
    if (finished_) return false;
    return ReadPayload(stream_.get(), data);
  }
  arrow::Result<bool> WriteData(const FlightPayload& payload) override {
    return WritePayload(payload, this->stream_.get());
  }
};

static constexpr char kBearerPrefix[] = "Bearer ";
static constexpr char kBasicPrefix[] = "Basic ";

/// \brief Add base64 encoded credentials to the outbound headers.
///
/// \param context Context object to add the headers to.
/// \param username Username to format and encode.
/// \param password Password to format and encode.
void AddBasicAuthHeaders(::grpc::ClientContext* context, const std::string& username,
                         const std::string& password) {
  const std::string credentials = username + ":" + password;
  context->AddMetadata(internal::kAuthHeader,
                       kBasicPrefix + arrow::util::base64_encode(credentials));
}

/// \brief Get bearer token from inbound headers.
///
/// \param context Incoming ClientContext that contains headers.
/// \return Arrow result with bearer token (empty if no bearer token found).
arrow::Result<std::pair<std::string, std::string>> GetBearerTokenHeader(
    ::grpc::ClientContext& context) {
  // Lambda function to compare characters without case sensitivity.
  auto char_compare = [](const char& char1, const char& char2) {
    return (::toupper(char1) == ::toupper(char2));
  };

  // Get the auth token if it exists, this can be in the initial or the trailing metadata.
  auto trailing_headers = context.GetServerTrailingMetadata();
  auto initial_headers = context.GetServerInitialMetadata();
  auto [bearer_iter, bearer_end] = trailing_headers.equal_range(internal::kAuthHeader);
  if (bearer_iter == bearer_end) {
    std::tie(bearer_iter, bearer_end) =
        initial_headers.equal_range(internal::kAuthHeader);
    if (bearer_iter == bearer_end) {
      return std::make_pair("", "");
    }
  }

  // Check if the value of the auth token starts with the bearer prefix and latch it.
  std::string bearer_val(bearer_iter->second.data(), bearer_iter->second.size());
  if (bearer_val.size() > strlen(kBearerPrefix)) {
    if (std::equal(bearer_val.begin(), bearer_val.begin() + strlen(kBearerPrefix),
                   kBearerPrefix, char_compare)) {
      return std::make_pair(internal::kAuthHeader, bearer_val);
    }
  }

  // The server is not required to provide a bearer token.
  return std::make_pair("", "");
}

// Dummy self-signed certificate to be used because TlsCredentials
// requires root CA certs, even if you are skipping server
// verification.
#if defined(GRPC_NAMESPACE_FOR_TLS_CREDENTIALS_OPTIONS)
constexpr char kDummyRootCert[] =
    "-----BEGIN CERTIFICATE-----\n"
    "MIICwzCCAaugAwIBAgIJAM12DOkcaqrhMA0GCSqGSIb3DQEBBQUAMBQxEjAQBgNV\n"
    "BAMTCWxvY2FsaG9zdDAeFw0yMDEwMDcwODIyNDFaFw0zMDEwMDUwODIyNDFaMBQx\n"
    "EjAQBgNVBAMTCWxvY2FsaG9zdDCCASIwDQYJKoZIhvcNAQEBBQADggEPADCCAQoC\n"
    "ggEBALjJ8KPEpF0P4GjMPrJhjIBHUL0AX9E4oWdgJRCSFkPKKEWzQabTQBikMOhI\n"
    "W4VvBMaHEBuECE5OEyrzDRiAO354I4F4JbBfxMOY8NIW0uWD6THWm2KkCzoZRIPW\n"
    "yZL6dN+mK6cEH+YvbNuy5ZQGNjGG43tyiXdOCAc4AI9POeTtjdMpbbpR2VY4Ad/E\n"
    "oTEiS3gNnN7WIAdgMhCJxjzvPwKszV3f7pwuTHzFMsuHLKr6JeaVUYfbi4DxxC8Z\n"
    "k6PF6dLlLf3ngTSLBJyaXP1BhKMvz0TaMK3F0y2OGwHM9J8np2zWjTlNVEzffQZx\n"
    "SWMOQManlJGs60xYx9KCPJMZZsMCAwEAAaMYMBYwFAYDVR0RBA0wC4IJbG9jYWxo\n"
    "b3N0MA0GCSqGSIb3DQEBBQUAA4IBAQC0LrmbcNKgO+D50d/wOc+vhi9K04EZh8bg\n"
    "WYAK1kLOT4eShbzqWGV/1EggY4muQ6ypSELCLuSsg88kVtFQIeRilA6bHFqQSj6t\n"
    "sqgh2cWsMwyllCtmX6Maf3CLb2ZdoJlqUwdiBdrbIbuyeAZj3QweCtLKGSQzGDyI\n"
    "KH7G8nC5d0IoRPiCMB6RnMMKsrhviuCdWbAFHop7Ff36JaOJ8iRa2sSf2OXE8j/5\n"
    "obCXCUvYHf4Zw27JcM2AnnQI9VJLnYxis83TysC5s2Z7t0OYNS9kFmtXQbUNlmpS\n"
    "doQ/Eu47vWX7S0TXeGziGtbAOKxbHE0BGGPDOAB/jGW/JVbeTiXY\n"
    "-----END CERTIFICATE-----\n";
#endif

class GrpcResultStream : public ResultStream {
 public:
  explicit GrpcResultStream(const FlightCallOptions& options)
      : rpc_(options),
        stop_token_(options.stop_token),
        status_(
            Status::UnknownError("Internal implementation error, stream not started")) {}

  ~GrpcResultStream() override {
    if (stream_) {
      rpc_.context.TryCancel();
      auto status = FromGrpcStatus(stream_->Finish(), &rpc_.context);
      if (!status.ok() && !status.IsCancelled()) {
        ARROW_LOG(DEBUG)
            << "DoAction result was not fully consumed, server returned error: "
            << status.ToString();
      }
    }
  }

  static arrow::Result<std::unique_ptr<GrpcResultStream>> Make(
      const FlightCallOptions& options, pb::FlightService::Stub* stub,
      ClientAuthHandler* auth_handler, const Action& action) {
    auto result = std::make_unique<GrpcResultStream>(options);
    ARROW_RETURN_NOT_OK(result->Init(stub, auth_handler, action));
    return result;
  }

  Status Init(pb::FlightService::Stub* stub, ClientAuthHandler* auth_handler,
              const Action& action) {
    pb::Action pb_action;
    RETURN_NOT_OK(internal::ToProto(action, &pb_action));
    RETURN_NOT_OK(rpc_.SetToken(auth_handler));
    stream_ = stub->DoAction(&rpc_.context, pb_action);
    // GH-15150: wait for initial metadata to allow some side effects to occur
    stream_->WaitForInitialMetadata();
    return Status::OK();
  }

  arrow::Result<std::unique_ptr<Result>> Next() override {
    if (stream_) {
      pb::Result pb_result;
      if (!stop_token_.IsStopRequested() && stream_->Read(&pb_result)) {
        auto result = std::make_unique<Result>();
        RETURN_NOT_OK(internal::FromProto(pb_result, result.get()));
        return result;
      } else if (stop_token_.IsStopRequested()) {
        rpc_.context.TryCancel();
      }
      RETURN_NOT_OK(stop_token_.Poll());

      status_ = FromGrpcStatus(stream_->Finish(), &rpc_.context);
      stream_.reset();
    }
    RETURN_NOT_OK(status_);
    return nullptr;
  }

 private:
  ClientRpc rpc_;
  StopToken stop_token_;
  Status status_;
  std::unique_ptr<::grpc::ClientReader<pb::Result>> stream_;
};

#ifdef GRPC_ENABLE_ASYNC
/// Force destruction to wait for RPC completion.
class FinishedFlag {
 public:
  ~FinishedFlag() { Wait(); }

  void Finish() {
    std::lock_guard<std::mutex> guard(mutex_);
    finished_ = true;
    cv_.notify_all();
  }
  void Wait() const {
    std::unique_lock<std::mutex> guard(mutex_);
    cv_.wait(guard, [&]() { return finished_; });
  }

 private:
  mutable std::mutex mutex_;
  mutable std::condition_variable cv_;
  bool finished_{false};
};

/// Calls expire() once the call's deadline passes. Paced streams need it:
/// gRPC fails the call at its deadline, but OnDone() waits for the hold a
/// stream keeps while no read is requested. The alarm holds the reactor
/// until it fires or is disarmed, so expire() never outlives the call.
class DeadlineAlarm {
 public:
  /// Call before StartCall(): gRPC only takes holds added before it.
  template <typename Reactor>
  void Arm(Reactor* reactor, const ::grpc::ClientContext& context,
           std::function<void()> expire) {
    const auto deadline = context.deadline();
    if (deadline == std::chrono::system_clock::time_point::max()) return;
    reactor->AddHold();
    alarm_.emplace();
    alarm_->Set(deadline, [reactor, expire = std::move(expire)](bool fired) {
      if (fired) expire();
      reactor->RemoveHold();
    });
  }

  /// Release the alarm's hold now: call once reading stopped for good.
  void Disarm() {
    if (alarm_) alarm_->Cancel();
  }

 private:
  std::optional<::grpc::Alarm> alarm_;
};

/// The status of a stream whose unread data TryCancel() or the deadline
/// dropped: gRPC's status, unless that hides the drop (OK) or the deadline
/// (CANCELLED, when the cancel at the deadline beat gRPC's own).
Status AbandonedStreamStatus(const ::grpc::Status& status, bool timed_out,
                             ::grpc::ClientContext* context) {
  if (timed_out &&
      (status.ok() || status.error_code() == ::grpc::StatusCode::CANCELLED)) {
    return FromGrpcStatus(
        ::grpc::Status(::grpc::StatusCode::DEADLINE_EXCEEDED, "Deadline Exceeded"));
  }
  if (status.ok()) {
    return FromGrpcStatus(::grpc::Status(::grpc::StatusCode::CANCELLED, "Cancelled"));
  }
  return FromGrpcStatus(status, context);
}

// XXX: it appears that if we destruct gRPC resources (like a
// ClientContext) from a gRPC callback, we will be running on a gRPC
// thread and we may attempt to join ourselves (because gRPC
// apparently refcounts threads).  Avoid that by transferring gRPC
// resources to a dedicated thread for destruction.
class GrpcGarbageBin {
 public:
  GrpcGarbageBin() {
    grpc_destructor_thread_ = std::thread([&]() {
      while (true) {
        std::unique_lock<std::mutex> guard(grpc_destructor_mutex_);
        grpc_destructor_cv_.wait(guard,
                                 [&]() { return !running_ || !garbage_bin_.empty(); });

        garbage_bin_.clear();

        if (!running_) return;
      }
    });
  }

  void Dispose(std::unique_ptr<internal::AsyncRpc> trash) {
    std::unique_lock<std::mutex> guard(grpc_destructor_mutex_);
    if (!running_) return;
    garbage_bin_.push_back(std::move(trash));
    grpc_destructor_cv_.notify_all();
  }

  void Stop() {
    {
      std::unique_lock<std::mutex> guard(grpc_destructor_mutex_);
      running_ = false;
      grpc_destructor_cv_.notify_all();
    }
    grpc_destructor_thread_.join();
  }

 private:
  bool running_ = true;
  std::thread grpc_destructor_thread_;
  std::mutex grpc_destructor_mutex_;
  std::condition_variable grpc_destructor_cv_;
  std::deque<std::unique_ptr<internal::AsyncRpc>> garbage_bin_;
};

arrow::Result<FlightInfo> FromProtoValue(const pb::FlightInfo& pb) {
  FlightInfo::Data data;
  RETURN_NOT_OK(internal::FromProto(pb, &data));
  return FlightInfo(std::move(data));
}

arrow::Result<PollInfo> FromProtoValue(const pb::PollInfo& pb) {
  PollInfo info;
  RETURN_NOT_OK(internal::FromProto(pb, &info));
  return info;
}

arrow::Result<SchemaResult> FromProtoValue(const pb::SchemaResult& pb) {
  SchemaResult result;
  RETURN_NOT_OK(internal::FromProto(pb, &result));
  return result;
}

arrow::Result<Result> FromProtoValue(const pb::Result& pb) {
  Result result;
  RETURN_NOT_OK(internal::FromProto(pb, &result));
  return result;
}

arrow::Result<ActionType> FromProtoValue(const pb::ActionType& pb) {
  ActionType result;
  RETURN_NOT_OK(internal::FromProto(pb, &result));
  return result;
}

template <typename Result, typename Request, typename Response>
class UnaryUnaryAsyncCall : public ::grpc::ClientUnaryReactor, public internal::AsyncRpc {
 public:
  ClientRpc rpc;
  std::shared_ptr<AsyncListener<Result>> listener;
  std::shared_ptr<GrpcGarbageBin> garbage_bin_;

  Request pb_request;
  Response pb_response;
  Status client_status;

  // Destruct last
  FinishedFlag finished;

  explicit UnaryUnaryAsyncCall(const FlightCallOptions& options,
                               std::shared_ptr<AsyncListener<Result>> listener,
                               std::shared_ptr<GrpcGarbageBin> garbage_bin)
      : rpc(options),
        listener(std::move(listener)),
        garbage_bin_(std::move(garbage_bin)) {}

  void TryCancel() override { rpc.context.TryCancel(); }

  void OnDone(const ::grpc::Status& status) override {
    if (status.ok()) {
      auto value = FromProtoValue(pb_response);
      if (value.ok()) {
        listener->OnNext(value.MoveValueUnsafe());
      } else {
        client_status = value.status();
      }
    }
    Finish(status);
  }

  void Finish(const ::grpc::Status& status) {
    auto listener = std::move(this->listener);
    listener->OnFinish(
        CombinedTransportStatus(status, std::move(client_status), &rpc.context));
    // SetAsyncRpc may trigger destruction, so Finish() first
    finished.Finish();
    // Instead of potentially destructing gRPC resources here,
    // transfer it to a dedicated background thread
    garbage_bin_->Dispose(
        flight::internal::ClientTransport::ReleaseAsyncRpc(listener.get()));
  }
};

class FlightDataSink {
 public:
  virtual ~FlightDataSink() = default;
  virtual Status DeliverSchema(std::shared_ptr<Schema>) = 0;
  virtual void DeliverChunk(FlightStreamChunk) = 0;
};

class ReadOnlyCallBase : public ::grpc::ClientReadReactor<pb::FlightData>,
                         public internal::AsyncRpc {
 public:
  explicit ReadOnlyCallBase(const FlightCallOptions& options) : rpc(options) {}
  ClientRpc rpc;
  void OnReadSideDone() {}
  void CancelWrites() {}
  void StartWriteSide() {}
};

/// Hands what the decoder produces to the DoGet call that owns it.
class DoGetDecoderListener final : public AsyncFlightDataListener {
 public:
  explicit DoGetDecoderListener(FlightDataSink* call) : call_(call) {}

  using AsyncFlightDataListener::OnSchemaDecoded;
  Status OnSchemaDecoded(std::shared_ptr<Schema> schema) override;
  Future<> OnNext(FlightStreamChunk chunk) override;

 private:
  FlightDataSink* call_;
};

// The pointer bitcast hack below causes legitimate warnings, silence them.
#  ifndef _WIN32
#    pragma GCC diagnostic push
#    pragma GCC diagnostic ignored "-Wstrict-aliasing"
#  endif

/// The read side of an async DoGet or DoExchange, paced by RequestNext().
///
/// Nothing is read before a request. The hold taken in Start() is released
/// exactly once, by EndReads(), when reading stops for good (end of stream,
/// cancel, deadline or decode failure): pausing for a request keeps it, so
/// OnDone() never fires with messages left unread, and the deadline alarm
/// ends an idle call. User callbacks never run with mu_ held, and gRPC ops
/// are started after releasing it.
template <typename ReactorBase>
class FlightDataReadCall : public ReactorBase, public FlightDataSink {
 public:
  FlightDataReadCall(const FlightCallOptions& options,
                     std::shared_ptr<AsyncFlightStreamListener> listener,
                     std::shared_ptr<GrpcGarbageBin> garbage_bin, bool require_schema)
      : ReactorBase(options),
        listener_(std::move(listener)),
        garbage_bin_(std::move(garbage_bin)),
        memory_manager_(options.memory_manager),
        decoder_listener_(std::make_shared<DoGetDecoderListener>(this)),
        decoder_(decoder_listener_, options.read_options),
        require_schema_(require_schema) {}

  void Start() {
    this->AddHold();
    this->StartWriteSide();
    alarm_.Arm(this, this->rpc.context, [this] { Cancel(/*timed_out=*/true); });
    bool read;
    {
      std::lock_guard<std::mutex> lock(mu_);
      started_ = true;
      read = reading_ = requested_ || cancelled_;
    }
    if (read) this->StartRead(Cast(&read_data_));
    this->StartCall();
  }

  Status RequestNext() override {
    {
      std::lock_guard<std::mutex> lock(mu_);
      if (cancelled_ || failed_ || end_of_stream_) {
        return Status::Invalid("The stream has ended or was cancelled");
      }
      if (requested_) return Status::Invalid("A read is already pending");
      requested_ = true;
      // The read in flight, or the one being processed, picks the request up.
      if (!started_ || reading_) return Status::OK();
      reading_ = true;
    }
    this->StartRead(Cast(&read_data_));
    return Status::OK();
  }

  void TryCancel() override { Cancel(/*timed_out=*/false); }

  void OnReadDone(bool ok) override {
    {
      std::lock_guard<std::mutex> lock(mu_);
      if (cancelled_ || !ok) {
        if (!cancelled_) end_of_stream_ = true;
        reading_ = false;
        ok = false;
      }
    }
    if (!ok) {
      EndReads();
      return;
    }
    if (memory_manager_ && read_data_.body) {
      auto body = Buffer::ViewOrCopy(read_data_.body, memory_manager_);
      if (!body.ok()) {
        Fail(body.status());
        return;
      }
      read_data_.body = body.MoveValueUnsafe();
    }
    auto fut = decoder_.Consume(std::move(read_data_));
    read_data_ = internal::FlightData{};
    // DoGetDecoderListener only returns finished futures.
    DCHECK(fut.is_finished());
    if (!fut.status().ok()) {
      Fail(fut.status());
      return;
    }
    {
      std::unique_lock<std::mutex> lock(mu_);
      if (cancelled_) {
        reading_ = false;
        lock.unlock();
        EndReads();
        return;
      }
      if (!requested_) {
        reading_ = false;
        return;
      }
    }
    this->StartRead(Cast(&read_data_));
  }

  void OnDone(const ::grpc::Status& status) override {
    bool cancelled, timed_out;
    {
      std::lock_guard<std::mutex> lock(mu_);
      cancelled = cancelled_;
      timed_out = timed_out_;
    }
    Status final_status;
    if (failed_) {
      // The gRPC status is the cancellation Fail() caused.
      final_status = std::move(client_status_);
    } else if (cancelled) {
      final_status = AbandonedStreamStatus(status, timed_out, &this->rpc.context);
    } else if (!status.ok()) {
      // Same mapping as the sync DoGet, which recovers the server's Arrow status.
      final_status = FromGrpcStatus(status, &this->rpc.context);
    } else if (require_schema_ && !schema_seen_) {
      final_status =
          MakeFlightError(FlightStatusCode::Internal, "Server never sent a data message");
    } else {
      final_status = decoder_.Finish();
    }
    auto listener = std::move(listener_);
    listener->OnFinish(std::move(final_status));
    // ReleaseAsyncRpc may trigger destruction, so Finish() first
    finished.Finish();
    // Instead of potentially destructing gRPC resources here,
    // transfer it to a dedicated background thread
    garbage_bin_->Dispose(
        flight::internal::ClientTransport::ReleaseAsyncRpc(listener.get()));
  }

  Status DeliverSchema(std::shared_ptr<Schema> schema) override {
    {
      std::lock_guard<std::mutex> lock(mu_);
      schema_seen_ = true;
      if (cancelled_) return Status::OK();
    }
    listener_->OnSchema(std::move(schema));
    return Status::OK();
  }

  void DeliverChunk(FlightStreamChunk chunk) override {
    {
      std::lock_guard<std::mutex> lock(mu_);
      if (cancelled_) return;
      // Reads start only on request, and a message yields at most one chunk.
      DCHECK(requested_);
      requested_ = false;
    }
    listener_->OnNext(std::move(chunk));
  }

 private:
  /// Cancel the RPC, unless reading already stopped: the read hold is gone
  /// then, and a read started outside a reaction could outlive the call.
  void Cancel(bool timed_out) {
    bool start = false;
    {
      std::lock_guard<std::mutex> lock(mu_);
      if (cancelled_ || failed_ || end_of_stream_) return;
      cancelled_ = true;
      timed_out_ = timed_out;
      // An idle call has no read whose completion could release the hold.
      if (started_ && !reading_) start = reading_ = true;
    }
    this->rpc.context.TryCancel();
    this->CancelWrites();
    if (start) this->StartRead(Cast(&read_data_));
  }

  /// Reading stopped for good: release the read hold and the alarm's.
  void EndReads() {
    this->OnReadSideDone();
    alarm_.Disarm();
    this->RemoveHold();
  }

  /// Only called from OnReadDone(): reading stops and the RPC is cancelled.
  void Fail(Status st) {
    client_status_ = std::move(st);
    {
      std::lock_guard<std::mutex> lock(mu_);
      failed_ = true;
      reading_ = false;
    }
    this->rpc.context.TryCancel();
    EndReads();
  }

  /// Pretend to be pb::FlightData and intercept in SerializationTraits
  static pb::FlightData* Cast(internal::FlightData* data) {
    return reinterpret_cast<pb::FlightData*>(data);
  }

  std::shared_ptr<AsyncFlightStreamListener> listener_;
  std::shared_ptr<GrpcGarbageBin> garbage_bin_;
  std::shared_ptr<MemoryManager> memory_manager_;
  std::shared_ptr<DoGetDecoderListener> decoder_listener_;
  AsyncFlightMessageDecoder decoder_;
  internal::FlightData read_data_;
  Status client_status_;

  const bool require_schema_;
  std::mutex mu_;
  bool started_ = false;
  /// A read is outstanding or its completion is being processed.
  bool reading_ = false;
  bool requested_ = false;
  bool schema_seen_ = false;
  bool cancelled_ = false;
  /// Set with cancelled_ when the deadline alarm cancelled the call.
  bool timed_out_ = false;
  bool failed_ = false;
  bool end_of_stream_ = false;
  DeadlineAlarm alarm_;

 public:
  // Destruct last
  FinishedFlag finished;
};

class DoGetAsyncCall final : public FlightDataReadCall<ReadOnlyCallBase> {
 public:
  pb::Ticket pb_ticket;
  DoGetAsyncCall(const FlightCallOptions& options,
                 std::shared_ptr<AsyncFlightStreamListener> listener,
                 std::shared_ptr<GrpcGarbageBin> garbage_bin)
      : FlightDataReadCall(options, std::move(listener), std::move(garbage_bin), true) {}
};

/// A server stream that reads only when requested.
template <typename T, typename Request, typename Response>
class StreamingAsyncCall : public ::grpc::ClientReadReactor<Response>,
                           public internal::AsyncRpc {
 public:
  ClientRpc rpc;
  Request pb_request;

  StreamingAsyncCall(const FlightCallOptions& options,
                     std::shared_ptr<AsyncStreamListener<T>> listener,
                     std::shared_ptr<GrpcGarbageBin> garbage_bin)
      : rpc(options),
        listener_(std::move(listener)),
        garbage_bin_(std::move(garbage_bin)) {}

  void Start() {
    this->AddHold();
    alarm_.Arm(this, rpc.context, [this] { Cancel(/*timed_out=*/true); });
    bool read;
    {
      std::lock_guard<std::mutex> lock(mu_);
      started_ = true;
      read = reading_ = requested_ || cancelled_;
    }
    if (read) this->StartRead(&pb_response_);
    this->StartCall();
  }

  Status RequestNext() override {
    {
      std::lock_guard<std::mutex> lock(mu_);
      if (cancelled_ || failed_ || end_of_stream_) {
        return Status::Invalid("The stream has ended or was cancelled");
      }
      if (requested_) return Status::Invalid("A read is already pending");
      requested_ = true;
      if (!started_ || reading_) return Status::OK();
      reading_ = true;
    }
    this->StartRead(&pb_response_);
    return Status::OK();
  }

  void TryCancel() override { Cancel(/*timed_out=*/false); }

  void OnReadDone(bool ok) override {
    {
      std::unique_lock<std::mutex> lock(mu_);
      if (cancelled_ || !ok) {
        if (!ok) end_of_stream_ = !cancelled_;
        reading_ = false;
        lock.unlock();
        EndReads();
        return;
      }
    }
    auto value = FromProtoValue(pb_response_);
    if (!value.ok()) {
      client_status_ = value.status();
      {
        std::lock_guard<std::mutex> lock(mu_);
        failed_ = true;
        reading_ = false;
      }
      rpc.context.TryCancel();
      EndReads();
      return;
    }
    {
      std::lock_guard<std::mutex> lock(mu_);
      requested_ = false;
    }
    listener_->OnNext(value.MoveValueUnsafe());
    {
      std::unique_lock<std::mutex> lock(mu_);
      if (cancelled_) {
        reading_ = false;
        lock.unlock();
        EndReads();
        return;
      }
      if (!requested_) {
        reading_ = false;
        return;
      }
    }
    this->StartRead(&pb_response_);
  }

  void OnDone(const ::grpc::Status& status) override {
    bool cancelled, timed_out;
    {
      std::lock_guard<std::mutex> lock(mu_);
      cancelled = cancelled_;
      timed_out = timed_out_;
    }
    auto final = failed_     ? std::move(client_status_)
                 : cancelled ? AbandonedStreamStatus(status, timed_out, &rpc.context)
                             : FromGrpcStatus(status, &rpc.context);
    auto listener = std::move(listener_);
    listener->OnFinish(std::move(final));
    finished.Finish();
    garbage_bin_->Dispose(internal::ClientTransport::ReleaseAsyncRpc(listener.get()));
  }

 private:
  /// Cancel the RPC, unless reading already stopped: the read hold is gone
  /// then, and a read started outside a reaction could outlive the call.
  void Cancel(bool timed_out) {
    bool start = false;
    {
      std::lock_guard<std::mutex> lock(mu_);
      if (cancelled_ || failed_ || end_of_stream_) return;
      cancelled_ = true;
      timed_out_ = timed_out;
      // An idle call has no read whose completion could release the hold.
      if (started_ && !reading_) start = reading_ = true;
    }
    rpc.context.TryCancel();
    if (start) this->StartRead(&pb_response_);
  }

  /// Reading stopped for good: release the read hold and the alarm's.
  void EndReads() {
    alarm_.Disarm();
    this->RemoveHold();
  }

  std::shared_ptr<AsyncStreamListener<T>> listener_;
  std::shared_ptr<GrpcGarbageBin> garbage_bin_;
  Response pb_response_;
  Status client_status_;
  std::mutex mu_;
  bool started_ = false;
  bool reading_ = false;
  bool requested_ = false;
  bool cancelled_ = false;
  bool timed_out_ = false;
  bool failed_ = false;
  bool end_of_stream_ = false;
  DeadlineAlarm alarm_;

 public:
  // Destruct last
  FinishedFlag finished;
};

template <typename Response>
class BidiAsyncCallBase : public ::grpc::ClientBidiReactor<pb::FlightData, Response>,
                          public internal::AsyncRpc {
 public:
  explicit BidiAsyncCallBase(const FlightCallOptions& options) : rpc(options) {}
  ClientRpc rpc;

  void StartWriteSide() {
    this->AddHold();
    std::lock_guard<std::mutex> lock(write_mu_);
    write_hold_ = true;
  }

  Future<> WritePayloadAsync(FlightPayload payload) override {
    RETURN_NOT_OK(payload.Validate());
    Future<> future;
    {
      std::lock_guard<std::mutex> lock(write_mu_);
      if (!write_hold_) return WriteError();
      if (write_in_flight_ || writes_done_in_flight_) return ConcurrentWrite();
      write_in_flight_ = true;
      write_payload_ = std::move(payload);
      future = pending_write_ = Future<>::Make();
    }
    this->StartWrite(reinterpret_cast<const pb::FlightData*>(&write_payload_));
    return future;
  }

  Future<> WritesDoneAsync() override {
    Future<> future;
    {
      std::lock_guard<std::mutex> lock(write_mu_);
      if (!write_hold_) return WriteError();
      if (write_in_flight_ || writes_done_in_flight_) return ConcurrentWrite();
      writes_done_in_flight_ = true;
      future = pending_writes_done_ = Future<>::Make();
    }
    this->StartWritesDone();
    return future;
  }

  void OnWriteDone(bool ok) override {
    bool release = false;
    Future<> future;
    {
      std::lock_guard<std::mutex> lock(write_mu_);
      write_in_flight_ = false;
      future = std::move(pending_write_);
      if (!ok || read_side_done_) release = ReleaseWriteHoldLocked();
    }
    if (release) this->RemoveHold();
    future.MarkFinished(ok ? Status::OK() : WriteError());
  }

  void OnWritesDoneDone(bool ok) override {
    bool release;
    Future<> future;
    {
      std::lock_guard<std::mutex> lock(write_mu_);
      writes_done_in_flight_ = false;
      future = std::move(pending_writes_done_);
      release = ReleaseWriteHoldLocked();
    }
    if (release) this->RemoveHold();
    future.MarkFinished(ok ? Status::OK() : WriteError());
  }

  void OnReadSideDone() {
    bool release = false;
    {
      std::lock_guard<std::mutex> lock(write_mu_);
      read_side_done_ = true;
      if (!write_in_flight_ && !writes_done_in_flight_)
        release = ReleaseWriteHoldLocked();
    }
    if (release) this->RemoveHold();
  }

  void CancelWrites() {
    bool release = false;
    {
      std::lock_guard<std::mutex> lock(write_mu_);
      if (!write_in_flight_ && !writes_done_in_flight_)
        release = ReleaseWriteHoldLocked();
    }
    if (release) this->RemoveHold();
  }

 private:
  static Status WriteError() {
    return Status::IOError("Could not write record batch to stream (server disconnect?)");
  }
  static Status ConcurrentWrite() {
    return Status::Invalid(
        "a write is already in flight: await the previous write's future");
  }
  bool ReleaseWriteHoldLocked() {
    if (!write_hold_) return false;
    write_hold_ = false;
    return true;
  }

  std::mutex write_mu_;
  bool write_hold_ = false;
  bool write_in_flight_ = false;
  bool writes_done_in_flight_ = false;
  bool read_side_done_ = false;
  FlightPayload write_payload_;
  Future<> pending_write_;
  Future<> pending_writes_done_;
};

class DoExchangeAsyncCall final
    : public FlightDataReadCall<BidiAsyncCallBase<pb::FlightData>> {
 public:
  DoExchangeAsyncCall(const FlightCallOptions& options,
                      std::shared_ptr<AsyncFlightExchangeListener> listener,
                      std::shared_ptr<GrpcGarbageBin> garbage_bin)
      : FlightDataReadCall(options, std::move(listener), std::move(garbage_bin), false) {}
};

class DoPutAsyncCall final : public BidiAsyncCallBase<pb::PutResult> {
 public:
  DoPutAsyncCall(const FlightCallOptions& options,
                 std::shared_ptr<AsyncFlightPutListener> listener,
                 std::shared_ptr<GrpcGarbageBin> garbage_bin)
      : BidiAsyncCallBase(options),
        listener_(std::move(listener)),
        garbage_bin_(std::move(garbage_bin)) {}

  void Start() {
    AddHold();
    StartWriteSide();
    StartRead(&put_result_);
    StartCall();
  }
  void OnReadDone(bool ok) override {
    if (ok) {
      listener_->OnNext(
          Buffer::FromString(std::move(*put_result_.mutable_app_metadata())));
      StartRead(&put_result_);
    } else {
      OnReadSideDone();
      RemoveHold();
    }
  }
  void TryCancel() override {
    rpc.context.TryCancel();
    CancelWrites();
  }
  void OnDone(const ::grpc::Status& status) override {
    auto final = FromGrpcStatus(status, &rpc.context);
    auto listener = std::move(listener_);
    listener->OnFinish(std::move(final));
    finished.Finish();
    garbage_bin_->Dispose(internal::ClientTransport::ReleaseAsyncRpc(listener.get()));
  }

 private:
  std::shared_ptr<AsyncFlightPutListener> listener_;
  std::shared_ptr<GrpcGarbageBin> garbage_bin_;
  pb::PutResult put_result_;

 public:
  // Destruct last
  FinishedFlag finished;
};

#  ifndef _WIN32
#    pragma GCC diagnostic pop
#  endif

Status DoGetDecoderListener::OnSchemaDecoded(std::shared_ptr<Schema> schema) {
  return call_->DeliverSchema(std::move(schema));
}

Future<> DoGetDecoderListener::OnNext(FlightStreamChunk chunk) {
  call_->DeliverChunk(std::move(chunk));
  return Future<>::MakeFinished();
}

#  define LISTENER_NOT_OK(CALL, LISTENER, EXPR)           \
    if (auto arrow_status = (EXPR); !arrow_status.ok()) { \
      (CALL)->finished.Finish();                          \
      (LISTENER)->OnFinish(std::move(arrow_status));      \
      return;                                             \
    }
#endif

class GrpcClientImpl : public internal::ClientTransport {
 public:
  static arrow::Result<std::unique_ptr<internal::ClientTransport>> Make() {
    return std::make_unique<GrpcClientImpl>();
  }

  Status Init(const FlightClientOptions& options, const Location& location,
              const arrow::util::Uri& uri) override {
    const std::string& scheme = location.scheme();

    std::stringstream grpc_uri;
    std::shared_ptr<::grpc::ChannelCredentials> creds;
    if (scheme == kSchemeGrpc || scheme == kSchemeGrpcTcp || scheme == kSchemeGrpcTls) {
      grpc_uri << arrow::util::UriEncodeHost(uri.host()) << ':' << uri.port_text();

      if (scheme == kSchemeGrpcTls) {
        if (options.disable_server_verification) {
#if defined(GRPC_NAMESPACE_FOR_TLS_CREDENTIALS_OPTIONS)
          namespace ge = ::GRPC_NAMESPACE_FOR_TLS_CREDENTIALS_OPTIONS;

#  if defined(GRPC_USE_CERTIFICATE_VERIFIER)
          // gRPC >= 1.43
          class NoOpCertificateVerifier : public ge::ExternalCertificateVerifier {
           public:
            bool Verify(ge::TlsCustomVerificationCheckRequest*,
                        std::function<void(::grpc::Status)>,
                        ::grpc::Status* sync_status) override {
              *sync_status = ::grpc::Status::OK;
              return true;  // Check done synchronously
            }
            void Cancel(ge::TlsCustomVerificationCheckRequest*) override {}
          };
          auto cert_verifier =
              ge::ExternalCertificateVerifier::Create<NoOpCertificateVerifier>();

#  else   // defined(GRPC_USE_CERTIFICATE_VERIFIER)
          // gRPC < 1.43
          // A callback to supply to TlsCredentialsOptions that accepts any server
          // arguments.
          struct NoOpTlsAuthorizationCheck
              : public ge::TlsServerAuthorizationCheckInterface {
            int Schedule(ge::TlsServerAuthorizationCheckArg* arg) override {
              arg->set_success(1);
              arg->set_status(GRPC_STATUS_OK);
              return 0;
            }
          };
          auto server_authorization_check = std::make_shared<NoOpTlsAuthorizationCheck>();
          noop_auth_check_ = std::make_shared<ge::TlsServerAuthorizationCheckConfig>(
              server_authorization_check);
#  endif  // defined(GRPC_USE_CERTIFICATE_VERIFIER)

#  if defined(GRPC_USE_TLS_CHANNEL_CREDENTIALS_OPTIONS)
#    if GRPC_CPP_VERSION_CHECK(1, 80, 0)
          auto certificate_provider =
              std::make_shared<::grpc::experimental::InMemoryCertificateProvider>();
          RETURN_NOT_OK(FromAbslStatus(certificate_provider->UpdateRoot(kDummyRootCert)));
#    else
          auto certificate_provider =
              std::make_shared<::grpc::experimental::StaticDataCertificateProvider>(
                  kDummyRootCert);
#    endif
#    if defined(GRPC_USE_TLS_CHANNEL_CREDENTIALS_OPTIONS_ROOT_CERTS)
          ::grpc::experimental::TlsChannelCredentialsOptions tls_options(
              certificate_provider);
#    else  // defined(GRPC_USE_TLS_CHANNEL_CREDENTIALS_OPTIONS_ROOT_CERTS)
           // While gRPC >= 1.36 does not require a root cert (it has a default)
           // in practice the path it hardcodes is broken. See grpc/grpc#21655.
          ::grpc::experimental::TlsChannelCredentialsOptions tls_options;
#      if GRPC_CPP_VERSION_CHECK(1, 80, 0)
          tls_options.set_root_certificate_provider(certificate_provider);
#      else
          tls_options.set_certificate_provider(certificate_provider);
#      endif
#    endif  // defined(GRPC_USE_TLS_CHANNEL_CREDENTIALS_OPTIONS_ROOT_CERTS)
#    if !GRPC_CPP_VERSION_CHECK(1, 80, 0)
          tls_options.watch_root_certs();
#    endif
          tls_options.set_root_cert_name("dummy");
#    if defined(GRPC_USE_CERTIFICATE_VERIFIER)
          tls_options.set_certificate_verifier(std::move(cert_verifier));
          tls_options.set_check_call_host(false);
          tls_options.set_verify_server_certs(false);
#    else   // defined(GRPC_USE_CERTIFICATE_VERIFIER)
          tls_options.set_server_verification_option(
              grpc_tls_server_verification_option::GRPC_TLS_SKIP_ALL_SERVER_VERIFICATION);
          tls_options.set_server_authorization_check_config(noop_auth_check_);
#    endif  // defined(GRPC_USE_CERTIFICATE_VERIFIER)
#  elif defined(GRPC_NAMESPACE_FOR_TLS_CREDENTIALS_OPTIONS)
          // continues defined(GRPC_USE_TLS_CHANNEL_CREDENTIALS_OPTIONS)
          auto materials_config = std::make_shared<ge::TlsKeyMaterialsConfig>();
          materials_config->set_pem_root_certs(kDummyRootCert);
          ge::TlsCredentialsOptions tls_options(
              GRPC_SSL_DONT_REQUEST_CLIENT_CERTIFICATE,
              GRPC_TLS_SKIP_ALL_SERVER_VERIFICATION, materials_config,
              std::shared_ptr<ge::TlsCredentialReloadConfig>(), noop_auth_check_);
#  endif  // defined(GRPC_USE_TLS_CHANNEL_CREDENTIALS_OPTIONS)
          creds = ge::TlsCredentials(tls_options);
#else   // defined(GRPC_NAMESPACE_FOR_TLS_CREDENTIALS_OPTIONS)
          return Status::NotImplemented(
              "Using encryption with server verification disabled is unsupported. "
              "Please use a release of Arrow Flight built with gRPC 1.27 or higher.");
#endif  // defined(GRPC_NAMESPACE_FOR_TLS_CREDENTIALS_OPTIONS)
        } else {
          ::grpc::SslCredentialsOptions ssl_options;
          if (!options.tls_root_certs.empty()) {
            ssl_options.pem_root_certs = options.tls_root_certs;
          }
          if (!options.cert_chain.empty()) {
            ssl_options.pem_cert_chain = options.cert_chain;
          }
          if (!options.private_key.empty()) {
            ssl_options.pem_private_key = options.private_key;
          }
          creds = ::grpc::SslCredentials(ssl_options);
        }
      } else {
        creds = ::grpc::InsecureChannelCredentials();
      }
    } else if (scheme == kSchemeGrpcUnix) {
      grpc_uri << "unix://" << uri.path();
      creds = ::grpc::InsecureChannelCredentials();
    } else {
      return Status::NotImplemented("Flight scheme ", scheme,
                                    " is not supported by the gRPC transport");
    }

    ::grpc::ChannelArguments args;
    // We can't set the same config value twice, so for values where
    // we want to set defaults, keep them in a map and update them;
    // then update them all at once
    std::unordered_map<std::string, int> default_args;
    // Try to reconnect quickly at first, in case the server is still starting up
    default_args[GRPC_ARG_INITIAL_RECONNECT_BACKOFF_MS] = 100;
    // Receive messages of any size
    default_args[GRPC_ARG_MAX_RECEIVE_MESSAGE_LENGTH] = -1;
    // Setting this arg enables each client to open it's own TCP connection to server,
    // not sharing one single connection, which becomes bottleneck under high load.
    default_args[GRPC_ARG_USE_LOCAL_SUBCHANNEL_POOL] = 1;

    if (options.override_hostname != "") {
      args.SetSslTargetNameOverride(options.override_hostname);
    }

    // Allow setting generic gRPC options.
    for (const auto& arg : options.generic_options) {
      if (std::holds_alternative<int>(arg.second)) {
        default_args[arg.first] = std::get<int>(arg.second);
      } else if (std::holds_alternative<std::string>(arg.second)) {
        args.SetString(arg.first, std::get<std::string>(arg.second));
      }
      // Otherwise unimplemented
    }
    for (const auto& pair : default_args) {
      args.SetInt(pair.first, pair.second);
    }

    std::vector<std::unique_ptr<::grpc::experimental::ClientInterceptorFactoryInterface>>
        interceptors;
    interceptors.emplace_back(
        new GrpcClientInterceptorAdapterFactory(std::move(options.middleware)));

    stub_ = pb::FlightService::NewStub(
        ::grpc::experimental::CreateCustomChannelWithInterceptors(
            grpc_uri.str(), creds, args, std::move(interceptors)));

#ifdef GRPC_ENABLE_ASYNC
    garbage_bin_ = std::make_shared<GrpcGarbageBin>();
#endif

    return Status::OK();
  }

  Status Close() override {
#ifdef GRPC_ENABLE_ASYNC
    // TODO(https://github.com/apache/arrow/issues/30949): if there are async
    // RPCs running when the client is stopped, then when they go to use the
    // garbage bin, they'll instead synchronously dispose of resources from
    // the callback thread, and will likely crash. We could instead cancel
    // them first and wait for completion before stopping the thread, but
    // tracking all of the RPCs may be unacceptable overhead for clients that
    // are making many small concurrent RPC calls, so it remains to be seen
    // whether there's a pressing need for this.
    garbage_bin_->Stop();
#endif
    // TODO(https://github.com/apache/arrow/issues/30949): if we track ongoing
    // RPCs, we can cancel them first gRPC does not offer a real Close(). We
    // could reset() the gRPC client but that can cause gRPC to hang in
    // shutdown (https://github.com/apache/arrow/issues/31235).
    return Status::OK();
  }

  Status Authenticate(const FlightCallOptions& options,
                      std::unique_ptr<ClientAuthHandler> auth_handler) override {
    auth_handler_ = std::move(auth_handler);
    ClientRpc rpc(options);
    return AuthenticateInternal(rpc);
  }

  arrow::Result<std::pair<std::string, std::string>> AuthenticateBasicToken(
      const FlightCallOptions& options, const std::string& username,
      const std::string& password) override {
    ClientRpc rpc(options);
    // Add basic auth headers to outgoing headers.
    AddBasicAuthHeaders(&rpc.context, username, password);
    RETURN_NOT_OK(AuthenticateInternal(rpc));
    // Grab bearer token from incoming headers.
    return GetBearerTokenHeader(rpc.context);
  }

  Status ListFlights(const FlightCallOptions& options, const Criteria& criteria,
                     std::unique_ptr<FlightListing>* listing) override {
    pb::Criteria pb_criteria;
    RETURN_NOT_OK(internal::ToProto(criteria, &pb_criteria));

    ClientRpc rpc(options);
    RETURN_NOT_OK(rpc.SetToken(auth_handler_.get()));
    std::unique_ptr<::grpc::ClientReader<pb::FlightInfo>> stream(
        stub_->ListFlights(&rpc.context, pb_criteria));

    std::vector<FlightInfo> flights;

    pb::FlightInfo pb_info;
    while (!options.stop_token.IsStopRequested() && stream->Read(&pb_info)) {
      FlightInfo::Data info_data;
      RETURN_NOT_OK(internal::FromProto(pb_info, &info_data));
      flights.emplace_back(std::move(info_data));
    }
    if (options.stop_token.IsStopRequested()) rpc.context.TryCancel();
    RETURN_NOT_OK(options.stop_token.Poll());
    listing->reset(new SimpleFlightListing(std::move(flights)));
    return FromGrpcStatus(stream->Finish(), &rpc.context);
  }

  Status DoAction(const FlightCallOptions& options, const Action& action,
                  std::unique_ptr<ResultStream>* results) override {
    ARROW_ASSIGN_OR_RAISE(*results, GrpcResultStream::Make(options, stub_.get(),
                                                           auth_handler_.get(), action));
    return Status::OK();
  }

  Status ListActions(const FlightCallOptions& options,
                     std::vector<ActionType>* types) override {
    pb::Empty empty;

    ClientRpc rpc(options);
    RETURN_NOT_OK(rpc.SetToken(auth_handler_.get()));
    std::unique_ptr<::grpc::ClientReader<pb::ActionType>> stream(
        stub_->ListActions(&rpc.context, empty));

    pb::ActionType pb_type;
    ActionType type;
    while (!options.stop_token.IsStopRequested() && stream->Read(&pb_type)) {
      RETURN_NOT_OK(internal::FromProto(pb_type, &type));
      types->emplace_back(std::move(type));
    }
    if (options.stop_token.IsStopRequested()) rpc.context.TryCancel();
    RETURN_NOT_OK(options.stop_token.Poll());
    return FromGrpcStatus(stream->Finish(), &rpc.context);
  }

  Status GetFlightInfo(const FlightCallOptions& options,
                       const FlightDescriptor& descriptor,
                       std::unique_ptr<FlightInfo>* info) override {
    pb::FlightDescriptor pb_descriptor;
    pb::FlightInfo pb_response;

    RETURN_NOT_OK(internal::ToProto(descriptor, &pb_descriptor));

    ClientRpc rpc(options);
    RETURN_NOT_OK(rpc.SetToken(auth_handler_.get()));
    Status s = FromGrpcStatus(
        stub_->GetFlightInfo(&rpc.context, pb_descriptor, &pb_response), &rpc.context);
    RETURN_NOT_OK(s);

    FlightInfo::Data info_data;
    RETURN_NOT_OK(internal::FromProto(pb_response, &info_data));
    *info = std::make_unique<FlightInfo>(std::move(info_data));
    return Status::OK();
  }

  Status PollFlightInfo(const FlightCallOptions& options,
                        const FlightDescriptor& descriptor,
                        std::unique_ptr<PollInfo>* info) override {
    pb::FlightDescriptor pb_descriptor;
    pb::PollInfo pb_response;

    RETURN_NOT_OK(internal::ToProto(descriptor, &pb_descriptor));

    ClientRpc rpc(options);
    RETURN_NOT_OK(rpc.SetToken(auth_handler_.get()));
    Status s = FromGrpcStatus(
        stub_->PollFlightInfo(&rpc.context, pb_descriptor, &pb_response), &rpc.context);
    RETURN_NOT_OK(s);

    info->reset(new PollInfo());
    RETURN_NOT_OK(internal::FromProto(pb_response, info->get()));
    return Status::OK();
  }

  arrow::Result<std::unique_ptr<SchemaResult>> GetSchema(
      const FlightCallOptions& options, const FlightDescriptor& descriptor) override {
    pb::FlightDescriptor pb_descriptor;
    pb::SchemaResult pb_response;

    RETURN_NOT_OK(internal::ToProto(descriptor, &pb_descriptor));

    ClientRpc rpc(options);
    RETURN_NOT_OK(rpc.SetToken(auth_handler_.get()));
    Status s = FromGrpcStatus(stub_->GetSchema(&rpc.context, pb_descriptor, &pb_response),
                              &rpc.context);
    RETURN_NOT_OK(s);

    auto schema_result = std::make_unique<SchemaResult>();
    RETURN_NOT_OK(internal::FromProto(pb_response, schema_result.get()));
    return schema_result;
  }

  Status DoGet(const FlightCallOptions& options, const Ticket& ticket,
               std::unique_ptr<internal::ClientDataStream>* out) override {
    pb::Ticket pb_ticket;
    RETURN_NOT_OK(internal::ToProto(ticket, &pb_ticket));

    auto rpc = std::make_shared<ClientRpc>(options);
    RETURN_NOT_OK(rpc->SetToken(auth_handler_.get()));
    std::shared_ptr<::grpc::ClientReader<pb::FlightData>> stream =
        stub_->DoGet(&rpc->context, pb_ticket);
    *out = std::make_unique<GrpcClientGetStream>(std::move(rpc), std::move(stream));
    return Status::OK();
  }

  Status DoPut(const FlightCallOptions& options,
               std::unique_ptr<internal::ClientDataStream>* out) override {
    using GrpcStream = ::grpc::ClientReaderWriter<pb::FlightData, pb::PutResult>;

    auto rpc = std::make_shared<ClientRpc>(options);
    RETURN_NOT_OK(rpc->SetToken(auth_handler_.get()));
    std::shared_ptr<GrpcStream> stream = stub_->DoPut(&rpc->context);
    *out = std::make_unique<GrpcClientPutStream>(std::move(rpc), std::move(stream));
    return Status::OK();
  }

  Status DoExchange(const FlightCallOptions& options,
                    std::unique_ptr<internal::ClientDataStream>* out) override {
    using GrpcStream = ::grpc::ClientReaderWriter<pb::FlightData, pb::FlightData>;

    auto rpc = std::make_shared<ClientRpc>(options);
    RETURN_NOT_OK(rpc->SetToken(auth_handler_.get()));
    std::shared_ptr<GrpcStream> stream = stub_->DoExchange(&rpc->context);
    *out = std::make_unique<GrpcClientExchangeStream>(std::move(rpc), std::move(stream));
    return Status::OK();
  }

#ifdef GRPC_ENABLE_ASYNC
  void GetFlightInfoAsync(const FlightCallOptions& options,
                          const FlightDescriptor& descriptor,
                          std::shared_ptr<AsyncListener<FlightInfo>> listener) override {
    using AsyncCall =
        UnaryUnaryAsyncCall<FlightInfo, pb::FlightDescriptor, pb::FlightInfo>;
    auto call = std::make_unique<AsyncCall>(options, listener, garbage_bin_);
    LISTENER_NOT_OK(call, listener, internal::ToProto(descriptor, &call->pb_request));
    LISTENER_NOT_OK(call, listener, call->rpc.SetToken(auth_handler_.get()));

    stub_->experimental_async()->GetFlightInfo(&call->rpc.context, &call->pb_request,
                                               &call->pb_response, call.get());
    auto* raw = call.get();
    ClientTransport::SetAsyncRpc(listener.get(), std::move(call));
    raw->StartCall();
  }

  void PollFlightInfoAsync(const FlightCallOptions& options,
                           const FlightDescriptor& descriptor,
                           std::shared_ptr<AsyncListener<PollInfo>> listener) override {
    using AsyncCall = UnaryUnaryAsyncCall<PollInfo, pb::FlightDescriptor, pb::PollInfo>;
    auto call = std::make_unique<AsyncCall>(options, listener, garbage_bin_);
    LISTENER_NOT_OK(call, listener, internal::ToProto(descriptor, &call->pb_request));
    LISTENER_NOT_OK(call, listener, call->rpc.SetToken(auth_handler_.get()));
    stub_->experimental_async()->PollFlightInfo(&call->rpc.context, &call->pb_request,
                                                &call->pb_response, call.get());
    auto* raw = call.get();
    ClientTransport::SetAsyncRpc(listener.get(), std::move(call));
    raw->StartCall();
  }

  void GetSchemaAsync(const FlightCallOptions& options,
                      const FlightDescriptor& descriptor,
                      std::shared_ptr<AsyncListener<SchemaResult>> listener) override {
    using AsyncCall =
        UnaryUnaryAsyncCall<SchemaResult, pb::FlightDescriptor, pb::SchemaResult>;
    auto call = std::make_unique<AsyncCall>(options, listener, garbage_bin_);
    LISTENER_NOT_OK(call, listener, internal::ToProto(descriptor, &call->pb_request));
    LISTENER_NOT_OK(call, listener, call->rpc.SetToken(auth_handler_.get()));
    stub_->experimental_async()->GetSchema(&call->rpc.context, &call->pb_request,
                                           &call->pb_response, call.get());
    auto* raw = call.get();
    ClientTransport::SetAsyncRpc(listener.get(), std::move(call));
    raw->StartCall();
  }

  void ListFlightsAsync(
      const FlightCallOptions& options, const Criteria& criteria,
      std::shared_ptr<AsyncStreamListener<FlightInfo>> listener) override {
    using Call = StreamingAsyncCall<FlightInfo, pb::Criteria, pb::FlightInfo>;
    auto call = std::make_unique<Call>(options, listener, garbage_bin_);
    LISTENER_NOT_OK(call, listener, internal::ToProto(criteria, &call->pb_request));
    LISTENER_NOT_OK(call, listener, call->rpc.SetToken(auth_handler_.get()));
    stub_->experimental_async()->ListFlights(&call->rpc.context, &call->pb_request,
                                             call.get());
    auto* raw = call.get();
    ClientTransport::SetAsyncRpc(listener.get(), std::move(call));
    raw->Start();
  }

  void DoActionAsync(const FlightCallOptions& options, const Action& action,
                     std::shared_ptr<AsyncStreamListener<Result>> listener) override {
    using Call = StreamingAsyncCall<Result, pb::Action, pb::Result>;
    auto call = std::make_unique<Call>(options, listener, garbage_bin_);
    LISTENER_NOT_OK(call, listener, internal::ToProto(action, &call->pb_request));
    LISTENER_NOT_OK(call, listener, call->rpc.SetToken(auth_handler_.get()));
    stub_->experimental_async()->DoAction(&call->rpc.context, &call->pb_request,
                                          call.get());
    auto* raw = call.get();
    ClientTransport::SetAsyncRpc(listener.get(), std::move(call));
    raw->Start();
  }

  void ListActionsAsync(
      const FlightCallOptions& options,
      std::shared_ptr<AsyncStreamListener<ActionType>> listener) override {
    using Call = StreamingAsyncCall<ActionType, pb::Empty, pb::ActionType>;
    auto call = std::make_unique<Call>(options, listener, garbage_bin_);
    LISTENER_NOT_OK(call, listener, call->rpc.SetToken(auth_handler_.get()));
    stub_->experimental_async()->ListActions(&call->rpc.context, &call->pb_request,
                                             call.get());
    auto* raw = call.get();
    ClientTransport::SetAsyncRpc(listener.get(), std::move(call));
    raw->Start();
  }

  void DoPutAsync(const FlightCallOptions& options,
                  std::shared_ptr<AsyncFlightPutListener> listener) override {
    auto call = std::make_unique<DoPutAsyncCall>(options, listener, garbage_bin_);
    LISTENER_NOT_OK(call, listener, call->rpc.SetToken(auth_handler_.get()));
    stub_->experimental_async()->DoPut(&call->rpc.context, call.get());
    auto* raw = call.get();
    ClientTransport::SetAsyncRpc(listener.get(), std::move(call));
    raw->Start();
  }

  void DoExchangeAsync(const FlightCallOptions& options,
                       std::shared_ptr<AsyncFlightExchangeListener> listener) override {
    auto call = std::make_unique<DoExchangeAsyncCall>(options, listener, garbage_bin_);
    LISTENER_NOT_OK(call, listener, call->rpc.SetToken(auth_handler_.get()));
    stub_->experimental_async()->DoExchange(&call->rpc.context, call.get());
    auto* raw = call.get();
    ClientTransport::SetAsyncRpc(listener.get(), std::move(call));
    raw->Start();
  }

  void DoGetAsync(const FlightCallOptions& options, const Ticket& ticket,
                  std::shared_ptr<AsyncFlightStreamListener> listener) override {
    auto call = std::make_unique<DoGetAsyncCall>(options, listener, garbage_bin_);
    LISTENER_NOT_OK(call, listener, internal::ToProto(ticket, &call->pb_ticket));
    LISTENER_NOT_OK(call, listener, call->rpc.SetToken(auth_handler_.get()));

    stub_->experimental_async()->DoGet(&call->rpc.context, &call->pb_ticket, call.get());
    auto* raw = call.get();
    ClientTransport::SetAsyncRpc(listener.get(), std::move(call));
    raw->Start();
  }

  Status CheckAsyncSupport() const override { return Status::OK(); }
#else
  void GetFlightInfoAsync(const FlightCallOptions& options,
                          const FlightDescriptor& descriptor,
                          std::shared_ptr<AsyncListener<FlightInfo>> listener) override {
    listener->OnFinish(CheckAsyncSupport());
  }

  void PollFlightInfoAsync(const FlightCallOptions& options,
                           const FlightDescriptor& descriptor,
                           std::shared_ptr<AsyncListener<PollInfo>> listener) override {
    listener->OnFinish(CheckAsyncSupport());
  }

  void GetSchemaAsync(const FlightCallOptions& options,
                      const FlightDescriptor& descriptor,
                      std::shared_ptr<AsyncListener<SchemaResult>> listener) override {
    listener->OnFinish(CheckAsyncSupport());
  }

  void ListFlightsAsync(
      const FlightCallOptions& options, const Criteria& criteria,
      std::shared_ptr<AsyncStreamListener<FlightInfo>> listener) override {
    listener->OnFinish(CheckAsyncSupport());
  }

  void DoActionAsync(const FlightCallOptions& options, const Action& action,
                     std::shared_ptr<AsyncStreamListener<Result>> listener) override {
    listener->OnFinish(CheckAsyncSupport());
  }

  void ListActionsAsync(
      const FlightCallOptions& options,
      std::shared_ptr<AsyncStreamListener<ActionType>> listener) override {
    listener->OnFinish(CheckAsyncSupport());
  }

  void DoPutAsync(const FlightCallOptions& options,
                  std::shared_ptr<AsyncFlightPutListener> listener) override {
    listener->OnFinish(CheckAsyncSupport());
  }

  void DoExchangeAsync(const FlightCallOptions& options,
                       std::shared_ptr<AsyncFlightExchangeListener> listener) override {
    listener->OnFinish(CheckAsyncSupport());
  }

  void DoGetAsync(const FlightCallOptions& options, const Ticket& ticket,
                  std::shared_ptr<AsyncFlightStreamListener> listener) override {
    listener->OnFinish(CheckAsyncSupport());
  }

  Status CheckAsyncSupport() const override {
    return Status::NotImplemented("gRPC 1.40 or newer is required to use async");
  }
#endif

 private:
  Status AuthenticateInternal(ClientRpc& rpc) {
    GrpcClientHandshakeStream stream{stub_->Handshake(&rpc.context)};
    if (auth_handler_) {
      GrpcClientAuthSender outgoing{&stream};
      GrpcClientAuthReader incoming{&stream};
      RETURN_NOT_OK(auth_handler_->Authenticate(&outgoing, &incoming));
    }
    // The server may have finished the handshake while authenticating
    if (stream.finished()) {
      return FromGrpcStatus(stream.Finish(), &rpc.context);
    }
    // Explicitly close our side of the connection
    bool finished_writes = stream.WritesDone();
    if (!finished_writes) {
      return MakeFlightError(FlightStatusCode::Internal,
                             "Could not finish writing before closing");
    }
    // Drain the read side, as otherwise gRPC Finish() will hang. We
    // only call Finish() when the client closes the writer or the
    // reader finishes, so it's OK to assume the client no longer
    // wants to read and drain the read side.
    pb::HandshakeResponse response;
    while (stream.Read(&response)) {
    }
    RETURN_NOT_OK(FromGrpcStatus(stream.Finish(), &rpc.context));
    return Status::OK();
  }

  std::unique_ptr<pb::FlightService::Stub> stub_;
  std::shared_ptr<ClientAuthHandler> auth_handler_;
#if defined(GRPC_NAMESPACE_FOR_TLS_CREDENTIALS_OPTIONS) && \
    !defined(GRPC_USE_CERTIFICATE_VERIFIER)
  // Scope the TlsServerAuthorizationCheckConfig to be at the class instance level, since
  // it gets created during Connect() and needs to persist to DoAction() calls. gRPC does
  // not correctly increase the reference count of this object:
  // https://github.com/grpc/grpc/issues/22287
  std::shared_ptr<
      ::GRPC_NAMESPACE_FOR_TLS_CREDENTIALS_OPTIONS::TlsServerAuthorizationCheckConfig>
      noop_auth_check_;
#endif

#ifdef GRPC_ENABLE_ASYNC
  std::shared_ptr<GrpcGarbageBin> garbage_bin_;
#endif
};
std::once_flag kGrpcClientTransportInitialized;
}  // namespace

void InitializeFlightGrpcClient() {
  std::call_once(kGrpcClientTransportInitialized, []() {
    auto* registry = flight::internal::GetDefaultTransportRegistry();
    for (const auto& transport : {"grpc", "grpc+tls", "grpc+tcp", "grpc+unix"}) {
      ARROW_CHECK_OK(registry->RegisterClient(transport, GrpcClientImpl::Make));
    }
  });
}

#undef LISTENER_NOT_OK

}  // namespace grpc
}  // namespace transport
}  // namespace flight
}  // namespace arrow
