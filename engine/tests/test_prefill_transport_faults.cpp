// SPDX-License-Identifier: MIT
// Copyright (c) 2026 The Eke Hive Authors
// Run without a GPU. The production object calls these link-time CUDA Runtime
// wrappers, which retain outstanding weight copies until an explicit fence.
#include "hive/prefill_transport.h"
#include <atomic>
#include <new>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>

namespace {
enum class Fail { none, device, stream, first_event, second_event, pinned, bad_device };
struct Probe {
  Fail fail = Fail::none;
  cudaError_t batch_error = cudaSuccess;
  int device = 0, pinned = 0, streams = 0, events = 0, batch = 0, individual = 0, fences = 0;
  bool pending = false;
} probe;
std::atomic<bool> fail_next_new{false};
void check(bool ok, const char* msg) { if (!ok) { fprintf(stderr, "FAIL: %s\n", msg); std::exit(1); } }
bool nothing_live() { return !probe.device && !probe.pinned && !probe.streams && !probe.events; }
}  // namespace

void* operator new(std::size_t n) {
  if (!fail_next_new.exchange(false)) {
    if (void* p = std::malloc(n ? n : 1)) return p;
  }
  throw std::bad_alloc();
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }

extern "C" {
cudaError_t __wrap_cudaMalloc(void** ptr, size_t n) {
  if (probe.fail == Fail::device) return cudaErrorMemoryAllocation;
  if (probe.fail == Fail::bad_device) return cudaErrorLaunchFailure;
  *ptr = std::malloc(n); ++probe.device; return cudaSuccess;
}
cudaError_t __wrap_cudaFree(void* p) { std::free(p); --probe.device; return cudaSuccess; }
cudaError_t __wrap_cudaHostAlloc(void** ptr, size_t n, unsigned) {
  if (probe.fail == Fail::pinned) return cudaErrorMemoryAllocation;
  *ptr = std::malloc(n); ++probe.pinned; return cudaSuccess;
}
cudaError_t __wrap_cudaFreeHost(void* p) {
  check(!probe.pending, "packed host memory freed before caller-stream fence");
  std::free(p); --probe.pinned; return cudaSuccess;
}
cudaError_t __wrap_cudaStreamCreateWithFlags(cudaStream_t* s, unsigned) {
  if (probe.fail == Fail::stream) return cudaErrorMemoryAllocation;
  *s = reinterpret_cast<cudaStream_t>(uintptr_t{1}); ++probe.streams; return cudaSuccess;
}
cudaError_t __wrap_cudaStreamDestroy(cudaStream_t) { --probe.streams; return cudaSuccess; }
cudaError_t __wrap_cudaEventCreateWithFlags(cudaEvent_t* e, unsigned) {
  if ((probe.fail == Fail::first_event && !probe.events) || (probe.fail == Fail::second_event && probe.events == 1)) return cudaErrorMemoryAllocation;
  *e = reinterpret_cast<cudaEvent_t>((uintptr_t)++probe.events); return cudaSuccess;
}
cudaError_t __wrap_cudaEventDestroy(cudaEvent_t) { --probe.events; return cudaSuccess; }
cudaError_t __wrap_cudaMemGetInfo(size_t* free, size_t* total) { *free = *total = 1u << 30; return cudaSuccess; }
cudaError_t __wrap_cudaGetLastError() { return cudaSuccess; }
cudaError_t __wrap_cudaDeviceSynchronize() { ++probe.fences; probe.pending = false; return cudaSuccess; }
cudaError_t __wrap_cudaMemcpyBatchAsync(void* const*, const void* const*, const size_t*, size_t, cudaMemcpyAttributes*, size_t*, size_t, cudaStream_t) {
  ++probe.batch;
  if (probe.batch_error == cudaSuccess) probe.pending = true;
  return probe.batch_error;
}
cudaError_t __wrap_cudaMemcpyAsync(void*, const void*, size_t, cudaMemcpyKind, cudaStream_t) { ++probe.individual; probe.pending = true; return cudaSuccess; }
}

int main() {
  using namespace hive;
  struct rlimit no_core{}; setrlimit(RLIMIT_CORE, &no_core);
  const auto half = HalfLayout::make(256, 256);
  const auto layout = ExpertLayout::make(256, 256);
  std::vector<uint8_t> host(half.total), dst(layout.total);
  const auto stream = reinterpret_cast<cudaStream_t>(uintptr_t{2});
  for (const auto fail : {Fail::device, Fail::stream, Fail::first_event, Fail::second_event, Fail::pinned}) {
    probe = {}; probe.fail = fail;
    {
      PrefillTransport tx(layout, half, 1, false, true);
      tx.prepare(0, 1, host.data(), host.data());
      check(!tx.packet_bytes(0, 0) && !tx.host_bytes(), "failed layer published a packet");
      check(!tx.copy(dst.data(), 0, 0, host.data(), host.data(), stream), "failed layer must use original scales");
    }
    check(nothing_live(), "partial setup leaked a CUDA allocation, stream or event");
  }
  probe = {};
  {
    PrefillTransport tx(layout, half, 2, true, true);
    tx.prepare(0, 1, host.data(), host.data());
    check(tx.packet_bytes(0, 0) && probe.pinned == 1, "successful layer not published");
    // An unpacked raw record on a different layer still has caller-stream work.
    check(tx.copy(dst.data(), 1, 0, host.data(), host.data(), stream), "batch was not submitted");
    fail_next_new = true;
    tx.prepare(0, 1, host.data(), host.data());
    check(!tx.packet_bytes(0, 0) && !tx.host_bytes() && !probe.pending, "replacement left a stale packet after host allocation failure");
    tx.prepare(0, 1, host.data(), host.data());
    check(tx.packet_bytes(0, 0), "layer did not recover once host memory returned");
    tx.copy(dst.data(), 1, 0, host.data(), host.data(), stream);
  }
  check(nothing_live() && !probe.pending && probe.fences == 2, "destruction missed the caller-stream copy");
  for (auto error : {cudaErrorNotSupported, cudaErrorCallRequiresNewerDriver}) {
    probe = {}; probe.batch_error = error;
    PrefillTransport tx(layout, half, 1, true, false);
    check(tx.copy(dst.data(), 0, 0, host.data(), host.data(), stream), "ordinary copies were not issued");
    check(probe.batch == 1 && probe.individual == 12, "unsupported batch must perform twelve original copies");
    check(!tx.copy(dst.data(), 0, 0, host.data(), host.data(), stream), "unsupported batch must stay disabled");
  }
  probe = {}; probe.fail = Fail::bad_device;
  bool surfaced = false;
  try { PrefillTransport tx(layout, half, 1, false, true); tx.prepare(0, 1, host.data(), host.data()); }
  catch (const DeviceOutOfMemory& e) { surfaced = e.cause == cudaErrorLaunchFailure; }
  check(surfaced, "an earlier asynchronous CUDA fault was misclassified as scratch OOM");
  const pid_t child = fork();
  check(child >= 0, "fork");
  if (child == 0) {
    probe = {}; probe.batch_error = cudaErrorLaunchFailure;
    PrefillTransport tx(layout, half, 1, true, false);
    tx.copy(dst.data(), 0, 0, host.data(), host.data(), stream);
    _exit(0);
  }
  int status = 0; check(waitpid(child, &status, 0) == child && WIFSIGNALED(status) && WTERMSIG(status) == SIGABRT,
                        "batch swallowed an asynchronous CUDA fault");
  puts("prefill transport fault, fallback and lifetime checks passed");
}
