// SPDX-License-Identifier: MIT
// Copyright (c) 2026 The Eke Hive Authors
#pragma once
#ifdef __linux__
#include <sys/eventfd.h>
#else
#include <fcntl.h>
#endif
#include <sys/socket.h>
#include <poll.h>
#include <unistd.h>
#include <cerrno>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <deque>
#include <map>
#include <mutex>
#include <string>
#include <stdexcept>
#include <thread>
#include <vector>

#include "hive/clock.h"

namespace hive {
// Owns accepted fds until the producer calls finish AND queued bytes are drained.
// A failed peer's fd is retained until finish, preventing fd-reuse/ABA while an
// engine request still holds the integer. No inference deadline is imposed.
class SocketWriter {
  struct Peer { std::deque<std::string> queue; size_t offset=0, bytes=0; bool finished=false, failed=false;
                std::chrono::steady_clock::time_point finished_at; };
#ifdef MSG_NOSIGNAL
  static constexpr int kSendFlags = MSG_NOSIGNAL | MSG_DONTWAIT;
#else
  static constexpr int kSendFlags = MSG_DONTWAIT;
#endif
  std::mutex mu_;
  std::map<int, Peer> peers_;
  int last_fd_ = -1;
  Peer* last_peer_ = nullptr;
#ifdef __linux__
  int wake_ = eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK);
  int wake_w_ = wake_;
#else
  int wake_ = -1;
  int wake_w_ = -1;
#endif
  bool stop_=false;
  size_t max_bytes_;
  int drain_ms_;
  std::thread worker_;
  Peer* find_peer_locked(int fd) {
    if (fd == last_fd_ && last_peer_) return last_peer_;
    auto it = peers_.find(fd);
    if (it == peers_.end()) return nullptr;
    last_fd_ = fd;
    last_peer_ = &it->second;
    return last_peer_;
  }
  void wake() { uint64_t one=1; ssize_t n; do { n=::write(wake_w_, &one, sizeof(one)); } while(n<0 && errno==EINTR); }
  void loop() {
    std::vector<pollfd> fds;
    fds.reserve(64);
    for (;;) {
      fds.clear();
      fds.push_back({wake_, POLLIN, 0});
      int timeout=-1;
      {
        std::lock_guard<std::mutex> lock(mu_);
        if (stop_) return;
        for (auto it=peers_.begin(); it!=peers_.end();) {
          auto& p=it->second;
          if(p.finished && drain_ms_>0) {
            const auto elapsed=std::chrono::duration_cast<std::chrono::milliseconds>(hive::SteadyClock::now()-p.finished_at).count();
            const int left=std::max(0,drain_ms_-(int)elapsed);
            if(!left) p.failed=true;
            timeout=timeout<0?left:std::min(timeout,left);
          }
          if (p.finished && (p.failed || p.queue.empty())) {
            if (it->first == last_fd_) { last_fd_ = -1; last_peer_ = nullptr; }
            ::close(it->first);
            it=peers_.erase(it);
            continue;
          }
          if (!p.failed && !p.queue.empty()) fds.push_back({it->first, POLLOUT, 0});
          ++it;
        }
      }
      if (::poll(fds.data(), fds.size(), timeout)<0) continue;
      if (fds[0].revents) {
        uint64_t buf[8];
        ssize_t n;
        do { n=::read(wake_, buf, sizeof(buf)); } while((n<0 && errno==EINTR) || n==(ssize_t)sizeof(buf));
      }
      std::lock_guard<std::mutex> lock(mu_);
      for (size_t i=1; i<fds.size(); ++i) {
        if (!fds[i].revents) continue;
        Peer* pp = find_peer_locked(fds[i].fd);
        if (!pp || pp->failed) continue;
        Peer& p = *pp;
        while (!p.queue.empty()) {
          auto& data=p.queue.front();
          const ssize_t n=::send(fds[i].fd, data.data()+p.offset, data.size()-p.offset, kSendFlags);
          if (n>0) {
            p.offset+=(size_t)n; p.bytes-=(size_t)n;
            if (p.offset==data.size()) { p.queue.pop_front(); p.offset=0; }
            else break;
          } else if (n<0 && errno==EINTR) {
            continue;
          } else if (n<0 && (errno==EAGAIN || errno==EWOULDBLOCK)) {
            break;
          } else {
            p.failed=true; p.queue.clear(); p.bytes=0; break;
          }
        }
      }
    }
  }
 public:
  // test_host_cpu: a non-reading socket with a 4KiB send buffer would stall a
  // blocking write_all at 4MiB. Bound queued output, not generation time;
  // after terminal finish allow 30s to drain, then reclaim the abandoned fd.
  explicit SocketWriter(size_t max_bytes=8u<<20,int drain_ms=30000):max_bytes_(max_bytes),drain_ms_(drain_ms) {
#ifndef __linux__
    int pfd[2] = {-1, -1};
    if (::pipe(pfd) == 0) {
      for (int k = 0; k < 2; ++k) {
        const int fl = ::fcntl(pfd[k], F_GETFL, 0);
        if (fl >= 0) ::fcntl(pfd[k], F_SETFL, fl | O_NONBLOCK);
        ::fcntl(pfd[k], F_SETFD, FD_CLOEXEC);
      }
      wake_ = pfd[0];
      wake_w_ = pfd[1];
    }
#endif
    if(wake_<0) throw std::runtime_error("eventfd unavailable");
    worker_=std::thread([this]{loop();});
  }
  ~SocketWriter() {
    { std::lock_guard<std::mutex> lock(mu_); stop_=true; }
    wake(); worker_.join();
    for (auto& [fd,p]:peers_) ::close(fd);
    ::close(wake_);
    if (wake_w_ >= 0 && wake_w_ != wake_) ::close(wake_w_);
  }
  void add(int fd) {
#ifndef __linux__
    const int fl = ::fcntl(fd, F_GETFL, 0);
    if (fl >= 0) ::fcntl(fd, F_SETFL, fl | O_NONBLOCK);
#endif
#ifdef SO_NOSIGPIPE
    int one = 1;
    ::setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
    std::lock_guard<std::mutex> lock(mu_);
    auto [it, _] = peers_.emplace(fd, Peer{});
    last_fd_ = fd;
    last_peer_ = &it->second;
  }
  // Zero-allocation fast path for stack-formatted streaming token packets (`{"id":<tok>}\n`).
  bool send_buf(int fd, const char* ptr, size_t len) {
    { std::lock_guard<std::mutex> lock(mu_);
      Peer* pp = find_peer_locked(fd);
      if (!pp || pp->failed || pp->finished) return false;
      Peer& p = *pp;
      if (len > max_bytes_ || p.bytes > max_bytes_ - len) {
        p.failed=true; p.queue.clear(); p.bytes=0; wake(); return false;
      }
      if (p.queue.empty()) {
        ssize_t n;
        do { n=::send(fd, ptr, len, kSendFlags); } while(n<0 && errno==EINTR);
        if (n<0 && errno!=EAGAIN && errno!=EWOULDBLOCK) { p.failed=true; p.bytes=0; wake(); return false; }
        if (n>=0 && (size_t)n==len) return true;
        const size_t sent = n > 0 ? (size_t)n : 0;
        p.bytes += len - sent;
        p.queue.emplace_back(ptr + sent, len - sent);
      } else {
        p.bytes += len;
        p.queue.emplace_back(ptr, len);
      }
    }
    wake(); return true;
  }
  bool send(int fd, std::string data) {
    { std::lock_guard<std::mutex> lock(mu_);
      Peer* pp = find_peer_locked(fd);
      if (!pp || pp->failed || pp->finished) return false;
      Peer& p = *pp;
      if(data.size()>max_bytes_ || p.bytes>max_bytes_-data.size()) {
        p.failed=true;p.queue.clear();p.bytes=0;wake();return false;
      }
      // If the queue is empty, try one non-blocking send on the engine thread so that a vanished peer
      //   (EPIPE/ECONNRESET) is reported by this call itself; otherwise the writer thread would only notice it later
      //   and the engine would run one more prefill chunk. An unsent remainder or EAGAIN is queued (order preserved).
      if (p.queue.empty()) {
        ssize_t n;
        do { n=::send(fd, data.data(), data.size(), kSendFlags); } while(n<0 && errno==EINTR);
        if (n<0 && errno!=EAGAIN && errno!=EWOULDBLOCK) { p.failed=true; p.bytes=0; wake(); return false; }  // same rule as loop()
        if (n>=0 && (size_t)n==data.size()) return true;
        if (n>0) data.erase(0,(size_t)n);
      }
      p.bytes+=data.size();
      p.queue.push_back(std::move(data));
    }
    wake(); return true;
  }
  // Graceful stop (hived HIVE_GRACEFUL_STOP_S): wait until finished connections have flushed their remaining bytes
  //   and closed (bounded by ms). Returns true when no connection is left. The destructor drops queues and closes
  //   immediately, so call this first when the final messages must be delivered.
  bool wait_idle(int ms) {
    const auto until=hive::SteadyClock::now()+std::chrono::milliseconds(ms);
    for (;;) {
      { std::lock_guard<std::mutex> lock(mu_); if (peers_.empty()) return true; }
      if (std::chrono::steady_clock::now()>=until) return false;
      wake(); std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
  }
  void finish(int fd) {
    { std::lock_guard<std::mutex> lock(mu_); Peer* p = find_peer_locked(fd); if(p && !p->finished) {
        p->finished=true;p->finished_at=std::chrono::steady_clock::now(); } }
    wake();
  }
};
} // namespace hive
