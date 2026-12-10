// SPDX-License-Identifier: MIT
// Copyright (c) 2026 The Eke Hive Authors
// PLE hash and table — see hive/qwen/ple.h.
//   RAM table: every shard copied once into pinned host memory (47.7 GiB); a lookup is 16 memcpy of 160 B per token.
//   SSD table (HIVE_QWEN_PLE=ssd): the shards stay in the checkpoint file; rows are read with O_DIRECT pread by a thread pool into a row
//     cache (CLOCK, hive/engram_ssd.h EngramRowCache), with read-ahead as soon as a request's tokens are known (rows depend only on token
//     ids). The design and the reasons are those of HIVE_ENGRAM_SSD (engram_ssd.h header: one row = one read, IOPS bought with queue
//     depth). A row that cannot be read after the retries fails the request (never computed on bytes we do not have).
//   Switches: HIVE_QWEN_PLE = ram (default) | ssd · HIVE_QWEN_PLE_SSD_CACHE_MB (default 2048) · HIVE_QWEN_PLE_SSD_THREADS (default 64).
#include "hive/qwen/ple.h"

#include <fcntl.h>
#ifdef __linux__
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/statvfs.h>
#endif
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <unordered_map>

#include <cuda_runtime.h>

#include "hive/clock.h"
#include "hive/common.h"
#include "hive/engram_ssd.h"

namespace hive::qwen {

namespace {

struct Shards {
  std::vector<const TensorInfo*> t;   // valid only while the checkpoint is open (hived releases it after startup — the RAM copy is made before)
  std::vector<const TensorInfo*> sc;  // NVFP4 table: each shard's E4M3 block scales [rows, head_dim/16] (empty for the FP8 table)
  std::vector<uint64_t> off;          // file offset of each shard's data (kept: the SSD reader needs it after the release)
  std::vector<int64_t> start;   // first global row of each shard
  int64_t rows = 0;
  int head_dim = kPleHeadDim;   // 160 (FN 2560) or 128 (Qwen4 2048)
  size_t shard_of(int64_t r) const { return (size_t)(std::upper_bound(start.begin(), start.end(), r) - start.begin()) - 1; }
};


// Persistent thread pool for PLE RAM gathers (avoids per-chunk std::thread spawn/join overhead)
class PlePool {
 public:
  explicit PlePool(int nt) : nt_(std::max(1, nt)) {
    for (int i = 0; i < nt_; ++i) workers_.emplace_back([this, i] { loop(i); });
  }
  ~PlePool() {
    { std::lock_guard<std::mutex> lk(mu_); stop_ = true; ++gen_; }
    cv_.notify_all();
    for (auto& t : workers_) t.join();
  }
  void run(int n, const std::function<void(int, int)>& fn) {
    if (n < 512 || nt_ <= 1) { fn(0, n); return; }
    std::unique_lock<std::mutex> lk(mu_);
    fn_ = &fn; n_ = n; err_.clear(); done_ = 0; ++gen_;
    cv_.notify_all();
    cv_done_.wait(lk, [&] { return done_ == nt_; });
    if (!err_.empty()) throw std::runtime_error(err_);
  }
 private:
  void loop(int k) {
    uint64_t g = 0;
    for (;;) {
      std::unique_lock<std::mutex> lk(mu_);
      cv_.wait(lk, [&] { return gen_ != g; });
      if (stop_) return;
      g = gen_;
      const int n = n_;
      const auto* fn = fn_;
      lk.unlock();
      std::string e;
      try {
        (*fn)((int)((int64_t)n * k / nt_), (int)((int64_t)n * (k + 1) / nt_));
      } catch (const std::exception& ex) { e = ex.what(); }
      lk.lock();
      if (!e.empty() && err_.empty()) err_ = std::move(e);
      if (++done_ == nt_) cv_done_.notify_one();
    }
  }
  int nt_ = 1, n_ = 0, done_ = 0;
  uint64_t gen_ = 0;
  bool stop_ = false;
  const std::function<void(int, int)>* fn_ = nullptr;
  std::string err_;
  std::mutex mu_;
  std::condition_variable cv_, cv_done_;
  std::vector<std::thread> workers_;
};

// ---- RAM ----------------------------------------------------------------------------------------------------------------------------------
bool ple_use_thp() {
#ifdef __linux__
  const char* e = getenv("HIVE_QWEN_PLE_THP");
  return !(e && std::strcmp(e, "0") == 0);
#else
  return false;
#endif
}

bool ple_use_shared() {
#ifdef __linux__
  const char* e = getenv("HIVE_QWEN_PLE_SHARED");
  return e && *e && std::strcmp(e, "0") != 0;
#else
  return false;
#endif
}

#ifdef __linux__
struct PleShmHeader {
  uint64_t magic;
  uint32_t version;
  uint32_t flags;      // bit 0: nvfp4
  int64_t rows;
  int32_t head_dim;
  int32_t reserved;
  uint64_t data_bytes;
  uint64_t scale_bytes;
  uint64_t fingerprint;
  uint64_t ready;      // 1 once fully populated
};

constexpr uint64_t kPleShmMagic = 0x48495645504C4531ULL;  // "HIVEPLE1"
constexpr uint32_t kPleShmVersion = 1;
constexpr size_t kPleShmHeaderBytes = 4096;

uint64_t fnv1a_mix(uint64_t h, const void* p, size_t n) {
  const auto* b = static_cast<const uint8_t*>(p);
  for (size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 1099511628211ULL; }
  return h;
}

uint64_t ple_fingerprint(const Shards& s, const std::vector<std::string>& paths, bool nv) {
  uint64_t h = 14695981039346656037ULL;
  const uint64_t meta[3] = {(uint64_t)s.rows, (uint64_t)s.head_dim, (uint64_t)(nv ? 1 : 0)};
  h = fnv1a_mix(h, meta, sizeof(meta));
  for (size_t i = 0; i < s.t.size(); ++i) {
    if (i < paths.size()) h = fnv1a_mix(h, paths[i].data(), paths[i].size());
    h = fnv1a_mix(h, &s.off[i], sizeof(s.off[i]));
    h = fnv1a_mix(h, &s.start[i], sizeof(s.start[i]));
    const size_t n = s.t[i]->nbytes;
    const size_t sample = std::min<size_t>(n, 64);
    if (sample > 0) {
      h = fnv1a_mix(h, s.t[i]->data, sample);
      h = fnv1a_mix(h, s.t[i]->data + (n - sample), sample);
    }
    if (nv && i < s.sc.size() && s.sc[i]->nbytes > 0) {
      const size_t sn = s.sc[i]->nbytes;
      const size_t ss = std::min<size_t>(sn, 32);
      h = fnv1a_mix(h, s.sc[i]->data, ss);
    }
  }
  return h;
}

struct PleSharedMapping {
  uint8_t* base = nullptr;
  size_t total_bytes = 0;
  bool attached = false;

  bool open_or_create(const Shards& s, const std::vector<std::string>& paths, bool nv,
                      size_t data_bytes, size_t scale_bytes,
                      const std::function<void(uint8_t* data, uint8_t* scale)>& populate) {
    const char* dir_env = getenv("HIVE_QWEN_PLE_SHARED_DIR");
    const std::string dir = (dir_env && *dir_env) ? std::string(dir_env) : std::string("/dev/shm");
    const uint64_t fp = ple_fingerprint(s, paths, nv);
    char tag[32];
    snprintf(tag, sizeof(tag), "%016llx", (unsigned long long)fp);
    const std::string lock_path = dir + "/hive_ple_" + tag + ".lock";
    const std::string bin_path = dir + "/hive_ple_" + tag + ".bin";
    const size_t total = kPleShmHeaderBytes + data_bytes + scale_bytes;

    int lfd = ::open(lock_path.c_str(), O_CREAT | O_RDWR | O_CLOEXEC, 0644);
    if (lfd < 0) {
      fprintf(stderr, "[qwen] ⚠️HIVE_QWEN_PLE_SHARED: cannot open lock %s (%s) — falling back to private RAM\n",
              lock_path.c_str(), strerror(errno));
      return false;
    }
    struct FdGuard { int fd; ~FdGuard() { if (fd >= 0) ::close(fd); } };
    FdGuard lg{lfd};
    if (::flock(lfd, LOCK_EX) != 0) {
      fprintf(stderr, "[qwen] ⚠️HIVE_QWEN_PLE_SHARED: flock(%s) failed (%s) — falling back to private RAM\n",
              lock_path.c_str(), strerror(errno));
      return false;
    }

    int fd = ::open(bin_path.c_str(), O_CREAT | O_RDWR | O_CLOEXEC, 0644);
    if (fd < 0) {
      fprintf(stderr, "[qwen] ⚠️HIVE_QWEN_PLE_SHARED: cannot open %s (%s) — falling back to private RAM\n",
              bin_path.c_str(), strerror(errno));
      return false;
    }
    FdGuard fg{fd};

    auto hdr_matches = [&](const PleShmHeader& h) {
      return h.magic == kPleShmMagic && h.version == kPleShmVersion && h.flags == (nv ? 1u : 0u) &&
             h.rows == s.rows && h.head_dim == s.head_dim && h.data_bytes == data_bytes &&
             h.scale_bytes == scale_bytes && h.fingerprint == fp && h.ready == 1;
    };

    struct stat st{};
    if (::fstat(fd, &st) == 0 && (size_t)st.st_size == total) {
      void* p = ::mmap(nullptr, total, PROT_READ, MAP_SHARED, fd, 0);
      if (p != MAP_FAILED) {
        const auto* h = static_cast<const PleShmHeader*>(p);
        if (hdr_matches(*h)) {
          (void)::madvise(p, total, MADV_HUGEPAGE);
          base = static_cast<uint8_t*>(p);
          total_bytes = total;
          attached = true;
          fprintf(stderr, "[qwen] PLE table attached to shared RAM (%s): %lld rows × %d · %.1f GiB (0 s copy)\n",
                  bin_path.c_str(), (long long)s.rows, s.head_dim, (data_bytes + scale_bytes) / 1073741824.0);
          return true;
        }
        ::munmap(p, total);
      }
    }

    struct statvfs sv{};
    if (::fstatvfs(fd, &sv) == 0) {
      const uint64_t avail = (uint64_t)sv.f_bavail * (uint64_t)sv.f_frsize;
      const uint64_t existing = (st.st_size > 0) ? (uint64_t)st.st_size : 0ULL;
      if (avail + existing < total) {
        fprintf(stderr, "[qwen] ⚠️HIVE_QWEN_PLE_SHARED: %s has %.2f GiB free, need %.2f GiB (use --shm-size / --ipc=host or HIVE_QWEN_PLE_SHARED_DIR) — falling back to private RAM\n",
                dir.c_str(), (avail + existing) / 1073741824.0, total / 1073741824.0);
        return false;
      }
    }

    if (::ftruncate(fd, (off_t)total) != 0) {
      fprintf(stderr, "[qwen] ⚠️HIVE_QWEN_PLE_SHARED: ftruncate(%s, %.2f GiB) failed (%s) — falling back to private RAM\n",
              bin_path.c_str(), total / 1073741824.0, strerror(errno));
      return false;
    }

    void* rw = ::mmap(nullptr, total, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (rw == MAP_FAILED) {
      fprintf(stderr, "[qwen] ⚠️HIVE_QWEN_PLE_SHARED: mmap RW failed (%s) — falling back to private RAM\n", strerror(errno));
      return false;
    }
    (void)::madvise(rw, total, MADV_HUGEPAGE);
    auto* hdr = static_cast<PleShmHeader*>(rw);
    std::memset(hdr, 0, kPleShmHeaderBytes);
    const double t0 = hive::mono_ms();
    uint8_t* dp = static_cast<uint8_t*>(rw) + kPleShmHeaderBytes;
    uint8_t* sp = scale_bytes ? (dp + data_bytes) : nullptr;
    populate(dp, sp);
    hdr->magic = kPleShmMagic;
    hdr->version = kPleShmVersion;
    hdr->flags = nv ? 1u : 0u;
    hdr->rows = s.rows;
    hdr->head_dim = s.head_dim;
    hdr->reserved = 0;
    hdr->data_bytes = data_bytes;
    hdr->scale_bytes = scale_bytes;
    hdr->fingerprint = fp;
    std::atomic_thread_fence(std::memory_order_release);
    hdr->ready = 1;
    ::munmap(rw, total);

    void* ro = ::mmap(nullptr, total, PROT_READ, MAP_SHARED, fd, 0);
    if (ro == MAP_FAILED) {
      fprintf(stderr, "[qwen] ⚠️HIVE_QWEN_PLE_SHARED: mmap RO failed (%s) — falling back to private RAM\n", strerror(errno));
      return false;
    }
    (void)::madvise(ro, total, MADV_HUGEPAGE);
    base = static_cast<uint8_t*>(ro);
    total_bytes = total;
    attached = false;
    fprintf(stderr, "[qwen] PLE table published to shared RAM (%s): %lld rows × %d · %.1f GiB in %.1f s\n",
            bin_path.c_str(), (long long)s.rows, s.head_dim, (data_bytes + scale_bytes) / 1073741824.0, (hive::mono_ms() - t0) / 1000);
    return true;
  }

  void release() {
    if (base) { ::munmap(base, total_bytes); base = nullptr; total_bytes = 0; }
  }
  ~PleSharedMapping() { release(); }
};
#endif

uint8_t* alloc_ple_host(size_t bytes, bool want_thp, bool& mapped_out) {
  mapped_out = false;
#ifdef __linux__
  if (want_thp) {
    void* p = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p != MAP_FAILED) {
      (void)::madvise(p, bytes, MADV_HUGEPAGE);
      mapped_out = true;
      return static_cast<uint8_t*>(p);
    }
    fprintf(stderr, "[qwen] PLE THP mmap(%.1f GiB) failed — falling back to pinned host memory\n", bytes / 1073741824.0);
  }
#else
  (void)want_thp;
#endif
  uint8_t* p = nullptr;
  CUDA_CHECK(cudaHostAlloc((void**)&p, bytes, cudaHostAllocDefault));
  return p;
}

void free_ple_host(uint8_t* p, size_t bytes, bool mapped) {
  if (!p) return;
#ifdef __linux__
  if (mapped) { ::munmap(p, bytes); return; }
#else
  (void)bytes; (void)mapped;
#endif
  cudaFreeHost(p);
}

class PleRam final : public PleTable {
 public:
  PleRam(const Shards& s, const std::vector<std::string>& paths) : rows_(s.rows), hd_(s.head_dim) {
    bytes_ = (size_t)rows_ * hd_;
    auto fill = [&](uint8_t* dst, uint8_t*) {
      std::atomic<size_t> next{0};
      const int nt = std::max(8, std::min(32, (int)std::thread::hardware_concurrency()));
      std::vector<std::thread> th;
      for (int k = 0; k < nt; ++k)
        th.emplace_back([&] {
          for (size_t i; (i = next.fetch_add(1)) < s.t.size();)
            std::memcpy(dst + (size_t)s.start[i] * hd_, s.t[i]->data, s.t[i]->nbytes);
        });
      for (auto& x : th) x.join();
    };
#ifdef __linux__
    if (ple_use_shared() && shm_.open_or_create(s, paths, false, bytes_, 0, fill)) {
      data_ = shm_.base + kPleShmHeaderBytes;
      shared_ = true;
      return;
    }
#else
    (void)paths;
#endif
    data_ = alloc_ple_host(bytes_, ple_use_thp(), mapped_);
    const double t0 = hive::mono_ms();
    fill(data_, nullptr);
    fprintf(stderr, "[qwen] PLE table in RAM: %lld rows × %d B · %.1f GiB %s in %.1f s\n", (long long)rows_, hd_, bytes_ / 1073741824.0,
            mapped_ ? "THP" : "pinned", (hive::mono_ms() - t0) / 1000);
  }
  ~PleRam() override { if (!shared_) free_ple_host(data_, bytes_, mapped_); }
  void gather(const int64_t* rows, int n, uint8_t* dst) override {
    auto run = [&](int a, int b) {
      for (int i = a; i < b; ++i)
        for (int j = 0; j < kPleHeads; ++j) {
          const int64_t r = rows[(size_t)i * kPleHeads + j];
          if (!(r >= 0 && r < rows_)) throw std::runtime_error("PLE row range");
          std::memcpy(dst + ((size_t)i * kPleHeads + j) * hd_, data_ + (size_t)r * hd_, hd_);
        }
    };
    pool_.run(n, run);
  }
  size_t host_bytes() const override { return bytes_; }
  const char* kind() const override { return "ram"; }
  int head_dim() const override { return hd_; }

 private:
  int64_t rows_;
  int hd_ = kPleHeadDim;
  size_t bytes_ = 0;
  uint8_t* data_ = nullptr;
  bool mapped_ = false;
  bool shared_ = false;
#ifdef __linux__
  PleSharedMapping shm_;
#endif
  PlePool pool_{std::min(16, std::max(4, (int)std::thread::hardware_concurrency() / 2))};
};

// ---- RAM, NVFP4 (FP4-Local) ----------------------------------------------------------------------------------------------------------------
//   two host arrays (data [rows, hd/2] · scales [rows, hd/16]) copied shard by shard; a lookup copies hd/2 + hd/16 bytes into the row's
//   hd-byte slot (ple_dequant_nvfp4 reads them there)
class PleRamNv final : public PleTable {
 public:
  PleRamNv(const Shards& s, const std::vector<std::string>& paths) : rows_(s.rows), hd_(s.head_dim), nv_data_(s.head_dim / 2), nv_scale_(s.head_dim / 16) {
    data_bytes_ = (size_t)rows_ * nv_data_;
    scale_bytes_ = (size_t)rows_ * nv_scale_;
    bytes_ = data_bytes_ + scale_bytes_;
    auto fill = [&](uint8_t* dp, uint8_t* sp) {
      std::atomic<size_t> next{0};
      const int nt = std::max(8, std::min(32, (int)std::thread::hardware_concurrency()));
      std::vector<std::thread> th;
      for (int k = 0; k < nt; ++k)
        th.emplace_back([&] {
          for (size_t i; (i = next.fetch_add(1)) < s.t.size();) {
            std::memcpy(dp + (size_t)s.start[i] * nv_data_, s.t[i]->data, s.t[i]->nbytes);
            std::memcpy(sp + (size_t)s.start[i] * nv_scale_, s.sc[i]->data, s.sc[i]->nbytes);
          }
        });
      for (auto& x : th) x.join();
    };
#ifdef __linux__
    if (ple_use_shared() && shm_.open_or_create(s, paths, true, data_bytes_, scale_bytes_, fill)) {
      data_ = shm_.base + kPleShmHeaderBytes;
      scale_ = data_ + data_bytes_;
      shared_ = true;
      return;
    }
#else
    (void)paths;
#endif
    const bool thp = ple_use_thp();
    data_ = alloc_ple_host(data_bytes_, thp, data_mapped_);
    scale_ = alloc_ple_host(scale_bytes_, thp, scale_mapped_);
    const double t0 = hive::mono_ms();
    fill(data_, scale_);
    fprintf(stderr, "[qwen] PLE table in RAM (NVFP4): %lld rows × %d · %.1f GiB %s in %.1f s\n", (long long)rows_, hd_, bytes_ / 1073741824.0,
            (data_mapped_ && scale_mapped_) ? "THP" : "pinned", (hive::mono_ms() - t0) / 1000);
  }
  ~PleRamNv() override {
    if (!shared_) {
      free_ple_host(data_, data_bytes_, data_mapped_);
      free_ple_host(scale_, scale_bytes_, scale_mapped_);
    }
  }
  void gather(const int64_t* rows, int n, uint8_t* dst) override {
    auto run = [&](int a, int b) {
      for (int i = a; i < b; ++i)
        for (int j = 0; j < kPleHeads; ++j) {
          const int64_t r = rows[(size_t)i * kPleHeads + j];
          if (!(r >= 0 && r < rows_)) throw std::runtime_error("PLE row range");
          uint8_t* d = dst + ((size_t)i * kPleHeads + j) * hd_;
          std::memcpy(d, data_ + (size_t)r * nv_data_, nv_data_);
          std::memcpy(d + nv_data_, scale_ + (size_t)r * nv_scale_, nv_scale_);
        }
    };
    pool_.run(n, run);
  }
  size_t host_bytes() const override { return bytes_; }
  const char* kind() const override { return "ram"; }
  int head_dim() const override { return hd_; }

 private:
  int64_t rows_;
  int hd_ = kPleHeadDim, nv_data_ = kPleHeadDim / 2, nv_scale_ = kPleHeadDim / 16;
  size_t data_bytes_ = 0, scale_bytes_ = 0, bytes_ = 0;
  uint8_t* data_ = nullptr;
  uint8_t* scale_ = nullptr;
  bool data_mapped_ = false, scale_mapped_ = false;
  bool shared_ = false;
#ifdef __linux__
  PleSharedMapping shm_;
#endif
  PlePool pool_{std::min(16, std::max(4, (int)std::thread::hardware_concurrency() / 2))};
};

// ---- SSD ----------------------------------------------------------------------------------------------------------------------------------
class PleSsd final : public PleTable {
 public:
  PleSsd(const Shards& s, const std::vector<std::string>& paths, size_t cache_bytes, int threads) : sh_(s), hd_(s.head_dim) {
    HIVE_CHECK(paths.size() == s.t.size(), "PLE ssd: shard path count mismatch");
    sh_.t.clear();  // TensorInfo pointers die with Checkpoint::release_all — only offsets and row starts are used
    std::unordered_map<std::string, size_t> path_idx;
    shard_file_.reserve(paths.size());
    int direct_n = 0;
    for (const std::string& p : paths) {
      auto it = path_idx.find(p);
      if (it != path_idx.end()) {
        shard_file_.push_back(it->second);
        continue;
      }
      auto f = std::make_unique<File>();
      f->fd = ::open(p.c_str(), O_RDONLY | O_CLOEXEC | O_DIRECT);
      f->direct = f->fd >= 0;
      if (f->fd < 0) {
        f->fd = ::open(p.c_str(), O_RDONLY | O_CLOEXEC);
        if (f->fd < 0) throw std::runtime_error("PLE ssd: cannot open " + p + ": " + strerror(errno));
        fprintf(stderr, "[qwen] ⚠️PLE ssd: O_DIRECT open failed for %s — buffered reads (the page cache will grow)\n", p.c_str());
      } else {
        ++direct_n;
      }
      const size_t idx = files_.size();
      path_idx.emplace(p, idx);
      files_.push_back(std::move(f));
      shard_file_.push_back(idx);
    }
    const size_t per_row = (size_t)hd_ + sizeof(EngramRowCache::Entry) + 16;
    cache_.init(cache_bytes / per_row, hd_);
    for (int i = 0; i < threads; ++i) workers_.emplace_back([this] { worker(); });
    const char* io_mode = direct_n == (int)files_.size() ? "O_DIRECT" : (direct_n == 0 ? "buffered" : "mixed");
    if (files_.size() == 1) {
      fprintf(stderr, "[qwen] PLE table on SSD: %lld rows × %d B in %s · %s · row cache %.0f MiB · %d readers\n", (long long)s.rows, hd_,
              paths[0].c_str(), io_mode, cache_.bytes() / 1048576.0, threads);
    } else {
      fprintf(stderr, "[qwen] PLE table on SSD: %lld rows × %d B across %zu files (%s, ...) · %s · row cache %.0f MiB · %d readers\n",
              (long long)s.rows, hd_, files_.size(), paths[0].c_str(), io_mode, cache_.bytes() / 1048576.0, threads);
    }
  }
  ~PleSsd() override {
    { std::lock_guard<std::mutex> lk(mu_); stop_ = true; }
    cv_.notify_all();
    for (auto& t : workers_) t.join();
  }
  void prefetch(const int64_t* rows, int n) override {
    if (cache_.empty()) return;
    const uint32_t ep = ++epoch_;
    std::vector<Job> jobs;
    for (size_t i = 0; i < (size_t)n * kPleHeads; ++i) {
      const int64_t r = rows[i];
      if (!(r >= 0 && r < sh_.rows)) continue;
      EngramRowCache::Shard& S = cache_.shard_of((uint64_t)r);
      std::lock_guard<std::mutex> lk(S.mu);
      if (cache_.find(S, (uint64_t)r) != EngramRowCache::NONE) continue;
      const uint32_t e = cache_.alloc(S, ep);
      if (e == EngramRowCache::NONE) break;  // only protected / in-flight entries left: the lookup reads directly
      cache_.insert(S, (uint64_t)r, e);
      EngramRowCache::Entry& E = cache_.e(e);
      E.state = EngramRowCache::LOADING; E.pins = 0; E.prot = ep + 1; E.ref = 1;
      jobs.push_back(Job{r, e, nullptr, nullptr});
    }
    push(jobs, false);
  }
  void gather(const int64_t* rows, int n, uint8_t* dst) override {
    const size_t total = (size_t)n * kPleHeads;
    for (size_t i = 0; i < total; ++i) if (!(rows[i] >= 0 && rows[i] < sh_.rows)) throw std::runtime_error("PLE row range");
    const uint32_t ep = epoch_.load();
    struct Wait { uint32_t e; uint64_t key; uint8_t* dst; };
    std::vector<Wait> waits;
    std::vector<Job> jobs;
    Waiter bw;
    for (size_t i = 0; i < total; ++i) {
      const int64_t r = rows[i];
      uint8_t* d = dst + i * hd_;
      if (cache_.empty()) { jobs.push_back(Job{r, EngramRowCache::NONE, d, &bw}); continue; }
      EngramRowCache::Shard& S = cache_.shard_of((uint64_t)r);
      std::lock_guard<std::mutex> lk(S.mu);
      uint32_t e = cache_.find(S, (uint64_t)r);
      if (e != EngramRowCache::NONE) {
        EngramRowCache::Entry& E = cache_.e(e);
        if (E.state == EngramRowCache::READY) { std::memcpy(d, cache_.data(e), hd_); E.ref = 1; E.prot = 0; ++hit_; continue; }
        E.pins++;
        if (E.state == EngramRowCache::FAILED) { E.state = EngramRowCache::LOADING; jobs.push_back(Job{r, e, nullptr, nullptr}); }
        waits.push_back({e, (uint64_t)r, d});
        continue;
      }
      e = cache_.alloc(S, ep);
      if (e == EngramRowCache::NONE) { jobs.push_back(Job{r, EngramRowCache::NONE, d, &bw}); continue; }
      cache_.insert(S, (uint64_t)r, e);
      EngramRowCache::Entry& E = cache_.e(e);
      E.state = EngramRowCache::LOADING; E.pins = 1; E.prot = 0; E.ref = 1;
      waits.push_back({e, (uint64_t)r, d});
      jobs.push_back(Job{r, e, nullptr, nullptr});
    }
    { std::lock_guard<std::mutex> lk(bw.mu); for (const Job& j : jobs) if (j.e == EngramRowCache::NONE) bw.pending++; }
    push(jobs, true);
    std::string err;
    for (const Wait& w : waits) {
      EngramRowCache::Shard& S = cache_.shard_of(w.key);
      std::unique_lock<std::mutex> lk(S.mu);
      EngramRowCache::Entry& E = cache_.e(w.e);
      S.cv.wait(lk, [&] { return E.state != EngramRowCache::LOADING; });
      if (E.state == EngramRowCache::READY) std::memcpy(w.dst, cache_.data(w.e), hd_);
      else if (err.empty()) err = "PLE ssd read failed (row " + std::to_string(w.key) + ")";
      E.pins--;
      if (E.state == EngramRowCache::FAILED && E.pins == 0) cache_.erase(S, w.e);
    }
    {
      std::unique_lock<std::mutex> lk(bw.mu);
      bw.cv.wait(lk, [&] { return bw.pending == 0; });
      if (bw.failed && err.empty()) err = bw.err;
    }
    if (!err.empty()) throw std::runtime_error(err);
  }
  size_t host_bytes() const override { return cache_.bytes(); }
  const char* kind() const override { return "ssd"; }
  int head_dim() const override { return hd_; }

 private:
  struct Waiter { std::mutex mu; std::condition_variable cv; int pending = 0, failed = 0; std::string err; };
  struct Job { int64_t row; uint32_t e; uint8_t* dst; Waiter* w; };
  void push(std::vector<Job>& jobs, bool urgent) {
    if (jobs.empty()) return;
    { std::lock_guard<std::mutex> lk(mu_); for (auto& j : jobs) { if (urgent) q_.push_front(j); else q_.push_back(j); } }
    cv_.notify_all();
  }
  void worker() {
    std::vector<uint8_t> buf_store(8192 + 4096);
    uint8_t* buf = reinterpret_cast<uint8_t*>(((uintptr_t)buf_store.data() + 4095) & ~(uintptr_t)4095);
    for (;;) {
      Job j;
      {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&] { return stop_ || !q_.empty(); });
        if (stop_ && q_.empty()) return;
        j = q_.front(); q_.pop_front();
      }
      std::string err;
      uint8_t tmp[kPleHeadDim];
      const bool ok = read_row(j.row, j.e == EngramRowCache::NONE ? j.dst : tmp, buf, err);
      if (j.e == EngramRowCache::NONE) {
        std::lock_guard<std::mutex> lk(j.w->mu);
        if (!ok) { j.w->failed++; if (j.w->err.empty()) j.w->err = err; }
        if (--j.w->pending == 0) j.w->cv.notify_all();
        continue;
      }
      EngramRowCache::Shard& S = cache_.shard_of((uint64_t)j.row);
      std::lock_guard<std::mutex> lk(S.mu);
      EngramRowCache::Entry& E = cache_.e(j.e);
      if (ok) { std::memcpy(cache_.data(j.e), tmp, hd_); E.state = EngramRowCache::READY; }
      else { E.state = EngramRowCache::FAILED; if (E.pins == 0) cache_.erase(S, j.e); }
      S.cv.notify_all();
    }
  }
  struct File {
    int fd = -1;
    bool direct = false;
    std::atomic<uint64_t> align{512};
    ~File() { if (fd >= 0) ::close(fd); }
  };
  bool read_row(int64_t r, uint8_t* dst, uint8_t* buf, std::string& err) {
    const size_t si = sh_.shard_of(r);
    File& f = *files_[shard_file_[si]];
    const uint64_t off = sh_.off[si] + (uint64_t)(r - sh_.start[si]) * hd_;
    for (int attempt = 0; attempt <= 3; ++attempt) {
      const uint64_t al = f.direct ? f.align.load() : 1;
      const uint64_t a = off / al * al, len = (off + hd_ - a + al - 1) / al * al;
      const ssize_t got = ::pread(f.fd, buf, len, (off_t)a);
      if (got >= 0 && (uint64_t)got >= off + hd_ - a) { std::memcpy(dst, buf + (off - a), hd_); return true; }
      if (got < 0 && errno == EINVAL && f.direct && f.align < 4096) { f.align = 4096; --attempt; continue; }  // 4 KiB logical blocks
      err = got < 0 ? std::string(strerror(errno)) : "short read";
      std::this_thread::sleep_for(std::chrono::microseconds(attempt == 0 ? 200 : attempt == 1 ? 2000 : 20000));
    }
    return false;
  }
  Shards sh_;
  int hd_ = kPleHeadDim;
  std::vector<std::unique_ptr<File>> files_;
  std::vector<size_t> shard_file_;
  EngramRowCache cache_;
  std::atomic<uint32_t> epoch_{1};
  std::mutex mu_; std::condition_variable cv_;
  std::deque<Job> q_;
  bool stop_ = false;
  std::vector<std::thread> workers_;
  uint64_t hit_ = 0;
};

int64_t i64_scalar(const TensorInfo& t, size_t i) {
  HIVE_CHECK(t.dtype == "I64" && (size_t)t.numel() > i, "PLE: I64 buffer expected: " + t.name);
  int64_t v; std::memcpy(&v, t.data + i * 8, 8); return v;
}

}  // namespace

std::unique_ptr<PleTable> ple_open(Checkpoint& ck, const std::string& prefix, PleHash& hash, float& weight_scale, bool* nvfp4) {
  const std::string e = prefix + "ple_embedding.";
  const TensorInfo& lm = ck.get(e + "layer_multipliers");
  const TensorInfo& vs = ck.get(e + "ngram_heads_vocab_sizes");
  const TensorInfo& vo = ck.get(e + "ngram_heads_offsets");
  HIVE_CHECK(lm.numel() == hash.ngram && vs.numel() == kPleHeads && vo.numel() == kPleHeads, "PLE: hash buffer shapes");
  hash.mult.resize(hash.ngram); hash.size.resize(kPleHeads); hash.offset.resize(kPleHeads);
  for (int i = 0; i < hash.ngram; ++i) hash.mult[i] = i64_scalar(lm, i);
  int64_t top = 0;
  for (int j = 0; j < kPleHeads; ++j) {
    hash.size[j] = i64_scalar(vs, j); hash.offset[j] = i64_scalar(vo, j);
    HIVE_CHECK(hash.size[j] > 0 && hash.offset[j] >= 0, "PLE: bad head size / offset");
    top = std::max(top, hash.offset[j] + hash.size[j]);
  }
  // token ids are < vocab, so x·m fits int64 when m ≤ INT64_MAX / vocab (the bound the multipliers are drawn under)
  HIVE_CHECK(hash.vocab > 0, "PLE: vocabulary size not set");
  for (int64_t m : hash.mult) HIVE_CHECK(m > 0 && m <= INT64_MAX / hash.vocab, "PLE: multiplier outside the no-overflow bound");
  // FP8 table (one bf16 scale) or NVFP4 table (FP4-Local: per-16 E4M3 scales + one fp32 scale_2)
  const bool nv = !ck.has(e + "ngram_embedding.weight_scale") && ck.has(e + "ngram_embedding.weight_scale_2");
  if (nvfp4) *nvfp4 = nv;
  HIVE_CHECK(!nv || nvfp4, "PLE: this engine does not read an NVFP4 n-gram table (" + e + ")");
  if (nv) {
    const TensorInfo& ws = ck.get(e + "ngram_embedding.weight_scale_2");
    HIVE_CHECK(ws.dtype == "F32" && ws.numel() == 1, "PLE: weight_scale_2 must be one F32 value");
    std::memcpy(&weight_scale, ws.data, 4);
  } else {
    const TensorInfo& ws = ck.get(e + "ngram_embedding.weight_scale");
    HIVE_CHECK((ws.dtype == "BF16" || ws.dtype == "F32") && ws.numel() == 1, "PLE: weight_scale must be one BF16 or F32 value");
    if (ws.dtype == "F32") std::memcpy(&weight_scale, ws.data, 4);
    else weight_scale = bf2f(*reinterpret_cast<const bf16*>(ws.data));
  }
  Shards s;
  s.head_dim = 0;
  for (int i = 0;; ++i) {
    const std::string n = e + "ngram_embedding.shard_" + std::to_string(i) + ".weight";
    if (!ck.has(n)) break;
    const TensorInfo& t = ck.get(n);
    if (nv) {
      const TensorInfo& sc = ck.get(e + "ngram_embedding.shard_" + std::to_string(i) + ".weight_scale");
      if (s.head_dim == 0) s.head_dim = (int)t.shape[1] * 2;
      HIVE_CHECK((s.head_dim == 160 || s.head_dim == 128) && t.dtype == "U8" && t.shape.size() == 2 && t.shape[1] == s.head_dim / 2 &&
                     sc.dtype == "F8_E4M3" && sc.shape.size() == 2 && sc.shape[0] == t.shape[0] && sc.shape[1] == s.head_dim / 16,
                 "PLE: NVFP4 shard shape mismatch: " + n);
      s.sc.push_back(&sc);
    } else {
      if (s.head_dim == 0) s.head_dim = (int)t.shape[1];
      HIVE_CHECK((s.head_dim == 160 || s.head_dim == 128) && t.dtype == "F8_E4M3" && t.shape.size() == 2 && t.shape[1] == s.head_dim,
                 "PLE: shard must be FP8 [rows, 128|160]: " + n);
    }
    s.t.push_back(&t); s.off.push_back(t.offset); s.start.push_back(s.rows); s.rows += t.shape[0];
  }
  HIVE_CHECK(!s.t.empty(), "PLE: no ngram_embedding shards under " + e);
  for (size_t i = 0; i + 1 < s.t.size(); ++i) HIVE_CHECK(s.t[i]->shape[0] == s.t[0]->shape[0], "PLE: shards of unequal size (only the last may be shorter)");
  HIVE_CHECK(top <= s.rows, "PLE: hash range exceeds the table rows");
  hash.rows = s.rows;
  std::vector<std::string> paths;
  paths.reserve(s.t.size());
  for (size_t i = 0; i < s.t.size(); ++i)
    paths.push_back(ck.shard_for(e + "ngram_embedding.shard_" + std::to_string(i) + ".weight").path());
  const char* mode = getenv("HIVE_QWEN_PLE");
  const bool ssd = mode && (std::string(mode) == "ssd" || std::string(mode) == "1");
  if (nv) {   // the NVFP4 table's data and scales sit in two tensors per shard over several files: the SSD reader does not handle that yet
    if (ssd) fprintf(stderr, "[qwen] ⚠️HIVE_QWEN_PLE=ssd: the NVFP4 n-gram table is read into RAM (26.8 GiB (28.8 GB)) — SSD mode reads FP8 tables only\n");
    return std::make_unique<PleRamNv>(s, paths);
  }
  if (!ssd) return std::make_unique<PleRam>(s, paths);
  const char* cm = getenv("HIVE_QWEN_PLE_SSD_CACHE_MB");
  const char* th = getenv("HIVE_QWEN_PLE_SSD_THREADS");
  const size_t cache = (size_t)((cm && *cm ? std::max(0.0, atof(cm)) : 2048.0) * 1048576.0);
  const int threads = th && *th && atoi(th) > 0 ? std::min(atoi(th), 256) : 64;
  return std::make_unique<PleSsd>(s, paths, cache, threads);
}

}  // namespace hive::qwen
