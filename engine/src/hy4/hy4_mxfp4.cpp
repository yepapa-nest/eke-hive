// SPDX-License-Identifier: MIT
// Copyright (c) 2026 The Eke Hive Authors
#include "hive/hy4/hy4_mxfp4.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <thread>
#include <vector>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include "hive/common.h"

namespace hive::hy4::mxfp4 {
namespace {

using Header = std::array<uint8_t, 128>;

void put64(uint8_t* p, uint64_t n) {
  for (int i = 0; i < 8; ++i) p[i] = static_cast<uint8_t>(n >> (8 * i));
}
void put32(uint8_t* p, uint32_t n) {
  for (int i = 0; i < 4; ++i) p[i] = static_cast<uint8_t>(n >> (8 * i));
}
Header header(const CacheKey& k, size_t bytes) {
  Header h{};
  std::memcpy(h.data(), "HY4MXFP4", 8);
  put32(h.data() + 8, 1);
  put32(h.data() + 12, h.size());
  put32(h.data() + 16, k.n_moe); put32(h.data() + 20, k.E);
  put32(h.data() + 24, k.H); put32(h.data() + 28, k.I);
  put64(h.data() + 32, k.record_bytes); put64(h.data() + 40, bytes);
  put64(h.data() + 48, k.checkpoint.hash);
  put64(h.data() + 56, k.checkpoint.shards);
  put64(h.data() + 64, k.checkpoint.safetensors_bytes);
  put32(h.data() + 72, k.mse ? 1 : 0);
  // The rest is reserved and zero: exact header comparison also rejects a
  // future quantizer policy, unknown flags, or a different record layout.
  return h;
}

struct File {
  int fd = -1;
  explicit File(int f) : fd(f) {}
  ~File() { if (fd >= 0) close(fd); }
  File(const File&) = delete;
  File& operator=(const File&) = delete;
};

bool read_exact(int fd, uint8_t* p, size_t bytes, off_t offset) {
  while (bytes) {
    const ssize_t n = pread(fd, p, bytes, offset);
    if (n < 0 && errno == EINTR) continue;
    if (n <= 0) return false;
    p += n; offset += n; bytes -= n;
  }
  return true;
}
bool write_exact(int fd, const uint8_t* p, size_t bytes, off_t offset) {
  while (bytes) {
    const ssize_t n = pwrite(fd, p, bytes, offset);
    if (n < 0 && errno == EINTR) continue;
    if (n <= 0) return false;
    p += n; offset += n; bytes -= n;
  }
  return true;
}

template <class F>
bool parallel_io(size_t bytes, int threads, F io) {
  constexpr size_t chunk = 8ull << 20;
  std::atomic<size_t> next{0};
  std::atomic<bool> failed{false};
  const int n = static_cast<int>(std::min<size_t>(std::clamp(threads, 1, 32), (bytes + chunk - 1) / chunk));
  {
    std::vector<std::jthread> workers;
    for (int t = 0; t < n; ++t) workers.emplace_back([&] {
      while (!failed.load(std::memory_order_relaxed)) {
        const size_t off = next.fetch_add(chunk, std::memory_order_relaxed);
        if (off >= bytes) break;
        if (!io(off, std::min(chunk, bytes - off))) failed.store(true, std::memory_order_relaxed);
      }
    });
  }
  return !failed;
}

bool load(const std::string& path, const Header& expected, uint8_t* arena, size_t bytes, int threads) {
  File f(open(path.c_str(), O_RDONLY | O_CLOEXEC));
  if (f.fd < 0) return false;
  struct stat st{};
  Header actual{};
  if (fstat(f.fd, &st) || !S_ISREG(st.st_mode) || st.st_size < 0 ||
      static_cast<uint64_t>(st.st_size) != expected.size() + bytes ||
      !read_exact(f.fd, actual.data(), actual.size(), 0) || actual != expected) return false;
  return parallel_io(bytes, threads, [&](size_t off, size_t n) {
    return read_exact(f.fd, arena + off, n, static_cast<off_t>(expected.size() + off));
  });
}

void save(const std::string& path, const Header& h, const uint8_t* arena, size_t bytes, int threads) {
  // A unique sibling temporary file allows concurrent startups without ever
  // truncating another writer's cache. rename is atomic within the directory.
  std::string tmp = path + ".tmp.XXXXXX";
  File f(mkstemp(tmp.data()));
  if (f.fd < 0) throw std::runtime_error("cannot create cache temporary file");
  struct RemoveTemp { const std::string& path; ~RemoveTemp() { unlink(path.c_str()); } } cleanup{tmp};
  if (ftruncate(f.fd, static_cast<off_t>(h.size() + bytes)) ||
      !parallel_io(bytes, threads, [&](size_t off, size_t n) {
        return write_exact(f.fd, arena + off, n, static_cast<off_t>(h.size() + off));
      }) || !write_exact(f.fd, h.data(), h.size(), 0) || fsync(f.fd))
    throw std::runtime_error("cache write or fsync failed");
  if (rename(tmp.c_str(), path.c_str())) throw std::runtime_error("cache rename failed");
  const auto parent = std::filesystem::path(path).parent_path();
  File dir(open(parent.empty() ? "." : parent.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC));
  if (dir.fd < 0 || fsync(dir.fd)) throw std::runtime_error("cache directory fsync failed");
}

}  // namespace

void quantize(const uint8_t* fp8, const float* scale128, int N, int K, uint8_t* packed, uint8_t* scales, bool mse) {
  if (N <= 0 || K <= 0 || K % 32 || !fp8 || !scale128 || !packed || !scales)
    throw std::invalid_argument("Hy4 MXFP4 quantizer: invalid matrix");
  static const auto lut = [] {
    std::array<float, 256> t{};
    for (int i = 0; i < 256; ++i) t[i] = e4m3_to_f32(static_cast<uint8_t>(i));
    return t;
  }();
  const int sbk = (K + 127) / 128;
  for (int n = 0; n < N; ++n) for (int b = 0; b < K / 32; ++b) {
    const float sc128 = scale128[(n / 128) * sbk + b / 4];
    if (!std::isfinite(sc128) || sc128 < 0.f) throw std::runtime_error("Hy4 MXFP4: invalid checkpoint scale");
    float w[32], amax = 0.f;
    for (int j = 0; j < 32; ++j) {
      w[j] = lut[fp8[(size_t)n * K + b * 32 + j]] * sc128;
      if (!std::isfinite(w[j])) throw std::runtime_error("Hy4 MXFP4: non-finite checkpoint weight");
      amax = std::max(amax, std::fabs(w[j]));
    }
    uint8_t* dst = packed + (size_t)n * (K / 2) + b * 16;
    if (amax == 0.f) {
      std::memset(dst, 0, 16);
      scales[(size_t)n * (K / 32) + b] = 0;  // zero nibbles, scale 2^-127
      continue;
    }
    // frexp in double computes ceil(log2(amax/6)) without losing subnormals
    // or rounding a value just above an exact power of two down to that power.
    int exponent = 0;
    const double fraction = std::frexp(static_cast<double>(amax) / 6.0, &exponent);
    const int e0 = std::clamp(exponent - (fraction == 0.5 ? 1 : 0) + 127, 1, 254);
    auto encode = [&](int e, uint8_t* q) {
      const float sc = std::ldexp(1.f, e - 127);
      double error = 0;
      for (int j = 0; j < 32; ++j) {
        // The shared RNE encoder saturates at +/-6 and uses the CPU/GPU nibble layout.
        const uint8_t c = f32_to_e2m1(w[j] / sc);
        if (j & 1) q[j / 2] |= static_cast<uint8_t>(c << 4);
        else q[j / 2] = c;
        const double d = static_cast<double>(w[j]) - static_cast<double>(e2m1_to_f32(c)) * sc;
        error += d * d;
      }
      return error;
    };
    int best = e0;
    const double err0 = encode(e0, dst);
    if (mse && e0 > 1) {
      uint8_t candidate[16];
      if (encode(e0 - 1, candidate) < err0) {
        std::memcpy(dst, candidate, sizeof(candidate));
        best = e0 - 1;
      }
    }
    scales[(size_t)n * (K / 32) + b] = static_cast<uint8_t>(best);
  }
}

Fingerprint fingerprint(const std::string& checkpoint_dir) {
  namespace fs = std::filesystem;
  Fingerprint f{14695981039346656037ull, 0, 0};
  auto hash = [&](const void* data, size_t n) {
    const auto* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < n; ++i) { f.hash ^= p[i]; f.hash *= 1099511628211ull; }
  };
  auto number = [&](uint64_t n) { uint8_t b[8]; put64(b, n); hash(b, sizeof(b)); };
  std::vector<fs::path> shards;
  for (const auto& e : fs::recursive_directory_iterator(checkpoint_dir))
    if (e.is_regular_file() && e.path().extension() == ".safetensors") shards.push_back(e.path());
  std::sort(shards.begin(), shards.end());
  for (const auto& p : shards) {
    const std::string name = p.lexically_relative(checkpoint_dir).generic_string();
    const uint64_t bytes = fs::file_size(p);
    hash(name.data(), name.size()); number(bytes);
    number(static_cast<uint64_t>(fs::last_write_time(p).time_since_epoch().count()));
    ++f.shards; f.safetensors_bytes += bytes;
  }
  if (!f.shards) throw std::runtime_error("Hy4 MXFP4: checkpoint has no safetensors shards");
  for (const char* name : {"config.json", "model.safetensors.index.json"}) {
    std::ifstream in(fs::path(checkpoint_dir) / name, std::ios::binary);
    if (!in) throw std::runtime_error("Hy4 MXFP4: checkpoint config/index unavailable");
    hash(name, std::strlen(name));
    std::array<char, 65536> buf;
    while (in) { in.read(buf.data(), buf.size()); hash(buf.data(), static_cast<size_t>(in.gcount())); }
    if (!in.eof()) throw std::runtime_error("Hy4 MXFP4: checkpoint fingerprint read failed");
  }
  return f;
}

bool load_or_build(const std::string& path, const CacheKey& key, uint8_t* arena,
                   size_t bytes, int threads, const std::function<void()>& build) {
  const uint64_t records = static_cast<uint64_t>(key.n_moe) * key.E;
  if (!arena || !records || !key.record_bytes || records > std::numeric_limits<uint64_t>::max() / key.record_bytes ||
      records * key.record_bytes != bytes || bytes > static_cast<uint64_t>(std::numeric_limits<off_t>::max()) - Header{}.size())
    throw std::invalid_argument("Hy4 MXFP4: invalid cache geometry");
  const Header h = header(key, bytes);
  if (!path.empty() && load(path, h, arena, bytes, threads)) return true;
  if (!path.empty()) fprintf(stderr, "[hy4] MXFP4 cache missing or invalid; quantizing checkpoint\n");
  build();
  if (!path.empty()) {
    try { save(path, h, arena, bytes, threads); }
    catch (const std::exception& e) {
      fprintf(stderr, "[hy4] MXFP4 cache not saved: %s (in-memory experts remain usable)\n", e.what());
    }
  }
  return false;
}

}  // namespace hive::hy4::mxfp4
