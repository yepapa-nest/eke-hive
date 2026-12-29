// SPDX-License-Identifier: MIT
// Copyright (c) 2026 The Eke Hive Authors
// Included inside hy4_attn.cu's anonymous namespace. Adapted from
// kernels/attn_flash.cu: register Q, double-buffered keys, QK and PV BF16 MMA.
namespace mla_flash {
constexpr int D = 512, PE = 64, KB = 16, TS = D + 8, PS = PE + 8, INDEX_TILE = 256;
template <int HG> constexpr size_t smem_bytes =
    2 * KB * (TS + PS) * sizeof(bf16) + (HG / 16 * 4) * 8 * 32 * sizeof(float) +
    (INDEX_TILE + 2 * KB) * sizeof(int32_t);
static_assert(smem_bytes<32> == 47232 && smem_bytes<32> <= 49152,
              "32-head flash must fit two blocks in SM120 shared memory");
static_assert(smem_bytes<64> == 55424 && smem_bytes<64> <= 99 * 1024,
              "64-head flash uses SM120 opt-in shared memory");

__device__ __forceinline__ unsigned shared_addr(const void* p) {
  return (unsigned)__cvta_generic_to_shared(p);
}
__device__ __forceinline__ void copy16(void* dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(shared_addr(dst)), "l"(src));
}
__device__ __forceinline__ void commit() { asm volatile("cp.async.commit_group;" ::); }
template <int N> __device__ __forceinline__ void wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N)); }
template <bool TRANS> __device__ __forceinline__ void load4(uint32_t (&r)[4], const void* p) {
  if constexpr (TRANS)
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(shared_addr(p)));
  else
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(shared_addr(p)));
}
__device__ __forceinline__ uint32_t pack(float a, float b) {
  const __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<const uint32_t*>(&v);
}
__device__ __forceinline__ float exp2_approx(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
__device__ __forceinline__ uint32_t ldg_pair(const bf16* p) {
  return __ldg(reinterpret_cast<const uint32_t*>(p));
}

// A block owns one query and HG heads. Each dimension-quarter warp computes
// 128 latent dimensions plus 16 rotary dimensions (nine k16 QK steps).
// HG=32: 8 warps/two blocks per SM; HG=64: 16 warps/one block per SM.
template <bool SWA, int HG, Hy4KvFmt FMT>
__global__ void __launch_bounds__(HG * 8, HG == 32 ? 2 : 1) kernel(
    const bf16* q_abs, const bf16* q_pe, const uint8_t* kv_c, const bf16* k_pe,
    const bf16* cur_c, const bf16* cur_pe, const float* sinks, const int32_t* indices,
    int topk, int pos0, int ring_cap, int window, int heads, float scale, bf16* out) {
  static_assert(!SWA || FMT == Hy4KvFmt::BF16, "SWA caches must remain BF16");
  constexpr int THREADS = HG * 8, RH = HG / 16, NW = RH * 4;
  constexpr float kLog2E = 1.4426950408889634f;
  constexpr float kLn2 = 0.6931471805599453f;
  extern __shared__ __align__(128) uint8_t mem[];
  bf16* kt = reinterpret_cast<bf16*>(mem);
  bf16* pt = kt + 2 * KB * TS;
  float* xch = reinterpret_cast<float*>(pt + 2 * KB * PS);
  int32_t* sidx = reinterpret_cast<int32_t*>(xch + NW * 8 * 32);
  int32_t* tokens = sidx + INDEX_TILE;
  const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
  const int m = blockIdx.x, h0 = blockIdx.y * HG + (warp % RH) * 16;
  const int hq = warp % RH, dq = warp / RH, d0 = dq * 128;
  const int r = lane / 4, q = lane % 4, pos = pos0 + m;
  const int first = SWA ? max(0, pos - window + 1) : 0;
  const int r0 = SWA ? (first % ring_cap) : 0;
  const int total = SWA ? pos - first + 1 : indices ? topk : pos + 1;
  const int tiles = (total + KB - 1) / KB;
  const int32_t* irow = indices ? indices + (size_t)m * topk : nullptr;
  const float scale_l2 = scale * kLog2E;

  uint32_t qa[8][4], qp[4];
  const bf16* qr = q_abs + ((size_t)m * heads + h0 + r) * D + d0 + 2 * q;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    qa[k][0] = ldg_pair(qr + k * 16); qa[k][1] = ldg_pair(qr + 8 * D + k * 16);
    qa[k][2] = ldg_pair(qr + k * 16 + 8); qa[k][3] = ldg_pair(qr + 8 * D + k * 16 + 8);
  }
  const bf16* pr = q_pe + ((size_t)m * heads + h0 + r) * PE + dq * 16 + 2 * q;
  qp[0] = ldg_pair(pr); qp[1] = ldg_pair(pr + 8 * PE);
  qp[2] = ldg_pair(pr + 8); qp[3] = ldg_pair(pr + 8 * PE + 8);

  auto resolve_sparse = [&](int idx_i) -> int {
    if (idx_i >= total) return -1;
    const int token = irow ? sidx[idx_i & (INDEX_TILE - 1)] : idx_i;
    return (token >= first && token <= pos) ? token : -1;
  };

  auto stage = [&](int j, int buf) {
    const int base_i = j * KB;
    if constexpr (!SWA) {
      // Only the next 256 indices are resident. Per-buffer resolved tokens keep
      // the current tile valid when lookahead crosses an index-tile boundary,
      // while staging reads sidx directly (eliminates 1 __syncthreads() per tile).
      if (irow && (base_i & (INDEX_TILE - 1)) == 0) {
        for (int i = tid; i < INDEX_TILE; i += THREADS)
          sidx[i] = base_i + i < total ? __ldg(irow + base_i + i) : -1;
        __syncthreads();
      }
      if (tid < KB) {
        tokens[buf * KB + tid] = resolve_sparse(base_i + tid);
      }
    }
    for (int i = tid; i < KB * (D / 8); i += THREADS) {
      const int row = i / (D / 8), c = i % (D / 8);
      const int off = base_i + row;
      const int token = SWA ? (off < total ? (first + off) : -1) : resolve_sparse(off);
      bf16* dst = kt + (buf * KB + row) * TS + c * 8;
      if (token < 0) *reinterpret_cast<uint4*>(dst) = make_uint4(0, 0, 0, 0);
      else if constexpr (SWA) {
        if (cur_c && token >= pos0) {
          copy16(dst, cur_c + (size_t)(token - pos0) * D + c * 8);
        } else {
          int rr = r0 + off;
          if (rr >= ring_cap) rr -= ring_cap;
          copy16(dst, reinterpret_cast<const bf16*>(kv_c) + (size_t)rr * D + c * 8);
        }
      } else if constexpr (FMT == Hy4KvFmt::BF16) {
        copy16(dst, kv_c + (size_t)token * hy4_kv_c_row_bytes(FMT) + c * 16);
      } else {
        *reinterpret_cast<uint4*>(dst) = load_kv_c_u4<FMT>(kv_c, (size_t)token, c);
      }
    }
    for (int i = tid; i < KB * (PE / 8); i += THREADS) {
      const int row = i / (PE / 8), c = i % (PE / 8);
      const int off = base_i + row;
      const int token = SWA ? (off < total ? (first + off) : -1) : resolve_sparse(off);
      bf16* dst = pt + (buf * KB + row) * PS + c * 8;
      if (token < 0) *reinterpret_cast<uint4*>(dst) = make_uint4(0, 0, 0, 0);
      else if constexpr (SWA) {
        if (cur_pe && token >= pos0) {
          copy16(dst, cur_pe + (size_t)(token - pos0) * PE + c * 8);
        } else {
          int rr = r0 + off;
          if (rr >= ring_cap) rr -= ring_cap;
          copy16(dst, k_pe + (size_t)rr * PE + c * 8);
        }
      } else copy16(dst, k_pe + (size_t)token * PE + c * 8);
    }
    commit();
  };

  float O[16][4] = {};
  // Finite sentinel avoids (-inf)-(-inf) for an entirely masked tile.
  float mx[2] = {-1e30f, -1e30f}, den[2] = {};
  if (tiles) stage(0, 0);
  for (int j = 0; j < tiles; ++j) {
    const int buf = j & 1;
    if (j + 1 < tiles) { stage(j + 1, buf ^ 1); wait<1>(); }
    else wait<0>();
    __syncthreads();  // publishes direct unpack stores, tokens[], AND completed cp.async copies
    const bf16* tile = kt + buf * KB * TS;
    float S[2][4] = {};
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      uint32_t b[4];
      load4<false>(b, tile + ((lane & 7) + 8 * (lane >> 4)) * TS + d0 + k * 16 + 8 * ((lane >> 3) & 1));
      const uint32_t b0[2] = {b[0], b[1]}, b1[2] = {b[2], b[3]};
      tc::mma(S[0], qa[k], b0); tc::mma(S[1], qa[k], b1);
    }
    {
      uint32_t b[4];
      load4<false>(b, pt + buf * KB * PS + ((lane & 7) + 8 * (lane >> 4)) * PS + dq * 16 + 8 * ((lane >> 3) & 1));
      const uint32_t b0[2] = {b[0], b[1]}, b1[2] = {b[2], b[3]};
      tc::mma(S[0], qp, b0); tc::mma(S[1], qp, b1);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) xch[(warp * 8 + i) * 32 + lane] = S[i / 4][i % 4];
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      float v = xch[(hq * 8 + i) * 32 + lane];
#pragma unroll
      for (int d = 1; d < 4; ++d) v += xch[((hq + d * RH) * 8 + i) * 32 + lane];
      const int key = (i / 4) * 8 + 2 * q + i % 2;
      const bool valid = SWA ? (j * KB + key < total) : (tokens[buf * KB + key] >= 0);
      S[i / 4][i % 4] = valid ? v * scale_l2 : -INFINITY;
    }
    float m0 = fmaxf(fmaxf(S[0][0], S[0][1]), fmaxf(S[1][0], S[1][1]));
    float m1 = fmaxf(fmaxf(S[0][2], S[0][3]), fmaxf(S[1][2], S[1][3]));
    m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 1)); m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 2));
    m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 1)); m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 2));
    m0 = fmaxf(m0, mx[0]); m1 = fmaxf(m1, mx[1]);
    const float a0 = exp2_approx(mx[0] - m0), a1 = exp2_approx(mx[1] - m1);
    const float p00 = exp2_approx(S[0][0] - m0), p01 = exp2_approx(S[0][1] - m0), p02 = exp2_approx(S[0][2] - m1), p03 = exp2_approx(S[0][3] - m1);
    const float p10 = exp2_approx(S[1][0] - m0), p11 = exp2_approx(S[1][1] - m0), p12 = exp2_approx(S[1][2] - m1), p13 = exp2_approx(S[1][3] - m1);
    float s0 = p00 + p01 + p10 + p11, s1 = p02 + p03 + p12 + p13;
    s0 += __shfl_xor_sync(0xffffffffu, s0, 1); s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
    s1 += __shfl_xor_sync(0xffffffffu, s1, 1); s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
    den[0] = den[0] * a0 + s0; den[1] = den[1] * a1 + s1;
    mx[0] = m0; mx[1] = m1;
    const uint32_t P[4] = {pack(p00, p01), pack(p02, p03), pack(p10, p11), pack(p12, p13)};
#pragma unroll
    for (int i = 0; i < 16; ++i) { O[i][0] *= a0; O[i][1] *= a0; O[i][2] *= a1; O[i][3] *= a1; }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      uint32_t b[4];
      load4<true>(b, tile + (lane & 15) * TS + d0 + i * 16 + 8 * (lane >> 4));
      const uint32_t b0[2] = {b[0], b[1]}, b1[2] = {b[2], b[3]};
      tc::mma(O[2 * i], P, b0); tc::mma(O[2 * i + 1], P, b1);
    }
    __syncthreads();  // all readers finish before either tile or xch is reused
  }
  wait<0>();
  float norm[2];
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const float mx_nat = mx[i] * kLn2;
    const float sink = sinks ? __ldg(sinks + h0 + r + 8 * i) : -INFINITY;
    const float final_max = fmaxf(mx_nat, sink), alpha = expf(mx_nat - final_max);
    const float z = den[i] * alpha + (sinks ? expf(sink - final_max) : 0.f);
    norm[i] = z > 0.f ? alpha / z : 0.f;
  }
  bf16* dst = out + ((size_t)m * heads + h0 + r) * D + d0 + 2 * q;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    *reinterpret_cast<uint32_t*>(dst + i * 8) = pack(O[i][0] * norm[0], O[i][1] * norm[0]);
    *reinterpret_cast<uint32_t*>(dst + 8 * D + i * 8) = pack(O[i][2] * norm[1], O[i][3] * norm[1]);
  }
}

template <bool SWA, int HG, Hy4KvFmt FMT>
void launch(const bf16* qa, const bf16* qp, const void* kc, const bf16* kp,
            const bf16* cc, const bf16* cp, const float* sinks, const int32_t* idx,
            int topk, int M, int pos0, int ring, int window, int heads, float scale, bf16* out, cudaStream_t st) {
  if constexpr (HG == 64) {
    static const bool configured = [] {
      CUDA_CHECK(cudaFuncSetAttribute(kernel<SWA, HG, FMT>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_bytes<HG>));
      return true;
    }();
    (void)configured;
  }
  kernel<SWA, HG, FMT><<<dim3(M, heads / HG), HG * 8, smem_bytes<HG>, st>>>(
      qa, qp, static_cast<const uint8_t*>(kc), kp, cc, cp, sinks, idx, topk, pos0, ring, window, heads, scale, out);
  CUDA_CHECK(cudaGetLastError());
}
}  // namespace mla_flash
