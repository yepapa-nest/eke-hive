// SPDX-License-Identifier: MIT
// Copyright (c) 2026 The Eke Hive Authors
// Paged BF16 KV cache and Attention kernels for Muse Glimmer 1.5:
//   - Fused Q/K weightless RMSNorm + GPT-J adjacent-pair RoPE (local layers) + paged BF16 KV write
//   - GQA-16x Split-K online-softmax decode/verify kernel (16 Q heads share 1 KV load in smem)
//   - SM120 BF16 Tensor-Core paged causal/SWA FlashAttention for prefill (mma.sync.m16n8k16)
#include "hive/glimmer/glimmer_kernels.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <cuda_fp8.h>

#include "hive/warp_reduce.cuh"

namespace hive::glimmer::k {
namespace {

// Per-32-element group-scaled FP8 E4M3 KV head store (128B E4M3 + 16B FP32 scales = 144B / head, 43.75% smaller than BF16).
// Called collaboratively by all 32 lanes of a warp holding lo_b (elems 2*lane..2*lane+1) and hi_b (elems 64+2*lane..64+2*lane+1).
__device__ __forceinline__ void gl_store_fp8_128(bf16* head_base, int lane, __nv_bfloat162 lo_b, __nv_bfloat162 hi_b) {
  const float2 f0 = __bfloat1622float2(lo_b);
  const float2 f1 = __bfloat1622float2(hi_b);
  float amax0 = fmaxf(fabsf(f0.x), fabsf(f0.y));
  float amax1 = fmaxf(fabsf(f1.x), fabsf(f1.y));
  // Half-warp butterfly (xor 8,4,2,1 stays strictly inside lanes 0..15 and 16..31 = 32 elements each).
#pragma unroll
  for (int o = 8; o > 0; o >>= 1) {
    amax0 = fmaxf(amax0, __shfl_xor_sync(0xffffffffu, amax0, o));
    amax1 = fmaxf(amax1, __shfl_xor_sync(0xffffffffu, amax1, o));
  }
  const float sc0 = (amax0 > 0.f) ? (amax0 * (1.f / 448.f)) : 1.f;
  const float sc1 = (amax1 > 0.f) ? (amax1 * (1.f / 448.f)) : 1.f;
  const float inv0 = (amax0 > 0.f) ? (448.f / amax0) : 1.f;
  const float inv1 = (amax1 > 0.f) ? (448.f / amax1) : 1.f;

  uint8_t* u8 = reinterpret_cast<uint8_t*>(head_base);
  const __nv_fp8x2_storage_t q0 = __nv_cvt_float2_to_fp8x2(make_float2(f0.x * inv0, f0.y * inv0), __NV_SATFINITE, __NV_E4M3);
  const __nv_fp8x2_storage_t q1 = __nv_cvt_float2_to_fp8x2(make_float2(f1.x * inv1, f1.y * inv1), __NV_SATFINITE, __NV_E4M3);
  *reinterpret_cast<uint16_t*>(u8 + (lane << 1)) = q0;
  *reinterpret_cast<uint16_t*>(u8 + 64 + (lane << 1)) = q1;
  float* scales = reinterpret_cast<float*>(u8 + 128);
  if (lane == 0) {
    scales[0] = sc0;
    scales[2] = sc1;
  } else if (lane == 16) {
    scales[1] = sc0;
    scales[3] = sc1;
  }
}

// SM89+/SM120 1-cycle hardware E4M3x2 -> FP16x2 dequant helper (100% bit-identical to __nv_cvt_fp8x2_to_halfraw2).
__device__ __forceinline__ __half2 gl_e4m3x2_to_h2(uint16_t p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  uint32_t out_h2;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(out_h2) : "h"(p));
  return *reinterpret_cast<const __half2*>(&out_h2);
#else
  return __half2(__nv_cvt_fp8x2_to_halfraw2(p, __NV_E4M3));
#endif
}

// Vectorized 8-element FP8 E4M3 -> BF16 dequantizing load into shared memory (c8 = 0, 8, ..., 120).
__device__ __forceinline__ void gl_load_fp8_8(bf16* dst8, const bf16* head_base, int c8) {
  const uint8_t* u8 = reinterpret_cast<const uint8_t*>(head_base);
  const uint2 raw = *reinterpret_cast<const uint2*>(u8 + c8);
  const float sc = reinterpret_cast<const float*>(u8 + 128)[c8 >> 5];
  const uint16_t p0 = static_cast<uint16_t>(raw.x & 0xffffu);
  const uint16_t p1 = static_cast<uint16_t>(raw.x >> 16);
  const uint16_t p2 = static_cast<uint16_t>(raw.y & 0xffffu);
  const uint16_t p3 = static_cast<uint16_t>(raw.y >> 16);
  const float2 f0 = __half22float2(gl_e4m3x2_to_h2(p0));
  const float2 f1 = __half22float2(gl_e4m3x2_to_h2(p1));
  const float2 f2 = __half22float2(gl_e4m3x2_to_h2(p2));
  const float2 f3 = __half22float2(gl_e4m3x2_to_h2(p3));
  __nv_bfloat162 o[4];
  o[0] = __floats2bfloat162_rn(f0.x * sc, f0.y * sc);
  o[1] = __floats2bfloat162_rn(f1.x * sc, f1.y * sc);
  o[2] = __floats2bfloat162_rn(f2.x * sc, f2.y * sc);
  o[3] = __floats2bfloat162_rn(f3.x * sc, f3.y * sc);
  *reinterpret_cast<uint4*>(dst8) = *reinterpret_cast<const uint4*>(o);
}

// ---- Fused Q/K weightless RMSNorm + NeoX split-half RoPE + Paged BF16 KV write -----------------------------------------
// Warp-per-head vectorized kernel: Grid (rows, ceil((H + Hkv) / 4)), Block 128 (4 warps = 4 heads/CTA, D=128).
// Warp 0 computes the 64 (cos, sin) RoPE pairs once per CTA into shared memory (cutting __sincosf calls 4x while
// keeping 288 CTAs at B=32 to saturate all 188 SMs), then each warp computes RMSNorm via warp butterfly.
__global__ void __launch_bounds__(128)
qk_norm_rope_kv_write_k(const bf16* __restrict__ q_in, int ldq_in, bf16* __restrict__ q_out,
                        const bf16* __restrict__ k_in, int ldk_in,
                        const bf16* __restrict__ v_in, int ldv_in,
                        int H, int Hkv, float eps,
                        bool use_rope, const float* __restrict__ inv_freq,
                        const int32_t* __restrict__ seq_of, const int32_t* __restrict__ pos,
                        const int32_t* __restrict__ kv_pos,
                        const AttnSeq* __restrict__ seqs, KvLayout L, int type_layer) {
  constexpr int D = 128;
  constexpr int HALF = 64;
  __shared__ float2 s_cs[HALF];
  const int r = blockIdx.x;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int blk = (int)blockIdx.y * 4 + warp;

  const int d0 = lane << 1;
  const int d1 = d0 + HALF;
  const int p_row = pos[r];

  if (use_rope) {
    if (warp == 0) {
      const float pf = (float)p_row;
      const float2 fr = *reinterpret_cast<const float2*>(inv_freq + d0);
      float sn0, cs0, sn1, cs1;
      __sincosf(pf * fr.x, &sn0, &cs0);
      __sincosf(pf * fr.y, &sn1, &cs1);
      s_cs[d0] = make_float2(cs0, sn0);
      s_cs[d0 + 1] = make_float2(cs1, sn1);
    }
    __syncthreads();
  }
  // pos and inv_freq are invariant across layers, so RoPE trig overlaps qkvg tail before waiting on qkvg output!
  gl_pdl_wait();
  gl_pdl_trigger();
  if (blk >= H + Hkv) return;

  auto load_bf16x2 = [](const bf16* p) -> float2 {
    if ((reinterpret_cast<uintptr_t>(p) & 3u) == 0u) {
      return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(p));
    }
    return make_float2(bf2f(p[0]), bf2f(p[1]));
  };
  auto store_bf16x2 = [](bf16* p, __nv_bfloat162 v) {
    if ((reinterpret_cast<uintptr_t>(p) & 3u) == 0u) {
      *reinterpret_cast<__nv_bfloat162*>(p) = v;
    } else {
      const float2 f = __bfloat1622float2(v);
      p[0] = f2bf(f.x);
      p[1] = f2bf(f.y);
    }
  };

  if (blk < H) {
    const bf16* qsrc = q_in + (size_t)r * ldq_in + (size_t)blk * D;
    bf16* qdst = q_out + ((size_t)r * H + blk) * D;
    const float2 vlo = load_bf16x2(qsrc + d0);
    const float2 vhi = load_bf16x2(qsrc + d1);
    float sq = (vlo.x * vlo.x + vlo.y * vlo.y) + (vhi.x * vhi.x + vhi.y * vhi.y);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
    const float rs = rsqrtf(sq * (1.f / 128.f) + eps);
    // Match PyTorch weightless RMSNorm -> bf16 before RoPE
    const __nv_bfloat162 nlo_b = __floats2bfloat162_rn(vlo.x * rs, vlo.y * rs);
    const __nv_bfloat162 nhi_b = __floats2bfloat162_rn(vhi.x * rs, vhi.y * rs);
    if (use_rope) {
      const float2 x0 = __bfloat1622float2(nlo_b);
      const float2 x1 = __bfloat1622float2(nhi_b);
      const float2 cs_a = s_cs[d0];
      const float2 cs_b = s_cs[d0 + 1];
      store_bf16x2(qdst + d0, __floats2bfloat162_rn(x0.x * cs_a.x - x1.x * cs_a.y, x0.y * cs_b.x - x1.y * cs_b.y));
      store_bf16x2(qdst + d1, __floats2bfloat162_rn(x1.x * cs_a.x + x0.x * cs_a.y, x1.y * cs_b.x + x0.y * cs_b.y));
    } else {
      store_bf16x2(qdst + d0, nlo_b);
      store_bf16x2(qdst + d1, nhi_b);
    }
  } else {
    const int kh = blk - H;
    const int s = seq_of[r];
    const int p = p_row;
    const int kp = kv_pos ? kv_pos[r] : p;
    const int pg = kp >> 6;
    const int slot = kp & 63;
    bf16* page_base = const_cast<bf16*>(seqs[s].pages[pg]);
    const size_t head_el = (size_t)L.head_elems();
    bf16* k_dst = page_base + L.k_off_elems(slot, type_layer) + (size_t)kh * head_el;
    bf16* v_dst = page_base + L.v_off_elems(slot, type_layer) + (size_t)kh * head_el;

    const bf16* kr = k_in + (size_t)r * ldk_in + (size_t)kh * D;
    const bf16* vr = v_in + (size_t)r * ldv_in + (size_t)kh * D;
    if (L.fp8) {
      const float2 vv0 = load_bf16x2(vr + d0);
      const float2 vv1 = load_bf16x2(vr + d1);
      gl_store_fp8_128(v_dst, lane, __floats2bfloat162_rn(vv0.x, vv0.y), __floats2bfloat162_rn(vv1.x, vv1.y));
    } else if ((reinterpret_cast<uintptr_t>(vr) & 3u) == 0u) {
      *reinterpret_cast<uint32_t*>(v_dst + d0) = *reinterpret_cast<const uint32_t*>(vr + d0);
      *reinterpret_cast<uint32_t*>(v_dst + d1) = *reinterpret_cast<const uint32_t*>(vr + d1);
    } else {
      v_dst[d0] = vr[d0]; v_dst[d0 + 1] = vr[d0 + 1];
      v_dst[d1] = vr[d1]; v_dst[d1 + 1] = vr[d1 + 1];
    }

    const float2 vlo = load_bf16x2(kr + d0);
    const float2 vhi = load_bf16x2(kr + d1);
    float sq = (vlo.x * vlo.x + vlo.y * vlo.y) + (vhi.x * vhi.x + vhi.y * vhi.y);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
    const float rs = rsqrtf(sq * (1.f / 128.f) + eps);
    const __nv_bfloat162 nlo_b = __floats2bfloat162_rn(vlo.x * rs, vlo.y * rs);
    const __nv_bfloat162 nhi_b = __floats2bfloat162_rn(vhi.x * rs, vhi.y * rs);
    __nv_bfloat162 klo_out = nlo_b;
    __nv_bfloat162 khi_out = nhi_b;
    if (use_rope) {
      const float2 x0 = __bfloat1622float2(nlo_b);
      const float2 x1 = __bfloat1622float2(nhi_b);
      const float2 cs_a = s_cs[d0];
      const float2 cs_b = s_cs[d0 + 1];
      klo_out = __floats2bfloat162_rn(x0.x * cs_a.x - x1.x * cs_a.y, x0.y * cs_b.x - x1.y * cs_b.y);
      khi_out = __floats2bfloat162_rn(x1.x * cs_a.x + x0.x * cs_a.y, x1.y * cs_b.x + x0.y * cs_b.y);
    }
    if (L.fp8) {
      gl_store_fp8_128(k_dst, lane, klo_out, khi_out);
    } else {
      store_bf16x2(k_dst + d0, klo_out);
      store_bf16x2(k_dst + d1, khi_out);
    }
  }
}

__device__ __forceinline__ float gl_exp2f(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
__device__ __forceinline__ int gl_swz128(int row, int col) {
  return (row << 7) | (col ^ ((row & 7) << 3));
}
__device__ __forceinline__ uint32_t gl_smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void gl_cp_async16(void* dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" : : "r"(gl_smem_u32(dst)), "l"(src));
}
__device__ __forceinline__ void gl_cp_async_commit() { asm volatile("cp.async.commit_group;\n"); }
template <int N>
__device__ __forceinline__ void gl_cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" : : "n"(N));
}

// Vectorized pair epilogue for n_splits == 1 attention outputs: optional bit-exact sigmoid gate + clamped FP16 emission.
__device__ __forceinline__ void gl_store_attn_pair(bf16* out_row, __half* f16_row,
                                                   const bf16* gate_row, int col, float v0, float v1) {
  __nv_bfloat162 ob2 = __floats2bfloat162_rn(v0, v1);
  if (gate_row != nullptr) {
    const float2 of = __bfloat1622float2(ob2);
    const float2 gf = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(gate_row + col)));
    const float s0 = 1.f / (1.f + __expf(-gf.x));
    const float s1 = 1.f / (1.f + __expf(-gf.y));
    ob2 = __floats2bfloat162_rn(of.x * s0, of.y * s1);
  }
  if (out_row != nullptr) {
    *reinterpret_cast<__nv_bfloat162*>(out_row + col) = ob2;
  }
  if (f16_row != nullptr) {
    const float2 f = __bfloat1622float2(ob2);
    *reinterpret_cast<__half2*>(f16_row + col) = __floats2half2_rn(
        fminf(fmaxf(f.x, -65504.f), 65504.f), fminf(fmaxf(f.y, -65504.f), 65504.f));
  }
}

// ---- GQA-16x Split-K Decode / Verify Paged BF16 Attention --------------------------------------------------------------
// Each CTA handles 1 query row of 1 KV head (= 16 Q heads simultaneously via 16 warps, 512 threads) and 1 K-split.
// 2-stage double-buffered cp.async K/V in smem (16 KiB -> 3 CTAs/SM max occupancy, 1 __syncthreads()/tile) +
// 8-key sub-tile online softmax rescale (STACK:0, skips rescale on >95% of tiles) + optional n_splits==1 fused gate+F16.
__global__ void __launch_bounds__(512)
attn_decode_gqa16_splitk_k(const bf16* __restrict__ q, bf16* __restrict__ out, float* __restrict__ split_buf,
                           int H, KvLayout L, int type_layer, const AttnSeq* __restrict__ seqs,
                           int n_seqs, int max_q, float scale_log2e, int window, int n_splits,
                           const bf16* __restrict__ gate, int ldg, __half* __restrict__ f16_out) {
  constexpr int D = 128;
  constexpr int GQA = 16;
  constexpr int K_TILE = 16;  // 16 keys x 2 stages in smem (2 * 16 * 128 * 2 * 2 = 16 KiB)

  __shared__ __align__(16) bf16 sK[2][K_TILE][D];
  __shared__ __align__(16) bf16 sV[2][K_TILE][D];

  const int seq_i = blockIdx.x / max_q;
  const int qi = blockIdx.x % max_q;
  const int kv_h = blockIdx.y;
  const int sp = blockIdx.z;
  if (seq_i >= n_seqs) return;
  const AttnSeq sq = seqs[seq_i];
  if (qi >= sq.n_q) return;

  const int q_row = sq.q_row0 + qi;
  const int q_pos = sq.q_pos0 + qi;
  const int k_lo = (window > 0) ? max(0, q_pos - (window - 1)) : 0;
  const int k_hi = q_pos + 1;
  const int k_len = k_hi - k_lo;

  const int chunk = (k_len + n_splits - 1) / n_splits;
  const int j_start = k_lo + sp * chunk;
  const int j_end = min(k_hi, j_start + chunk);

  const int warp = threadIdx.x >> 5;  // 0..15 (Q head within KV group)
  const int lane = threadIdx.x & 31;  // 0..31 (4 elements of D=128 per lane)
  const int qh = kv_h * GQA + warp;

  gl_pdl_wait();
  if (j_start >= j_end) {
    gl_pdl_trigger();
    if (qh < H && n_splits > 1) {
      constexpr size_t stride_sp = D + 2;
      float* dst = split_buf + (((size_t)q_row * H + qh) * n_splits + sp) * stride_sp;
      if (lane == 0) { dst[0] = -INFINITY; dst[1] = 0.f; }
      *reinterpret_cast<float2*>(dst + 2 + lane * 4 + 0) = make_float2(0.f, 0.f);
      *reinterpret_cast<float2*>(dst + 2 + lane * 4 + 2) = make_float2(0.f, 0.f);
    }
    return;
  }

  // Load this warp's Q head into registers (4 floats per lane, pre-scaled by scale * log2(e))
  float qr[4] = {0.f, 0.f, 0.f, 0.f};
  if (qh < H) {
    const bf16* qp = q + ((size_t)q_row * H + qh) * D + lane * 4;
    const uint2 qv = *reinterpret_cast<const uint2*>(qp);
    const __nv_bfloat162* q2 = reinterpret_cast<const __nv_bfloat162*>(&qv);
    const float2 f0 = __bfloat1622float2(q2[0]);
    const float2 f1 = __bfloat1622float2(q2[1]);
    qr[0] = f0.x * scale_log2e; qr[1] = f0.y * scale_log2e;
    qr[2] = f1.x * scale_log2e; qr[3] = f1.y * scale_log2e;
  }

  float m_val = -INFINITY;
  float l_val = 0.f;
  float acc[4] = {0.f, 0.f, 0.f, 0.f};

  const size_t k_head_off = (size_t)kv_h * (size_t)L.head_elems();
  const int tid = threadIdx.x;

  auto load_tile = [&](int j0, int stg) {
    const int n_cur = min(K_TILE, j_end - j0);
    if (tid < n_cur * 16) {
      const int kt = tid >> 4;
      const int c8 = (tid & 15) << 3;
      const int j = j0 + kt;
      const bf16* pg = sq.pages[j >> 6];
      const bf16* src = pg + L.k_off_elems(j & 63, type_layer) + k_head_off;
      if (L.fp8) gl_load_fp8_8(&sK[stg][kt][c8], src, c8);
      else gl_cp_async16(&sK[stg][kt][c8], src + c8);
    } else if (tid >= 256 && (tid - 256) < n_cur * 16) {
      const int u = tid - 256;
      const int kt = u >> 4;
      const int c8 = (u & 15) << 3;
      const int j = j0 + kt;
      const bf16* pg = sq.pages[j >> 6];
      const bf16* src = pg + L.v_off_elems(j & 63, type_layer) + k_head_off;
      if (L.fp8) gl_load_fp8_8(&sV[stg][kt][c8], src, c8);
      else gl_cp_async16(&sV[stg][kt][c8], src + c8);
    }
    if (!L.fp8) gl_cp_async_commit();
  };

  load_tile(j_start, 0);
  if (j_start + K_TILE < j_end) {
    load_tile(j_start + K_TILE, 1);
    if (!L.fp8) gl_cp_async_wait<1>();
  } else {
    if (!L.fp8) gl_cp_async_wait<0>();
  }
  __syncthreads();

  for (int step = 0, j0 = j_start; j0 < j_end; j0 += K_TILE, ++step) {
    const int cur = step & 1;
    const int n_cur = min(K_TILE, j_end - j0);

    if (qh < H) {
      if (n_cur == K_TILE) {
        // Two 8-key sub-tiles with static indices: pure registers (STACK:0, 3 CTAs/SM) and at most 1 rescale per 8 keys!
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
          const int kb = sub * 8;
          float dots[8];
          float tmax = -INFINITY;
#pragma unroll
          for (int k = 0; k < 8; ++k) {
            const uint2 kv = *reinterpret_cast<const uint2*>(&sK[cur][kb + k][lane * 4]);
            const __nv_bfloat162* k2 = reinterpret_cast<const __nv_bfloat162*>(&kv);
            const float2 fk0 = __bfloat1622float2(k2[0]);
            const float2 fk1 = __bfloat1622float2(k2[1]);
            float dot = qr[0] * fk0.x + qr[1] * fk0.y + qr[2] * fk1.x + qr[3] * fk1.y;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
            dots[k] = dot;
            tmax = fmaxf(tmax, dot);
          }
          if (tmax > m_val) {
            if (m_val > -INFINITY) {
              const float alpha = gl_exp2f(m_val - tmax);
              l_val *= alpha;
              acc[0] *= alpha; acc[1] *= alpha; acc[2] *= alpha; acc[3] *= alpha;
            }
            m_val = tmax;
          }
#pragma unroll
          for (int k = 0; k < 8; ++k) {
            const float p = gl_exp2f(dots[k] - m_val);
            l_val += p;
            const uint2 vv = *reinterpret_cast<const uint2*>(&sV[cur][kb + k][lane * 4]);
            const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&vv);
            const float2 fv0 = __bfloat1622float2(v2[0]);
            const float2 fv1 = __bfloat1622float2(v2[1]);
            acc[0] = fmaf(p, fv0.x, acc[0]);
            acc[1] = fmaf(p, fv0.y, acc[1]);
            acc[2] = fmaf(p, fv1.x, acc[2]);
            acc[3] = fmaf(p, fv1.y, acc[3]);
          }
        }
      } else {
        for (int kt = 0; kt < n_cur; ++kt) {
          const uint2 kv = *reinterpret_cast<const uint2*>(&sK[cur][kt][lane * 4]);
          const __nv_bfloat162* k2 = reinterpret_cast<const __nv_bfloat162*>(&kv);
          const float2 fk0 = __bfloat1622float2(k2[0]);
          const float2 fk1 = __bfloat1622float2(k2[1]);
          float dot = qr[0] * fk0.x + qr[1] * fk0.y + qr[2] * fk1.x + qr[3] * fk1.y;
#pragma unroll
          for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);

          float p;
          if (dot > m_val) {
            if (m_val > -INFINITY) {
              const float alpha = gl_exp2f(m_val - dot);
              l_val *= alpha;
              acc[0] *= alpha; acc[1] *= alpha; acc[2] *= alpha; acc[3] *= alpha;
            }
            m_val = dot;
            p = 1.f;
          } else {
            p = gl_exp2f(dot - m_val);
          }
          l_val += p;

          const uint2 vv = *reinterpret_cast<const uint2*>(&sV[cur][kt][lane * 4]);
          const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&vv);
          const float2 fv0 = __bfloat1622float2(v2[0]);
          const float2 fv1 = __bfloat1622float2(v2[1]);
          acc[0] = fmaf(p, fv0.x, acc[0]);
          acc[1] = fmaf(p, fv0.y, acc[1]);
          acc[2] = fmaf(p, fv1.x, acc[2]);
          acc[3] = fmaf(p, fv1.y, acc[3]);
        }
      }
    }

    if (j0 + K_TILE < j_end) {
      if (!L.fp8) gl_cp_async_wait<0>();
      __syncthreads();
      if (j0 + 2 * K_TILE < j_end) load_tile(j0 + 2 * K_TILE, cur);
    }
  }

  gl_pdl_trigger();
  if (qh >= H) return;
  if (n_splits == 1) {
    const float inv_l = l_val > 0.f ? (1.f / l_val) : 0.f;
    bf16* op = out ? (out + ((size_t)q_row * H + qh) * D) : nullptr;
    __half* fp = f16_out ? (f16_out + ((size_t)q_row * H + qh) * D) : nullptr;
    const bf16* gp = gate ? (gate + (size_t)q_row * ldg + (size_t)qh * D) : nullptr;
    gl_store_attn_pair(op, fp, gp, lane * 4 + 0, acc[0] * inv_l, acc[1] * inv_l);
    gl_store_attn_pair(op, fp, gp, lane * 4 + 2, acc[2] * inv_l, acc[3] * inv_l);
  } else {
    // Store partial [q_row, qh, sp, (m_ln, l, acc[128])] (convert base-2 m to natural log for attn_decode_reduce_k)
    constexpr float kLn2 = 0.6931471805599453f;
    constexpr size_t stride_sp = D + 2;
    float* dst = split_buf + (((size_t)q_row * H + qh) * n_splits + sp) * stride_sp;
    if (lane == 0) {
      dst[0] = (m_val == -INFINITY) ? -INFINITY : (m_val * kLn2);
      dst[1] = l_val;
    }
    *reinterpret_cast<float2*>(dst + 2 + lane * 4 + 0) = make_float2(acc[0], acc[1]);
    *reinterpret_cast<float2*>(dst + 2 + lane * 4 + 2) = make_float2(acc[2], acc[3]);
  }
}

// Shared-memory cooperative Split-K metadata reduction helper: computes w[s] = expf(ms - m_max) and inv_l
// ONCE across all 128 threads (up to 128x fewer expf calls and 128x fewer global m_s/l_s reads!).
__device__ __forceinline__ float gl_reduce_split_weights_smem(
    const float* __restrict__ base, int n_splits, int d, float (&s_w)[128], float (&s_red)[4]) {
  constexpr int stride_sp = 130;
  const int wid = d >> 5;
  const int lane = d & 31;
  float ms = -INFINITY, ls = 0.f;
  if (d < n_splits) {
    ms = __ldg(base + d * stride_sp);
    ls = __ldg(base + d * stride_sp + 1);
  }
  float mx = ms;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
  if (lane == 0) s_red[wid] = mx;
  __syncthreads();
  float m_max = fmaxf(fmaxf(s_red[0], s_red[1]), fmaxf(s_red[2], s_red[3]));

  float w_s = 0.f;
  float lw = 0.f;
  if (d < n_splits && ls > 0.f && ms > -INFINITY) {
    w_s = expf(ms - m_max);
    lw = ls * w_s;
  }
  s_w[d] = w_s;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) lw += __shfl_xor_sync(0xffffffffu, lw, o);
  if (lane == 0) s_red[wid] = lw;
  __syncthreads();
  const float l_tot = (s_red[0] + s_red[1]) + (s_red[2] + s_red[3]);
  return (l_tot > 0.f) ? (1.f / l_tot) : 0.f;
}

__global__ void __launch_bounds__(128)
attn_decode_reduce_k(const float* __restrict__ split_buf, bf16* __restrict__ out,
                     int rows, int H, int n_splits) {
  constexpr int D = 128;
  constexpr int stride_sp = D + 2;
  __shared__ float s_w[128];
  __shared__ float s_red[4];
  const int r = blockIdx.x;
  const int h = blockIdx.y;
  const int d = threadIdx.x;
  if (r >= rows || h >= H || d >= D) return;
  gl_pdl_wait();
  gl_pdl_trigger();

  const float* base = split_buf + ((size_t)r * H + h) * n_splits * stride_sp;
  float v_tot = 0.f;
  float inv = 0.f;
  if (n_splits <= 128) {
    inv = gl_reduce_split_weights_smem(base, n_splits, d, s_w, s_red);
    for (int s = 0; s < n_splits; ++s) {
      const float w = s_w[s];
      if (w > 0.f) v_tot = fmaf(__ldg(base + s * stride_sp + 2 + d), w, v_tot);
    }
  } else {
    float m_max = -INFINITY;
    for (int s = 0; s < n_splits; ++s) m_max = fmaxf(m_max, __ldg(base + s * stride_sp));
    float l_tot = 0.f;
    for (int s = 0; s < n_splits; ++s) {
      const float ms = __ldg(base + s * stride_sp);
      const float ls = __ldg(base + s * stride_sp + 1);
      if (ls > 0.f && ms > -INFINITY) {
        const float w = expf(ms - m_max);
        l_tot += ls * w;
        v_tot = fmaf(__ldg(base + s * stride_sp + 2 + d), w, v_tot);
      }
    }
    inv = (l_tot > 0.f) ? (1.f / l_tot) : 0.f;
  }
  out[((size_t)r * H + h) * D + d] = f2bf(v_tot * inv);
}

// Fused Split-K attention reduction + sigmoid output gate + direct padded FP16 emission for o_proj.
// Shared-mem split weights cut expf & global m/l loads by 128x + CUDA 13 PDL hides combine gap behind attn tail (STACK:0).
__global__ void __launch_bounds__(128)
attn_decode_reduce_gate_f16_k(const float* __restrict__ split_buf, bf16* __restrict__ out,
                              const bf16* __restrict__ gate, int ldg, __half* __restrict__ f16_out,
                              int rows, int rows_pad, int H, int n_splits) {
  constexpr int D = 128;
  constexpr int stride_sp = D + 2;
  __shared__ float s_w[128];
  __shared__ float s_red[4];
  const int r = blockIdx.x;
  const int h = blockIdx.y;
  const int d = threadIdx.x;
  if (r >= rows_pad || h >= H || d >= D) return;
  gl_pdl_wait();
  gl_pdl_trigger();
  if (r >= rows) {
    if (f16_out) f16_out[((size_t)r * H + h) * D + d] = __float2half(0.f);
    return;
  }

  const float* base = split_buf + ((size_t)r * H + h) * n_splits * stride_sp;
  float v_tot = 0.f;
  float inv = 0.f;
  if (n_splits <= 128) {
    inv = gl_reduce_split_weights_smem(base, n_splits, d, s_w, s_red);
    for (int s = 0; s < n_splits; ++s) {
      const float w = s_w[s];
      if (w > 0.f) v_tot = fmaf(__ldg(base + s * stride_sp + 2 + d), w, v_tot);
    }
  } else {
    float m_max = -INFINITY;
    for (int s = 0; s < n_splits; ++s) m_max = fmaxf(m_max, __ldg(base + s * stride_sp));
    float l_tot = 0.f;
    for (int s = 0; s < n_splits; ++s) {
      const float ms = __ldg(base + s * stride_sp);
      const float ls = __ldg(base + s * stride_sp + 1);
      if (ls > 0.f && ms > -INFINITY) {
        const float w = expf(ms - m_max);
        l_tot += ls * w;
        v_tot = fmaf(__ldg(base + s * stride_sp + 2 + d), w, v_tot);
      }
    }
    inv = (l_tot > 0.f) ? (1.f / l_tot) : 0.f;
  }
  const float ob = bf2f(f2bf(v_tot * inv));
  const float g = bf2f(__ldg(gate + (size_t)r * ldg + h * D + d));
  const bf16 gated = f2bf(ob * (1.f / (1.f + __expf(-g))));
  if (out) out[((size_t)r * H + h) * D + d] = gated;
  if (f16_out) {
    const float fg = bf2f(gated);
    f16_out[((size_t)r * H + h) * D + d] = __float2half_rn(fminf(fmaxf(fg, -65504.f), 65504.f));
  }
}

// ---- SM120 BF16 Tensor Core Paged FlashAttention for Prefill & Multi-Query Verify (HD=128, KT=32, 4 warps) --------------
__device__ __forceinline__ void gl_ldmatrix_x4(uint32_t (&r)[4], const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(gl_smem_u32(p)));
}
__device__ __forceinline__ void gl_ldmatrix_x2(uint32_t (&r)[2], const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
               : "=r"(r[0]), "=r"(r[1])
               : "r"(gl_smem_u32(p)));
}
__device__ __forceinline__ void gl_ldmatrix_x4_trans(uint32_t (&r)[4], const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(gl_smem_u32(p)));
}
__device__ __forceinline__ void gl_mma_bf16(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                            uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t gl_pack_bf16x2(float a, float b) {
  const __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<const uint32_t*>(&h);
}

// ---- SM120 BF16 Tensor Core GQA-16x Shared-KV Paged FlashAttention for Prefill (HD=128, MQ=16, KT=32, 16 warps) --------
// Grid: (n_seqs * max_mt, Hkv[, n_splits]), Block: 512 (16 warps = all 16 Q heads sharing 1 KV head per CTA),
// 96 KiB XOR-swizzled smem (64 KiB sQ + 2-stage double-buffered 16 KiB sK[2] + 16 KiB sV[2]):
//   - Single __syncthreads() per K/V tile (halves barriers vs single-buffered K/V)
//   - Overlaps K[t+2]+V[t+2] HBM prefetch behind the full QK + softmax + PV compute of tile t+1
//   - Bit-exact rescale skip whenever x <= m_prev (avoids 64 fp32 muls + 2 exp2f on ~95% of long-context tiles)
//   - SPLIT_K=true saturates all 188 SMs for incremental cache-hit prefills (17 <= M <= 1024 on long contexts).
template <bool SPLIT_K, bool KV_FP8 = false>
__global__ void __launch_bounds__(512, 1)
attn_prefill_tc_k(const bf16* __restrict__ q, bf16* __restrict__ out, float* __restrict__ split_buf,
                  int H, KvLayout L, int type_layer, const AttnSeq* __restrict__ seqs,
                  int n_seqs, int max_mt, float scale_log2e, int window, int n_splits,
                  const bf16* __restrict__ gate, int ldg) {
  constexpr int HD = 128;
  constexpr int GQA = 16;
  constexpr int MQ = 16;
  constexpr int KT = 32;
  constexpr int NQ = KT / 8;    // 4
  constexpr int NO = HD / 8;    // 16
  constexpr int kVec = HD / 8;  // 16
  constexpr int kStageElems = KT * HD;  // 4096 bf16 = 8 KiB
  constexpr size_t kHeadEl = KV_FP8 ? 72 : 128;

  extern __shared__ __align__(128) bf16 smem[];
  bf16* sQ = smem;                               // 16 * 16 * 128 = 64 KiB
  bf16* sK_base = sQ + GQA * MQ * HD;            // 2 * 32 * 128  = 16 KiB
  bf16* sV_base = sK_base + 2 * kStageElems;     // 2 * 32 * 128  = 16 KiB -> 96 KiB total

  const int seq_i = blockIdx.x / max_mt;
  // Reverse causal schedule: longest query tiles (highest mt) launch first to eliminate tail-wave load imbalance
  const int mt = max_mt - 1 - (blockIdx.x % max_mt);
  const int kv_h = blockIdx.y;
  const int sp = SPLIT_K ? (int)blockIdx.z : 0;
  if (seq_i >= n_seqs) return;

  const AttnSeq sq = seqs[seq_i];
  const int r0 = mt * MQ;
  if (r0 >= sq.n_q) return;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int gq = lane >> 2;
  const int c = lane & 3;
  const int qh = kv_h * GQA + warp;
  const int rowA = gq;
  const int rowB = gq + 8;

  const size_t q_stride = (size_t)H * HD;

  const int q_pos_min = sq.q_pos0 + r0;
  const int q_pos_max = sq.q_pos0 + min(sq.n_q - 1, r0 + MQ - 1);
  const int j_min = (window > 0) ? max(0, q_pos_min - (window - 1)) : 0;
  const int j_max_excl = q_pos_max + 1;
  const int t_all_start = j_min / KT;
  const int t_all_end = (j_max_excl + KT - 1) / KT;
  int t_start = t_all_start;
  int t_end = t_all_end;
  gl_pdl_wait();
  if constexpr (SPLIT_K) {
    const int n_tot = t_all_end - t_all_start;
    const int per_sp = (n_tot + n_splits - 1) / n_splits;
    t_start = t_all_start + sp * per_sp;
    t_end = min(t_all_end, t_start + per_sp);
    if (t_start >= t_end) {
      gl_pdl_trigger();
      if (qh < H) {
        constexpr size_t stride_sp = HD + 2;
        if (r0 + rowA < sq.n_q) {
          float* dst = split_buf + (((size_t)(sq.q_row0 + r0 + rowA) * H + qh) * n_splits + sp) * stride_sp;
          if (c == 0) { dst[0] = -INFINITY; dst[1] = 0.f; }
#pragma unroll
          for (int no = 0; no < NO; ++no) *reinterpret_cast<float2*>(dst + 2 + no * 8 + 2 * c) = make_float2(0.f, 0.f);
        }
        if (r0 + rowB < sq.n_q) {
          float* dst = split_buf + (((size_t)(sq.q_row0 + r0 + rowB) * H + qh) * n_splits + sp) * stride_sp;
          if (c == 0) { dst[0] = -INFINITY; dst[1] = 0.f; }
#pragma unroll
          for (int no = 0; no < NO; ++no) *reinterpret_cast<float2*>(dst + 2 + no * 8 + 2 * c) = make_float2(0.f, 0.f);
        }
      }
      return;
    }
  }

  for (int x = tid; x < GQA * MQ * kVec; x += 512) {
    const int w = x >> 8;
    const int rr = (x >> 4) & 15;
    const int cv = x & 15;
    const int row = r0 + rr;
    bf16* dst = sQ + gl_swz128(w * MQ + rr, cv * 8);
    if (row < sq.n_q && (kv_h * GQA + w) < H) {
      gl_cp_async16(dst, q + (size_t)(sq.q_row0 + row) * q_stride + (size_t)(kv_h * GQA + w) * HD + cv * 8);
    } else {
      *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
    }
  }
  gl_cp_async_commit();

  auto load_kv_pair = [&](int t, int stage) {
    const int j0 = t * KT;
    const int kk_i = tid >> 4;
    const int c8 = (tid & 15) << 3;
    const int swz = gl_swz128(kk_i, c8);
    bf16* dst_k = sK_base + stage * kStageElems + swz;
    bf16* dst_v = sV_base + stage * kStageElems + swz;
    const int j = j0 + kk_i;
    if (j < j_max_excl && j >= j_min) {
      const bf16* pg = sq.pages[j0 >> 6];
      const uint32_t slot_h = (uint32_t)(((j0 & 63) + kk_i) * L.n_layers + type_layer) * (uint32_t)(2 * L.Hkv) + (uint32_t)kv_h;
      const bf16* pk = pg + (size_t)slot_h * kHeadEl;
      const bf16* pv = pk + (size_t)L.Hkv * kHeadEl;
      if constexpr (KV_FP8) {
        gl_load_fp8_8(dst_k, pk, c8);
        gl_load_fp8_8(dst_v, pv, c8);
      } else {
        gl_cp_async16(dst_k, pk + c8);
        gl_cp_async16(dst_v, pv + c8);
      }
    } else {
      *reinterpret_cast<uint4*>(dst_k) = make_uint4(0u, 0u, 0u, 0u);
      *reinterpret_cast<uint4*>(dst_v) = make_uint4(0u, 0u, 0u, 0u);
    }
    if constexpr (!KV_FP8) gl_cp_async_commit();
  };

  if (t_start < t_end) {
    load_kv_pair(t_start, 0);
    if (t_start + 1 < t_end) {
      load_kv_pair(t_start + 1, 1);
      if constexpr (!KV_FP8) gl_cp_async_wait<1>();
      else gl_cp_async_wait<0>();
    } else {
      gl_cp_async_wait<0>();
    }
    __syncthreads();
  }

  float mA = -INFINITY, mB = -INFINITY;
  float lA = 0.f, lB = 0.f;
  float acc[NO][4];
#pragma unroll
  for (int no = 0; no < NO; ++no) acc[no][0] = acc[no][1] = acc[no][2] = acc[no][3] = 0.f;

  const int q_ld_row = warp * MQ + (lane & 15);
  const int q_ld_col = (lane >> 4) * 8;
  const int k_ld_row = lane & 7;
  const int k_ld_col = ((lane >> 3) & 1) * 8;
  const int v_ld_row = lane & 15;
  const int v_ld_col = (lane >> 4) * 8;

  const int posA = sq.q_pos0 + r0 + rowA;
  const int posB = sq.q_pos0 + r0 + rowB;
  const int loA = (window > 0) ? (posA - (window - 1)) : 0;
  const int loB = (window > 0) ? (posB - (window - 1)) : 0;
  const int vis_lo_all = (window > 0) ? (q_pos_max - (window - 1)) : 0;

  for (int t = t_start; t < t_end; ++t) {
    const int cur = (t - t_start) & 1;
    const bf16* sK = sK_base + cur * kStageElems;
    const bf16* sV = sV_base + cur * kStageElems;
    const int j0 = t * KT;

    float s[NQ][4];
#pragma unroll
    for (int nt = 0; nt < NQ; ++nt) s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;

#pragma unroll
    for (int d0 = 0; d0 < HD; d0 += 16) {
      uint32_t qa[4];
      gl_ldmatrix_x4(qa, sQ + gl_swz128(q_ld_row, d0 + q_ld_col));
#pragma unroll
      for (int nt = 0; nt < NQ; ++nt) {
        uint32_t kb[2];
        gl_ldmatrix_x2(kb, sK + gl_swz128(nt * 8 + k_ld_row, d0 + k_ld_col));
        gl_mma_bf16(s[nt], qa[0], qa[1], qa[2], qa[3], kb[0], kb[1]);
      }
    }

    const bool full_vis = (j0 >= vis_lo_all) && (j0 + KT <= q_pos_min + 1);
    float xA = -INFINITY, xB = -INFINITY;
    if (full_vis) {
#pragma unroll
      for (int nt = 0; nt < NQ; ++nt) {
        s[nt][0] *= scale_log2e; s[nt][1] *= scale_log2e;
        s[nt][2] *= scale_log2e; s[nt][3] *= scale_log2e;
        xA = fmaxf(xA, fmaxf(s[nt][0], s[nt][1]));
        xB = fmaxf(xB, fmaxf(s[nt][2], s[nt][3]));
      }
    } else {
#pragma unroll
      for (int nt = 0; nt < NQ; ++nt) {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int j = j0 + nt * 8 + 2 * c + (e & 1);
          const int p_hi = (e < 2) ? posA : posB;
          const int p_lo = (e < 2) ? loA : loB;
          const bool ok = (j >= p_lo) && (j <= p_hi);
          const float val = ok ? (s[nt][e] * scale_log2e) : -INFINITY;
          s[nt][e] = val;
          if (e < 2) xA = fmaxf(xA, val);
          else xB = fmaxf(xB, val);
        }
      }
    }
    xA = fmaxf(xA, __shfl_xor_sync(0xffffffffu, xA, 1));
    xA = fmaxf(xA, __shfl_xor_sync(0xffffffffu, xA, 2));
    xB = fmaxf(xB, __shfl_xor_sync(0xffffffffu, xB, 1));
    xB = fmaxf(xB, __shfl_xor_sync(0xffffffffu, xB, 2));

    if (xA > mA) {
      if (t > t_start && mA != -INFINITY) {
        const float scA = gl_exp2f(mA - xA);
        lA *= scA;
#pragma unroll
        for (int no = 0; no < NO; ++no) { acc[no][0] *= scA; acc[no][1] *= scA; }
      }
      mA = xA;
    }
    if (xB > mB) {
      if (t > t_start && mB != -INFINITY) {
        const float scB = gl_exp2f(mB - xB);
        lB *= scB;
#pragma unroll
        for (int no = 0; no < NO; ++no) { acc[no][2] *= scB; acc[no][3] *= scB; }
      }
      mB = xB;
    }

    uint32_t pA[2][4];
    float sumA = 0.f, sumB = 0.f;
    if (full_vis) {
#pragma unroll
      for (int nt = 0; nt < NQ; ++nt) {
        const float p0 = gl_exp2f(s[nt][0] - mA);
        const float p1 = gl_exp2f(s[nt][1] - mA);
        const float p2 = gl_exp2f(s[nt][2] - mB);
        const float p3 = gl_exp2f(s[nt][3] - mB);
        sumA += p0 + p1;
        sumB += p2 + p3;
        const int k_half = nt >> 1;
        if ((nt & 1) == 0) {
          pA[k_half][0] = gl_pack_bf16x2(p0, p1);
          pA[k_half][1] = gl_pack_bf16x2(p2, p3);
        } else {
          pA[k_half][2] = gl_pack_bf16x2(p0, p1);
          pA[k_half][3] = gl_pack_bf16x2(p2, p3);
        }
      }
    } else {
#pragma unroll
      for (int nt = 0; nt < NQ; ++nt) {
        const float p0 = (s[nt][0] == -INFINITY) ? 0.f : gl_exp2f(s[nt][0] - mA);
        const float p1 = (s[nt][1] == -INFINITY) ? 0.f : gl_exp2f(s[nt][1] - mA);
        const float p2 = (s[nt][2] == -INFINITY) ? 0.f : gl_exp2f(s[nt][2] - mB);
        const float p3 = (s[nt][3] == -INFINITY) ? 0.f : gl_exp2f(s[nt][3] - mB);
        sumA += p0 + p1;
        sumB += p2 + p3;
        const int k_half = nt >> 1;
        if ((nt & 1) == 0) {
          pA[k_half][0] = gl_pack_bf16x2(p0, p1);
          pA[k_half][1] = gl_pack_bf16x2(p2, p3);
        } else {
          pA[k_half][2] = gl_pack_bf16x2(p0, p1);
          pA[k_half][3] = gl_pack_bf16x2(p2, p3);
        }
      }
    }
    sumA += __shfl_xor_sync(0xffffffffu, sumA, 1);
    sumA += __shfl_xor_sync(0xffffffffu, sumA, 2);
    sumB += __shfl_xor_sync(0xffffffffu, sumB, 1);
    sumB += __shfl_xor_sync(0xffffffffu, sumB, 2);
    lA += sumA;
    lB += sumB;

#pragma unroll
    for (int kh = 0; kh < 2; ++kh) {
      const int k_base = kh * 16;
#pragma unroll
      for (int np = 0; np < NO; np += 2) {
        uint32_t vb[4];
        gl_ldmatrix_x4_trans(vb, sV + gl_swz128(k_base + v_ld_row, np * 8 + v_ld_col));
        gl_mma_bf16(acc[np], pA[kh][0], pA[kh][1], pA[kh][2], pA[kh][3], vb[0], vb[1]);
        gl_mma_bf16(acc[np + 1], pA[kh][0], pA[kh][1], pA[kh][2], pA[kh][3], vb[2], vb[3]);
      }
    }

    if (t + 1 < t_end) {
      if constexpr (!KV_FP8) gl_cp_async_wait<0>();
      __syncthreads();
      if (t + 2 < t_end) load_kv_pair(t + 2, cur);
    }
  }

  gl_pdl_trigger();
  if (qh >= H) return;
  if constexpr (!SPLIT_K) {
    const float invA = (lA > 0.f) ? (1.f / lA) : 0.f;
    const float invB = (lB > 0.f) ? (1.f / lB) : 0.f;
    bf16* O_base = out + (size_t)sq.q_row0 * q_stride + (size_t)qh * HD;
    if (r0 + rowA < sq.n_q) {
      bf16* oa = O_base + (size_t)(r0 + rowA) * q_stride;
      const bf16* ga = gate ? (gate + (size_t)(sq.q_row0 + r0 + rowA) * ldg + (size_t)qh * HD) : nullptr;
#pragma unroll
      for (int no = 0; no < NO; ++no) {
        gl_store_attn_pair(oa, nullptr, ga, no * 8 + 2 * c, acc[no][0] * invA, acc[no][1] * invA);
      }
    }
    if (r0 + rowB < sq.n_q) {
      bf16* ob = O_base + (size_t)(r0 + rowB) * q_stride;
      const bf16* gb = gate ? (gate + (size_t)(sq.q_row0 + r0 + rowB) * ldg + (size_t)qh * HD) : nullptr;
#pragma unroll
      for (int no = 0; no < NO; ++no) {
        gl_store_attn_pair(ob, nullptr, gb, no * 8 + 2 * c, acc[no][2] * invB, acc[no][3] * invB);
      }
    }
  } else {
    constexpr float kLn2 = 0.6931471805599453f;
    constexpr size_t stride_sp = HD + 2;
    if (r0 + rowA < sq.n_q) {
      float* dst = split_buf + (((size_t)(sq.q_row0 + r0 + rowA) * H + qh) * n_splits + sp) * stride_sp;
      if (c == 0) {
        dst[0] = (mA == -INFINITY) ? -INFINITY : (mA * kLn2);
        dst[1] = lA;
      }
#pragma unroll
      for (int no = 0; no < NO; ++no) {
        *reinterpret_cast<float2*>(dst + 2 + no * 8 + 2 * c) = make_float2(acc[no][0], acc[no][1]);
      }
    }
    if (r0 + rowB < sq.n_q) {
      float* dst = split_buf + (((size_t)(sq.q_row0 + r0 + rowB) * H + qh) * n_splits + sp) * stride_sp;
      if (c == 0) {
        dst[0] = (mB == -INFINITY) ? -INFINITY : (mB * kLn2);
        dst[1] = lB;
      }
#pragma unroll
      for (int no = 0; no < NO; ++no) {
        *reinterpret_cast<float2*>(dst + 2 + no * 8 + 2 * c) = make_float2(acc[no][2], acc[no][3]);
      }
    }
  }
}

// ---- SM120 BF16 Tensor Core GQA-4x Verify Split-K Attention (short/medium & SWA: eff_k <= 32768) -----------------------
// Grid: (n_seqs * 4, Hkv, n_splits), Block: 128 (4 warps, 34.8 KiB smem -> 2 CTAs/SM).
// Maximizes CTA parallelism across 188 SMs for SWA (window=2048) and short/medium global context.
__global__ void __launch_bounds__(128, 2)
attn_verify_gqa4_tc_splitk_k(const bf16* __restrict__ q, bf16* __restrict__ out, float* __restrict__ split_buf,
                             int H, KvLayout L, int type_layer, const AttnSeq* __restrict__ seqs,
                             int n_seqs, float scale_log2e, int window, int n_splits,
                             const bf16* __restrict__ gate, int ldg, __half* __restrict__ f16_out) {
  constexpr int HD = 128;
  constexpr int GQA = 16;
  constexpr int MQ = 16;
  constexpr int KT = 32;
  constexpr int NT = 128;
  constexpr int NQ = KT / 8;    // 4
  constexpr int NO = HD / 8;    // 16
  constexpr int QS = HD + 8;    // 136
  constexpr int KS = HD + 8;
  constexpr int kVec = HD / 8;  // 16

  __shared__ __align__(128) bf16 sQ[4 * MQ * QS];
  __shared__ __align__(128) bf16 sK[KT * KS];
  __shared__ __align__(128) bf16 sV[KT * KS];

  const int seq_i = blockIdx.x >> 2;
  const int qgrp = blockIdx.x & 3;
  const int kv_h = blockIdx.y;
  const int sp = blockIdx.z;
  if (seq_i >= n_seqs) return;

  const AttnSeq sq = seqs[seq_i];
  const int n_q = sq.n_q;
  if (n_q <= 0) return;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int gq = lane >> 2;
  const int c = lane & 3;
  const int rowA = gq;
  const int rowB = gq + 8;
  const int qh = kv_h * GQA + qgrp * 4 + warp;

  const size_t head_el = (size_t)L.head_elems();
  const size_t q_stride = (size_t)H * HD;
  const size_t kv_head_off = (size_t)kv_h * head_el;
  const size_t v_delta = (size_t)L.Hkv * head_el;

  const int q_pos_min = sq.q_pos0;
  const int q_pos_max = sq.q_pos0 + n_q - 1;
  const int j_min = (window > 0) ? max(0, q_pos_min - (window - 1)) : 0;
  const int j_max_excl = q_pos_max + 1;
  const int n_tiles = (j_max_excl - j_min + KT - 1) / KT;
  const int tiles_per_sp = (n_tiles + n_splits - 1) / n_splits;
  const int t_start = sp * tiles_per_sp;
  const int t_end = min(n_tiles, t_start + tiles_per_sp);

  gl_pdl_wait();
  if (t_start >= t_end) {
    gl_pdl_trigger();
    if (qh < H && n_splits > 1) {
      constexpr size_t stride_sp = HD + 2;
      if (rowA < n_q) {
        float* dst = split_buf + (((size_t)(sq.q_row0 + rowA) * H + qh) * n_splits + sp) * stride_sp;
        if (c == 0) { dst[0] = -INFINITY; dst[1] = 0.f; }
#pragma unroll
        for (int no = 0; no < NO; ++no) *reinterpret_cast<float2*>(dst + 2 + no * 8 + 2 * c) = make_float2(0.f, 0.f);
      }
      if (rowB < n_q) {
        float* dst = split_buf + (((size_t)(sq.q_row0 + rowB) * H + qh) * n_splits + sp) * stride_sp;
        if (c == 0) { dst[0] = -INFINITY; dst[1] = 0.f; }
#pragma unroll
        for (int no = 0; no < NO; ++no) *reinterpret_cast<float2*>(dst + 2 + no * 8 + 2 * c) = make_float2(0.f, 0.f);
      }
    }
    return;
  }

  for (int x = tid; x < 4 * MQ * kVec; x += NT) {
    const int w = x >> 8;
    const int rr = (x >> 4) & 15;
    const int cv = x & 15;
    const int qh_ld = kv_h * GQA + qgrp * 4 + w;
    bf16* dst = sQ + (w * MQ + rr) * QS + cv * 8;
    if (rr < n_q && qh_ld < H) {
      gl_cp_async16(dst, q + (size_t)(sq.q_row0 + rr) * q_stride + (size_t)qh_ld * HD + cv * 8);
    } else {
      *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
    }
  }
  gl_cp_async_commit();

  auto load_kv = [&](int t, bool is_v) {
    const int j0 = j_min + t * KT;
    bf16* dst_base = is_v ? sV : sK;
    for (int x = tid; x < KT * kVec; x += NT) {
      const int kk = x >> 4;
      const int cv = x & 15;
      const int j = j0 + kk;
      bf16* dst = dst_base + kk * KS + cv * 8;
      if (j < j_max_excl) {
        const bf16* pg = sq.pages[j >> 6];
        const size_t base_off = L.k_off_elems(j & 63, type_layer) + (is_v ? v_delta : 0) + kv_head_off;
        if (L.fp8) gl_load_fp8_8(dst, pg + base_off, cv * 8);
        else gl_cp_async16(dst, pg + base_off + cv * 8);
      } else {
        *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    if (!L.fp8) gl_cp_async_commit();
  };

  if (t_start < t_end) load_kv(t_start, false);

  float mA = -INFINITY, mB = -INFINITY;
  float lA = 0.f, lB = 0.f;
  float acc[NO][4];
#pragma unroll
  for (int no = 0; no < NO; ++no) acc[no][0] = acc[no][1] = acc[no][2] = acc[no][3] = 0.f;

  const int q_ld_row = warp * MQ + (lane & 15);
  const int q_ld_col = (lane >> 4) * 8;
  const int k_ld_row = lane & 7;
  const int k_ld_col = ((lane >> 3) & 1) * 8;
  const int v_ld_row = lane & 15;
  const int v_ld_col = (lane >> 4) * 8;

  const int posA = sq.q_pos0 + rowA;
  const int posB = sq.q_pos0 + rowB;
  const int loA = (window > 0) ? (posA - (window - 1)) : 0;
  const int loB = (window > 0) ? (posB - (window - 1)) : 0;

  for (int t = t_start; t < t_end; ++t) {
    const int j0 = j_min + t * KT;
    gl_cp_async_wait<0>();
    __syncthreads();
    load_kv(t, true);

    float s[NQ][4];
#pragma unroll
    for (int nt = 0; nt < NQ; ++nt) s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;

#pragma unroll
    for (int d0 = 0; d0 < HD; d0 += 16) {
      uint32_t qa[4];
      gl_ldmatrix_x4(qa, sQ + q_ld_row * QS + d0 + q_ld_col);
#pragma unroll
      for (int nt = 0; nt < NQ; ++nt) {
        uint32_t kb[2];
        gl_ldmatrix_x2(kb, sK + (nt * 8 + k_ld_row) * KS + d0 + k_ld_col);
        gl_mma_bf16(s[nt], qa[0], qa[1], qa[2], qa[3], kb[0], kb[1]);
      }
    }

    const bool full_vis = (j0 >= (window > 0 ? (q_pos_max - (window - 1)) : 0)) && (j0 + KT <= q_pos_min + 1);
    float xA = -INFINITY, xB = -INFINITY;
    if (full_vis) {
#pragma unroll
      for (int nt = 0; nt < NQ; ++nt) {
        s[nt][0] *= scale_log2e; s[nt][1] *= scale_log2e;
        s[nt][2] *= scale_log2e; s[nt][3] *= scale_log2e;
        xA = fmaxf(xA, fmaxf(s[nt][0], s[nt][1]));
        xB = fmaxf(xB, fmaxf(s[nt][2], s[nt][3]));
      }
    } else {
#pragma unroll
      for (int nt = 0; nt < NQ; ++nt) {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int j = j0 + nt * 8 + 2 * c + (e & 1);
          const int p_hi = (e < 2) ? posA : posB;
          const int p_lo = (e < 2) ? loA : loB;
          const bool ok = (j >= p_lo) && (j <= p_hi);
          const float val = ok ? (s[nt][e] * scale_log2e) : -INFINITY;
          s[nt][e] = val;
          if (e < 2) xA = fmaxf(xA, val);
          else xB = fmaxf(xB, val);
        }
      }
    }
    xA = fmaxf(xA, __shfl_xor_sync(0xffffffffu, xA, 1));
    xA = fmaxf(xA, __shfl_xor_sync(0xffffffffu, xA, 2));
    xB = fmaxf(xB, __shfl_xor_sync(0xffffffffu, xB, 1));
    xB = fmaxf(xB, __shfl_xor_sync(0xffffffffu, xB, 2));

    if (xA > mA) {
      if (mA > -INFINITY) {
        const float scA = gl_exp2f(mA - xA);
        lA *= scA;
#pragma unroll
        for (int no = 0; no < NO; ++no) { acc[no][0] *= scA; acc[no][1] *= scA; }
      }
      mA = xA;
    }
    if (xB > mB) {
      if (mB > -INFINITY) {
        const float scB = gl_exp2f(mB - xB);
        lB *= scB;
#pragma unroll
        for (int no = 0; no < NO; ++no) { acc[no][2] *= scB; acc[no][3] *= scB; }
      }
      mB = xB;
    }

    uint32_t pA[2][4];
    float sumA = 0.f, sumB = 0.f;
    if (full_vis) {
#pragma unroll
      for (int nt = 0; nt < NQ; ++nt) {
        const float p0 = gl_exp2f(s[nt][0] - mA);
        const float p1 = gl_exp2f(s[nt][1] - mA);
        const float p2 = gl_exp2f(s[nt][2] - mB);
        const float p3 = gl_exp2f(s[nt][3] - mB);
        sumA += p0 + p1;
        sumB += p2 + p3;
        const int k_half = nt >> 1;
        if ((nt & 1) == 0) { pA[k_half][0] = gl_pack_bf16x2(p0, p1); pA[k_half][1] = gl_pack_bf16x2(p2, p3); }
        else               { pA[k_half][2] = gl_pack_bf16x2(p0, p1); pA[k_half][3] = gl_pack_bf16x2(p2, p3); }
      }
    } else {
#pragma unroll
      for (int nt = 0; nt < NQ; ++nt) {
        const float p0 = (s[nt][0] == -INFINITY) ? 0.f : gl_exp2f(s[nt][0] - mA);
        const float p1 = (s[nt][1] == -INFINITY) ? 0.f : gl_exp2f(s[nt][1] - mA);
        const float p2 = (s[nt][2] == -INFINITY) ? 0.f : gl_exp2f(s[nt][2] - mB);
        const float p3 = (s[nt][3] == -INFINITY) ? 0.f : gl_exp2f(s[nt][3] - mB);
        sumA += p0 + p1;
        sumB += p2 + p3;
        const int k_half = nt >> 1;
        if ((nt & 1) == 0) { pA[k_half][0] = gl_pack_bf16x2(p0, p1); pA[k_half][1] = gl_pack_bf16x2(p2, p3); }
        else               { pA[k_half][2] = gl_pack_bf16x2(p0, p1); pA[k_half][3] = gl_pack_bf16x2(p2, p3); }
      }
    }
    sumA += __shfl_xor_sync(0xffffffffu, sumA, 1);
    sumA += __shfl_xor_sync(0xffffffffu, sumA, 2);
    sumB += __shfl_xor_sync(0xffffffffu, sumB, 1);
    sumB += __shfl_xor_sync(0xffffffffu, sumB, 2);
    lA += sumA;
    lB += sumB;

    gl_cp_async_wait<0>();
    __syncthreads();
    if (t + 1 < t_end) load_kv(t + 1, false);

#pragma unroll
    for (int kh = 0; kh < 2; ++kh) {
      const int k_base = kh * 16;
#pragma unroll
      for (int np = 0; np < NO; np += 2) {
        uint32_t vb[4];
        gl_ldmatrix_x4_trans(vb, sV + (k_base + v_ld_row) * KS + np * 8 + v_ld_col);
        gl_mma_bf16(acc[np], pA[kh][0], pA[kh][1], pA[kh][2], pA[kh][3], vb[0], vb[1]);
        gl_mma_bf16(acc[np + 1], pA[kh][0], pA[kh][1], pA[kh][2], pA[kh][3], vb[2], vb[3]);
      }
    }
  }

  gl_pdl_trigger();
  if (qh >= H) return;
  if (n_splits == 1) {
    const float invA = (lA > 0.f) ? (1.f / lA) : 0.f;
    const float invB = (lB > 0.f) ? (1.f / lB) : 0.f;
    if (rowA < n_q) {
      const size_t rA = (size_t)(sq.q_row0 + rowA);
      bf16* oa = out ? (out + rA * q_stride + (size_t)qh * HD) : nullptr;
      __half* fa = f16_out ? (f16_out + rA * q_stride + (size_t)qh * HD) : nullptr;
      const bf16* ga = gate ? (gate + rA * ldg + (size_t)qh * HD) : nullptr;
#pragma unroll
      for (int no = 0; no < NO; ++no) {
        gl_store_attn_pair(oa, fa, ga, no * 8 + 2 * c, acc[no][0] * invA, acc[no][1] * invA);
      }
    }
    if (rowB < n_q) {
      const size_t rB = (size_t)(sq.q_row0 + rowB);
      bf16* ob = out ? (out + rB * q_stride + (size_t)qh * HD) : nullptr;
      __half* fb = f16_out ? (f16_out + rB * q_stride + (size_t)qh * HD) : nullptr;
      const bf16* gb = gate ? (gate + rB * ldg + (size_t)qh * HD) : nullptr;
#pragma unroll
      for (int no = 0; no < NO; ++no) {
        gl_store_attn_pair(ob, fb, gb, no * 8 + 2 * c, acc[no][2] * invB, acc[no][3] * invB);
      }
    }
  } else {
    constexpr float kLn2 = 0.6931471805599453f;
    constexpr size_t stride_sp = HD + 2;
    if (rowA < n_q) {
      float* dst = split_buf + (((size_t)(sq.q_row0 + rowA) * H + qh) * n_splits + sp) * stride_sp;
      if (c == 0) {
        dst[0] = (mA == -INFINITY) ? -INFINITY : (mA * kLn2);
        dst[1] = lA;
      }
#pragma unroll
      for (int no = 0; no < NO; ++no) {
        *reinterpret_cast<float2*>(dst + 2 + no * 8 + 2 * c) = make_float2(acc[no][0], acc[no][1]);
      }
    }
    if (rowB < n_q) {
      float* dst = split_buf + (((size_t)(sq.q_row0 + rowB) * H + qh) * n_splits + sp) * stride_sp;
      if (c == 0) {
        dst[0] = (mB == -INFINITY) ? -INFINITY : (mB * kLn2);
        dst[1] = lB;
      }
#pragma unroll
      for (int no = 0; no < NO; ++no) {
        *reinterpret_cast<float2*>(dst + 2 + no * 8 + 2 * c) = make_float2(acc[no][2], acc[no][3]);
      }
    }
  }
}

// ---- SM120 BF16 Tensor Core GQA-16x Shared-KV Multi-Query Verify Split-K Attention (long global: eff_k > 32768) ---------
// Grid: (n_seqs, Hkv, n_splits), Block: 512 (16 warps = all 16 Q heads sharing 1 KV head per CTA), 96 KiB double-buffered XOR-swizzled smem.
// Single __syncthreads()/tile + overlapped K+V cp.async prefetch (matching attn_verify_tree_tc_splitk_k).
template <bool KV_FP8 = false>
__global__ void __launch_bounds__(512, 1)
attn_verify_tc_splitk_k(const bf16* __restrict__ q, bf16* __restrict__ out, float* __restrict__ split_buf,
                        int H, KvLayout L, int type_layer, const AttnSeq* __restrict__ seqs,
                        int n_seqs, float scale_log2e, int window, int n_splits) {
  constexpr int HD = 128;
  constexpr int GQA = 16;
  constexpr int MQ = 16;
  constexpr int KT = 32;
  constexpr int NQ = KT / 8;    // 4
  constexpr int NO = HD / 8;    // 16
  constexpr int kVec = HD / 8;  // 16
  constexpr int kStageElems = KT * HD;  // 8 KiB
  constexpr size_t kHeadEl = KV_FP8 ? 72 : 128;

  extern __shared__ __align__(128) bf16 smem[];
  bf16* sQ = smem;                               // 64 KiB
  bf16* sK_base = sQ + GQA * MQ * HD;            // 16 KiB (2 stages)
  bf16* sV_base = sK_base + 2 * kStageElems;     // 16 KiB (2 stages) -> 96 KiB total

  const int seq_i = blockIdx.x;
  const int kv_h = blockIdx.y;
  const int sp = blockIdx.z;
  if (seq_i >= n_seqs) return;

  const AttnSeq sq = seqs[seq_i];
  const int n_q = sq.n_q;
  if (n_q <= 0) return;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int gq = lane >> 2;
  const int c = lane & 3;
  const int rowA = gq;
  const int rowB = gq + 8;
  const int qh = kv_h * GQA + warp;

  const size_t q_stride = (size_t)H * HD;
  const size_t kv_head_off = (size_t)kv_h * kHeadEl;
  const size_t v_delta = (size_t)L.Hkv * kHeadEl;

  const int q_pos_min = sq.q_pos0;
  const int q_pos_max = sq.q_pos0 + n_q - 1;
  const int j_min = (window > 0) ? max(0, q_pos_min - (window - 1)) : 0;
  const int j_max_excl = q_pos_max + 1;
  const int n_tiles = (j_max_excl - j_min + KT - 1) / KT;
  const int tiles_per_sp = (n_tiles + n_splits - 1) / n_splits;
  const int t_start = sp * tiles_per_sp;
  const int t_end = min(n_tiles, t_start + tiles_per_sp);

  gl_pdl_wait();
  if (t_start >= t_end) {
    gl_pdl_trigger();
    if (qh < H && n_splits > 1) {
      constexpr size_t stride_sp = HD + 2;
      if (rowA < n_q) {
        float* dst = split_buf + (((size_t)(sq.q_row0 + rowA) * H + qh) * n_splits + sp) * stride_sp;
        if (c == 0) { dst[0] = -INFINITY; dst[1] = 0.f; }
#pragma unroll
        for (int no = 0; no < NO; ++no) *reinterpret_cast<float2*>(dst + 2 + no * 8 + 2 * c) = make_float2(0.f, 0.f);
      }
      if (rowB < n_q) {
        float* dst = split_buf + (((size_t)(sq.q_row0 + rowB) * H + qh) * n_splits + sp) * stride_sp;
        if (c == 0) { dst[0] = -INFINITY; dst[1] = 0.f; }
#pragma unroll
        for (int no = 0; no < NO; ++no) *reinterpret_cast<float2*>(dst + 2 + no * 8 + 2 * c) = make_float2(0.f, 0.f);
      }
    }
    return;
  }

  for (int x = tid; x < GQA * MQ * kVec; x += 512) {
    const int w = x >> 8;
    const int rr = (x >> 4) & 15;
    const int cv = x & 15;
    const int qh_ld = kv_h * GQA + w;
    bf16* dst = sQ + gl_swz128(w * MQ + rr, cv * 8);
    if (rr < n_q && qh_ld < H) {
      gl_cp_async16(dst, q + (size_t)(sq.q_row0 + rr) * q_stride + (size_t)qh_ld * HD + cv * 8);
    } else {
      *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
    }
  }
  gl_cp_async_commit();

  const int kk_tid = tid >> 4;
  const int c8_tid = (tid & 15) << 3;
  const size_t k_extra = kv_head_off + (KV_FP8 ? 0 : (size_t)c8_tid);
  const size_t v_extra = v_delta + k_extra;
  const int swz_kv = gl_swz128(kk_tid, c8_tid);
  const int n_lay = L.n_layers;
  const size_t slot_el = (size_t)(2 * L.Hkv) * kHeadEl;

  auto load_kv_pair = [&](int t, int stage) {
    const int j0 = j_min + t * KT;
    bf16* dst_k = sK_base + stage * kStageElems + swz_kv;
    bf16* dst_v = sV_base + stage * kStageElems + swz_kv;
    const int j = j0 + kk_tid;
    if (j < j_max_excl) {
      const bf16* pg = sq.pages[j >> 6];
      const size_t off = (size_t)(((j & 63) * n_lay) + type_layer) * slot_el;
      if constexpr (KV_FP8) {
        gl_load_fp8_8(dst_k, pg + off + k_extra, c8_tid);
        gl_load_fp8_8(dst_v, pg + off + v_extra, c8_tid);
      } else {
        gl_cp_async16(dst_k, pg + off + k_extra);
        gl_cp_async16(dst_v, pg + off + v_extra);
      }
    } else {
      *reinterpret_cast<uint4*>(dst_k) = make_uint4(0u, 0u, 0u, 0u);
      *reinterpret_cast<uint4*>(dst_v) = make_uint4(0u, 0u, 0u, 0u);
    }
    if constexpr (!KV_FP8) gl_cp_async_commit();
  };

  load_kv_pair(t_start, 0);
  if (t_start + 1 < t_end) {
    load_kv_pair(t_start + 1, 1);
    if constexpr (!KV_FP8) gl_cp_async_wait<1>();
    else gl_cp_async_wait<0>();
  } else {
    gl_cp_async_wait<0>();
  }
  __syncthreads();

  float mA = -INFINITY, mB = -INFINITY;
  float lA = 0.f, lB = 0.f;
  float acc[NO][4];
#pragma unroll
  for (int no = 0; no < NO; ++no) acc[no][0] = acc[no][1] = acc[no][2] = acc[no][3] = 0.f;

  const int q_ld_row = warp * MQ + (lane & 15);
  const int q_ld_col = (lane >> 4) * 8;
  const int k_ld_row = lane & 7;
  const int k_ld_col = ((lane >> 3) & 1) * 8;
  const int v_ld_row = lane & 15;
  const int v_ld_col = (lane >> 4) * 8;

  const int posA = sq.q_pos0 + rowA;
  const int posB = sq.q_pos0 + rowB;
  const int loA = (window > 0) ? (posA - (window - 1)) : 0;
  const int loB = (window > 0) ? (posB - (window - 1)) : 0;

  for (int t = t_start; t < t_end; ++t) {
    const int cur = (t - t_start) & 1;
    const bf16* sK = sK_base + cur * kStageElems;
    const bf16* sV = sV_base + cur * kStageElems;
    const int j0 = j_min + t * KT;

    float s[NQ][4];
#pragma unroll
    for (int nt = 0; nt < NQ; ++nt) s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;

#pragma unroll
    for (int d0 = 0; d0 < HD; d0 += 16) {
      uint32_t qa[4];
      gl_ldmatrix_x4(qa, sQ + gl_swz128(q_ld_row, d0 + q_ld_col));
#pragma unroll
      for (int nt = 0; nt < NQ; ++nt) {
        uint32_t kb[2];
        gl_ldmatrix_x2(kb, sK + gl_swz128(nt * 8 + k_ld_row, d0 + k_ld_col));
        gl_mma_bf16(s[nt], qa[0], qa[1], qa[2], qa[3], kb[0], kb[1]);
      }
    }

    const bool full_vis = (j0 >= (window > 0 ? (q_pos_max - (window - 1)) : 0)) && (j0 + KT <= q_pos_min + 1);
    float xA = -INFINITY, xB = -INFINITY;
    if (full_vis) {
#pragma unroll
      for (int nt = 0; nt < NQ; ++nt) {
        s[nt][0] *= scale_log2e; s[nt][1] *= scale_log2e;
        s[nt][2] *= scale_log2e; s[nt][3] *= scale_log2e;
        xA = fmaxf(xA, fmaxf(s[nt][0], s[nt][1]));
        xB = fmaxf(xB, fmaxf(s[nt][2], s[nt][3]));
      }
    } else {
#pragma unroll
      for (int nt = 0; nt < NQ; ++nt) {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int j = j0 + nt * 8 + 2 * c + (e & 1);
          const int p_hi = (e < 2) ? posA : posB;
          const int p_lo = (e < 2) ? loA : loB;
          const bool ok = (j >= p_lo) && (j <= p_hi);
          const float val = ok ? (s[nt][e] * scale_log2e) : -INFINITY;
          s[nt][e] = val;
          if (e < 2) xA = fmaxf(xA, val);
          else xB = fmaxf(xB, val);
        }
      }
    }
    xA = fmaxf(xA, __shfl_xor_sync(0xffffffffu, xA, 1));
    xA = fmaxf(xA, __shfl_xor_sync(0xffffffffu, xA, 2));
    xB = fmaxf(xB, __shfl_xor_sync(0xffffffffu, xB, 1));
    xB = fmaxf(xB, __shfl_xor_sync(0xffffffffu, xB, 2));

    if (xA > mA) {
      if (mA > -INFINITY) {
        const float scA = gl_exp2f(mA - xA);
        lA *= scA;
#pragma unroll
        for (int no = 0; no < NO; ++no) { acc[no][0] *= scA; acc[no][1] *= scA; }
      }
      mA = xA;
    }
    if (xB > mB) {
      if (mB > -INFINITY) {
        const float scB = gl_exp2f(mB - xB);
        lB *= scB;
#pragma unroll
        for (int no = 0; no < NO; ++no) { acc[no][2] *= scB; acc[no][3] *= scB; }
      }
      mB = xB;
    }

    uint32_t pA[2][4];
    float sumA = 0.f, sumB = 0.f;
    if (full_vis) {
#pragma unroll
      for (int nt = 0; nt < NQ; ++nt) {
        const float p0 = gl_exp2f(s[nt][0] - mA);
        const float p1 = gl_exp2f(s[nt][1] - mA);
        const float p2 = gl_exp2f(s[nt][2] - mB);
        const float p3 = gl_exp2f(s[nt][3] - mB);
        sumA += p0 + p1;
        sumB += p2 + p3;
        const int k_half = nt >> 1;
        if ((nt & 1) == 0) {
          pA[k_half][0] = gl_pack_bf16x2(p0, p1);
          pA[k_half][1] = gl_pack_bf16x2(p2, p3);
        } else {
          pA[k_half][2] = gl_pack_bf16x2(p0, p1);
          pA[k_half][3] = gl_pack_bf16x2(p2, p3);
        }
      }
    } else {
#pragma unroll
      for (int nt = 0; nt < NQ; ++nt) {
        const float p0 = (s[nt][0] == -INFINITY) ? 0.f : gl_exp2f(s[nt][0] - mA);
        const float p1 = (s[nt][1] == -INFINITY) ? 0.f : gl_exp2f(s[nt][1] - mA);
        const float p2 = (s[nt][2] == -INFINITY) ? 0.f : gl_exp2f(s[nt][2] - mB);
        const float p3 = (s[nt][3] == -INFINITY) ? 0.f : gl_exp2f(s[nt][3] - mB);
        sumA += p0 + p1;
        sumB += p2 + p3;
        const int k_half = nt >> 1;
        if ((nt & 1) == 0) {
          pA[k_half][0] = gl_pack_bf16x2(p0, p1);
          pA[k_half][1] = gl_pack_bf16x2(p2, p3);
        } else {
          pA[k_half][2] = gl_pack_bf16x2(p0, p1);
          pA[k_half][3] = gl_pack_bf16x2(p2, p3);
        }
      }
    }
    sumA += __shfl_xor_sync(0xffffffffu, sumA, 1);
    sumA += __shfl_xor_sync(0xffffffffu, sumA, 2);
    sumB += __shfl_xor_sync(0xffffffffu, sumB, 1);
    sumB += __shfl_xor_sync(0xffffffffu, sumB, 2);
    lA += sumA;
    lB += sumB;

#pragma unroll
    for (int kh = 0; kh < 2; ++kh) {
      const int k_base = kh * 16;
#pragma unroll
      for (int np = 0; np < NO; np += 2) {
        uint32_t vb[4];
        gl_ldmatrix_x4_trans(vb, sV + gl_swz128(k_base + v_ld_row, np * 8 + v_ld_col));
        gl_mma_bf16(acc[np], pA[kh][0], pA[kh][1], pA[kh][2], pA[kh][3], vb[0], vb[1]);
        gl_mma_bf16(acc[np + 1], pA[kh][0], pA[kh][1], pA[kh][2], pA[kh][3], vb[2], vb[3]);
      }
    }

    if (t + 1 < t_end) {
      if constexpr (!KV_FP8) gl_cp_async_wait<0>();
      __syncthreads();
      if (t + 2 < t_end) load_kv_pair(t + 2, cur);
    }
  }

  gl_pdl_trigger();
  if (qh >= H) return;
  if (n_splits == 1) {
    const float invA = (lA > 0.f) ? (1.f / lA) : 0.f;
    const float invB = (lB > 0.f) ? (1.f / lB) : 0.f;
    bf16* O_base = out + (size_t)sq.q_row0 * q_stride + (size_t)qh * HD;
    if (rowA < n_q) {
      bf16* oa = O_base + (size_t)rowA * q_stride;
#pragma unroll
      for (int no = 0; no < NO; ++no) {
        gl_store_attn_pair(oa, nullptr, nullptr, no * 8 + 2 * c, acc[no][0] * invA, acc[no][1] * invA);
      }
    }
    if (rowB < n_q) {
      bf16* ob = O_base + (size_t)rowB * q_stride;
#pragma unroll
      for (int no = 0; no < NO; ++no) {
        gl_store_attn_pair(ob, nullptr, nullptr, no * 8 + 2 * c, acc[no][2] * invB, acc[no][3] * invB);
      }
    }
  } else {
    constexpr float kLn2 = 0.6931471805599453f;
    constexpr size_t stride_sp = HD + 2;
    if (rowA < n_q) {
      float* dst = split_buf + (((size_t)(sq.q_row0 + rowA) * H + qh) * n_splits + sp) * stride_sp;
      if (c == 0) {
        dst[0] = (mA == -INFINITY) ? -INFINITY : (mA * kLn2);
        dst[1] = lA;
      }
#pragma unroll
      for (int no = 0; no < NO; ++no) {
        *reinterpret_cast<float2*>(dst + 2 + no * 8 + 2 * c) = make_float2(acc[no][0], acc[no][1]);
      }
    }
    if (rowB < n_q) {
      float* dst = split_buf + (((size_t)(sq.q_row0 + rowB) * H + qh) * n_splits + sp) * stride_sp;
      if (c == 0) {
        dst[0] = (mB == -INFINITY) ? -INFINITY : (mB * kLn2);
        dst[1] = lB;
      }
#pragma unroll
      for (int no = 0; no < NO; ++no) {
        *reinterpret_cast<float2*>(dst + 2 + no * 8 + 2 * c) = make_float2(acc[no][2], acc[no][3]);
      }
    }
  }
}

// ---- SM120 BF16 TensorCore Tree Verification Paged Attention (B <= 64, GQA=4/CTA, Split-K) -----------------------------
// Grid: (q_tiles * 4, Hkv, n_splits), Block: 128 (4 warps = 4 Q heads x 16 query nodes per tile).
__global__ void __launch_bounds__(128, 2)
attn_verify_tree_gqa4_tc_splitk_k(const bf16* __restrict__ q, bf16* __restrict__ out, float* __restrict__ split_buf,
                                  int H, KvLayout L, int type_layer, const AttnSeq* __restrict__ seqs,
                                  int B, const uint64_t* __restrict__ anc_mask, const int16_t* __restrict__ depth,
                                  float scale_log2e, int window, int n_splits,
                                  const bf16* __restrict__ gate, int ldg, __half* __restrict__ f16_out, int m_pad_f16) {
  constexpr int HD = 128;
  constexpr int GQA = 4;
  constexpr int MQ = 16;
  constexpr int KT = 32;
  constexpr int NT = 128;
  constexpr int NQ = KT / 8;
  constexpr int NO = HD / 8;
  constexpr int QS = HD + 8;
  constexpr int KS = HD + 8;
  constexpr int kVec = HD / 8;

  __shared__ __align__(128) bf16 sQ[GQA * MQ * QS];
  __shared__ __align__(128) bf16 sK[KT * KS];
  __shared__ __align__(128) bf16 sV[KT * KS];

  const int qt = blockIdx.x >> 2;
  const int grp = blockIdx.x & 3;
  const int kv_h = blockIdx.y;
  const int sp = blockIdx.z;
  const AttnSeq sq = seqs[0];
  const int q_base = qt * MQ;
  if (q_base >= B) return;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int gq = lane >> 2;
  const int c = lane & 3;
  const int rowA = q_base + gq;
  const int rowB = q_base + gq + 8;
  const int qh0 = kv_h * 16 + grp * GQA;
  const int qh = qh0 + warp;

  const size_t head_el = (size_t)L.head_elems();
  const size_t q_stride = (size_t)H * HD;
  const size_t kv_head_off = (size_t)kv_h * head_el;
  const size_t v_delta = (size_t)L.Hkv * head_el;

  const int pos0 = sq.q_pos0;
  const int j_min = (window > 0) ? max(0, pos0 - (window - 1)) : 0;
  const int j_max_excl = pos0 + B;
  const int n_tiles = (j_max_excl - j_min + KT - 1) / KT;
  const int tiles_per_sp = (n_tiles + n_splits - 1) / n_splits;
  const int t_start = sp * tiles_per_sp;
  const int t_end = min(n_tiles, t_start + tiles_per_sp);

  gl_pdl_wait();
  if (t_start >= t_end) {
    gl_pdl_trigger();
    if (qh < H && n_splits > 1) {
      constexpr size_t stride_sp = HD + 2;
      if (rowA < B) {
        float* dst = split_buf + (((size_t)rowA * H + qh) * n_splits + sp) * stride_sp;
        if (c == 0) { dst[0] = -INFINITY; dst[1] = 0.f; }
#pragma unroll
        for (int no = 0; no < NO; ++no) *reinterpret_cast<float2*>(dst + 2 + no * 8 + 2 * c) = make_float2(0.f, 0.f);
      }
      if (rowB < B) {
        float* dst = split_buf + (((size_t)rowB * H + qh) * n_splits + sp) * stride_sp;
        if (c == 0) { dst[0] = -INFINITY; dst[1] = 0.f; }
#pragma unroll
        for (int no = 0; no < NO; ++no) *reinterpret_cast<float2*>(dst + 2 + no * 8 + 2 * c) = make_float2(0.f, 0.f);
      }
    }
    return;
  }

  for (int x = tid; x < GQA * MQ * kVec; x += NT) {
    const int w = x >> 8;
    const int rr = (x >> 4) & 15;
    const int cv = x & 15;
    const int qi = q_base + rr;
    bf16* dst = sQ + (w * MQ + rr) * QS + cv * 8;
    if (qi < B && (qh0 + w) < H) {
      gl_cp_async16(dst, q + (size_t)qi * q_stride + (size_t)(qh0 + w) * HD + cv * 8);
    } else {
      *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
    }
  }
  gl_cp_async_commit();

  auto load_kv = [&](int t, bool is_v) {
    const int j0 = j_min + t * KT;
    bf16* dst_base = is_v ? sV : sK;
    for (int x = tid; x < KT * kVec; x += NT) {
      const int kk = x / kVec;
      const int cv = x % kVec;
      bf16* dst = dst_base + kk * KS + cv * 8;
      const int j = j0 + kk;
      if (j < j_max_excl) {
        const bf16* pg = sq.pages[j >> 6];
        const size_t base_off = L.k_off_elems(j & 63, type_layer) + (is_v ? v_delta : 0) + kv_head_off;
        if (L.fp8) gl_load_fp8_8(dst, pg + base_off, cv * 8);
        else gl_cp_async16(dst, pg + base_off + cv * 8);
      } else {
        *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    if (!L.fp8) gl_cp_async_commit();
  };

  if (t_start < t_end) load_kv(t_start, false);

  float mA = -INFINITY, mB = -INFINITY;
  float lA = 0.f, lB = 0.f;
  float acc[NO][4];
#pragma unroll
  for (int no = 0; no < NO; ++no) acc[no][0] = acc[no][1] = acc[no][2] = acc[no][3] = 0.f;

  const int q_ld_row = warp * MQ + (lane & 15);
  const int q_ld_col = (lane >> 4) * 8;
  const int k_ld_row = lane & 7;
  const int k_ld_col = ((lane >> 3) & 1) * 8;
  const int v_ld_row = lane & 15;
  const int v_ld_col = (lane >> 4) * 8;

  const int depA = (rowA < B) ? (int)depth[rowA] : 0;
  const int depB = (rowB < B) ? (int)depth[rowB] : 0;
  const uint64_t ancA = (rowA < B) ? anc_mask[rowA] : 0ULL;
  const uint64_t ancB = (rowB < B) ? anc_mask[rowB] : 0ULL;
  const int loA = (window > 0) ? (pos0 + depA - (window - 1)) : 0;
  const int loB = (window > 0) ? (pos0 + depB - (window - 1)) : 0;
  const int swa_safe_lo = (window > 0) ? (pos0 + B - 1 - (window - 1)) : 0;

  for (int t = t_start; t < t_end; ++t) {
    const int j0 = j_min + t * KT;
    gl_cp_async_wait<0>();
    __syncthreads();
    load_kv(t, true);

    float s[NQ][4];
#pragma unroll
    for (int nt = 0; nt < NQ; ++nt) s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;

#pragma unroll
    for (int d0 = 0; d0 < HD; d0 += 16) {
      uint32_t qa[4];
      gl_ldmatrix_x4(qa, sQ + q_ld_row * QS + d0 + q_ld_col);
#pragma unroll
      for (int nt = 0; nt < NQ; ++nt) {
        uint32_t kb[2];
        gl_ldmatrix_x2(kb, sK + (nt * 8 + k_ld_row) * KS + d0 + k_ld_col);
        gl_mma_bf16(s[nt], qa[0], qa[1], qa[2], qa[3], kb[0], kb[1]);
      }
    }

    const bool full_vis = (j0 >= swa_safe_lo) && (j0 + KT <= pos0);
    float xA = -INFINITY, xB = -INFINITY;
    if (full_vis) {
#pragma unroll
      for (int nt = 0; nt < NQ; ++nt) {
        s[nt][0] *= scale_log2e; s[nt][1] *= scale_log2e;
        s[nt][2] *= scale_log2e; s[nt][3] *= scale_log2e;
        xA = fmaxf(xA, fmaxf(s[nt][0], s[nt][1]));
        xB = fmaxf(xB, fmaxf(s[nt][2], s[nt][3]));
      }
    } else {
#pragma unroll
      for (int nt = 0; nt < NQ; ++nt) {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int j = j0 + nt * 8 + 2 * c + (e & 1);
          const int p_lo = (e < 2) ? loA : loB;
          const uint64_t p_anc = (e < 2) ? ancA : ancB;
          bool ok = false;
          if (j < pos0) {
            ok = (j >= p_lo);
          } else if (j < pos0 + B) {
            ok = ((p_anc >> (j - pos0)) & 1ULL) != 0ULL;
          }
          const float val = ok ? (s[nt][e] * scale_log2e) : -INFINITY;
          s[nt][e] = val;
          if (e < 2) xA = fmaxf(xA, val);
          else xB = fmaxf(xB, val);
        }
      }
    }
    xA = fmaxf(xA, __shfl_xor_sync(0xffffffffu, xA, 1));
    xA = fmaxf(xA, __shfl_xor_sync(0xffffffffu, xA, 2));
    xB = fmaxf(xB, __shfl_xor_sync(0xffffffffu, xB, 1));
    xB = fmaxf(xB, __shfl_xor_sync(0xffffffffu, xB, 2));

    if (xA > mA) {
      if (mA > -INFINITY) {
        const float scA = gl_exp2f(mA - xA);
        lA *= scA;
#pragma unroll
        for (int no = 0; no < NO; ++no) { acc[no][0] *= scA; acc[no][1] *= scA; }
      }
      mA = xA;
    }
    if (xB > mB) {
      if (mB > -INFINITY) {
        const float scB = gl_exp2f(mB - xB);
        lB *= scB;
#pragma unroll
        for (int no = 0; no < NO; ++no) { acc[no][2] *= scB; acc[no][3] *= scB; }
      }
      mB = xB;
    }

    uint32_t pA[2][4];
    float sumA = 0.f, sumB = 0.f;
    if (full_vis) {
#pragma unroll
      for (int nt = 0; nt < NQ; ++nt) {
        const float p0 = gl_exp2f(s[nt][0] - mA);
        const float p1 = gl_exp2f(s[nt][1] - mA);
        const float p2 = gl_exp2f(s[nt][2] - mB);
        const float p3 = gl_exp2f(s[nt][3] - mB);
        sumA += p0 + p1;
        sumB += p2 + p3;
        const int k_half = nt >> 1;
        if ((nt & 1) == 0) {
          pA[k_half][0] = gl_pack_bf16x2(p0, p1);
          pA[k_half][1] = gl_pack_bf16x2(p2, p3);
        } else {
          pA[k_half][2] = gl_pack_bf16x2(p0, p1);
          pA[k_half][3] = gl_pack_bf16x2(p2, p3);
        }
      }
    } else {
#pragma unroll
      for (int nt = 0; nt < NQ; ++nt) {
        const float p0 = (s[nt][0] == -INFINITY) ? 0.f : gl_exp2f(s[nt][0] - mA);
        const float p1 = (s[nt][1] == -INFINITY) ? 0.f : gl_exp2f(s[nt][1] - mA);
        const float p2 = (s[nt][2] == -INFINITY) ? 0.f : gl_exp2f(s[nt][2] - mB);
        const float p3 = (s[nt][3] == -INFINITY) ? 0.f : gl_exp2f(s[nt][3] - mB);
        sumA += p0 + p1;
        sumB += p2 + p3;
        const int k_half = nt >> 1;
        if ((nt & 1) == 0) {
          pA[k_half][0] = gl_pack_bf16x2(p0, p1);
          pA[k_half][1] = gl_pack_bf16x2(p2, p3);
        } else {
          pA[k_half][2] = gl_pack_bf16x2(p0, p1);
          pA[k_half][3] = gl_pack_bf16x2(p2, p3);
        }
      }
    }
    sumA += __shfl_xor_sync(0xffffffffu, sumA, 1);
    sumA += __shfl_xor_sync(0xffffffffu, sumA, 2);
    sumB += __shfl_xor_sync(0xffffffffu, sumB, 1);
    sumB += __shfl_xor_sync(0xffffffffu, sumB, 2);
    lA += sumA;
    lB += sumB;

    gl_cp_async_wait<0>();
    __syncthreads();
    if (t + 1 < t_end) load_kv(t + 1, false);

#pragma unroll
    for (int kh = 0; kh < 2; ++kh) {
      const int k_base = kh * 16;
#pragma unroll
      for (int np = 0; np < NO; np += 2) {
        uint32_t vb[4];
        gl_ldmatrix_x4_trans(vb, sV + (k_base + v_ld_row) * KS + np * 8 + v_ld_col);
        gl_mma_bf16(acc[np], pA[kh][0], pA[kh][1], pA[kh][2], pA[kh][3], vb[0], vb[1]);
        gl_mma_bf16(acc[np + 1], pA[kh][0], pA[kh][1], pA[kh][2], pA[kh][3], vb[2], vb[3]);
      }
    }
  }

  gl_pdl_trigger();
  if (qh >= H) return;
  if (n_splits == 1) {
    const float invA = (lA > 0.f) ? (1.f / lA) : 0.f;
    const float invB = (lB > 0.f) ? (1.f / lB) : 0.f;
    if (rowA < B) {
      bf16* oa = out ? (out + (size_t)rowA * q_stride + (size_t)qh * HD) : nullptr;
      __half* fa = f16_out ? (f16_out + (size_t)rowA * q_stride + (size_t)qh * HD) : nullptr;
      const bf16* ga = gate ? (gate + (size_t)rowA * ldg + (size_t)qh * HD) : nullptr;
#pragma unroll
      for (int no = 0; no < NO; ++no) {
        gl_store_attn_pair(oa, fa, ga, no * 8 + 2 * c, acc[no][0] * invA, acc[no][1] * invA);
      }
    } else if (f16_out && rowA < m_pad_f16) {
      __half* fa = f16_out + (size_t)rowA * q_stride + (size_t)qh * HD;
      const __half2 z2 = __floats2half2_rn(0.f, 0.f);
#pragma unroll
      for (int no = 0; no < NO; ++no) *reinterpret_cast<__half2*>(fa + no * 8 + 2 * c) = z2;
    }
    if (rowB < B) {
      bf16* ob = out ? (out + (size_t)rowB * q_stride + (size_t)qh * HD) : nullptr;
      __half* fb = f16_out ? (f16_out + (size_t)rowB * q_stride + (size_t)qh * HD) : nullptr;
      const bf16* gb = gate ? (gate + (size_t)rowB * ldg + (size_t)qh * HD) : nullptr;
#pragma unroll
      for (int no = 0; no < NO; ++no) {
        gl_store_attn_pair(ob, fb, gb, no * 8 + 2 * c, acc[no][2] * invB, acc[no][3] * invB);
      }
    } else if (f16_out && rowB < m_pad_f16) {
      __half* fb = f16_out + (size_t)rowB * q_stride + (size_t)qh * HD;
      const __half2 z2 = __floats2half2_rn(0.f, 0.f);
#pragma unroll
      for (int no = 0; no < NO; ++no) *reinterpret_cast<__half2*>(fb + no * 8 + 2 * c) = z2;
    }
  } else {
    constexpr float kLn2 = 0.6931471805599453f;
    constexpr size_t stride_sp = HD + 2;
    if (rowA < B) {
      float* dst = split_buf + (((size_t)rowA * H + qh) * n_splits + sp) * stride_sp;
      if (c == 0) {
        dst[0] = (mA == -INFINITY) ? -INFINITY : (mA * kLn2);
        dst[1] = lA;
      }
#pragma unroll
      for (int no = 0; no < NO; ++no) {
        *reinterpret_cast<float2*>(dst + 2 + no * 8 + 2 * c) = make_float2(acc[no][0], acc[no][1]);
      }
    }
    if (rowB < B) {
      float* dst = split_buf + (((size_t)rowB * H + qh) * n_splits + sp) * stride_sp;
      if (c == 0) {
        dst[0] = (mB == -INFINITY) ? -INFINITY : (mB * kLn2);
        dst[1] = lB;
      }
#pragma unroll
      for (int no = 0; no < NO; ++no) {
        *reinterpret_cast<float2*>(dst + 2 + no * 8 + 2 * c) = make_float2(acc[no][2], acc[no][3]);
      }
    }
  }
}

// ---- SM120 BF16 TensorCore Tree Verification Paged Attention (B <= 64, GQA=16/CTA, Split-K, long context >32K) --------
// Grid: (q_tiles, Hkv, n_splits), Block: 512 (16 warps = all 16 Q heads sharing 1 KV head per CTA), 96 KiB double-buffered smem.
// Eliminates 4x redundant HBM KV reads vs GQA=4 on long global contexts (>32K tokens).
template <bool KV_FP8 = false>
__global__ void __launch_bounds__(512, 1)
attn_verify_tree_tc_splitk_k(const bf16* __restrict__ q, bf16* __restrict__ out, float* __restrict__ split_buf,
                             int H, KvLayout L, int type_layer, const AttnSeq* __restrict__ seqs,
                             int B, const uint64_t* __restrict__ anc_mask, const int16_t* __restrict__ depth,
                             float scale_log2e, int window, int n_splits) {
  constexpr int HD = 128;
  constexpr int GQA = 16;
  constexpr int MQ = 16;
  constexpr int KT = 32;
  constexpr int NQ = KT / 8;    // 4
  constexpr int NO = HD / 8;    // 16
  constexpr int kVec = HD / 8;  // 16
  constexpr int kStageElems = KT * HD;  // 8 KiB
  constexpr size_t kHeadEl = KV_FP8 ? 72 : 128;

  extern __shared__ __align__(128) bf16 smem[];
  bf16* sQ = smem;                               // 64 KiB
  bf16* sK_base = sQ + GQA * MQ * HD;            // 16 KiB (2 stages)
  bf16* sV_base = sK_base + 2 * kStageElems;     // 16 KiB (2 stages) -> 96 KiB total

  const int qt = blockIdx.x;
  const int kv_h = blockIdx.y;
  const int sp = blockIdx.z;
  const AttnSeq sq = seqs[0];
  const int q_base = qt * MQ;
  if (q_base >= B) return;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int gq = lane >> 2;
  const int c = lane & 3;
  const int rowA = q_base + gq;
  const int rowB = q_base + gq + 8;
  const int qh = kv_h * GQA + warp;

  const size_t q_stride = (size_t)H * HD;
  const size_t kv_head_off = (size_t)kv_h * kHeadEl;
  const size_t v_delta = (size_t)L.Hkv * kHeadEl;

  const int pos0 = sq.q_pos0;
  const int j_min = (window > 0) ? max(0, pos0 - (window - 1)) : 0;
  const int j_max_excl = pos0 + B;
  const int n_tiles = (j_max_excl - j_min + KT - 1) / KT;
  const int tiles_per_sp = (n_tiles + n_splits - 1) / n_splits;
  const int t_start = sp * tiles_per_sp;
  const int t_end = min(n_tiles, t_start + tiles_per_sp);
  gl_pdl_wait();
  if (t_start >= t_end) {
    gl_pdl_trigger();
    if (qh < H && n_splits > 1) {
      constexpr size_t stride_sp = HD + 2;
      if (rowA < B) {
        float* dst = split_buf + (((size_t)rowA * H + qh) * n_splits + sp) * stride_sp;
        if (c == 0) { dst[0] = -INFINITY; dst[1] = 0.f; }
#pragma unroll
        for (int no = 0; no < NO; ++no) *reinterpret_cast<float2*>(dst + 2 + no * 8 + 2 * c) = make_float2(0.f, 0.f);
      }
      if (rowB < B) {
        float* dst = split_buf + (((size_t)rowB * H + qh) * n_splits + sp) * stride_sp;
        if (c == 0) { dst[0] = -INFINITY; dst[1] = 0.f; }
#pragma unroll
        for (int no = 0; no < NO; ++no) *reinterpret_cast<float2*>(dst + 2 + no * 8 + 2 * c) = make_float2(0.f, 0.f);
      }
    }
    return;
  }

  for (int x = tid; x < GQA * MQ * kVec; x += 512) {
    const int w = x >> 8;
    const int rr = (x >> 4) & 15;
    const int cv = x & 15;
    const int qi = q_base + rr;
    bf16* dst = sQ + gl_swz128(w * MQ + rr, cv * 8);
    if (qi < B && (kv_h * GQA + w) < H) {
      gl_cp_async16(dst, q + (size_t)qi * q_stride + (size_t)(kv_h * GQA + w) * HD + cv * 8);
    } else {
      *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
    }
  }
  gl_cp_async_commit();

  const int kk = tid >> 4;
  const size_t k_extra = kv_head_off + (KV_FP8 ? 0 : ((size_t)(tid & 15) << 3));
  const size_t v_extra = v_delta + k_extra;
  const int swz_kv = gl_swz128(kk, (tid & 15) << 3);
  const int n_lay = L.n_layers;
  const size_t slot_el = (size_t)(2 * L.Hkv) * kHeadEl;

  auto load_kv_pair = [&](int t, int stage) {
    const int j0 = j_min + t * KT;
    bf16* dst_k = sK_base + stage * kStageElems + swz_kv;
    bf16* dst_v = sV_base + stage * kStageElems + swz_kv;
    const int j = j0 + kk;
    if (j < j_max_excl) {
      const bf16* pg = sq.pages[j >> 6];
      const size_t off = (size_t)(((j & 63) * n_lay) + type_layer) * slot_el;
      if constexpr (KV_FP8) {
        const int c8 = (tid & 15) << 3;
        gl_load_fp8_8(dst_k, pg + off + k_extra, c8);
        gl_load_fp8_8(dst_v, pg + off + v_extra, c8);
      } else {
        gl_cp_async16(dst_k, pg + off + k_extra);
        gl_cp_async16(dst_v, pg + off + v_extra);
      }
    } else {
      *reinterpret_cast<uint4*>(dst_k) = make_uint4(0u, 0u, 0u, 0u);
      *reinterpret_cast<uint4*>(dst_v) = make_uint4(0u, 0u, 0u, 0u);
    }
    if constexpr (!KV_FP8) gl_cp_async_commit();
  };

  load_kv_pair(t_start, 0);
  if (t_start + 1 < t_end) {
    load_kv_pair(t_start + 1, 1);
    if constexpr (!KV_FP8) gl_cp_async_wait<1>();
    else gl_cp_async_wait<0>();
  } else {
    gl_cp_async_wait<0>();
  }
  __syncthreads();

  float mA = -INFINITY, mB = -INFINITY;
  float lA = 0.f, lB = 0.f;
  float acc[NO][4];
#pragma unroll
  for (int no = 0; no < NO; ++no) acc[no][0] = acc[no][1] = acc[no][2] = acc[no][3] = 0.f;

  const int q_ld_row = warp * MQ + (lane & 15);
  const int q_ld_col = (lane >> 4) * 8;
  const int k_ld_row = lane & 7;
  const int k_ld_col = ((lane >> 3) & 1) * 8;
  const int v_ld_row = lane & 15;
  const int v_ld_col = (lane >> 4) * 8;

  const int depA = (rowA < B) ? (int)depth[rowA] : 0;
  const int depB = (rowB < B) ? (int)depth[rowB] : 0;
  const uint64_t ancA = (rowA < B) ? anc_mask[rowA] : 0ULL;
  const uint64_t ancB = (rowB < B) ? anc_mask[rowB] : 0ULL;
  const int loA = (window > 0) ? (pos0 + depA - (window - 1)) : 0;
  const int loB = (window > 0) ? (pos0 + depB - (window - 1)) : 0;
  const int swa_safe_lo = (window > 0) ? (pos0 + B - 1 - (window - 1)) : 0;

  for (int t = t_start; t < t_end; ++t) {
    const int cur = (t - t_start) & 1;
    const bf16* sK = sK_base + cur * kStageElems;
    const bf16* sV = sV_base + cur * kStageElems;
    const int j0 = j_min + t * KT;

    float s[NQ][4];
#pragma unroll
    for (int nt = 0; nt < NQ; ++nt) s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;

#pragma unroll
    for (int d0 = 0; d0 < HD; d0 += 16) {
      uint32_t qa[4];
      gl_ldmatrix_x4(qa, sQ + gl_swz128(q_ld_row, d0 + q_ld_col));
#pragma unroll
      for (int nt = 0; nt < NQ; ++nt) {
        uint32_t kb[2];
        gl_ldmatrix_x2(kb, sK + gl_swz128(nt * 8 + k_ld_row, d0 + k_ld_col));
        gl_mma_bf16(s[nt], qa[0], qa[1], qa[2], qa[3], kb[0], kb[1]);
      }
    }

    const bool full_vis = (j0 >= swa_safe_lo) && (j0 + KT <= pos0);
    float xA = -INFINITY, xB = -INFINITY;
    if (full_vis) {
#pragma unroll
      for (int nt = 0; nt < NQ; ++nt) {
        s[nt][0] *= scale_log2e; s[nt][1] *= scale_log2e;
        s[nt][2] *= scale_log2e; s[nt][3] *= scale_log2e;
        xA = fmaxf(xA, fmaxf(s[nt][0], s[nt][1]));
        xB = fmaxf(xB, fmaxf(s[nt][2], s[nt][3]));
      }
    } else {
#pragma unroll
      for (int nt = 0; nt < NQ; ++nt) {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int j = j0 + nt * 8 + 2 * c + (e & 1);
          const int p_lo = (e < 2) ? loA : loB;
          const uint64_t p_anc = (e < 2) ? ancA : ancB;
          bool ok = false;
          if (j < pos0) ok = (j >= p_lo);
          else if (j < pos0 + B) ok = ((p_anc >> (j - pos0)) & 1ULL) != 0ULL;
          const float val = ok ? (s[nt][e] * scale_log2e) : -INFINITY;
          s[nt][e] = val;
          if (e < 2) xA = fmaxf(xA, val);
          else xB = fmaxf(xB, val);
        }
      }
    }
    xA = fmaxf(xA, __shfl_xor_sync(0xffffffffu, xA, 1));
    xA = fmaxf(xA, __shfl_xor_sync(0xffffffffu, xA, 2));
    xB = fmaxf(xB, __shfl_xor_sync(0xffffffffu, xB, 1));
    xB = fmaxf(xB, __shfl_xor_sync(0xffffffffu, xB, 2));

    if (xA > mA) {
      if (t > t_start && mA != -INFINITY) {
        const float scA = gl_exp2f(mA - xA);
        lA *= scA;
#pragma unroll
        for (int no = 0; no < NO; ++no) { acc[no][0] *= scA; acc[no][1] *= scA; }
      }
      mA = xA;
    }
    if (xB > mB) {
      if (t > t_start && mB != -INFINITY) {
        const float scB = gl_exp2f(mB - xB);
        lB *= scB;
#pragma unroll
        for (int no = 0; no < NO; ++no) { acc[no][2] *= scB; acc[no][3] *= scB; }
      }
      mB = xB;
    }

    uint32_t pA[2][4];
    float sumA = 0.f, sumB = 0.f;
    if (full_vis) {
#pragma unroll
      for (int nt = 0; nt < NQ; ++nt) {
        const float p0 = gl_exp2f(s[nt][0] - mA);
        const float p1 = gl_exp2f(s[nt][1] - mA);
        const float p2 = gl_exp2f(s[nt][2] - mB);
        const float p3 = gl_exp2f(s[nt][3] - mB);
        sumA += p0 + p1;
        sumB += p2 + p3;
        const int k_half = nt >> 1;
        if ((nt & 1) == 0) {
          pA[k_half][0] = gl_pack_bf16x2(p0, p1);
          pA[k_half][1] = gl_pack_bf16x2(p2, p3);
        } else {
          pA[k_half][2] = gl_pack_bf16x2(p0, p1);
          pA[k_half][3] = gl_pack_bf16x2(p2, p3);
        }
      }
    } else {
#pragma unroll
      for (int nt = 0; nt < NQ; ++nt) {
        const float p0 = (s[nt][0] == -INFINITY) ? 0.f : gl_exp2f(s[nt][0] - mA);
        const float p1 = (s[nt][1] == -INFINITY) ? 0.f : gl_exp2f(s[nt][1] - mA);
        const float p2 = (s[nt][2] == -INFINITY) ? 0.f : gl_exp2f(s[nt][2] - mB);
        const float p3 = (s[nt][3] == -INFINITY) ? 0.f : gl_exp2f(s[nt][3] - mB);
        sumA += p0 + p1;
        sumB += p2 + p3;
        const int k_half = nt >> 1;
        if ((nt & 1) == 0) {
          pA[k_half][0] = gl_pack_bf16x2(p0, p1);
          pA[k_half][1] = gl_pack_bf16x2(p2, p3);
        } else {
          pA[k_half][2] = gl_pack_bf16x2(p0, p1);
          pA[k_half][3] = gl_pack_bf16x2(p2, p3);
        }
      }
    }
    sumA += __shfl_xor_sync(0xffffffffu, sumA, 1);
    sumA += __shfl_xor_sync(0xffffffffu, sumA, 2);
    sumB += __shfl_xor_sync(0xffffffffu, sumB, 1);
    sumB += __shfl_xor_sync(0xffffffffu, sumB, 2);
    lA += sumA;
    lB += sumB;

#pragma unroll
    for (int kh = 0; kh < 2; ++kh) {
      const int k_base = kh * 16;
#pragma unroll
      for (int np = 0; np < NO; np += 2) {
        uint32_t vb[4];
        gl_ldmatrix_x4_trans(vb, sV + gl_swz128(k_base + v_ld_row, np * 8 + v_ld_col));
        gl_mma_bf16(acc[np], pA[kh][0], pA[kh][1], pA[kh][2], pA[kh][3], vb[0], vb[1]);
        gl_mma_bf16(acc[np + 1], pA[kh][0], pA[kh][1], pA[kh][2], pA[kh][3], vb[2], vb[3]);
      }
    }

    if (t + 1 < t_end) {
      if constexpr (!KV_FP8) gl_cp_async_wait<0>();
      __syncthreads();
      if (t + 2 < t_end) load_kv_pair(t + 2, cur);
    }
  }

  gl_pdl_trigger();
  if (qh >= H) return;
  if (n_splits == 1) {
    const float invA = (lA > 0.f) ? (1.f / lA) : 0.f;
    const float invB = (lB > 0.f) ? (1.f / lB) : 0.f;
    bf16* O_base = out + (size_t)qh * HD;
    if (rowA < B) {
      bf16* oa = O_base + (size_t)rowA * q_stride;
#pragma unroll
      for (int no = 0; no < NO; ++no) {
        gl_store_attn_pair(oa, nullptr, nullptr, no * 8 + 2 * c, acc[no][0] * invA, acc[no][1] * invA);
      }
    }
    if (rowB < B) {
      bf16* ob = O_base + (size_t)rowB * q_stride;
#pragma unroll
      for (int no = 0; no < NO; ++no) {
        gl_store_attn_pair(ob, nullptr, nullptr, no * 8 + 2 * c, acc[no][2] * invB, acc[no][3] * invB);
      }
    }
  } else {
    constexpr float kLn2 = 0.6931471805599453f;
    constexpr size_t stride_sp = HD + 2;
    if (rowA < B) {
      float* dst = split_buf + (((size_t)rowA * H + qh) * n_splits + sp) * stride_sp;
      if (c == 0) {
        dst[0] = (mA == -INFINITY) ? -INFINITY : (mA * kLn2);
        dst[1] = lA;
      }
#pragma unroll
      for (int no = 0; no < NO; ++no) {
        *reinterpret_cast<float2*>(dst + 2 + no * 8 + 2 * c) = make_float2(acc[no][0], acc[no][1]);
      }
    }
    if (rowB < B) {
      float* dst = split_buf + (((size_t)rowB * H + qh) * n_splits + sp) * stride_sp;
      if (c == 0) {
        dst[0] = (mB == -INFINITY) ? -INFINITY : (mB * kLn2);
        dst[1] = lB;
      }
#pragma unroll
      for (int no = 0; no < NO; ++no) {
        *reinterpret_cast<float2*>(dst + 2 + no * 8 + 2 * c) = make_float2(acc[no][2], acc[no][3]);
      }
    }
  }
}

// Single-launch in-place sequential KV compaction across BOTH sliding (39L) and global (13L) KvLayouts (52 CTAs total).
__global__ void compact_tree_kv_both_k(const bf16* const* __restrict__ pages_s, KvLayout Ls,
                                       const bf16* const* __restrict__ pages_f, KvLayout Lf,
                                       int pos0, const int16_t* __restrict__ acc_nodes, int n_keep) {
  const int blk = blockIdx.x;
  const bool is_s = (blk < Ls.n_layers);
  const KvLayout L = is_s ? Ls : Lf;
  const int tl = is_s ? blk : (blk - Ls.n_layers);
  const bf16* const* pages = is_s ? pages_s : pages_f;
  const int tid = threadIdx.x;
  const int vecs = (2 * L.Hkv * L.head_elems()) >> 3;
  if (tl >= L.n_layers || tid >= vecs) return;
  for (int j = 1; j < n_keep; ++j) {
    const int src_node = (int)acc_nodes[j];
    if (src_node != j) {
      const int sp = pos0 + src_node;
      const int dp = pos0 + j;
      const bf16* src_pg = pages[sp >> 6];
      bf16* dst_pg = const_cast<bf16*>(pages[dp >> 6]);
      const uint4 v = *reinterpret_cast<const uint4*>(src_pg + L.k_off_elems(sp & 63, tl) + tid * 8);
      *reinterpret_cast<uint4*>(dst_pg + L.k_off_elems(dp & 63, tl) + tid * 8) = v;
    }
    __syncthreads();
  }
}

// In-place sequential KV compaction across all layers of one KvLayout (1 CTA per layer, 64 threads BF16 / 36 threads FP8).
__global__ void compact_tree_kv_k(const bf16* const* __restrict__ pages, KvLayout L, int pos0,
                                  const int16_t* __restrict__ acc_nodes, int n_keep) {
  const int tl = blockIdx.x;
  const int tid = threadIdx.x;
  const int vecs = (2 * L.Hkv * L.head_elems()) >> 3;
  if (tl >= L.n_layers || tid >= vecs) return;
  for (int j = 1; j < n_keep; ++j) {
    const int src_node = (int)acc_nodes[j];
    if (src_node != j) {
      const int sp = pos0 + src_node;
      const int dp = pos0 + j;
      const bf16* src_pg = pages[sp >> 6];
      bf16* dst_pg = const_cast<bf16*>(pages[dp >> 6]);
      const uint4 v = *reinterpret_cast<const uint4*>(src_pg + L.k_off_elems(sp & 63, tl) + tid * 8);
      *reinterpret_cast<uint4*>(dst_pg + L.k_off_elems(dp & 63, tl) + tid * 8) = v;
    }
    __syncthreads();
  }
}

}  // namespace

void qk_norm_rope_kv_write(const bf16* q_in, int ldq_in, bf16* q_out,
                           const bf16* k_in, int ldk_in, const bf16* v_in, int ldv_in,
                           int rows, int H, int Hkv, int D,
                           float eps, bool use_rope, const float* inv_freq,
                           const int32_t* seq_of, const int32_t* pos, const AttnSeq* seqs,
                           const KvLayout& L, int type_layer, cudaStream_t st,
                           const int32_t* kv_pos) {
  if (rows <= 0) return;
  HIVE_CHECK(D == 128, "glimmer qk_norm_rope_kv_write expects D=128");
  gl_launch_pdl(qk_norm_rope_kv_write_k, dim3(rows, (H + Hkv + 3) / 4), dim3(128), 0, st,
                q_in, ldq_in, q_out, k_in, ldk_in, v_in, ldv_in, H, Hkv, eps, use_rope, inv_freq,
                seq_of, pos, kv_pos, seqs, L, type_layer);
}

size_t attn_split_bytes(int max_rows, int H, int D, int max_splits) {
  return (size_t)max_rows * H * max_splits * (D + 2) * sizeof(float);
}

namespace {

int glimmer_device_sm_count() {
  static int sms = [] {
    int dev = 0, n = 188;
    if (cudaGetDevice(&dev) == cudaSuccess) {
      cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev);
    }
    return std::max(1, n);
  }();
  return sms;
}

// Align 1-CTA/SM (96 KiB dynamic SMEM) GQA=16 Split-K launch count to exact full GPU wave multiples
// so 32K..64K global-attention verification does not pay a partial 1.36-wave tail (e.g. 256 CTAs on 188 SMs).
int align_gqa16_tc_splits(int max_k_len, int base_ctas) {
  const int sms = glimmer_device_sm_count();
  const int bc = std::max(1, base_ctas);
  const int w1 = std::min(94, std::max(33, sms / bc));
  const int w2 = std::min(94, std::max(w1, (2 * sms) / bc));
  // At bc <= 2 (B <= 16), w1 == w2 == 94 (188 CTAs = 1 exact SM120 wave).
  // At bc == 4 (B == 32 or S == 2), 2 waves (sp = 94 -> 376 CTAs) beats 1 wave (sp = 47) by 28% at >= 48K (76.4 vs 106.5 us @ 64K).
  return (bc <= 2 || max_k_len > 49152) ? w2 : w1;
}

}  // namespace

int attn_wave_chunk_tokens(int max_chunk) {
  const int sms = glimmer_device_sm_count();
  // 16 query tokens/tile * 2 KV heads/tile => (sms * 16) tokens launches 2 * sms CTAs = 2.000 exact SM waves.
  // Round sms down to multiple of 4 so chunk size is also an exact multiple of kPage=64 (188 * 16 = 3,008 = 47 * 64).
  const int wc = (sms & ~3) * 16;
  return (wc >= 1024 && wc <= max_chunk) ? wc : max_chunk;
}

int attn_choose_splits(int max_q_per_seq, int max_k_len, int window, bool has_split_buf,
                       int n_seqs, int total_rows, int split_cap_entries) {
  if (!has_split_buf) return 1;
  const int eff_k = (window > 0) ? std::min(max_k_len, window) : max_k_len;
  const int cap_sp = (split_cap_entries > 0 && total_rows > 0)
                         ? std::max(1, std::min(94, split_cap_entries / total_rows))
                         : 94;
  if (max_q_per_seq > 16) {
    if (split_cap_entries <= 0 || total_rows <= 0 || eff_k < 2048) return 1;
    const int sms = glimmer_device_sm_count();
    const int max_mt = (max_q_per_seq + 15) / 16;
    const int base_ctas = std::max(1, n_seqs) * max_mt * 2;  // Hkv=2
    const int max_sp_work = std::max(1, eff_k / 1024);
    const int search_cap = (base_ctas >= sms) ? 16 : ((base_ctas >= 32) ? 32 : 94);
    const int hi_sp = std::min({cap_sp, max_sp_work, search_cap, 94});
    if (hi_sp <= 1) return 1;

    const float denom_k = (float)std::max(2048, eff_k);
    const float launch_pen = 96.0f / denom_k;
    const float per_sp_pen = (0.25f * (float)total_rows + 16.0f) / denom_k;

    if (base_ctas >= sms) {
      // Eliminate partial-wave straggler cliff on incremental long-context prefills (e.g. M=1,505..2,900 -> 192..364 CTAs on 188 SMs).
      if (eff_k < 8192) return 1;
      const int waves1 = (base_ctas + sms - 1) / sms;
      const float ideal_waves = (float)base_ctas / (float)sms;
      const float slack_gate = (eff_k >= 32768) ? 1.02f : 1.08f;
      if ((float)waves1 <= ideal_waves * slack_gate) return 1;
      int best_sp = 1;
      float best_cost = (float)waves1;
      for (int s_try = 2; s_try <= hi_sp; ++s_try) {
        const int waves = (base_ctas * s_try + sms - 1) / sms;
        const float cost = ((float)waves / (float)s_try) + launch_pen + per_sp_pen * (float)(s_try - 1);
        if (cost < best_cost) {
          best_cost = cost;
          best_sp = s_try;
        }
      }
      const float win_gate = (eff_k >= 32768) ? 0.98f : 0.93f;
      return (best_cost < (float)waves1 * win_gate) ? best_sp : 1;
    }

    const int target_ctas = (eff_k >= 16384) ? (2 * sms) : sms;
    const int max_target_sp = std::min(hi_sp, std::max(1, (target_ctas + base_ctas - 1) / base_ctas + 3));
    int best_sp = 1;
    float best_cost = 1.0f;
    for (int s_try = 2; s_try <= max_target_sp; ++s_try) {
      const int waves = (base_ctas * s_try + sms - 1) / sms;
      const float cost = ((float)waves / (float)s_try) + launch_pen + per_sp_pen * (float)(s_try - 1);
      if (cost < best_cost) {
        best_cost = cost;
        best_sp = s_try;
      }
    }
    return best_sp;
  }
  int sp = 1;
  if (max_q_per_seq == 1) {
    if (eff_k <= 256) sp = (n_seqs <= 2 && eff_k > 64) ? 2 : 1;
    else if (eff_k <= 512) sp = (n_seqs <= 2) ? 4 : 1;
    else if (eff_k <= 1024) sp = (n_seqs == 1) ? 8 : ((n_seqs <= 8) ? 4 : 1);
    else if (window > 0) sp = (n_seqs == 1) ? ((eff_k >= 1792) ? 23 : 16) : ((n_seqs == 2) ? 8 : ((n_seqs <= 8) ? 4 : 1));
    else if (eff_k < 1792) sp = (n_seqs == 1) ? 16 : ((n_seqs == 2) ? 8 : ((n_seqs <= 8) ? 4 : 1));
    else if (eff_k <= 8192) sp = (n_seqs == 1) ? 23 : ((n_seqs <= 8) ? 16 : 8);
    else if (eff_k <= 32768) sp = (n_seqs == 1) ? 32 : ((n_seqs <= 8) ? 32 : 16);
    else sp = align_gqa16_tc_splits(eff_k, std::max(1, n_seqs) * 2);
  } else {
    // SM120-tuned Split-K for GQA4 (sp <= 32) and GQA16 (sp > 32) verify/tree kernels:
    //   n_seqs == 1: sp=23 saturates 188 SMs on SWA-2048 (13.25 us vs 16.68 us @ sp=8 -> -134 us/step across 39L)
    //                and 2K..8K global; sp=32 cuts 8K..32K global by 24% (33.51 us vs 43.91 us @ 16K -> -135 us/step).
    if (eff_k <= 256) sp = 1;
    else if (eff_k <= 512) sp = (n_seqs == 1) ? 4 : ((n_seqs == 2) ? 2 : 1);
    else if (eff_k <= 1024) sp = (n_seqs == 1) ? 8 : ((n_seqs <= 8) ? 4 : 1);
    else if (window > 0) {
      if (n_seqs == 1) sp = (eff_k >= 1792) ? 23 : 16;
      else if (n_seqs == 2) sp = (eff_k >= 1792) ? 12 : 8;
      else if (n_seqs <= 4) sp = 6;
      else if (n_seqs <= 8) sp = 4;
      else sp = 1;
    } else if (eff_k < 1792) {
      if (n_seqs == 1) sp = 16;
      else if (n_seqs == 2) sp = 8;
      else if (n_seqs <= 4) sp = 6;
      else if (n_seqs <= 8) sp = 4;
      else sp = 1;
    } else if (eff_k <= 8192) {
      if (n_seqs == 1) sp = 23;
      else if (n_seqs <= 4) sp = 16;
      else if (n_seqs <= 8) sp = 8;
      else sp = 4;
    } else if (eff_k <= 32768) {
      if (n_seqs <= 4) sp = 32;
      else if (n_seqs <= 8) sp = 16;
      else sp = 8;
    } else {
      const int base_ctas = std::max(1, n_seqs) * 2;
      sp = align_gqa16_tc_splits(eff_k, base_ctas);
    }
  }
  return std::max(1, std::min(sp, cap_sp));
}

void attn_paged_bf16(const bf16* q, bf16* out, int rows, int H, const KvLayout& L, int type_layer,
                     const AttnSeq* seqs, int n_seqs, int max_q_per_seq, int max_k_len,
                     float scale, int window, float* split_buf, cudaStream_t st, int force_splits,
                     int split_cap_entries, const bf16* gate, int ldg,
                     void* f16_out, int m_pad_f16, bool* gate_fused_out) {
  if (gate_fused_out) *gate_fused_out = false;
  if (rows <= 0 || n_seqs <= 0) return;
  HIVE_CHECK(L.D == 128 && H == L.Hkv * 16, "glimmer attn_paged_bf16 expects D=128, GQA=16");
  static bool smem_configured = false;
  if (!smem_configured) {
    CUDA_CHECK(cudaFuncSetAttribute(attn_prefill_tc_k<false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, 98304));
    CUDA_CHECK(cudaFuncSetAttribute(attn_prefill_tc_k<true, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, 98304));
    CUDA_CHECK(cudaFuncSetAttribute(attn_prefill_tc_k<false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, 98304));
    CUDA_CHECK(cudaFuncSetAttribute(attn_prefill_tc_k<true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, 98304));
    CUDA_CHECK(cudaFuncSetAttribute(attn_verify_tc_splitk_k<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, 98304));
    CUDA_CHECK(cudaFuncSetAttribute(attn_verify_tc_splitk_k<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, 98304));
    CUDA_CHECK(cudaFuncSetAttribute(attn_verify_tree_tc_splitk_k<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, 98304));
    CUDA_CHECK(cudaFuncSetAttribute(attn_verify_tree_tc_splitk_k<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, 98304));
    smem_configured = true;
  }
  const float scale_log2e = scale * 1.4426950408889634f;
  const bf16* const null_gate = nullptr;
  __half* const null_f16 = nullptr;
  bf16* const null_bf16 = nullptr;
  float* const null_f32 = nullptr;
  auto launch_reduce = [&](int n_sp) {
    if (gate != nullptr) {
      const int r_pad = (f16_out && m_pad_f16 > rows) ? m_pad_f16 : rows;
      gl_launch_pdl(attn_decode_reduce_gate_f16_k, dim3(r_pad, H), dim3(128), 0, st,
                    split_buf, f16_out ? null_bf16 : out, gate, ldg, static_cast<__half*>(f16_out),
                    rows, r_pad, H, n_sp);
      if (gate_fused_out) *gate_fused_out = true;
    } else {
      gl_launch_pdl(attn_decode_reduce_k, dim3(rows, H), dim3(128), 0, st,
                    split_buf, out, rows, H, n_sp);
    }
  };
  if (max_q_per_seq == 1) {
    const int n_splits = (force_splits > 0) ? force_splits : attn_choose_splits(1, max_k_len, window, split_buf != nullptr, n_seqs);
    const bool fuse_sp1 = (n_splits == 1 && gate != nullptr && (f16_out == nullptr || m_pad_f16 <= rows));
    gl_launch_pdl(attn_decode_gqa16_splitk_k, dim3(n_seqs, L.Hkv, n_splits), dim3(512), 0, st,
                  q, (fuse_sp1 && f16_out != nullptr) ? null_bf16 : out, split_buf, H, L, type_layer, seqs,
                  n_seqs, 1, scale_log2e, window, n_splits,
                  fuse_sp1 ? gate : null_gate, fuse_sp1 ? ldg : 0,
                  fuse_sp1 ? static_cast<__half*>(f16_out) : null_f16);
    if (fuse_sp1 && gate_fused_out) *gate_fused_out = true;
    if (n_splits > 1) launch_reduce(n_splits);
  } else if (max_q_per_seq <= 16) {
    const int n_splits = (force_splits > 0) ? force_splits : attn_choose_splits(max_q_per_seq, max_k_len, window, split_buf != nullptr, n_seqs);
    int n_splits_used = n_splits;
    if (n_splits > 32) {
      const int sp_aligned = (force_splits > 0) ? n_splits : align_gqa16_tc_splits(max_k_len, n_seqs * L.Hkv);
      if (L.fp8) {
        gl_launch_pdl(attn_verify_tc_splitk_k<true>, dim3(n_seqs, L.Hkv, sp_aligned), dim3(512), 98304, st,
                      q, out, split_buf, H, L, type_layer, seqs, n_seqs, scale_log2e, window, sp_aligned);
      } else {
        gl_launch_pdl(attn_verify_tc_splitk_k<false>, dim3(n_seqs, L.Hkv, sp_aligned), dim3(512), 98304, st,
                      q, out, split_buf, H, L, type_layer, seqs, n_seqs, scale_log2e, window, sp_aligned);
      }
      n_splits_used = sp_aligned;
    } else {
      const bool fuse_sp1 = (n_splits == 1 && gate != nullptr && (f16_out == nullptr || m_pad_f16 <= rows));
      gl_launch_pdl(attn_verify_gqa4_tc_splitk_k, dim3(n_seqs * 4, L.Hkv, n_splits), dim3(128), 0, st,
                    q, (fuse_sp1 && f16_out != nullptr) ? null_bf16 : out, split_buf, H, L, type_layer, seqs,
                    n_seqs, scale_log2e, window, n_splits,
                    fuse_sp1 ? gate : null_gate, fuse_sp1 ? ldg : 0,
                    fuse_sp1 ? static_cast<__half*>(f16_out) : null_f16);
      if (fuse_sp1 && gate_fused_out) *gate_fused_out = true;
      n_splits_used = n_splits;
    }
    if (n_splits_used > 1) launch_reduce(n_splits_used);
  } else {
    const int max_mt = (max_q_per_seq + 15) / 16;
    const int n_splits = (force_splits > 0)
                             ? force_splits
                             : attn_choose_splits(max_q_per_seq, max_k_len, window, split_buf != nullptr,
                                                  n_seqs, rows, split_cap_entries);
    if (n_splits > 1 && split_buf != nullptr) {
      if (L.fp8) {
        gl_launch_pdl(attn_prefill_tc_k<true, true>, dim3(n_seqs * max_mt, L.Hkv, n_splits), dim3(512), 98304, st,
                      q, out, split_buf, H, L, type_layer, seqs, n_seqs, max_mt, scale_log2e, window, n_splits,
                      null_gate, 0);
      } else {
        gl_launch_pdl(attn_prefill_tc_k<true, false>, dim3(n_seqs * max_mt, L.Hkv, n_splits), dim3(512), 98304, st,
                      q, out, split_buf, H, L, type_layer, seqs, n_seqs, max_mt, scale_log2e, window, n_splits,
                      null_gate, 0);
      }
      launch_reduce(n_splits);
    } else {
      const bool fuse_pf_gate = (gate != nullptr && f16_out == nullptr);
      if (L.fp8) {
        gl_launch_pdl(attn_prefill_tc_k<false, true>, dim3(n_seqs * max_mt, L.Hkv), dim3(512), 98304, st,
                      q, out, null_f32, H, L, type_layer, seqs, n_seqs, max_mt, scale_log2e, window, 1,
                      fuse_pf_gate ? gate : null_gate, fuse_pf_gate ? ldg : 0);
      } else {
        gl_launch_pdl(attn_prefill_tc_k<false, false>, dim3(n_seqs * max_mt, L.Hkv), dim3(512), 98304, st,
                      q, out, null_f32, H, L, type_layer, seqs, n_seqs, max_mt, scale_log2e, window, 1,
                      fuse_pf_gate ? gate : null_gate, fuse_pf_gate ? ldg : 0);
      }
      if (fuse_pf_gate && gate_fused_out) *gate_fused_out = true;
    }
  }
}

void attn_verify_tree_paged_bf16(const bf16* q, bf16* out, int B, int H, const KvLayout& L, int type_layer,
                                 const AttnSeq* seq_d, int max_k_len, const uint64_t* anc_mask_d,
                                 const int16_t* depth_d, float scale, int window, float* split_buf,
                                 cudaStream_t st, int force_splits, const bf16* gate, int ldg,
                                 void* f16_out, int m_pad_f16, bool* gate_fused_out) {
  if (gate_fused_out) *gate_fused_out = false;
  if (B <= 0) return;
  HIVE_CHECK(B <= 64 && L.D == 128 && H == L.Hkv * 16, "glimmer attn_verify_tree_paged_bf16 expects B<=64, D=128, GQA=16");
  static bool tree_smem_cfg = false;
  if (!tree_smem_cfg) {
    CUDA_CHECK(cudaFuncSetAttribute(attn_verify_tree_tc_splitk_k<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, 98304));
    CUDA_CHECK(cudaFuncSetAttribute(attn_verify_tree_tc_splitk_k<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, 98304));
    tree_smem_cfg = true;
  }
  const float scale_log2e = scale * 1.4426950408889634f;
  int n_splits = (force_splits > 0) ? force_splits : attn_choose_splits(16, max_k_len, window, split_buf != nullptr);
  const int q_tiles = (B + 15) / 16;
  const bf16* const null_gate = nullptr;
  __half* const null_f16 = nullptr;
  bf16* const null_bf16 = nullptr;
  if (n_splits > 32) {
    if (force_splits <= 0) n_splits = align_gqa16_tc_splits(max_k_len, q_tiles * L.Hkv);
    if (L.fp8) {
      gl_launch_pdl(attn_verify_tree_tc_splitk_k<true>, dim3(q_tiles, L.Hkv, n_splits), dim3(512), 98304, st,
                    q, out, split_buf, H, L, type_layer, seq_d, B, anc_mask_d, depth_d, scale_log2e, window, n_splits);
    } else {
      gl_launch_pdl(attn_verify_tree_tc_splitk_k<false>, dim3(q_tiles, L.Hkv, n_splits), dim3(512), 98304, st,
                    q, out, split_buf, H, L, type_layer, seq_d, B, anc_mask_d, depth_d, scale_log2e, window, n_splits);
    }
  } else {
    const bool fuse_sp1 = (n_splits == 1 && gate != nullptr && (f16_out == nullptr || m_pad_f16 <= q_tiles * 16));
    gl_launch_pdl(attn_verify_tree_gqa4_tc_splitk_k, dim3(q_tiles * 4, L.Hkv, n_splits), dim3(128), 0, st,
                  q, (fuse_sp1 && f16_out != nullptr) ? null_bf16 : out, split_buf, H, L, type_layer, seq_d, B,
                  anc_mask_d, depth_d, scale_log2e, window, n_splits,
                  fuse_sp1 ? gate : null_gate, fuse_sp1 ? ldg : 0,
                  fuse_sp1 ? static_cast<__half*>(f16_out) : null_f16,
                  fuse_sp1 ? m_pad_f16 : 0);
    if (fuse_sp1 && gate_fused_out) *gate_fused_out = true;
  }
  if (n_splits > 1) {
    if (gate != nullptr) {
      const int r_pad = (f16_out && m_pad_f16 > B) ? m_pad_f16 : B;
      gl_launch_pdl(attn_decode_reduce_gate_f16_k, dim3(r_pad, H), dim3(128), 0, st,
                    split_buf, f16_out ? null_bf16 : out, gate, ldg, static_cast<__half*>(f16_out),
                    B, r_pad, H, n_splits);
      if (gate_fused_out) *gate_fused_out = true;
    } else {
      gl_launch_pdl(attn_decode_reduce_k, dim3(B, H), dim3(128), 0, st,
                    split_buf, out, B, H, n_splits);
    }
  }
}

void compact_tree_kv(const bf16* const* pages_d, const KvLayout& L, int pos0,
                     const int16_t* acc_nodes_d, int n_keep, cudaStream_t st) {
  if (n_keep <= 1 || L.n_layers <= 0) return;
  const int vecs = (2 * L.Hkv * L.head_elems()) >> 3;
  compact_tree_kv_k<<<L.n_layers, vecs, 0, st>>>(pages_d, L, pos0, acc_nodes_d, n_keep);
  CUDA_CHECK(cudaGetLastError());
}

void compact_tree_kv_both(const bf16* const* pages_s_d, const KvLayout& Ls,
                          const bf16* const* pages_f_d, const KvLayout& Lf,
                          int pos0, const int16_t* acc_nodes_d, int n_keep, cudaStream_t st) {
  const int tot_layers = Ls.n_layers + Lf.n_layers;
  if (n_keep <= 1 || tot_layers <= 0) return;
  const int vecs_s = (2 * Ls.Hkv * (int)Ls.head_elems()) >> 3;
  const int vecs_f = (2 * Lf.Hkv * (int)Lf.head_elems()) >> 3;
  const int vecs = std::max(vecs_s, vecs_f);
  compact_tree_kv_both_k<<<tot_layers, vecs, 0, st>>>(pages_s_d, Ls, pages_f_d, Lf, pos0, acc_nodes_d, n_keep);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace hive::glimmer::k
