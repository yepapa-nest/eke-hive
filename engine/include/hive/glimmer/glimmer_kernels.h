// SPDX-License-Identifier: MIT
// Copyright (c) 2026 The Eke Hive Authors
// CUDA kernels for the Muse Glimmer 1.5 dense multimodal family (SM120 NVFP4 W4A4/W4A16, paged BF16 KV attention).
#pragma once
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <utility>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "hive/common.h"

namespace hive::glimmer::k {

using bf16 = __nv_bfloat16;

// ---- CUDA 13 Programmatic Dependent Launch (PDL) helpers (SM90+/SM120, HIVE_GLIMMER_NO_PDL=1 A/B switch) ---------------
bool gl_pdl_off();

#if defined(__CUDACC__)
__device__ __forceinline__ void gl_pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}
__device__ __forceinline__ void gl_pdl_trigger() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}
__device__ __forceinline__ void gl_prefetch_l2(const void* p, uint32_t bytes) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(p), "r"(bytes) : "memory");
#else
  (void)p; (void)bytes;
#endif
}

inline std::atomic<int>& gl_pdl_broken_flag() {
  static std::atomic<int> broken{0};
  return broken;
}

template <class... KArgs, class... Args>
inline void gl_launch_pdl(void (*kern)(KArgs...), dim3 grid, dim3 block, size_t smem, cudaStream_t st, const Args&... args) {
  static_assert(sizeof...(KArgs) == sizeof...(Args), "gl_launch_pdl: argument count mismatch");
  const bool use_pdl = !gl_pdl_off() && !gl_pdl_broken_flag().load(std::memory_order_relaxed);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = grid;
  cfg.blockDim = block;
  cfg.dynamicSmemBytes = smem;
  cfg.stream = st;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = use_pdl ? at : nullptr;
  cfg.numAttrs = use_pdl ? 1 : 0;
  cudaError_t e = cudaLaunchKernelEx(&cfg, kern, static_cast<KArgs>(args)...);
  if (e != cudaSuccess && use_pdl) {
    (void)cudaGetLastError();
    if (!gl_pdl_broken_flag().exchange(1)) {
      fprintf(stderr, "[glimmer] PDL launch refused (%s) — falling back to plain launches\n", cudaGetErrorString(e));
    }
    cfg.attrs = nullptr;
    cfg.numAttrs = 0;
    e = cudaLaunchKernelEx(&cfg, kern, static_cast<KArgs>(args)...);
  }
  CUDA_CHECK(e);
}
#endif

// ModelOpt NVFP4 matrix: W_real[n, k] = e2m1(packed[n, k/2]) * e4m3(scales[n, k/16]) * scale2.
// scales_swz is optional (only allocated for W4A4 cuBLASLt prefill layers).
// input_scale is calibrated amax/2688 (used when W4A4 is active: ga = 1 / input_scale, alpha = input_scale * scale2).
struct Nvfp4Mat {
  static constexpr int kMaxSegs = 12;
  const uint8_t* packed = nullptr;      // U8 [N, K/2]
  const uint8_t* scales = nullptr;      // F8_E4M3 [N, K/16] row-major
  const uint8_t* scales_swz = nullptr;  // F8_E4M3 cuBLASLt VEC16_UE4M3 swizzled (for W4A4 prefill)
  int N = 0;
  int K = 0;
  float scale2 = 1.f;                   // weight_scale_2 (amax / 2688.0) when n_segs == 1
  float input_scale = 0.f;              // calibrated input_scale (amax / 2688.0); 0 for W4A16
  int n_segs = 1;                       // >1 for concatenated matrices with distinct weight_scale_2
  int seg_end[kMaxSegs] = {};           // exclusive output row boundaries
  float seg_s2[kMaxSegs] = {1.f};
};

// Gather-dequantize NVFP4 token embeddings (optional weightless RMSNorm when normalize=true).
void embed_nvfp4(const Nvfp4Mat& E, const int32_t* ids, int M, bool normalize, float eps, bf16* out, int ldo, cudaStream_t st);

// Padded row count expected by SM120 cp.async FP16 W4A16 TensorCore kernels for 3 <= M <= 64.
inline int w4a16_f16_mpad(int M) { return (M <= 16) ? 16 : ((M <= 32) ? 32 : 64); }

// Vectorized SM120 NVFP4 W4A16 GEMV/GEMM for 1 <= M <= 64 (batch-invariant per-row fp32 accumulation).
// Writes either bf16 to yb or fp32 to yf. When yf != nullptr and mult != 1 or softcap > 0, fuses output_multiplier + softcap.
// When x_f16_ready is true, x_f16_scratch already contains padded FP16 activations [w4a16_f16_mpad(M), K], skipping bf16_to_f16_pad_k.
// When sk_partial_f32 != nullptr and sk_splits > 1 (with 3 <= M <= 32, W.K % 256 == 0), uses CTA-level Split-K
// writing [sk_splits, M, W.N] fp32 partials (if reduce_sk_to_yb is true, immediately reduces into yb; otherwise caller fuses reduction).
void nvfp4_w4a16_gemv(const Nvfp4Mat& W, const bf16* x, int ldx, int M, bf16* yb, float* yf, int ldy,
                      cudaStream_t st, float mult = 1.f, float softcap = 0.f, void* x_f16_scratch = nullptr,
                      bool x_f16_ready = false, float* sk_partial_f32 = nullptr, int sk_splits = 1,
                      bool reduce_sk_to_yb = true);

// SM120 W4A4 NVFP4 GEMM for 1 <= M <= 16 with low register pressure (high occupancy) and optional segmented scale.
void nvfp4_w4a4_mma16(const uint8_t* xq, const uint8_t* xs, int M, const uint8_t* w, const uint8_t* ws,
                      int N, int K, float alpha, bf16* yb, float* yf, int ldy, cudaStream_t st);

// High-bandwidth SM120 NVFP4 W4A4 GEMM for 1 <= M <= 32 (zero syncthreads in K-loop, 1,495-1,774 GB/s, STACK:0).
void nvfp4_w4a4_nostall(const uint8_t* xq, const uint8_t* xs, int M, const uint8_t* w, const uint8_t* ws,
                        int N, int K, float alpha, bf16* yb, int ldy, cudaStream_t st);

// CTA-level Split-K SM120 NVFP4 W4A4 GEMM for 1 <= M <= 16 (saturates 188 SMs on narrow-N wide-K shapes like mlp_down).
// Writes [sk_splits, M, N] fp32 partials into partial_f32 (or reduces directly to yb if yb != nullptr).
void nvfp4_w4a4_nostall16_sk(const uint8_t* xq, const uint8_t* xs, int M, const uint8_t* w, const uint8_t* ws,
                             int N, int K, float alpha, float* partial_f32, int sk_splits, bf16* yb, int ldy,
                             cudaStream_t st);

// Segmented-scale variant of SM120 NVFP4 W4A4 nostall16 (1 <= M <= 16) for merged matrices (e.g. DFlash-2 gate+up).
void nvfp4_w4a4_nostall16_seg(const uint8_t* xq, const uint8_t* xs, int M, const Nvfp4Mat& W,
                              float act_scale, bf16* yb, int ldy, cudaStream_t st);

// Segmented-scale Split-K variant for narrow-N wide-K DFlash-2 down_proj (1 <= M <= 16).
void nvfp4_w4a4_nostall16_seg_sk(const uint8_t* xq, const uint8_t* xs, int M, const Nvfp4Mat& W,
                                 float act_scale, float* partial_f32, int sk_splits, bf16* yb, int ldy,
                                 cudaStream_t st);

// FP32-output variant of SM120 NVFP4 W4A4 nostall16 (1 <= M <= 16) with optional output_multiplier + softcap
// (used for DFlash-2 draft proposal lm_head while keeping target verification lm_head 100% untouched W4A16).
void nvfp4_w4a4_nostall16_f32(const uint8_t* xq, const uint8_t* xs, int M, const Nvfp4Mat& W,
                              float act_scale, float* yf, int ldy, float mult, float softcap, cudaStream_t st);

// Dequantize NVFP4 matrix [N, K] into BF16 [N, K] (for prefill cuBLAS BF16 GEMM on W4A16 attention layers).
void nvfp4_w4a16_dequant(const Nvfp4Mat& W, bf16* out, cudaStream_t st);

// SM120 cuBLASLt MXFP8 (VEC32_UE8M0) block-scale swizzle size and conversion helpers for high-throughput prefill/vision.
inline size_t mxfp8_swz_bytes(int rows, int K) {
  const int rows_pad = ((rows + 127) >> 7) << 7;
  const int n_ktiles = ((K >> 5) + 3) >> 2;
  return (size_t)rows_pad * (size_t)(n_ktiles * 4);
}
void nvfp4_to_mxfp8_swz(const Nvfp4Mat& W, uint8_t* wq, uint8_t* ws_swz, cudaStream_t st);
void act_quant_mxfp8_swz(const bf16* x, int M, int M_pad, int K, uint8_t* xq, uint8_t* xs_swz, cudaStream_t st);
void swizzle_mxfp8_scales(const uint8_t* sc_rm, int N, int K, uint8_t* sc_swz, cudaStream_t st);

// Row-wise RMSNorm: out = bf16(x * rsqrt(mean(x^2) + eps) * (w ? w : 1)).
// When f16_out != nullptr (m_pad_f16 >= M), also writes clamped FP16 rows [0, M) and zeroes [M, m_pad_f16).
// out may be nullptr when f16_out != nullptr.
void rmsnorm(const bf16* x, int ldx, const bf16* w, int M, int K, float eps, bf16* out, int ldo, cudaStream_t st,
             void* f16_out = nullptr, int m_pad_f16 = 0);

// Fused residual + post-norm + optional next pre-norm:
//   h = bf16(h + bf16(rmsnorm(y, post_w, post_eps)))
//   if (next_out || next_f16_out): next = bf16(rmsnorm(h, next_w, next_eps))
// When y_partial_f32 != nullptr and sk_splits > 1, fuses CTA Split-K reduction of [sk_splits, M, K] fp32 partials in registers.
void add_postnorm(bf16* h, const bf16* y, int ldy, const bf16* post_w, int M, int K, float post_eps, cudaStream_t st,
                  const bf16* next_w = nullptr, float next_eps = 1e-5f, bf16* next_out = nullptr, int ldo = 0,
                  void* next_f16_out = nullptr, int m_pad_f16 = 0,
                  const float* y_partial_f32 = nullptr, int sk_splits = 1,
                  bf16* tap_out = nullptr, int tap_ld = 0, int tap_row_skip = 0);

// Fused residual + post-norm + next pre-norm + NVFP4 activation quantization (row-major or cuBLASLt swizzled):
//   Updates h in place and directly quantizes bf16(rmsnorm(h, next_w, next_eps)) into (q, s), skipping hn_buf HBM write+read.
// When y_partial_f32 != nullptr and sk_splits > 1, fuses CTA Split-K reduction of [sk_splits, M, K] fp32 partials in registers.
void add_postnorm_quant_nvfp4(bf16* h, const bf16* y, int ldy, const bf16* post_w, int M, int M_pad, int K,
                              float post_eps, const bf16* next_w, float next_eps, float ga,
                              uint8_t* q, uint8_t* s, bool swizzle, cudaStream_t st,
                              const float* y_partial_f32 = nullptr, int sk_splits = 1);

// Fused residual + post-norm + next pre-norm + MXFP8 (VEC32_UE8M0 swizzled) activation quantization for M > 64 prefill.
void add_postnorm_quant_mxfp8(bf16* h, const bf16* y, int ldy, const bf16* post_w, int M, int M_pad, int K,
                              float post_eps, const bf16* next_w, float next_eps,
                              uint8_t* xq, uint8_t* xs_swz, cudaStream_t st,
                              bf16* tap_out = nullptr, int tap_ld = 0, int tap_row_skip = 0);

// SwiGLU activation: out[m, i] = bf16(silu(gate[m, i]) * up[m, i]).
void silu_mul(const bf16* gate, int ldg, const bf16* up, int ldu, int M, int I, bf16* out, int ldo, cudaStream_t st);

// Fused SwiGLU + NVFP4 row-major quantization (for M <= 16 W4A4 down_proj).
void silu_mul_quant_nvfp4_rm(const bf16* gate, const bf16* up, int M, int I, float ga, uint8_t* q, uint8_t* s, cudaStream_t st);

// Fused SwiGLU + NVFP4 swizzled quantization (for M > 16 W4A4 cuBLASLt down_proj).
void silu_mul_quant_nvfp4_swz(const bf16* gate, const bf16* up, int M, int I, float ga, uint8_t* q, uint8_t* s_swz, cudaStream_t st);

// Strided variants for merged gate+up output [M, 2*I] (gate at col 0..I-1, up at col I..2*I-1).
// When f16_out != nullptr (m_pad_f16 >= M), writes clamped FP16 rows [0, M) and zeroes [M, m_pad_f16); out may be nullptr.
void silu_mul_gu(const bf16* gu, int M, int I, bf16* out, cudaStream_t st, void* f16_out = nullptr, int m_pad_f16 = 0);
void silu_mul_gu_quant_nvfp4_rm(const bf16* gu, int M, int I, float ga, uint8_t* q, uint8_t* s, cudaStream_t st);
void silu_mul_gu_quant_nvfp4_swz(const bf16* gu, int M, int I, float ga, uint8_t* q, uint8_t* s_swz, cudaStream_t st, int M_pad = 0);

// Vectorized NVFP4 activation quantization into cuBLASLt swizzled scale buffer without full-buffer memset.
// Zeroes only unused rows [M, M_pad) when M < M_pad (caller pre-zeroed rows >= M_pad once).
void quant_nvfp4_swz_fast(const bf16* x, int ldx, int M, int M_pad, int K, float ga, uint8_t* q, uint8_t* s_swz, cudaStream_t st);

// In-place gated attention output: attn_out[m, c] = bf16(attn_out[m, c] * sigmoid(gate[m * ldg + c])).
// When f16_out != nullptr (m_pad_f16 >= rows), writes clamped FP16 rows [0, rows) and zeroes [rows, m_pad_f16)
// directly to f16_out (skipping attn_out global-memory writeback when write_bf16 == false).
void mul_sigmoid_gate(bf16* attn_out, const bf16* gate, size_t n, cudaStream_t st);
void mul_sigmoid_gate_strided(bf16* attn_out, const bf16* gate, int rows, int cols, int ldg, cudaStream_t st,
                              void* f16_out = nullptr, int m_pad_f16 = 0, bool write_bf16 = true);

// In-place logits scaling and softcapping: l = cap * tanh((l * mult) / cap).
void scale_softcap_f32(float* logits, size_t n, float mult, float cap, cudaStream_t st);

// Per-row argmax + max + temperature-scaled sumexp over [M, V] fp32 logits.
inline size_t argmax_sumexp_part_floats(int M) { return (size_t)M * 64 * 3; }
void argmax_sumexp(const float* logits, int M, int V, float* part, int32_t* arg, float* rmax, float* rsum,
                   cudaStream_t st, const float* inv_temp = nullptr);

// Apply GPU-side presence/frequency penalties (hive::presence::GpuBatch) in place on fp32 logits [M, V].
struct SeqPenSpan {
  int32_t row_begin;
  int32_t row_end;
  int32_t off;
  int32_t count;
};
void apply_seq_penalties_f32(float* logits, int V, int row_begin, int row_end,
                             const int32_t* ids, const float* deltas, int count, cudaStream_t st);
void apply_seq_penalties_batch_f32(float* logits, int V, const SeqPenSpan* spans, int n_spans,
                                   int max_count, int max_span_rows,
                                   const int32_t* ids, const float* deltas, cudaStream_t st);
void apply_extra_penalties_f32(float* logits, int V, const int32_t* rows, const int32_t* toks,
                               const float* deltas, int count, cudaStream_t st);

// ---- Paged BF16 KV cache and Attention (H=32, Hkv=2, D=128, SWA-2048 / Global) -----------------------------------------
// Page holds kPage=64 tokens for every layer of one type (39 sliding or 13 global), token-major:
//   [slot: kPage][layer: n_layers][K|V: 2][kv_head: Hkv][D: 128] in BF16.
// Global (13L, 2 KVH, 128D): 13 * 2 * 2 * 128 * 2 = 13,312 B/token (832 KiB/page).
// Sliding (39L, 2 KVH, 128D): 39 * 2 * 2 * 128 * 2 = 39,936 B/token (2.44 MiB/page; pages behind window released).
constexpr int kPage = 64;

struct KvLayout {
  int n_layers = 0;
  int Hkv = 2;
  int D = 128;
  bool fp8 = false;  // when true: per-head [128 E4M3 (128 B) | 4 FP32 per-32 scales (16 B)] = 144 B (72 bf16-equiv slots)
  __host__ __device__ size_t head_bytes() const { return fp8 ? (size_t)(D + (D / 32) * 4) : (size_t)D * sizeof(bf16); }
  __host__ __device__ size_t head_elems() const { return head_bytes() / sizeof(bf16); }
  __host__ __device__ size_t token_bytes() const { return (size_t)n_layers * 2 * Hkv * head_bytes(); }
  __host__ __device__ size_t page_bytes() const { return token_bytes() * kPage; }
  __host__ __device__ size_t k_off_elems(int slot, int layer) const {
    return ((size_t)slot * n_layers + layer) * 2 * Hkv * head_elems();
  }
  __host__ __device__ size_t v_off_elems(int slot, int layer) const {
    return k_off_elems(slot, layer) + (size_t)Hkv * head_elems();
  }
};

struct AttnSeq {
  const bf16* const* pages = nullptr;  // device array of page base pointers
  int q_row0 = 0;
  int n_q = 0;
  int q_pos0 = 0;
};

void mask_logits_f32(float* logits, int rows, int V, const float* pen, const int32_t* ids, int n, cudaStream_t st);
// Fused 5-list deduplicated logit mask: packed_ids[i] = (5-bit slot_mask << 24) | (token_id & 0x00FFFFFFu).
// penalties layout: [5, rows] f32. Preserves exact sequential 5-slot application semantics.
void mask_logits_packed_f32(float* logits, int rows, int V, const float* penalties,
                            const uint32_t* packed_ids, int n, uint32_t active_mask, cudaStream_t st);
// Zero-H2D uniform-row specialization (M=1 decode/prefill or steady multi-row verify with identical per-row penalties).
void mask_logits_packed_uniform_f32(float* logits, int rows, int V,
                                    float p0, float p1, float p2, float p3, float p4,
                                    const uint32_t* packed_ids, int n, uint32_t active_mask, cudaStream_t st);

// Fused Q/K weightless RMSNorm + optional NeoX split-half RoPE + BF16 paged KV write.
// Reads Q/K/V with row strides (ldq_in, ldk_in, ldv_in), writes contiguous normed+rotated Q to q_out [rows, H*D]
// and normed+rotated K + raw V directly into paged KV cache. q_in may alias q_out when ldq_in == H*D.
// When kv_pos != nullptr, RoPE uses pos[r] while KV cache write slot uses kv_pos[r] (for speculative trees).
void qk_norm_rope_kv_write(const bf16* q_in, int ldq_in, bf16* q_out,
                           const bf16* k_in, int ldk_in, const bf16* v_in, int ldv_in,
                           int rows, int H, int Hkv, int D,
                           float eps, bool use_rope, const float* inv_freq,
                           const int32_t* seq_of, const int32_t* pos, const AttnSeq* seqs,
                           const KvLayout& L, int type_layer, cudaStream_t st,
                           const int32_t* kv_pos = nullptr);

// Paged BF16 Attention for prefill (SM120 BF16 TC FlashAttention) and decode/verify (Split-K GQA-16x).
// window > 0 enforces sliding window [q_pos - (window - 1), q_pos]; window == 0 is full causal [0, q_pos].
// split_buf is temporary fp32 scratch for decode Split-K (size from attn_split_bytes()).
size_t attn_split_bytes(int max_rows, int H, int D, int max_splits = 96);
int attn_wave_chunk_tokens(int max_chunk);
int attn_choose_splits(int max_q_per_seq, int max_k_len, int window, bool has_split_buf,
                       int n_seqs = 1, int total_rows = 0, int split_cap_entries = 0);
void attn_paged_bf16(const bf16* q, bf16* out, int rows, int H, const KvLayout& L, int type_layer,
                     const AttnSeq* seqs, int n_seqs, int max_q_per_seq, int max_k_len,
                     float scale, int window, float* split_buf, cudaStream_t st, int force_splits = 0,
                     int split_cap_entries = 0, const bf16* gate = nullptr, int ldg = 0,
                     void* f16_out = nullptr, int m_pad_f16 = 0, bool* gate_fused_out = nullptr);

// Single-sequence SM120 BF16 TensorCore paged tree verification attention (B <= 64 tree nodes).
// Query i attends to prefix KV slots [max(0, pos0 + depth[i] - (window-1)), pos0) and tree slots pos0 + k
// where ((anc_mask[i] >> k) & 1ULL) != 0.
void attn_verify_tree_paged_bf16(const bf16* q, bf16* out, int B, int H, const KvLayout& L, int type_layer,
                                 const AttnSeq* seq_d, int max_k_len, const uint64_t* anc_mask_d,
                                 const int16_t* depth_d, float scale, int window, float* split_buf,
                                 cudaStream_t st, int force_splits = 0, const bf16* gate = nullptr, int ldg = 0,
                                 void* f16_out = nullptr, int m_pad_f16 = 0, bool* gate_fused_out = nullptr);

// In-place sequential KV cache compaction after tree verification: copies slot (pos0 + acc_nodes[j]) -> (pos0 + j)
// for j = 1..n_keep-1 across all layers of KvLayout L (strictly increasing acc_nodes[j] >= j guarantees no hazards).
void compact_tree_kv(const bf16* const* pages_d, const KvLayout& L, int pos0,
                     const int16_t* acc_nodes_d, int n_keep, cudaStream_t st);
void compact_tree_kv_both(const bf16* const* pages_s_d, const KvLayout& Ls,
                          const bf16* const* pages_f_d, const KvLayout& Lf,
                          int pos0, const int16_t* acc_nodes_d, int n_keep, cudaStream_t st);

// Fast 128-bit parallel device byte digest for content-addressed VisionEmbedCache lookup (STACK:0 LOCAL:0).
void hash128_dev(const void* data, size_t nbytes, uint64_t* d_out2, cudaStream_t st);

}  // namespace hive::glimmer::k
