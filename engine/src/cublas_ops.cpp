// SPDX-License-Identifier: MIT
// Copyright (c) 2026 The Eke Hive Authors
#include "hive/cublas_ops.h"
#include "hive/devmem.h"
#include <vector>

namespace hive {

Blas::Blas(cudaStream_t st) : st_(st) {
  CUBLAS_CHECK(cublasCreate(&h_));
  CUBLAS_CHECK(cublasSetStream(h_, st));
  CUBLAS_CHECK(cublasLtCreate(&lt_));
  // No TF32: the reference is an exact fp32 matmul
  CUBLAS_CHECK(cublasSetMathMode(h_, CUBLAS_DEFAULT_MATH));
  // With VMM the workspace is also restorable at the same VA (sleep level 3 — cuBLAS calls captured in graphs use this address)
  if (devmem::on()) { ws_ = devmem::alloc(ws_bytes_); HIVE_CHECK(ws_ != nullptr, "cuBLAS workspace (VMM) allocation failed"); }
  else CUDA_CHECK(cudaMalloc(&ws_, ws_bytes_));
  CUBLAS_CHECK(cublasSetWorkspace(h_, ws_, ws_bytes_));
}
Blas::~Blas() {
  if (lt_) cublasLtDestroy(lt_);
  if (h_) cublasDestroy(h_);
  if (ws_ && !devmem::free_if_owned(ws_)) cudaFree(ws_);
}
void Blas::set_stream(cudaStream_t st) { st_ = st; CUBLAS_CHECK(cublasSetStream(h_, st)); }

// row-major C[M,N] = A[M,K]·B[N,K]ᵀ  ⇔  col-major Cᵀ[N,M] = B[K,N]ᵀ… cuBLAS is col-major: C^T (N×M) = B (N×K; "row-major B[N,K]" is
// col-major K×N, hence op=T for N×K) · A^T (K×M; row-major A[M,K] = col-major K×M, op=N).
void Blas::gemm_f32(const float* A, const float* B, float* C, int M, int N, int K) {
  const float alpha = 1.f, beta = 0.f;
  CUBLAS_CHECK(cublasGemmEx(h_, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha, B, CUDA_R_32F, K, A, CUDA_R_32F, K, &beta, C, CUDA_R_32F, N,
                            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
}
void Blas::gemm_bf16(const bf16* A, const bf16* B, bf16* C, int M, int N, int K) {
  const float alpha = 1.f, beta = 0.f;
  CUBLAS_CHECK(cublasGemmEx(h_, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha, B, CUDA_R_16BF, K, A, CUDA_R_16BF, K, &beta, C, CUDA_R_16BF,
                            N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
}
void Blas::gemm_bf16_grouped(const void* const* A_dev, const void* const* B_dev, void* const* C_dev,
                            const int* M_arr, int N, int K, int group_count) {
  HIVE_CHECK(group_count >= 0, "grouped BF16 GEMM: negative group count");
  if (group_count == 0) return;
  HIVE_CHECK(M_arr && A_dev && B_dev && C_dev && N > 0 && K > 0, "grouped BF16 GEMM: invalid arguments");
  for (int i = 0; i < group_count; ++i)
    HIVE_CHECK(M_arr[i] > 0, "grouped BF16 GEMM: empty groups must be omitted");
  const std::vector<cublasOperation_t> ta(group_count, CUBLAS_OP_T), tb(group_count, CUBLAS_OP_N);
  const std::vector<int> ns(group_count, N), ks(group_count, K), sizes(group_count, 1);
  const std::vector<float> alpha(group_count, 1.f), beta(group_count, 0.f);
  // CUDA 13.0: metadata/scalars are host arrays; matrix pointer tables are on
  // device. This API uses the default algorithm and has no algo parameter.
  // Swap A/B and M/N exactly as gemm_bf16 does for row-major storage.
  CUBLAS_CHECK(cublasGemmGroupedBatchedEx(h_, ta.data(), tb.data(), ns.data(), M_arr, ks.data(),
      alpha.data(), B_dev, CUDA_R_16BF, ks.data(), A_dev, CUDA_R_16BF, ks.data(),
      beta.data(), C_dev, CUDA_R_16BF, ns.data(), group_count, sizes.data(), CUBLAS_COMPUTE_32F));
}
void Blas::gemm_bf16_acc(const bf16* A, const bf16* B, bf16* C, int M, int N, int K) {
  const float alpha = 1.f, beta = 1.f;
  CUBLAS_CHECK(cublasGemmEx(h_, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha, B, CUDA_R_16BF, K, A, CUDA_R_16BF, K, &beta, C, CUDA_R_16BF,
                            N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
}
void Blas::gemm_bf16_f32out(const bf16* A, const bf16* B, float* C, int M, int N, int K) {
  const float alpha = 1.f, beta = 0.f;
  CUBLAS_CHECK(cublasGemmEx(h_, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha, B, CUDA_R_16BF, K, A, CUDA_R_16BF, K, &beta, C, CUDA_R_32F,
                            N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
}
void Blas::gemm_bf16_batched(const bf16* A, long strideA, const bf16* B, long strideB, bf16* C, long strideC, int M, int N, int K,
                             int batch) {
  const float alpha = 1.f, beta = 0.f;
  CUBLAS_CHECK(cublasGemmStridedBatchedEx(h_, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha, B, CUDA_R_16BF, K, strideB, A, CUDA_R_16BF, K,
                                          strideA, &beta, C, CUDA_R_16BF, N, strideC, batch, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
}
void Blas::gemm_bf16_batched_ld(const bf16* A, int lda, long strideA, const bf16* B, int ldb, long strideB, bf16* C, int ldc,
                                long strideC, int M, int N, int K, int batch) {
  const float alpha = 1.f, beta = 0.f;
  CUBLAS_CHECK(cublasGemmStridedBatchedEx(h_, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha, B, CUDA_R_16BF, ldb, strideB, A, CUDA_R_16BF,
                                          lda, strideA, &beta, C, CUDA_R_16BF, ldc, strideC, batch, CUBLAS_COMPUTE_32F,
                                          CUBLAS_GEMM_DEFAULT));
}
void Blas::gemm_bf16_f32out_ld(const bf16* A, int lda, const bf16* B, int ldb, float* C, int ldc, int M, int N, int K) {
  const float alpha = 1.f, beta = 0.f;
  CUBLAS_CHECK(cublasGemmEx(h_, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha, B, CUDA_R_16BF, ldb, A, CUDA_R_16BF, lda, &beta, C, CUDA_R_32F,
                            ldc, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
}
void Blas::gemm_bf16_nn_ld(const bf16* A, int lda, const bf16* B, int ldb, bf16* C, int ldc, int M, int N, int K) {
  const float alpha = 1.f, beta = 0.f;
  CUBLAS_CHECK(cublasGemmEx(h_, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha, B, CUDA_R_16BF, ldb, A, CUDA_R_16BF, lda, &beta, C, CUDA_R_16BF,
                            ldc, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
}
// C[M,N] = A[M,K]·B[K,N] (both row-major) ⇔ col-major: Cᵀ(N×M) = Bᵀ… B row-major [K,N] = col-major N×K (op N), A row-major [M,K] =
// col-major K×M (op N): Cᵀ = B_cm(N×K) · A_cm(K×M)
void Blas::gemm_bf16_nn_batched(const bf16* A, long strideA, const bf16* B, long strideB, bf16* C, long strideC, int M, int N, int K,
                                int batch) {
  const float alpha = 1.f, beta = 0.f;
  CUBLAS_CHECK(cublasGemmStridedBatchedEx(h_, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha, B, CUDA_R_16BF, N, strideB, A, CUDA_R_16BF, K,
                                          strideA, &beta, C, CUDA_R_16BF, N, strideC, batch, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
}
void Blas::gemm_bf16_nn_batched_ld(const bf16* A, int lda, long strideA, const bf16* B, int ldb, long strideB, bf16* C, int ldc,
                                   long strideC, int M, int N, int K, int batch) {
  const float alpha = 1.f, beta = 0.f;
  CUBLAS_CHECK(cublasGemmStridedBatchedEx(h_, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha, B, CUDA_R_16BF, ldb, strideB, A, CUDA_R_16BF,
                                          lda, strideA, &beta, C, CUDA_R_16BF, ldc, strideC, batch, CUBLAS_COMPUTE_32F,
                                          CUBLAS_GEMM_DEFAULT));
}

bool Blas::gemm_mxfp8(const uint8_t* A_q, const uint8_t* A_s_swz, const uint8_t* B_q, const uint8_t* B_s_swz,
                      bf16* C_bf16, float* C_f32, int M, int N, int K) {
  if (!lt_ || M <= 0 || N <= 0 || K <= 0 || (M & 15) != 0 || (N & 15) != 0 || (K & 127) != 0) return false;
  if (!C_bf16 && !C_f32) return false;

  const bool out_f32 = (C_f32 != nullptr && C_bf16 == nullptr);
  const cudaDataType_t out_type = out_f32 ? CUDA_R_32F : CUDA_R_16BF;
  void* C_ptr = out_f32 ? static_cast<void*>(C_f32) : static_cast<void*>(C_bf16);

  cublasLtMatmulDesc_t desc = nullptr;
  cublasLtMatrixLayout_t lA = nullptr, lB = nullptr, lC = nullptr;
  CUBLAS_CHECK(cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
  cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
  CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT)));
  CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)));
  cublasLtMatmulMatrixScale_t mode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
  CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &mode, sizeof(mode)));
  CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &mode, sizeof(mode)));
  // Column-major swap: opA=T on B_q(K,N) -> (N,K), opB=N on A_q(K,M) -> (K,M), D(N,M)
  CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &B_s_swz, sizeof(B_s_swz)));
  CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &A_s_swz, sizeof(A_s_swz)));

  CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&lA, CUDA_R_8F_E4M3, K, N, K));
  CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&lB, CUDA_R_8F_E4M3, K, M, K));
  CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&lC, out_type, N, M, N));

  const uint64_t key = (uint64_t)(uint32_t)M | ((uint64_t)(uint32_t)N << 20) |
                       ((uint64_t)(uint32_t)K << 40) | ((uint64_t)(out_f32 ? 1 : 0) << 60);
  auto it = lt_mxfp8_cache_.find(key);
  if (it == lt_mxfp8_cache_.end()) {
    cublasLtMatmulPreference_t pref = nullptr;
    CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(&pref));
    CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes_, sizeof(ws_bytes_)));
    cublasLtMatmulHeuristicResult_t res[4];
    int ret = 0;
    const cublasStatus_t hs = cublasLtMatmulAlgoGetHeuristic(lt_, desc, lA, lB, lC, lC, pref, 4, res, &ret);
    cublasLtMatmulPreferenceDestroy(pref);
    LtAlgoEntry entry{};
    if (hs == CUBLAS_STATUS_SUCCESS && ret > 0) {
      entry.algo = res[0].algo;
      entry.valid = true;
    }
    it = lt_mxfp8_cache_.emplace(key, entry).first;
  }

  bool ok = false;
  if (it->second.valid) {
    const float alpha = 1.0f, beta = 0.0f;
    const cublasStatus_t ms = cublasLtMatmul(lt_, desc, &alpha, B_q, lA, A_q, lB, &beta,
                                             C_ptr, lC, C_ptr, lC, &it->second.algo, ws_, ws_bytes_, st_);
    if (ms == CUBLAS_STATUS_SUCCESS) ok = true;
  }

  cublasLtMatrixLayoutDestroy(lC);
  cublasLtMatrixLayoutDestroy(lB);
  cublasLtMatrixLayoutDestroy(lA);
  cublasLtMatmulDescDestroy(desc);
  return ok;
}

}  // namespace hive
