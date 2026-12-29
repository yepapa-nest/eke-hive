// SPDX-License-Identifier: MIT
// Copyright (c) 2026 The Eke Hive Authors
#pragma once
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>
#include <utility>
#include "hive/common.h"

namespace hive::hy4::tc {
// SM80+ warp MMA, supported by sm_120a. A is row-major [16,16], B is
// column-major [16,8], and each lane owns C[r,2q:2q+2] and C[r+8,2q:2q+2].
__device__ __forceinline__ void mma(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
__device__ __forceinline__ uint32_t pair(const bf16* p) {
  return *reinterpret_cast<const uint32_t*>(p);
}
}  // namespace hive::hy4::tc

namespace hive::hy4::pdl {

__device__ __forceinline__ void wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

__device__ __forceinline__ void trigger() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

inline bool enabled() {
  static const bool off = (getenv("HIVE_HY4_NO_PDL") && strcmp(getenv("HIVE_HY4_NO_PDL"), "0") != 0);
  if (off) return false;
  static const bool hw_ok = [] {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    int major = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) return false;
    return major >= 9;
  }();
  return hw_ok;
}

inline std::atomic<int>& broken_flag() {
  static std::atomic<int> broken{0};
  return broken;
}

template <class... KArgs, class... Args>
inline void launch(void (*kern)(KArgs...), dim3 grid, dim3 block, size_t smem, cudaStream_t st, Args... args) {
  const bool use_pdl = enabled() && (broken_flag().load(std::memory_order_relaxed) == 0);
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
  cudaError_t e = cudaLaunchKernelEx(&cfg, kern, args...);
  if (e != cudaSuccess && use_pdl) {
    (void)cudaGetLastError();
    broken_flag().store(1, std::memory_order_relaxed);
    cfg.attrs = nullptr;
    cfg.numAttrs = 0;
    e = cudaLaunchKernelEx(&cfg, kern, args...);
  }
  CUDA_CHECK(e);
}

}  // namespace hive::hy4::pdl
