# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Eke Hive Authors
# Gemma 4 NVFP4 System One decision engine (decision_config.json) — include/hive/decision/decision_capi.h,
#   served by server/decision/decision_server.py over libhive_decision.so.
#   Self-contained: builds directly from src/decision/* + safetensors.cpp + cublas_ops.cpp without hive_core.
set(_dec ${CMAKE_CURRENT_SOURCE_DIR})
if(EXISTS ${_dec}/src/decision/decision_engine.cpp AND EXISTS ${_dec}/src/decision/decision_kernels.cu)
  add_library(hive_decision SHARED
    src/decision/decision_engine.cpp
    src/decision/decision_capi.cpp
    src/decision/decision_kernels.cu
    src/safetensors.cpp
    src/cublas_ops.cpp
  )
  target_include_directories(hive_decision PRIVATE include third_party)
  target_link_libraries(hive_decision PRIVATE CUDA::cudart CUDA::cublas CUDA::cublasLt ${CMAKE_DL_LIBS} Threads::Threads)
  if(EXISTS ${_dec}/tests/test_decision_nvfp4.cu)
    add_executable(test_decision_nvfp4 tests/test_decision_nvfp4.cu src/decision/decision_kernels.cu)
    target_include_directories(test_decision_nvfp4 PRIVATE include third_party)
    target_link_libraries(test_decision_nvfp4 PRIVATE CUDA::cudart CUDA::cublas CUDA::cublasLt)
  endif()
endif()
