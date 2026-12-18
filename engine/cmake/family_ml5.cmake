# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Eke Hive Authors
# Mistral Large 5 (NemoChonk) family (params.json hybrid_layer_pattern + gdp):
#   Nano 95B-A7B (72 sublayers: 32 GDP + 8 DSA + 4 Dense + 28 MoE, MXFP8 + MXFP4)
#   Flash 422B-A24B (92 sublayers: 40 GDP + 12 DSA + 4 Dense + 36 MoE, BF16 + MXFP4)
#   3-stream wide residual, Householder-3 Gated DeltaProduct, NoPE DSA Sparse MQA with FP8 KV,
#   Shortcut Latent MoE (512 MXFP4 experts, top-10, ClampedReLU^2), 30-layer Pixtral ViT, sequential 3-token MTP.
set(_ml5 ${CMAKE_CURRENT_SOURCE_DIR})
set(HIVE_ML5_SRC
  ${_ml5}/src/ml5/ml5_model.cpp
  ${_ml5}/src/ml5/ml5_kernels.cu
  ${_ml5}/src/ml5/ml5_gdp.cu
  ${_ml5}/src/ml5/ml5_dsa.cu
  ${_ml5}/src/ml5/ml5_experts.cpp
  ${_ml5}/src/ml5/ml5_vision.cu
  ${_ml5}/src/ml5/ml5_engine.cpp
)
set(_ml5_ok TRUE)
foreach(f IN LISTS HIVE_ML5_SRC)
  if(NOT EXISTS ${f})
    set(_ml5_ok FALSE)
  endif()
endforeach()

if(_ml5_ok)
  add_library(hive_ml5 STATIC ${HIVE_ML5_SRC})
  target_link_libraries(hive_ml5 PUBLIC hive_qwen ${NUMA_LIB})
  if(EXISTS ${_ml5}/tests/test_ml5_cpu.cpp)
    add_executable(test_ml5_cpu tests/test_ml5_cpu.cpp)
    target_link_libraries(test_ml5_cpu PRIVATE hive_ml5)
  endif()
  if(EXISTS ${_ml5}/include/hive/ml5/hived_family.h AND EXISTS ${_ml5}/src/ml5/ml5_runtime.cpp)
    add_executable(hived_ml5 src/hived.cpp src/ml5/ml5_runtime.cpp)
    target_link_libraries(hived_ml5 hive_ml5)
    target_compile_definitions(hived_ml5 PRIVATE HIVE_FAMILY_ML5 HIVE_BUILD_ID="${HIVE_SOURCE_SHA}")
  endif()
endif()
