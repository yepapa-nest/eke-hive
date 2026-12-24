# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Eke Hive Authors
# Tencent Hy4 Flash family (config model_type "hy_v4_flash"): Gated MLA (12 sparse + 30 SWA), Compressed Indexer (4:1),
#   iHC 4-stream FP32, 4 Engram layers, LatentMoE (512 FP8 experts, top-16), 27-layer ViT, 5-layer DFly2 drafter.
set(_hy ${CMAKE_CURRENT_SOURCE_DIR})
set(HIVE_HY4_SRC
  ${_hy}/src/hy4/hy4_model.cpp
  ${_hy}/src/hy4/hy4_kernels.cu
  ${_hy}/src/hy4/hy4_moe_fp8.cu
  ${_hy}/src/hy4/hy4_moe_int4.cu
  ${_hy}/src/hy4/hy4_experts.cpp
  ${_hy}/src/hy4/hy4_mxfp4.cpp
  ${_hy}/src/hy4/hy4_attn.cu
  ${_hy}/src/hy4/hy4_vision.cu
  ${_hy}/src/hy4/hy4_dfly.cpp
  ${_hy}/src/hy4/hy4_engine.cpp
)
set(_hy_ok TRUE)
foreach(f IN LISTS HIVE_HY4_SRC)
  if(NOT EXISTS ${f})
    set(_hy_ok FALSE)
  endif()
endforeach()

# Pure CPU Engram PCG64 + hashing parity test (no CUDA needed)
if(EXISTS ${_hy}/tests/test_hy4_engram_cpu.cpp)
  add_executable(test_hy4_engram_cpu tests/test_hy4_engram_cpu.cpp)
  target_include_directories(test_hy4_engram_cpu PRIVATE include third_party)
endif()
if(EXISTS ${_hy}/tests/test_hy4_int4_cpu.cpp)
  add_executable(test_hy4_int4_cpu tests/test_hy4_int4_cpu.cpp)
  target_include_directories(test_hy4_int4_cpu PRIVATE include third_party)
endif()

if(_hy_ok)
  add_library(hive_hy4 STATIC ${HIVE_HY4_SRC})
  target_link_libraries(hive_hy4 PUBLIC hive_glm)
  if(EXISTS ${_hy}/tests/test_hy4_kernels.cu)
    add_executable(test_hy4_kernels tests/test_hy4_kernels.cu)
    target_link_libraries(test_hy4_kernels hive_hy4)
  endif()
  if(EXISTS ${_hy}/tests/hy4_check.cpp)
    add_executable(hy4_check tests/hy4_check.cpp src/hy4/hy4_runtime.cpp)
    target_link_libraries(hy4_check hive_hy4)
  endif()
  if(EXISTS ${_hy}/include/hive/hy4/hived_family.h AND EXISTS ${_hy}/src/hy4/hy4_runtime.cpp)
    add_executable(hived_hy4 src/hived.cpp src/hy4/hy4_runtime.cpp)
    target_link_libraries(hived_hy4 hive_hy4)
    target_compile_definitions(hived_hy4 PRIVATE HIVE_FAMILY_HY4 HIVE_BUILD_ID="${HIVE_SOURCE_SHA}")
  endif()
endif()
