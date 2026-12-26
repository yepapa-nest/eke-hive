# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Eke Hive Authors
# Muse Glimmer 1.5 dense multimodal family (config model_type "muse_glimmer"):
#   30B dense (52L, 39 SWA-2048 + 13 Global NoPE, GQA 32Q/2KV, Gated Attention, NVFP4 W4A4/W4A16),
#   50-layer ViT-G/14 perception encoder (MXFP8 + W4A16 NVFP4), 5-layer DFlash-2 assistant (W4A16 NVFP4).
set(_gl ${CMAKE_CURRENT_SOURCE_DIR})
set(HIVE_GLIMMER_SRC
  ${_gl}/src/glimmer/glimmer_kernels.cu
  ${_gl}/src/glimmer/glimmer_attn.cu
  ${_gl}/src/glimmer/glimmer_vision.cu
  ${_gl}/src/glimmer/glimmer_dflash2.cu
  ${_gl}/src/glimmer/glimmer_engine.cpp
  ${_gl}/src/q27/q27_lowp.cu
)
set(_gl_ok TRUE)
foreach(f IN LISTS HIVE_GLIMMER_SRC)
  if(NOT EXISTS ${f})
    set(_gl_ok FALSE)
  endif()
endforeach()

if(_gl_ok)
  add_library(hive_glimmer STATIC ${HIVE_GLIMMER_SRC})
  target_link_libraries(hive_glimmer PUBLIC hive_glm)
  if(EXISTS ${_gl}/include/hive/glimmer/hived_family.h AND EXISTS ${_gl}/src/glimmer/glimmer_runtime.cpp)
    add_executable(hived_glimmer src/hived.cpp src/glimmer/glimmer_runtime.cpp)
    target_link_libraries(hived_glimmer hive_glimmer)
    target_compile_definitions(hived_glimmer PRIVATE HIVE_FAMILY_GLIMMER HIVE_BUILD_ID="${HIVE_SOURCE_SHA}")
  endif()
  if(EXISTS ${_gl}/tests/glimmer_check.cpp)
    add_executable(glimmer_check tests/glimmer_check.cpp)
    target_link_libraries(glimmer_check hive_glimmer)
  endif()
  if(EXISTS ${_gl}/tools/glimmer_distill_capture.cpp)
    add_executable(glimmer_distill_capture tools/glimmer_distill_capture.cpp)
    target_link_libraries(glimmer_distill_capture hive_glimmer)
  endif()
endif()
