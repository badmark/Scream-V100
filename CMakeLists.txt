# Builds the all-cards split engine (engine/, Strata's src/split ported to NVIDIA M-series Maxwell and P-series Pascal
# GPUs: sm_50, sm_52, sm_60, sm_61) on its own, without the rest of the Strata tree: one executable, strata-split-2, for
# two M-series or P-series cards. Use build.sh, which fetches the pinned llama.cpp headers and passes the values below.
#
#   -DSTRATA_GGML_DIR=<llama.cpp checkout at 3cf03257f219afbe7334045ff7c6a06ac68c627d>   (required: ggml-cuda headers)
#   -DCMAKE_CUDA_ARCHITECTURES="52;60;61" -DSTRATA_SPLIT_ARCH="52;60;61" -DSTRATA_SPLIT_CARDS=2 -DSTRATA_SPLIT_PF_JOB=64
#   -DSTRATA_SPLIT_PF_JOB=96 (what build.sh passes; PF_JOB=64 bash build.sh passes 64): our production for all three models
cmake_minimum_required(VERSION 3.22)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES "52;60;61")
endif()
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "build type" FORCE)
endif()
project(p100_flash_next_engine LANGUAGES CXX CUDA)

# what Strata's top-level CMakeLists sets before it adds src/split (CUDA only: the HIP branch needs the full Strata tree)
set(STRATA_ENABLE_CUDA ON)
set(STRATA_ENABLE_HIP OFF)
set(STRATA_BUILD_SPLIT ON)
option(STRATA_BUILD_TESTS "also build sFNX's CPU unit tests and test drivers (not run for this release)" OFF)
set(STRATA_SPLIT_ARCH "52;60;61" CACHE STRING "compute capabilities the engine is built for (M-series: 50, 52; P-series: 60, 61)")
set(STRATA_SPLIT_CARDS "2" CACHE STRING "card counts to build")
set(STRATA_SPLIT_PF_JOB "64" CACHE STRING "rows of one expert per prompt-path job (build.sh passes 96, our production for all three models)")
set(STRATA_GGML_DIR "" CACHE PATH "llama.cpp checkout at the pinned commit (its ggml-cuda headers)")
# the engine's sources: engine/, or for the 32 GB mode's engine a copy of it with engine-32g/'s patches (build.sh --32g)
set(SCREAM_ENGINE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/engine" CACHE PATH "the engine's source folder (default engine/)")

if(NOT STRATA_GGML_DIR OR NOT EXISTS "${STRATA_GGML_DIR}/ggml/src/ggml-cuda/vecdotq.cuh")
  message(FATAL_ERROR "-DSTRATA_GGML_DIR=<llama.cpp checkout at 3cf03257f219afbe7334045ff7c6a06ac68c627d> is required "
                      "(build.sh fetches it); got '${STRATA_GGML_DIR}'")
endif()
foreach(_a ${STRATA_SPLIT_ARCH})
  if(NOT _a MATCHES "^(50|52|60|61)$")
    message(WARNING "STRATA_SPLIT_ARCH contains ${_a}: this fork targets NVIDIA M-series (sm_50, sm_52) and P-series (sm_60, sm_61) GPUs")
  endif()
endforeach()

if(STRATA_BUILD_TESTS)
  enable_testing()
endif()
add_subdirectory(${SCREAM_ENGINE_DIR} split)

# p100_compat.h is force-included in every CUDA source (Maxwell FP16 emulation, sm_50/52/60 dp4a emulation, sm_61 native dp4a, nanosleep)
foreach(_t strata-split-2 strata-split-3 strata-split-4 split_fnx_run split_moe_tile_test split_cpu_exact_gpu_test)
  if(TARGET ${_t})
    target_compile_options(${_t} PRIVATE
                           "$<$<COMPILE_LANGUAGE:CUDA>:SHELL:-include ${CMAKE_CURRENT_SOURCE_DIR}/engine/p100_compat.h>")
  endif()
endforeach()
