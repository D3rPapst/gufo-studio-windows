# Qwen4-35B-A3B model extension (fork: our Flash-Next engine with the
# Qwen4 geometry of upstream #1614 merged in).

# Fork: clang-cl drops GCC-style options such as -ffast-math (upstream #1215/#1246
# fixed that with GUFO_CLANG_OPTION in the top-level CMakeLists.txt, which the
# fork lacks). The engine's kernels are written for these flags (upstream's ops
# tests expect them), so pass them through /clang: here; Flash-Next is unchanged.
if(NOT DEFINED GUFO_CLANG_OPTION)
  if(CMAKE_CXX_COMPILER_ID STREQUAL "Clang"
      AND CMAKE_CXX_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC")
    set(GUFO_CLANG_OPTION "/clang:")
  else()
    set(GUFO_CLANG_OPTION "")
  endif()
endif()

gufo_extension_target(
  NAME gufo_qwen4_35b_a3b
  SOURCES
    config.cpp
    continuation_layout.cpp
    ngram.cpp
    rope_scaling.cpp
    weights.cpp
    bench_yarn.cpp
    probe.cpp
    continuation_identity.cpp
    extension.cpp
  LINK_LIBRARIES
    gufo_ext_runtime
    gufo_core
    Threads::Threads
)

if(TARGET gufo_qwen4_35b_a3b)
  target_include_directories(gufo_qwen4_35b_a3b PUBLIC
    ${PROJECT_SOURCE_DIR}
    ${GUFO_EXTENSION_BUILD_ROOT}
  )
endif()

add_library(gufo_qwen4_35b_a3b_reference STATIC EXCLUDE_FROM_ALL
  ${GUFO_EXTENSION_BUILD_ROOT}/cpu_ops.cpp
  ${GUFO_EXTENSION_BUILD_ROOT}/reference.cpp)
target_include_directories(gufo_qwen4_35b_a3b_reference PUBLIC
  ${PROJECT_SOURCE_DIR}
  ${GUFO_EXTENSION_BUILD_ROOT}
)
target_link_libraries(gufo_qwen4_35b_a3b_reference PUBLIC
  gufo_qwen4_35b_a3b)
set_source_files_properties(
  ${GUFO_EXTENSION_BUILD_ROOT}/cpu_ops.cpp
  ${GUFO_EXTENSION_BUILD_ROOT}/reference.cpp
  PROPERTIES COMPILE_OPTIONS "-O2")

if (ENGINE_ENABLE_HIP)
  set(Q4N_ROCM_DIR "${GUFO_EXTENSION_BUILD_ROOT}/kernels/rocm")
  set(Q4N_MMQ_DIR "${Q4N_ROCM_DIR}/mmq")

  set(Q4N_MMQ_SOURCES
    ${Q4N_MMQ_DIR}/q4n_ggml_stubs.hip.cpp
    ${Q4N_MMQ_DIR}/q4n_mmq.hip.cpp
    ${Q4N_MMQ_DIR}/mmid.hip.cpp
    ${Q4N_MMQ_DIR}/mmvq.hip.cpp
    ${Q4N_MMQ_DIR}/moe_wave64.hip.cpp
    ${Q4N_MMQ_DIR}/quantize.hip.cpp)

  add_library(gufo_qwen4_35b_a3b_mmq STATIC ${Q4N_MMQ_SOURCES})
  set_source_files_properties(${Q4N_MMQ_SOURCES} PROPERTIES LANGUAGE HIP)
  set_source_files_properties(${Q4N_MMQ_DIR}/moe_wave64.hip.cpp
    PROPERTIES COMPILE_OPTIONS "-mwavefrontsize64")
  set_target_properties(gufo_qwen4_35b_a3b_mmq PROPERTIES
    HIP_STANDARD 17
    HIP_STANDARD_REQUIRED ON
    POSITION_INDEPENDENT_CODE ON)
  target_compile_definitions(gufo_qwen4_35b_a3b_mmq PRIVATE
    GGML_HIP_NO_VMM ENGINE_ENABLE_HIP=1)
  target_compile_options(gufo_qwen4_35b_a3b_mmq PRIVATE
    $<$<COMPILE_LANGUAGE:HIP>:${GUFO_CLANG_OPTION}-O3;${GUFO_CLANG_OPTION}-ffast-math;${GUFO_CLANG_OPTION}-fno-finite-math-only;-Wno-unused-value;-Wno-unused-command-line-argument>)
  target_include_directories(gufo_qwen4_35b_a3b_mmq SYSTEM PUBLIC ${Q4N_MMQ_DIR})
  target_link_libraries(gufo_qwen4_35b_a3b_mmq PUBLIC hip::host roc::hipblas)
endif()

gufo_extension_target(
  NAME gufo_qwen4_35b_a3b_hip
  SOURCES
    continuation_adapter.cpp
    kernels/rocm/blaslt.cpp
    kernels/rocm/device_model.cpp
    kernels/rocm/executor.cpp
    kernels/rocm/batch.cpp
    kernels/rocm/expert_stream.cpp
    engine.cpp
    runner.cpp
    drivers.cpp
    provider.cpp
  LINK_LIBRARIES
    gufo_qwen4_35b_a3b
    gufo_cache_hip
    gufo_qwen_vision
    gufo_qwen_draft_vocab
    gufo_qwen4_35b_a3b_mmq
    gufo_compare
    hip::host
    roc::hipblas
    roc::hipblaslt
)

if(TARGET gufo_qwen4_35b_a3b_hip)
  set(Q4N_ROCM_DIR "${GUFO_EXTENSION_BUILD_ROOT}/kernels/rocm")
  gufo_extension_hip_sources(gufo_qwen4_35b_a3b_hip
    SOURCES
      kernels/rocm/kernels.hip.cpp
      kernels/rocm/w8a8_wave64.hip
  )
  set_source_files_properties(${Q4N_ROCM_DIR}/w8a8_wave64.hip
    PROPERTIES COMPILE_OPTIONS "-mwavefrontsize64")
  target_compile_definitions(gufo_qwen4_35b_a3b_hip PRIVATE Q4N_ROCM_BUILD=1)
  target_compile_options(gufo_qwen4_35b_a3b_hip PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-O2>
    $<$<COMPILE_LANGUAGE:HIP>:${GUFO_CLANG_OPTION}-O3;${GUFO_CLANG_OPTION}-ffast-math;${GUFO_CLANG_OPTION}-fno-finite-math-only;-Wno-unused-command-line-argument>)
  target_include_directories(gufo_qwen4_35b_a3b_hip SYSTEM PUBLIC
    ${HIPCUB_INCLUDE_DIR}
    ${ROCPRIM_INCLUDE_DIR}
    ${ROCWMMA_INCLUDE_DIR})
  target_include_directories(gufo_qwen4_35b_a3b_hip PUBLIC
    ${PROJECT_SOURCE_DIR}
    ${GUFO_EXTENSION_BUILD_ROOT}
  )
endif()

gufo_extension_target(
  NAME qwen4_35b_a3b_probe_test
  SOURCES tests/probe_test.cpp
  LINK_LIBRARIES gufo_qwen4_35b_a3b
)
if(TARGET qwen4_35b_a3b_probe_test)
  add_test(NAME qwen4_35b_a3b.probe COMMAND qwen4_35b_a3b_probe_test)
  set_tests_properties(qwen4_35b_a3b.probe PROPERTIES
    LABELS "cpu;qwen4_35b_a3b")
endif()
