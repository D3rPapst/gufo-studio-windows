# Kandinsky-ImageSR-2.0 (kandinskylab, MIT; FLUX.1-schnell VAE, Apache-2.0):
# one-step image super resolution x1 / x2 / x4 as a further model of
# `gufo serve upscale --device gpu` next to Real-ESRGAN.
# gufo-studio-windows: a library extension (no upstream upscale capability);
# gufo_media links these targets directly.
# Written with AI assistance (Claude Code).

# Host side: bundle configs, safetensors reader, FP32 CPU forward (the test
# oracle) and the vendor tiling.
gufo_extension_target(
  NAME gufo_kandinsky_sr_cpu
  SOURCES
    model.cpp
)
if(TARGET gufo_kandinsky_sr_cpu)
  target_include_directories(gufo_kandinsky_sr_cpu PUBLIC ${PROJECT_SOURCE_DIR})
  find_package(OpenMP)
  if(OpenMP_CXX_FOUND)
    target_link_libraries(gufo_kandinsky_sr_cpu PRIVATE OpenMP::OpenMP_CXX)
  endif()

  if(BUILD_TESTING)
    # Synthetic model against the PyTorch golden values
    # (tools/kandinsky_sr/reference.py golden).
    add_executable(kandinsky_sr_test
      ${PROJECT_SOURCE_DIR}/tests/models/kandinsky_sr/model_test.cpp)
    target_link_libraries(kandinsky_sr_test PRIVATE gufo_kandinsky_sr_cpu)
    target_include_directories(kandinsky_sr_test PRIVATE ${PROJECT_SOURCE_DIR})
    add_test(NAME kandinsky_sr_test COMMAND kandinsky_sr_test)
    set_tests_properties(kandinsky_sr_test PROPERTIES
      LABELS "cpu;models;kandinsky_sr")
    # Real weights on the CPU: dit / encode / decode of raw .f32 files, for
    # the comparison with the reference script. Not part of ctest.
    add_executable(kandinsky_sr_cpu_tool EXCLUDE_FROM_ALL
      ${PROJECT_SOURCE_DIR}/tests/models/kandinsky_sr/cpu_tool.cpp)
    target_link_libraries(kandinsky_sr_cpu_tool PRIVATE gufo_kandinsky_sr_cpu)
    target_include_directories(kandinsky_sr_cpu_tool PRIVATE ${PROJECT_SOURCE_DIR})
  endif()
endif()

# HIP session: BF16 weights on the device, hipBLAS GEMMs with FP32
# accumulation, FP32 residual stream and VAE activations.
gufo_extension_target(
  NAME gufo_kandinsky_sr
  SOURCES
    session.hip
)
if(TARGET gufo_kandinsky_sr)
  set_target_properties(gufo_kandinsky_sr PROPERTIES EXCLUDE_FROM_ALL TRUE)
  target_include_directories(gufo_kandinsky_sr PUBLIC ${PROJECT_SOURCE_DIR})
  target_compile_options(gufo_kandinsky_sr PRIVATE $<$<COMPILE_LANGUAGE:HIP>:-O3>)
  target_link_libraries(gufo_kandinsky_sr PUBLIC gufo_kandinsky_sr_cpu hip::host
    roc::hipblas)

  if(BUILD_TESTING)
    # GPU against the CPU forward on the real weights, and a timed upscale of
    # a PNG/JPEG/WebP image to PPM (run by hand in a GPU pause; not part of ctest).
    add_executable(kandinsky_sr_check EXCLUDE_FROM_ALL
      ${PROJECT_SOURCE_DIR}/tests/models/kandinsky_sr/check.cpp)
    set_target_properties(kandinsky_sr_check PROPERTIES
      RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
    target_link_libraries(kandinsky_sr_check PRIVATE gufo_kandinsky_sr gufo_core)
    gufo_stage_hip_runtime(kandinsky_sr_check)
  endif()
endif()
