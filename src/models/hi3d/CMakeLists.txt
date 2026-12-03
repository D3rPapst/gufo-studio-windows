# Hi3D v1.0 (mesh refiner: coarse mesh + image -> fine mesh; Hi3D Open License 1.0):
# native port in progress, on top of the TRELLIS.2 sparse voxel engine.
# Stage 1 (CPU, builds without HIP): constants (config.hpp), FP32 building blocks
# (ops_cpu.cpp), flow transformer with the IO ResBlocks (dit_cpu.cpp), Heun sampler and
# guidance schedule (scheduler.hpp), PTv3 decoder (decoder_cpu.cpp), FlexiCubes + hole
# filling (mesh_extract.cpp), surface voxelization (voxelize.cpp), image conditioning
# (encoder_cpu.cpp), refinement ladder + post-processing (pipeline.cpp).
# AI-assisted (Claude Code), 2026-11-29.

add_library(gufo_hi3d_cpu STATIC
  ops_cpu.cpp
  dit_cpu.cpp
  decoder_cpu.cpp
  encoder_cpu.cpp
  mesh_extract.cpp
  pipeline.cpp
  voxelize.cpp)
target_include_directories(gufo_hi3d_cpu PUBLIC ${PROJECT_SOURCE_DIR})
target_compile_features(gufo_hi3d_cpu PUBLIC cxx_std_20)
# Coord / VoxelHashMap / neighbour table, Mesh, timestep sinusoid and (through
# gufo_triposg_cpu) the safetensors reader come from the TRELLIS.2 CPU library.
target_link_libraries(gufo_hi3d_cpu PUBLIC gufo_trellis2_cpu)
find_package(OpenMP)
if (OpenMP_CXX_FOUND)
  target_link_libraries(gufo_hi3d_cpu PRIVATE OpenMP::OpenMP_CXX)
endif()

# HIP path (HIP runtime + rocBLAS only, like trellis2/ss_dec.hip): encoders, DiT, decoder
# and the ObjektRunner.
if (ENGINE_ENABLE_HIP)
  add_library(gufo_hi3d STATIC EXCLUDE_FROM_ALL hip_ops.hip encoder_hip.hip dit_hip.hip decoder_hip.hip runner.cpp)
  target_include_directories(gufo_hi3d PUBLIC ${PROJECT_SOURCE_DIR})
  target_compile_options(gufo_hi3d PRIVATE $<$<COMPILE_LANGUAGE:HIP>:-O3>)
  target_compile_definitions(gufo_hi3d PUBLIC GUFO_HI3D_HIP=1)
  target_link_libraries(gufo_hi3d PUBLIC gufo_hi3d_cpu hip::host roc::rocblas roc::hipblaslt)
endif()

# Server runner without a GPU: reports the missing HIP build.
add_library(gufo_hi3d_stub STATIC runner_stub.cpp)
target_include_directories(gufo_hi3d_stub PUBLIC ${PROJECT_SOURCE_DIR})
target_compile_features(gufo_hi3d_stub PUBLIC cxx_std_20)

if (BUILD_TESTING)
  # Fast unit checks without weights.
  add_executable(hi3d_cpu_test ${PROJECT_SOURCE_DIR}/tests/models/hi3d/hi3d_cpu_test.cpp)
  target_link_libraries(hi3d_cpu_test PRIVATE gufo_hi3d_cpu)
  add_test(NAME hi3d_cpu_test COMMAND hi3d_cpu_test)
  set_tests_properties(hi3d_cpu_test PROPERTIES LABELS "cpu;models;hi3d" TIMEOUT 120)
  # Comparison against the PyTorch probe dumps (HI3D_DUMP_DIR, HI3D_WEIGHTS_DIR); skips
  # without them. Minutes of CPU and up to ~3 GB RAM per stage, so not in the default run.
  add_executable(hi3d_dump_test EXCLUDE_FROM_ALL ${PROJECT_SOURCE_DIR}/tests/models/hi3d/hi3d_dump_test.cpp)
  target_link_libraries(hi3d_dump_test PRIVATE gufo_hi3d_cpu)
  if (ENGINE_ENABLE_HIP)
    # GPU vs. dumps / CPU reference; run in a GPU pause (tools/hi3d/gpu-pause-check.ps1).
    add_executable(hi3d_gpu_test EXCLUDE_FROM_ALL ${PROJECT_SOURCE_DIR}/tests/models/hi3d/hi3d_gpu_test.cpp)
    target_link_libraries(hi3d_gpu_test PRIVATE gufo_hi3d)
  endif()
endif()
