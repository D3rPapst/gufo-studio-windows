# Hi3D v1.0 (mesh refiner: coarse mesh + image -> fine mesh; Hi3D Open License 1.0):
# native port in progress, on top of the TRELLIS.2 sparse voxel engine.
# Stage 1 (CPU, builds without HIP): constants (config.hpp), FP32 building blocks
# (ops_cpu.cpp), flow transformer with the IO ResBlocks (dit_cpu.cpp), Heun sampler and
# guidance schedule (scheduler.hpp), PTv3 decoder (decoder_cpu.cpp), FlexiCubes + hole
# filling (mesh_extract.cpp), surface voxelization (voxelize.cpp).
# AI-assisted (Claude Code), 2026-11-29.

add_library(gufo_hi3d_cpu STATIC
  ops_cpu.cpp
  dit_cpu.cpp
  decoder_cpu.cpp
  mesh_extract.cpp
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

# Server runner: reports that the GPU pipeline is not built yet (both build kinds).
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
endif()
