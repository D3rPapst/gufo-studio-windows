# Hunyuan3D-2.1 shape (tencent/Hunyuan3D-2.1, Tencent Hunyuan 3D 2.1 Community License):
# native port on top of the TripoSG classes (DINOv2 at 518 px, the DiT with a MoE FFN, the
# VAE decoder with per-head q/k LayerNorm, SDF grid, marching cubes, decimation, GLB).
# This folder adds the Hunyuan3D preprocessing (cv2 INTER_AREA / INTER_CUBIC, torchvision
# bilinear AA), the flow-matching sampler with PyTorch-compatible noise, floater removal,
# the pipeline and the ObjektRunner (`gufo serve objekt --hunyuan3d FILE`).
# AI-assisted (Claude Code), 2026-12-03.

add_library(gufo_hunyuan3d_cpu STATIC preprocess.cpp mesh_clean.cpp)
target_include_directories(gufo_hunyuan3d_cpu PUBLIC ${PROJECT_SOURCE_DIR})
target_compile_features(gufo_hunyuan3d_cpu PUBLIC cxx_std_20)
target_link_libraries(gufo_hunyuan3d_cpu PUBLIC gufo_triposg_cpu)

if (ENGINE_ENABLE_HIP)
  add_library(gufo_hunyuan3d STATIC EXCLUDE_FROM_ALL pipeline.cpp runner.cpp)
  target_include_directories(gufo_hunyuan3d PUBLIC ${PROJECT_SOURCE_DIR})
  target_compile_definitions(gufo_hunyuan3d PUBLIC GUFO_HUNYUAN3D_HIP=1)
  target_link_libraries(gufo_hunyuan3d PUBLIC gufo_hunyuan3d_cpu gufo_triposg)
endif()

# Server runner without a GPU: reports the missing HIP build.
add_library(gufo_hunyuan3d_stub STATIC runner_stub.cpp)
target_include_directories(gufo_hunyuan3d_stub PUBLIC ${PROJECT_SOURCE_DIR})
target_compile_features(gufo_hunyuan3d_stub PUBLIC cxx_std_20)

if (BUILD_TESTING)
  # Fast unit checks without weights.
  add_executable(hunyuan3d_cpu_test ${PROJECT_SOURCE_DIR}/tests/models/hunyuan3d/hunyuan3d_cpu_test.cpp)
  target_link_libraries(hunyuan3d_cpu_test PRIVATE gufo_hunyuan3d_cpu)
  add_test(NAME hunyuan3d_cpu_test COMMAND hunyuan3d_cpu_test)
  set_tests_properties(hunyuan3d_cpu_test PROPERTIES LABELS "cpu;models;hunyuan3d" TIMEOUT 120)
  # Comparison against the PyTorch CPU dumps (HUNYUAN3D_DUMP_DIR, HUNYUAN3D_WEIGHTS); skips
  # without them. Minutes of CPU and ~2 GB RAM per stage, so not in the default run.
  add_executable(hunyuan3d_dump_test EXCLUDE_FROM_ALL ${PROJECT_SOURCE_DIR}/tests/models/hunyuan3d/hunyuan3d_dump_test.cpp)
  target_link_libraries(hunyuan3d_dump_test PRIVATE gufo_hunyuan3d_cpu)
  find_package(OpenMP)
  if (OpenMP_CXX_FOUND)
    target_link_libraries(hunyuan3d_dump_test PRIVATE OpenMP::OpenMP_CXX)
  endif()
  if (ENGINE_ENABLE_HIP)
    # GPU vs. dumps and the whole image -> GLB run; only in a GPU pause.
    add_executable(hunyuan3d_gpu_test EXCLUDE_FROM_ALL ${PROJECT_SOURCE_DIR}/tests/models/hunyuan3d/hunyuan3d_gpu_test.cpp)
    target_link_libraries(hunyuan3d_gpu_test PRIVATE gufo_hunyuan3d)
    gufo_stage_hip_runtime(hunyuan3d_gpu_test)
  endif()
endif()
