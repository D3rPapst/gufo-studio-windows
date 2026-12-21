# MiniMax H3 FL2VA model extension.

gufo_extension_target(
  NAME gufo_minimax_h3
  SOURCES
    audio_input.cpp
    audio_vae.cpp
    control.cpp
    references.cpp
    denoiser.cpp
    dit.cpp
    generation.cpp
    image_edit.cpp
    image_generation.cpp
    image_lora.cpp
    image_vae.cpp
    json.cpp
    latent_upscaler.cpp
    lora.cpp
    media.cpp
    prompt_encoder.cpp
    prompt_vision.cpp
    request.cpp
    runtime.cpp
    sampling.cpp
    sha256.cpp
    sparse_plan.cpp
    stage_cache.cpp
    tokenizer.cpp
    video_memory.cpp
    video_vae.cpp
    video_vae_encoder.cpp
    extension.cpp
  LINK_LIBRARIES
    gufo_ext_runtime
    gufo_core
    gufo_qwen_vision
    gufo_rife
    PkgConfig::sndfile
    PkgConfig::soxr
)

if(TARGET gufo_minimax_h3)
  target_include_directories(gufo_minimax_h3 PUBLIC
    ${PROJECT_SOURCE_DIR}
    ${GUFO_EXTENSION_BUILD_ROOT}
  )
endif()

gufo_extension_target(
  NAME gufo_minimax_h3_hip
  SOURCES
    runtime_hip.cpp
    provider.cpp
    image_provider.cpp
  LINK_LIBRARIES
    gufo_minimax_h3
    hip::host
    roc::hipblaslt
    roc::rocblas
)

if(TARGET gufo_minimax_h3_hip)
  set_property(SOURCE dit.hip APPEND PROPERTY COMPILE_OPTIONS -O2)
  gufo_extension_hip_sources(gufo_minimax_h3_hip
    SOURCES
      audio_vae.hip
      denoiser.hip
      dit.hip
      dense.hip
      image_vae.hip
      prompt_encoder.hip
      sampling.hip
      video_vae.hip
      video_vae_encoder.hip
      lora.hip
      latent_upscaler.hip
      attention.hip
      sparse_attention.hip
  )
  target_compile_definitions(gufo_minimax_h3_hip PUBLIC ENGINE_ENABLE_HIP=1)
  target_include_directories(gufo_minimax_h3_hip PUBLIC
    ${PROJECT_SOURCE_DIR}
    ${GUFO_EXTENSION_BUILD_ROOT}
  )
  target_include_directories(gufo_minimax_h3_hip SYSTEM PRIVATE
    ${HIPCUB_INCLUDE_DIR}
    ${ROCPRIM_INCLUDE_DIR})
endif()

# Block-sparse attention (experimental): host plan, Hilbert order, routing,
# summaries and the FP64 reference against the kernel emulation.
gufo_extension_target(
  NAME minimax_h3_sparse_test
  SOURCES ${PROJECT_SOURCE_DIR}/tests/models/minimax_h3_sparse_test.cpp
  LINK_LIBRARIES gufo_minimax_h3
)
if(TARGET minimax_h3_sparse_test)
  add_test(NAME minimax_h3_sparse_test COMMAND minimax_h3_sparse_test)
  set_tests_properties(minimax_h3_sparse_test PROPERTIES
    LABELS "cpu;models;minimax-h3;attention;sparse")
endif()

# GPU check (manual, synthetic data): the sparse kernel against the dense
# kernel (byte identity, error, timing); see the file header.
gufo_extension_target(
  NAME minimax_h3_sparse_check
  SOURCES ${PROJECT_SOURCE_DIR}/tests/models/minimax_h3_sparse_check.cpp
  LINK_LIBRARIES gufo_minimax_h3_hip hip::host
)

# Latent upscaler (LBH-123-AI 2D release): host forward against PyTorch
# golden values; GUFO_H3_LATENT_UPSCALER adds a header check of the file.
gufo_extension_target(
  NAME minimax_h3_latent_upscaler_test
  SOURCES ${PROJECT_SOURCE_DIR}/tests/models/minimax_h3_latent_upscaler_test.cpp
  LINK_LIBRARIES gufo_minimax_h3
)
if(TARGET minimax_h3_latent_upscaler_test)
  add_test(NAME minimax_h3_latent_upscaler_test
    COMMAND minimax_h3_latent_upscaler_test)
  set_tests_properties(minimax_h3_latent_upscaler_test PROPERTIES
    LABELS "cpu;models;minimax-h3;latent-upscaler")
endif()

# Manual tools with the released weights (see the file header): the host
# forward alone, and the GPU forward against it.
gufo_extension_target(
  NAME minimax_h3_latent_upscaler_reference
  SOURCES ${PROJECT_SOURCE_DIR}/tests/models/minimax_h3_latent_upscaler_check.cpp
  LINK_LIBRARIES gufo_minimax_h3
)
gufo_extension_target(
  NAME minimax_h3_latent_upscaler_check
  SOURCES ${PROJECT_SOURCE_DIR}/tests/models/minimax_h3_latent_upscaler_check.cpp
  LINK_LIBRARIES gufo_minimax_h3_hip hip::host
)
if(TARGET minimax_h3_latent_upscaler_check)
  target_compile_definitions(minimax_h3_latent_upscaler_check PRIVATE
    GUFO_LATENT_UPSCALER_CHECK_HIP=1)
endif()

# Install model-owned assets only when this extension is selected.
install(FILES "${GUFO_EXTENSION_BUILD_ROOT}/MINIMAX_H3_FL2VA_BF16.source-manifest.json"
  DESTINATION share/gufo/models/minimax_h3)
