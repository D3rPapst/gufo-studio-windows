# Wan video family extension: Wan 2.2 TI2V 5B and Wan 2.1 I2V/T2V 14B with
# Uni3C camera control, VACE and InfiniteTalk (written with AI assistance).

# CPU: tokenizer, scheduler, VACE context, camera paths, request parsing and
# validation, speech decoding, provider registration.
gufo_extension_target(
  NAME gufo_wan22
  SOURCES
    tokenizer.cpp
    scheduler.cpp
    vace_context.cpp
    i2v22_context.cpp
    animate_context.cpp
    animate_host.cpp
    camera_path.cpp
    fun_camera.cpp
    talk_audio.cpp
    request.cpp
    user_lora.cpp
    lightvae.cpp
    extension.cpp
  LINK_LIBRARIES
    gufo_ext_runtime
    gufo_core
    PkgConfig::sndfile
    PkgConfig::soxr
)

if(TARGET gufo_wan22)
  target_include_directories(gufo_wan22 PUBLIC
    ${PROJECT_SOURCE_DIR}
    ${GUFO_EXTENSION_BUILD_ROOT}
  )
endif()

# HIP: text encoder, DiTs, VAE, CLIP vision, Uni3C, MoGe-2, VACE,
# wav2vec2/InfiniteTalk, the pipelines, MP4 I/O and the runners.
if(WIN32)
  set(gufo_wan22_video_io video_io_windows.cpp)
else()
  set(gufo_wan22_video_io video_io_posix.cpp)
endif()
gufo_extension_target(
  NAME gufo_wan22_hip
  SOURCES
    gemm.cpp
    tensor_file.cpp
    parallel_read.cpp
    pipeline.cpp
    pipeline21.cpp
    pipeline_vace.cpp
    pipeline_animate.cpp
    pipeline_i2v22.cpp
    talk21.cpp
    longcat_avatar.cpp
    ${gufo_wan22_video_io}
    runners.cpp
    provider.cpp
  LINK_LIBRARIES
    gufo_wan22
    gufo_qwen3_asr
    gufo_platform
    hip::host
    roc::hipblaslt
    roc::rocblas
)

if(TARGET gufo_wan22_hip)
  gufo_extension_hip_sources(gufo_wan22_hip
    SOURCES
      text_encoder.hip
      transformer.hip
      transformer21.hip
      attention.hip
      vae.hip
      clip_vision.hip
      uni3c.hip
      vace.hip
      animate.hip
      moge.hip
      point_render.hip
      wav2vec2.hip
      infinitetalk.hip
      whisper_encoder.hip
      longcat_dit.hip
    OPTIONS
      ${GUFO_CLANG_OPTION}-O3
      -ffp-contract=off
  )
  target_compile_definitions(gufo_wan22_hip PUBLIC ENGINE_ENABLE_HIP=1)
  target_include_directories(gufo_wan22_hip PUBLIC
    ${PROJECT_SOURCE_DIR}
    ${GUFO_EXTENSION_BUILD_ROOT}
  )
endif()

# CPU tests: the Wan request formats through the core video API, the VACE
# context oracle and the umT5 tokenizer (skips without the model).
gufo_extension_target(
  NAME wan22_video_request_test
  SOURCES
    ${PROJECT_SOURCE_DIR}/tests/models/wan22/video_request_test.cpp
    ${PROJECT_SOURCE_DIR}/src/cli/serve/video_api.cpp
    ${PROJECT_SOURCE_DIR}/src/cli/serve/video_jobs.cpp
    ${PROJECT_SOURCE_DIR}/src/cli/serve/media/video_postprocess.cpp
  LINK_LIBRARIES
    gufo_wan22
    gufo_preview
    gufo_logging
    gufo_core
    gufo_cache
    gufo_ext_runtime
)
if(TARGET wan22_video_request_test)
  add_test(NAME wan22_video_request_test COMMAND wan22_video_request_test)
  set_tests_properties(wan22_video_request_test PROPERTIES
    LABELS "cpu;server;api;video;wan22")
endif()

# Registered LoRAs of Wan 2.2 I2V A14B: --lora parsing, key mapping and the
# coverage check (also on real LoRA headers when GUFO_WAN_LORA_DIR is set).
gufo_extension_target(
  NAME wan22_user_lora_test
  SOURCES ${PROJECT_SOURCE_DIR}/tests/models/wan22/user_lora_test.cpp
  LINK_LIBRARIES gufo_wan22
)
if(TARGET wan22_user_lora_test)
  add_test(NAME wan22_user_lora_test COMMAND wan22_user_lora_test)
  set_tests_properties(wan22_user_lora_test PROPERTIES
    LABELS "cpu;models;wan22")
endif()

gufo_extension_target(
  NAME wan22_vace_context_test
  SOURCES ${PROJECT_SOURCE_DIR}/tests/models/wan22/vace_context_test.cpp
  LINK_LIBRARIES gufo_wan22
)
if(TARGET wan22_vace_context_test)
  add_test(NAME wan22_vace_context_test COMMAND wan22_vace_context_test)
  set_tests_properties(wan22_vace_context_test PROPERTIES
    LABELS "cpu;models;wan22")
endif()

gufo_extension_target(
  NAME wan22_animate_context_test
  SOURCES ${PROJECT_SOURCE_DIR}/tests/models/wan22/animate_context_test.cpp
  LINK_LIBRARIES gufo_wan22
)
if(TARGET wan22_animate_context_test)
  add_test(NAME wan22_animate_context_test COMMAND wan22_animate_context_test)
  set_tests_properties(wan22_animate_context_test PROPERTIES
    LABELS "cpu;models;wan22")
endif()

# LongCat-Video-Avatar memory plan: arena cursor, DiT activation sizes,
# clean-cache budget, arena size of the 832x480 job.
gufo_extension_target(
  NAME wan22_longcat_memory_test
  SOURCES ${PROJECT_SOURCE_DIR}/tests/models/wan22/longcat_memory_test.cpp
  LINK_LIBRARIES gufo_wan22
)
if(TARGET wan22_longcat_memory_test)
  add_test(NAME wan22_longcat_memory_test COMMAND wan22_longcat_memory_test)
  set_tests_properties(wan22_longcat_memory_test PROPERTIES
    LABELS "cpu;models;wan22")
endif()

# LongCat-Video-Avatar 1.6 distilled sigma table against the reference.
gufo_extension_target(
  NAME wan22_longcat_sigmas_test
  SOURCES ${PROJECT_SOURCE_DIR}/tests/models/wan22/longcat_sigmas_test.cpp
  LINK_LIBRARIES gufo_wan22
)
if(TARGET wan22_longcat_sigmas_test)
  add_test(NAME wan22_longcat_sigmas_test COMMAND wan22_longcat_sigmas_test)
  set_tests_properties(wan22_longcat_sigmas_test PROPERTIES
    LABELS "cpu;models;wan22")
endif()

# LightVAE Wan 2.1 decoder: checkpoint metadata, geometry check, TLR fold
# and streaming against the dense causal convolution (GUFO_LIGHTVAE_FILE
# additionally checks a real checkpoint header).
gufo_extension_target(
  NAME wan22_lightvae_test
  SOURCES ${PROJECT_SOURCE_DIR}/tests/models/wan22/lightvae_test.cpp
  LINK_LIBRARIES gufo_wan22
)
if(TARGET wan22_lightvae_test)
  add_test(NAME wan22_lightvae_test COMMAND wan22_lightvae_test)
  set_tests_properties(wan22_lightvae_test PROPERTIES
    LABELS "cpu;models;wan22")
endif()

# FastVideo DMD sampling helpers (timestep table, x0 / renoise, seeds).
gufo_extension_target(
  NAME wan22_dmd_test
  SOURCES ${PROJECT_SOURCE_DIR}/tests/models/wan22/dmd_test.cpp
  LINK_LIBRARIES gufo_wan22
)
if(TARGET wan22_dmd_test)
  add_test(NAME wan22_dmd_test COMMAND wan22_dmd_test)
  set_tests_properties(wan22_dmd_test PROPERTIES
    LABELS "cpu;models;wan22")
endif()

gufo_extension_target(
  NAME wan22_fun_camera_test
  SOURCES ${PROJECT_SOURCE_DIR}/tests/models/wan22/fun_camera_test.cpp
  LINK_LIBRARIES gufo_wan22
)
if(TARGET wan22_fun_camera_test)
  add_test(NAME wan22_fun_camera_test COMMAND wan22_fun_camera_test)
  set_tests_properties(wan22_fun_camera_test PROPERTIES
    LABELS "cpu;models;wan22")
endif()

gufo_extension_target(
  NAME wan22_tokenizer_test
  SOURCES ${PROJECT_SOURCE_DIR}/tests/models/wan22/tokenizer_test.cpp
  LINK_LIBRARIES gufo_wan22
)
if(TARGET wan22_tokenizer_test)
  add_test(NAME wan22_tokenizer_test COMMAND wan22_tokenizer_test)
  set_tests_properties(wan22_tokenizer_test PROPERTIES
    LABELS "cpu;models;wan22;external-model" SKIP_RETURN_CODE 77)
endif()

# GPU check (manual, needs the model): the Wan 2.2 VAE video encoder against
# a Diffusers reference (Fun Camera masked video), see the file header.
gufo_extension_target(
  NAME wan22_vae_video_check
  SOURCES ${PROJECT_SOURCE_DIR}/tests/models/wan22/vae_video_check.cpp
  LINK_LIBRARIES gufo_wan22_hip
)

# LongCat-Video-Avatar 1.6 test/run tool (written with AI assistance).
if(TARGET gufo_wan22_hip AND GUFO_LONGCAT_PROBE)
  add_executable(longcat_probe
    ${CMAKE_CURRENT_LIST_DIR}/longcat_probe.cpp)
  target_link_libraries(longcat_probe PRIVATE gufo_wan22_hip gufo_wan22 gufo_qwen3_asr gufo_platform hip::host roc::hipblaslt roc::rocblas)
  target_include_directories(longcat_probe PRIVATE ${PROJECT_SOURCE_DIR} ${GUFO_EXTENSION_BUILD_ROOT})
endif()
