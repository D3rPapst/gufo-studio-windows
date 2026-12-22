# gufo-studio-windows media parts without an upstream capability
# (proposal gufo-org/gufo#1066), kept together so each can become an
# extension once a capability exists:
#   - ACE-Step 1.5 XL turbo   `gufo serve music`   /v1/audio/music
#   - MMAudio large_44k_v2    `gufo serve foley`   /v1/audio/foley
#   - Real-ESRGAN             `gufo serve upscale` /v1/images/upscale and the
#                             "gufo.upscale" post-step of video jobs
#   - Kandinsky-ImageSR-2.0   further `gufo serve upscale --device gpu` model
#                             (images only)
#   - RIFE 4.7                the "gufo.interpolate" post-step of video jobs
#   - voice-isolator v1       `gufo serve isolate` /v1/audio/isolate
#   - Mel-Band RoFormer       `gufo serve separate` /v1/audio/separate
#   - Qwen3-Omni Captioner    `gufo serve omni`    /v1/chat/completions with
#                             one input_audio part (no upstream capability
#                             takes audio into text generation yet)
# The post-step core (video_postprocess.cpp) is part of gufo_http, because
# video_jobs runs it after any provider. Included once from the top
# CMakeLists.txt after the `gufo` executable is defined.
# Written with AI assistance (Claude Code).

# RIFE (src/models/rife) is a library extension, built with the extensions.
# ACE-Step (src/models/ace_step) is a library extension; yue2 links it.
# YuE2-3B songs (`gufo serve music --yue2`), on the ACE-Step stack.
add_subdirectory(src/models/yue2)
# ACE Music V1 Flash songs (`gufo serve music` with an ACE-Music-V1-Flash folder).
add_subdirectory(src/models/ace_music)
# MMAudio (src/models/mmaudio) is a library extension.
# Real-ESRGAN (src/models/realesrgan) is a library extension too; it
# declares GUFO_ENABLE_ONNXRUNTIME.
# Depth Anything V2, Grounding DINO, SAM (`gufo serve vision`, HIP only).
# (src/models/vision_dsg is a library extension.)
# Qwen3-Omni-30B-A3B-Captioner (`gufo serve omni`, HIP only).
# (src/models/qwen3_omni is a library extension.)
# Image -> 3D (`gufo serve objekt`): TripoSG, TRELLIS.2, Hi3D, Hunyuan3D-2.1 and the
# print-ready step come from the gufo3d library extension (3d-gufo-extension, add its folder
# to GUFO_EXTENSION_DIRS). The GPU runners in HIP builds, stubs that report the missing GPU
# path otherwise. The in-tree folders src/models/{triposg,trellis2,hi3d,hunyuan3d} and
# src/core/mesh are removed with this change.
if (NOT TARGET gufo3d_mesh_print)
  message(FATAL_ERROR "gufo serve objekt needs the gufo3d extension: add its folder to GUFO_EXTENSION_DIRS")
endif()
set(gufo_objekt_cpu gufo3d_mesh_print gufo3d_triposg_cpu gufo3d_trellis2_cpu gufo3d_hi3d_cpu
  gufo3d_hunyuan3d_cpu)
if (ENGINE_ENABLE_HIP)
  set(gufo_objekt_runners gufo3d_triposg gufo3d_trellis2 gufo3d_hi3d gufo3d_hunyuan3d)
else()
  set(gufo_objekt_runners gufo3d_runner_stubs)
endif()

add_library(gufo_media STATIC
  src/cli/serve/media/media_serve.cpp
  src/cli/serve/media/music_api.cpp
  src/cli/serve/media/yue2_api.cpp
  src/cli/serve/music_encode.cpp
  src/cli/serve/media/foley_api.cpp
  src/cli/serve/media/isolate_api.cpp
  src/cli/serve/media/separate_api.cpp
  src/cli/serve/media/omni_api.cpp
  src/cli/serve/media/png_fast.cpp
  src/cli/serve/media/upscale_api.cpp
  src/cli/serve/media/vision_api.cpp
  src/cli/serve/media/vision_backends.cpp
  src/cli/serve/media/objekt_service.cpp
  src/cli/serve/media/video_rife.cpp
  src/cli/serve/media/video_upscale.cpp
  src/cli/serve/media/zip_store.cpp
)
# png_fast.cpp deflates Real-ESRGAN results with zlib directly; zip_store.cpp
# takes its CRC-32 from zlib.
find_package(ZLIB REQUIRED)
target_link_libraries(gufo_media PUBLIC gufo_http gufo_core gufo_ace_step
  gufo_yue2 gufo_ace_music
  gufo_mmaudio gufo_rife gufo_realesrgan_cpu gufo_kandinsky_sr_cpu gufo_voice_isolator
  gufo_music_separator gufo_qwen_image_21 ${gufo_objekt_cpu} ${gufo_objekt_runners} PNG::PNG ZLIB::ZLIB)
# mp3 / m4a music results (src/cli/serve/music_encode.cpp) run this FFmpeg.
target_compile_definitions(gufo_media PRIVATE
  GUFO_FFMPEG_EXECUTABLE="${GUFO_FFMPEG_EXECUTABLE}")
if (ENGINE_ENABLE_HIP)
  target_link_libraries(gufo_media PUBLIC gufo_realesrgan gufo_kandinsky_sr)
  # ACE Music V1 Flash: the pipeline is HIP only (CPU builds leave it out).
  target_sources(gufo_media PRIVATE src/cli/serve/media/ace_music_api.cpp)
  target_compile_definitions(gufo_media PRIVATE GUFO_HAVE_ACE_MUSIC=1)
  # `gufo video-interpolate` / `gufo video-upscale` (HIP only).
  target_sources(gufo PRIVATE src/cli/video/video_interpolate.cpp
                              src/cli/video/video_upscale.cpp)
endif()
if (TARGET gufo_vision_dsg)
  target_link_libraries(gufo_media PUBLIC gufo_vision_dsg)
  target_compile_definitions(gufo_media PRIVATE GUFO_HAVE_VISION_DSG=1)
endif()
if (TARGET gufo_qwen3_omni)
  target_link_libraries(gufo_media PUBLIC gufo_qwen3_omni)
  target_compile_definitions(gufo_media PRIVATE GUFO_HAVE_QWEN3_OMNI=1)
endif()
target_link_libraries(gufo PRIVATE gufo_media)

if (BUILD_TESTING)
  # This file is included before the top-level `add_compile_options(-UNDEBUG)`
  # for tests, so the tests turn their assertions back on themselves.
  if (CMAKE_CXX_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC")
    set(gufo_media_test_undebug /UNDEBUG)
  else()
    set(gufo_media_test_undebug -UNDEBUG)
  endif()

  # Services without a model: request handling, PNG output, CPU-build
  # behaviour and the post-step command-line options.
  add_executable(media_services_test tests/cli/media_services_test.cpp)
  target_link_libraries(media_services_test PRIVATE gufo_media)
  target_compile_options(media_services_test PRIVATE ${gufo_media_test_undebug})
  add_test(NAME media_services_test COMMAND media_services_test)
  set_tests_properties(media_services_test PROPERTIES
    LABELS "cpu;server;media" TIMEOUT 60)

  # /v1/audio/isolate with a fake isolator: JSON and multipart input, rate
  # conversion, WAV / FLAC results (read back), background, async jobs and
  # errors; no model, no GPU.
  # Built from its own sources (not gufo_media) so it needs no other model.
  add_executable(isolate_api_test tests/cli/isolate_api_test.cpp
    src/cli/serve/media/isolate_api.cpp src/cli/serve/multipart.cpp)
  target_include_directories(isolate_api_test PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(isolate_api_test PRIVATE gufo_core gufo_voice_isolator)
  target_compile_options(isolate_api_test PRIVATE ${gufo_media_test_undebug})
  add_test(NAME isolate_api_test COMMAND isolate_api_test)
  set_tests_properties(isolate_api_test PROPERTIES
    LABELS "cpu;server;media;voice_isolator" TIMEOUT 60)

  # /v1/audio/separate with a fake separator: JSON and multipart input,
  # stem names and aliases, mono / stereo / rate conversion, instrumental =
  # mix - vocals, async jobs and errors; no model, no GPU.
  add_executable(separate_api_test tests/cli/separate_api_test.cpp
    src/cli/serve/media/separate_api.cpp src/cli/serve/multipart.cpp)
  target_include_directories(separate_api_test PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(separate_api_test PRIVATE gufo_core gufo_music_separator)
  target_compile_options(separate_api_test PRIVATE ${gufo_media_test_undebug})
  add_test(NAME separate_api_test COMMAND separate_api_test)
  set_tests_properties(separate_api_test PROPERTIES
    LABELS "cpu;server;media;music_separator" TIMEOUT 60)

  # gufo serve vision request handling with fake models (no GPU).
  add_executable(vision_api_test tests/cli/vision_api_test.cpp)
  target_link_libraries(vision_api_test PRIVATE gufo_media)
  target_compile_options(vision_api_test PRIVATE ${gufo_media_test_undebug})
  add_test(NAME vision_api_test COMMAND vision_api_test)
  set_tests_properties(vision_api_test PROPERTIES
    LABELS "cpu;server;media;vision" TIMEOUT 60)

  # gufo serve objekt with a fake runner: number range checks, DELETE while
  # a job runs (no model, no GPU). Built from objekt_service.cpp itself, so
  # the test needs no media / HIP libraries.
  add_executable(objekt_service_test tests/cli/objekt_service_test.cpp
    src/cli/serve/media/objekt_service.cpp)
  target_link_libraries(objekt_service_test PRIVATE gufo_qwen_image_21 gufo3d_mesh_print
    gufo3d_triposg_cpu)
  target_compile_options(objekt_service_test PRIVATE ${gufo_media_test_undebug})
  add_test(NAME objekt_service_test COMMAND objekt_service_test)
  set_tests_properties(objekt_service_test PROPERTIES
    LABELS "cpu;server;media" TIMEOUT 60)

  # /v1/audio/music response_format / bitrate_kbps parsing, the FFmpeg
  # argument list and a real mp3 transcode of a tiny WAV (skips without
  # ffmpeg); no model.
  add_executable(music_encode_test tests/cli/music_encode_test.cpp
    src/cli/serve/music_encode.cpp)
  target_include_directories(music_encode_test PRIVATE ${PROJECT_SOURCE_DIR})
  target_compile_features(music_encode_test PRIVATE cxx_std_20)
  target_compile_definitions(music_encode_test PRIVATE
    GUFO_FFMPEG_EXECUTABLE="${GUFO_FFMPEG_EXECUTABLE}")
  add_test(NAME music_encode_test COMMAND music_encode_test)
  set_tests_properties(music_encode_test PROPERTIES
    LABELS "cpu;server;api;music" TIMEOUT 120 SKIP_RETURN_CODE 77)

  # Live music preview helpers (/v1/audio/music/<id>/preview): the clean
  # estimate x0 = x_t - t * v, the window around the middle of the song,
  # the step rule and the mono 24 kHz WAV; no model, no GPU.
  add_executable(ace_step_preview_test tests/models/ace_step_preview_test.cpp
    src/models/ace_step/preview.cpp)
  target_include_directories(ace_step_preview_test PRIVATE
    ${PROJECT_SOURCE_DIR})
  target_compile_features(ace_step_preview_test PRIVATE cxx_std_20)
  target_compile_options(ace_step_preview_test PRIVATE ${gufo_media_test_undebug})
  add_test(NAME ace_step_preview_test COMMAND ace_step_preview_test)
  set_tests_properties(ace_step_preview_test PROPERTIES
    LABELS "cpu;server;api;music;preview" TIMEOUT 30)

  # ACE Music V1 Flash listening output (src/models/ace_music/output): the
  # -16 LUFS track gain and the oversampled soft clip, the music-token budget
  # and the RepeatGuard run rule (sampler); no model, no GPU.
  add_executable(ace_music_output_test tests/models/ace_music_output_test.cpp
    src/models/ace_music/output.cpp src/models/ace_music/sampler.cpp)
  target_include_directories(ace_music_output_test PRIVATE
    ${PROJECT_SOURCE_DIR})
  target_compile_features(ace_music_output_test PRIVATE cxx_std_20)
  target_compile_options(ace_music_output_test PRIVATE ${gufo_media_test_undebug})
  add_test(NAME ace_music_output_test COMMAND ace_music_output_test)
  set_tests_properties(ace_music_output_test PROPERTIES
    LABELS "cpu;server;api;music" TIMEOUT 120)

  # ACE-Step sampler mathematics (src/models/ace_step/sampler, audio_io):
  # timestep schedule, APG / CFG guidance, repaint masks, injection, blends,
  # waveform splice, task rules, WAV decoding and resampling; no model, no
  # GPU.
  add_executable(ace_step_sampler_test tests/models/ace_step_sampler_test.cpp
    src/models/ace_step/sampler.cpp src/models/ace_step/audio_io.cpp)
  target_include_directories(ace_step_sampler_test PRIVATE
    ${PROJECT_SOURCE_DIR})
  target_compile_features(ace_step_sampler_test PRIVATE cxx_std_20)
  target_compile_options(ace_step_sampler_test PRIVATE ${gufo_media_test_undebug})
  add_test(NAME ace_step_sampler_test COMMAND ace_step_sampler_test)
  set_tests_properties(ace_step_sampler_test PROPERTIES
    LABELS "cpu;server;api;music" TIMEOUT 60)
endif()
