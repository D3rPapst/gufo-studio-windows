# inworld voice-isolator v1 (Apache-2.0, huggingface.co/inworld/voice-isolator):
# speech isolation at 48 kHz behind `gufo serve isolate` (POST
# /v1/audio/isolate). gufo-studio-windows: a library extension (no upstream
# capability for audio-to-audio yet); src/cli/serve/media links it directly.
# Written with AI assistance (Claude Code).
#
# CPU: weights, STFT, WAV / FLAC writers, the network with OpenMP and its
# kernels (a portable 4-lane instance and an AVX-512 one picked at run
# time). HIP: the same network on the GPU with rocBLAS GEMMs and its own
# scan / small kernels.
gufo_extension_target(
  NAME gufo_voice_isolator
  SOURCES
    weights.cpp
    dsp.cpp
    cpu_kernels_generic.cpp
    network_cpu.cpp
    isolator.cpp
    audio_files.cpp
)

if(TARGET gufo_voice_isolator)
  target_include_directories(gufo_voice_isolator PUBLIC ${PROJECT_SOURCE_DIR})
  find_package(OpenMP)
  if(OpenMP_CXX_FOUND)
    target_link_libraries(gufo_voice_isolator PRIVATE OpenMP::OpenMP_CXX)
  endif()

  # The AVX-512 instance is its own file with its own flags; the generic
  # file calls it only after CPUID showed AVX-512F and FMA.
  if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(AMD64|x86_64|amd64)$")
    set(gufo_voice_isolator_avx512
      "${GUFO_EXTENSION_BUILD_ROOT}/cpu_kernels_avx512.cpp")
    target_sources(gufo_voice_isolator PRIVATE ${gufo_voice_isolator_avx512})
    if(CMAKE_CXX_COMPILER_ID STREQUAL "MSVC")
      set_source_files_properties(${gufo_voice_isolator_avx512}
        PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
    else()
      set_source_files_properties(${gufo_voice_isolator_avx512}
        PROPERTIES COMPILE_OPTIONS
        "-mavx512f;-mavx512dq;-mavx512vl;-mavx2;-mfma")
    endif()
    target_compile_definitions(gufo_voice_isolator PRIVATE
      GUFO_VOICE_ISOLATOR_AVX512=1)
  endif()

  if(ENGINE_ENABLE_HIP)
    target_sources(gufo_voice_isolator PRIVATE
      ${GUFO_EXTENSION_BUILD_ROOT}/network_hip.hip)
    target_compile_options(gufo_voice_isolator PRIVATE
      $<$<COMPILE_LANGUAGE:HIP>:-O3>)
    target_compile_definitions(gufo_voice_isolator PRIVATE
      GUFO_VOICE_ISOLATOR_HIP=1)
    target_link_libraries(gufo_voice_isolator PUBLIC hip::host roc::rocblas)
  endif()

  if(BUILD_TESTING)
    # CPU kernels (generic and AVX-512) against plain loops; no model.
    add_executable(voice_isolator_kernels_test
      ${PROJECT_SOURCE_DIR}/tests/models/voice_isolator/kernels_test.cpp)
    target_link_libraries(voice_isolator_kernels_test PRIVATE
      gufo_voice_isolator)
    add_test(NAME voice_isolator_kernels_test
      COMMAND voice_isolator_kernels_test)
    set_tests_properties(voice_isolator_kernels_test PROPERTIES
      LABELS "cpu;models;voice_isolator" TIMEOUT 120)
    # Golden parity against inworld's reference renders (offline_3s,
    # offline_11s); skips (77) without GUFO_VOICE_ISOLATOR_MODEL and
    # GUFO_VOICE_ISOLATOR_FIXTURES.
    add_executable(voice_isolator_golden_test
      ${PROJECT_SOURCE_DIR}/tests/models/voice_isolator/golden_test.cpp)
    target_link_libraries(voice_isolator_golden_test PRIVATE
      gufo_voice_isolator)
    add_test(NAME voice_isolator_golden_test
      COMMAND voice_isolator_golden_test)
    set_tests_properties(voice_isolator_golden_test PROPERTIES
      LABELS "cpu;models;voice_isolator" TIMEOUT 600 SKIP_RETURN_CODE 77)
  endif()
endif()
