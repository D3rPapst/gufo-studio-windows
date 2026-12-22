# Mel-Band RoFormer music source separation (vocals model
# huggingface.co/KimberleyJSN/melbandroformer, MIT; architecture after
# lucidrains BS-RoFormer, MIT) behind `gufo serve separate` (POST
# /v1/audio/separate). gufo-studio-windows: a library extension (no upstream
# capability for audio-to-audio yet); src/cli/serve/media links it directly.
# Reuses the voice isolator's STFT and CPU SGEMM / softmax kernels.
# Written with AI assistance (Claude Code).
gufo_extension_target(
  NAME gufo_music_separator
  SOURCES
    weights.cpp
    network_cpu.cpp
    separator.cpp
    wav_out.cpp
)

if(TARGET gufo_music_separator)
  target_include_directories(gufo_music_separator PUBLIC ${PROJECT_SOURCE_DIR})
  target_link_libraries(gufo_music_separator PUBLIC gufo_voice_isolator)
  find_package(OpenMP)
  if(OpenMP_CXX_FOUND)
    target_link_libraries(gufo_music_separator PRIVATE OpenMP::OpenMP_CXX)
  endif()

  if(ENGINE_ENABLE_HIP)
    target_sources(gufo_music_separator PRIVATE
      ${GUFO_EXTENSION_BUILD_ROOT}/network_hip.hip)
    target_compile_options(gufo_music_separator PRIVATE
      $<$<COMPILE_LANGUAGE:HIP>:-O3>)
    target_compile_definitions(gufo_music_separator PRIVATE
      GUFO_MUSIC_SEPARATOR_HIP=1)
    target_link_libraries(gufo_music_separator PUBLIC hip::host roc::rocblas)
  endif()

  if(BUILD_TESTING)
    # Parity against the PyTorch reference (make_fixtures.py) and, with the
    # converted checkpoint, a real-model chunk (GPU vs CPU with --device gpu);
    # skips (77) without GUFO_MUSIC_SEPARATOR_FIXTURES / _MODEL.
    add_executable(music_separator_golden_test
      ${PROJECT_SOURCE_DIR}/tests/models/music_separator/golden_test.cpp)
    target_link_libraries(music_separator_golden_test PRIVATE
      gufo_music_separator)
    add_test(NAME music_separator_golden_test
      COMMAND music_separator_golden_test)
    set_tests_properties(music_separator_golden_test PROPERTIES
      LABELS "cpu;models;music_separator" TIMEOUT 600 SKIP_RETURN_CODE 77)
    # Separate one file without the server (measurements, GPU check).
    add_executable(music_separator_run
      ${PROJECT_SOURCE_DIR}/tests/models/music_separator/run_tool.cpp)
    target_link_libraries(music_separator_run PRIVATE gufo_music_separator
      gufo_core)
  endif()
endif()