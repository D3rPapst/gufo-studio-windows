# ACE Music V1 Flash (ACE-Music/ACE-Music-V1-Flash, songs with vocals): the
# Qwen3.5 tokenizers, prompt contract and samplers (CPU), the looped language
# model, the DiT with its text encoders and the spectral audio decoder (HIP;
# GEMMs through hipBLASLt, SafetensorsFile and small helpers from ace_step).
# Weights: ACE Music v1 Flash Community License (docs/models/ace-music.md).
# gufo-studio-windows only; added from src/cli/serve/media/media.cmake.
# Written with AI assistance (Claude Code).
add_library(gufo_ace_music STATIC EXCLUDE_FROM_ALL tokenizer.cpp sampler.cpp
  output.cpp)
target_include_directories(gufo_ace_music PUBLIC ${PROJECT_SOURCE_DIR})
target_link_libraries(gufo_ace_music PUBLIC gufo_ace_step gufo_qwen_text ICU::i18n)

if (ENGINE_ENABLE_HIP)
  target_sources(gufo_ace_music PRIVATE kernels.hip gemm.cpp tower.cpp lm.cpp
    dit.cpp decoder.cpp pipeline.cpp)
  target_compile_options(gufo_ace_music PRIVATE
    $<$<COMPILE_LANGUAGE:HIP>:-O3;-ffp-contract=off>)
  target_link_libraries(gufo_ace_music PUBLIC gufo_platform hip::host
    roc::hipblaslt)

  add_executable(gufo-ace-music EXCLUDE_FROM_ALL check_main.cpp)
  set_target_properties(gufo-ace-music PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
  target_link_libraries(gufo-ace-music PRIVATE gufo_ace_music)
  gufo_stage_hip_runtime(gufo-ace-music)
endif()
