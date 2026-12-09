# Qwen family libraries (RFC step 5): small, acyclic, purpose-named layers that
# more than one Qwen extension needs, so no single family library becomes a
# second core. Every library directory owns a `library.json` manifest whose
# `depends` lists the sibling libraries it includes directly, and
# `tools/ci/check-extension-isolation.py --fail-on-family-graph` compares those
# declarations with the real include graph: an undeclared edge, an unused
# declaration, a cycle, an unassigned header or a family header reaching a model
# directory fails the repository gate.
#
# Layer order (each layer may use the ones above it, never a model):
#   control_tokens   header-only shared token spellings
#   draft_vocab      header-only speculative draft-head vocabulary rules
#   hip_common       header-only execution/attention policy, RoPE layout,
#                    recurrent state, GEMM routing, quant helpers, hooks
#   config           CPU-only GGUF configuration extraction
#   text             tokenizer + chat template
#   kernels          shared HIP operators (ENGINE_ENABLE_HIP only)
#   vision           vision encoder, image prompt, image cache
# Fork: clang-cl drops GCC-style options such as -ffast-math; upstream passes
# them as ${GUFO_CLANG_OPTION}<flag> (#1215/#1246), which the fork's top-level
# CMakeLists.txt lacks. The qwen4exp layers below (and the qwen4_35b_a3b
# extension) are written for these flags.
if(NOT DEFINED GUFO_CLANG_OPTION)
  if(CMAKE_CXX_COMPILER_ID STREQUAL "Clang"
      AND CMAKE_CXX_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC")
    set(GUFO_CLANG_OPTION "/clang:")
  else()
    set(GUFO_CLANG_OPTION "")
  endif()
endif()

add_subdirectory(control_tokens)
add_subdirectory(draft_vocab)
add_subdirectory(hip_common)
add_subdirectory(config)
add_subdirectory(text)
if (ENGINE_ENABLE_HIP)
  add_subdirectory(kernels)
  # Fork: upstream v0.41 qwen4exp layers (Qwen4-35B-A3B engine, #1614/#1660 ff.).
  add_subdirectory(qwen4exp_mmq)
endif()
add_subdirectory(vision)
add_subdirectory(qwen4exp_model)
if (ENGINE_ENABLE_HIP)
  add_subdirectory(qwen4exp_kernels)
endif()
add_subdirectory(qwen4exp_engine)
