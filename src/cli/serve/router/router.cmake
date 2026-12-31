# gufo-studio-windows router (`gufo router`): preset-driven model switching,
# remote placement, memory guard, jobs and the ComfyUI adapter in front of
# `gufo serve` workers. Not part of upstream gufo; included once from the top
# CMakeLists.txt after the `gufo` executable is defined.

# 1 when the build carries the fork-only `gufo serve omni` (Qwen3-Omni
# captioner, src/cli/serve/media, HIP only); without it the router rejects
# local omni sections (a [remote/<id>] with modality = omni still works).
# music, foley and upscale are back since Wave C. A plain variable, not an
# option, so build trees that cached the old OFF default follow it too.
if (ENGINE_ENABLE_HIP)
  set(GUFO_ROUTER_FORK_SERVE ON)
else()
  set(GUFO_ROUTER_FORK_SERVE OFF)
endif()

add_library(gufo_router STATIC
  src/cli/serve/router/auth.cpp
  src/cli/serve/router/chats.cpp
  src/cli/serve/router/comfy_adapter.cpp
  src/cli/serve/router/comfy_graph.cpp
  src/cli/serve/router/comfy_image_models.cpp
  src/cli/serve/router/comfy_node_info.cpp
  src/cli/serve/router/cpu_pool.cpp
  src/cli/serve/router/download.cpp
  src/cli/serve/router/einrichtung.cpp
  src/cli/serve/router/figuren.cpp
  src/cli/serve/router/figuren_ccip.cpp
  src/cli/serve/router/job_files.cpp
  src/cli/serve/router/jobs.cpp
  src/cli/serve/router/mcp.cpp
  src/cli/serve/router/model_paths.cpp
  src/cli/serve/router/names.cpp
  src/cli/serve/router/ollama.cpp
  src/cli/serve/router/preset.cpp
  src/cli/serve/router/proxy.cpp
  src/cli/serve/router/registry.cpp
  src/cli/serve/router/remote.cpp
  src/cli/serve/router/memory.cpp
  src/cli/serve/router/residency.cpp
  src/cli/serve/router/rgba_image.cpp
  src/cli/serve/router/router.cpp
  src/cli/serve/router/selbsttest.cpp
  src/cli/serve/router/translate.cpp
  src/cli/serve/router/video_seam.cpp
  src/cli/serve/router/vision.cpp
  src/cli/serve/router/vision_chat.cpp
  src/cli/serve/router/vision_fingers.cpp
  src/cli/serve/router/vision_persons.cpp
  src/cli/serve/router/vision_wd14.cpp
  src/cli/serve/router/ws_relay.cpp
  src/cli/serve/serve_options.cpp
)
# Router workers: fork/exec on Linux, CreateProcessW in a kill-on-close job on
# Windows.
if (WIN32)
  target_sources(gufo_router PRIVATE src/cli/serve/router/workers_win32.cpp
                                     src/cli/serve/router/memory_win32.cpp)
  target_link_libraries(gufo_router PRIVATE dxgi pdh)
else()
  target_sources(gufo_router PRIVATE src/cli/serve/router/workers.cpp
                                     src/cli/serve/router/memory_posix.cpp)
endif()
target_compile_definitions(gufo_router PUBLIC
  GUFO_ROUTER_FORK_SERVE=$<BOOL:${GUFO_ROUTER_FORK_SERVE}>)
# The MCP endpoint reports the build's version as serverInfo.version (the
# macros are otherwise defined for the `gufo` executable only).
set_source_files_properties(src/cli/serve/router/mcp.cpp PROPERTIES
  COMPILE_DEFINITIONS
  "GUFO_RELEASE_VERSION=\"${GUFO_RELEASE_VERSION}\";GUFO_REVISION=\"${GUFO_REVISION}\"")
target_link_libraries(gufo_router PUBLIC gufo_http gufo_core)
target_link_libraries(gufo PRIVATE gufo_router)

if (BUILD_TESTING)
  # This file is included before the top-level `add_compile_options(-UNDEBUG)`
  # for tests, so the router tests turn their assertions back on themselves.
  if (CMAKE_CXX_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC")
    set(gufo_router_test_undebug /UNDEBUG)
  else()
    set(gufo_router_test_undebug -UNDEBUG)
  endif()

  add_test(NAME gufo_router_help COMMAND gufo router --help)
  set_tests_properties(gufo_router_help PROPERTIES
    LABELS "cpu;server;cli"
    PASS_REGULAR_EXPRESSION "\\[llm/<model-id>\\]")

  # Portable router unit tests (no model, no GPU).
  foreach (router_test IN ITEMS
      router_preset_test router_registry_test router_memory_test
      router_names_test router_figuren_test router_proxy_remote_test
      router_jobs_test router_pool_test router_figuren_ccip_endpoint_test
      router_auth_test router_mcp_test router_einrichtung_test
      router_vision_test router_proxy_stream_end_test router_comfy_busy_test
      router_model_paths_test router_translate_test router_ollama_test
      router_proxy_login_test router_account_delete_test)
    add_executable(${router_test} tests/cli/${router_test}.cpp)
    target_link_libraries(${router_test} PRIVATE gufo_router)
    target_compile_options(${router_test} PRIVATE ${gufo_router_test_undebug})
    add_test(NAME ${router_test} COMMAND ${router_test})
    set_tests_properties(${router_test} PROPERTIES LABELS "cpu;router"
      TIMEOUT 60)
  endforeach()
  # The setup assistant's test reads the real catalogue and templates and,
  # where python3 is found, compares against einrichtung/einrichten.py.
  target_compile_definitions(router_einrichtung_test PRIVATE
    GUFO_EINRICHTUNG_DIR="${PROJECT_SOURCE_DIR}/einrichtung")
  find_package(Python3 QUIET COMPONENTS Interpreter)
  if (Python3_EXECUTABLE)
    target_compile_definitions(router_einrichtung_test PRIVATE
      GUFO_PYTHON3="${Python3_EXECUTABLE}")
  endif()

  # A pool request against a fake partner, with `gufo router` as a child
  # process (14.11.: a dropped 503 with a body ended the router).
  add_executable(router_pool_relay_test tests/cli/router_pool_relay_test.cpp)
  target_link_libraries(router_pool_relay_test PRIVATE gufo_router)
  target_compile_options(router_pool_relay_test PRIVATE
    ${gufo_router_test_undebug})
  add_dependencies(router_pool_relay_test gufo)
  add_test(NAME router_pool_relay_test
    COMMAND router_pool_relay_test $<TARGET_FILE:gufo>)
  set_tests_properties(router_pool_relay_test PROPERTIES
    LABELS "cpu;router" TIMEOUT 90)

  # The partner refuses to load a pool model (2.2.33): local run, cooldown,
  # no second run of a create. `gufo router` against a fake partner.
  add_executable(router_pool_refused_test
    tests/cli/router_pool_refused_test.cpp)
  target_link_libraries(router_pool_refused_test PRIVATE gufo_router)
  target_compile_options(router_pool_refused_test PRIVATE
    ${gufo_router_test_undebug})
  add_dependencies(router_pool_refused_test gufo)
  add_test(NAME router_pool_refused_test
    COMMAND router_pool_refused_test $<TARGET_FILE:gufo>)
  set_tests_properties(router_pool_refused_test PROPERTIES
    LABELS "cpu;router" TIMEOUT 120)

  # A section's `env` / `env-unset` reach its worker only (2.2.34): `gufo
  # router` with two fake workers that report their environment.
  add_executable(router_worker_env_test tests/cli/router_worker_env_test.cpp)
  target_link_libraries(router_worker_env_test PRIVATE gufo_router)
  target_compile_options(router_worker_env_test PRIVATE
    ${gufo_router_test_undebug})
  add_dependencies(router_worker_env_test gufo)
  add_test(NAME router_worker_env_test
    COMMAND router_worker_env_test $<TARGET_FILE:gufo>)
  set_tests_properties(router_worker_env_test PROPERTIES
    LABELS "cpu;router" TIMEOUT 90)

  # Finished video/3D jobs answered from the job folder (2.2.13): the file
  # reader alone, then `gufo router` with users and a fake video worker.
  add_executable(router_job_files_test tests/cli/router_job_files_test.cpp)
  target_link_libraries(router_job_files_test PRIVATE gufo_router)
  target_compile_options(router_job_files_test PRIVATE
    ${gufo_router_test_undebug})
  add_dependencies(router_job_files_test gufo)
  add_test(NAME router_job_files_test
    COMMAND router_job_files_test $<TARGET_FILE:gufo>)
  set_tests_properties(router_job_files_test PROPERTIES
    LABELS "cpu;router" TIMEOUT 90)

  # A client that gives up on an image request (2.2.28): `gufo router` with
  # fake image workers and a fake pool partner.
  add_executable(router_client_abort_test tests/cli/router_client_abort_test.cpp)
  target_link_libraries(router_client_abort_test PRIVATE gufo_router)
  target_compile_options(router_client_abort_test PRIVATE
    ${gufo_router_test_undebug})
  add_dependencies(router_client_abort_test gufo)
  add_test(NAME router_client_abort_test
    COMMAND router_client_abort_test $<TARGET_FILE:gufo>)
  set_tests_properties(router_client_abort_test PROPERTIES
    LABELS "cpu;router" TIMEOUT 120)

  # Maintenance drain (2.1.8): two `gufo router` processes as pool partners.
  add_executable(router_pool_drain_test tests/cli/router_pool_drain_test.cpp)
  target_link_libraries(router_pool_drain_test PRIVATE gufo_router)
  target_compile_options(router_pool_drain_test PRIVATE
    ${gufo_router_test_undebug})
  add_dependencies(router_pool_drain_test gufo)
  add_test(NAME router_pool_drain_test
    COMMAND router_pool_drain_test $<TARGET_FILE:gufo>)
  set_tests_properties(router_pool_drain_test PROPERTIES
    LABELS "cpu;router" TIMEOUT 120)

  # The ComfyUI graph translator alone: no server library needed.
  foreach (router_test IN ITEMS router_comfy_graph_test
      router_comfy_control_test router_comfy_h3_test)
    add_executable(${router_test} tests/cli/${router_test}.cpp
      src/cli/serve/router/comfy_graph.cpp
      src/cli/serve/router/comfy_image_models.cpp
      src/cli/serve/router/comfy_node_info.cpp)
    target_include_directories(${router_test} PRIVATE ${PROJECT_SOURCE_DIR})
    target_compile_features(${router_test} PRIVATE cxx_std_20)
    target_compile_options(${router_test} PRIVATE ${gufo_router_test_undebug})
    add_test(NAME ${router_test} COMMAND ${router_test})
    set_tests_properties(${router_test} PROPERTIES LABELS "cpu;router"
      TIMEOUT 30)
  endforeach()

  # Seam smoothing of chained videos (2.2.16): CPU only, no ffmpeg.
  add_executable(router_video_seam_test tests/cli/router_video_seam_test.cpp
    src/cli/serve/router/video_seam.cpp)
  target_include_directories(router_video_seam_test PRIVATE ${PROJECT_SOURCE_DIR})
  target_compile_features(router_video_seam_test PRIVATE cxx_std_20)
  target_compile_options(router_video_seam_test PRIVATE ${gufo_router_test_undebug})
  add_test(NAME router_video_seam_test COMMAND router_video_seam_test)
  set_tests_properties(router_video_seam_test PROPERTIES LABELS "cpu;router"
    TIMEOUT 30)

  # The ComfyUI prompt limit (own + partner) and the adapter's pool wait
  # rules (2.2.6): header only.
  add_executable(router_comfy_parallel_test
    tests/cli/router_comfy_parallel_test.cpp)
  # Linked for the include paths of pool.hpp (preset, remote, json).
  target_link_libraries(router_comfy_parallel_test PRIVATE gufo_router)
  target_compile_options(router_comfy_parallel_test PRIVATE
    ${gufo_router_test_undebug})
  add_test(NAME router_comfy_parallel_test COMMAND router_comfy_parallel_test)
  set_tests_properties(router_comfy_parallel_test PROPERTIES
    LABELS "cpu;router" TIMEOUT 30)

  # POSIX sockets, fork and signals: Linux only.
  if (NOT WIN32)
    foreach (router_test IN ITEMS router_proxy_test router_workers_test
        router_ws_relay_test)
      add_executable(${router_test} tests/cli/${router_test}.cpp)
      target_link_libraries(${router_test} PRIVATE gufo_router)
      target_compile_options(${router_test} PRIVATE ${gufo_router_test_undebug})
    add_test(NAME ${router_test} COMMAND ${router_test})
      set_tests_properties(${router_test} PROPERTIES LABELS "cpu;router"
        TIMEOUT 30)
    endforeach()
  endif()
endif()

# CCIP figure check ("verfahren": "ccip" in POST /v1/figuren), CPU only; the
# library is the extensions-ours/ccip extension (gufo_ccip).
if (TARGET gufo_ccip)
  target_link_libraries(gufo_router PUBLIC gufo_ccip)
else()
  message(FATAL_ERROR "gufo router needs the ccip extension (GUFO_EXTENSION_DIRS with extensions-ours)")
endif()
if (BUILD_TESTING)
  add_executable(router_figuren_ccip_test tests/cli/router_figuren_ccip_test.cpp
    src/cli/serve/router/figuren_ccip.cpp)
  target_include_directories(router_figuren_ccip_test PRIVATE ${PROJECT_SOURCE_DIR})
  target_compile_features(router_figuren_ccip_test PRIVATE cxx_std_20)
  add_test(NAME router_figuren_ccip_test COMMAND router_figuren_ccip_test)
  set_tests_properties(router_figuren_ccip_test PROPERTIES LABELS "cpu;router"
    TIMEOUT 30)
endif()
