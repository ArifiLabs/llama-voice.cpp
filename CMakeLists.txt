# SPDX-FileCopyrightText: 2026 Arifi Labs
# SPDX-License-Identifier: LicenseRef-MITNC-1.0

cmake_minimum_required(VERSION 3.22)
project(llama-voice LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(APPLE)
    option(LLAMA_VOICE_VULKAN "Enable ggml-vulkan GPU acceleration" OFF)
    option(LLAMA_VOICE_METAL  "Enable ggml-metal GPU acceleration on macOS" ON)
    option(LLAMA_VOICE_CUDA   "Enable ggml-cuda NVIDIA GPU acceleration" OFF)
else()
    option(LLAMA_VOICE_VULKAN "Enable ggml-vulkan GPU acceleration" ON)
    option(LLAMA_VOICE_METAL  "Enable ggml-metal GPU acceleration on macOS" OFF)
    option(LLAMA_VOICE_CUDA   "Enable ggml-cuda NVIDIA GPU acceleration" OFF)
endif()
option(LLAMA_VOICE_BUILD_TESTS "Build unit tests" ON)
option(LLAMA_VOICE_BUILD_BENCH "Build latency/RTF benchmarks" ON)
option(LLAMA_VOICE_GGML_BUILD_FROM_SOURCE "Build ggml from source via add_subdirectory instead of linking prebuilt libraries" OFF)
option(LLAMA_VOICE_GGML_AUTO_LATEST "Auto-advance cached staged ArifiLabs ggml library dir when a newer release exists" ON)
option(LLAMA_VOICE_PORTABLE_RELEASE "Use portable ISA + relative RPATH for redistributable release binaries" OFF)

# Locate ggml source/headers and optional prebuilt ArifiLabs staged libraries
set(_DEFAULT_GGML_DIR "")
if(DEFINED ENV{LLAMA_VOICE_GGML_DIR} AND EXISTS "$ENV{LLAMA_VOICE_GGML_DIR}/include/ggml.h")
    set(_DEFAULT_GGML_DIR "$ENV{LLAMA_VOICE_GGML_DIR}")
elseif(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../llama.cpp/source/ggml/include/ggml.h")
    set(_DEFAULT_GGML_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../llama.cpp/source/ggml")
elseif(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/third_party/ggml/include/ggml.h")
    set(_DEFAULT_GGML_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/ggml")
endif()

set(_DEFAULT_GGML_LIB_DIR "")
if(DEFINED ENV{LLAMA_VOICE_GGML_LIB_DIR} AND EXISTS "$ENV{LLAMA_VOICE_GGML_LIB_DIR}/libggml.so")
    set(_DEFAULT_GGML_LIB_DIR "$ENV{LLAMA_VOICE_GGML_LIB_DIR}")
elseif(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../../tools/llama.cpp/releases")
    file(GLOB _STAGED_GGML_LIBS LIST_DIRECTORIES FALSE
        "${CMAKE_CURRENT_SOURCE_DIR}/../../tools/llama.cpp/releases/*/libggml.so")
    set(_NEWEST_TS "0")
    foreach(_CAND_LIB IN LISTS _STAGED_GGML_LIBS)
        file(TIMESTAMP "${_CAND_LIB}" _CAND_TS "%s" UTC)
        if(_CAND_TS GREATER _NEWEST_TS)
            set(_NEWEST_TS "${_CAND_TS}")
            get_filename_component(_CAND_DIR "${_CAND_LIB}" DIRECTORY)
            get_filename_component(_DEFAULT_GGML_LIB_DIR "${_CAND_DIR}" REALPATH)
        endif()
    endforeach()
endif()

set(LLAMA_VOICE_GGML_DIR "${_DEFAULT_GGML_DIR}" CACHE PATH "Path to ggml source tree containing include/ggml.h")
set(LLAMA_VOICE_GGML_LIB_DIR "${_DEFAULT_GGML_LIB_DIR}" CACHE PATH "Path to prebuilt ggml shared libraries (libggml*.so)")

if(LLAMA_VOICE_GGML_AUTO_LATEST
   AND NOT DEFINED ENV{LLAMA_VOICE_GGML_LIB_DIR}
   AND _DEFAULT_GGML_LIB_DIR
   AND LLAMA_VOICE_GGML_LIB_DIR
   AND NOT "${LLAMA_VOICE_GGML_LIB_DIR}" STREQUAL "${_DEFAULT_GGML_LIB_DIR}")
    get_filename_component(_STAGED_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../tools/llama.cpp/releases" REALPATH)
    get_filename_component(_CACHED_LIB_REAL "${LLAMA_VOICE_GGML_LIB_DIR}" REALPATH)
    string(FIND "${_CACHED_LIB_REAL}" "${_STAGED_ROOT}" _IN_STAGED_ROOT)
    if(_IN_STAGED_ROOT EQUAL 0 AND EXISTS "${LLAMA_VOICE_GGML_LIB_DIR}/libggml.so")
        file(TIMESTAMP "${LLAMA_VOICE_GGML_LIB_DIR}/libggml.so" _CACHED_TS "%s" UTC)
        file(TIMESTAMP "${_DEFAULT_GGML_LIB_DIR}/libggml.so" _DEFAULT_TS "%s" UTC)
        if(_DEFAULT_TS GREATER _CACHED_TS OR NOT "${LLAMA_VOICE_GGML_LIB_DIR}" STREQUAL "${_DEFAULT_GGML_LIB_DIR}" AND _DEFAULT_TS EQUAL _CACHED_TS AND "${_CACHED_LIB_REAL}" STREQUAL "${_DEFAULT_GGML_LIB_DIR}")
            message(STATUS "llama-voice: auto-advancing staged ggml from ${LLAMA_VOICE_GGML_LIB_DIR} -> ${_DEFAULT_GGML_LIB_DIR}")
            set(LLAMA_VOICE_GGML_LIB_DIR "${_DEFAULT_GGML_LIB_DIR}" CACHE PATH "Path to prebuilt ggml shared libraries (libggml*.so)" FORCE)
        endif()
    endif()
endif()

if(NOT LLAMA_VOICE_GGML_DIR OR NOT EXISTS "${LLAMA_VOICE_GGML_DIR}/include/ggml.h")
    message(FATAL_ERROR "ggml headers not found. Set -DLLAMA_VOICE_GGML_DIR=/path/to/ggml")
endif()

add_library(llama_voice_ggml INTERFACE)

if(LLAMA_VOICE_GGML_BUILD_FROM_SOURCE OR NOT LLAMA_VOICE_GGML_LIB_DIR OR NOT EXISTS "${LLAMA_VOICE_GGML_LIB_DIR}/libggml.so")
    message(STATUS "llama-voice: building ggml from source at ${LLAMA_VOICE_GGML_DIR} (CUDA=${LLAMA_VOICE_CUDA}, VULKAN=${LLAMA_VOICE_VULKAN}, METAL=${LLAMA_VOICE_METAL})")
    set(GGML_CUDA   ${LLAMA_VOICE_CUDA}   CACHE BOOL "" FORCE)
    set(GGML_VULKAN ${LLAMA_VOICE_VULKAN} CACHE BOOL "" FORCE)
    set(GGML_METAL  ${LLAMA_VOICE_METAL}  CACHE BOOL "" FORCE)
    if(LLAMA_VOICE_METAL)
        set(GGML_METAL_EMBED_LIBRARY ON CACHE BOOL "" FORCE)
    endif()
    if(LLAMA_VOICE_PORTABLE_RELEASE)
        set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
        set(CMAKE_BUILD_WITH_INSTALL_RPATH ON)
        if(APPLE)
            set(CMAKE_INSTALL_RPATH "@executable_path")
        else()
            set(CMAKE_INSTALL_RPATH "$ORIGIN")
        endif()
        set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
        set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
    else()
        set(GGML_NATIVE ON CACHE BOOL "" FORCE)
    endif()
    set(GGML_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    set(GGML_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
    add_subdirectory("${LLAMA_VOICE_GGML_DIR}" "${CMAKE_CURRENT_BINARY_DIR}/ggml")
    target_link_libraries(llama_voice_ggml INTERFACE ggml)
    if(LLAMA_VOICE_CUDA)
        target_compile_definitions(llama_voice_ggml INTERFACE LLAMA_VOICE_USE_CUDA=1)
    endif()
    if(LLAMA_VOICE_VULKAN)
        target_compile_definitions(llama_voice_ggml INTERFACE LLAMA_VOICE_USE_VULKAN=1)
    endif()
    if(LLAMA_VOICE_METAL)
        target_compile_definitions(llama_voice_ggml INTERFACE LLAMA_VOICE_USE_METAL=1)
    endif()
else()
    message(STATUS "llama-voice: linking prebuilt ggml from ${LLAMA_VOICE_GGML_LIB_DIR} (headers: ${LLAMA_VOICE_GGML_DIR}/include)")

    find_library(GGML_LIB      NAMES ggml      PATHS "${LLAMA_VOICE_GGML_LIB_DIR}" NO_DEFAULT_PATH NO_CACHE REQUIRED)
    find_library(GGML_BASE_LIB NAMES ggml-base PATHS "${LLAMA_VOICE_GGML_LIB_DIR}" NO_DEFAULT_PATH NO_CACHE REQUIRED)
    find_library(GGML_CPU_LIB  NAMES ggml-cpu  PATHS "${LLAMA_VOICE_GGML_LIB_DIR}" NO_DEFAULT_PATH NO_CACHE REQUIRED)

    target_include_directories(llama_voice_ggml INTERFACE "${LLAMA_VOICE_GGML_DIR}/include")
    target_link_libraries(llama_voice_ggml INTERFACE
        "${GGML_LIB}"
        "${GGML_BASE_LIB}"
        "${GGML_CPU_LIB}"
    )

    if(LLAMA_VOICE_VULKAN)
        find_library(GGML_VULKAN_LIB NAMES ggml-vulkan PATHS "${LLAMA_VOICE_GGML_LIB_DIR}" NO_DEFAULT_PATH NO_CACHE REQUIRED)
        target_link_libraries(llama_voice_ggml INTERFACE "${GGML_VULKAN_LIB}")
        target_compile_definitions(llama_voice_ggml INTERFACE LLAMA_VOICE_USE_VULKAN=1)
    endif()

    if(LLAMA_VOICE_PORTABLE_RELEASE)
        set(CMAKE_BUILD_WITH_INSTALL_RPATH ON)
        set(CMAKE_INSTALL_RPATH "$ORIGIN")
    else()
        set(CMAKE_BUILD_RPATH "${LLAMA_VOICE_GGML_LIB_DIR}")
        set(CMAKE_INSTALL_RPATH "${LLAMA_VOICE_GGML_LIB_DIR}")
    endif()
endif()

# Phase 1: Native Studio DSP & Audio Core (zero external dependencies)
find_package(Threads REQUIRED)

add_library(llama_voice_dsp STATIC
    src/dsp/studio_fx.cpp
    src/dsp/stft_blend.cpp
    src/dsp/vad.cpp
    src/dsp/audio_codecs.cpp
    src/dsp/aec.cpp
    src/dsp/host_loopback.cpp
    src/dsp/agc.cpp
    src/dsp/beamformer.cpp
    src/dsp/dereverb.cpp
    src/dsp/mmse_lsa.cpp
)
target_include_directories(llama_voice_dsp PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_include_directories(llama_voice_dsp PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party
)
target_link_libraries(llama_voice_dsp PUBLIC Threads::Threads)
if(UNIX AND NOT APPLE)
    target_link_libraries(llama_voice_dsp PUBLIC ${CMAKE_DL_LIBS})
endif()
target_compile_options(llama_voice_dsp PRIVATE
    $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Wall -Wextra -Wpedantic -O3 -ffast-math>
    $<$<CXX_COMPILER_ID:MSVC>:/W3 /O2 /DNOMINMAX /D_CRT_SECURE_NO_WARNINGS>
)

# Phase 1 & 2: Neural Voice Models (ggml + ggml-vulkan)
add_library(llama_voice_models STATIC
    src/models/text_normalizer.cpp
    src/models/bpe_tokenizer.cpp
    src/models/voice_profile.cpp
    src/models/higgs_dac.cpp
    src/models/higgs_encoder.cpp
    src/models/reverb_tts.cpp
    src/models/moonshine_stt.cpp
    src/models/stt_pipeline.cpp
    src/models/kale_tts.cpp
    src/models/omni_bridge.cpp
    src/models/wakeword.cpp
    src/models/sidechat.cpp
    src/models/voice_isolator.cpp
    src/models/whisper_stt.cpp
    src/models/cohere_asr.cpp
    src/models/speaker_id.cpp
    src/models/kokoro_tts.cpp
    src/models/silero_vad.cpp
    src/models/dpdfnet.cpp
    src/models/sava.cpp
    src/models/srota_turn.cpp
    src/models/speech_restorer.cpp
    src/models/overtone.cpp
    src/models/ap_bwe.cpp
    src/models/nemotron_diarizer.cpp
    src/models/voxlock.cpp
    src/models/qwen3_tts.cpp
    src/models/edgein_omni.cpp
    src/models/breeze_tts.cpp
    src/models/gguf_quantize.cpp
    src/core/npu_backend.cpp
    src/utils/arifi_advisor.cpp
)
target_include_directories(llama_voice_models PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_link_libraries(llama_voice_models PUBLIC
    llama_voice_ggml
    llama_voice_dsp
)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
    if(LLAMA_VOICE_PORTABLE_RELEASE)
        target_compile_options(llama_voice_models PRIVATE
            $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Wall -Wextra -Wpedantic -O3 -march=x86-64-v3>
            $<$<CXX_COMPILER_ID:MSVC>:/W3 /O2 /arch:AVX2 /DNOMINMAX /D_CRT_SECURE_NO_WARNINGS>
        )
    else()
        target_compile_options(llama_voice_models PRIVATE
            $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Wall -Wextra -Wpedantic -O3 -march=native>
            $<$<CXX_COMPILER_ID:MSVC>:/W3 /O2 /arch:AVX2 /DNOMINMAX /D_CRT_SECURE_NO_WARNINGS>
        )
    endif()
else()
    target_compile_options(llama_voice_models PRIVATE
        $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Wall -Wextra -Wpedantic -O3>
        $<$<CXX_COMPILER_ID:MSVC>:/W3 /O2 /DNOMINMAX /D_CRT_SECURE_NO_WARNINGS>
    )
endif()

# Native C++20 CLI and Unified OpenAI + Wyoming Server
add_executable(llama-voice-cli src/cli/main.cpp)
target_link_libraries(llama-voice-cli PRIVATE llama_voice_models)
if(WIN32)
    target_link_libraries(llama-voice-cli PRIVATE psapi)
endif()
target_compile_options(llama-voice-cli PRIVATE
    $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Wall -Wextra -Wpedantic -O3>
    $<$<CXX_COMPILER_ID:MSVC>:/W3 /O2 /DNOMINMAX /D_CRT_SECURE_NO_WARNINGS>
)

add_executable(llama-voice-server src/server/main.cpp)
target_link_libraries(llama-voice-server PRIVATE llama_voice_models Threads::Threads)
if(WIN32)
    target_link_libraries(llama-voice-server PRIVATE ws2_32 psapi)
endif()
target_compile_options(llama-voice-server PRIVATE
    $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Wall -Wextra -Wpedantic -O3>
    $<$<CXX_COMPILER_ID:MSVC>:/W3 /O2 /DNOMINMAX /D_CRT_SECURE_NO_WARNINGS>
)

# Native C++20 Push-to-Talk & One-Shot Desktop Dictation utility (zero Python)
add_executable(llama-voice-dictate src/dictate/main.cpp)
target_link_libraries(llama-voice-dictate PRIVATE llama_voice_models)
if(WIN32)
    target_link_libraries(llama-voice-dictate PRIVATE ws2_32 psapi)
endif()
target_compile_options(llama-voice-dictate PRIVATE
    $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Wall -Wextra -Wpedantic -O3>
    $<$<CXX_COMPILER_ID:MSVC>:/W3 /O2 /DNOMINMAX /D_CRT_SECURE_NO_WARNINGS>
)

if(LLAMA_VOICE_BUILD_TESTS)
    enable_testing()

    add_executable(test_studio_fx tests/test_studio_fx.cpp)
    target_link_libraries(test_studio_fx PRIVATE llama_voice_dsp)
    add_test(NAME test_studio_fx COMMAND test_studio_fx)

    add_executable(test_stft_blend tests/test_stft_blend.cpp)
    target_link_libraries(test_stft_blend PRIVATE llama_voice_dsp)
    add_test(NAME test_stft_blend COMMAND test_stft_blend)

    add_executable(test_aec tests/test_aec.cpp)
    target_link_libraries(test_aec PRIVATE llama_voice_dsp)
    add_test(NAME test_aec COMMAND test_aec)

    add_executable(test_agc tests/test_agc.cpp)
    target_link_libraries(test_agc PRIVATE llama_voice_dsp)
    add_test(NAME test_agc COMMAND test_agc)

    add_executable(test_beamformer tests/test_beamformer.cpp)
    target_link_libraries(test_beamformer PRIVATE llama_voice_dsp)
    add_test(NAME test_beamformer COMMAND test_beamformer)

    add_executable(test_dereverb tests/test_dereverb.cpp)
    target_link_libraries(test_dereverb PRIVATE llama_voice_dsp)
    add_test(NAME test_dereverb COMMAND test_dereverb)

    add_executable(test_audio_snr tests/test_audio_snr.cpp)
    target_link_libraries(test_audio_snr PRIVATE llama_voice_dsp)
    add_test(NAME test_audio_snr COMMAND test_audio_snr)

    add_executable(test_mmse_lsa tests/test_mmse_lsa.cpp)
    target_link_libraries(test_mmse_lsa PRIVATE llama_voice_dsp)
    add_test(NAME test_mmse_lsa COMMAND test_mmse_lsa)

    add_executable(test_text_normalizer tests/test_text_normalizer.cpp)
    target_link_libraries(test_text_normalizer PRIVATE llama_voice_models)
    add_test(NAME test_text_normalizer COMMAND test_text_normalizer)

    add_executable(test_stream_chunker tests/test_stream_chunker.cpp)
    target_include_directories(test_stream_chunker PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME test_stream_chunker COMMAND test_stream_chunker)

    add_executable(test_wyoming_eos tests/test_wyoming_eos.cpp)
    target_include_directories(test_wyoming_eos PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_compile_options(test_wyoming_eos PRIVATE
        $<$<CXX_COMPILER_ID:GNU,Clang>:-Wall -Wextra -Wpedantic -O3>
        $<$<CXX_COMPILER_ID:MSVC>:/W3 /O2 /DNOMINMAX /D_CRT_SECURE_NO_WARNINGS>
    )
    add_test(NAME test_wyoming_eos COMMAND test_wyoming_eos)

    add_executable(test_turn_controller tests/test_turn_controller.cpp)
    target_include_directories(test_turn_controller PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_compile_options(test_turn_controller PRIVATE
        $<$<CXX_COMPILER_ID:GNU,Clang>:-Wall -Wextra -Wpedantic -O3>
        $<$<CXX_COMPILER_ID:MSVC>:/W3 /O2 /DNOMINMAX /D_CRT_SECURE_NO_WARNINGS>
    )
    add_test(NAME test_turn_controller COMMAND test_turn_controller)

    add_executable(test_live_diarize tests/test_live_diarize.cpp)
    target_include_directories(test_live_diarize PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_compile_options(test_live_diarize PRIVATE
        $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Wall -Wextra -Wpedantic -O3>
        $<$<CXX_COMPILER_ID:MSVC>:/W3 /O2 /DNOMINMAX /D_CRT_SECURE_NO_WARNINGS>
    )
    add_test(NAME test_live_diarize COMMAND test_live_diarize)

    add_executable(test_server_helpers tests/test_server_helpers.cpp)
    target_include_directories(test_server_helpers PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_link_libraries(test_server_helpers PRIVATE Threads::Threads)
    if(WIN32)
        target_link_libraries(test_server_helpers PRIVATE ws2_32 psapi)
    endif()
    target_compile_options(test_server_helpers PRIVATE
        $<$<CXX_COMPILER_ID:GNU,Clang>:-Wall -Wextra -Wpedantic -O3>
        $<$<CXX_COMPILER_ID:MSVC>:/W3 /O2 /DNOMINMAX /D_CRT_SECURE_NO_WARNINGS>
    )
    add_test(NAME test_server_helpers COMMAND test_server_helpers)

    add_executable(test_ggml_vulkan tests/test_ggml_vulkan.cpp)
    target_link_libraries(test_ggml_vulkan PRIVATE llama_voice_ggml)
    target_compile_options(test_ggml_vulkan PRIVATE
        $<$<CXX_COMPILER_ID:GNU,Clang>:-Wall -Wextra -Wpedantic -O3>
        $<$<CXX_COMPILER_ID:MSVC>:/W3 /O2 /DNOMINMAX /D_CRT_SECURE_NO_WARNINGS>
    )
    add_test(NAME test_ggml_vulkan COMMAND test_ggml_vulkan)

    add_executable(test_higgs_dac tests/test_higgs_dac.cpp)
    target_link_libraries(test_higgs_dac PRIVATE llama_voice_models)
    target_compile_options(test_higgs_dac PRIVATE
        $<$<CXX_COMPILER_ID:GNU,Clang>:-Wall -Wextra -Wpedantic -O3>
        $<$<CXX_COMPILER_ID:MSVC>:/W3 /O2 /DNOMINMAX /D_CRT_SECURE_NO_WARNINGS>
    )
    add_test(NAME test_higgs_dac COMMAND test_higgs_dac)

    add_executable(test_reverb_tts tests/test_reverb_tts.cpp)
    target_link_libraries(test_reverb_tts PRIVATE llama_voice_models)
    if(WIN32)
        target_link_libraries(test_reverb_tts PRIVATE psapi)
    endif()
    target_compile_options(test_reverb_tts PRIVATE
        $<$<CXX_COMPILER_ID:GNU,Clang>:-Wall -Wextra -Wpedantic -O3>
        $<$<CXX_COMPILER_ID:MSVC>:/W3 /O2 /DNOMINMAX /D_CRT_SECURE_NO_WARNINGS>
    )
    add_test(NAME test_reverb_tts COMMAND test_reverb_tts)

    add_executable(test_moonshine_stt tests/test_moonshine_stt.cpp)
    target_link_libraries(test_moonshine_stt PRIVATE llama_voice_models)
    target_compile_options(test_moonshine_stt PRIVATE
        $<$<CXX_COMPILER_ID:GNU,Clang>:-Wall -Wextra -Wpedantic -O3>
        $<$<CXX_COMPILER_ID:MSVC>:/W3 /O2 /DNOMINMAX /D_CRT_SECURE_NO_WARNINGS>
    )
    add_test(NAME test_moonshine_stt COMMAND test_moonshine_stt)

    add_executable(test_kale_tts tests/test_kale_tts.cpp)
    target_link_libraries(test_kale_tts PRIVATE llama_voice_models)
    if(WIN32)
        target_link_libraries(test_kale_tts PRIVATE psapi)
    endif()
    target_compile_options(test_kale_tts PRIVATE
        $<$<CXX_COMPILER_ID:GNU,Clang>:-Wall -Wextra -Wpedantic -O3>
        $<$<CXX_COMPILER_ID:MSVC>:/W3 /O2 /DNOMINMAX /D_CRT_SECURE_NO_WARNINGS>
    )
    add_test(NAME test_kale_tts COMMAND test_kale_tts WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})

    add_executable(test_omni_bridge tests/test_omni_bridge.cpp)
    target_link_libraries(test_omni_bridge PRIVATE llama_voice_models)
    if(WIN32)
        target_link_libraries(test_omni_bridge PRIVATE psapi)
    endif()
    target_compile_options(test_omni_bridge PRIVATE
        $<$<CXX_COMPILER_ID:GNU,Clang>:-Wall -Wextra -Wpedantic -O3>
        $<$<CXX_COMPILER_ID:MSVC>:/W3 /O2 /DNOMINMAX /D_CRT_SECURE_NO_WARNINGS>
    )
    add_test(NAME test_omni_bridge COMMAND test_omni_bridge WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})

    add_executable(test_wakeword tests/test_wakeword.cpp)
    target_link_libraries(test_wakeword PRIVATE llama_voice_models)
    target_compile_options(test_wakeword PRIVATE
        $<$<CXX_COMPILER_ID:GNU,Clang>:-Wall -Wextra -Wpedantic -O3>
        $<$<CXX_COMPILER_ID:MSVC>:/W3 /O2 /DNOMINMAX /D_CRT_SECURE_NO_WARNINGS>
    )
    add_test(NAME test_wakeword COMMAND test_wakeword WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})

    add_executable(test_sidechat tests/test_sidechat.cpp)
    target_link_libraries(test_sidechat PRIVATE llama_voice_models)
    if(WIN32)
        target_link_libraries(test_sidechat PRIVATE psapi)
    endif()
    target_compile_options(test_sidechat PRIVATE
        $<$<CXX_COMPILER_ID:GNU,Clang>:-Wall -Wextra -Wpedantic -O3>
        $<$<CXX_COMPILER_ID:MSVC>:/W3 /O2 /DNOMINMAX /D_CRT_SECURE_NO_WARNINGS>
    )
    add_test(NAME test_sidechat COMMAND test_sidechat WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})

    add_executable(test_higgs_encoder tests/test_higgs_encoder.cpp)
    target_link_libraries(test_higgs_encoder PRIVATE llama_voice_models)
    target_compile_options(test_higgs_encoder PRIVATE
        $<$<CXX_COMPILER_ID:GNU,Clang>:-Wall -Wextra -Wpedantic -O3>
        $<$<CXX_COMPILER_ID:MSVC>:/W3 /O2 /DNOMINMAX /D_CRT_SECURE_NO_WARNINGS>
    )
    add_test(NAME test_higgs_encoder COMMAND test_higgs_encoder WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})

    add_executable(test_websocket tests/test_websocket.cpp)
    target_include_directories(test_websocket PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_compile_options(test_websocket PRIVATE
        $<$<CXX_COMPILER_ID:GNU,Clang>:-Wall -Wextra -Wpedantic -O3>
        $<$<CXX_COMPILER_ID:MSVC>:/W3 /O2 /DNOMINMAX /D_CRT_SECURE_NO_WARNINGS>
    )
    add_test(NAME test_websocket COMMAND test_websocket)

    add_executable(test_voice_isolator tests/test_voice_isolator.cpp)
    target_link_libraries(test_voice_isolator PRIVATE llama_voice_models)
    target_compile_options(test_voice_isolator PRIVATE
        $<$<CXX_COMPILER_ID:GNU,Clang>:-Wall -Wextra -Wpedantic -O3>
        $<$<CXX_COMPILER_ID:MSVC>:/W3 /O2 /DNOMINMAX /D_CRT_SECURE_NO_WARNINGS>
    )
    add_test(NAME test_voice_isolator COMMAND test_voice_isolator WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})

    add_executable(test_audio_codecs tests/test_audio_codecs.cpp)
    target_link_libraries(test_audio_codecs PRIVATE llama_voice_dsp)
    target_compile_options(test_audio_codecs PRIVATE
        $<$<CXX_COMPILER_ID:GNU,Clang>:-Wall -Wextra -Wpedantic -O3>
        $<$<CXX_COMPILER_ID:MSVC>:/W3 /O2 /DNOMINMAX /D_CRT_SECURE_NO_WARNINGS>
    )
    add_test(NAME test_audio_codecs COMMAND test_audio_codecs)

    add_executable(test_whisper_stt tests/test_whisper_stt.cpp)
    target_link_libraries(test_whisper_stt PRIVATE llama_voice_models)
    target_compile_options(test_whisper_stt PRIVATE
        $<$<CXX_COMPILER_ID:GNU,Clang>:-Wall -Wextra -Wpedantic -O3>
        $<$<CXX_COMPILER_ID:MSVC>:/W3 /O2 /DNOMINMAX /D_CRT_SECURE_NO_WARNINGS>
    )
    add_test(NAME test_whisper_stt COMMAND test_whisper_stt WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})

    add_executable(test_speaker_id tests/test_speaker_id.cpp)
    target_link_libraries(test_speaker_id PRIVATE llama_voice_models)
    target_compile_options(test_speaker_id PRIVATE
        $<$<CXX_COMPILER_ID:GNU,Clang>:-Wall -Wextra -Wpedantic -O3>
        $<$<CXX_COMPILER_ID:MSVC>:/W3 /O2 /DNOMINMAX /D_CRT_SECURE_NO_WARNINGS>
    )
    add_test(NAME test_speaker_id COMMAND test_speaker_id WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})

    add_executable(test_kokoro_tts tests/test_kokoro_tts.cpp)
    target_link_libraries(test_kokoro_tts PRIVATE llama_voice_models)
    target_compile_options(test_kokoro_tts PRIVATE
        $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Wall -Wextra -Wpedantic -O3>
        $<$<CXX_COMPILER_ID:MSVC>:/W3 /O2 /DNOMINMAX /D_CRT_SECURE_NO_WARNINGS>
    )
    add_test(NAME test_kokoro_tts COMMAND test_kokoro_tts WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})

    add_executable(test_silero_vad tests/test_silero_vad.cpp)
    target_link_libraries(test_silero_vad PRIVATE llama_voice_models)
    target_compile_options(test_silero_vad PRIVATE
        $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Wall -Wextra -Wpedantic -O3>
        $<$<CXX_COMPILER_ID:MSVC>:/W3 /O2 /DNOMINMAX /D_CRT_SECURE_NO_WARNINGS>
    )
    add_test(NAME test_silero_vad COMMAND test_silero_vad WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})

    add_executable(test_dpdfnet tests/test_dpdfnet.cpp)
    target_link_libraries(test_dpdfnet PRIVATE llama_voice_models)
    target_compile_options(test_dpdfnet PRIVATE
        $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Wall -Wextra -Wpedantic -O3>
        $<$<CXX_COMPILER_ID:MSVC>:/W3 /O2 /DNOMINMAX /D_CRT_SECURE_NO_WARNINGS>
    )
    add_test(NAME test_dpdfnet COMMAND test_dpdfnet WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})

    add_executable(test_gguf_quantize tests/test_gguf_quantize.cpp)
    target_link_libraries(test_gguf_quantize PRIVATE llama_voice_models)
    target_compile_options(test_gguf_quantize PRIVATE
        $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Wall -Wextra -Wpedantic -O3>
        $<$<CXX_COMPILER_ID:MSVC>:/W3 /O2 /DNOMINMAX /D_CRT_SECURE_NO_WARNINGS>
    )
    add_test(NAME test_gguf_quantize COMMAND test_gguf_quantize WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})

    add_executable(test_cohere_asr tests/test_cohere_asr.cpp)
    target_link_libraries(test_cohere_asr PRIVATE llama_voice_models)
    target_compile_options(test_cohere_asr PRIVATE
        $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Wall -Wextra -Wpedantic -O3>
        $<$<CXX_COMPILER_ID:MSVC>:/W3 /O2 /DNOMINMAX /D_CRT_SECURE_NO_WARNINGS>
    )
    add_test(NAME test_cohere_asr COMMAND test_cohere_asr WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})

    add_executable(test_cohere_streaming tests/test_cohere_streaming.cpp)
    target_link_libraries(test_cohere_streaming PRIVATE llama_voice_models)
    target_compile_options(test_cohere_streaming PRIVATE
        $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Wall -Wextra -Wpedantic -O3>
        $<$<CXX_COMPILER_ID:MSVC>:/W3 /O2 /DNOMINMAX /D_CRT_SECURE_NO_WARNINGS>
    )
    add_test(NAME test_cohere_streaming COMMAND test_cohere_streaming WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})

    add_executable(test_voice_directives tests/test_voice_directives.cpp)
    target_link_libraries(test_voice_directives PRIVATE llama_voice_models)
    target_compile_options(test_voice_directives PRIVATE
        $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Wall -Wextra -Wpedantic -O3>
        $<$<CXX_COMPILER_ID:MSVC>:/W3 /O2 /DNOMINMAX /D_CRT_SECURE_NO_WARNINGS>
    )
    add_test(NAME test_voice_directives COMMAND test_voice_directives WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})

    add_executable(test_srota_turn tests/test_srota_turn.cpp)
    target_link_libraries(test_srota_turn PRIVATE llama_voice_models)
    target_compile_options(test_srota_turn PRIVATE
        $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Wall -Wextra -Wpedantic -O3>
        $<$<CXX_COMPILER_ID:MSVC>:/W3 /O2 /DNOMINMAX /D_CRT_SECURE_NO_WARNINGS>
    )
    add_test(NAME test_srota_turn COMMAND test_srota_turn WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})

    add_executable(test_speech_restorer tests/test_speech_restorer.cpp)
    target_link_libraries(test_speech_restorer PRIVATE llama_voice_models)
    target_compile_options(test_speech_restorer PRIVATE
        $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Wall -Wextra -Wpedantic -O3>
        $<$<CXX_COMPILER_ID:MSVC>:/W3 /O2 /DNOMINMAX /D_CRT_SECURE_NO_WARNINGS>
    )
    add_test(NAME test_speech_restorer COMMAND test_speech_restorer WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})

    add_executable(test_npu_backend tests/test_npu_backend.cpp)
    target_link_libraries(test_npu_backend PRIVATE llama_voice_models)
    target_compile_options(test_npu_backend PRIVATE
        $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Wall -Wextra -Wpedantic -O3>
        $<$<CXX_COMPILER_ID:MSVC>:/W3 /O2 /DNOMINMAX /D_CRT_SECURE_NO_WARNINGS>
    )
    add_test(NAME test_npu_backend COMMAND test_npu_backend WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})

    add_executable(test_nemotron_diarizer tests/test_nemotron_diarizer.cpp)
    target_link_libraries(test_nemotron_diarizer PRIVATE llama_voice_models)
    target_compile_options(test_nemotron_diarizer PRIVATE
        $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Wall -Wextra -Wpedantic -O3>
        $<$<CXX_COMPILER_ID:MSVC>:/W3 /O2 /DNOMINMAX /D_CRT_SECURE_NO_WARNINGS>
    )
    add_test(NAME test_nemotron_diarizer COMMAND test_nemotron_diarizer WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})

    add_executable(test_voxlock tests/test_voxlock.cpp)
    target_link_libraries(test_voxlock PRIVATE llama_voice_models)
    target_compile_options(test_voxlock PRIVATE
        $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Wall -Wextra -Wpedantic -O3>
        $<$<CXX_COMPILER_ID:MSVC>:/W3 /O2 /DNOMINMAX /D_CRT_SECURE_NO_WARNINGS>
    )
    add_test(NAME test_voxlock COMMAND test_voxlock WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})

    add_executable(test_qwen3_tts tests/test_qwen3_tts.cpp)
    target_link_libraries(test_qwen3_tts PRIVATE llama_voice_models)
    target_compile_options(test_qwen3_tts PRIVATE
        $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Wall -Wextra -Wpedantic -O3>
        $<$<CXX_COMPILER_ID:MSVC>:/W3 /O2 /DNOMINMAX /D_CRT_SECURE_NO_WARNINGS>
    )
    add_test(NAME test_qwen3_tts COMMAND test_qwen3_tts WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})

    add_executable(test_edgein_omni tests/test_edgein_omni.cpp)
    target_link_libraries(test_edgein_omni PRIVATE llama_voice_models)
    target_compile_options(test_edgein_omni PRIVATE
        $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Wall -Wextra -Wpedantic -O3>
        $<$<CXX_COMPILER_ID:MSVC>:/W3 /O2 /DNOMINMAX /D_CRT_SECURE_NO_WARNINGS>
    )
    add_test(NAME test_edgein_omni COMMAND test_edgein_omni WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})

    add_executable(test_breeze_tts tests/test_breeze_tts.cpp)
    target_link_libraries(test_breeze_tts PRIVATE llama_voice_models)
    target_compile_options(test_breeze_tts PRIVATE
        $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Wall -Wextra -Wpedantic -O3>
        $<$<CXX_COMPILER_ID:MSVC>:/W3 /O2 /DNOMINMAX /D_CRT_SECURE_NO_WARNINGS>
    )
    add_test(NAME test_breeze_tts COMMAND test_breeze_tts WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})

    add_executable(test_overtone tests/test_overtone.cpp)
    target_link_libraries(test_overtone PRIVATE llama_voice_models)
    target_compile_options(test_overtone PRIVATE
        $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Wall -Wextra -Wpedantic -O3>
        $<$<CXX_COMPILER_ID:MSVC>:/W3 /O2 /DNOMINMAX /D_CRT_SECURE_NO_WARNINGS>
    )
    add_test(NAME test_overtone COMMAND test_overtone WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})

    add_executable(test_ap_bwe tests/test_ap_bwe.cpp)
    target_link_libraries(test_ap_bwe PRIVATE llama_voice_models)
    target_compile_options(test_ap_bwe PRIVATE
        $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Wall -Wextra -Wpedantic -O3>
        $<$<CXX_COMPILER_ID:MSVC>:/W3 /O2 /DNOMINMAX /D_CRT_SECURE_NO_WARNINGS>
    )
    add_test(NAME test_ap_bwe COMMAND test_ap_bwe WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})

    add_executable(test_speaker_voiceprint tests/test_speaker_voiceprint.cpp)
    target_link_libraries(test_speaker_voiceprint PRIVATE llama_voice_models)
    target_compile_options(test_speaker_voiceprint PRIVATE
        $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Wall -Wextra -Wpedantic -O3>
        $<$<CXX_COMPILER_ID:MSVC>:/W3 /O2 /DNOMINMAX /D_CRT_SECURE_NO_WARNINGS>
    )
    add_test(NAME test_speaker_voiceprint COMMAND test_speaker_voiceprint WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})

    add_executable(test_sava tests/test_sava.cpp)
    target_link_libraries(test_sava PRIVATE llama_voice_models)
    target_compile_options(test_sava PRIVATE
        $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Wall -Wextra -Wpedantic -O3>
        $<$<CXX_COMPILER_ID:MSVC>:/W3 /O2 /DNOMINMAX /D_CRT_SECURE_NO_WARNINGS>
    )
    add_test(NAME test_sava COMMAND test_sava WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})

    add_executable(test_arifi_advisor tests/test_arifi_advisor.cpp)
    target_link_libraries(test_arifi_advisor PRIVATE llama_voice_models)
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
        if(LLAMA_VOICE_PORTABLE_RELEASE)
            target_compile_options(test_arifi_advisor PRIVATE
                $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Wall -Wextra -Wpedantic -O3 -march=x86-64-v3>
                $<$<CXX_COMPILER_ID:MSVC>:/W3 /O2 /arch:AVX2 /DNOMINMAX /D_CRT_SECURE_NO_WARNINGS>
            )
        else()
            target_compile_options(test_arifi_advisor PRIVATE
                $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Wall -Wextra -Wpedantic -O3 -march=native>
                $<$<CXX_COMPILER_ID:MSVC>:/W3 /O2 /arch:AVX2 /DNOMINMAX /D_CRT_SECURE_NO_WARNINGS>
            )
        endif()
    else()
        target_compile_options(test_arifi_advisor PRIVATE
            $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Wall -Wextra -Wpedantic -O3>
            $<$<CXX_COMPILER_ID:MSVC>:/W3 /O2 /DNOMINMAX /D_CRT_SECURE_NO_WARNINGS>
        )
    endif()
    add_test(NAME test_arifi_advisor COMMAND test_arifi_advisor WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
endif()
