# Multi-stage Vulkan + AVX2/x86-64-v3 Docker image for llama-voice.cpp
# Works on AMD, Intel, and NVIDIA GPUs via Vulkan (pass --device /dev/dri), or pure CPU fallback.
FROM ubuntu:24.04 AS builder

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential cmake ninja-build git ca-certificates \
        libvulkan-dev glslc spirv-headers \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /src
COPY . /src/llama-voice.cpp

# Fetch sparse ggml source from sister repo ArifiLabs/llama.cpp (pinned to v1.3.0-b13203)
RUN git clone --depth 1 --branch v1.3.0-b13203 --filter=blob:none --sparse https://github.com/ArifiLabs/llama.cpp.git /src/llama.cpp \
    && git -C /src/llama.cpp sparse-checkout set ggml

RUN cmake -S /src/llama-voice.cpp -B /build -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DLLAMA_VOICE_GGML_DIR=/src/llama.cpp/ggml \
        -DLLAMA_VOICE_GGML_BUILD_FROM_SOURCE=ON \
        -DLLAMA_VOICE_VULKAN=ON \
        -DLLAMA_VOICE_PORTABLE_RELEASE=ON \
        -DLLAMA_VOICE_BUILD_TESTS=OFF \
    && cmake --build /build -j"$(nproc)"

FROM ubuntu:24.04 AS runtime

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates curl libvulkan1 mesa-vulkan-drivers libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY --from=builder /build/llama-voice-cli /build/llama-voice-server /build/llama-voice-dictate /usr/local/bin/
COPY --from=builder /build/ggml/src/libggml*.so* /usr/local/lib/
RUN ldconfig

RUN mkdir -p /data/models /data/speakers
ENV LLAMA_VOICE_MODELS_DIR=/data/models
ENV LLAMA_VOICE_PROFILE=smart-home

EXPOSE 10208 10207

# By default, downloads the matching verified MIT/Apache-2.0 pack for LLAMA_VOICE_PROFILE
# (smart-home | smart-home-cpu | dictation | voice-chat | starter) and launches the server.
ENTRYPOINT ["/bin/sh", "-c", "\
  PROFILE=\"${LLAMA_VOICE_PROFILE:-smart-home}\"; \
  case \"$PROFILE\" in \
    smart-home)     PACK=smart-home-pack;     SENTINEL=cohere-transcribe-2.0-nano-q5_0.gguf ;; \
    smart-home-cpu) PACK=smart-home-cpu-pack; SENTINEL=cohere-transcribe-2.0-nano-q4_k.gguf ;; \
    dictation)      PACK=dictation-pack;      SENTINEL=cohere-transcribe-2.0-q5_0.gguf ;; \
    voice-chat)     PACK=smart-home-pack;     SENTINEL=cohere-transcribe-2.0-nano-q5_0.gguf ;; \
    studio-denoise) PACK=dpdfnet8-48khz-hr;   SENTINEL=dpdfnet8-48khz-hr-q8_0.gguf ;; \
    *)              PACK=starter-pack;        SENTINEL=whisper-tiny-q5_0.gguf; PROFILE=smart-home-cpu ;; \
  esac; \
  if [ ! -f \"/data/models/${SENTINEL}\" ]; then \
    llama-voice-cli --download \"${PACK}\" --models-dir /data/models; \
  fi && \
  exec llama-voice-server \
    --profile \"${PROFILE}\" --models-dir /data/models \
    --speaker-dir /data/speakers \
    --http-host 0.0.0.0 --http-port 10208 \
    --wyoming-host 0.0.0.0 --wyoming-port 10207 \
    --idle-sleep-s 300 \"$@\"", "--"]
