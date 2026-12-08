ARG BUILD_FROM=ubuntu:24.04
FROM ${BUILD_FROM}

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates curl jq tar libvulkan1 mesa-vulkan-drivers libgomp1 \
    && rm -rf /var/lib/apt/lists/*

ARG LLAMA_VOICE_VERSION=v0.4.3
RUN curl -fSL "https://github.com/ArifiLabs/llama-voice.cpp/releases/download/${LLAMA_VOICE_VERSION}/llama-voice-${LLAMA_VOICE_VERSION}-linux-x64-vulkan.tar.gz" \
        -o /tmp/lv.tar.gz \
    && mkdir -p /opt/llama-voice \
    && tar -xzf /tmp/lv.tar.gz --strip-components=1 -C /opt/llama-voice \
    && rm -f /tmp/lv.tar.gz \
    && chmod +x /opt/llama-voice/llama-voice-cli /opt/llama-voice/llama-voice-server

COPY run.sh /run.sh
RUN chmod +x /run.sh

CMD ["/run.sh"]
