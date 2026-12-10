#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace llama_voice {

// Capability-gated, zero-hard-dependency AMD XDNA 2 NPU sidecar abstraction
// (implements Phase 3 of NOTICE-FROM-X1-HETEROGENEOUS-IGPU-CPU-NPU.md).
//
// Architectural guarantee:
//   - Zero compile-time link dependency on ONNX Runtime / VitisAI / XRT so portable
//     Linux/Windows/macOS ggml-vulkan builds remain 100% self-contained.
//   - At runtime, dynamically probes:
//       * Windows (Ryzen AI HX 370 / HX 470 / AI Max+ 395): onnxruntime.dll +
//         OrtSessionOptionsAppendExecutionProvider_VitisAI (50-55 TOPS XDNA 2 NPU)
//       * Linux (Kernel 6.14+ amdxdna): /dev/accel/accel0 + libonnxruntime.so / libxrt_coreutil.so
//   - When no NPU runtime is present (e.g. SER7 7840HS), reports available=false and
//     automatically falls back to Zen 4/5 AVX-512 CPU with 0 ms overhead and 0% iGPU contention.

struct NpuCapabilities {
    bool        hardware_present = false; // e.g. /dev/accel/accel0 on Linux or Ryzen AI NPU on Windows
    bool        runtime_loaded   = false; // ONNX Runtime / VitisAI EP dynamically loaded via dlopen/LoadLibrary
    bool        ready            = false; // Hardware + runtime ready for inference offload
    std::string platform;                 // "linux-amdxdna", "windows-vitisai", "none"
    std::string device_path;              // e.g. "/dev/accel/accel0" or "VitisAIExecutionProvider"
    std::string runtime_library;          // resolved .so / .dll path if loaded
    std::string fallback_backend = "cpu-avx512";
    int         estimated_tops   = 0;     // 50-55 TOPS INT8 for XDNA 2 when detected
    std::string detail;                   // diagnostic note
};

struct NpuOffloadPolicy {
    bool enabled             = false; // Opt-in (--npu-sidecar or --npu-auto)
    bool offload_vad         = true;
    bool offload_wake        = true;
    bool offload_stt_encoder = true;
    bool offload_embeddings  = true;
    std::string vitisai_cache_dir;    // optional compiled .xclbin / VAIP cache dir
    std::string vitisai_config_json;  // optional vaip_config.json path
};

class NpuSidecarBackend {
public:
    NpuSidecarBackend();
    ~NpuSidecarBackend();

    NpuSidecarBackend(const NpuSidecarBackend &) = delete;
    NpuSidecarBackend & operator=(const NpuSidecarBackend &) = delete;

    // Non-throwing runtime capability probe (safe on every Linux/Windows/macOS machine).
    static NpuCapabilities probe();

    // Initialize opt-in NPU sidecar. Returns true if NPU is live; returns false cleanly
    // (without erroring out portable Vulkan/CPU servers) when falling back to CPU AVX-512.
    bool init(const NpuOffloadPolicy & policy, std::string * status_msg = nullptr);
    void shutdown();

    bool is_ready() const noexcept;
    const NpuCapabilities & capabilities() const noexcept;
    const NpuOffloadPolicy & policy() const noexcept;

    // Select effective execution backend tag for an engine stage ("npu", "cpu", or "gpu").
    std::string route_stage(const std::string & stage, bool prefer_cpu) const;

    // JSON object fragment suitable for /health telemetry.
    std::string health_json() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace llama_voice
