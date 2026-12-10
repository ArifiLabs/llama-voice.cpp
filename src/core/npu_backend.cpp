#include "llama_voice/npu_backend.hpp"

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace llama_voice {

namespace {

std::string json_esc(const std::string & s) {
    std::string out;
    out.reserve(s.size() + 4);
    for (unsigned char c : s) {
        if (c == '"') out += "\\\"";
        else if (c == '\\') out += "\\\\";
        else if (c >= 0x20) out.push_back(static_cast<char>(c));
    }
    return out;
}

#if !defined(_WIN32)
std::string read_small_sysfs(const std::string & path) {
    std::ifstream f(path);
    if (!f) return {};
    std::string line;
    std::getline(f, line);
    while (!line.empty() && (line.back() == '\n' || line.back() == '\r' || line.back() == ' ')) {
        line.pop_back();
    }
    return line;
}
#endif

} // namespace

struct NpuSidecarBackend::Impl {
    NpuCapabilities  caps;
    NpuOffloadPolicy pol;
#if defined(_WIN32)
    HMODULE          ort_handle = nullptr;
#else
    void *           ort_handle = nullptr;
#endif

    ~Impl() { close_runtime(); }

    void close_runtime() {
        if (ort_handle) {
#if defined(_WIN32)
            ::FreeLibrary(ort_handle);
#else
            ::dlclose(ort_handle);
#endif
            ort_handle = nullptr;
        }
        caps.runtime_loaded = false;
        caps.ready          = false;
    }
};

NpuSidecarBackend::NpuSidecarBackend() : impl_(std::make_unique<Impl>()) {}
NpuSidecarBackend::~NpuSidecarBackend() = default;

NpuCapabilities NpuSidecarBackend::probe() {
    NpuCapabilities caps;
    caps.platform         = "none";
    caps.fallback_backend = "cpu-avx512";

    namespace fs = std::filesystem;
    std::error_code ec;

#if defined(_WIN32)
    caps.platform = "windows-vitisai";
    // Check Ryzen AI Software / ONNX Runtime VitisAI EP dynamically (zero link dependency)
    const char * env_ort = std::getenv("LLAMA_VOICE_ORT_LIB");
    std::vector<std::string> libs;
    if (env_ort && *env_ort) libs.push_back(env_ort);
    libs.push_back("onnxruntime.dll");
    for (const auto & lib : libs) {
        HMODULE h = ::LoadLibraryA(lib.c_str());
        if (!h) continue;
        FARPROC sym = ::GetProcAddress(h, "OrtSessionOptionsAppendExecutionProvider_VitisAI");
        if (sym) {
            caps.hardware_present = true;
            caps.runtime_loaded   = true;
            caps.ready            = true;
            caps.device_path      = "VitisAIExecutionProvider";
            caps.runtime_library  = lib;
            caps.estimated_tops   = 50;
            caps.detail           = "AMD XDNA 2 VitisAI EP detected via dynamic onnxruntime.dll";
            ::FreeLibrary(h);
            return caps;
        }
        ::FreeLibrary(h);
    }
    caps.detail = "No VitisAIExecutionProvider found in onnxruntime.dll (falling back cleanly to CPU/Vulkan)";
#elif defined(__linux__)
    // Check upstream Linux 6.14+ amdxdna accelerator node (/dev/accel/accel*)
    std::string accel_node;
    std::string drv_name;
    for (int idx = 0; idx < 4; ++idx) {
        const std::string dev = "/dev/accel/accel" + std::to_string(idx);
        if (fs::exists(dev, ec)) {
            const std::string sys_drv = read_small_sysfs("/sys/class/accel/accel" + std::to_string(idx) + "/device/uevent");
            accel_node = dev;
            drv_name   = sys_drv;
            if (sys_drv.find("amdxdna") != std::string::npos || fs::exists("/sys/module/amdxdna", ec)) {
                caps.hardware_present = true;
                caps.platform         = "linux-amdxdna";
                caps.device_path      = dev;
                caps.estimated_tops   = 50;
                break;
            }
        }
    }
    if (!caps.hardware_present && !accel_node.empty()) {
        caps.hardware_present = true;
        caps.platform         = "linux-accel";
        caps.device_path      = accel_node;
    }

    // Dynamically probe ONNX Runtime VitisAI or XRT runtime if installed
    const char * env_ort = std::getenv("LLAMA_VOICE_ORT_LIB");
    std::vector<std::string> libs;
    if (env_ort && *env_ort) libs.push_back(env_ort);
    libs.push_back("libonnxruntime.so");
    libs.push_back("libxrt_coreutil.so.2");
    for (const auto & lib : libs) {
        void * h = ::dlopen(lib.c_str(), RTLD_LAZY | RTLD_LOCAL);
        if (!h) continue;
        void * vaip = ::dlsym(h, "OrtSessionOptionsAppendExecutionProvider_VitisAI");
        void * xrt  = ::dlsym(h, "xrtDeviceOpen");
        if (vaip || xrt) {
            caps.runtime_loaded  = true;
            caps.runtime_library = lib;
            caps.ready           = caps.hardware_present;
            caps.detail          = caps.ready
                ? "AMD XDNA 2 NPU ready (" + caps.device_path + " + " + lib + ")"
                : "NPU runtime loaded (" + lib + ") but no /dev/accel/accel0 device present (using CPU AVX-512)";
            ::dlclose(h);
            return caps;
        }
        ::dlclose(h);
    }

    if (caps.hardware_present) {
        caps.detail = "Accelerator " + caps.device_path + " present, install Ryzen AI / XRT runtime to activate NPU offload";
    } else {
        caps.detail = "No AMD XDNA NPU detected (expected on SER7 7840HS); CPU AVX-512 isolation active";
    }
#else
    caps.detail = "NPU sidecar unsupported on this OS; portable Metal/CPU active";
#endif
    return caps;
}

bool NpuSidecarBackend::init(const NpuOffloadPolicy & policy, std::string * status_msg) {
    impl_->close_runtime();
    impl_->pol  = policy;
    impl_->caps = probe();

    if (!policy.enabled) {
        if (status_msg) *status_msg = "NPU sidecar disabled (opt-in via --npu-sidecar)";
        return false;
    }

    if (!impl_->caps.ready) {
        if (status_msg) *status_msg = impl_->caps.detail;
        return false;
    }

    // Hold runtime library handle open while sidecar is active
#if defined(_WIN32)
    impl_->ort_handle = ::LoadLibraryA(impl_->caps.runtime_library.c_str());
#else
    impl_->ort_handle = ::dlopen(impl_->caps.runtime_library.c_str(), RTLD_LAZY | RTLD_LOCAL);
#endif
    if (!impl_->ort_handle) {
        impl_->caps.runtime_loaded = false;
        impl_->caps.ready          = false;
        if (status_msg) *status_msg = "Failed holding NPU runtime library: " + impl_->caps.runtime_library;
        return false;
    }
    if (status_msg) *status_msg = impl_->caps.detail;
    return true;
}

void NpuSidecarBackend::shutdown() {
    if (impl_) impl_->close_runtime();
}

bool NpuSidecarBackend::is_ready() const noexcept {
    return impl_ && impl_->pol.enabled && impl_->caps.ready;
}

const NpuCapabilities & NpuSidecarBackend::capabilities() const noexcept {
    return impl_->caps;
}

const NpuOffloadPolicy & NpuSidecarBackend::policy() const noexcept {
    return impl_->pol;
}

std::string NpuSidecarBackend::route_stage(const std::string & stage, bool prefer_cpu) const {
    if (is_ready()) {
        if ((stage == "vad" && impl_->pol.offload_vad) ||
            (stage == "wake" && impl_->pol.offload_wake) ||
            (stage == "stt_encoder" && impl_->pol.offload_stt_encoder) ||
            (stage == "embeddings" && impl_->pol.offload_embeddings)) {
            return "npu";
        }
    }
    return prefer_cpu ? "cpu" : "gpu";
}

std::string NpuSidecarBackend::health_json() const {
    const auto & c = impl_->caps;
    std::ostringstream os;
    os << "{\"enabled\":" << (impl_->pol.enabled ? "true" : "false")
       << ",\"hardware_present\":" << (c.hardware_present ? "true" : "false")
       << ",\"runtime_loaded\":" << (c.runtime_loaded ? "true" : "false")
       << ",\"ready\":" << (is_ready() ? "true" : "false")
       << ",\"platform\":\"" << json_esc(c.platform) << "\""
       << ",\"device\":\"" << json_esc(c.device_path) << "\""
       << ",\"estimated_tops\":" << c.estimated_tops
       << ",\"fallback\":\"" << json_esc(c.fallback_backend) << "\""
       << ",\"detail\":\"" << json_esc(c.detail) << "\"}";
    return os.str();
}

} // namespace llama_voice
