#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace llama_voice {

struct ArifiAdvisorItem {
    std::string severity; // "critical", "warn", "info"
    std::string category; // "storage", "nvme_driver", "power", "ram", "gpu"
    std::string title;
    std::string detail;
    std::string action;
};

struct ArifiAdvisorReport {
    std::string storage_bus    = "Unknown"; // "NVMe", "SATA/USB", "HDD", "Unknown"
    std::string storage_driver = "Unknown"; // "nvme (native)", "stornvme", "nvmedisk", "Unknown"
    std::string power_profile  = "Unknown"; // "performance", "schedutil", "powersave", ...
    std::string ram_summary    = "Unknown";
    std::string gpu_summary    = "Unknown";
    uint64_t    gpu_free_mib   = 0;
    uint64_t    gpu_total_mib  = 0;
    std::vector<ArifiAdvisorItem> items;
};

struct ArifiAdvisorOptions {
    std::string model_path;             // Representative GGUF path for storage/NVMe/APST audit
    std::string gpu_backend_name;       // e.g. "Vulkan0" or "CPU"
    uint64_t    gpu_free_bytes  = 0;    // Optional live GPU free bytes from ggml_backend_dev_memory()
    uint64_t    gpu_total_bytes = 0;    // Optional live GPU total bytes from ggml_backend_dev_memory()
    bool        disk_streaming  = false;
    bool        print_log       = true;
};

struct SmbiosDimmInfo {
    uint64_t    size_mib       = 0;
    uint32_t    rated_mts      = 0;
    uint32_t    configured_mts = 0;
    uint8_t     form_factor    = 0;
    std::string device_locator;
    std::string bank_locator;
};

// Pure helpers exposed for deterministic unit testing.
void arifi_advisor_parse_smbios_type17(const uint8_t * data, size_t len, std::vector<SmbiosDimmInfo> & out);
void arifi_advisor_audit_ram_dimms(const std::vector<SmbiosDimmInfo> & all_dimms, ArifiAdvisorReport & rep);

// Read-only (< 3 ms) host hardware/OS performance diagnostics ported from ArifiLabs/llama.cpp (6ca84b2d40).
// Checks Linux btrfs/mountinfo NVMe + scheduler + APST sleep states, PCIe ASPM, CPU scaling governor,
// AMD GPU DPM level, SMBIOS Type 17 / /proc/meminfo Flex-Mode RAM, and GPU VRAM headroom.
// Never mutates OS, sysfs, BIOS, or registry settings.
// Opt-out: GGML_ARIFI_ADVISOR=0 or LLAMA_ARIFI_ADVISOR=0.
ArifiAdvisorReport arifi_advisor_run(const ArifiAdvisorOptions & opts);

} // namespace llama_voice
