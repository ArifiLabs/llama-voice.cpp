#include "llama_voice/arifi_advisor.hpp"

#include <algorithm>
#include <cctype>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <sstream>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <io.h>
#elif defined(__linux__)
#include <dirent.h>
#include <sys/stat.h>
#include <sys/sysmacros.h>
#include <unistd.h>
#else
#include <unistd.h>
#endif

namespace llama_voice {

namespace {

std::string read_small_file(const std::string & path) {
    std::ifstream f(path);
    if (!f) return {};
    std::string s;
    std::getline(f, s);
    while (!s.empty() && (s.back() == '\n' || s.back() == '\r' || s.back() == ' ' || s.back() == '\t')) {
        s.pop_back();
    }
    return s;
}

bool stderr_wants_ansi() {
    if (const char * nc = std::getenv("NO_COLOR"); nc && *nc) return false;
#ifdef _WIN32
    return _isatty(_fileno(stderr)) != 0;
#else
    return isatty(fileno(stderr)) != 0;
#endif
}

std::string smbios_get_string(const uint8_t * base, size_t total, size_t str_start, uint8_t idx) {
    if (idx == 0 || str_start >= total) return {};
    size_t pos = str_start;
    uint8_t cur = 1;
    while (pos < total) {
        if (base[pos] == 0) break;
        size_t end = pos;
        while (end < total && base[end] != 0) ++end;
        if (cur == idx) {
            std::string out(reinterpret_cast<const char *>(base + pos), end - pos);
            while (!out.empty() && std::isspace(static_cast<unsigned char>(out.back()))) out.pop_back();
            size_t b = 0;
            while (b < out.size() && std::isspace(static_cast<unsigned char>(out[b]))) ++b;
            return out.substr(b);
        }
        pos = end + 1;
        ++cur;
    }
    return {};
}

#if defined(__linux__)

std::string strip_linux_part_suffix(std::string dev) {
    if (dev.rfind("nvme", 0) == 0) {
        const size_t p = dev.find('p', 4);
        if (p != std::string::npos) dev.resize(p);
    } else if (dev.rfind("mmcblk", 0) == 0) {
        const size_t p = dev.find('p', 6);
        if (p != std::string::npos) dev.resize(p);
    } else if (dev.rfind("sd", 0) == 0 || dev.rfind("vd", 0) == 0 || dev.rfind("hd", 0) == 0) {
        while (!dev.empty() && std::isdigit(static_cast<unsigned char>(dev.back()))) dev.pop_back();
    }
    return dev;
}

std::string resolve_linux_dev_from_mountinfo(dev_t dev, const std::string & model_path) {
    std::ifstream mi("/proc/self/mountinfo");
    if (!mi) return {};

    char real_buf[PATH_MAX] = {};
    const std::string abs_path = (!model_path.empty() && realpath(model_path.c_str(), real_buf))
        ? std::string(real_buf)
        : model_path;

    char majmin_buf[32];
    std::snprintf(majmin_buf, sizeof(majmin_buf), "%u:%u", major(dev), minor(dev));
    const std::string target_majmin(majmin_buf);

    std::string best_source;
    size_t best_mp_len = 0;
    std::string line;
    while (std::getline(mi, line)) {
        const size_t sep = line.find(" - ");
        if (sep == std::string::npos) continue;
        std::istringstream pre(line.substr(0, sep));
        std::string id, pid, majmin, root, mp;
        if (!(pre >> id >> pid >> majmin >> root >> mp)) continue;
        std::istringstream post(line.substr(sep + 3));
        std::string fstype, source;
        if (!(post >> fstype >> source)) continue;
        if (source.rfind("/dev/", 0) != 0) continue;

        const bool dev_match = (majmin == target_majmin);
        const bool path_match = !abs_path.empty() &&
            (mp == "/" || (abs_path.rfind(mp, 0) == 0 && (abs_path.size() == mp.size() || abs_path[mp.size()] == '/')));
        if ((dev_match || (major(dev) == 0 && path_match)) && mp.size() >= best_mp_len) {
            best_mp_len = mp.size();
            best_source = source;
        }
    }
    if (best_source.empty()) return {};
    char dev_real[PATH_MAX] = {};
    const std::string dev_path = realpath(best_source.c_str(), dev_real) ? std::string(dev_real) : best_source;
    const size_t slash = dev_path.rfind('/');
    const std::string leaf = (slash != std::string::npos) ? dev_path.substr(slash + 1) : dev_path;
    return strip_linux_part_suffix(leaf);
}

bool linux_has_any_nvme_block() {
    DIR * d = opendir("/sys/block");
    if (!d) return false;
    bool found = false;
    while (struct dirent * ent = readdir(d)) {
        if (std::strncmp(ent->d_name, "nvme", 4) == 0) {
            found = true;
            break;
        }
    }
    closedir(d);
    return found;
}

void audit_linux_platform(const ArifiAdvisorOptions & opts, ArifiAdvisorReport & rep) {
    // 1. Resolve block device via /sys/dev/block/<maj>:<min>, falling back to /proc/self/mountinfo
    //    for filesystems with anonymous major=0 (btrfs, ZFS, overlayfs).
    struct stat st = {};
    std::string base_dev;
    if (!opts.model_path.empty() && stat(opts.model_path.c_str(), &st) == 0) {
        if (major(st.st_dev) != 0) {
            char link_path[64];
            std::snprintf(link_path, sizeof(link_path), "/sys/dev/block/%u:%u", major(st.st_dev), minor(st.st_dev));
            char resolved[512] = {};
            const ssize_t n = readlink(link_path, resolved, sizeof(resolved) - 1);
            if (n > 0) {
                resolved[n] = '\0';
                std::string s(resolved);
                const size_t slash = s.rfind('/');
                std::string dev = (slash != std::string::npos) ? s.substr(slash + 1) : s;
                base_dev = strip_linux_part_suffix(dev);
            }
        }
        if (base_dev.empty()) {
            base_dev = resolve_linux_dev_from_mountinfo(st.st_dev, opts.model_path);
        }
    }

    if (!base_dev.empty()) {
        const std::string rot = read_small_file("/sys/block/" + base_dev + "/queue/rotational");
        const bool is_nvme = base_dev.rfind("nvme", 0) == 0;
        if (rot == "1") {
            rep.storage_bus = "HDD";
            rep.items.push_back({
                "critical", "storage",
                "Spinning HDD detected (/dev/" + base_dev + ")",
                "Voice GGUF models are on a rotational disk. Cold model reloads and idle-sleep wakeups will be 20-50x slower.",
                "Move GGUF model files onto an internal NVMe SSD."
            });
        } else if (is_nvme) {
            rep.storage_bus    = "NVMe";
            rep.storage_driver = "nvme (native)";
            const std::string sched = read_small_file("/sys/block/" + base_dev + "/queue/scheduler");
            if (!sched.empty() && sched.find("[none]") == std::string::npos) {
                rep.items.push_back({
                    "warn", "storage",
                    "NVMe I/O scheduler on /dev/" + base_dev + " is not 'none' (" + sched + ")",
                    "Non-none block schedulers add CPU and queue overhead to high-IOPS NVMe model reads.",
                    "Set NVMe scheduler to 'none' (echo none | sudo tee /sys/block/" + base_dev + "/queue/scheduler)."
                });
            }
        } else {
            rep.storage_bus = (base_dev.rfind("sd", 0) == 0) ? "SATA/USB" : base_dev;
            if (opts.disk_streaming) {
                rep.items.push_back({
                    "warn", "storage",
                    "Non-NVMe storage (/dev/" + base_dev + ") detected",
                    "Lazy model reloads from /dev/" + base_dev + " will add latency compared to an internal NVMe SSD.",
                    "Move voice GGUF models to an internal PCIe NVMe SSD."
                });
            }
        }
    }

    // 2. Linux NVMe APST sleep state (nvme_core.default_ps_max_latency_us)
    if (opts.disk_streaming || rep.storage_bus == "NVMe" || linux_has_any_nvme_block()) {
        const std::string apst = read_small_file("/sys/module/nvme_core/parameters/default_ps_max_latency_us");
        if (!apst.empty()) {
            const long long us = std::atoll(apst.c_str());
            if (us > 0) {
                rep.items.push_back({
                    opts.disk_streaming ? "warn" : "info", "power",
                    "Linux NVMe APST sleep states active (default_ps_max_latency_us=" + apst + " us)",
                    "Autonomous Power State Transitions put the NVMe drive into sleep states (PS3/PS4) between bursts, adding millisecond wake penalties on lazy model reloads.",
                    "Add nvme_core.default_ps_max_latency_us=0 to kernel boot parameters (GRUB_CMDLINE_LINUX_DEFAULT)."
                });
            }
        }
    }

    // 3. Linux PCIe ASPM policy
    const std::string aspm = read_small_file("/sys/module/pcie_aspm/parameters/policy");
    if (aspm.find("[powersave]") != std::string::npos || aspm.find("[powersupersave]") != std::string::npos) {
        rep.items.push_back({
            "warn", "power",
            "Linux PCIe ASPM power-saving active (" + aspm + ")",
            "PCIe link power saving adds wake latency to NVMe and GPU transactions.",
            "Set pcie_aspm.policy=performance via sysfs or kernel cmdline."
        });
    }

    // 4. Linux CPU frequency scaling governor & AMD GPU DPM level
    const std::string gov = read_small_file("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor");
    if (!gov.empty()) {
        rep.power_profile = gov;
        if (gov == "powersave") {
            rep.items.push_back({
                "warn", "power",
                "CPU scaling governor is 'powersave'",
                "Powersave governor slows CPU-side DSP (DPDFNet, SAVA, WeSpeaker, Wake) and CPU vocoder decoding.",
                "Switch CPU governor to 'performance' or 'schedutil' (e.g. cpupower frequency-set -g performance)."
            });
        }
    }
    for (int idx = 0; idx < 4; ++idx) {
        const std::string dpm = read_small_file("/sys/class/drm/card" + std::to_string(idx) + "/device/power_dpm_force_performance_level");
        if (dpm == "low") {
            rep.items.push_back({
                "critical", "gpu",
                "AMD GPU card" + std::to_string(idx) + " DPM forced to 'low'",
                "GPU clocks are locked to minimum power state, severely throttling Vulkan voice inference.",
                "Set power_dpm_force_performance_level to 'auto' or 'high'."
            });
            break;
        }
    }

    // 5. SMBIOS Type 17 RAM topology (fallback to /proc/meminfo non-power-of-two Flex-Mode check when DMI is root-only 0400)
    std::ifstream dmi("/sys/firmware/dmi/tables/DMI", std::ios::binary);
    if (dmi) {
        std::vector<uint8_t> raw((std::istreambuf_iterator<char>(dmi)), std::istreambuf_iterator<char>());
        if (!raw.empty() && raw.size() < (1u << 20)) {
            std::vector<SmbiosDimmInfo> dimms;
            arifi_advisor_parse_smbios_type17(raw.data(), raw.size(), dimms);
            arifi_advisor_audit_ram_dimms(dimms, rep);
        }
    }
    if (rep.ram_summary == "Unknown") {
        std::ifstream meminfo("/proc/meminfo");
        std::string line;
        uint64_t total_kib = 0;
        while (std::getline(meminfo, line)) {
            if (line.rfind("MemTotal:", 0) == 0) {
                std::istringstream iss(line.substr(9));
                iss >> total_kib;
                break;
            }
        }
        if (total_kib > 0) {
            const uint64_t gib = (total_kib + (512ULL << 10)) >> 20;
            const bool likely_flex =
                (gib >= 20 && gib <= 24) ||
                (gib >= 36 && gib <= 40) ||
                (gib >= 42 && gib <= 48);
            if (likely_flex) {
                rep.ram_summary = std::to_string(gib) + " GiB OS-visible (non-power-of-two; possible asymmetric Flex Mode, DMI unreadable)";
                rep.items.push_back({
                    "info", "ram",
                    "Non-power-of-two OS RAM (" + std::to_string(gib) + " GiB; DMI unreadable without root)",
                    "OS-visible RAM is non-power-of-two, which often indicates asymmetric Flex-Mode DIMMs (e.g. 32+16 GiB where upper capacity runs single-channel) or a fixed BIOS UMA carve-out.",
                    "If using mismatched DIMMs, pairing matched capacities restores full dual-channel bandwidth across all memory."
                });
            } else {
                rep.ram_summary = std::to_string(gib) + " GiB OS-visible (DMI unreadable)";
            }
        }
    }
}

#elif defined(_WIN32)

void audit_windows_platform(const ArifiAdvisorOptions & /*opts*/, ArifiAdvisorReport & rep) {
    const UINT rsz = GetSystemFirmwareTable('RSMB', 0, nullptr, 0);
    if (rsz > 8 && rsz < (4u << 20)) {
        std::vector<uint8_t> raw(rsz);
        if (GetSystemFirmwareTable('RSMB', 0, raw.data(), rsz) == rsz) {
            std::vector<SmbiosDimmInfo> dimms;
            arifi_advisor_parse_smbios_type17(raw.data() + 8, rsz - 8, dimms);
            arifi_advisor_audit_ram_dimms(dimms, rep);
        }
    }
}

#endif

} // namespace

void arifi_advisor_parse_smbios_type17(const uint8_t * data, size_t len, std::vector<SmbiosDimmInfo> & out) {
    size_t pos = 0;
    while (pos + 4 <= len) {
        const uint8_t type = data[pos];
        const uint8_t slen = data[pos + 1];
        if (slen < 4 || pos + slen > len) break;
        const size_t str_start = pos + slen;
        size_t next = str_start;
        while (next + 1 < len && !(data[next] == 0 && data[next + 1] == 0)) ++next;
        if (next + 1 >= len) break;
        const size_t next_rec = next + 2;

        if (type == 127 && slen == 4) break;
        if (type == 17 && slen >= 0x15) {
            auto u16 = [&](size_t off) -> uint16_t {
                return (off + 2 <= slen)
                    ? static_cast<uint16_t>(data[pos + off] | (static_cast<uint16_t>(data[pos + off + 1]) << 8))
                    : 0;
            };
            auto u32 = [&](size_t off) -> uint32_t {
                return (off + 4 <= slen)
                    ? (static_cast<uint32_t>(data[pos + off]) |
                       (static_cast<uint32_t>(data[pos + off + 1]) << 8) |
                       (static_cast<uint32_t>(data[pos + off + 2]) << 16) |
                       (static_cast<uint32_t>(data[pos + off + 3]) << 24))
                    : 0;
            };
            const uint16_t raw_size = u16(0x0C);
            uint64_t size_mib = 0;
            if (raw_size == 0x7FFF && slen >= 0x20) {
                size_mib = u32(0x1C) & 0x7FFFFFFFu;
            } else if (raw_size != 0 && raw_size != 0xFFFF) {
                if (raw_size & 0x8000u) size_mib = (raw_size & 0x7FFFu) / 1024u;
                else size_mib = raw_size;
            }
            if (size_mib > 0) {
                SmbiosDimmInfo d;
                d.size_mib       = size_mib;
                d.form_factor    = data[pos + 0x0E];
                d.device_locator = smbios_get_string(data, next_rec, str_start, data[pos + 0x10]);
                d.bank_locator   = smbios_get_string(data, next_rec, str_start, data[pos + 0x11]);
                if (slen >= 0x17) {
                    const uint16_t sp = u16(0x15);
                    if (sp != 0 && sp != 0xFFFF) d.rated_mts = sp;
                }
                if (slen >= 0x22) {
                    const uint16_t csp = u16(0x20);
                    if (csp != 0 && csp != 0xFFFF) d.configured_mts = csp;
                }
                if (slen >= 0x5C) {
                    if (d.rated_mts == 0) {
                        const uint32_t esp = u32(0x54);
                        if (esp > 0 && esp < 100000) d.rated_mts = esp;
                    }
                    if (d.configured_mts == 0) {
                        const uint32_t ecsp = u32(0x58);
                        if (ecsp > 0 && ecsp < 100000) d.configured_mts = ecsp;
                    }
                }
                out.push_back(std::move(d));
            }
        }
        pos = next_rec;
    }
}

void arifi_advisor_audit_ram_dimms(const std::vector<SmbiosDimmInfo> & all_dimms, ArifiAdvisorReport & rep) {
    if (all_dimms.empty()) return;

    std::vector<SmbiosDimmInfo> dimms;
    bool any_soldered = false;
    for (const auto & d : all_dimms) {
        if (d.form_factor == 0x0A || d.form_factor == 0x0B) any_soldered = true;
        else dimms.push_back(d);
    }
    if (dimms.empty()) {
        uint64_t total_gib = 0;
        uint32_t mts = 0;
        for (const auto & d : all_dimms) {
            total_gib += (d.size_mib + 512) / 1024;
            mts = std::max(mts, d.configured_mts ? d.configured_mts : d.rated_mts);
        }
        char buf[128];
        std::snprintf(buf, sizeof(buf), "%llu GiB soldered%s",
                      static_cast<unsigned long long>(total_gib),
                      mts ? (" @ " + std::to_string(mts) + " MT/s").c_str() : "");
        rep.ram_summary = buf;
        return;
    }

    uint32_t min_cfg = UINT32_MAX, max_rated = 0;
    uint64_t min_gib = UINT64_MAX, max_gib = 0, total_gib = 0;
    for (const auto & d : dimms) {
        const uint64_t g = (d.size_mib + 512) / 1024;
        min_gib   = std::min(min_gib, g);
        max_gib   = std::max(max_gib, g);
        total_gib += g;
        if (d.configured_mts > 0) min_cfg   = std::min(min_cfg, d.configured_mts);
        if (d.rated_mts > 0)      max_rated = std::max(max_rated, d.rated_mts);
    }
    const uint32_t shown_mts = (min_cfg != UINT32_MAX) ? min_cfg : max_rated;

    if (dimms.size() == 1 && !any_soldered) {
        char buf[128];
        std::snprintf(buf, sizeof(buf), "1x%llu GiB%s (SINGLE-CHANNEL)",
                      static_cast<unsigned long long>(total_gib),
                      shown_mts ? (" @ " + std::to_string(shown_mts) + " MT/s").c_str() : "");
        rep.ram_summary = buf;
        rep.items.push_back({
            "critical", "ram",
            "Single-channel RAM detected (" + rep.ram_summary + ")",
            "Only 1 populated DIMM/SO-DIMM slot found. Memory-bandwidth-bound iGPU and CPU voice synthesis runs ~40-50% slower in single-channel mode.",
            "Install a matched second RAM module for full dual-channel bandwidth."
        });
    } else if (dimms.size() == 2 && min_gib != max_gib) {
        const uint64_t dual_gib   = 2 * min_gib;
        const uint64_t single_gib = max_gib - min_gib;
        char buf[160];
        std::snprintf(buf, sizeof(buf), "%llu+%llu GiB%s (asymmetric Flex Mode: %lluG dual / %lluG single)",
                      static_cast<unsigned long long>(max_gib), static_cast<unsigned long long>(min_gib),
                      shown_mts ? (" @ " + std::to_string(shown_mts) + " MT/s").c_str() : "",
                      static_cast<unsigned long long>(dual_gib), static_cast<unsigned long long>(single_gib));
        rep.ram_summary = buf;
        rep.items.push_back({
            "warn", "ram",
            "Asymmetric Flex-Mode RAM (" + std::to_string(max_gib) + " + " + std::to_string(min_gib) + " GiB)",
            "First " + std::to_string(dual_gib) + " GiB runs dual-channel, while the upper " + std::to_string(single_gib) + " GiB tail falls back to single-channel (~half bandwidth).",
            "For consistent peak bandwidth alongside a local LLM, pair two matched capacity DIMMs."
        });
    } else {
        char buf[160];
        std::snprintf(buf, sizeof(buf), "%zux%llu GiB%s (%s)",
                      dimms.size(),
                      static_cast<unsigned long long>(min_gib == max_gib ? min_gib : total_gib / dimms.size()),
                      shown_mts ? (" @ " + std::to_string(shown_mts) + " MT/s").c_str() : "",
                      (dimms.size() >= 2 && min_gib == max_gib) ? "symmetric multi-channel" : "mixed");
        rep.ram_summary = buf;
    }

    if (min_cfg != UINT32_MAX && max_rated > 0 && min_cfg + 200 <= max_rated) {
        rep.items.push_back({
            "warn", "ram",
            "RAM running below rated speed (" + std::to_string(min_cfg) + " vs " + std::to_string(max_rated) + " MT/s)",
            "Configured memory clock is below the module's rated speed (EXPO/XMP likely disabled).",
            "Enable EXPO/XMP or set rated memory speed in BIOS for +10-25% iGPU memory bandwidth."
        });
    }
}

ArifiAdvisorReport arifi_advisor_run(const ArifiAdvisorOptions & opts) {
    ArifiAdvisorReport rep;
    auto env_disabled = [](const char * name) {
        const char * e = std::getenv(name);
        return e && e[0] == '0' && e[1] == '\0';
    };
    if (env_disabled("GGML_ARIFI_ADVISOR") || env_disabled("LLAMA_ARIFI_ADVISOR")) {
        return rep;
    }

#ifdef __linux__
    audit_linux_platform(opts, rep);
#elif defined(_WIN32)
    audit_windows_platform(opts, rep);
#endif

    // GPU VRAM headroom check (read-only telemetry from ggml_backend_dev_memory)
    if (opts.gpu_total_bytes > 0) {
        rep.gpu_free_mib  = opts.gpu_free_bytes / (1024ULL * 1024ULL);
        rep.gpu_total_mib = opts.gpu_total_bytes / (1024ULL * 1024ULL);
        char gbuf[128];
        std::snprintf(gbuf, sizeof(gbuf), "%s (%llu/%llu MiB free)",
                      opts.gpu_backend_name.empty() ? "GPU" : opts.gpu_backend_name.c_str(),
                      static_cast<unsigned long long>(rep.gpu_free_mib),
                      static_cast<unsigned long long>(rep.gpu_total_mib));
        rep.gpu_summary = gbuf;
        if (rep.gpu_free_mib < 1024ULL) {
            rep.items.push_back({
                "warn", "gpu",
                "Low GPU VRAM headroom (" + std::to_string(rep.gpu_free_mib) + " MiB free of " + std::to_string(rep.gpu_total_mib) + " MiB)",
                "Running GPU voice models with under 1 GiB free VRAM can trigger UMA spill or contention alongside a local LLM.",
                "Use --vocoder-backend cpu, --aux-cpu, or --idle-sleep-s 300 to keep GPU headroom comfortable."
            });
        }
    } else if (!opts.gpu_backend_name.empty()) {
        rep.gpu_summary = opts.gpu_backend_name;
    }

    if (opts.print_log) {
        const bool ansi = stderr_wants_ansi();
        const char * C_RED = ansi ? "\033[1;31m" : "";
        const char * C_YEL = ansi ? "\033[1;33m" : "";
        const char * C_RST = ansi ? "\033[0m"    : "";

        std::fprintf(stderr,
                     "[arifi-advisor] platform: storage=%s (%s) | power=%s | ram=%s | gpu=%s\n",
                     rep.storage_bus.c_str(), rep.storage_driver.c_str(),
                     rep.power_profile.c_str(), rep.ram_summary.c_str(),
                     rep.gpu_summary.c_str());

        for (const auto & it : rep.items) {
            if (it.severity == "critical") {
                std::fprintf(stderr, "%s[arifi-advisor] CRITICAL [%s]: %s -- %s | Action: %s%s\n",
                             C_RED, it.category.c_str(), it.title.c_str(), it.detail.c_str(), it.action.c_str(), C_RST);
            } else if (it.severity == "warn") {
                std::fprintf(stderr, "%s[arifi-advisor] WARN [%s]: %s -- %s | Tip: %s%s\n",
                             C_YEL, it.category.c_str(), it.title.c_str(), it.detail.c_str(), it.action.c_str(), C_RST);
            } else if (!it.action.empty()) {
                std::fprintf(stderr, "[arifi-advisor] INFO [%s]: %s -- %s | Tip: %s\n",
                             it.category.c_str(), it.title.c_str(), it.detail.c_str(), it.action.c_str());
            } else {
                std::fprintf(stderr, "[arifi-advisor] INFO [%s]: %s -- %s\n",
                             it.category.c_str(), it.title.c_str(), it.detail.c_str());
            }
        }
    }

    return rep;
}

} // namespace llama_voice
