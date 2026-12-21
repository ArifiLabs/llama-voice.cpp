#include "llama_voice/arifi_advisor.hpp"
#include "llama_voice/cpu_vocoder_ops.hpp"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

int g_fail = 0;

void check(bool cond, const char * msg) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        ++g_fail;
    }
}

void append_type17(std::vector<uint8_t> & buf,
                   uint64_t size_mib,
                   uint8_t form_factor,
                   uint32_t rated_mts,
                   uint32_t cfg_mts,
                   const char * dev_loc,
                   const char * bank_loc) {
    // Emit SMBIOS 2.7+ Type 17 record (0x22 bytes fixed header + 2 strings + NUL NUL)
    constexpr uint8_t kLen = 0x22;
    const size_t base = buf.size();
    buf.resize(base + kLen, 0);
    buf[base + 0] = 17;   // Type 17 (Memory Device)
    buf[base + 1] = kLen; // Formatted length
    auto put16 = [&](size_t off, uint16_t v) {
        buf[base + off]     = static_cast<uint8_t>(v & 0xFFu);
        buf[base + off + 1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
    };
    auto put32 = [&](size_t off, uint32_t v) {
        buf[base + off]     = static_cast<uint8_t>(v & 0xFFu);
        buf[base + off + 1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
        buf[base + off + 2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
        buf[base + off + 3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
    };
    if (size_mib >= 0x7FFFu) {
        put16(0x0C, 0x7FFF);
        put32(0x1C, static_cast<uint32_t>(size_mib));
    } else {
        put16(0x0C, static_cast<uint16_t>(size_mib));
    }
    buf[base + 0x0E] = form_factor;
    buf[base + 0x10] = (dev_loc && dev_loc[0]) ? 1 : 0;
    buf[base + 0x11] = (bank_loc && bank_loc[0]) ? 2 : 0;
    put16(0x15, static_cast<uint16_t>(rated_mts));
    put16(0x20, static_cast<uint16_t>(cfg_mts));

    auto push_str = [&](const char * s) {
        if (!s || !s[0]) return;
        for (const char * p = s; *p; ++p) buf.push_back(static_cast<uint8_t>(*p));
        buf.push_back(0);
    };
    if ((dev_loc && dev_loc[0]) || (bank_loc && bank_loc[0])) {
        push_str(dev_loc);
        push_str(bank_loc);
        buf.push_back(0); // terminator
    } else {
        buf.push_back(0);
        buf.push_back(0);
    }
}

void append_type127(std::vector<uint8_t> & buf) {
    buf.push_back(127);
    buf.push_back(4);
    buf.push_back(0);
    buf.push_back(0);
    buf.push_back(0);
    buf.push_back(0);
}

void test_smbios_ram_cases() {
    using namespace llama_voice;

    // 1. Symmetric dual-channel 2x32 GiB @ 5600 MT/s -> 0 warnings
    {
        std::vector<uint8_t> tbl;
        append_type17(tbl, 32768, 0x0D, 5600, 5600, "DIMM_A1", "BANK 0");
        append_type17(tbl, 32768, 0x0D, 5600, 5600, "DIMM_B1", "BANK 1");
        append_type127(tbl);

        std::vector<SmbiosDimmInfo> dimms;
        arifi_advisor_parse_smbios_type17(tbl.data(), tbl.size(), dimms);
        check(dimms.size() == 2, "2x32G parsed 2 DIMMs");
        check(dimms[0].size_mib == 32768 && dimms[1].size_mib == 32768, "2x32G extended size_mib == 32768");
        check(dimms[0].device_locator == "DIMM_A1", "DIMM_A1 locator string parsed");

        ArifiAdvisorReport rep;
        arifi_advisor_audit_ram_dimms(dimms, rep);
        check(rep.items.empty(), "2x32G symmetric dual-channel produces 0 warnings");
        check(rep.ram_summary.find("2x32 GiB") != std::string::npos, "2x32G summary mentions 2x32 GiB");
        check(rep.ram_summary.find("5600 MT/s") != std::string::npos, "2x32G summary mentions 5600 MT/s");
    }

    // 2. Single-channel 1x16 GiB SO-DIMM -> critical
    {
        std::vector<uint8_t> tbl;
        append_type17(tbl, 16384, 0x0D, 5600, 5600, "SODIMM0", "CHANNEL A");
        append_type17(tbl, 0,     0x0D, 0,    0,    "SODIMM1", "CHANNEL B"); // empty slot ignored
        append_type127(tbl);

        std::vector<SmbiosDimmInfo> dimms;
        arifi_advisor_parse_smbios_type17(tbl.data(), tbl.size(), dimms);
        check(dimms.size() == 1, "single-channel ignores empty slot");

        ArifiAdvisorReport rep;
        arifi_advisor_audit_ram_dimms(dimms, rep);
        check(rep.items.size() == 1 && rep.items[0].severity == "critical", "1x16G triggers critical single-channel warning");
    }

    // 3. Asymmetric Flex-Mode 32+16 GiB -> warn (32G dual / 16G single)
    {
        std::vector<uint8_t> tbl;
        append_type17(tbl, 32768, 0x0D, 5600, 5600, "DIMM_A", "BANK 0");
        append_type17(tbl, 16384, 0x0D, 5600, 5600, "DIMM_B", "BANK 1");
        append_type127(tbl);

        std::vector<SmbiosDimmInfo> dimms;
        arifi_advisor_parse_smbios_type17(tbl.data(), tbl.size(), dimms);
        ArifiAdvisorReport rep;
        arifi_advisor_audit_ram_dimms(dimms, rep);
        check(rep.items.size() == 1 && rep.items[0].severity == "warn", "32+16G triggers Flex-Mode warn");
        check(rep.ram_summary.find("32G dual / 16G single") != std::string::npos, "Flex-Mode summary reports 32G dual / 16G single");
    }

    // 4. Underclocked EXPO/XMP (4800 vs 5600 MT/s) -> warn
    {
        std::vector<uint8_t> tbl;
        append_type17(tbl, 16384, 0x09, 5600, 4800, "DIMM_A", "BANK 0");
        append_type17(tbl, 16384, 0x09, 5600, 4800, "DIMM_B", "BANK 1");
        append_type127(tbl);

        std::vector<SmbiosDimmInfo> dimms;
        arifi_advisor_parse_smbios_type17(tbl.data(), tbl.size(), dimms);
        ArifiAdvisorReport rep;
        arifi_advisor_audit_ram_dimms(dimms, rep);
        check(rep.items.size() == 1 && rep.items[0].severity == "warn", "4800 vs 5600 MT/s triggers EXPO warn");
        check(rep.items[0].title.find("below rated speed") != std::string::npos, "EXPO warn title matches");
    }

    // 5. Soldered LPDDR5X (form_factor 0x0B) -> 0 warnings
    {
        std::vector<uint8_t> tbl;
        append_type17(tbl, 16384, 0x0B, 7500, 7500, "LPDDR0", "BANK 0");
        append_type17(tbl, 16384, 0x0B, 7500, 7500, "LPDDR1", "BANK 1");
        append_type127(tbl);

        std::vector<SmbiosDimmInfo> dimms;
        arifi_advisor_parse_smbios_type17(tbl.data(), tbl.size(), dimms);
        ArifiAdvisorReport rep;
        arifi_advisor_audit_ram_dimms(dimms, rep);
        check(rep.items.empty(), "soldered LPDDR produces 0 warnings");
        check(rep.ram_summary.find("32 GiB soldered") != std::string::npos, "soldered LPDDR summary matches");
    }
}

void test_live_advisor_and_vram() {
    using namespace llama_voice;

    // Live read-only run with comfortable VRAM headroom
    ArifiAdvisorOptions opts;
    opts.model_path       = ".";
    opts.gpu_backend_name = "Vulkan0";
    opts.gpu_free_bytes   = 8192ULL * 1024ULL * 1024ULL;
    opts.gpu_total_bytes  = 16384ULL * 1024ULL * 1024ULL;
    opts.print_log        = false;

    const auto t0 = std::chrono::steady_clock::now();
    const auto rep = arifi_advisor_run(opts);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::printf("[arifi-advisor test] live run in %.2f ms: storage=%s (%s) power=%s ram=%s gpu=%s items=%zu\n",
                ms, rep.storage_bus.c_str(), rep.storage_driver.c_str(),
                rep.power_profile.c_str(), rep.ram_summary.c_str(), rep.gpu_summary.c_str(), rep.items.size());
    check(ms < 250.0, "live arifi_advisor_run finishes quickly (< 250 ms)");
    check(rep.gpu_free_mib == 8192 && rep.gpu_total_mib == 16384, "GPU VRAM MiB fields populated");
#ifdef __linux__
    check(rep.ram_summary != "Unknown", "Linux ram_summary resolved");
#endif

    // Low GPU VRAM headroom (< 1024 MiB) triggers warn
    opts.gpu_free_bytes = 512ULL * 1024ULL * 1024ULL;
    const auto low_rep = arifi_advisor_run(opts);
    bool found_low_vram = false;
    for (const auto & it : low_rep.items) {
        if (it.category == "gpu" && it.severity == "warn" && it.title.find("Low GPU VRAM headroom") != std::string::npos) {
            found_low_vram = true;
        }
    }
    check(found_low_vram, "GPU free < 1024 MiB emits low VRAM warning");
}

void test_cpu_snake1d_simd() {
    using namespace llama_voice::cpu_vocoder;

    const int64_t lengths[] = {1, 3, 7, 8, 9, 15, 16, 17, 31, 32, 33, 257, 1023};
    const float alphas[]    = {0.1f, 1.0f, 3.7f, 25.0f, 150.0f};
    const float inv_betas[] = {0.25f, 1.0f, 4.5f, 0.05f, 2.0f};

    double worst_abs = 0.0;
    double worst_rel = 0.0;
    for (size_t k = 0; k < sizeof(alphas) / sizeof(alphas[0]); ++k) {
        const float alpha = alphas[k];
        const float inv_b = inv_betas[k];
        for (int64_t L : lengths) {
            std::vector<float> src(static_cast<size_t>(L));
            std::vector<float> dst(static_cast<size_t>(L), 0.0f);
            for (int64_t i = 0; i < L; ++i) {
                // Sweep negative, zero, moderate, and large activations within |alpha*x| <= 5000
                const float x = -30.0f + 60.0f * (static_cast<float>(i) / static_cast<float>(L > 1 ? L - 1 : 1));
                src[static_cast<size_t>(i)] = x;
            }
            snake1d_row_f32(dst.data(), src.data(), L, alpha, inv_b);
            for (int64_t i = 0; i < L; ++i) {
                const float  xf  = src[static_cast<size_t>(i)];
                const float  ax  = xf * alpha; // exact FP32 input to ggml_sin(ggml_mul(x, alpha))
                const double s   = std::sin(static_cast<double>(ax));
                const double ref = static_cast<double>(xf) + static_cast<double>(inv_b) * s * s;
                const double err = std::fabs(static_cast<double>(dst[static_cast<size_t>(i)]) - ref);
                const double rel = err / (std::fabs(ref) + 1.0);
                if (err > worst_abs) worst_abs = err;
                if (rel > worst_rel) worst_rel = rel;
            }
        }
    }
    std::printf("[cpu_vocoder test] snake1d_row_f32 max_abs=%.3e max_rel=%.3e\n", worst_abs, worst_rel);
    check(worst_abs < 5e-6, "snake1d_row_f32 max abs error < 5e-6 vs exact FP32 sin(x*alpha)");
    check(worst_rel < 2e-6, "snake1d_row_f32 max rel error < 2e-6 vs exact FP32 sin(x*alpha)");
}

} // namespace

int main() {
    test_smbios_ram_cases();
    test_live_advisor_and_vram();
    test_cpu_snake1d_simd();
    if (g_fail == 0) {
        std::printf("[PASS] test_arifi_advisor\n");
        return 0;
    }
    std::fprintf(stderr, "[FAIL] test_arifi_advisor (%d failures)\n", g_fail);
    return 1;
}
