#include "llama_voice/voice_profile.hpp"

#include <cctype>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>

namespace llama_voice {

namespace {

constexpr char kVoiceMagic[8] = {'L', 'V', 'O', 'I', 'C', 'E', '0', '1'};

bool parse_json_string(const std::string & src, size_t & pos, std::string & out) {
    while (pos < src.size() && std::isspace(static_cast<unsigned char>(src[pos]))) ++pos;
    if (pos >= src.size() || src[pos] != '"') return false;
    ++pos;
    out.clear();
    while (pos < src.size()) {
        char c = src[pos++];
        if (c == '"') return true;
        if (c == '\\' && pos < src.size()) {
            char e = src[pos++];
            switch (e) {
                case '"':  out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/':  out.push_back('/'); break;
                case 'n':  out.push_back('\n'); break;
                case 'r':  out.push_back('\r'); break;
                case 't':  out.push_back('\t'); break;
                case 'u': {
                    if (pos + 4 <= src.size()) {
                        uint32_t cp = static_cast<uint32_t>(std::stoul(src.substr(pos, 4), nullptr, 16));
                        pos += 4;
                        if (cp < 0x80) {
                            out.push_back(static_cast<char>(cp));
                        } else if (cp < 0x800) {
                            out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
                            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                        } else {
                            out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
                            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
                            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                        }
                    }
                    break;
                }
                default: out.push_back(e); break;
            }
        } else {
            out.push_back(c);
        }
    }
    return false;
}

size_t find_json_key_value(const std::string & src, const std::string & key) {
    const std::string needle = "\"" + key + "\"";
    size_t pos = src.find(needle);
    if (pos == std::string::npos) return std::string::npos;
    pos += needle.size();
    while (pos < src.size() && std::isspace(static_cast<unsigned char>(src[pos]))) ++pos;
    if (pos >= src.size() || src[pos] != ':') return std::string::npos;
    ++pos;
    while (pos < src.size() && std::isspace(static_cast<unsigned char>(src[pos]))) ++pos;
    return pos;
}

} // namespace

bool VoiceProfile::load_json(const std::string & path, std::string * err) {
    std::ifstream f(path);
    if (!f) {
        if (err) *err = "Failed to open voice JSON: " + path;
        return false;
    }
    std::ostringstream ss;
    ss << f.rdbuf();
    const std::string src = ss.str();

    name = std::filesystem::path(path).stem().string();

    // Parse transcript
    size_t tpos = find_json_key_value(src, "transcript");
    if (tpos == std::string::npos) tpos = find_json_key_value(src, "text");
    if (tpos == std::string::npos || !parse_json_string(src, tpos, transcript)) {
        if (err) *err = "Voice JSON missing 'transcript' string: " + path;
        return false;
    }

    // Parse language (optional, default "en")
    size_t lpos = find_json_key_value(src, "language");
    if (lpos == std::string::npos || !parse_json_string(src, lpos, language)) {
        language = "en";
    }

    // Parse optional speech_frames
    speech_frames = 0;
    size_t spos = find_json_key_value(src, "speech_frames");
    if (spos != std::string::npos && (std::isdigit(static_cast<unsigned char>(src[spos])) || src[spos] == '-')) {
        speech_frames = std::stoi(src.substr(spos));
    }

    auto parse_opt_float = [&](const std::string & src_str, const char * key, float & out_val) {
        size_t p = find_json_key_value(src_str, key);
        if (p != std::string::npos &&
            (std::isdigit(static_cast<unsigned char>(src_str[p])) || src_str[p] == '-' || src_str[p] == '.')) {
            try { out_val = std::stof(src_str.substr(p)); } catch (...) {}
        }
    };
    expr_cfg = VoiceExpressivenessConfig{};
    parse_opt_float(src, "steady_pos_temp", expr_cfg.steady_pos_temp);
    parse_opt_float(src, "balanced_pos_temp", expr_cfg.balanced_pos_temp);
    parse_opt_float(src, "expressive_pos_temp", expr_cfg.expressive_pos_temp);
    parse_opt_float(src, "expressive_speed_min", expr_cfg.expressive_speed_min);
    parse_opt_float(src, "expressive_speed_max", expr_cfg.expressive_speed_max);

    // Parse codes (flat or nested 2D array of integers)
    size_t cpos = find_json_key_value(src, "codes");
    if (cpos == std::string::npos || src[cpos] != '[') {
        if (err) *err = "Voice JSON missing 'codes' array: " + path;
        return false;
    }
    codes.clear();
    int depth = 0;
    size_t i = cpos;
    while (i < src.size()) {
        char c = src[i];
        if (c == '[') {
            ++depth;
            ++i;
        } else if (c == ']') {
            --depth;
            ++i;
            if (depth <= 0) break;
        } else if (std::isdigit(static_cast<unsigned char>(c)) || c == '-') {
            size_t j = i + (c == '-' ? 1 : 0);
            while (j < src.size() && std::isdigit(static_cast<unsigned char>(src[j]))) ++j;
            codes.push_back(std::stoi(src.substr(i, j - i)));
            i = j;
        } else {
            ++i;
        }
    }

    n_codebooks = 8;
    if (codes.empty() || (codes.size() % static_cast<size_t>(n_codebooks)) != 0) {
        if (err) *err = "Voice JSON 'codes' count not divisible by 8: " + path;
        return false;
    }
    n_frames = static_cast<int>(codes.size() / static_cast<size_t>(n_codebooks));
    return true;
}

bool VoiceProfile::save_binary(const std::string & path, std::string * err) const {
    std::ofstream f(path, std::ios::binary);
    if (!f) {
        if (err) *err = "Failed to open output voice file: " + path;
        return false;
    }
    auto put_u32 = [&](uint32_t v) { f.write(reinterpret_cast<const char *>(&v), 4); };
    f.write(kVoiceMagic, 8);
    put_u32(static_cast<uint32_t>(n_codebooks));
    put_u32(static_cast<uint32_t>(n_frames));
    put_u32(static_cast<uint32_t>(speech_frames));
    put_u32(static_cast<uint32_t>(language.size()));
    put_u32(static_cast<uint32_t>(transcript.size()));
    f.write(language.data(), static_cast<std::streamsize>(language.size()));
    f.write(transcript.data(), static_cast<std::streamsize>(transcript.size()));
    std::vector<int16_t> packed(codes.size());
    for (size_t i = 0; i < codes.size(); ++i) packed[i] = static_cast<int16_t>(codes[i]);
    f.write(reinterpret_cast<const char *>(packed.data()), static_cast<std::streamsize>(packed.size() * sizeof(int16_t)));
    return static_cast<bool>(f);
}

bool VoiceProfile::load_binary(const std::string & path, std::string * err) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        if (err) *err = "Failed to open voice binary: " + path;
        return false;
    }
    char magic[8];
    f.read(magic, 8);
    if (!f || std::memcmp(magic, kVoiceMagic, 8) != 0) {
        if (err) *err = "Invalid .voice magic: " + path;
        return false;
    }
    auto get_u32 = [&]() {
        uint32_t v = 0;
        f.read(reinterpret_cast<char *>(&v), 4);
        return v;
    };
    n_codebooks          = static_cast<int>(get_u32());
    n_frames             = static_cast<int>(get_u32());
    speech_frames        = static_cast<int>(get_u32());
    const uint32_t l_len = get_u32();
    const uint32_t t_len = get_u32();
    language.resize(l_len);
    transcript.resize(t_len);
    f.read(language.data(), l_len);
    f.read(transcript.data(), t_len);
    const size_t total = static_cast<size_t>(n_codebooks) * static_cast<size_t>(n_frames);
    std::vector<int16_t> packed(total);
    f.read(reinterpret_cast<char *>(packed.data()), static_cast<std::streamsize>(total * sizeof(int16_t)));
    if (!f) {
        if (err) *err = "Truncated .voice binary: " + path;
        return false;
    }
    codes.resize(total);
    for (size_t i = 0; i < total; ++i) codes[i] = static_cast<int32_t>(packed[i]);
    name = std::filesystem::path(path).stem().string();
    return true;
}

bool VoiceProfile::load_expr_sidecar(const std::string & voice_path) {
    namespace fs = std::filesystem;
    const fs::path vp(voice_path);
    const fs::path dir = vp.parent_path();
    const std::string stem = vp.stem().string();
    std::vector<fs::path> candidates;
    candidates.push_back(dir / (stem + ".expr.json"));
    const size_t sep = stem.find("__");
    if (sep != std::string::npos && sep > 0) {
        candidates.push_back(dir / (stem.substr(0, sep) + ".expr.json"));
    }
    auto parse_opt_float = [](const std::string & src_str, const char * key, float & out_val) {
        size_t p = find_json_key_value(src_str, key);
        if (p != std::string::npos &&
            (std::isdigit(static_cast<unsigned char>(src_str[p])) || src_str[p] == '-' || src_str[p] == '.')) {
            try { out_val = std::stof(src_str.substr(p)); } catch (...) {}
        }
    };
    for (const auto & cand : candidates) {
        std::error_code ec;
        if (!fs::is_regular_file(cand, ec)) continue;
        std::ifstream f(cand);
        if (!f) continue;
        std::ostringstream ss;
        ss << f.rdbuf();
        const std::string src = ss.str();
        parse_opt_float(src, "steady_pos_temp", expr_cfg.steady_pos_temp);
        parse_opt_float(src, "balanced_pos_temp", expr_cfg.balanced_pos_temp);
        parse_opt_float(src, "expressive_pos_temp", expr_cfg.expressive_pos_temp);
        parse_opt_float(src, "expressive_speed_min", expr_cfg.expressive_speed_min);
        parse_opt_float(src, "expressive_speed_max", expr_cfg.expressive_speed_max);
        return expr_cfg.has_override();
    }
    return false;
}

bool VoiceProfile::load_auto(const std::string & path, std::string * err) {
    bool ok = false;
    if (std::filesystem::path(path).extension() == ".json") {
        ok = load_json(path, err);
    } else {
        ok = load_binary(path, err);
    }
    if (ok) {
        (void) load_expr_sidecar(path);
    }
    return ok;
}

} // namespace llama_voice
