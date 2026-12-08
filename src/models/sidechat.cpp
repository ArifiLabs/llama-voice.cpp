#include "llama_voice/sidechat.hpp"
#include "llama_voice/bpe_tokenizer.hpp"
#include "llama_voice/platform.hpp"

#include <ggml-backend.h>
#include <ggml-cpu.h>
#include <ggml.h>
#include <gguf.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <regex>
#include <sstream>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace llama_voice {

namespace {

inline float gelu_exact(float x) noexcept {
    constexpr float kInvSqrt2 = 0.70710678118654752440f;
    return 0.5f * x * (1.0f + std::erff(x * kInvSqrt2));
}

inline float sigmoid_t(float x, float t) noexcept {
    return 1.0f / (1.0f + std::exp(-x / t));
}

std::string to_lower_ascii(std::string s) {
    for (char & c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

bool word_match_ci(const std::string & text, const std::string & needle, bool case_sensitive, size_t & first_pos, size_t & last_end) {
    if (needle.empty()) return false;
    const std::string hay = case_sensitive ? text : to_lower_ascii(text);
    const std::string ndl = case_sensitive ? needle : to_lower_ascii(needle);
    auto is_word = [](unsigned char c) { return std::isalnum(c) || c == '_'; };

    bool found = false;
    size_t pos = 0;
    while ((pos = hay.find(ndl, pos)) != std::string::npos) {
        const bool left_ok  = (pos == 0) || !is_word(static_cast<unsigned char>(hay[pos - 1]));
        const size_t end    = pos + ndl.size();
        const bool right_ok = (end >= hay.size()) || !is_word(static_cast<unsigned char>(hay[end]));
        if (left_ok && right_ok) {
            if (!found || pos < first_pos) first_pos = pos;
            if (!found || end > last_end)  last_end  = end;
            found = true;
        }
        pos += 1;
    }
    return found;
}

std::array<float, 31> compute_numbers_multi_turn(
    const std::string &               line,
    const SidechatAgent &             agent,
    const std::string &               speaker,
    const std::vector<SidechatTurn> & history,
    int                               over_agent) {
    static const std::regex kRoleRe(R"(\b(assistant|ai|bot)\b)", std::regex::ECMAScript | std::regex::icase);
    static const std::regex kOpenRe(R"(\b(anyone|anybody|someone|somebody|everyone|everybody|you guys|you all|y'all)\b)", std::regex::ECMAScript | std::regex::icase);
    static const std::regex kYouRe(R"(\byou(r|rs|'re|'ll|'ve|'d)?\b)", std::regex::ECMAScript | std::regex::icase);
    static const std::regex kVocRe(R"(^[^A-Za-z0-9_]*(?:hey |ok |okay |oh |so |right |well )?([A-Z][a-z]+)\s*[,!?])", std::regex::ECMAScript);
    static const std::regex kTrailVocRe(R"(,\s*([A-Z][a-z]+)\s*[?.!]*\s*$)", std::regex::ECMAScript);
    static const char * kDeviceWords[] = {"siri", "ok google", "hey google", "alexa", "cortana", "hey tv", "ok car"};

    std::array<float, 31> out{};
    const bool has_speaker = !speaker.empty();

    // Compute exact rhythm features matching sidechat/context.py & sidechat/train/features.py
    enum class Role { Agent, Speaker, Other, Unknown };
    std::vector<Role> roles;
    roles.reserve(history.size());
    int last_agent = -1;
    int agent_turns = 0;
    int speaker_turns = 0;
    std::unordered_set<std::string> other_speakers;

    for (size_t i = 0; i < history.size(); ++i) {
        const auto & t = history[i];
        if (t.is_agent) {
            roles.push_back(Role::Agent);
            last_agent = static_cast<int>(i);
            ++agent_turns;
        } else if (t.speaker.empty() || !has_speaker) {
            roles.push_back(Role::Unknown);
        } else if (t.speaker == speaker) {
            roles.push_back(Role::Speaker);
            ++speaker_turns;
        } else {
            roles.push_back(Role::Other);
            other_speakers.insert(t.speaker);
        }
    }

    // out[0..4]: turns_since_agent one-hot [0, 1, 2, >=3, None]
    if (last_agent < 0) {
        out[4] = 1.0f;
    } else {
        const int since = static_cast<int>(history.size()) - 1 - last_agent;
        if (since == 0) out[0] = 1.0f;
        else if (since == 1) out[1] = 1.0f;
        else if (since == 2) out[2] = 1.0f;
        else out[3] = 1.0f;
    }

    // out[5]: agent_last_asked
    bool agent_last_asked = false;
    if (last_agent >= 0) {
        const std::string & at = history[static_cast<size_t>(last_agent)].text;
        size_t end = at.size();
        while (end > 0 && std::isspace(static_cast<unsigned char>(at[end - 1]))) --end;
        agent_last_asked = (end > 0 && at[end - 1] == '?');
    }
    out[5] = agent_last_asked ? 1.0f : 0.0f;

    // out[6..8]: speaker_was_agent_partner [True, False, None]
    int partner = -1; // -1=None, 0=False, 1=True
    if (last_agent >= 0 && has_speaker) {
        Role last_non_agent = Role::Unknown;
        bool found = false;
        for (int i = last_agent - 1; i >= 0; --i) {
            if (roles[static_cast<size_t>(i)] != Role::Agent) {
                last_non_agent = roles[static_cast<size_t>(i)];
                found = true;
                break;
            }
        }
        if (found && last_non_agent != Role::Unknown) {
            partner = (last_non_agent == Role::Speaker) ? 1 : 0;
        }
    }
    out[6] = (partner == 1) ? 1.0f : 0.0f;
    out[7] = (partner == 0) ? 1.0f : 0.0f;
    out[8] = (partner < 0)  ? 1.0f : 0.0f;

    // out[9..13]: speaker_spoke_last, speaker_turns/8, agent_turns/8, others/5, turns/8
    out[9]  = (!roles.empty() && roles.back() == Role::Speaker) ? 1.0f : 0.0f;
    out[10] = static_cast<float>(std::min(speaker_turns, 8)) / 8.0f;
    out[11] = static_cast<float>(std::min(agent_turns, 8)) / 8.0f;
    out[12] = static_cast<float>(std::min<size_t>(other_speakers.size(), 5)) / 5.0f;
    out[13] = static_cast<float>(std::min<size_t>(history.size(), 8)) / 8.0f;

    // out[14..16]: over_agent [True, False, None]
    out[14] = (over_agent == 1) ? 1.0f : 0.0f;
    out[15] = (over_agent == 0) ? 1.0f : 0.0f;
    out[16] = (over_agent < 0)  ? 1.0f : 0.0f;

    // out[17..18]: speaker is not None, bool(people)
    out[17] = has_speaker ? 1.0f : 0.0f;
    out[18] = 0.0f;

    // _calls(line, req)
    bool called = false;
    size_t min_start = std::string::npos;
    size_t max_end   = 0;
    {
        size_t s = 0, e = 0;
        if (word_match_ci(line, agent.name, true, s, e)) {
            called = true; min_start = s; max_end = e;
        }
        for (const auto & al : agent.aliases) {
            if (word_match_ci(line, al, false, s, e)) {
                if (!called || s < min_start) min_start = s;
                if (!called || e > max_end)   max_end   = e;
                called = true;
            }
        }
    }
    size_t trimmed_len = line.size();
    while (trimmed_len > 0 && std::strchr(" ?.!, ", line[trimmed_len - 1]) != nullptr) {
        --trimmed_len;
    }
    const bool at_start = called && (min_start <= 12);
    const bool at_end   = called && (max_end + 2 >= trimmed_len);

    out[19] = called ? 1.0f : 0.0f;
    out[20] = at_start ? 1.0f : 0.0f;
    out[21] = at_end ? 1.0f : 0.0f;

    const std::string low = to_lower_ascii(line);
    bool dev_hit = false;
    for (const char * dw : kDeviceWords) {
        if (low.find(dw) != std::string::npos) { dev_hit = true; break; }
    }
    out[22] = std::regex_search(line, kRoleRe) ? 1.0f : 0.0f;
    out[23] = dev_hit ? 1.0f : 0.0f;
    out[24] = (line.find('?') != std::string::npos) ? 1.0f : 0.0f;
    out[25] = std::regex_search(line, kYouRe) ? 1.0f : 0.0f;
    out[26] = std::regex_search(line, kOpenRe) ? 1.0f : 0.0f;

    size_t n_words = 0;
    {
        std::istringstream iss(line);
        std::string w;
        while (iss >> w) ++n_words;
    }
    out[27] = static_cast<float>(std::min<size_t>(n_words, 30)) / 30.0f;
    out[28] = 0.0f; // other people in `req.people`

    std::smatch m;
    if (std::regex_search(line, m, kVocRe) && m.position(0) == 0 && m.size() > 1 && m[1].str() != agent.name) {
        out[29] = 1.0f;
    }
    if (std::regex_search(line, m, kTrailVocRe) && m.size() > 1 && m[1].str() != agent.name) {
        out[30] = 1.0f;
    }
    return out;
}

std::string format_agent_card(const SidechatAgent & a) {
    std::string card = "agent: " + a.name;
    if (!a.aliases.empty()) {
        card += " | also: ";
        for (size_t i = 0; i < a.aliases.size(); ++i) {
            if (i) card += ", ";
            card += a.aliases[i];
        }
    }
    if (!a.role.empty()) {
        card += " | " + a.role;
    }
    return card;
}

void linear_f32(const float * x, int in_d, const float * w, const float * b, int out_d, float * y) noexcept {
    // w is [out_d, in_d] row-major
    for (int o = 0; o < out_d; ++o) {
        const float * row = w + static_cast<size_t>(o) * in_d;
        float acc = b ? b[o] : 0.0f;
        for (int i = 0; i < in_d; ++i) acc += x[i] * row[i];
        y[o] = acc;
    }
}

struct EncLayer {
    ggml_tensor * attn_norm = nullptr;
    ggml_tensor * mlp_norm  = nullptr;
    ggml_tensor * attn_qkv  = nullptr;
    ggml_tensor * attn_out  = nullptr;
    ggml_tensor * mlp_wi    = nullptr;
    ggml_tensor * mlp_wo    = nullptr;
};

bool copy_f32(ggml_context * ctx, const char * name, std::vector<float> & dst, std::string * err) {
    ggml_tensor * t = ggml_get_tensor(ctx, name);
    if (!t || t->type != GGML_TYPE_F32) {
        if (err) *err = std::string("Missing or non-F32 Sidechat tensor: ") + name;
        return false;
    }
    const size_t n = static_cast<size_t>(ggml_nelements(t));
    dst.resize(n);
    std::memcpy(dst.data(), t->data, n * sizeof(float));
    return true;
}

} // namespace

struct SidechatModel::Impl {
    bool             loaded       = false;
    int              cpu_threads  = 4;
    int              d_model      = 384;
    int              n_layers     = 10;
    int              n_heads      = 6;
    int              head_dim     = 64;
    int              ffn_dim      = 576;
    int              global_every = 3;
    int              local_window = 64;
    float            rope_theta   = 160000.0f;
    int              cross_heads  = 4;
    int              cross_hd     = 96;
    int              ctx_len      = 320;
    int              line_len     = 96;
    int32_t          cls_id       = 50281;
    int32_t          sep_id       = 50282;

    float            temp_intent  = 1.1f;
    float            temp_respond = 1.05f;
    float            temp_unclear = 1.15f;
    float            th_respond   = 0.55f;
    float            th_wait      = 0.45f;
    float            th_open      = 0.60f;

    BpeTokenizer          tok;
    ggml_backend_t        backend      = nullptr;
    ggml_gallocr_t        gallocr      = nullptr;
    std::vector<uint8_t>  graph_buf;
    ggml_context *        w_ctx        = nullptr;
    ggml_backend_buffer_t w_buf        = nullptr;
    platform::MappedFile  mapped;

    ggml_tensor *    tok_emb      = nullptr;
    ggml_tensor *    emb_norm     = nullptr;
    ggml_tensor *    final_norm   = nullptr;
    std::vector<EncLayer> layers;

    // Cross-attention & classifier head weights (FP32)
    std::vector<float> q_w, q_b, k_w, k_b, v_w, v_b, o_w, o_b;
    std::vector<float> num_w, num_b, mix_w, mix_b;
    std::vector<float> intent_w, intent_b, respond_w, respond_b, unclear_w, unclear_b;

    // Cached context tower (K, V, mean-pooled C) keyed on exact rendered context text
    mutable std::mutex mu;
    SidechatAgent      agent;
    std::string        agent_card;
    std::string        cached_ctx_str;
    int                cached_ctx_T = 0;
    std::vector<float> cached_ctx_pool; // [d_model]
    std::vector<float> cached_ctx_k;    // [Tc, d_model]
    std::vector<float> cached_ctx_v;    // [Tc, d_model]

    void free_all() {
        loaded = false;
        layers.clear();
        if (gallocr) { ggml_gallocr_free(gallocr);         gallocr = nullptr; }
        if (backend) { ggml_backend_free(backend);         backend = nullptr; }
        if (w_buf)   { ggml_backend_buffer_free(w_buf);    w_buf   = nullptr; }
        if (w_ctx)   { ggml_free(w_ctx);                   w_ctx   = nullptr; }
        mapped.close();
        graph_buf.clear();
    }

    std::vector<int32_t> encode_ids(const std::string & text, int limit) const {
        auto body = tok.encode(text);
        std::vector<int32_t> ids;
        ids.reserve(std::min<size_t>(body.size() + 2, static_cast<size_t>(limit)));
        ids.push_back(cls_id);
        const size_t max_body = (limit > 2) ? static_cast<size_t>(limit - 2) : 0;
        const size_t n = std::min(body.size(), max_body);
        ids.insert(ids.end(), body.begin(), body.begin() + static_cast<ptrdiff_t>(n));
        ids.push_back(sep_id);
        return ids;
    }

    // Run the 10-layer ModernBERT encoder on `ids` -> returns [T, d_model] row-major floats.
    std::vector<float> encode_sequence(const std::vector<int32_t> & ids) {
        const int T = static_cast<int>(ids.size());
        if (graph_buf.size() < 4u * 1024u * 1024u) {
            graph_buf.resize(4u * 1024u * 1024u);
        }
        ggml_init_params gparams{graph_buf.size(), graph_buf.data(), true};
        ggml_context * gctx = ggml_init(gparams);

        ggml_tensor * t_ids = ggml_new_tensor_1d(gctx, GGML_TYPE_I32, T);
        ggml_set_input(t_ids);
        ggml_tensor * t_pos = ggml_new_tensor_1d(gctx, GGML_TYPE_I32, T);
        ggml_set_input(t_pos);
        ggml_tensor * t_lmask = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, T, T);
        ggml_set_input(t_lmask);

        ggml_tensor * x = ggml_get_rows(gctx, tok_emb, t_ids); // [D, T]
        x = ggml_mul(gctx, ggml_norm(gctx, x, 1e-5f), emb_norm);

        const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

        for (int l = 0; l < n_layers; ++l) {
            const auto & blk = layers[static_cast<size_t>(l)];
            ggml_tensor * h = (l == 0) ? x : ggml_mul(gctx, ggml_norm(gctx, x, 1e-5f), blk.attn_norm);

            // QKV: [3*D, T] -> view Q, K, V each [head_dim, n_heads, T]
            ggml_tensor * qkv = ggml_mul_mat(gctx, blk.attn_qkv, h); // [1152, T]
            const size_t row_nb = qkv->nb[1];
            const size_t d_nb   = static_cast<size_t>(d_model) * sizeof(float);

            ggml_tensor * q = ggml_view_3d(gctx, qkv, head_dim, n_heads, T,
                                           static_cast<size_t>(head_dim) * sizeof(float), row_nb, 0);
            ggml_tensor * k = ggml_view_3d(gctx, qkv, head_dim, n_heads, T,
                                           static_cast<size_t>(head_dim) * sizeof(float), row_nb, d_nb);
            ggml_tensor * v = ggml_view_3d(gctx, qkv, head_dim, n_heads, T,
                                           static_cast<size_t>(head_dim) * sizeof(float), row_nb, 2 * d_nb);

            q = ggml_cont(gctx, q);
            k = ggml_cont(gctx, k);
            q = ggml_rope_ext(gctx, q, t_pos, nullptr, head_dim, GGML_ROPE_TYPE_NEOX, 0,
                              rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
            k = ggml_rope_ext(gctx, k, t_pos, nullptr, head_dim, GGML_ROPE_TYPE_NEOX, 0,
                              rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);

            // Permute to [head_dim, T, n_heads]
            ggml_tensor * qp = ggml_cont(gctx, ggml_permute(gctx, q, 0, 2, 1, 3));
            ggml_tensor * kp = ggml_cont(gctx, ggml_permute(gctx, k, 0, 2, 1, 3));
            ggml_tensor * vp = ggml_cont(gctx, ggml_permute(gctx, v, 1, 2, 0, 3)); // [T, head_dim, n_heads]? wait:
            // v is [head_dim(0), n_heads(1), T(2)]. Permute(1, 2, 0, 3) -> old0->1(head_dim), old1->2(n_heads), old2->0(T) => [T, head_dim, n_heads]!

            // scores: mul_mat(kp [hd, T_k, H], qp [hd, T_q, H]) -> [T_k, T_q, H]
            ggml_tensor * scores = ggml_scale(gctx, ggml_mul_mat(gctx, kp, qp), scale);
            if ((l % global_every) != 0) {
                scores = ggml_add(gctx, scores, t_lmask);
            }
            ggml_tensor * probs = ggml_soft_max(gctx, scores);

            // attn_ctx: mul_mat(vp [T_k, hd, H], probs [T_k, T_q, H]) -> [hd, T_q, H]
            ggml_tensor * attn_ctx = ggml_mul_mat(gctx, vp, probs);
            // Permute [hd(0), T(1), H(2)] -> [hd(0), H(1), T(2)] then reshape [D, T]
            attn_ctx = ggml_cont(gctx, ggml_permute(gctx, attn_ctx, 0, 2, 1, 3));
            attn_ctx = ggml_reshape_2d(gctx, attn_ctx, d_model, T);

            x = ggml_add(gctx, x, ggml_mul_mat(gctx, blk.attn_out, attn_ctx));

            // GeGLU MLP
            ggml_tensor * m  = ggml_mul(gctx, ggml_norm(gctx, x, 1e-5f), blk.mlp_norm);
            ggml_tensor * wi = ggml_mul_mat(gctx, blk.mlp_wi, m); // [2*ffn, T]
            ggml_tensor * gate = ggml_cont(gctx, ggml_view_2d(gctx, wi, ffn_dim, T, wi->nb[1], 0));
            ggml_tensor * up   = ggml_cont(gctx, ggml_view_2d(gctx, wi, ffn_dim, T, wi->nb[1],
                                                              static_cast<size_t>(ffn_dim) * sizeof(float)));
            ggml_tensor * act  = ggml_mul(gctx, ggml_gelu_erf(gctx, gate), up);
            x = ggml_add(gctx, x, ggml_mul_mat(gctx, blk.mlp_wo, act));
        }

        ggml_tensor * out = ggml_mul(gctx, ggml_norm(gctx, x, 1e-5f), final_norm);
        ggml_set_output(out);

        ggml_cgraph * gf = ggml_new_graph_custom(gctx, 2048, false);
        ggml_build_forward_expand(gf, out);

        if (!gallocr) {
            gallocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
        }
        ggml_gallocr_alloc_graph(gallocr, gf);

        std::vector<int32_t> pos(static_cast<size_t>(T));
        for (int i = 0; i < T; ++i) pos[static_cast<size_t>(i)] = i;
        std::vector<float> lmask(static_cast<size_t>(T) * T, 0.0f);
        for (int q_i = 0; q_i < T; ++q_i) {
            for (int k_i = 0; k_i < T; ++k_i) {
                if (std::abs(q_i - k_i) > local_window) {
                    lmask[static_cast<size_t>(q_i) * T + k_i] = -1e9f;
                }
            }
        }
        ggml_backend_tensor_set(t_ids, ids.data(), 0, static_cast<size_t>(T) * sizeof(int32_t));
        ggml_backend_tensor_set(t_pos, pos.data(), 0, static_cast<size_t>(T) * sizeof(int32_t));
        ggml_backend_tensor_set(t_lmask, lmask.data(), 0, lmask.size() * sizeof(float));

        ggml_backend_graph_compute(backend, gf);

        std::vector<float> result(static_cast<size_t>(T) * d_model);
        ggml_backend_tensor_get(out, result.data(), 0, result.size() * sizeof(float));

        ggml_free(gctx);
        return result;
    }

    void encode_context_if_changed_locked(const std::string & ctx_str) {
        if (ctx_str == cached_ctx_str && cached_ctx_T > 0) return;
        const auto c_ids = encode_ids(ctx_str, ctx_len);
        const auto C = encode_sequence(c_ids); // [Tc, D]
        const int Tc = static_cast<int>(c_ids.size());
        cached_ctx_str = ctx_str;
        cached_ctx_T   = Tc;

        cached_ctx_pool.assign(static_cast<size_t>(d_model), 0.0f);
        cached_ctx_k.resize(static_cast<size_t>(Tc) * d_model);
        cached_ctx_v.resize(static_cast<size_t>(Tc) * d_model);

        for (int t = 0; t < Tc; ++t) {
            const float * c_row = C.data() + static_cast<size_t>(t) * d_model;
            for (int d = 0; d < d_model; ++d) cached_ctx_pool[static_cast<size_t>(d)] += c_row[d];
            linear_f32(c_row, d_model, k_w.data(), k_b.data(), d_model, cached_ctx_k.data() + static_cast<size_t>(t) * d_model);
            linear_f32(c_row, d_model, v_w.data(), v_b.data(), d_model, cached_ctx_v.data() + static_cast<size_t>(t) * d_model);
        }
        const float inv_tc = 1.0f / static_cast<float>(std::max(1, Tc));
        for (float & v : cached_ctx_pool) v *= inv_tc;
    }

    void refresh_agent_cache_locked() {
        agent_card = format_agent_card(agent);
        cached_ctx_str.clear();
        encode_context_if_changed_locked(agent_card + "\n(start of the conversation)");
    }
};

SidechatModel::SidechatModel() : impl_(std::make_unique<Impl>()) {}
SidechatModel::~SidechatModel() { if (impl_) impl_->free_all(); }
SidechatModel::SidechatModel(SidechatModel &&) noexcept = default;
SidechatModel & SidechatModel::operator=(SidechatModel &&) noexcept = default;

bool SidechatModel::is_loaded() const noexcept {
    return impl_ && impl_->loaded;
}

void SidechatModel::unload() {
    if (impl_) impl_->free_all();
}

bool SidechatModel::load(const std::string & gguf_path, int cpu_threads, std::string * err) {
    unload();
    ggml_context * ctx = nullptr;
    // Prefer zero-copy read-only mmap (~37 MiB stays in clean kernel page cache instead of private heap/swap!)
    const bool use_mmap = impl_->mapped.open(gguf_path, nullptr);
    gguf_init_params params{/*no_alloc=*/use_mmap, &ctx};
    gguf_context * gctx = gguf_init_from_file(gguf_path.c_str(), params);
    if (!gctx || !ctx) {
        if (err) *err = "Failed to load Sidechat GGUF: " + gguf_path;
        if (gctx) gguf_free(gctx);
        if (ctx)  ggml_free(ctx);
        impl_->mapped.close();
        return false;
    }

    impl_->w_ctx       = ctx;
    impl_->cpu_threads = std::max(1, cpu_threads);

    if (use_mmap) {
        const size_t data_off = gguf_get_data_offset(gctx);
        if (data_off >= impl_->mapped.size()) {
            gguf_free(gctx);
            impl_->free_all();
            if (err) *err = "Invalid GGUF data offset in Sidechat: " + gguf_path;
            return false;
        }
        uint8_t * base = impl_->mapped.data() + data_off;
        const size_t data_sz = impl_->mapped.size() - data_off;
        impl_->w_buf = ggml_backend_cpu_buffer_from_ptr(base, data_sz);
        if (!impl_->w_buf) {
            gguf_free(gctx);
            impl_->free_all();
            if (err) *err = "Failed to wrap mmap buffer for Sidechat";
            return false;
        }
        const int64_t n_tensors = gguf_get_n_tensors(gctx);
        for (int64_t i = 0; i < n_tensors; ++i) {
            const char * tname = gguf_get_tensor_name(gctx, i);
            ggml_tensor * t = ggml_get_tensor(ctx, tname);
            if (!t) continue;
            const size_t toff = gguf_get_tensor_offset(gctx, i);
            if (toff + ggml_nbytes(t) > data_sz) {
                gguf_free(gctx);
                impl_->free_all();
                if (err) *err = std::string("Truncated Sidechat tensor in mmap: ") + tname;
                return false;
            }
            t->data   = base + toff;
            t->buffer = impl_->w_buf;
        }
    }

    auto get_u32 = [&](const char * k, uint32_t def) -> int {
        const int64_t idx = gguf_find_key(gctx, k);
        return (idx >= 0) ? static_cast<int>(gguf_get_val_u32(gctx, idx)) : static_cast<int>(def);
    };
    auto get_f32 = [&](const char * k, float def) -> float {
        const int64_t idx = gguf_find_key(gctx, k);
        return (idx >= 0) ? gguf_get_val_f32(gctx, idx) : def;
    };

    impl_->d_model      = get_u32("sidechat.d_model", 384);
    impl_->n_layers     = get_u32("sidechat.n_layers", 10);
    impl_->n_heads      = get_u32("sidechat.n_heads", 6);
    impl_->head_dim     = get_u32("sidechat.head_dim", 64);
    impl_->ffn_dim      = get_u32("sidechat.ffn_dim", 576);
    impl_->global_every = get_u32("sidechat.global_every", 3);
    impl_->local_window = get_u32("sidechat.local_window", 64);
    impl_->rope_theta   = get_f32("sidechat.rope_theta", 160000.0f);
    impl_->cross_heads  = get_u32("sidechat.cross_heads", 4);
    impl_->cross_hd     = get_u32("sidechat.cross_head_dim", 96);
    impl_->ctx_len      = get_u32("sidechat.ctx_len", 320);
    impl_->line_len     = get_u32("sidechat.line_len", 96);
    impl_->cls_id       = get_u32("sidechat.cls_id", 50281);
    impl_->sep_id       = get_u32("sidechat.sep_id", 50282);
    impl_->temp_intent  = get_f32("sidechat.temp_intent", 1.1f);
    impl_->temp_respond = get_f32("sidechat.temp_respond", 1.05f);
    impl_->temp_unclear = get_f32("sidechat.temp_unclear", 1.15f);
    impl_->th_respond   = get_f32("sidechat.thresh_respond", 0.55f);
    impl_->th_wait      = get_f32("sidechat.thresh_wait", 0.45f);
    impl_->th_open      = get_f32("sidechat.thresh_open", 0.60f);

    if (!impl_->tok.load_from_gguf(gctx, err)) {
        gguf_free(gctx);
        impl_->free_all();
        return false;
    }
    gguf_free(gctx);
    gctx = nullptr;

    auto req_t = [&](const std::string & name) -> ggml_tensor * {
        ggml_tensor * t = ggml_get_tensor(ctx, name.c_str());
        if (!t && err) *err = "Missing Sidechat tensor: " + name;
        return t;
    };

    impl_->tok_emb    = req_t("enc.tok_emb");
    impl_->emb_norm   = req_t("enc.emb_norm.weight");
    impl_->final_norm = req_t("enc.final_norm.weight");
    if (!impl_->tok_emb || !impl_->emb_norm || !impl_->final_norm) {
        impl_->free_all();
        return false;
    }

    impl_->layers.resize(static_cast<size_t>(impl_->n_layers));
    for (int l = 0; l < impl_->n_layers; ++l) {
        auto & blk = impl_->layers[static_cast<size_t>(l)];
        const std::string p = "enc.blk." + std::to_string(l);
        if (l > 0) blk.attn_norm = req_t(p + ".attn_norm.weight");
        blk.mlp_norm = req_t(p + ".mlp_norm.weight");
        blk.attn_qkv = req_t(p + ".attn_qkv.weight");
        blk.attn_out = req_t(p + ".attn_out.weight");
        blk.mlp_wi   = req_t(p + ".mlp_wi.weight");
        blk.mlp_wo   = req_t(p + ".mlp_wo.weight");
        if ((l > 0 && !blk.attn_norm) || !blk.mlp_norm || !blk.attn_qkv ||
            !blk.attn_out || !blk.mlp_wi || !blk.mlp_wo) {
            impl_->free_all();
            return false;
        }
    }

    if (!copy_f32(ctx, "head.q.weight",       impl_->q_w,       err) ||
        !copy_f32(ctx, "head.q.bias",         impl_->q_b,       err) ||
        !copy_f32(ctx, "head.k.weight",       impl_->k_w,       err) ||
        !copy_f32(ctx, "head.k.bias",         impl_->k_b,       err) ||
        !copy_f32(ctx, "head.v.weight",       impl_->v_w,       err) ||
        !copy_f32(ctx, "head.v.bias",         impl_->v_b,       err) ||
        !copy_f32(ctx, "head.o.weight",       impl_->o_w,       err) ||
        !copy_f32(ctx, "head.o.bias",         impl_->o_b,       err) ||
        !copy_f32(ctx, "head.num.weight",     impl_->num_w,     err) ||
        !copy_f32(ctx, "head.num.bias",       impl_->num_b,     err) ||
        !copy_f32(ctx, "head.mix.weight",     impl_->mix_w,     err) ||
        !copy_f32(ctx, "head.mix.bias",       impl_->mix_b,     err) ||
        !copy_f32(ctx, "head.intent.weight",  impl_->intent_w,  err) ||
        !copy_f32(ctx, "head.intent.bias",    impl_->intent_b,  err) ||
        !copy_f32(ctx, "head.respond.weight", impl_->respond_w, err) ||
        !copy_f32(ctx, "head.respond.bias",   impl_->respond_b, err) ||
        !copy_f32(ctx, "head.unclear.weight", impl_->unclear_w, err) ||
        !copy_f32(ctx, "head.unclear.bias",   impl_->unclear_b, err)) {
        impl_->free_all();
        return false;
    }

    impl_->backend = ggml_backend_cpu_init();
    if (!impl_->backend) {
        if (err) *err = "Failed to initialize ggml CPU backend for Sidechat";
        impl_->free_all();
        return false;
    }
    ggml_backend_cpu_set_n_threads(impl_->backend, impl_->cpu_threads);
    impl_->loaded = true;

    // Pre-cache default generic agent context
    std::lock_guard<std::mutex> lk(impl_->mu);
    impl_->refresh_agent_cache_locked();
    return true;
}

void SidechatModel::set_agent(const SidechatAgent & agent) {
    if (!is_loaded()) return;
    std::lock_guard<std::mutex> lk(impl_->mu);
    impl_->agent = agent;
    impl_->refresh_agent_cache_locked();
}

SidechatResult SidechatModel::evaluate(const std::string & text, const std::string & speaker) const {
    return evaluate(text, speaker, {}, -1);
}

SidechatResult SidechatModel::evaluate(
    const std::string &               text,
    const std::string &               speaker,
    const std::vector<SidechatTurn> & history,
    int                               over_agent) const {
    SidechatResult res;
    if (!is_loaded()) return res;

    const auto t0 = std::chrono::steady_clock::now();
    std::lock_guard<std::mutex> lk(impl_->mu);

    // Build exact sidechat-tt-0.1 speaker slots & context text (dropping oldest turns if > ctx_len)
    auto render_context = [&](size_t start_idx, std::unordered_map<std::string, int> & slots) -> std::string {
        slots.clear();
        for (size_t i = start_idx; i < history.size(); ++i) {
            const auto & ht = history[i];
            if (!ht.is_agent && !ht.speaker.empty()) {
                if (slots.find(ht.speaker) == slots.end()) {
                    slots[ht.speaker] = static_cast<int>(slots.size()) + 1;
                }
            }
        }
        if (start_idx >= history.size()) {
            return impl_->agent_card + "\n(start of the conversation)";
        }
        std::string out = impl_->agent_card;
        for (size_t i = start_idx; i < history.size(); ++i) {
            const auto & ht = history[i];
            std::string tag = ht.is_agent ? "agent" : (ht.speaker.empty() ? "unknown" : ("p" + std::to_string(slots[ht.speaker])));
            out += "\n[" + tag + "] " + ht.text;
        }
        return out;
    };

    std::unordered_map<std::string, int> slots;
    std::string ctx_str;
    if (history.empty()) {
        ctx_str = impl_->agent_card + "\n(start of the conversation)";
    } else {
        size_t start_idx = (history.size() > 8) ? (history.size() - 8) : 0;
        while (true) {
            ctx_str = render_context(start_idx, slots);
            if (start_idx >= history.size()) break;
            if (static_cast<int>(impl_->tok.encode(ctx_str).size()) + 2 <= impl_->ctx_len) break;
            ++start_idx;
        }
    }
    impl_->encode_context_if_changed_locked(ctx_str);

    std::string tag;
    if (speaker.empty()) {
        tag = "unknown";
    } else {
        auto it = slots.find(speaker);
        tag = (it != slots.end()) ? ("p" + std::to_string(it->second)) : "new";
    }
    const std::string over_str = (over_agent == 1) ? " (over the agent)" : "";
    const std::string line_str = impl_->agent_card + "\n>> [" + tag + "]" + over_str + " " + text;
    const auto l_ids = impl_->encode_ids(line_str, impl_->line_len);
    const auto L = impl_->encode_sequence(l_ids); // [Tl, D]
    const int Tl = static_cast<int>(l_ids.size());
    const int Tc = impl_->cached_ctx_T;
    const int D  = impl_->d_model;
    const int H  = impl_->cross_heads;
    const int Hd = impl_->cross_hd;

    // Mean-pool L and project Q = L @ Wq + bq
    std::vector<float> pool_L(static_cast<size_t>(D), 0.0f);
    std::vector<float> Q(static_cast<size_t>(Tl) * D);
    for (int t = 0; t < Tl; ++t) {
        const float * l_row = L.data() + static_cast<size_t>(t) * D;
        for (int d = 0; d < D; ++d) pool_L[static_cast<size_t>(d)] += l_row[d];
        linear_f32(l_row, D, impl_->q_w.data(), impl_->q_b.data(), D, Q.data() + static_cast<size_t>(t) * D);
    }
    const float inv_tl = 1.0f / static_cast<float>(std::max(1, Tl));
    for (float & v : pool_L) v *= inv_tl;

    // 4-head Cross-Attention: Q [Tl, H, Hd] x K_ctx [Tc, H, Hd] -> V_ctx [Tc, H, Hd] -> O -> mean pool_X
    const float inv_sqrt_hd = 1.0f / std::sqrt(static_cast<float>(Hd));
    std::vector<float> attn_out(static_cast<size_t>(Tl) * D, 0.0f);
    std::vector<float> scores(static_cast<size_t>(Tc));
    for (int h = 0; h < H; ++h) {
        const int hoff = h * Hd;
        for (int ti = 0; ti < Tl; ++ti) {
            const float * qv = Q.data() + static_cast<size_t>(ti) * D + hoff;
            float max_s = -1e30f;
            for (int tj = 0; tj < Tc; ++tj) {
                const float * kv = impl_->cached_ctx_k.data() + static_cast<size_t>(tj) * D + hoff;
                float dot = 0.0f;
                for (int d = 0; d < Hd; ++d) dot += qv[d] * kv[d];
                const float s = dot * inv_sqrt_hd;
                scores[static_cast<size_t>(tj)] = s;
                if (s > max_s) max_s = s;
            }
            float sum_e = 0.0f;
            for (int tj = 0; tj < Tc; ++tj) {
                scores[static_cast<size_t>(tj)] = std::exp(scores[static_cast<size_t>(tj)] - max_s);
                sum_e += scores[static_cast<size_t>(tj)];
            }
            const float inv_s = 1.0f / std::max(sum_e, 1e-12f);
            float * dst = attn_out.data() + static_cast<size_t>(ti) * D + hoff;
            for (int tj = 0; tj < Tc; ++tj) {
                const float p = scores[static_cast<size_t>(tj)] * inv_s;
                const float * vv = impl_->cached_ctx_v.data() + static_cast<size_t>(tj) * D + hoff;
                for (int d = 0; d < Hd; ++d) dst[d] += p * vv[d];
            }
        }
    }

    std::vector<float> pool_X(static_cast<size_t>(D), 0.0f);
    std::vector<float> o_row(static_cast<size_t>(D));
    for (int t = 0; t < Tl; ++t) {
        linear_f32(attn_out.data() + static_cast<size_t>(t) * D, D, impl_->o_w.data(), impl_->o_b.data(), D, o_row.data());
        for (int d = 0; d < D; ++d) pool_X[static_cast<size_t>(d)] += o_row[static_cast<size_t>(d)];
    }
    for (float & v : pool_X) v *= inv_tl;

    // 31-dim rhythm + lexical feature vector -> 64-dim GELU
    const auto num = compute_numbers_multi_turn(text, impl_->agent, speaker, history, over_agent);
    float num_h[64];
    linear_f32(num.data(), 31, impl_->num_w.data(), impl_->num_b.data(), 64, num_h);
    for (float & v : num_h) v = gelu_exact(v);

    // Concat [pool_L (384), pool_C (384), pool_X (384), num_h (64)] = 1216 -> 256 GELU
    std::vector<float> feat(static_cast<size_t>(3 * D + 64));
    std::memcpy(feat.data(),               pool_L.data(),                 static_cast<size_t>(D) * sizeof(float));
    std::memcpy(feat.data() + D,           impl_->cached_ctx_pool.data(), static_cast<size_t>(D) * sizeof(float));
    std::memcpy(feat.data() + 2 * D,       pool_X.data(),                 static_cast<size_t>(D) * sizeof(float));
    std::memcpy(feat.data() + 3 * D,       num_h,                         64 * sizeof(float));

    float mix_h[256];
    linear_f32(feat.data(), 3 * D + 64, impl_->mix_w.data(), impl_->mix_b.data(), 256, mix_h);
    for (float & v : mix_h) v = gelu_exact(v);

    // Classifier heads
    float intent_logits[5];
    float respond_logit = 0.0f;
    float unclear_logit = 0.0f;
    linear_f32(mix_h, 256, impl_->intent_w.data(),  impl_->intent_b.data(),  5, intent_logits);
    linear_f32(mix_h, 256, impl_->respond_w.data(), impl_->respond_b.data(), 1, &respond_logit);
    linear_f32(mix_h, 256, impl_->unclear_w.data(), impl_->unclear_b.data(), 1, &unclear_logit);

    float max_i = -1e30f;
    for (int i = 0; i < 5; ++i) max_i = std::max(max_i, intent_logits[i] / impl_->temp_intent);
    float sum_i = 0.0f;
    float probs[5];
    for (int i = 0; i < 5; ++i) {
        probs[i] = std::exp(intent_logits[i] / impl_->temp_intent - max_i);
        sum_i += probs[i];
    }
    for (int i = 0; i < 5; ++i) probs[i] /= sum_i;

    res.direct  = probs[0];
    res.open    = probs[2];
    res.respond = sigmoid_t(respond_logit, impl_->temp_respond);
    res.unclear = sigmoid_t(unclear_logit, impl_->temp_unclear);
    if (res.respond >= impl_->th_respond) {
        res.decision = "respond";
    } else if (res.respond >= impl_->th_wait || res.open >= impl_->th_open) {
        res.decision = "wait";
    } else {
        res.decision = "ignore";
    }
    res.total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return res;
}

std::pair<std::string, std::string> SidechatModel::gate_transcript(
    const std::string & text,
    float               drop_below,
    float               open_below) const {
    return gate_transcript(text, drop_below, open_below, {}, "Speaker 1", -1);
}

std::pair<std::string, std::string> SidechatModel::gate_transcript(
    const std::string &               text,
    float                             drop_below,
    float                             open_below,
    const std::vector<SidechatTurn> & history,
    const std::string &               speaker,
    int                               over_agent) const {
    auto r = evaluate(text, speaker, history, over_agent);
    char note[160];
    if (r.decision == "ignore" && r.respond < drop_below && r.open < open_below) {
        std::snprintf(note, sizeof(note), "Sidechat-GGUF: DROP (%s, resp=%.3f, open=%.3f, h=%zu, %.1f ms)",
                      r.decision.c_str(), r.respond, r.open, history.size(), r.total_ms);
        return {"", note};
    }
    std::snprintf(note, sizeof(note), "Sidechat-GGUF: pass (%s, resp=%.3f, open=%.3f, h=%zu, %.1f ms)",
                  r.decision.c_str(), r.respond, r.open, history.size(), r.total_ms);
    return {text, note};
}

} // namespace llama_voice
