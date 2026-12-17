#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

struct gguf_context;

namespace llama_voice {

class BpeTokenizer {
public:
    bool load_from_gguf(gguf_context * gctx, std::string * err = nullptr);
    bool is_loaded() const noexcept { return !id_to_token_.empty(); }

    // Encode UTF-8 text (including special tokens like <|denoise|>) to token IDs.
    std::vector<int32_t> encode(const std::string & text) const;

    // Decode token IDs back to raw token strings (for debugging).
    std::string decode_debug(const std::vector<int32_t> & ids) const;

    // Decode GPT-2/Qwen byte-level BPE token IDs back to clean UTF-8 text.
    std::string decode_utf8(const std::vector<int32_t> & ids, bool skip_special = true) const;
    std::string decode_token_utf8(int32_t id, bool skip_special = true) const;

    size_t vocab_size() const noexcept { return id_to_token_.size(); }
    int32_t eos_id() const noexcept { return eos_id_; }
    int32_t pad_id() const noexcept { return pad_id_; }

    // Reverb-TTS & OmniVoice text helpers (matching reverb_tts/text.py and omnivoice/models/omnivoice.py).
    static std::string clean_text(const std::string & text, bool keep_brackets = false);
    static std::string format_reverb_prompt(const std::string & text,
                                            const std::string & reference_text,
                                            const std::string & language = "en");
    static std::string format_omnivoice_prompt(const std::string & text,
                                               const std::string & reference_text = "",
                                               const std::string & language       = "None",
                                               const std::string & instruct       = "None",
                                               bool                denoise        = true);
    static int estimate_frames(const std::string & text,
                               const std::string & reference_text,
                               int reference_frames,
                               float speed = 1.0f);
    static std::vector<std::string> split_text(const std::string & text,
                                               const std::string & reference_text,
                                               int reference_frames,
                                               int longest_frames = 750,
                                               int piece_frames   = 375);

private:
    void bpe_encode_chunk(const std::string & chunk, std::vector<int32_t> & out) const;
    static std::vector<std::string> pretokenize_qwen2(const std::string & text);

    std::vector<std::string>                    id_to_token_;
    std::unordered_map<std::string, int32_t>    token_to_id_;
    std::unordered_map<std::string, int32_t>    merge_ranks_;
    std::vector<std::pair<std::string, int32_t>> special_tokens_; // sorted longest-first
    std::unordered_map<std::string, uint8_t>     utf8_to_byte_;
    std::vector<uint8_t>                         is_special_id_;
    std::string                                  byte_to_utf8_[256];
    int32_t                                     eos_id_ = 62004;
    int32_t                                     pad_id_ = 62002;
};

} // namespace llama_voice
