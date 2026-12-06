#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace llama_voice::g2p {

// Pure C++20 zero-dependency rule-based grapheme-to-IPA phonemizer for Romance languages
// (French, Spanish, Italian, Brazilian Portuguese) outputting strictly valid Kokoro-82M IPA symbols.
namespace detail {

inline std::vector<uint32_t> utf8_to_u32(const std::string & s) {
    std::vector<uint32_t> out;
    out.reserve(s.size());
    size_t i = 0;
    while (i < s.size()) {
        const uint8_t c = static_cast<uint8_t>(s[i]);
        uint32_t cp = 0;
        if (c < 0x80) { cp = c; i += 1; }
        else if ((c & 0xE0) == 0xC0 && i + 1 < s.size()) {
            cp = ((c & 0x1F) << 6) | (static_cast<uint8_t>(s[i + 1]) & 0x3F); i += 2;
        } else if ((c & 0xF0) == 0xE0 && i + 2 < s.size()) {
            cp = ((c & 0x0F) << 12) | ((static_cast<uint8_t>(s[i + 1]) & 0x3F) << 6) |
                 (static_cast<uint8_t>(s[i + 2]) & 0x3F); i += 3;
        } else if ((c & 0xF8) == 0xF0 && i + 3 < s.size()) {
            cp = ((c & 0x07) << 18) | ((static_cast<uint8_t>(s[i + 1]) & 0x3F) << 12) |
                 ((static_cast<uint8_t>(s[i + 2]) & 0x3F) << 6) | (static_cast<uint8_t>(s[i + 3]) & 0x3F); i += 4;
        } else { i += 1; continue; }
        out.push_back(cp);
    }
    return out;
}

inline uint32_t to_lower_latin(uint32_t cp) {
    if (cp >= 'A' && cp <= 'Z') return cp + 32;
    if (cp >= 0x00C0 && cp <= 0x00D6) return cp + 32; // À..Ö -> à..ö
    if (cp >= 0x00D8 && cp <= 0x00DE) return cp + 32; // Ø..Þ -> ø..þ
    if (cp == 0x0152) return 0x0153;                  // Œ -> œ
    if (cp == 0x0178) return 0x00FF;                  // Ÿ -> ÿ
    return cp;
}

inline bool is_latin_letter(uint32_t cp) {
    return (cp >= 'a' && cp <= 'z') || (cp >= 0x00E0 && cp <= 0x00F6) ||
           (cp >= 0x00F8 && cp <= 0x00FF) || cp == 0x0153;
}

inline bool is_vowel(uint32_t cp) {
    switch (cp) {
        case 'a': case 'e': case 'i': case 'o': case 'u': case 'y':
        case 0x00E0: case 0x00E1: case 0x00E2: case 0x00E3: case 0x00E4: // à á â ã ä
        case 0x00E8: case 0x00E9: case 0x00EA: case 0x00EB:              // è é ê ë
        case 0x00EC: case 0x00ED: case 0x00EE: case 0x00EF:              // ì í î ï
        case 0x00F2: case 0x00F3: case 0x00F4: case 0x00F5: case 0x00F6: // ò ó ô õ ö
        case 0x00F9: case 0x00FA: case 0x00FB: case 0x00FC:              // ù ú û ü
        case 0x00FF: case 0x0153:                                        // ÿ œ
            return true;
        default: return false;
    }
}

inline bool is_front_eiy(uint32_t cp) {
    return cp == 'e' || cp == 'i' || cp == 'y' ||
           (cp >= 0x00E8 && cp <= 0x00EF) || cp == 0x00FF;
}

inline bool is_accented_vowel(uint32_t cp) {
    switch (cp) {
        case 0x00E1: case 0x00E9: case 0x00ED: case 0x00F3: case 0x00FA:
        case 0x00E0: case 0x00E8: case 0x00EC: case 0x00F2: case 0x00F9:
        case 0x00E2: case 0x00EA: case 0x00EE: case 0x00F4: case 0x00FB:
            return true;
        default: return false;
    }
}

inline std::string u32_to_utf8(const std::vector<uint32_t> & v) {
    std::string out;
    for (uint32_t cp : v) {
        if (cp < 0x80) out.push_back(static_cast<char>(cp));
        else if (cp < 0x800) {
            out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else if (cp < 0x10000) {
            out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        }
    }
    return out;
}

inline std::string fr_word_to_ipa(const std::vector<uint32_t> & w) {
    static const std::unordered_map<std::string, std::string> kLex = {
        {"le", "lə"}, {"la", "la"}, {"les", "le"}, {"un", "œ̃"}, {"une", "yn"},
        {"des", "de"}, {"du", "dy"}, {"de", "də"}, {"et", "e"}, {"est", "ɛ"},
        {"sont", "sɔ̃"}, {"suis", "sɥi"}, {"es", "ɛ"}, {"sommes", "sɔm"}, {"êtes", "ɛt"},
        {"à", "a"}, {"au", "o"}, {"aux", "o"}, {"en", "ɑ̃"}, {"dans", "dɑ̃"},
        {"sur", "syʁ"}, {"avec", "avɛk"}, {"pour", "puʁ"}, {"par", "paʁ"}, {"sans", "sɑ̃"},
        {"je", "ʒə"}, {"tu", "ty"}, {"il", "il"}, {"elle", "ɛl"}, {"on", "ɔ̃"},
        {"nous", "nu"}, {"vous", "vu"}, {"ils", "il"}, {"elles", "ɛl"},
        {"ce", "sə"}, {"cet", "sɛt"}, {"cette", "sɛt"}, {"ces", "se"},
        {"me", "mə"}, {"te", "tə"}, {"se", "sə"}, {"ne", "nə"}, {"que", "kə"},
        {"qui", "ki"}, {"pas", "pa"}, {"plus", "ply"}, {"très", "tʁɛ"}, {"bien", "bjɛ̃"},
        {"rien", "ʁjɛ̃"}, {"tout", "tu"}, {"tous", "tu"}, {"toute", "tut"}, {"toutes", "tut"},
        {"mes", "me"}, {"tes", "te"}, {"ses", "se"}, {"nos", "no"}, {"vos", "vo"},
        {"mon", "mɔ̃"}, {"ton", "tɔ̃"}, {"son", "sɔ̃"}, {"ma", "ma"}, {"ta", "ta"}, {"sa", "sa"},
        {"mais", "mɛ"}, {"ou", "u"}, {"où", "u"}, {"donc", "dɔ̃k"}, {"car", "kaʁ"},
        {"si", "si"}, {"oui", "wi"}, {"non", "nɔ̃"}, {"bonjour", "bɔ̃ʒuʁ"}, {"merci", "mɛʁsi"},
        {"salut", "saly"}, {"bonsoir", "bɔ̃swaʁ"}, {"demain", "dəmɛ̃"}, {"aujourd", "oʒuʁd"},
        {"hui", "ɥi"}, {"temps", "tɑ̃"}, {"pays", "pei"}, {"monsieur", "məsjø"},
        {"femme", "fam"}, {"homme", "ɔm"}, {"eau", "o"}, {"voix", "vwa"}, {"français", "fʁɑ̃sɛ"},
        {"française", "fʁɑ̃sɛz"}, {"système", "sistɛm"}, {"systèmes", "sistɛm"},
        {"local", "lɔkal"}, {"locale", "lɔkal"}, {"rapide", "ʁapid"}, {"privé", "pʁive"},
        {"privée", "pʁive"}, {"maintenant", "mɛ̃tnɑ̃"}, {"toujours", "tuʒuʁ"},
        {"beaucoup", "boku"}, {"comment", "kɔmɑ̃"}, {"pourquoi", "puʁkwa"}, {"quand", "kɑ̃"},
        {"ici", "isi"}, {"là", "la"}, {"alors", "alɔʁ"}, {"aussi", "osi"}, {"comme", "kɔm"},
        {"faire", "fɛʁ"}, {"fait", "fɛ"}, {"dit", "di"}, {"peut", "pø"}, {"veut", "vø"},
        {"doit", "dwa"}, {"faut", "fo"}, {"avoir", "avwaʁ"}, {"être", "ɛtʁ"}, {"aller", "ale"},
        {"deux", "dø"}, {"trois", "tʁwa"}, {"quatre", "katʁ"}, {"cinq", "sɛ̃k"},
        {"six", "sis"}, {"sept", "sɛt"}, {"huit", "ɥit"}, {"neuf", "nœf"}, {"dix", "dis"},
        {"zéro", "zeʁo"}, {"cent", "sɑ̃"}, {"mille", "mil"},
    };
    const std::string key = u32_to_utf8(w);
    if (auto it = kLex.find(key); it != kLex.end()) return it->second;

    const size_t n = w.size();
    std::string out;
    auto at = [&](size_t idx) -> uint32_t { return idx < n ? w[idx] : 0; };
    auto is_nasal_cod = [&](size_t next_idx) -> bool {
        if (next_idx >= n) return true;
        const uint32_t nx = w[next_idx];
        return !is_vowel(nx) && nx != 'n' && nx != 'm';
    };

    size_t i = 0;
    while (i < n) {
        const uint32_t c0 = w[i];
        const uint32_t c1 = at(i + 1);
        const uint32_t c2 = at(i + 2);
        const uint32_t c3 = at(i + 3);

        // Silent final -ent on verbs (len >= 5) or silent final -e / -es
        if (i + 3 == n && c0 == 'e' && c1 == 'n' && c2 == 't' && n >= 6 && !is_vowel(at(i - 1))) {
            // Keep nasal in adverbs/nouns ending in -ment
            if (i > 0 && w[i - 1] == 'm') { out += "ɑ̃"; break; }
            break;
        }
        if (i + 1 == n && c0 == 'e' && n > 2) { break; }
        if (i + 2 == n && c0 == 'e' && c1 == 's' && n > 3) { break; }

        // Silent final consonants (non-CaReFuL: d, g, p, s, t, x, z)
        if (i + 1 == n && n >= 2 &&
            (c0 == 's' || c0 == 't' || c0 == 'd' || c0 == 'x' || c0 == 'z' || c0 == 'p' || c0 == 'g')) {
            break;
        }
        // Infinitive -er -> e (when word len >= 4 and not -ier/-er monosyllable)
        if (i + 2 == n && c0 == 'e' && c1 == 'r' && n >= 4) {
            out += "e";
            break;
        }

        // Trigraphs & suffixes
        if (c0 == 't' && c1 == 'i' && c2 == 'o' && c3 == 'n' && i + 4 <= n && (i == 0 || w[i - 1] != 's')) {
            out += is_nasal_cod(i + 4) ? "sjɔ̃" : "sjɔn";
            i += 4; continue;
        }
        // French adverbs in -ement -> silent schwa before mɑ̃ (e.g. normalement -> nɔʁmalmɑ̃)
        if (i + 5 == n && c0 == 'e' && c1 == 'm' && c2 == 'e' && c3 == 'n' && at(i + 4) == 't' && i >= 2) {
            out += "mɑ̃";
            break;
        }
        // Final -gne -> ɲə / ɲ with clear palatal release
        if (i + 3 == n && c0 == 'g' && c1 == 'n' && c2 == 'e') {
            out += "ɲ";
            break;
        }
        if (c0 == 'e' && c1 == 'a' && c2 == 'u') { out += "o"; i += 3; continue; }
        if (c0 == 'o' && c1 == 'i' && c2 == 'n' && is_nasal_cod(i + 3)) { out += "wɛ̃"; i += 3; continue; }
        if (c0 == 'a' && c1 == 'i' && (c2 == 'n' || c2 == 'm') && is_nasal_cod(i + 3)) { out += "ɛ̃"; i += 3; continue; }
        if (c0 == 'e' && c1 == 'i' && (c2 == 'n' || c2 == 'm') && is_nasal_cod(i + 3)) { out += "ɛ̃"; i += 3; continue; }
        if (c0 == 'i' && c1 == 'e' && c2 == 'n' && is_nasal_cod(i + 3)) { out += "jɛ̃"; i += 3; continue; }
        if (c0 == 'o' && c1 == 'e' && c2 == 'u') { out += "œ"; i += 3; continue; }
        if (c0 == 'i' && c1 == 'l' && c2 == 'l' && i > 0) {
            out += is_vowel(w[i - 1]) ? "j" : "ij";
            i += 3; continue;
        }
        if (c0 == 'g' && c1 == 'u' && is_front_eiy(c2)) { out += "ɡ"; i += 2; continue; }

        // Digraphs
        if (c0 == 'c' && c1 == 'h') { out += "ʃ"; i += 2; continue; }
        if (c0 == 'p' && c1 == 'h') { out += "f"; i += 2; continue; }
        if (c0 == 'q' && c1 == 'u') { out += "k"; i += 2; continue; }
        if (c0 == 'g' && c1 == 'n') { out += "ɲ"; i += 2; continue; }
        if (c0 == 's' && c1 == 's') { out += "s"; i += 2; continue; }
        if (c0 == 'o' && c1 == 'u') { out += "u"; i += 2; continue; }
        if (c0 == 'o' && c1 == 'i') { out += "wa"; i += 2; continue; }
        if (c0 == 'a' && c1 == 'u') { out += "o"; i += 2; continue; }
        if ((c0 == 'a' || c0 == 'e') && c1 == 'i') { out += "ɛ"; i += 2; continue; }
        if (c0 == 'e' && c1 == 'u') { out += (i + 2 == n || at(i + 2) == 'x' || at(i + 2) == 's') ? "ø" : "œ"; i += 2; continue; }
        if (c0 == 0x0153 && c1 == 'u') { out += "œ"; i += 2; continue; }

        // Nasal vowels
        if ((c0 == 'a' || c0 == 'e') && (c1 == 'n' || c1 == 'm') && is_nasal_cod(i + 2)) { out += "ɑ̃"; i += 2; continue; }
        if ((c0 == 'i' || c0 == 'y') && (c1 == 'n' || c1 == 'm') && is_nasal_cod(i + 2)) { out += "ɛ̃"; i += 2; continue; }
        if (c0 == 'o' && (c1 == 'n' || c1 == 'm') && is_nasal_cod(i + 2)) { out += "ɔ̃"; i += 2; continue; }
        if (c0 == 'u' && (c1 == 'n' || c1 == 'm') && is_nasal_cod(i + 2)) { out += "œ̃"; i += 2; continue; }

        // Doubled consonants -> single
        if (c0 == c1 && !is_vowel(c0)) { ++i; continue; }

        // Single characters
        switch (c0) {
            case 'a': case 0x00E0: case 0x00E2: out += "a"; break;
            case 0x00E9: out += "e"; break; // é
            case 0x00E8: case 0x00EA: case 0x00EB: out += "ɛ"; break; // è ê ë
            case 'e':
                if (c1 && !is_vowel(c1) && c2 && !is_vowel(c2) && c1 != c2 && c2 != 'r' && c2 != 'l') out += "ɛ";
                else if (i + 2 == n && (c1 == 'l' || c1 == 'r' || c1 == 'c' || c1 == 'f' || c1 == 's' || c1 == 't')) out += "ɛ";
                else out += "ə";
                break;
            case 'i': case 0x00EE: case 0x00EF:
                out += (c1 && is_vowel(c1) && c1 != 'e') ? "j" : "i";
                break;
            case 'y': case 0x00FF: out += (c1 && is_vowel(c1)) ? "j" : "i"; break;
            case 'o': out += (i + 1 == n || c1 == 'z') ? "o" : "ɔ"; break;
            case 0x00F4: out += "o"; break; // ô
            case 'u': case 0x00F9: case 0x00FB: case 0x00FC:
                out += (c1 == 'i') ? "ɥ" : "y";
                break;
            case 0x0153: out += "œ"; break;
            case 'b': out += "b"; break;
            case 'c': out += is_front_eiy(c1) ? "s" : "k"; break;
            case 0x00E7: out += "s"; break; // ç
            case 'd': out += "d"; break;
            case 'f': out += "f"; break;
            case 'g': out += is_front_eiy(c1) ? "ʒ" : "ɡ"; break;
            case 'h': break; // silent
            case 'j': out += "ʒ"; break;
            case 'k': case 'q': out += "k"; break;
            case 'l': out += "l"; break;
            case 'm': out += "m"; break;
            case 'n': out += "n"; break;
            case 'p': out += "p"; break;
            case 'r': out += "ʁ"; break;
            case 's':
                if (i > 0 && is_vowel(w[i - 1]) && c1 && is_vowel(c1)) out += "z";
                else out += "s";
                break;
            case 't': out += "t"; break;
            case 'v': out += "v"; break;
            case 'w': out += "w"; break;
            case 'x': out += (i == 1 && w[0] == 'e' && is_vowel(c1)) ? "ɡz" : "ks"; break;
            case 'z': out += "z"; break;
            default: break;
        }
        ++i;
    }
    return out;
}

inline std::string es_word_to_ipa(const std::vector<uint32_t> & w) {
    const size_t n = w.size();
    std::string out;
    auto at = [&](size_t idx) -> uint32_t { return idx < n ? w[idx] : 0; };

    // Determine stressed syllable vowel index for Spanish primary stress
    std::vector<size_t> v_pos;
    int accented_syl = -1;
    for (size_t i = 0; i < n; ++i) {
        if (is_vowel(w[i])) {
            // Skip silent u in qu/gu before e/i
            if (w[i] == 'u' && i > 0 && (w[i - 1] == 'q' || w[i - 1] == 'g') && is_front_eiy(at(i + 1))) continue;
            // Weak vowel i/u adjacent to strong vowel forms diphthong (keep strong)
            if ((w[i] == 'i' || w[i] == 'u') && i + 1 < n && is_vowel(w[i + 1]) && !is_accented_vowel(w[i])) continue;
            if (is_accented_vowel(w[i])) accented_syl = static_cast<int>(v_pos.size());
            v_pos.push_back(i);
        }
    }
    int stress_syl = -1;
    if (v_pos.size() >= 2) {
        if (accented_syl >= 0) {
            stress_syl = accented_syl;
        } else {
            const uint32_t last = w.back();
            const bool ends_vns = is_vowel(last) || last == 'n' || last == 's';
            stress_syl = ends_vns ? static_cast<int>(v_pos.size()) - 2 : static_cast<int>(v_pos.size()) - 1;
        }
    }
    const size_t stress_idx = (stress_syl >= 0 && static_cast<size_t>(stress_syl) < v_pos.size())
                                  ? v_pos[static_cast<size_t>(stress_syl)]
                                  : n;

    size_t i = 0;
    while (i < n) {
        if (i == stress_idx) out += "ˈ";
        const uint32_t c0 = w[i];
        const uint32_t c1 = at(i + 1);
        const uint32_t c2 = at(i + 2);

        if (c0 == 'c' && c1 == 'h') { out += "ʧ"; i += 2; continue; }
        if (c0 == 'l' && c1 == 'l') { out += "ʎ"; i += 2; continue; }
        if (c0 == 'r' && c1 == 'r') { out += "r"; i += 2; continue; }
        if (c0 == 'q' && c1 == 'u' && is_front_eiy(c2)) { out += "k"; i += 2; continue; }
        if (c0 == 'g' && c1 == 'u' && is_front_eiy(c2)) { out += "ɡ"; i += 2; continue; }
        if (c0 == 'g' && c1 == 0x00FC) { out += "ɡw"; i += 2; continue; } // gü

        switch (c0) {
            case 'a': case 0x00E1: out += "a"; break;
            case 'e': case 0x00E9: out += "e"; break;
            case 'i': case 0x00ED:
                out += (c1 && is_vowel(c1) && c0 == 'i') ? "j" : "i";
                break;
            case 'o': case 0x00F3: out += "o"; break;
            case 'u': case 0x00FA: case 0x00FC:
                out += (c1 && is_vowel(c1) && c0 == 'u') ? "w" : "u";
                break;
            case 'y': out += (n == 1 || !is_vowel(c1)) ? "i" : "ʝ"; break;
            case 'b': case 'v': out += (i > 0 && is_vowel(w[i - 1])) ? "β" : "b"; break;
            case 'c': out += is_front_eiy(c1) ? "s" : "k"; break;
            case 'd': out += (i > 0 && is_vowel(w[i - 1])) ? "ð" : "d"; break;
            case 'f': out += "f"; break;
            case 'g': out += is_front_eiy(c1) ? "x" : ((i > 0 && is_vowel(w[i - 1])) ? "ɣ" : "ɡ"); break;
            case 'h': break;
            case 'j': out += "x"; break;
            case 'k': case 'q': out += "k"; break;
            case 'l': out += "l"; break;
            case 'm': out += "m"; break;
            case 'n': out += "n"; break;
            case 0x00F1: out += "ɲ"; break; // ñ
            case 'p': out += "p"; break;
            case 'r':
                if (i == 0 || (i > 0 && (w[i - 1] == 'l' || w[i - 1] == 'n' || w[i - 1] == 's'))) out += "r";
                else out += "ɾ";
                break;
            case 's': case 'z': out += "s"; break;
            case 't': out += "t"; break;
            case 'w': out += "w"; break;
            case 'x': out += "ks"; break;
            default: break;
        }
        ++i;
    }
    return out;
}

inline std::string it_word_to_ipa(const std::vector<uint32_t> & w) {
    const size_t n = w.size();
    std::string out;
    auto at = [&](size_t idx) -> uint32_t { return idx < n ? w[idx] : 0; };
    size_t i = 0;
    while (i < n) {
        const uint32_t c0 = w[i];
        const uint32_t c1 = at(i + 1);
        const uint32_t c2 = at(i + 2);
        if (c0 == 'g' && c1 == 'l' && c2 == 'i') { out += "ʎi"; i += 3; continue; }
        if (c0 == 'g' && c1 == 'n') { out += "ɲ"; i += 2; continue; }
        if (c0 == 's' && c1 == 'c' && is_front_eiy(c2)) { out += "ʃ"; i += 2; continue; }
        if (c0 == 'c' && c1 == 'h' && is_front_eiy(c2)) { out += "k"; i += 2; continue; }
        if (c0 == 'g' && c1 == 'h' && is_front_eiy(c2)) { out += "ɡ"; i += 2; continue; }
        if (c0 == 'c' && c1 == 'i' && (c2 == 'a' || c2 == 'o' || c2 == 'u')) { out += "ʧ"; i += 2; continue; }
        if (c0 == 'g' && c1 == 'i' && (c2 == 'a' || c2 == 'o' || c2 == 'u')) { out += "ʤ"; i += 2; continue; }
        if (c0 == 'q' && c1 == 'u') { out += "kw"; i += 2; continue; }
        switch (c0) {
            case 'a': case 0x00E0: case 0x00E1: out += "a"; break;
            case 'e': case 0x00E9: out += "e"; break;
            case 0x00E8: out += "ɛ"; break;
            case 'i': case 0x00EC: case 0x00ED: out += "i"; break;
            case 'o': case 0x00F3: out += "o"; break;
            case 0x00F2: out += "ɔ"; break;
            case 'u': case 0x00F9: case 0x00FA: out += "u"; break;
            case 'b': out += "b"; break;
            case 'c': out += is_front_eiy(c1) ? "ʧ" : "k"; break;
            case 'd': out += "d"; break;
            case 'f': out += "f"; break;
            case 'g': out += is_front_eiy(c1) ? "ʤ" : "ɡ"; break;
            case 'h': break;
            case 'l': out += "l"; break;
            case 'm': out += "m"; break;
            case 'n': out += "n"; break;
            case 'p': out += "p"; break;
            case 'r': out += "r"; break;
            case 's': out += (i > 0 && is_vowel(w[i - 1]) && is_vowel(c1)) ? "z" : "s"; break;
            case 't': out += "t"; break;
            case 'v': out += "v"; break;
            case 'z': out += "ʦ"; break;
            default: break;
        }
        ++i;
    }
    return out;
}

inline std::string pt_word_to_ipa(const std::vector<uint32_t> & w) {
    const size_t n = w.size();
    std::string out;
    auto at = [&](size_t idx) -> uint32_t { return idx < n ? w[idx] : 0; };
    size_t i = 0;
    while (i < n) {
        const uint32_t c0 = w[i];
        const uint32_t c1 = at(i + 1);
        const uint32_t c2 = at(i + 2);
        if (c0 == 'n' && c1 == 'h') { out += "ɲ"; i += 2; continue; }
        if (c0 == 'l' && c1 == 'h') { out += "ʎ"; i += 2; continue; }
        if (c0 == 'c' && c1 == 'h') { out += "ʃ"; i += 2; continue; }
        if (c0 == 'r' && c1 == 'r') { out += "ʁ"; i += 2; continue; }
        if (c0 == 's' && c1 == 's') { out += "s"; i += 2; continue; }
        if (c0 == 'q' && c1 == 'u' && is_front_eiy(c2)) { out += "k"; i += 2; continue; }
        if (c0 == 'g' && c1 == 'u' && is_front_eiy(c2)) { out += "ɡ"; i += 2; continue; }
        if (c0 == 0x00E3 && c1 == 'o') { out += "ɐ̃w"; i += 2; continue; } // ão
        if (c0 == 0x00F5 && c1 == 'e') { out += "ɔ̃j"; i += 2; continue; } // õe
        switch (c0) {
            case 'a': case 0x00E1: case 0x00E2: case 0x00E0: out += "a"; break;
            case 0x00E3: out += "ɐ̃"; break;
            case 'e': case 0x00EA: out += (i + 1 == n && n > 1) ? "i" : "e"; break;
            case 0x00E9: out += "ɛ"; break;
            case 'i': case 0x00ED: out += "i"; break;
            case 'o': case 0x00F4: out += (i + 1 == n && n > 1) ? "u" : "o"; break;
            case 0x00F3: out += "ɔ"; break;
            case 0x00F5: out += "ɔ̃"; break;
            case 'u': case 0x00FA: out += "u"; break;
            case 'b': out += "b"; break;
            case 'c': out += is_front_eiy(c1) ? "s" : "k"; break;
            case 0x00E7: out += "s"; break;
            case 'd': out += (c1 == 'i' || (c1 == 'e' && i + 2 == n)) ? "ʤ" : "d"; break;
            case 'f': out += "f"; break;
            case 'g': out += is_front_eiy(c1) ? "ʒ" : "ɡ"; break;
            case 'h': break;
            case 'j': out += "ʒ"; break;
            case 'k': case 'q': out += "k"; break;
            case 'l': out += (i + 1 == n || !is_vowel(c1)) ? "w" : "l"; break;
            case 'm': out += "m"; break;
            case 'n': out += "n"; break;
            case 'p': out += "p"; break;
            case 'r': out += (i == 0 || i + 1 == n) ? "ʁ" : "ɾ"; break;
            case 's': out += (i > 0 && is_vowel(w[i - 1]) && is_vowel(c1)) ? "z" : "s"; break;
            case 't': out += (c1 == 'i' || (c1 == 'e' && i + 2 == n)) ? "ʧ" : "t"; break;
            case 'v': out += "v"; break;
            case 'x': out += "ʃ"; break;
            case 'z': out += "z"; break;
            default: break;
        }
        ++i;
    }
    return out;
}

} // namespace detail

inline bool is_romance_lang(const std::string & lang) {
    return lang == "fr" || lang == "es" || lang == "it" || lang == "pt-br" || lang == "pt";
}

inline std::string romance_sentence_to_ipa(const std::string & sentence, const std::string & lang) {
    const auto cps = detail::utf8_to_u32(sentence);
    std::string out;
    out.reserve(sentence.size() * 2);
    std::vector<uint32_t> word;

    auto flush_word = [&]() {
        if (word.empty()) return;
        if (lang == "fr") out += detail::fr_word_to_ipa(word);
        else if (lang == "es") out += detail::es_word_to_ipa(word);
        else if (lang == "it") out += detail::it_word_to_ipa(word);
        else out += detail::pt_word_to_ipa(word);
        word.clear();
    };

    for (size_t i = 0; i < cps.size(); ++i) {
        const uint32_t lo = detail::to_lower_latin(cps[i]);
        if (detail::is_latin_letter(lo)) {
            word.push_back(lo);
        } else {
            flush_word();
            if (lo == '\'' || lo == 0x2019 || lo == '-') {
                // Keep elided prefixes joined smoothly in French (l'eau -> lo, d'un -> dœ̃)
                if (lang != "fr") out.push_back(' ');
            } else if (lo == ' ' || lo == ',' || lo == '.' || lo == '!' || lo == '?' ||
                       lo == ';' || lo == ':' || lo == '(' || lo == ')') {
                if (!(lo == ' ' && !out.empty() && out.back() == ' ')) {
                    out.push_back(static_cast<char>(lo));
                }
            }
        }
    }
    flush_word();
    while (!out.empty() && out.back() == ' ') out.pop_back();
    return out;
}

} // namespace llama_voice::g2p
