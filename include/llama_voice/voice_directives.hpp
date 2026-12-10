#pragma once

#include "llama_voice/audio_codecs.hpp"
#include "llama_voice/higgs_encoder.hpp"
#include "llama_voice/studio_fx.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <functional>
#include <map>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace llama_voice {

struct VoiceSegment {
    enum class Kind { Text, Cue, Pause } kind = Kind::Text;
    std::string text;           // spoken text (Text) or normalized cue name (Cue)
    std::string mood;           // active mood for Text (empty = base voice default)
    std::string expressiveness; // optional expressiveness tier: "steady", "balanced", "expressive", or ""
    std::string language;       // optional target ISO-2 language override ("en","fr","es","it","de","pl","pt", or "")
    int         pause_ms = 0;
};

struct VoiceDirectiveParseResult {
    std::vector<VoiceSegment> segments;
    std::string               final_mood;
    std::string               final_expressiveness;
    std::string               final_language;
    bool                      had_directives = false;
};

struct SplitVoiceName {
    std::string root_base;      // e.g. "joker" from "joker__manic_studio" or "joker_studio"
    std::string explicit_mood;  // e.g. "manic" from "joker__manic_studio", else ""
    std::string preset_suffix;  // e.g. "_studio", "_fast", "_brisk", "_mild", or ""
};

// Zero-dependency inline directive parser for multi-mood voice switching,
// nonverbal audio cue splicing ([chuckle], [laugh], [hmm]), and pauses ([pause:300]).
// Never interferes with PronunciationLexicon inline syntax [word](/ipa/) or [word](respelling)
// because directives are strictly standalone brackets NOT followed by '('.
class VoiceDirectives {
public:
    static std::string to_lower_ascii(const std::string & s) {
        std::string out = s;
        for (char & c : out) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        return out;
    }

    static std::string trim(const std::string & s) {
        size_t a = 0;
        while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
        size_t b = s.size();
        while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
        return s.substr(a, b - a);
    }

    static bool is_valid_token(const std::string & tok) {
        if (tok.empty() || tok.size() > 24) return false;
        for (char c : tok) {
            const unsigned char u = static_cast<unsigned char>(c);
            if (!std::isalnum(u) && c != '_' && c != '-') return false;
        }
        return true;
    }

    static std::string canonical_cue_name(const std::string & raw) {
        const std::string t = to_lower_ascii(trim(raw));
        if (t == "laughs" || t == "laughing") return "laugh";
        if (t == "chuckles" || t == "chuckling") return "chuckle";
        if (t == "sighs" || t == "sighing") return "sigh";
        if (t == "scoffs" || t == "scoffing") return "scoff";
        if (t == "gasps" || t == "gasping") return "gasp";
        if (t == "snickers" || t == "snickering") return "snicker";
        if (t == "giggles" || t == "giggling") return "giggle";
        if (t == "cackles" || t == "cackling") return "cackle";
        if (t == "coughs" || t == "coughing") return "cough";
        if (t == "groans" || t == "groaning") return "groan";
        if (t == "snorts" || t == "snorting") return "snort";
        if (t == "hm" || t == "hmmm") return "hmm";
        return t;
    }

    static bool is_known_shorthand_cue(const std::string & canon) {
        static const char * const kCues[] = {
            "chuckle", "laugh", "giggle", "cackle", "hmm", "sigh",
            "gasp", "scoff", "snicker", "cough", "ahem", "groan", "snort"
        };
        for (const char * c : kCues) {
            if (canon == c) return true;
        }
        return false;
    }

    static bool is_known_shorthand_mood(const std::string & tok) {
        static const char * const kMoods[] = {
            "default", "normal", "reset", "base",
            "dry", "smug", "manic", "dark", "calm", "warm",
            "dramatic", "playful", "theatrical", "serious",
            "menacing", "cheerful", "intense", "whisper"
        };
        for (const char * m : kMoods) {
            if (tok == m) return true;
        }
        return false;
    }

    static bool is_reset_mood(const std::string & m) {
        return m == "default" || m == "normal" || m == "reset" || m == "base";
    }

    static std::string normalize_expressiveness(const std::string & raw) {
        const std::string e = to_lower_ascii(trim(raw));
        if (e == "steady" || e == "calm" || e == "flat" || e == "low") return "steady";
        if (e == "balanced" || e == "normal" || e == "default" || e == "medium") return "balanced";
        if (e == "expressive" || e == "lively" || e == "high" || e == "dynamic") return "expressive";
        return {};
    }

    // Canonicalize Reverb-TTS's 7 native languages to ISO 639-1 codes ("en","fr","de","es","it","pl","pt").
    // Returns "" for "auto"/"default"/"reset" or unknown tags.
    static std::string normalize_reverb_language(const std::string & raw) {
        std::string s = to_lower_ascii(trim(raw));
        if (s.empty() || s == "auto" || s == "default" || s == "reset" || s == "none") return {};
        for (char & c : s) {
            if (c == '_') c = '-';
        }
        if (s == "en" || s.rfind("en-", 0) == 0 || s == "english") return "en";
        if (s == "fr" || s.rfind("fr-", 0) == 0 || s == "french" || s == "francais" || s == "fran\xc3\xa7" "ais") return "fr";
        if (s == "de" || s.rfind("de-", 0) == 0 || s == "german" || s == "deutsch") return "de";
        if (s == "es" || s.rfind("es-", 0) == 0 || s == "spanish" || s == "espanol" || s == "espa\xc3\xb1" "ol") return "es";
        if (s == "it" || s.rfind("it-", 0) == 0 || s == "italian" || s == "italiano") return "it";
        if (s == "pl" || s.rfind("pl-", 0) == 0 || s == "polish" || s == "polski") return "pl";
        if (s == "pt" || s.rfind("pt-", 0) == 0 || s == "portuguese" || s == "portugues" || s == "portugu\xc3\xaa" "s") return "pt";
        return {};
    }

    static bool is_reset_language(const std::string & raw) {
        const std::string s = to_lower_ascii(trim(raw));
        return s == "auto" || s == "default" || s == "reset" || s == "none";
    }

    // Lightweight (<0.05 ms, zero-dependency) 7-language detector for Reverb-TTS (en, fr, de, es, it, pl, pt).
    // Uses UTF-8 diacritics + closed-class stopwords with a strict safety margin over English so
    // English smart-home turns and English sentences with occasional loanwords never false-trigger.
    static std::string detect_reverb_language(
        const std::string & text,
        const std::string & fallback = "en") {
        const std::string fb_norm = normalize_reverb_language(fallback);
        const std::string fb      = fb_norm.empty() ? std::string("en") : fb_norm;
        if (text.empty()) return fb;

        enum LangIdx { kEn = 0, kFr = 1, kEs = 2, kIt = 3, kDe = 4, kPl = 5, kPt = 6, kN = 7 };
        static constexpr const char * kCodes[kN] = {"en", "fr", "es", "it", "de", "pl", "pt"};
        float score[kN] = {0, 0, 0, 0, 0, 0, 0};

        bool has_unique_non_en_char = false;
        std::vector<std::string> words;
        std::string cur_word;
        int fr_elisions = 0;

        auto flush_word = [&]() {
            if (!cur_word.empty()) {
                words.push_back(cur_word);
                cur_word.clear();
            }
        };

        const size_t n = text.size();
        for (size_t i = 0; i < n; ) {
            const unsigned char c0 = static_cast<unsigned char>(text[i]);
            if (c0 < 0x80) {
                if (std::isalpha(c0)) {
                    cur_word.push_back(static_cast<char>(std::tolower(c0)));
                } else if (c0 == '\'' || c0 == '`') {
                    // Detect French elisions: l', d', c', j', n', qu', s', m', t'
                    if ((cur_word == "l" || cur_word == "d" || cur_word == "c" || cur_word == "j" ||
                         cur_word == "n" || cur_word == "qu" || cur_word == "s" || cur_word == "m" ||
                         cur_word == "t") && i + 1 < n && std::isalpha(static_cast<unsigned char>(text[i + 1]))) {
                        ++fr_elisions;
                    }
                    flush_word();
                } else {
                    flush_word();
                }
                ++i;
            } else if ((c0 & 0xE0) == 0xC0 && i + 1 < n) {
                const uint32_t cp = ((static_cast<uint32_t>(c0 & 0x1F)) << 6) |
                                    (static_cast<uint32_t>(static_cast<unsigned char>(text[i + 1]) & 0x3F));
                i += 2;
                switch (cp) {
                    // Spanish inverted punctuation
                    case 0x00A1: case 0x00BF:
                        score[kEs] += 5.0f; has_unique_non_en_char = true; flush_word(); break;
                    // French guillemets
                    case 0x00AB: case 0x00BB:
                        score[kFr] += 2.5f; flush_word(); break;
                    // German sharp s
                    case 0x00DF:
                        score[kDe] += 6.0f; has_unique_non_en_char = true; cur_word += "ss"; break;
                    // German umlauts
                    case 0x00C4: case 0x00E4:
                        score[kDe] += 3.5f; has_unique_non_en_char = true; cur_word.push_back('a'); break;
                    case 0x00D6: case 0x00F6:
                        score[kDe] += 3.5f; has_unique_non_en_char = true; cur_word.push_back('o'); break;
                    case 0x00DC: case 0x00FC:
                        score[kDe] += 3.0f; score[kEs] += 0.5f; has_unique_non_en_char = true; cur_word.push_back('u'); break;
                    // Spanish n-tilde
                    case 0x00D1: case 0x00F1:
                        score[kEs] += 5.0f; has_unique_non_en_char = true; cur_word.push_back('n'); break;
                    // Portuguese tilde vowels
                    case 0x00C3: case 0x00E3:
                        score[kPt] += 5.0f; has_unique_non_en_char = true; cur_word.push_back('a'); break;
                    case 0x00D5: case 0x00F5:
                        score[kPt] += 5.0f; has_unique_non_en_char = true; cur_word.push_back('o'); break;
                    // French / Portuguese cedilla
                    case 0x00C7: case 0x00E7:
                        score[kFr] += 2.5f; score[kPt] += 2.5f; has_unique_non_en_char = true; cur_word.push_back('c'); break;
                    // French oe ligature
                    case 0x0152: case 0x0153:
                        score[kFr] += 4.5f; has_unique_non_en_char = true; cur_word += "oe"; break;
                    // Polish unique letters
                    case 0x0104: case 0x0105:
                        score[kPl] += 4.5f; has_unique_non_en_char = true; cur_word.push_back('a'); break;
                    case 0x0106: case 0x0107:
                        score[kPl] += 4.5f; has_unique_non_en_char = true; cur_word.push_back('c'); break;
                    case 0x0118: case 0x0119:
                        score[kPl] += 4.5f; has_unique_non_en_char = true; cur_word.push_back('e'); break;
                    case 0x0141: case 0x0142:
                        score[kPl] += 5.0f; has_unique_non_en_char = true; cur_word.push_back('l'); break;
                    case 0x0143: case 0x0144:
                        score[kPl] += 4.5f; has_unique_non_en_char = true; cur_word.push_back('n'); break;
                    case 0x015A: case 0x015B:
                        score[kPl] += 4.5f; has_unique_non_en_char = true; cur_word.push_back('s'); break;
                    case 0x0179: case 0x017A: case 0x017B: case 0x017C:
                        score[kPl] += 4.5f; has_unique_non_en_char = true; cur_word.push_back('z'); break;
                    // Shared Romance / Polish accents (smaller weights, disambiguated by stopwords)
                    case 0x00C9: case 0x00E9: // e-acute (fr, es, pt)
                        score[kFr] += 1.4f; score[kEs] += 0.8f; score[kPt] += 0.8f; cur_word.push_back('e'); break;
                    case 0x00C8: case 0x00E8: // e-grave (fr, it)
                        score[kFr] += 1.5f; score[kIt] += 1.5f; cur_word.push_back('e'); break;
                    case 0x00CA: case 0x00EA: // e-circumflex (fr, pt)
                        score[kFr] += 1.5f; score[kPt] += 1.5f; cur_word.push_back('e'); break;
                    case 0x00C0: case 0x00E0: // a-grave (fr, it, pt)
                        score[kFr] += 1.3f; score[kIt] += 1.3f; score[kPt] += 0.6f; cur_word.push_back('a'); break;
                    case 0x00C2: case 0x00E2: // a-circumflex (fr, pt)
                        score[kFr] += 1.3f; score[kPt] += 1.3f; cur_word.push_back('a'); break;
                    case 0x00C1: case 0x00E1: // a-acute (es, pt)
                        score[kEs] += 1.2f; score[kPt] += 1.2f; cur_word.push_back('a'); break;
                    case 0x00CD: case 0x00ED: // i-acute (es, pt)
                        score[kEs] += 1.2f; score[kPt] += 1.2f; cur_word.push_back('i'); break;
                    case 0x00CC: case 0x00EC: // i-grave (it)
                        score[kIt] += 2.0f; cur_word.push_back('i'); break;
                    case 0x00CE: case 0x00EE: // i-circumflex (fr)
                        score[kFr] += 2.0f; cur_word.push_back('i'); break;
                    case 0x00D3: case 0x00F3: // o-acute (es, pt, pl)
                        score[kEs] += 1.0f; score[kPt] += 1.0f; score[kPl] += 1.2f; cur_word.push_back('o'); break;
                    case 0x00D2: case 0x00F2: // o-grave (it)
                        score[kIt] += 2.0f; cur_word.push_back('o'); break;
                    case 0x00D4: case 0x00F4: // o-circumflex (fr, pt)
                        score[kFr] += 1.5f; score[kPt] += 1.5f; cur_word.push_back('o'); break;
                    case 0x00DA: case 0x00FA: // u-acute (es, pt)
                        score[kEs] += 1.2f; score[kPt] += 1.2f; cur_word.push_back('u'); break;
                    case 0x00D9: case 0x00F9: // u-grave (fr, it)
                        score[kFr] += 1.5f; score[kIt] += 1.5f; cur_word.push_back('u'); break;
                    case 0x00DB: case 0x00FB: // u-circumflex (fr)
                        score[kFr] += 2.0f; cur_word.push_back('u'); break;
                    default:
                        flush_word(); break;
                }
            } else if ((c0 & 0xF0) == 0xE0 && i + 2 < n) {
                // Handle curly apostrophe U+2019 (E2 80 99) for French elisions (d'années)
                if (c0 == 0xE2 && static_cast<unsigned char>(text[i + 1]) == 0x80 &&
                    (static_cast<unsigned char>(text[i + 2]) == 0x99 || static_cast<unsigned char>(text[i + 2]) == 0x98)) {
                    if ((cur_word == "l" || cur_word == "d" || cur_word == "c" || cur_word == "j" ||
                         cur_word == "n" || cur_word == "qu" || cur_word == "s" || cur_word == "m" ||
                         cur_word == "t") && i + 3 < n) {
                        ++fr_elisions;
                    }
                }
                flush_word();
                i += 3;
            } else if ((c0 & 0xF8) == 0xF0 && i + 3 < n) {
                flush_word();
                i += 4;
            } else {
                flush_word();
                ++i;
            }
        }
        flush_word();

        score[kFr] += static_cast<float>(fr_elisions) * 2.5f;

        auto in_list = [](const std::string & w, const char * const * arr) -> bool {
            for (size_t idx = 0; arr[idx] != nullptr; ++idx) {
                if (w == arr[idx]) return true;
            }
            return false;
        };

        static const char * const kEnStrong[] = {
            "the","is","are","was","were","have","has","had","that","this","with","from","for",
            "you","your","they","them","their","will","would","can","could","should","not","but",
            "what","when","where","how","why","which","who","there","here","about","into","through",
            "turn","lights","light","timer","weather","alarm","set","off","please","hello","thanks",
            "thank","jarvis","joker","ready","done","good","morning","evening","night","today","tomorrow",
            "minutes","seconds","degrees","percent","temperature","kitchen","bedroom","living","office", nullptr
        };
        static const char * const kFrStrong[] = {
            "les","des","une","est","sont","dans","pour","avec","sur","pas","plus","mais","nous",
            "vous","ils","elles","ont","qui","cette","ces","tout","tous","bonjour","bonsoir","merci",
            "oui","aussi","pendant","terre","annees","tres","bien","etre","avoir","faire","comme",
            "sans","sous","chez","encore","toujours","vraiment","beaucoup","pourquoi","comment","quand",
            "aujourd","hui","voici","voila","cest","rien","jamais","maintenant","depuis","alors","donc",
            "aux","leur","leurs","notre","votre","etait","etaient","ete","peut","peuvent","fait", nullptr
        };
        static const char * const kFrLight[] = {"le","la","un","de","du","au","en","ne","se","ce","que","par","ou","et","ca","va", nullptr};

        static const char * const kEsStrong[] = {
            "los","las","una","unos","unas","son","esta","estan","para","con","sin","sobre","pero",
            "como","cuando","donde","porque","muy","mas","todo","todos","hola","gracias","bueno",
            "buenos","buenas","dias","noches","tambien","tiene","tienen","hacer","puede","pueden",
            "este","estos","estas","desde","hasta","entre","durante","millones","anos","tierra",
            "aqui","ahora","siempre","nunca","quien","cual","solo","estan","fueron","habia","habian",
            "estoy","eres","somos","tengo","tenemos","quiero","puedo","mucho","muchos","estaba", nullptr
        };
        static const char * const kEsLight[] = {"el","la","un","de","del","al","en","es","no","se","que","por","su","sus","y","o", nullptr};

        static const char * const kItStrong[] = {
            "gli","dei","delle","degli","della","dello","nel","nella","nei","nelle","sul","sulla",
            "tra","fra","che","piu","anche","come","quando","dove","perche","sono","siamo","siete",
            "hanno","era","erano","stato","stata","questo","questa","questi","queste","ciao","grazie",
            "buongiorno","buonasera","molto","tutto","tutti","sempre","bene","fare","puo","possono",
            "anni","milioni","durante","terra","per","con","dal","dalla","alla","allo","quello","quella",
            "ogni","cosi","allora","quindi","ancora","mai","qui","ora","adesso","essere","avere", nullptr
        };
        static const char * const kItLight[] = {"il","lo","la","le","un","una","uno","di","da","in","su","non","ma","si","se","ci","vi","ed", nullptr};

        static const char * const kDeStrong[] = {
            "der","die","das","den","dem","des","ein","eine","einen","einem","einer","und","oder",
            "aber","nicht","ist","sind","war","waren","hat","haben","wird","werden","mit","von",
            "zum","zur","auf","aus","bei","nach","uber","ueber","fur","fuer","durch","gegen","ohne",
            "wir","ihr","sie","ich","dich","mich","sich","auch","noch","schon","sehr","viel","wie",
            "wer","wo","wann","warum","hallo","danke","bitte","guten","morgen","abend","jahre",
            "millionen","erde","dass","weil","wenn","dann","hier","immer","alle","alles","kann","konnen", nullptr
        };
        static const char * const kDeLight[] = {"zu","im","am","an","in","es","er","so","ja","da","um","ab", nullptr};

        static const char * const kPlStrong[] = {
            "nie","sie","jest","jak","tak","ale","czy","przez","oraz","dla","bez","pod","nad",
            "przy","przed","gdzie","kiedy","dlaczego","bardzo","wszystko","tylko","jeszcze","juz",
            "moze","bedzie","bylo","byli","dzien","dobry","dziekuje","prosze","czesc","milionow",
            "ziemie","ziemia","ktory","ktora","ktore","ktorych","tego","tej","tym","tych","jego","jej",
            "nas","was","ich","mnie","tobie","sobie","mozesz","mozna","trzeba","zawsze","nigdy","teraz", nullptr
        };
        static const char * const kPlLight[] = {"sa","ze","na","do","od","we","za","co","kto","po","to","w","z","i","o","lat", nullptr};

        static const char * const kPtStrong[] = {
            "uns","umas","dos","das","nos","nas","pelo","pela","pelos","pelas","com","sem","para",
            "sobre","mas","nao","sim","como","quando","onde","porque","muito","mais","todo","todos",
            "tambem","tem","sao","foi","foram","esta","estao","este","estes","estas","isso","isto",
            "ola","obrigado","obrigada","bom","dia","boa","noite","tudo","bem","fazer","pode","podem",
            "milhoes","anos","terra","durante","voce","voces","eles","elas","aqui","agora","sempre",
            "nunca","ainda","entao","depois","antes","entre","ate","desde","estava","eram","ser","ter", nullptr
        };
        static const char * const kPtLight[] = {"os","as","um","uma","de","do","da","em","no","na","por","que","ou","se","eu","ao", nullptr};

        for (const auto & w : words) {
            if (in_list(w, kEnStrong)) score[kEn] += 2.2f;
            if (in_list(w, kFrStrong)) score[kFr] += 2.2f;
            else if (in_list(w, kFrLight)) score[kFr] += 0.8f;
            if (in_list(w, kEsStrong)) score[kEs] += 2.2f;
            else if (in_list(w, kEsLight)) score[kEs] += 0.8f;
            if (in_list(w, kItStrong)) score[kIt] += 2.2f;
            else if (in_list(w, kItLight)) score[kIt] += 0.8f;
            if (in_list(w, kDeStrong)) score[kDe] += 2.2f;
            else if (in_list(w, kDeLight)) score[kDe] += 0.7f;
            if (in_list(w, kPlStrong)) score[kPl] += 2.4f;
            else if (in_list(w, kPlLight)) score[kPl] += 0.7f;
            if (in_list(w, kPtStrong)) score[kPt] += 2.2f;
            else if (in_list(w, kPtLight)) score[kPt] += 0.8f;
        }

        // Unmistakable single-word greetings/thanks when no English words are present
        if (words.size() == 1 && score[kEn] < 0.1f) {
            const std::string & w0 = words[0];
            if (w0 == "bonjour" || w0 == "bonsoir" || w0 == "merci" || w0 == "salut") return "fr";
            if (w0 == "hola" || w0 == "gracias" || w0 == "adios") return "es";
            if (w0 == "ciao" || w0 == "grazie" || w0 == "buongiorno" || w0 == "buonasera") return "it";
            if (w0 == "hallo" || w0 == "danke" || w0 == "tschuss" || w0 == "bitte") return "de";
            if (w0 == "czesc" || w0 == "dziekuje" || w0 == "prosze") return "pl";
            if (w0 == "obrigado" || w0 == "obrigada" || w0 == "ola") return "pt";
        }

        if (words.size() < 2 && !has_unique_non_en_char) {
            return fb;
        }

        int best_idx = kEn;
        float best_non_en = 0.0f;
        float second_non_en = 0.0f;
        for (int k = 1; k < kN; ++k) {
            if (score[k] > best_non_en) {
                second_non_en = best_non_en;
                best_non_en   = score[k];
                best_idx      = k;
            } else if (score[k] > second_non_en) {
                second_non_en = score[k];
            }
        }

        // Strict margin over English so English sentences never false-trigger
        if (best_idx != kEn &&
            best_non_en >= 3.2f &&
            best_non_en > score[kEn] * 1.45f + 1.5f &&
            (best_non_en >= second_non_en + 0.4f || has_unique_non_en_char)) {
            return kCodes[best_idx];
        }
        return fb;
    }

    static float mood_speed_scale(const std::string & mood) {
        const std::string m = to_lower_ascii(mood);
        if (m == "manic" || m == "playful" || m == "cheerful") return 1.04f;
        if (m == "dark" || m == "menacing" || m == "dramatic") return 0.95f;
        return 1.00f;
    }

    static float expressive_speed_scale(
        const std::string & expr,
        const std::string & mood,
        bool                used_dedicated_mood) {
        const std::string e = normalize_expressiveness(expr);
        if (e == "steady") return 1.00f;
        const std::string m = to_lower_ascii(mood);
        if (e == "expressive") {
            if (m == "manic" || m == "playful" || m == "cheerful") {
                return used_dedicated_mood ? 1.04f : 1.07f;
            }
            if (m == "dark" || m == "menacing" || m == "dramatic") {
                return used_dedicated_mood ? 0.96f : 0.93f;
            }
            return 1.00f;
        }
        return used_dedicated_mood ? 1.00f : mood_speed_scale(mood);
    }

    static float expressive_position_temperature(
        const std::string & expr,
        const std::string & mood,
        float               base_pos_temp) {
        const std::string e = normalize_expressiveness(expr);
        if (e == "steady") return 3.5f;
        if (e == "expressive") {
            const std::string m = to_lower_ascii(mood);
            if (m == "manic" || m == "playful" || m == "cheerful") return 6.2f;
            return 5.6f;
        }
        return base_pos_temp;
    }

    static SplitVoiceName split_voice_name(const std::string & requested) {
        SplitVoiceName out;
        std::string cur = requested;
        static const char * const kPresets[] = {"_studio", "_fast", "_brisk", "_mild"};
        for (const char * suf : kPresets) {
            const size_t slen = std::char_traits<char>::length(suf);
            if (cur.size() > slen && cur.compare(cur.size() - slen, slen, suf) == 0) {
                out.preset_suffix = suf;
                cur.resize(cur.size() - slen);
                break;
            }
        }
        const size_t sep = cur.find("__");
        if (sep != std::string::npos && sep > 0 && sep + 2 < cur.size()) {
            out.root_base     = cur.substr(0, sep);
            out.explicit_mood = cur.substr(sep + 2);
        } else {
            out.root_base = cur;
        }
        return out;
    }

    static bool is_mood_subprofile_name(const std::string & name) {
        const auto sp = split_voice_name(name);
        return !sp.explicit_mood.empty();
    }

    static bool matches_explicit_mood(const std::string & voice_key, const std::string & mood) {
        const std::string m = to_lower_ascii(trim(mood));
        if (m.empty() || is_reset_mood(m)) return false;
        const auto sp = split_voice_name(voice_key);
        return !sp.explicit_mood.empty() && to_lower_ascii(sp.explicit_mood) == m;
    }

    // Build candidate voice lookup keys for a requested voice + desired mood.
    static std::vector<std::string> candidate_voice_keys(
        const std::string & requested,
        const std::string & mood) {
        std::vector<std::string> keys;
        const auto sp = split_voice_name(requested);
        const std::string m = to_lower_ascii(trim(mood));
        if (!m.empty() && !is_reset_mood(m) && !sp.root_base.empty()) {
            if (!sp.preset_suffix.empty()) {
                keys.push_back(sp.root_base + "__" + m + sp.preset_suffix);
            }
            keys.push_back(sp.root_base + "__" + m);
        }
        if (!requested.empty()) {
            keys.push_back(requested);
        }
        if (!sp.root_base.empty() && !sp.explicit_mood.empty()) {
            if (!sp.preset_suffix.empty()) keys.push_back(sp.root_base + sp.preset_suffix);
            keys.push_back(sp.root_base);
        }
        return keys;
    }

    static VoiceDirectiveParseResult parse_segments(
        const std::string & text,
        const std::string & initial_mood = "",
        const std::string & initial_expr = "",
        const std::string & initial_lang = "") {
        VoiceDirectiveParseResult res;
        std::string cur_mood = to_lower_ascii(trim(initial_mood));
        if (is_reset_mood(cur_mood)) cur_mood.clear();
        std::string cur_expr = normalize_expressiveness(initial_expr);
        std::string cur_lang = normalize_reverb_language(initial_lang);

        std::string buf;
        auto flush_buf = [&]() {
            std::string t = trim(buf);
            buf.clear();
            if (!t.empty()) {
                VoiceSegment seg;
                seg.kind           = VoiceSegment::Kind::Text;
                seg.text           = std::move(t);
                seg.mood           = cur_mood;
                seg.expressiveness = cur_expr;
                seg.language       = cur_lang;
                res.segments.push_back(std::move(seg));
            }
        };

        size_t i = 0;
        const size_t n = text.size();
        while (i < n) {
            if (text[i] == '[') {
                const size_t close = text.find(']', i + 1);
                // Do not intercept PronunciationLexicon inline overrides: [word](...)
                if (close != std::string::npos && close > i + 1 && close - i <= 40 &&
                    (close + 1 >= n || text[close + 1] != '(')) {
                    const std::string raw_inner = trim(text.substr(i + 1, close - i - 1));
                    const std::string low = to_lower_ascii(raw_inner);
                    bool matched = false;

                    if (low.rfind("mood:", 0) == 0) {
                        const std::string m = trim(low.substr(5));
                        if (is_valid_token(m)) {
                            flush_buf();
                            cur_mood = is_reset_mood(m) ? std::string{} : m;
                            res.had_directives = true;
                            matched = true;
                        }
                    } else if (low.rfind("expr:", 0) == 0 || low.rfind("express:", 0) == 0) {
                        const size_t colon = low.find(':');
                        const std::string e = normalize_expressiveness(low.substr(colon + 1));
                        if (!e.empty()) {
                            flush_buf();
                            cur_expr = e;
                            res.had_directives = true;
                            matched = true;
                        }
                    } else if (low.rfind("lang:", 0) == 0 || low.rfind("language:", 0) == 0) {
                        const size_t colon = low.find(':');
                        const std::string raw_l = trim(low.substr(colon + 1));
                        const std::string norm_l = normalize_reverb_language(raw_l);
                        if (!norm_l.empty() || is_reset_language(raw_l)) {
                            flush_buf();
                            cur_lang = norm_l; // empty resets to auto-detect / voice default
                            res.had_directives = true;
                            matched = true;
                        }
                    } else if (low.rfind("cue:", 0) == 0) {
                        const std::string c = canonical_cue_name(low.substr(4));
                        if (is_valid_token(c)) {
                            flush_buf();
                            VoiceSegment seg;
                            seg.kind           = VoiceSegment::Kind::Cue;
                            seg.text           = c;
                            seg.mood           = cur_mood;
                            seg.expressiveness = cur_expr;
                            res.segments.push_back(std::move(seg));
                            res.had_directives = true;
                            matched = true;
                        }
                    } else if (low == "pause" || low.rfind("pause:", 0) == 0) {
                        int ms = 250;
                        if (low.size() > 6) {
                            const std::string num = trim(low.substr(6));
                            bool all_dig = !num.empty();
                            for (char ch : num) {
                                if (!std::isdigit(static_cast<unsigned char>(ch))) { all_dig = false; break; }
                            }
                            if (all_dig) ms = std::clamp(std::atoi(num.c_str()), 50, 1500);
                        }
                        flush_buf();
                        VoiceSegment seg;
                        seg.kind           = VoiceSegment::Kind::Pause;
                        seg.mood           = cur_mood;
                        seg.expressiveness = cur_expr;
                        seg.pause_ms       = ms;
                        res.segments.push_back(std::move(seg));
                        res.had_directives = true;
                        matched = true;
                    } else {
                        const std::string canon_cue = canonical_cue_name(low);
                        if (is_known_shorthand_cue(canon_cue)) {
                            flush_buf();
                            VoiceSegment seg;
                            seg.kind           = VoiceSegment::Kind::Cue;
                            seg.text           = canon_cue;
                            seg.mood           = cur_mood;
                            seg.expressiveness = cur_expr;
                            res.segments.push_back(std::move(seg));
                            res.had_directives = true;
                            matched = true;
                        } else if (is_known_shorthand_mood(low)) {
                            flush_buf();
                            cur_mood = is_reset_mood(low) ? std::string{} : low;
                            res.had_directives = true;
                            matched = true;
                        }
                    }

                    if (matched) {
                        i = close + 1;
                        continue;
                    }
                }
            }
            buf.push_back(text[i]);
            ++i;
        }
        flush_buf();
        res.final_mood           = cur_mood;
        res.final_expressiveness = cur_expr;
        res.final_language       = cur_lang;
        return res;
    }

    static std::string strip_directives(const std::string & text) {
        const auto parsed = parse_segments(text);
        if (!parsed.had_directives) return text;
        std::string out;
        for (const auto & seg : parsed.segments) {
            if (seg.kind != VoiceSegment::Kind::Text || seg.text.empty()) continue;
            if (!out.empty()) out.push_back(' ');
            out += seg.text;
        }
        return out;
    }
};

// Lightweight in-memory library of 24 kHz studio-leveled nonverbal audio cues per voice.
// Layout: <cues_dir>/<voice_base>/<cue_name>[_<n>].wav  (e.g. cues/joker/chuckle_1.wav).
class VoiceCueLibrary {
public:
    struct CueBank {
        std::vector<std::vector<float>> takes;
        std::vector<size_t>             bag;
        size_t                          bag_pos  = 0;
        size_t                          last_idx = static_cast<size_t>(-1);
        std::mt19937_64                 rng;
        bool                            seeded   = false;
    };

    static std::string normalize_cue_stem(const std::string & stem) {
        std::string s = VoiceDirectives::to_lower_ascii(stem);
        // Strip trailing _<digits> or -<digits> variant suffix (e.g. chuckle_1 -> chuckle)
        size_t pos = s.size();
        while (pos > 0 && std::isdigit(static_cast<unsigned char>(s[pos - 1]))) --pos;
        if (pos < s.size() && pos > 1 && (s[pos - 1] == '_' || s[pos - 1] == '-')) {
            s.resize(pos - 1);
        }
        return VoiceDirectives::canonical_cue_name(s);
    }

    size_t load_dir(const std::string & dir, uint32_t target_sr = 24000) {
        std::error_code ec;
        if (dir.empty() || !std::filesystem::is_directory(dir, ec)) return 0;
        size_t loaded = 0;
        std::vector<std::filesystem::path> entries;
        for (const auto & e : std::filesystem::directory_iterator(dir, ec)) {
            entries.push_back(e.path());
        }
        std::sort(entries.begin(), entries.end());

        auto load_wav_into = [&](const std::string & vbase, const std::filesystem::path & wav_path) {
            const std::string ext = VoiceDirectives::to_lower_ascii(wav_path.extension().string());
            if (ext != ".wav" && ext != ".flac" && ext != ".mp3" && ext != ".ogg") return;
            std::vector<float> audio;
            uint32_t sr = 0;
            if (!io::read_audio_file(wav_path.string(), audio, sr) || audio.empty() || sr == 0) {
                std::fprintf(stderr, "[Cues] Warning: failed to read cue audio %s\n", wav_path.string().c_str());
                return;
            }
            if (sr != target_sr) {
                audio = HiggsCodecEncoder::resample_sinc(audio, static_cast<int>(sr), static_cast<int>(target_sr), true);
            }
            const std::string cue_key = normalize_cue_stem(wav_path.stem().string());
            if (cue_key.empty()) return;
            const bool is_breathy = (cue_key == "sigh" || cue_key == "gasp");
            dsp::StudioFxChain::trim_edge_silence(audio, static_cast<float>(target_sr), 0.005f, 12.0f, 30.0f);
            // Match cue tonal curve (HPF + warmth + de-mud + de-harsh) to _studio TTS speech so
            // leading cues share the exact same acoustic signature as synthesized speech.
            dsp::StudioFxConfig fx_cfg;
            fx_cfg.sample_rate_hz = static_cast<float>(target_sr);
            dsp::StudioFxChain fx(fx_cfg);
            fx.process_inplace(audio);
            // Keep cues naturally 2.5-6 dB below full speech RMS and cap makeup gain at +6 dB
            // so quiet takes never get their background noise floor boosted.
            const float target_rms = is_breathy ? 0.052f : 0.078f;
            dsp::StudioFxChain::level_speech_rms(audio, target_rms, 6.0f, -10.0f, 0.80f);
            dsp::StudioFxChain::apply_edge_fades(
                audio, static_cast<float>(target_sr),
                is_breathy ? 14.0f : 10.0f,
                is_breathy ? 28.0f : 24.0f);
            banks_[vbase][cue_key].takes.push_back(std::move(audio));
            ++loaded;
        };

        for (const auto & p : entries) {
            if (std::filesystem::is_directory(p, ec)) {
                const std::string vbase = VoiceDirectives::to_lower_ascii(p.filename().string());
                std::vector<std::filesystem::path> files;
                for (const auto & f : std::filesystem::directory_iterator(p, ec)) {
                    if (f.is_regular_file(ec)) files.push_back(f.path());
                }
                std::sort(files.begin(), files.end());
                for (const auto & f : files) load_wav_into(vbase, f);
            } else if (std::filesystem::is_regular_file(p, ec)) {
                load_wav_into("*", p);
            }
        }
        return loaded;
    }

    void add_cue(const std::string & voice_base, const std::string & cue_name, std::vector<float> samples) {
        if (samples.empty()) return;
        const std::string vb = VoiceDirectives::to_lower_ascii(voice_base);
        const std::string ck = VoiceDirectives::canonical_cue_name(cue_name);
        banks_[vb][ck].takes.push_back(std::move(samples));
    }

    const std::vector<float> * pick_next(const std::string & voice_base, const std::string & cue_name) {
        const std::string vb = VoiceDirectives::to_lower_ascii(voice_base);
        const std::string ck = VoiceDirectives::canonical_cue_name(cue_name);
        auto try_bank = [&](const std::string & key) -> const std::vector<float> * {
            auto vit = banks_.find(key);
            if (vit == banks_.end()) return nullptr;
            auto cit = vit->second.find(ck);
            if (cit == vit->second.end() || cit->second.takes.empty()) return nullptr;
            auto & bank = cit->second;
            const size_t n = bank.takes.size();
            if (n == 1) return &bank.takes[0];
            if (!bank.seeded) {
                const uint64_t seed =
                    static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count()) ^
                    (std::hash<std::string>{}(key + ":" + ck) * 0x9e3779b97f4a7c15ULL);
                bank.rng.seed(seed);
                bank.seeded = true;
            }
            if (bank.bag.size() != n || bank.bag_pos >= n) {
                bank.bag.resize(n);
                std::iota(bank.bag.begin(), bank.bag.end(), size_t{0});
                std::shuffle(bank.bag.begin(), bank.bag.end(), bank.rng);
                // Guarantee no back-to-back repeat across bag refills when >= 2 takes exist.
                if (bank.last_idx < n && bank.bag.front() == bank.last_idx) {
                    std::swap(bank.bag[0], bank.bag[1]);
                }
                bank.bag_pos = 0;
            }
            const size_t idx = bank.bag[bank.bag_pos++];
            bank.last_idx = idx;
            return &bank.takes[idx];
        };
        if (const auto * hit = try_bank(vb)) return hit;
        return try_bank("*");
    }

    bool has_cue(const std::string & voice_base, const std::string & cue_name) const {
        const std::string vb = VoiceDirectives::to_lower_ascii(voice_base);
        const std::string ck = VoiceDirectives::canonical_cue_name(cue_name);
        auto check = [&](const std::string & key) -> bool {
            auto vit = banks_.find(key);
            if (vit == banks_.end()) return false;
            auto cit = vit->second.find(ck);
            return cit != vit->second.end() && !cit->second.takes.empty();
        };
        return check(vb) || check("*");
    }

    size_t total_cues() const noexcept {
        size_t n = 0;
        for (const auto & [vb, m] : banks_) {
            for (const auto & [ck, b] : m) n += b.takes.size();
        }
        return n;
    }

    std::vector<std::string> cues_for(const std::string & voice_base) const {
        std::vector<std::string> out;
        auto vit = banks_.find(VoiceDirectives::to_lower_ascii(voice_base));
        if (vit == banks_.end()) return out;
        for (const auto & [ck, b] : vit->second) {
            if (!b.takes.empty()) out.push_back(ck);
        }
        return out;
    }

    std::string summary_json() const {
        std::ostringstream js;
        js << "{";
        bool first_v = true;
        for (const auto & [vb, m] : banks_) {
            if (!first_v) js << ",";
            first_v = false;
            js << "\"" << vb << "\":[";
            bool first_c = true;
            for (const auto & [ck, b] : m) {
                if (b.takes.empty()) continue;
                if (!first_c) js << ",";
                first_c = false;
                js << "\"" << ck << "\"";
            }
            js << "]";
        }
        js << "}";
        return js.str();
    }

private:
    std::map<std::string, std::map<std::string, CueBank>> banks_;
};

} // namespace llama_voice
