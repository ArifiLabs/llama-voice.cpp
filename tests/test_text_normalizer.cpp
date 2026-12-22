#include "llama_voice/bpe_tokenizer.hpp"
#include "llama_voice/diarize_utils.hpp"
#include "llama_voice/homographs.hpp"
#include "llama_voice/pronunciation.hpp"
#include "llama_voice/text_normalizer.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <tuple>
#include <vector>

int main() {
    using llama_voice::TextNormalizer;
    const std::vector<std::tuple<std::string, std::string, std::string>> cases = {
        {"en", "All systems are online.", "All systems are online."},
        {"en", "It costs $12.50 today.", "It costs twelve dollars and fifty cents today."},
        {"en", "Battery is at 98% and 72°F.", "Battery is at ninety eight percent and seventy two degrees Fahrenheit."},
        {"en", "Meet Dr. Smith at 3:05 on the 21st floor.", "Meet Doctor Smith at three oh five on the twenty first floor."},
        {"en", "Latency dropped to 150ms at 24kHz (2.5x faster).",
         "Latency dropped to one hundred fifty milliseconds at twenty four kilohertz, two point five times faster."},
        {"en", "In 2026 we hit 1,024 tokens.", "In twenty twenty six we hit one thousand twenty four tokens."},
        // Space-separated units, binary units, singular/plural & UTF-8 math
        {"en", "Running at 24 kHz in 44.3 ms with 117 MiB RAM and 65 dB SNR.",
         "Running at twenty four kilohertz in forty four point three milliseconds with one hundred seventeen mebibytes RAM and sixty five decibels S N R."},
        {"en", "Only 1 ms delay on a 35 W mini PC at 99.4× RT.",
         "Only one millisecond delay on a thirty five watts mini P C at ninety nine point four times real time."},
        // Hardware identifiers, C++20, AVX-512, acronyms, versions
        {"en", "Radeon 780M iGPU runs C++20 and AVX-512 in v0.1.0.",
         "Radeon seven hundred eighty M I G P U runs C plus plus twenty and A V X five twelve in version zero point one point zero."},
        {"en", "Turn off the living room TV and AC, and check the GPU VRAM.",
         "Turn off the living room T V and A C, and check the G P U vee-ram."},
        {"en", "Stream 128 kbps MP3 or FLAC on x64 and arm64 in Q5_0.",
         "Stream one hundred twenty eight kilobits per second M P three or flack on X sixty four and arm sixty four in Q five zero."},

        // New v0.5.0-rc2 human spoken-prose verbalizer coverage:
        // 1. Broken acronym plurals fixed (G P U's / A P I's, never "G P us" / "A P is") + unseen initialisms
        {"en", "Modern GPUs, CPUs, and cloud APIs run LLMs over HTTPS and MQTT.",
         "Modern G P U's, C P U's, and cloud A P I's run L L M's over H T T P S and M Q T T."},
        {"en", "Check the FAQ on NASA, FBI, CEO's, and HBM TDP specs.",
         "Check the F A Q on NASA, F B I, C E O's, and H B M T D P specs."},
        {"en", "In the U.S., Dr. Lee has a Ph.D., e.g. in AI.",
         "In the U S, Doctor Lee has a P H D, for example in A I."},
        // 2. Times with AM/PM (both attached and spaced)
        {"en", "Set an alarm for 7:30pm and a reminder at 7:00 AM and 9am.",
         "Set an alarm for seven thirty P M and a reminder at seven A M and nine A M."},
        // 3. Dates (ISO, US slash, Month Day)
        {"en", "Released on 2026-12-08 and 12/08/2026, or Dec 8.",
         "Released on December eighth, twenty twenty six and December eighth, twenty twenty six, or December eighth."},
        // 4. Context-aware 4-digit years vs ports/rooms/scores
        {"en", "Open port 2048 in room 1950 since 1998.",
         "Open port two thousand forty eight in room one thousand nine hundred fifty since nineteen ninety eight."},
        // 5. Context-aware St. (Street vs Saint)
        {"en", "Drive to 123 Main St. near St. Louis Ave.",
         "Drive to one hundred twenty three Main Street near Saint Louis Avenue."},
        // 6. Signed numbers (+/-/~/), ranks (#), comparisons, ranges, compounds
        {"en", "Gain is +3.0 dB at 2-8 kHz (~5 ms) and rank #8.",
         "Gain is plus three point zero decibels at two to eight kilohertz, about five milliseconds, and rank number eight."},
        {"en", "Set a 20-minute timer for 10-15 people at 68-72°F.",
         "Set a twenty minute timer for ten to fifteen people at sixty eight to seventy two degrees Fahrenheit."},
        {"en", "Scores >= 90% are +15% better than 4-bit baselines.",
         "Scores greater than or equal to ninety percent are plus fifteen percent better than four bit baselines."},
        // 7. Currencies with scale suffixes (k/M/B), rates (/hr, /mo), EUR/GBP
        {"en", "Funding hit $2.5M at $0.25/hr, $0.00/hr local, €25, or £10.50.",
         "Funding hit two point five million dollars at twenty five cents per hour, zero dollars per hour local, twenty five euros, or ten pounds and fifty pence."},
        // 8. Fractions, ratios, 24/7, slash pairs
        {"en", "Add 3/4 cup, runs 24/7, scored 107/116 in clean/verbatim mode.",
         "Add three quarters cup, runs twenty four seven, scored one hundred seven out of one hundred sixteen in clean or verbatim mode."},
        // 9. Semver RC tags, scale model sizes, IPv4, phone numbers, URLs, emails, .cpp
        {"en", "Upgrade llama-voice.cpp to v0.5.0-rc2 on 192.168.1.50 (1.7B, 16k).",
         "Upgrade llama voice dot C P P to version zero point five point zero, release candidate two on one ninety two dot one sixty eight dot one dot fifty, one point seven billion, sixteen thousand."},
        {"en", "Call (415) 555-0192 or email hello@arifilabs.com via https://arifilabs.com/voice.",
         "Call four one five, five five five, zero one nine two or email hello at arifilabs dot com via arifilabs dot com slash voice."},
        // 10. LLM Markdown stripping + snake_case cleanup
        {"en", "### Status\n**Ready** with `voice_unified` at [ArifiLabs](https://arifilabs.com).",
         "Status. Ready with voice unified at ArifiLabs."},
        // 11. Multi-language Romance number normalization (es, fr, it, pt)
        {"es", "La temperatura es 24 y bateria al 95% por €12.",
         "La temperatura es veinticuatro y bateria al noventa y cinco por ciento por doce euros."},
        {"fr", "Il coute €85 avec 71% de batterie.",
         "Il coute quatre-vingt-cinq euros avec soixante et onze pour cent de batterie."},
        {"it", "Costa €48 al 21%.",
         "Costa quarantotto euros al ventuno per cento."},
        {"pt", "Custa $42 com 100% de carga.",
         "Custa quarenta e dois dolares com cem por cento de carga."},

        // 12. Historical years, decades, year ranges, era markers, T. rex & Roman numerals (dinosaur bug fix!)
        {"en", "Dinosaurs were named in 1842, after fossils found in 1800 and the early 1800s.",
         "Dinosaurs were named in eighteen forty two, after fossils found in eighteen hundred and the early eighteen hundreds."},
        {"en", "From 1800 to 1850, and between 1800-1850 or 1939–1945, science evolved rapidly.",
         "From eighteen hundred to eighteen fifty, and between eighteen hundred to eighteen fifty or nineteen thirty nine to nineteen forty five, science evolved rapidly."},
        {"en", "On July 4, 1776 and in 1805, 1492, and 1066, c. 1200 BC.",
         "On July fourth, seventeen seventy six and in eighteen oh five, fourteen ninety two, and ten sixty six, circa twelve hundred B C."},
        {"en", "Not a year: 1800 years ago, 1,800 dollars, around 1800 species, and takes 30s.",
         "Not a year: one thousand eight hundred years ago, one thousand eight hundred dollars, around one thousand eight hundred species, and takes thirty seconds."},
        {"en", "Decades: the 1840s, the 1980s, the 1990s, the 2000s, the 2020s, '80s music, and in the 90s.",
         "Decades: the eighteen forties, the nineteen eighties, the nineteen nineties, the two thousands, the twenty twenties, eighties music, and in the nineties."},
        {"en", "Dr. Owen studied T. rex and T-Rex DNA, while World War II and Chapter IV mention Henry VIII and Queen Elizabeth II.",
         "Doctor Owen studied T rex and T rex D N A, while World War two and Chapter four mention Henry the eighth and Queen Elizabeth the second."},
        // 13. Chemical formulas, media resolutions, currency ranges, mixed fractions, negative temps & ordinal dates
        {"en", "CO2 and H2O levels at -10°F, 4K 1080p 5G video, $10-$20 or €20-€30, 1 1/2 cups and 2 3/4 inches on the 4th of July, 1776.",
         "C O two and H two O levels at minus ten degrees Fahrenheit, four K ten eighty P five G video, ten to twenty dollars or twenty to thirty euros, one and a half cups and two and three quarters inches on the fourth of July, seventeen seventy six."},
        // 14. Spoken math, exponents, C++20, hardware memory/compute units & Greek symbols
        {"en", "In C++20, x^2 + sqrt(16) => 55 TOPS and 123 MiB at +/- 0.5 ms.",
         "In C plus plus twenty, x squared plus square root of sixteen implies fifty five TOPS and one hundred twenty three mebibytes at plus or minus zero point five milliseconds."},
        // 15. Attached & spaced nutrition units (g, ml/mL, kcal) without breaking 5G or ML
        {"en", "Today: 241.3g protein, 1g salt, 500ml water, 1mL extract, 1454kcal total.",
         "Today: two hundred forty one point three grams protein, one gram salt, five hundred milliliters water, one milliliter extract, one thousand four hundred fifty four kilocalories total."},
        {"en", "Spaced: 241.3 g, 500 mL, 1454 kcal, 10-20g carbs; keep 5G and 2 ML models.",
         "Spaced: two hundred forty one point three grams, five hundred milliliters, one thousand four hundred fifty four kilocalories, ten to twenty grams carbs; keep five G and two M L models."},
    };

    bool ok = true;
    for (const auto & [lang, in, want] : cases) {
        const std::string got = TextNormalizer::normalize(in, lang);
        if (got != want) {
            std::fprintf(stderr, "FAIL [%s]:\n  in:   %s\n  got:  %s\n  want: %s\n",
                         lang.c_str(), in.c_str(), got.c_str(), want.c_str());
            ok = false;
        }
    }
    if (!ok) return EXIT_FAILURE;

    // Context-aware English homograph IPA disambiguation checks (Kokoro-82M & Kale-Nano G2P)
    using llama_voice::g2p::resolve_english_homograph_ipa;
    auto check_h = [&](const char * w, const char * prev, const char * next, bool past, bool gb, const char * want) {
        const std::string got = resolve_english_homograph_ipa(w, prev, next, past, gb);
        if (got != want) {
            std::fprintf(stderr, "FAIL homograph '%s' (prev='%s' next='%s'): got='%s' want='%s'\n",
                         w, prev, next, got.c_str(), want);
            ok = false;
        }
    };
    check_h("read",  "will",    "it",        false, false, "ɹˈiːd");
    check_h("read",  "have",    "that",      false, false, "ɹˈɛd");
    check_h("read",  "I",       "it",        true,  false, "ɹˈɛd");
    check_h("live",  "to",      "in",        false, false, "lˈɪv");
    check_h("live",  "a",       "broadcast", false, false, "lˈaɪv");
    check_h("live",  "is",      "",          false, false, "lˈaɪv");
    check_h("lead",  "old",     "pipe",      false, false, "lˈɛd");
    check_h("wind",  "will",    "up",        false, false, "wˈaɪnd");
    check_h("close", "please",  "the",       false, false, "klˈoʊz");
    check_h("close", "very",    "to",        false, false, "klˈoʊs");
    check_h("close", "very",    "to",        false, true,  "klˈəʊs");
    check_h("tear",  "will",    "down",      false, false, "tˈɛɹ");
    check_h("tear",  "single",  "fell",      false, false, "tˈɪɹ");
    if (!ok) return EXIT_FAILURE;

    // Custom pronunciation lexicon + inline [word](/ipa/|say) override checks
    {
        using llama_voice::PronunciationEntry;
        using llama_voice::PronunciationLexicon;

        // Inline phoneme slot extraction (preserves Markdown links!)
        const std::string in_txt = "Welcome to [Arifi](/ɑːɹˈiːfiː/|Ah reef ee) and [ecobee](ee co bee) at [site](https://arifilabs.com).";
        const auto ph = PronunciationLexicon::preprocess_inline(in_txt, /*for_phoneme_engine=*/true);
        const auto tx = PronunciationLexicon::preprocess_inline(in_txt, /*for_phoneme_engine=*/false);
        if (ph.ipa_slots.size() != 1 || ph.ipa_slots.at("lvipaslot" + std::string("a")) != "ɑːɹˈiːfiː" ||
            ph.text.find("ee co bee") == std::string::npos || ph.text.find("https://arifilabs.com") == std::string::npos) {
            std::fprintf(stderr, "FAIL: inline phoneme preprocess mismatch: %s\n", ph.text.c_str());
            return EXIT_FAILURE;
        }
        if (tx.text != "Welcome to Ah reef ee and ee co bee at [site](https://arifilabs.com).") {
            std::fprintf(stderr, "FAIL: inline text preprocess mismatch: %s\n", tx.text.c_str());
            return EXIT_FAILURE;
        }

        // Line-based & JSON lexicon parsing + Reverb respelling
        PronunciationLexicon lex;
        if (!lex.load_from_string("# comment\nArifi = /ɑːɹˈiːfiː/ | Ah reef ee\nQwen = /tʃwˈɛn/ | chwen\n") || lex.size() != 2) {
            std::fprintf(stderr, "FAIL: line-format pronunciation parse failed\n");
            return EXIT_FAILURE;
        }
        PronunciationEntry e;
        if (!lex.lookup("arifi", e) || e.ipa != "ɑːɹˈiːfiː" || e.say != "Ah reef ee") {
            std::fprintf(stderr, "FAIL: pronunciation lookup mismatch\n");
            return EXIT_FAILURE;
        }
        if (lex.apply_text_respellings("Ask Arifi about Qwen today.") != "Ask Ah reef ee about chwen today.") {
            std::fprintf(stderr, "FAIL: apply_text_respellings mismatch\n");
            return EXIT_FAILURE;
        }
        // Possessive + Breeze parenthetical cues must remain intact
        if (lex.apply_text_respellings("(clears throat) Ask Arifi's Qwen team.") !=
            "(clears throat) Ask Ah reef ee's chwen team.") {
            std::fprintf(stderr, "FAIL: possessive/cue respelling mismatch\n");
            return EXIT_FAILURE;
        }
        if (!lex.load_from_string("{\"ecobee\":{\"ipa\":\"ˈiːkoʊbiː\",\"say\":\"ee co bee\"},\"ReSpeaker\":\"ree speaker\"}") ||
            lex.size() != 2 || lex.apply_text_respellings("Check ecobee and ReSpeaker.") != "Check ee co bee and ree speaker.") {
            std::fprintf(stderr, "FAIL: JSON pronunciation parse failed\n");
            return EXIT_FAILURE;
        }
        if (lex.snapshot().size() != 2 || !lex.remove("ecobee") || lex.size() != 1 || lex.remove("missing")) {
            std::fprintf(stderr, "FAIL: pronunciation snapshot/remove mismatch\n");
            return EXIT_FAILURE;
        }
        // Optional 3rd native-script slot (word = /ipa/ | latin_say | native_script)
        if (!lex.load_from_string("Salaam = /sɑːlˈɑːm/ | Salaam | سَلَام\n") || lex.size() != 1) {
            std::fprintf(stderr, "FAIL: 3-slot native-script parse failed\n");
            return EXIT_FAILURE;
        }
        if (!lex.lookup("salaam", e) || e.ipa != "sɑːlˈɑːm" || e.say != "Salaam" || e.native != "سَلَام") {
            std::fprintf(stderr, "FAIL: 3-slot lookup mismatch\n");
            return EXIT_FAILURE;
        }
        if (lex.apply_text_respellings("Say Salaam now.", /*allow_native_script=*/false) != "Say Salaam now.") {
            std::fprintf(stderr, "FAIL: Latin-only engine should select say slot\n");
            return EXIT_FAILURE;
        }
        if (lex.apply_text_respellings("Say Salaam now.", /*allow_native_script=*/true) != "Say سَلَام now.") {
            std::fprintf(stderr, "FAIL: Multilingual engine should select native script slot\n");
            return EXIT_FAILURE;
        }
        if (llama_voice::TextNormalizer::normalize("Say سَلَام now.", "en").find("سَلَام") == std::string::npos) {
            std::fprintf(stderr, "FAIL: TextNormalizer dropped inline native UTF-8 script\n");
            return EXIT_FAILURE;
        }
        if (!lex.load_from_string("{\"Tokyo\":{\"ipa\":\"tˈoʊkjoʊ\",\"say\":\"Tokyo\",\"native\":\"東京\"}}") ||
            lex.apply_text_respellings("Visit Tokyo.", true) != "Visit 東京." ||
            lex.apply_text_respellings("Visit Tokyo.", false) != "Visit Tokyo.") {
            std::fprintf(stderr, "FAIL: JSON native-script slot mismatch\n");
            return EXIT_FAILURE;
        }
    }

    // Productive English OOV prefix decomposition + modern stem IPA checks
    {
        auto mock_lex = [](std::string_view sw, std::string & out) -> bool {
            if (sw == "fill")   { out = "fˈɪl"; return true; }
            if (sw == "warm")   { out = "wˈɔːɹm"; return true; }
            if (sw == "fetch")  { out = "fˈɛtʃ"; return true; }
            if (sw == "encode") { out = "ɪŋkˈoʊd"; return true; }
            if (sw == "word")   { out = "wˈɜːɹd"; return true; }
            if (sw == "reload") { out = "ɹɪlˈoʊd"; return true; }
            return false;
        };
        if (llama_voice::g2p::resolve_oov_compound_ipa("prefill", false, mock_lex) != "pɹˌiːfˈɪl") {
            std::fprintf(stderr, "FAIL: prefill compound IPA mismatch\n");
            return EXIT_FAILURE;
        }
        if (llama_voice::g2p::resolve_oov_compound_ipa("prewarm", false, mock_lex) != "pɹˌiːwˈɔːɹm") {
            std::fprintf(stderr, "FAIL: prewarm compound IPA mismatch\n");
            return EXIT_FAILURE;
        }
        if (llama_voice::g2p::resolve_oov_compound_ipa("prefetch", false, mock_lex) != "pɹˌiːfˈɛtʃ") {
            std::fprintf(stderr, "FAIL: prefetch compound IPA mismatch\n");
            return EXIT_FAILURE;
        }
        if (llama_voice::g2p::resolve_oov_compound_ipa("reencode", false, mock_lex) != "ɹˌiːɪŋkˈoʊd") {
            std::fprintf(stderr, "FAIL: reencode compound IPA mismatch\n");
            return EXIT_FAILURE;
        }
        if (llama_voice::g2p::resolve_oov_compound_ipa("dequantize", false, mock_lex) != "dˌiːkwˈɑːntaɪz") {
            std::fprintf(stderr, "FAIL: dequantize compound IPA mismatch\n");
            return EXIT_FAILURE;
        }
        if (llama_voice::g2p::resolve_oov_compound_ipa("subword", false, mock_lex) != "sˌʌbwˈɜːɹd") {
            std::fprintf(stderr, "FAIL: subword compound IPA mismatch\n");
            return EXIT_FAILURE;
        }
        if (llama_voice::g2p::resolve_oov_compound_ipa("autoreload", false, mock_lex) != "ˌɔːtoʊɹɪlˈoʊd") {
            std::fprintf(stderr, "FAIL: autoreload compound IPA mismatch\n");
            return EXIT_FAILURE;
        }
        if (!llama_voice::g2p::resolve_oov_compound_ipa("prexyzzy", false, mock_lex).empty()) {
            std::fprintf(stderr, "FAIL: unknown stem should not falsely decompose\n");
            return EXIT_FAILURE;
        }
    }

    // Cohere 2.0 word-to-turn grouping & same-speaker merge checks
    {
        std::vector<llama_voice::CohereAsrWord> words = {
            {"Hello", 0.10, 0.40}, {"there.", 0.42, 0.80},
            {"Welcome", 1.40, 1.85}, {"home.", 1.90, 2.25},
        };
        auto turns = llama_voice::group_cohere_words_into_turns(words, "Hello there. Welcome home.", 2.5);
        if (turns.size() != 2 || std::get<2>(turns[0]) != "Hello there." || std::get<2>(turns[1]) != "Welcome home.") {
            std::fprintf(stderr, "FAIL: group_cohere_words_into_turns got %zu turns\n", turns.size());
            return EXIT_FAILURE;
        }
        std::vector<llama_voice::DiarizedSegment> raw = {
            {0.10, 0.80, "Speaker 1", 0.90f, "Hello."},
            {1.10, 1.80, "Speaker 1", 0.80f, "Still me."},
            {2.30, 3.10, "Speaker 2", 0.88f, "Hi back."},
        };
        auto merged = llama_voice::merge_adjacent_same_speaker(raw, 0.65);
        if (merged.size() != 2 || merged[0].speaker != "Speaker 1" || merged[0].text != "Hello. Still me." || merged[1].speaker != "Speaker 2") {
            std::fprintf(stderr, "FAIL: merge_adjacent_same_speaker mismatch (size=%zu)\n", merged.size());
            return EXIT_FAILURE;
        }
    }

    // Automatic internal-punctuation pause budget in BpeTokenizer::estimate_frames()
    {
        using llama_voice::BpeTokenizer;
        const std::string ref_text = "Nice to meet you.";
        const int ref_frames = 25;

        auto est_with_env = [&](const std::string & txt, const char * env_val) -> int {
#ifdef _WIN32
            _putenv_s("GGML_ARIFI_PUNCT_PAUSE", env_val ? env_val : "");
#else
            if (env_val) setenv("GGML_ARIFI_PUNCT_PAUSE", env_val, 1);
            else unsetenv("GGML_ARIFI_PUNCT_PAUSE");
#endif
            return BpeTokenizer::estimate_frames(txt, ref_text, ref_frames, 1.0f);
        };

        // 1. Single-sentence utterances (trailing punctuation only) must NOT change at all.
        const int single_off = est_with_env("Turn on the kitchen light.", "0");
        const int single_on  = est_with_env("Turn on the kitchen light.", "1");
        if (single_on != single_off) {
            std::fprintf(stderr, "FAIL: single-sentence frame budget changed (%d -> %d)\n", single_off, single_on);
            return EXIT_FAILURE;
        }
        const int ar_single_off = est_with_env("كيف حالك اليوم؟", "0");
        const int ar_single_on  = est_with_env("كيف حالك اليوم؟", "1");
        if (ar_single_on != ar_single_off) {
            std::fprintf(stderr, "FAIL: Arabic single-sentence frame budget changed (%d -> %d)\n", ar_single_off, ar_single_on);
            return EXIT_FAILURE;
        }

        // 2. Multi-sentence & multi-clause utterances (EN + Arabic) must allocate internal breath pauses.
        const int en_multi_off = est_with_env("Good morning, sir. All systems are online.", "0");
        const int en_multi_on  = est_with_env("Good morning, sir. All systems are online.", "1");
        if (en_multi_on < en_multi_off + 5) {
            std::fprintf(stderr, "FAIL: EN multi-sentence pause budget too small (%d -> %d)\n", en_multi_off, en_multi_on);
            return EXIT_FAILURE;
        }
        const int ar_multi_off = est_with_env("مرحباً! كل شيء يعمل محلياً على جهازك، بسرعة وخصوصية تامة.", "0");
        const int ar_multi_on  = est_with_env("مرحباً! كل شيء يعمل محلياً على جهازك، بسرعة وخصوصية تامة.", "1");
        if (ar_multi_on < ar_multi_off + 5) {
            std::fprintf(stderr, "FAIL: Arabic multi-sentence pause budget too small (%d -> %d)\n", ar_multi_off, ar_multi_on);
            return EXIT_FAILURE;
        }

        // 3. Decimals, grouped thousands, clock times, and abbreviations must NOT inflate pauses.
        const int num_off = est_with_env("Set to 3.14 or 1,000 at 12:30 for Dr. Smith.", "0");
        const int num_on  = est_with_env("Set to 3.14 or 1,000 at 12:30 for Dr. Smith.", "1");
        if (num_on != num_off) {
            std::fprintf(stderr, "FAIL: numbers/abbreviations inflated pause budget (%d -> %d)\n", num_off, num_on);
            return EXIT_FAILURE;
        }

        // 4. Consecutive punctuation ("..." / "?!") collapses into one breath pause instead of multiplying.
        const int single_break = est_with_env("Wait. What happened next.", "1");
        const int multi_dots   = est_with_env("Wait... What happened next.", "1");
        if (multi_dots > single_break + 3) {
            std::fprintf(stderr, "FAIL: ellipsis over-inflated pause budget (single=%d dots=%d)\n", single_break, multi_dots);
            return EXIT_FAILURE;
        }

        // 5. L-097 natural pace clamp [0.44, 0.55] on >=30-frame fast refs + inline Arabic proper noun weight
        {
            const std::string fast_ref = "As you wish, sir. I've also prepared a safety briefing for you to entirely ignore.";
            const int fast_ref_frames = 100; // 20.6 chars/s hurried reference clip
            const int f_clamped = BpeTokenizer::estimate_frames("Good evening, sir. All systems are nominal.", fast_ref, fast_ref_frames, 1.0f);
            // At w_per_frame clamped <= 0.55, 43 chars -> >= 68 frames (natural pace, not hurried < 60 frames)
            if (f_clamped < 68) {
                std::fprintf(stderr, "FAIL: fast-ref pace clamp too high (%d frames < 68)\n", f_clamped);
                return EXIT_FAILURE;
            }
            const int f_latin_name  = BpeTokenizer::estimate_frames("Good evening, Mr. Tariq. All systems online.", fast_ref, fast_ref_frames, 1.0f);
            const int f_inline_arab = BpeTokenizer::estimate_frames("Good evening, Mr. \xD8\xB7\xD9\x8E\xD8\xA7\xD8\xB1\xD9\x90\xD9\x82. All systems online.", fast_ref, fast_ref_frames, 1.0f);
            if (std::abs(f_inline_arab - f_latin_name) > 2) {
                std::fprintf(stderr, "FAIL: inline Arabic name duration drift (latin=%d arab=%d)\n", f_latin_name, f_inline_arab);
                return EXIT_FAILURE;
            }
        }

#ifdef _WIN32
        _putenv_s("GGML_ARIFI_PUNCT_PAUSE", "");
#else
        unsetenv("GGML_ARIFI_PUNCT_PAUSE");
#endif
    }

    std::printf("PASS: test_text_normalizer (%zu cases + 13 homograph + pronunciation + diarization + punct pause)\n", cases.size());
    return EXIT_SUCCESS;
}
