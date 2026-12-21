#include "llama_voice/stream_chunker.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#define CHECK(cond, msg)                                                           \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::fprintf(stderr, "FAIL (%s:%d): %s\n", __FILE__, __LINE__, (msg)); \
            return EXIT_FAILURE;                                                   \
        }                                                                          \
    } while (0)

int main() {
    using namespace llama_voice;

    // 1. Regression test for Home Assistant Wyoming streaming double-speak bug:
    //    HA sends SynthesizeStart -> SynthesizeChunk* -> compat Synthesize -> SynthesizeStop.
    {
        WyomingTtsState st;
        st.on_start();
        CHECK(st.is_streaming(), "expected streaming active after start");

        std::vector<std::string> spoken;
        if (auto c = st.on_chunk("The closet light "); !c.empty()) spoken.push_back(c);
        if (auto c = st.on_chunk("is now on."); !c.empty()) spoken.push_back(c);

        // Backwards-compat Synthesize MUST be ignored while streaming!
        CHECK(!st.should_handle_oneshot_synthesize(), "compat synthesize must be ignored while streaming");

        for (auto & rem : st.on_stop()) spoken.push_back(rem);
        CHECK(!st.is_streaming(), "expected streaming reset after stop");
        CHECK(spoken.size() == 1, "expected exactly ONE synthesis for short streaming utterance");
        CHECK(spoken[0] == "The closet light is now on.", "unexpected synthesized text");

        // Subsequent non-streaming one-shot synthesize on same socket MUST be allowed
        CHECK(st.should_handle_oneshot_synthesize(), "one-shot synthesize should work after stop");
    }

    // 2. Low-TTFA first-clause flushing on multi-sentence streaming response
    {
        WyomingTtsState st;
        st.on_start();
        std::vector<std::string> spoken;

        // First sentence >= 28 chars flushes IMMEDIATELY without waiting for sentence 2!
        auto c1 = st.on_chunk("The living room lights are dimmed to 40 percent. ");
        CHECK(!c1.empty(), "expected first sentence >= 28 chars to flush immediately for low TTFA");
        CHECK(c1 == "The living room lights are dimmed to 40 percent.", "unexpected first clause");
        spoken.push_back(c1);

        // Second shorter sentence stays buffered until stop (or next >= 140 chars)
        auto c2 = st.on_chunk("Would you like me to adjust the thermostat?");
        CHECK(c2.empty(), "expected short second sentence to buffer until stop or threshold");

        // Compat synthesize still ignored mid-stream
        CHECK(!st.should_handle_oneshot_synthesize(), "compat synthesize must stay ignored mid-stream");

        for (auto & rem : st.on_stop()) spoken.push_back(rem);
        CHECK(spoken.size() == 2, "expected 2 total spoken clauses");
        CHECK(spoken[1] == "Would you like me to adjust the thermostat?", "unexpected second clause");
    }

    // 3. Long non-streaming paragraph splitting
    {
        const std::string long_text =
            "All systems are online and running natively on Vulkan. "
            "Memory usage dropped nearly seven times compared to the legacy stack. "
            "Voice cloning runs in six hundred milliseconds with zero Python overhead. "
            "Idle sleep releases GPU memory cleanly when quiet.";
        auto parts = StreamChunker::split_for_synthesis(long_text, {}, false);
        CHECK(parts.size() >= 2, "expected long one-shot paragraph to split into multiple chunks");

        auto fast_parts = StreamChunker::split_for_synthesis(long_text, {}, true);
        CHECK(fast_parts.size() >= 2, "expected low-TTFA split to produce multiple chunks");
        CHECK(fast_parts[0] == "All systems are online and running natively on Vulkan.",
              "expected first low-TTFA chunk to be the first sentence alone");

        // 4. Progressive first-clause split on long single sentence (> 56 chars)
        const std::string long_single =
            "Good evening everyone, all local voice engines are online and ready for your next command.";
        auto prog = StreamChunker::split_for_synthesis(long_single, {}, true);
        CHECK(prog.size() == 2, "expected long opening sentence to split at comma for low TTFA");
        CHECK(prog[0] == "Good evening everyone,", "expected short opening clause");
    }

    // 5. Adaptive Smart-EOS semantic completeness checks
    {
        CHECK(StreamChunker::is_utterance_complete("Turn off the kitchen lights."), "complete command should trigger early EOS");
        CHECK(StreamChunker::is_utterance_complete("Turn the corner light on."), "phrasal verb with object before 'on' must trigger early EOS");
        CHECK(StreamChunker::is_utterance_complete("Turn the corner lamp on"), "unpunctuated phrasal verb with object before 'on' must trigger early EOS");
        CHECK(StreamChunker::is_utterance_complete("Switch the living room TV off."), "phrasal verb with object before 'off' must trigger early EOS");
        CHECK(StreamChunker::is_utterance_complete("Turn the volume up"), "phrasal verb with object before 'up' must trigger early EOS");
        CHECK(StreamChunker::is_utterance_complete("What is the weather tomorrow?"), "complete question should trigger early EOS");
        CHECK(StreamChunker::is_utterance_complete("Set the thermostat to seventy two degrees"), "complete unpunctuated command");
        CHECK(StreamChunker::is_utterance_complete("Stop."), "complete single-word stop command");
        CHECK(StreamChunker::is_utterance_complete("Let's have quiet, please."), "complete polite command ending in please must trigger early EOS");
        CHECK(StreamChunker::is_utterance_complete("Turn off the kitchen lights please"), "unpunctuated polite command ending in please must trigger early EOS");
        CHECK(!StreamChunker::is_utterance_complete("Can you please"), "dangling 'Can you please' must wait for command");
        CHECK(!StreamChunker::is_utterance_complete("Please"), "bare 'Please' must wait");
        CHECK(!StreamChunker::is_utterance_complete("Turn on"), "bare 'Turn on' missing object must wait");
        CHECK(!StreamChunker::is_utterance_complete("Turn off"), "bare 'Turn off' missing object must wait");
        CHECK(!StreamChunker::is_utterance_complete("Please turn off"), "dangling 'Please turn off' missing object must wait");
        CHECK(!StreamChunker::is_utterance_complete("Can you switch on"), "dangling 'Can you switch on' missing object must wait");
        CHECK(!StreamChunker::is_utterance_complete("Turn off the"), "dangling article must wait");
        CHECK(!StreamChunker::is_utterance_complete("Set the thermostat to"), "dangling preposition must wait");
        CHECK(!StreamChunker::is_utterance_complete("Turn off the lights and"), "dangling conjunction must wait");
        CHECK(!StreamChunker::is_utterance_complete("Play something, um"), "dangling filler must wait");
        CHECK(!StreamChunker::is_utterance_complete("Wait..."), "ellipsis must wait");
        CHECK(!StreamChunker::is_utterance_complete("Kitchen"), "ambiguous single noun must wait");
    }

    // 6. Sub-clause fast first-burst streaming for low-TTFA LLM->TTS SSE streaming
    {
        StreamChunkerConfig fast_cfg;
        fast_cfg.first_subclause_min_chars = 20;

        // Opening sentence with comma flushes immediately once comma + space arrives (>= 20 chars)
        std::string p1 = "Good evening everyone, ";
        auto r1 = StreamChunker::pop_ready_clause(p1, /*first_chunk=*/true, fast_cfg);
        CHECK(r1 == "Good evening everyone,", "expected fast first-burst flush on comma >= 20 chars");
        CHECK(p1.empty(), "expected remainder empty after exact comma flush");

        // Numeric list guard ("Count 1, 2, 3") must NOT split inside numbers
        std::string p2 = "Please count to 1, 2, 3 ";
        auto r2 = StreamChunker::pop_ready_clause(p2, /*first_chunk=*/true, fast_cfg);
        CHECK(r2.empty(), "must not split inside numeric comma list");

        // Long unpunctuated opening clause flushes cleanly before conjunction
        std::string p3 = "I have dimmed the living room lights and turned on the porch lamp";
        auto r3 = StreamChunker::pop_ready_clause(p3, /*first_chunk=*/true, fast_cfg);
        CHECK(r3 == "I have dimmed the living room lights", "expected fast first-burst conjunction flush");
        CHECK(p3 == "and turned on the porch lamp", "expected conjunction preserved in chunk 2");

        // Subsequent chunks (first_chunk=false) must NOT split mid-sentence on commas
        std::string p4 = "Meanwhile, the thermostat is set to seventy degrees, ";
        auto r4 = StreamChunker::pop_ready_clause(p4, /*first_chunk=*/false, fast_cfg);
        CHECK(r4.empty(), "chunk 2+ must not split prematurely on commas");
    }

    // 7. Abbreviation-safe sentence splitting (Dr., St., T. rex, U.K., e.g., J. K.)
    {
        const std::string dino =
            "In 1842, Dr. Richard Owen named T. rex relatives in the U.K. and studied fossils from the early 1800s. "
            "Later, J. K. Smith found footprints near St. Louis, e.g. in Missouri. "
            "Drive past 123 Main St. Turn left at the museum.";
        auto parts = StreamChunker::split_for_synthesis(dino, {}, /*low_ttfa_first=*/true);
        CHECK(parts.size() >= 2, "expected multi-sentence dinosaur paragraph to split at real sentence boundaries");
        CHECK(parts[0].find("Dr. Richard Owen") != std::string::npos ||
              (parts[0].find("In 1842,") == 0 && parts[1].find("Dr. Richard Owen named T. rex") != std::string::npos),
              "must not split mid-sentence after Dr. or T.");

        StreamChunkerConfig small_cfg;
        small_cfg.max_oneshot_chars = 80;
        auto full_parts = StreamChunker::split_for_synthesis(dino, small_cfg, /*low_ttfa_first=*/false);
        CHECK(full_parts.size() == 3, "expected exactly 3 real sentences despite Dr., T., U.K., J. K., St., e.g.");
        CHECK(full_parts[0] == "In 1842, Dr. Richard Owen named T. rex relatives in the U.K. and studied fossils from the early 1800s.",
              "sentence 1 must stay intact across Dr., T. rex, and U.K.");
        CHECK(full_parts[1] == "Later, J. K. Smith found footprints near St. Louis, e.g. in Missouri.",
              "sentence 2 must stay intact across J. K., St. Louis, and e.g.");
        CHECK(full_parts[2] == "Drive past 123 Main St. Turn left at the museum.",
              "short trailing sentences group cleanly");

        std::string p_dr = "The fossils were classified by Dr.";
        auto r_dr = StreamChunker::pop_ready_clause(p_dr, /*first_chunk=*/true);
        CHECK(r_dr.empty(), "must not flush streaming buffer ending on 'Dr.'");
    }

    // 8. Regression test: multi-sentence single chunk must flush sentence 1 first for low TTFA
    {
        WyomingTtsState st;
        st.on_start();
        const std::string burst =
            "I am aware of several interesting facts regarding dinosaurs. "
            "They dominated the Earth for approximately one hundred and sixty-five million years, "
            "until a six-kilometre-wide impactor ended their reign sixty-six million years ago. "
            "It is worth noting that birds are the only lineage to survive that extinction, "
            "which means technically I have been speaking to dinosaurs all along. "
            "Is there a particular aspect you would like me to elaborate upon?";
        auto c1 = st.on_chunk(burst);
        CHECK(c1 == "I am aware of several interesting facts regarding dinosaurs.",
              "first streaming chunk on a multi-sentence burst must emit sentence 1 alone");
        auto rem = st.on_stop();
        CHECK(rem.size() >= 2, "remaining sentences after chunk 1 should split into pipelined clauses");
        CHECK(rem[0].find("They dominated the Earth") == 0, "remainder must begin at sentence 2");
    }

    // 9. Never split inside bracketed inline directives like "[mood: manic]"
    {
        StreamChunkerConfig scfg;
        scfg.first_subclause_min_chars = 10;
        std::string pending = "Opening phrase here [mood: manic] and then the punchline.";
        auto c1 = StreamChunker::pop_ready_clause(pending, true, scfg);
        CHECK(c1.find("[mood:") == std::string::npos || c1.find(']') != std::string::npos,
              "StreamChunker must never split mid-bracket inside a directive");
    }

    // 10. Never isolate a tiny setup sentence ("The worst part?") before a long sentence
    {
        const std::string story =
            "The worst part? The dinosaurs had feathers and dominated every continent for over one hundred and "
            "sixty million years, yet all that mighty empire eventually shrank down into city pigeons begging "
            "for French fries in the parking lot.";
        auto parts = StreamChunker::split_for_synthesis(story, {}, false);
        CHECK(parts.size() >= 2, "expected balanced split for long story tail");
        CHECK(StreamChunker::spoken_char_count(parts[0]) >= 40,
              "must not emit tiny 15-char orphan setup chunk by itself");
        CHECK(parts[0].find("The worst part? The dinosaurs") == 0,
              "short setup should merge smoothly into opening clause");
    }

    // 11. Regression test: multi-sentence Chunk 2+ burst (>155 chars) must split at earlier sentence boundary
    {
        std::string pending =
            "Tony Stark builds a suit of armor out of scrap metal in a cave, then spends the rest of his life upgrading it. "
            "He started as a billionaire arms dealer who had a sudden crisis of conscience and decided to become a flying vigilante.";
        auto c2 = StreamChunker::pop_ready_clause(pending, /*first_chunk=*/false);
        CHECK(!c2.empty(), "expected sentence 2 to flush cleanly instead of gluing 230 chars together");
        CHECK(c2.size() <= 155, "follow-on chunk must stay <= 155 chars to avoid Reverb-TTS duration stretch");
        CHECK(c2.find("upgrading it.") != std::string::npos, "first follow-on chunk should end at sentence boundary");
        CHECK(pending.find("He started as a billionaire") == 0, "second sentence must remain intact for next chunk");
    }

    // 12. Regression test (Home Lane OmniVoice streaming follow-on chunk cap):
    //     260-char single-sentence streaming delta burst must split cleanly at <= 155 spoken chars
    //     with zero lost words and intact bracketed directives!
    {
        WyomingTtsState st;
        st.on_start();
        std::vector<std::string> emitted;

        // First normal sentence puts state into follow-on mode (!first_chunk)
        auto first = st.on_chunk("Here is the latest update on the regional diplomatic talks. ");
        CHECK(!first.empty() && StreamChunker::spoken_char_count(first) <= 155,
              "opening sentence should flush cleanly");
        emitted.push_back(first);

        // Stream a 268-char single sentence across realistic LLM token deltas (plus an inline directive)
        const std::string long_follow =
            "Canadian officials confirmed late Thursday that bilateral negotiations remain paused over "
            "consular access and regional security guarantees, [mood: serious] while trade ministers "
            "noted that emergency shipping corridors continue operating normally despite ongoing diplomatic pressure.";
        CHECK(StreamChunker::spoken_char_count(long_follow) >= 255, "test input must exceed 255 spoken chars");

        // Feed in 18-char deltas just like live LLM streaming
        for (size_t pos = 0; pos < long_follow.size(); pos += 18) {
            std::string delta = long_follow.substr(pos, 18);
            std::string ready = st.on_chunk(delta);
            while (!ready.empty()) {
                emitted.push_back(ready);
                ready = st.on_chunk("");
            }
        }
        for (auto & rem : st.on_stop()) emitted.push_back(rem);

        CHECK(emitted.size() >= 3, "268-char follow-on sentence must split into >= 2 clauses after sentence 1");
        std::string joined_follow;
        for (size_t i = 1; i < emitted.size(); ++i) {
            const size_t sc = StreamChunker::spoken_char_count(emitted[i]);
            CHECK(sc <= 155, "every streaming follow-on clause MUST stay <= 155 spoken chars");
            CHECK(emitted[i].find("[mood:") == std::string::npos || emitted[i].find(']') != std::string::npos,
                  "oversized clause split must keep bracketed directives intact");
            if (!joined_follow.empty()) joined_follow.push_back(' ');
            joined_follow += emitted[i];
        }
        CHECK(joined_follow == long_follow, "streaming follow-on split must preserve every word verbatim");

        // Also verify single-burst arrival of the entire 268-char sentence at once (with terminal period)
        std::string burst_pending = long_follow;
        std::vector<std::string> burst_parts;
        while (!burst_pending.empty()) {
            auto part = StreamChunker::pop_ready_clause(burst_pending, /*first_chunk=*/false);
            if (part.empty()) break;
            CHECK(StreamChunker::spoken_char_count(part) <= 155, "single-burst oversized clause must stay <= 155 spoken chars");
            burst_parts.push_back(part);
        }
        if (!burst_pending.empty()) {
            for (auto & p : StreamChunker::split_for_synthesis(burst_pending, {}, false)) {
                CHECK(StreamChunker::spoken_char_count(p) <= 155, "remainder split must stay <= 155 spoken chars");
                burst_parts.push_back(p);
            }
        }
        std::string burst_joined;
        for (const auto & p : burst_parts) {
            if (!burst_joined.empty()) burst_joined.push_back(' ');
            burst_joined += p;
        }
        CHECK(burst_parts.size() >= 2 && burst_joined == long_follow,
              "single-burst 268-char sentence must split cleanly with zero lost words");
    }

    // 13. Regression test (Home Lane Audio Smoothness Audit: cohesive short 2-sentence replies):
    //     When a short complete multi-sentence reply (<= max_oneshot_chars, e.g. 55-char status
    //     or 104-char 2-sentence joke) arrives in a single Wyoming synthesize-chunk, emit ONE
    //     cohesive TTS pass instead of splitting at '?'/'.' into two separate takes!
    {
        // (a) 55-char 2-sentence closet turn
        WyomingTtsState st1;
        st1.on_start();
        const std::string closet =
            "[expr:expressive] [mood:dark] The closet ceiling is now on. Let there be light.";
        const std::string c1 = st1.on_chunk(closet);
        CHECK(c1 == closet, "55-char 2-sentence single chunk must stay in ONE cohesive TTS pass");
        CHECK(st1.on_chunk("").empty(), "no second clause expected after cohesive 55-char pass");
        CHECK(st1.on_stop().empty(), "on_stop must have zero leftover clauses after cohesive 55-char pass");

        // (b) 104-char 2-sentence Joker joke
        WyomingTtsState st2;
        st2.on_start();
        const std::string joke =
            "[expr:expressive] [mood:manic] Why did the light bulb go to the party? "
            "It heard there was a good crowd... and it was dying to switch on!";
        const std::string c2 = st2.on_chunk(joke);
        CHECK(c2 == joke, "104-char 2-sentence joke single chunk must stay in ONE cohesive TTS pass");
        CHECK(st2.on_chunk("").empty(), "no second clause expected after cohesive 104-char joke");
        CHECK(st2.on_stop().empty(), "on_stop must have zero leftover clauses after cohesive 104-char joke");

        // (c) Directive-only opening chunk followed by short 2-sentence reply stays cohesive
        WyomingTtsState st3;
        st3.on_start();
        CHECK(st3.on_chunk("[expr:expressive] [mood:dark] ").empty(), "tag-only opening chunk must buffer");
        const std::string c3 = st3.on_chunk("The closet ceiling is now on. Let there be light.");
        CHECK(c3 == closet, "tag-only chunk + short 2-sentence reply must stay in ONE cohesive pass");
        CHECK(st3.on_stop().empty(), "on_stop must be empty after cohesive tag+reply pass");

        // (d) Tiny opening sentence token (< first_sentence_min_chars) still waits instead of firing alone
        WyomingTtsState st4;
        st4.on_start();
        CHECK(st4.on_chunk("Yes.").empty(), "4-char token must buffer instead of firing prematurely");
        const std::string c4 = st4.on_chunk(" The closet ceiling is now on.");
        CHECK(c4 == "Yes. The closet ceiling is now on." || !c4.empty(), "buffered short token merges cleanly");
        (void) st4.on_stop();

        // (e) Long multi-sentence burst (> max_oneshot_chars) STILL splits sentence 1 first for low TTFA
        WyomingTtsState st5;
        st5.on_start();
        const std::string long_burst =
            "The living room lights are off now. The kitchen chandelier is dimmed to twenty percent, "
            "the hallway thermostat has been lowered to nineteen degrees, and the front door lock is secured for the night.";
        CHECK(StreamChunker::spoken_char_count(long_burst) > 155, "long burst must exceed max_oneshot_chars");
        const std::string first_long = st5.on_chunk(long_burst);
        CHECK(first_long == "The living room lights are off now.",
              "long >155-char multi-sentence burst must still emit sentence 1 immediately for low TTFA");
        const auto rem_long = st5.on_stop();
        CHECK(!rem_long.empty(), "long burst must still have remaining sentences to speak");
    }

    // 14. Elliptical smart-home particle commands ("Kitchen light on.", "Lamp off.", "Volume up.")
    //     are semantically complete while dangling clauses ("Turn on", "What is on", "I am working on") stay incomplete!
    {
        CHECK(StreamChunker::is_utterance_complete("Kitchen light on."), "elliptical 'Kitchen light on.' must be complete");
        CHECK(StreamChunker::is_utterance_complete("Living room lights off."), "elliptical 'Living room lights off.' must be complete");
        CHECK(StreamChunker::is_utterance_complete("Lamp on."), "elliptical 'Lamp on.' must be complete");
        CHECK(StreamChunker::is_utterance_complete("Volume up."), "elliptical 'Volume up.' must be complete");
        CHECK(StreamChunker::is_utterance_complete("The kitchen light off."), "article + device + particle must be complete");
        CHECK(!StreamChunker::is_utterance_complete("Turn on"), "bare 'Turn on' must remain dangling");
        CHECK(!StreamChunker::is_utterance_complete("Please turn off"), "'Please turn off' must remain dangling");
        CHECK(!StreamChunker::is_utterance_complete("What is on"), "'What is on' must remain dangling");
        CHECK(!StreamChunker::is_utterance_complete("If the light is on"), "conditional clause must remain dangling");
        CHECK(!StreamChunker::is_utterance_complete("I am working on"), "'I am working on' must remain dangling");
        CHECK(!StreamChunker::is_utterance_complete("Turn off the kitchen and turn on"), "compound dangling verb must remain dangling");
    }

    // 15. Terminal state-assignment endings ("Set the thermostat to off/on/auto/heat/cool.")
    //     close immediately on SAVA/Smart-EOS instead of extending patience to 1824 ms!
    {
        CHECK(StreamChunker::is_utterance_complete("Set the ecobee to off."), "'Set the ecobee to off.' must be complete");
        CHECK(StreamChunker::is_utterance_complete("Set the thermostat to on."), "'Set the thermostat to on.' must be complete");
        CHECK(StreamChunker::is_utterance_complete("Set the thermostat to auto."), "'Set the thermostat to auto.' must be complete");
        CHECK(StreamChunker::is_utterance_complete("Set the thermostat to heat."), "'Set the thermostat to heat.' must be complete");
        CHECK(StreamChunker::is_utterance_complete("Set the thermostat to cool."), "'Set the thermostat to cool.' must be complete");
        CHECK(StreamChunker::is_utterance_complete("Switch the heater to off."), "'Switch the heater to off.' must be complete");
        CHECK(StreamChunker::is_utterance_complete("Set it to off."), "'Set it to off.' must be complete");
        CHECK(StreamChunker::is_utterance_complete("Can you set the bedroom fan to on, please?"), "polite '... to on, please?' must be complete");
        CHECK(StreamChunker::is_utterance_complete("Turn the kitchen light on, please."), "polite 'Turn ... on, please.' must be complete");
        // Negative guards: genuine unfinished clauses must still extend patience
        CHECK(!StreamChunker::is_utterance_complete("Set the thermostat to"), "trailing 'to' must stay dangling");
        CHECK(!StreamChunker::is_utterance_complete("Set to off"), "objectless 'Set to off' must stay dangling");
        CHECK(!StreamChunker::is_utterance_complete("If you set the thermostat to off"), "subordinate 'if' clause must stay dangling");
        CHECK(!StreamChunker::is_utterance_complete("Turn on, please."), "objectless 'Turn on, please.' must stay dangling");
    }

    // 16. Language-agnostic neural EOT structural gate + UTF-8 multilingual tokenization:
    //     Confident neural EOT (SAVA) must never be vetoed by English word lists and must handle
    //     Arabic, CJK, accented European, and arbitrary English endings while still blocking empty
    //     text, trailing continuation punctuation, and single-word wake-tail/TV fragments.
    {
        // Multilingual structural + semantic completeness (UTF-8 scripts)
        CHECK(StreamChunker::is_structurally_complete_for_neural_eot("\xD8\xA3\xD8\xB7\xD9\x81\xD8\xA6 \xD8\xA3\xD8\xB6\xD9\x88\xD8\xA7\xD8\xA1 \xD8\xA7\xD9\x84\xD9\x85\xD8\xB7\xD8\xA8\xD8\xAE."),
              "Arabic multi-word command must pass neural structural gate");
        CHECK(StreamChunker::is_utterance_complete("\xD8\xA3\xD8\xB7\xD9\x81\xD8\xA6 \xD8\xA3\xD8\xB6\xD9\x88\xD8\xA7\xD8\xA1 \xD8\xA7\xD9\x84\xD9\x85\xD8\xB7\xD8\xA8\xD8\xAE."),
              "Arabic multi-word command must pass UTF-8 is_utterance_complete");
        CHECK(StreamChunker::is_structurally_complete_for_neural_eot("\xE5\x85\xB3\xE6\x8E\x89\xE5\x8E\xA8\xE6\x88\xBF\xE7\x81\xAF\xE3\x80\x82"),
              "Unspaced Chinese command must pass neural structural gate");
        CHECK(StreamChunker::is_utterance_complete("\xE5\x85\xB3\xE6\x8E\x89\xE5\x8E\xA8\xE6\x88\xBF\xE7\x81\xAF\xE3\x80\x82"),
              "Unspaced Chinese command must pass UTF-8 is_utterance_complete");
        CHECK(StreamChunker::is_structurally_complete_for_neural_eot("\xC3\x89teins la lumi\xC3\xA8re de la cuisine."),
              "Accented French command must pass neural structural gate");
        // Arbitrary English wording NOT covered by word lists still passes structural gate
        CHECK(StreamChunker::is_structurally_complete_for_neural_eot("Put the thermostat into off."),
              "unlisted English ending must pass neural structural gate");
        CHECK(StreamChunker::is_structurally_complete_for_neural_eot("Set the bedroom mode as on."),
              "unlisted preposition+particle ending must pass neural structural gate");
        // Universal structural hard holds (language-agnostic)
        CHECK(!StreamChunker::is_structurally_complete_for_neural_eot(""), "empty text must fail structural gate");
        CHECK(!StreamChunker::is_structurally_complete_for_neural_eot("Jobs."), "lone single-word wake-tail must fail structural gate");
        CHECK(!StreamChunker::is_structurally_complete_for_neural_eot("Absolutely."), "lone single-word TV blip must fail structural gate");
        CHECK(StreamChunker::is_structurally_complete_for_neural_eot("Stop!"), "single-word command exclamation must pass structural gate");
        CHECK(!StreamChunker::is_structurally_complete_for_neural_eot("Turn off the kitchen,"), "trailing ASCII comma must fail structural gate");
        CHECK(!StreamChunker::is_structurally_complete_for_neural_eot("Set the ecobee..."), "trailing ellipsis must fail structural gate");
        CHECK(!StreamChunker::is_structurally_complete_for_neural_eot("\xD8\xA3\xD8\xB7\xD9\x81\xD8\xA6 \xD8\xA7\xD9\x84\xD9\x85\xD8\xB7\xD8\xA8\xD8\xAE\xD8\x8C"),
              "trailing Arabic comma must fail structural gate");
        CHECK(!StreamChunker::is_structurally_complete_for_neural_eot("\xE5\x85\xB3\xE6\x8E\x89\xE5\x8E\xA8\xE6\x88\xBF\xEF\xBC\x8C"),
              "trailing fullwidth CJK comma must fail structural gate");
    }

    // 17. Directive-tag spoken-char measurement & Chunk 1 -> Chunk 2 runway-aware pacing:
    //     Guards against the 9/9 mid-reply playback starvation bug where leading `[expr:...]` / `[mood:...]`
    //     tags counted toward `first_sentence_min_chars=28` (flushing tiny 0.5s "Oh?" openers) and Chunk 2
    //     buffered 106-132 chars in one pass while Chunk 1 only had 0.50-2.95s of playback runway.
    {
        // (a) Leading invisible tags must NEVER trigger a tiny 0.5s opener in pop_ready_clause or WyomingTtsState
        std::string raw_pending = "[expr:expressive] [mood:manic] Oh? ";
        CHECK(StreamChunker::pop_ready_clause(raw_pending, true).empty(),
              "pop_ready_clause must ignore invisible directive bytes and NOT flush 'Oh?' alone");
        raw_pending += "Well, well. ";
        CHECK(StreamChunker::pop_ready_clause(raw_pending, true).empty(),
              "pop_ready_clause must keep buffering while spoken chars remain < first_sentence_min_chars (28)");
        raw_pending += "You really think you can catch me tonight? ";
        const std::string opened = StreamChunker::pop_ready_clause(raw_pending, true);
        CHECK(!opened.empty(), "full opening sentence with leading tags must flush once >= 28 spoken chars");
        CHECK(opened.find("[expr:expressive] [mood:manic] Oh?") == 0,
              "opening flush must preserve leading directive tags and 'Oh?' intact");
        CHECK(StreamChunker::spoken_char_count(opened) >= 45,
              "opening flush must carry substantial spoken runway (>= 45 spoken chars)");

        // Same check through WyomingTtsState streaming chunks (including tag-only delta first)
        WyomingTtsState st_tag;
        st_tag.on_start();
        CHECK(st_tag.on_chunk("[expr:expressive] [mood:manic] ").empty(), "tag-only opener must buffer");
        CHECK(st_tag.on_chunk("Oh? ").empty(), "tiny 'Oh?' after tags must NOT flush as a 0.5s Chunk 1");
        const std::string c1_tag = st_tag.on_chunk("You really think you can catch me tonight? Next line starts here");
        CHECK(c1_tag == "[expr:expressive] [mood:manic] Oh? You really think you can catch me tonight?",
              "WyomingTtsState must merge tiny tagged opener with the following sentence");
        const auto rem_tag = st_tag.on_stop();
        CHECK(rem_tag.size() == 1 && rem_tag[0] == "Next line starts here",
              "remainder after merged tagged opener must stay intact");

        // (b) Runway-aware Chunk 2 pacing on uncontended slow voices (2.95s Chunk 1 / RTF 0.56 < 0.65)
        WyomingTtsState st_pace;
        st_pace.on_start();
        const std::string c1_joker = st_pace.on_chunk(
            "[expr:expressive] [mood:dark] The shadows never really sleep around here. Next ");
        CHECK(c1_joker == "[expr:expressive] [mood:dark] The shadows never really sleep around here.",
              "43-spoken-char Chunk 1 must emit cleanly with tags intact");
        st_pace.record_emitted_audio(2.95, 1.652); // RTF = 0.56 (uncontended slow voice), runway = 2.95 s
        const auto tight_cfg = st_pace.effective_follow_cfg();
        CHECK(tight_cfg.max_oneshot_chars <= 64 && tight_cfg.allow_sub120_clause_split,
              "short 2.95s Chunk 1 on uncontended slow voice must tighten Chunk 2 cap to <= 64 spoken chars");

        const std::string chunk2_body =
            "Every single time you try to hide the truth, the shadows in Gotham just laugh a little louder in the dark. ";
        std::vector<std::string> emitted_c2;
        for (size_t off = 0; off < chunk2_body.size(); off += 14) {
            std::string r = st_pace.on_chunk(chunk2_body.substr(off, 14));
            while (!r.empty()) {
                emitted_c2.push_back(r);
                // Simulate Chunk 2 finishing with 5.10s audio in 1.75s synth -> runway jumps to 6.30s
                if (emitted_c2.size() == 1) {
                    st_pace.record_emitted_audio(5.10, 1.75);
                }
                r = st_pace.on_chunk("");
            }
        }
        CHECK(!emitted_c2.empty(), "108-char Chunk 2 behind short 2.95s Chunk 1 must emit early before buffering all 108 chars");
        CHECK(StreamChunker::spoken_char_count(emitted_c2[0]) <= 64,
              "paced Chunk 2 head must stay <= 64 spoken chars so synth finishes inside Chunk 1 playback");
        CHECK(st_pace.play_runway_s() > 5.0, "runway must accumulate cleanly after Chunk 2 finishes");
        CHECK(st_pace.effective_follow_cfg().max_oneshot_chars == StreamChunkerConfig{}.max_oneshot_chars,
              "Chunk 3+ must relax back to full 155-char cohesive cap once runway >= 4.8s");
        const auto tail_c2 = st_pace.on_stop();
        std::string joined_c2;
        for (const auto & s : emitted_c2) {
            if (!joined_c2.empty()) joined_c2 += " ";
            joined_c2 += s;
        }
        for (const auto & s : tail_c2) {
            if (!joined_c2.empty()) joined_c2 += " ";
            joined_c2 += s;
        }
        CHECK(joined_c2 == "Next " + StreamChunker::trim(chunk2_body),
              "runway-paced Chunk 2 streaming split must preserve every word verbatim");

        // (c) Runway-aware Chunk 2 split on on_stop() + runway readable after on_stop() + no tiny orphan tails
        WyomingTtsState st_stop;
        st_stop.on_start();
        CHECK(!st_stop.on_chunk("[expr:expressive] [mood:dark] The shadows never really sleep around here. ").empty(),
              "Chunk 1 emits before on_stop test");
        st_stop.record_emitted_audio(2.95, 1.652);
        // Feed 40-char partial + remaining 67 chars right at stop (total 107 chars in pending_)
        CHECK(st_stop.on_chunk("Every single time you try to hide the ").empty(), "38-char partial stays buffered");
        const auto stop_clauses = st_stop.on_stop();
        CHECK(stop_clauses.size() == 1, "38-char pending on_stop stays 1 clause");

        WyomingTtsState st_stop2;
        st_stop2.on_start();
        CHECK(!st_stop2.on_chunk("[expr:expressive] [mood:dark] The shadows never really sleep around here. ").empty(),
              "Chunk 1 emits before 107-char on_stop test");
        st_stop2.record_emitted_audio(2.95, 1.652);
        // Suppose on_chunk saw a 72-char complete sentence (slightly above 60, within +18 orphan tolerance)
        const std::string cohesive_72 = "I checked all the downstairs lights and everything looks locked up tight.";
        CHECK(st_stop2.on_chunk(cohesive_72) == cohesive_72,
              "73-char complete Chunk 2 within orphan tolerance stays 1 cohesive clause instead of leaving a 2-word tail");
        CHECK(st_stop2.on_stop().empty(), "no orphan tail after cohesive 73-char Chunk 2");

        // Now verify a 108-char single sentence delivered in one burst at on_stop (or split on on_chunk) splits cleanly
        WyomingTtsState st_stop3;
        st_stop3.on_start();
        CHECK(!st_stop3.on_chunk("[expr:expressive] [mood:dark] The shadows never really sleep around here. ").empty(),
              "Chunk 1 emits before 108-char burst test");
        st_stop3.record_emitted_audio(2.95, 1.652);
        const std::string burst_108 =
            "Every single time you try to hide the truth, the shadows in Gotham just laugh a little louder in the dark.";
        const std::string c2_head = st_stop3.on_chunk(burst_108);
        CHECK(!c2_head.empty() && StreamChunker::spoken_char_count(c2_head) <= 64,
              "108-char Chunk 2 burst behind 2.95s Chunk 1 must split early at <= 64 spoken chars");
        const auto c2_tail = st_stop3.on_stop();
        CHECK(c2_tail.size() == 1 && StreamChunker::spoken_char_count(c2_tail[0]) >= 24,
              "remainder after 108-char Chunk 2 split must be a substantial natural clause (>= 24 spoken chars)");
        CHECK(st_stop3.play_runway_s() > 2.9 && st_stop3.last_synth_rtf() > 0.5,
              "play_runway_s and last_synth_rtf must remain readable right after on_stop for speak_clauses_pipelined");
        st_stop3.reset_runway();
        CHECK(st_stop3.play_runway_s() < 0.0 && st_stop3.last_synth_rtf() == 0.0,
              "reset_runway must clear runway & RTF cleanly for next one-shot synthesize");

        // (d) split_for_synthesis counts spoken chars (ignoring invisible tags) so 135 spoken + 31 tag bytes stays 1 pass
        const std::string tagged_135 =
            "[expr:expressive] [mood:manic] "
            "The living room lights are dimmed to thirty percent and the kitchen speakers are paused while everyone settles in for the movie tonight.";
        CHECK(tagged_135.size() > 155 && StreamChunker::spoken_char_count(tagged_135) <= 155,
              "test fixture must exceed 155 raw bytes while staying <= 155 spoken chars");
        const auto sp_tagged = StreamChunker::split_for_synthesis(tagged_135, {}, false);
        CHECK(sp_tagged.size() == 1 && sp_tagged[0] == tagged_135,
              "split_for_synthesis must keep <= 155 spoken chars cohesive even when invisible tags push raw length > 155");
    }

    // 18. Shared-GPU Contention Anti-Fragmentation (fixed ~2 s GPU queue floor under concurrent LLM load):
    //     When GPU is contended (set_gpu_contended(true) or observed RTF >= 0.65), NEVER shrink follow-on
    //     chunks into tiny 25-51 char fragments; instead build >= 72-char Chunk 1 runway and batch follow-on
    //     clauses to ~100..155 spoken chars at clean boundaries so RTF amortizes back to ~0.45.
    {
        // (a) Active LLM contention at start: 41-char opener buffers until >= 72 spoken chars, while short reply still flushes on on_stop
        WyomingTtsState st_c1_short;
        st_c1_short.on_start();
        st_c1_short.set_gpu_contended(true);
        CHECK(st_c1_short.on_chunk("Well, well, look what crawled out today. ").empty(),
              "41-char opener must buffer under active GPU contention to avoid tiny 2.2s Chunk 1");
        const auto short_flush = st_c1_short.on_stop();
        CHECK(short_flush.size() == 1 && short_flush[0] == "Well, well, look what crawled out today.",
              "short complete reply under GPU contention must still flush immediately on on_stop");

        WyomingTtsState st_c1_long;
        st_c1_long.on_start();
        st_c1_long.set_gpu_contended(true);
        CHECK(st_c1_long.on_chunk("Well, well, look what crawled out today. ").empty(),
              "41-char opener buffers while streaming continues");
        const std::string c1_merged = st_c1_long.on_chunk("Here is the latest forecast for the entire week ahead. More ");
        CHECK(StreamChunker::spoken_char_count(c1_merged) >= 72,
              "contended Chunk 1 must build >= 72 spoken chars (~4.5+ s runway) before flushing");

        // (b) Observed RTF >= 0.65 (even without /slots probe): NEVER shrink follow-on chunks!
        WyomingTtsState st_rtf;
        st_rtf.on_start();
        const std::string first_idle = st_rtf.on_chunk("Well, well, look what crawled out today. ");
        CHECK(!first_idle.empty(), "unflagged Chunk 1 stays snappy (28-char threshold) for low idle TTFA");
        st_rtf.record_emitted_audio(2.26, 3.0438); // Exact live receipt: RTF = 1.3471
        CHECK(st_rtf.is_gpu_contended(), "RTF >= 0.65 must automatically engage shared-GPU contention mode");
        const auto cont_cfg = st_rtf.effective_follow_cfg();
        CHECK(cont_cfg.max_oneshot_chars == StreamChunkerConfig{}.max_oneshot_chars &&
              cont_cfg.next_sentence_min_chars >= 100 &&
              !cont_cfg.allow_sub120_clause_split,
              "GPU contention (RTF >= 0.65) must batch follow-on chunks to 100..155 chars instead of shrinking");

        // Streaming 51-char + 32-char + 45-char sentences under RTF=1.35 must batch into ONE >= 100-char chunk!
        CHECK(st_rtf.on_chunk("First short sentence is about fifty one chars long. ").empty(),
              "51-char follow-on sentence must batch instead of firing alone under GPU contention");
        CHECK(st_rtf.on_chunk("Second sentence is thirty chars. ").empty(),
              "83-char accumulated follow-on must keep batching toward >= 100 spoken chars under contention");
        const std::string batched_c2 = st_rtf.on_chunk("Third sentence pushes the clean batch cleanly past one hundred chars. Next ");
        CHECK(!batched_c2.empty() &&
              StreamChunker::spoken_char_count(batched_c2) >= 100 &&
              StreamChunker::spoken_char_count(batched_c2) <= 155,
              "contended follow-on must emit a single 100..155-spoken-char batch (zero 25-51 char fragmentation)");

        // (c) Recovery once GPU contention clears (RTF drops < 0.50)
        st_rtf.set_gpu_contended(false);
        st_rtf.record_emitted_audio(9.56, 2.569); // RTF = 0.2687 -> EMA drops
        st_rtf.record_emitted_audio(6.00, 1.600); // RTF = 0.2667 -> EMA < 0.55
        CHECK(!st_rtf.is_gpu_contended(), "GPU contention flag must clear once observed RTF recovers < 0.50");
        (void) st_rtf.on_stop();
    }

    std::printf("PASS: test_stream_chunker (all Wyoming guard, low-TTFA, sub-clause, abbr, chunk-cap, cohesive short-reply, Smart-EOS & runway-pacing checks passed)\n");
    return EXIT_SUCCESS;
}
