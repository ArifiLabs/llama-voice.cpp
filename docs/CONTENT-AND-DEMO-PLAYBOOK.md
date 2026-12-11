# Content, Demo, Video & Marketing Playbook (`llama-voice.cpp`)

The canonical company-wide living playbook lives at [`/home/ahmed/ArifiLabs/company/02-brand/content-and-demo-playbook.md`](file:///home/ahmed/ArifiLabs/company/02-brand/content-and-demo-playbook.md). Read it before generating any release audio, video, README update, Hugging Face card, social post, or website section.

## Quick Non-Negotiables for `llama-voice.cpp` Releases

1. **Pronunciation engine always ON:** Always pass `--pronunciations-file` when generating narrated video/demo audio. Use continuous IPA without literal English words inside slashes (for example, `"arifilabs.com": "/əɹˈiːfi lˈæbz dˈɑːt kˈɑːm/"`).
2. **Ear-check every WAV & eyeball every video keyframe:** Listen to every generated demo and narration WAV via `read_file`, and inspect extracted video keyframes before staging.
3. **Zero misrepresentation:** Never force unreliable model tags (for example, adult `[laughter]` on `OmniVoice`) into hero demos or headlines. Only showcase unmistakable, ear-verified wins (`whisper`, warm accents, elderly + genuine `[sigh]`, mid-sentence 48 kHz fan -> denoise -> LavaSR v2 switch, native 600+-lang Auto-Voice).
4. **Voice Design & language defaults:** Use `24` steps on `OmniVoice` zero-ref Voice Design (`male, elderly` without overloading `very low pitch`; `female, middle-aged, moderate pitch, american accent` for warm natural female without forced `[laughter]`). Prefer **Metropolitan France French** (`OmniVoice`, default ON) over Canadian French tint, native phonetic Auto-Voice for Bosnian/Croatian/Serbian, and natural clause pauses (`~0.88` speed + sentence breaks) on Arabic so it never sounds rushed.
5. **Plain human openings, zero acronym soup, zero em/en dashes, zero license hedging, zero personal voices in public media.**
6. **Consistent single narrator (`af_heart`), crisp transitions (`<= 4 s`), and word-for-word sync per cut:** Never swap narrator voices mid-video (no British butler `bm_george` mixed into `af_heart` cuts), never over-explain cards before demos play, and never copy a 3-clip 16:9 voiceover onto a 2-clip 9:16 vertical reel.
7. **Honest `fdinfo` memory + cross-channel sync:** Report CPU RSS + GPU VRAM + GPU GTT separately from optional external LLMs, credit every paper/upstream repo, and audit every surface (website, GitHub, HF, X, YouTube, TikTok, Instagram, LinkedIn) staged locally for approval before publishing.
