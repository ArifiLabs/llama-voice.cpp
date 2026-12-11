# Content, Demo, Video & Marketing Playbook (`llama-voice.cpp`)

The canonical company-wide living playbook lives at [`/home/ahmed/ArifiLabs/company/02-brand/content-and-demo-playbook.md`](file:///home/ahmed/ArifiLabs/company/02-brand/content-and-demo-playbook.md). Read it before generating any release audio, video, README update, Hugging Face card, social post, or website section.

## Quick Non-Negotiables for `llama-voice.cpp` Releases

1. **Pronunciation engine always ON:** Always pass `--pronunciations-file` when generating narrated video/demo audio. Use continuous IPA without literal English words inside slashes (for example, `"arifilabs.com": "/əɹˈiːfi lˈæbz dˈɑːt kˈɑːm/"`).
2. **Ear-check every WAV & eyeball every video keyframe:** Listen to every generated demo and narration WAV via `read_file`, and inspect extracted video keyframes before staging.
3. **Honest labeling & human character:** Never overclaim what a tag does, and avoid generic flat voices. Label what listeners actually hear (for example, `OmniVoice` `[laughter]` on `female, middle-aged, moderate pitch, american accent` adds a subtle characterful chuckle when labeled honestly as `subtle chuckle` rather than a big laugh).
4. **Voice Design & language defaults:** Use `24` steps on `OmniVoice` zero-ref Voice Design (`male, elderly` without overloading `very low pitch`; `female, middle-aged, moderate pitch, american accent` + subtle `[laughter]` chuckle for characterful warm female). Prefer **Metropolitan France French** (`OmniVoice`, default ON) over Canadian French tint, native phonetic Auto-Voice for Bosnian/Croatian/Serbian, and natural clause pauses (`~0.88` speed + sentence breaks) on Arabic so it never sounds rushed.
5. **Plain human openings, zero acronym soup, zero em/en dashes, zero license hedging, zero personal voices in public media.**
6. **Consistent single narrator (`af_heart`), crisp transitions (`<= 4 s`), and word-for-word sync per cut:** Never swap narrator voices mid-video (no British butler `bm_george` mixed into `af_heart` cuts), never over-explain cards before demos play, and never copy a 3-clip 16:9 voiceover onto a 2-clip 9:16 vertical reel.
7. **Honest `fdinfo` memory + cross-channel sync:** Report CPU RSS + GPU VRAM + GPU GTT separately from optional external LLMs, credit every paper/upstream repo, and audit every surface (website, GitHub, HF, X, YouTube, TikTok, Instagram, LinkedIn) staged locally for approval before publishing.
