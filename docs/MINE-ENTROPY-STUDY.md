# MINE (`arXiv:2611.09424`, `dtANS-LLM`) Empirical Entropy Study on `llama-voice.cpp` GGUFs

Direct Shannon entropy and lossless block-compression measurements across our real production
voice GGUFs on SER7 (evaluated for `v0.6.0` / shared `ArifiLabs/llama.cpp` `ggml` kernel roadmap).

| GGUF Model | Dominant Quant | Raw Weights (MiB) | First-Order ANS Lower Bound (MiB) | zlib-6 Disk (MiB) | Lossless Savings | Bandwidth Speedup Ceiling |
|---|---|---:|---:|---:|---:|---:|
| `cohere-transcribe-2.0-nano-q4_k.gguf` | `Q4_K` | 272.3 | 256.7 | 258.4 | **-5.7%** | **1.06x** |
| `cohere-transcribe-2.0-nano-q5_0.gguf` | `Q5_0` | 314.0 | 308.5 | 310.3 | **-1.7%** | **1.02x** |
| `dpdfnet8-48khz-hr-q8_0.gguf` | `Q8_0` | 4.2 | 3.9 | 4.0 | **-6.2%** | **1.07x** |
| `srota-turn-q4_k.gguf` | `Q4_0` | 123.2 | 117.2 | 118.0 | **-4.9%** | **1.05x** |
| `srota-turn-q5_0.gguf` | `Q5_0` | 137.4 | 135.4 | 136.1 | **-1.4%** | **1.01x** |
| `lavasr-v2-q8_0.gguf` | `Q8_0` | 14.9 | 13.8 | 13.9 | **-7.8%** | **1.08x** |
| `lavasr-v2-f16.gguf` | `F16` | 27.1 | 24.7 | 24.8 | **-8.9%** | **1.10x** |

## Engineering Verdict (Adversarial, Grounded in Measured Numbers)

1. **Key empirical discovery (saves weeks of wasted kernel work):** Standard GGML per-block quantizers (`Q4_K`, `Q5_0`, `Q8_0`) normalize every 32-weight block to its local max, which already packs weights to **91.1% to 98.6% of Shannon entropy** (`-1.4%` to `-1.7%` on `Q5_0`, `-4.9%` to `-5.7%` on `Q4_K`, `-6.2%` to `-8.9%` on `Q8_0`/`F16`). That is why MINE's published `1.48x-2.52x` wins ONLY appear when paired with **entropy-regularized quantization (`EntQuant` at 2.1-3.4 eff. bpw)**, NOT on stock GGML block quants!
2. **Do NOT bolt `dtANS` onto stock `Q4_K` / `Q5_0` voice GGUFs:** A `1.01x-1.06x` theoretical bandwidth ceiling would be completely wiped out by GPU entropy-decode ALU overhead on RDNA 3/3.5 (`780M`/`890M`).
3. **Where MINE DOES win (handoff to `ArifiLabs/llama.cpp` on X1):** Pair a shared `ggml` `EntQuant` quantizer + fused `dtANS` dequant-GEMV kernel specifically for large memory-bound `F16`/`Q8_0` or `2-3 bit` LLM weights (`Qwen4-35B` / `Flint`), and optionally large `Reverb-TTS` / `Cohere 2B` checkpoints. Until `EntQuant` checkpoints exist, `IQ4_NL`/`Q4_K` weights + `IQ2_NL`/`IQ4_NL` KV compression deliver far bigger real-world RAM and speed wins immediately.
