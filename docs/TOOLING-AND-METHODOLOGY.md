# Optimization, Profiling & Verification Methodology (`llama-voice.cpp`)

Adapted from ArifiLabs' AMD Vulkan (`llama.cpp`) optimization playbook for Linux Mesa RADV (`gfx1103` `wave64`) + cross-driver (`AMDVLK` / `RADV` / CPU SIMD) voice & audio workloads.

---

## 1. Core Built-In Profiling & Debugging Superpowers (Zero Install)

1. **Per-Op GPU Microsecond Profiling (`GGML_VK_PERF_LOGGER=1`):**
   - Run any benchmark with `GGML_VK_PERF_LOGGER=1`, parse lines matching `= <X> us`, and **sort descending by total µs** (never alphabetically).
   - Convert reported GFLOPS → effective DRAM bandwidth (`GB/s = GFLOPS / 2 * bytes_per_weight`) and compare against hardware memory ceiling (e.g. ~75–85 GB/s DDR5 iGPU). Any kernel far below ceiling is an occupancy, `wave64` lane-waste, barrier, or register-spill win — not a memory-bandwidth wall.
2. **Mesa RADV ACO Assembly & Register-Spill Inspection (`RADV_DEBUG=shaders`):**
   - Prints exact ACO-compiled RDNA ISA + VGPRs, SGPRs, LDS bytes, and scratch-spill bytes per shader.
   - Any hot shader showing `Scratch: > 0` or `>128 VGPRs` on `wave64` is a high-value optimization target.
3. **Graph Fusion, Validation & Hang Isolation:**
   - `GGML_VK_DISABLE_FUSION=1` — quantifies graph fusion wins and reveals unfused op chains (`CONV → SILU`, `NORM → MUL → ADD`, `GATE + UP + GLU`, `SNAKE`, etc.).
   - `VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation` — run on unit tests after every new shader or fusion to catch OOB reads, missing barriers, and sync hazards.
   - `RADV_DEBUG=nonggc,syncshaders` / `RADV_DEBUG=hang` — isolates barrier races and GPU resets.
4. **Runtime Kill-Switches & Dispatch Tracing (`GGML_ARIFI_*`):**
   - Every optimization ships behind an env kill-switch (`GGML_ARIFI_<FEAT>=0|1`) plus optional trace logging so we can prove *which* kernel ran and run same-binary **ABBA** benchmarks without rebuilding.
5. **Linux `sysfs` Live GPU Telemetry:**
   - Busy %: `/sys/class/drm/card*/device/gpu_busy_percent`
   - VRAM / GTT: `/sys/class/drm/card*/device/mem_info_vram_used`, `mem_info_gtt_used`
   - Clock & temp: `/sys/class/drm/card*/device/pp_dpm_sclk`, `/sys/class/drm/card*/device/hwmon/*/temp1_input`

---

## 2. Study, Controlled ABBA Proof & Cross-Driver Discipline

### A. Discovery Loop
1. **Model Tensor Census (`GGUFReader`):** Dump `(name, shape, quant_type)` before touching kernels; flag non-`wave64`-aligned `K` dims, small-M/large-K projections, and F32/BF16 hotspots.
2. **Sorted Hotspot Profile (`GGML_VK_PERF_LOGGER=1`):** Profile both **short-utterance** (streaming / TTFA) and **long-audio / long-context** workloads.
3. **Code Search Hygiene:** Use `git grep` or `rtk proxy rg` (never bare `rg`/`grep` routed through `rtk` wrappers that can truncate output).

### B. Controlled ABBA Proof (Zero Drift, Zero Regressions)
- Always run **A → B → B → A** on the **exact same compiled binary** by toggling the feature's env kill-switch.
- Keep ONLY verified wins where `B` cleanly beats `A` across repeated runs and passes all correctness gates; revert anything flat or regressed immediately.
- **Cross-Driver Gating Rule (`AMDVLK` vs Mesa `RADV wave64`):** Never assume a kernel heuristic that wins on one Vulkan driver wins on the other. Gate driver-divergent heuristics cleanly via `device->driver_id == vk::DriverId::eMesaRadv && device->subgroup_size >= 64` (with an explicit env override so either rig can test both arms).

---

## 3. Zero-Quality-Loss Verification Gates

1. **Op-Level Unit Tests:** `test-backend-ops` on `Vulkan0` vs CPU FP32 reference for every custom or touched op (`CONV_1D`, `CONV_TRANSPOSE_1D`, `STFT`, `SNAKE`, `FLASH_ATTN_EXT`, `MUL_MAT`, `MUL_MAT_ID`, `RMS_NORM`, etc.).
2. **Allocator / Graph-Reuse Gate:** `test-alloc` to catch memory-aliasing hazards from new op fusions.
3. **End-to-End Voice Parity Gates:**
   - **STT:** greedy (`temp=0`) transcript `TOKENS_EXACT` + `0.0` WER delta vs CPU FP32 reference on both short clips and long audio (5–30 min).
   - **TTS / Vocoder:** codec token `TOKENS_EXACT` + waveform max-abs-error / SNR (dB) / MCD vs CPU FP32 baseline, plus **RTF (Real-Time Factor)**, **TTFA (Time-To-First-Audio ms)**, and **peak RSS/VRAM footprint**.
4. **Run Hygiene & Receipts:**
   - Hold a `GPU-BUSY-<tag>.marker` lock in `try/finally` around GPU benchmarks/tests so parallel sessions never collide on the iGPU.
   - Check free RAM via `/proc/meminfo` before heavy runs.
   - Record every accepted commit SHA, exact command, ABBA numbers, footprint delta, and parity verdict in `docs/receipts/YYYY-MM-DD-*.md`.
   - Always commit with explicit pathspecs (`git commit -- <paths>`) — never blind `git add -A`.

---

## 4. Planned Starter Harness (`scripts/`)

1. `scripts/gpu_lock.py` — context manager for `GPU-BUSY-*.marker` + `sysfs` clock/temp/VRAM snapshot.
2. `scripts/profile_vk.py` — runs any model with `GGML_VK_PERF_LOGGER=1`, sorts top-20 ops descending by µs, and computes effective GB/s.
3. `scripts/abba_bench.py` — generic `A → B → B → A` env-switch harness printing per-run values, mean, std, and `%` delta.
4. `scripts/inspect_gguf.py` — `GGUFReader` shape + quant census flagging non-`wave64`-aligned `K` dims and F32/BF16 hotspots.
5. `scripts/voice_sweep.py` — end-to-end STT/TTS sweep (RTF, TTFA ms, RSS/VRAM footprint, `TOKENS_EXACT`, SNR/WER vs CPU FP32, short + long audio) emitting JSON receipts.
