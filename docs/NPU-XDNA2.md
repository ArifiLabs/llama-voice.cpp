# AMD XDNA 2 NPU Sidecar (`50-55 TOPS`) for Ryzen AI Mini-PCs (X1 / HX 370 / HX 470 / Strix Halo)

`llama-voice.cpp` keeps portable `ggml-vulkan` + AVX2/AVX-512 CPU as its #1 priority with **zero hard dependency** on vendor NPU SDKs. On Ryzen AI 300/400/Max+ mini-PCs equipped with an AMD XDNA 2 NPU (such as the Minisforum AI X1 Pro-470 with Radeon 890M + 50-55 TOPS XDNA 2), you can enable the opt-in dynamic NPU sidecar so VAD, wake-word, STT encoders, and speaker embeddings run on the NPU at ~5W while leaving the Radeon 890M iGPU 100% dedicated to your LLM (`ArifiLabs/llama.cpp`).

## How Dynamic Detection Works (Zero Bloat on Non-NPU Rigs)

At runtime, `NpuSidecarBackend::probe()` inspects the host without requiring compile-time linking:

- **Windows 11 (Ryzen AI Software):** Dynamically loads `onnxruntime.dll` (or `$LLAMA_VOICE_ORT_LIB`) via `LoadLibraryA` and resolves `OrtSessionOptionsAppendExecutionProvider_VitisAI`.
- **Linux (Kernel 6.14+ `amdxdna`):** Checks `/dev/accel/accel0` + `/sys/module/amdxdna` and dynamically loads `libonnxruntime.so` or `libxrt_coreutil.so.2` via `dlopen`.
- **Systems without an active XDNA runtime (e.g. Linux `amdxdna` without XRT/Ryzen AI runtime, as verified on SER7 Linux 7.4 where `/dev/accel/accel0` reports `hardware_present: true`, or non-NPU machines):** Cleanly reports `ready: false` on `/health` and routes voice stages to isolated Zen 4/5 AVX-512 CPU cores (`--stt-cpu --tts-cpu --speaker-id-cpu --cpu-affinity 4-7`), maintaining `0%` contention with `Vulkan0`.

## Enabling on Windows 11 (X1 Pro-470)

1. Install AMD Ryzen AI Software (`VitisAIExecutionProvider` + `onnxruntime.dll`).
2. Start `llama-voice-server` with `--npu-sidecar` (and keep `llama-server` locked to `Vulkan0` 890M):

```powershell
set LLAMA_VOICE_ORT_LIB=C:\Program Files\RyzenAI\onnxruntime\onnxruntime.dll
llama-voice-server.exe `
  --npu-sidecar `
  --stt-cpu --tts-cpu --speaker-id-cpu `
  --llm-url http://127.0.0.1:8080/v1 `
  --wake-prewarm-url http://127.0.0.1:8080
```

3. Verify live status via `GET /health` under the `"npu"` object (`ready`, `platform`, `device`, `estimated_tops`, `fallback`).

## Enabling on Linux (Kernel 6.14+ `amdxdna`)

```bash
ls -l /dev/accel/accel0
./llama-voice-server \
  --npu-sidecar \
  --stt-cpu --tts-cpu --speaker-id-cpu \
  --cpu-affinity 4-7 \
  --llm-url http://127.0.0.1:8080/v1
```
