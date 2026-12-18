#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <mutex>
#include <span>
#include <string>
#include <thread>

namespace llama_voice::dsp {

struct HostLoopbackStats {
    bool        enabled      = false;
    bool        running      = false;
    bool        connected    = false;
    std::string spec;
    std::string backend;
    uint64_t    samples_read = 0;
    uint64_t    reconnects   = 0;
    std::string last_error;
};

// Lightweight background reader for live host speaker loopback/monitor PCM16 (16 kHz mono).
// Feeds PlaybackRefRing::push_live_reference_pcm16() so AcousticEchoCanceller cancels desktop,
// YouTube, music, and local TTS output out of the microphone before wake detection and STT.
//
// Supported specs:
//   "auto"               -> PipeWire/PulseAudio default monitor (`parec --device=@DEFAULT_MONITOR@`,
//                           falling back to `pw-record -P stream.capture.sink=true -`)
//   "pulse"              -> `parec --device=@DEFAULT_MONITOR@`
//   "pulse:<source>"     -> `parec --device=<source>` (e.g. `bluez_output.<mac>.monitor`)
//   "pw"                 -> `pw-record -P stream.capture.sink=true -`
//   "pw:<target>"        -> `pw-record -P stream.capture.sink=true --target=<target> -`
//   "file:<path>" /
//   "fifo:<path>" /
//   "pipe:<path>"        -> raw 16 kHz mono s16le PCM from a FIFO or file (cross-platform + testable)
//   "stdin"              -> raw 16 kHz mono s16le PCM from standard input
class HostLoopbackCapture {
public:
    using PcmCallback        = std::function<void(std::span<const int16_t>, uint32_t)>;
    using DisconnectCallback = std::function<void()>;

    HostLoopbackCapture() = default;
    ~HostLoopbackCapture();

    HostLoopbackCapture(const HostLoopbackCapture &) = delete;
    HostLoopbackCapture & operator=(const HostLoopbackCapture &) = delete;

    bool start(
        const std::string & spec,
        PcmCallback         on_pcm16,
        DisconnectCallback  on_disconnect = {},
        std::string *       err           = nullptr);

    void stop();

    bool              is_running() const noexcept { return running_.load(); }
    HostLoopbackStats stats() const;

    // Parse and validate a loopback specification into normalized (mode, target).
    // Returns false if the spec is empty or unrecognized.
    static bool parse_spec(const std::string & spec, std::string & mode, std::string & target);

private:
    void worker_loop(std::string mode, std::string target);

    std::atomic<bool>  stop_{false};
    std::atomic<bool>  running_{false};
    std::thread        thread_;
    PcmCallback        on_pcm16_;
    DisconnectCallback on_disconnect_;

    mutable std::mutex mu_;
    HostLoopbackStats  stats_;
};

} // namespace llama_voice::dsp
