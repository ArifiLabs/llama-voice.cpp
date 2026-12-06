#include "llama_voice/stft_blend.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <numbers>
#include <vector>

namespace llama_voice::dsp {

namespace {

constexpr float kPi    = std::numbers::pi_v<float>;
constexpr float kTwoPi = 2.0f * std::numbers::pi_v<float>;

// In-place radix-2 Cooley-Tukey FFT for power-of-two N (e.g., N = 512 or N = 128).
void fft_radix2(std::complex<float> * x, size_t n, bool inverse) {
    // Bit-reversal permutation
    for (size_t i = 1, j = 0; i < n; ++i) {
        size_t bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) std::swap(x[i], x[j]);
    }

    const float sign = inverse ? 1.0f : -1.0f;
    for (size_t len = 2; len <= n; len <<= 1) {
        const float ang = sign * kTwoPi / static_cast<float>(len);
        const std::complex<float> wlen(std::cos(ang), std::sin(ang));
        const size_t half = len >> 1;
        for (size_t i = 0; i < n; i += len) {
            std::complex<float> w(1.0f, 0.0f);
            for (size_t j = 0; j < half; ++j) {
                const std::complex<float> u = x[i + j];
                const std::complex<float> v = x[i + j + half] * w;
                x[i + j]        = u + v;
                x[i + j + half] = u - v;
                w *= wlen;
            }
        }
    }

    if (inverse) {
        const float inv_n = 1.0f / static_cast<float>(n);
        for (size_t i = 0; i < n; ++i) x[i] *= inv_n;
    }
}

// Fast exact factored DFT for N = 640 = 5 * 128 (Cooley-Tukey radix-5 x radix-128).
void fft_640(std::complex<float> * x, bool inverse) {
    constexpr size_t N1 = 5;
    constexpr size_t N2 = 128;
    constexpr size_t N  = N1 * N2;
    const float sign    = inverse ? 1.0f : -1.0f;

    // Step 1: 5 independent 128-point radix-2 FFTs on strided rows x[n1 + 5*n2]
    std::array<std::complex<float>, N> tmp;
    std::array<std::complex<float>, N2> buf128;
    for (size_t n1 = 0; n1 < N1; ++n1) {
        for (size_t n2 = 0; n2 < N2; ++n2) {
            buf128[n2] = x[n1 + N1 * n2];
        }
        fft_radix2(buf128.data(), N2, inverse);
        // Note: if inverse, undo 1/128 scaling here and divide by 640 at the end
        if (inverse) {
            for (size_t k2 = 0; k2 < N2; ++k2) buf128[k2] *= static_cast<float>(N2);
        }
        for (size_t k2 = 0; k2 < N2; ++k2) {
            const float ang = sign * kTwoPi * static_cast<float>(n1 * k2) / static_cast<float>(N);
            const std::complex<float> tw(std::cos(ang), std::sin(ang));
            tmp[n1 * N2 + k2] = buf128[k2] * tw;
        }
    }

    // Step 2: 128 independent 5-point DFTs across n1 = 0..4
    std::array<std::complex<float>, N1 * N1> w5;
    for (size_t k1 = 0; k1 < N1; ++k1) {
        for (size_t n1 = 0; n1 < N1; ++n1) {
            const float ang = sign * kTwoPi * static_cast<float>(k1 * n1) / static_cast<float>(N1);
            w5[k1 * N1 + n1] = std::complex<float>(std::cos(ang), std::sin(ang));
        }
    }

    const float scale = inverse ? (1.0f / static_cast<float>(N)) : 1.0f;
    for (size_t k2 = 0; k2 < N2; ++k2) {
        for (size_t k1 = 0; k1 < N1; ++k1) {
            std::complex<float> sum(0.0f, 0.0f);
            for (size_t n1 = 0; n1 < N1; ++n1) {
                sum += tmp[n1 * N2 + k2] * w5[k1 * N1 + n1];
            }
            x[k2 + N2 * k1] = sum * scale;
        }
    }
}

int16_t clamp_pcm16(float v) noexcept {
    if (!std::isfinite(v)) return 0;
    const float r = std::nearbyintf(std::clamp(v, -32768.0f, 32767.0f));
    return static_cast<int16_t>(r);
}

} // namespace

std::vector<int16_t> phase_preserving_stft_blend(
    std::span<const int16_t> original,
    std::span<const int16_t> cleaned,
    float                    strength) {
    if (original.empty() || strength <= 0.0f) {
        return std::vector<int16_t>(original.begin(), original.end());
    }
    if (strength >= 1.0f && cleaned.size() == original.size()) {
        return std::vector<int16_t>(cleaned.begin(), cleaned.end());
    }

    constexpr size_t kNfft = 512;
    constexpr size_t kHop  = 128;
    const size_t n         = original.size();

    if (cleaned.size() != n || n < kNfft) {
        std::vector<int16_t> out(n);
        for (size_t i = 0; i < n; ++i) {
            const float x0 = static_cast<float>(original[i]);
            const float x1 = (i < cleaned.size()) ? static_cast<float>(cleaned[i]) : x0;
            out[i]         = clamp_pcm16(x0 + strength * (x1 - x0));
        }
        return out;
    }

    // Match np.hanning(512) (symmetric Hann window: 0.5 - 0.5*cos(2*pi*i/(N-1)))
    std::array<float, kNfft> win{};
    std::array<float, kNfft> win2{};
    for (size_t i = 0; i < kNfft; ++i) {
        win[i]  = 0.5f - 0.5f * std::cos(kTwoPi * static_cast<float>(i) / static_cast<float>(kNfft - 1));
        win2[i] = win[i] * win[i];
    }

    const size_t pad      = kNfft;
    const size_t plen     = n + 2 * pad;
    const size_t n_frames = (plen - kNfft) / kHop + 1;

    std::vector<float> p0(plen, 0.0f);
    std::vector<float> p1(plen, 0.0f);
    for (size_t i = 0; i < n; ++i) {
        p0[pad + i] = static_cast<float>(original[i]);
        p1[pad + i] = static_cast<float>(cleaned[i]);
    }

    std::vector<float> out(plen, 0.0f);
    std::vector<float> wsum(plen, 0.0f);

    std::array<std::complex<float>, kNfft> f0{};
    std::array<std::complex<float>, kNfft> f1{};

    for (size_t fr = 0; fr < n_frames; ++fr) {
        const size_t s = fr * kHop;
        for (size_t i = 0; i < kNfft; ++i) {
            f0[i] = std::complex<float>(p0[s + i] * win[i], 0.0f);
            f1[i] = std::complex<float>(p1[s + i] * win[i], 0.0f);
        }
        fft_radix2(f0.data(), kNfft, false);
        fft_radix2(f1.data(), kNfft, false);

        // Apply real scalar spectral gain mask to both halves (preserving Hermitian symmetry & exact raw phase)
        for (size_t k = 0; k <= kNfft / 2; ++k) {
            const float m0    = std::abs(f0[k]);
            const float m1    = std::abs(f1[k]);
            const float gain  = std::clamp(m1 / (m0 + 1e-6f), 0.0f, 1.2f);
            const float scale = (1.0f - strength) + strength * gain;
            f0[k] *= scale;
            if (k > 0 && k < kNfft / 2) {
                f0[kNfft - k] = std::conj(f0[k]);
            }
        }

        fft_radix2(f0.data(), kNfft, true);
        for (size_t i = 0; i < kNfft; ++i) {
            out[s + i] += f0[i].real() * win[i];
            wsum[s + i] += win2[i];
        }
    }

    std::vector<int16_t> result(n);
    for (size_t i = 0; i < n; ++i) {
        const float denom = std::max(wsum[pad + i], 1e-6f);
        result[i]         = clamp_pcm16(out[pad + i] / denom);
    }
    return result;
}

RoomNoiseFilter::RoomNoiseFilter()
    : window_(kWinSamples),
      noise_(kFrameSamples + 1),
      frame_(kWinSamples, 0.0f),
      tail_(kFrameSamples, 0.0f) {
    // np.sqrt(np.hanning(641)[:-1]) -> periodic Hann square-root window
    float w2_sum = 0.0f;
    for (size_t i = 0; i < kWinSamples; ++i) {
        const float h = 0.5f - 0.5f * std::cos(kTwoPi * static_cast<float>(i) / static_cast<float>(kWinSamples));
        window_[i]    = std::sqrt(std::max(0.0f, h));
        w2_sum += h;
    }
    const float init_noise = kDefaultNoise * kDefaultNoise * w2_sum;
    std::fill(noise_.begin(), noise_.end(), init_noise);
}

void RoomNoiseFilter::reset() {
    float w2_sum = 0.0f;
    for (float w : window_) w2_sum += w * w;
    std::fill(noise_.begin(), noise_.end(), kDefaultNoise * kDefaultNoise * w2_sum);
    std::fill(frame_.begin(), frame_.end(), 0.0f);
    std::fill(tail_.begin(), tail_.end(), 0.0f);
    has_tail_ = false;
    pending_.clear();
}

std::vector<int16_t> RoomNoiseFilter::process(std::span<const int16_t> pcm) {
    pending_.insert(pending_.end(), pcm.begin(), pcm.end());
    std::vector<int16_t> output;

    std::array<std::complex<float>, kWinSamples> spec{};

    size_t consumed = 0;
    while (pending_.size() - consumed >= kFrameSamples) {
        // Shift left half <- right half, load new 320 samples into right half
        std::copy(frame_.begin() + kFrameSamples, frame_.end(), frame_.begin());
        for (size_t i = 0; i < kFrameSamples; ++i) {
            frame_[kFrameSamples + i] = static_cast<float>(pending_[consumed + i]);
        }
        consumed += kFrameSamples;

        double sum_sq = 0.0;
        for (size_t i = 0; i < kWinSamples; ++i) {
            sum_sq += static_cast<double>(frame_[i]) * static_cast<double>(frame_[i]);
            spec[i] = std::complex<float>(frame_[i] * window_[i], 0.0f);
        }
        const float rms = static_cast<float>(std::sqrt(sum_sq / static_cast<double>(kWinSamples)));

        fft_640(spec.data(), false);

        const bool update_noise = (rms < kDefaultNoise * 1.8f);
        for (size_t k = 0; k <= kFrameSamples; ++k) {
            const float power = spec[k].real() * spec[k].real() + spec[k].imag() * spec[k].imag();
            if (update_noise) {
                noise_[k] = std::max(256.0f, 0.95f * noise_[k] + 0.05f * power);
            }
            const float gain = std::sqrt(std::max(0.08f, 1.0f - 3.0f * noise_[k] / std::max(power, 1.0f)));
            spec[k] *= gain;
            if (k > 0 && k < kFrameSamples) {
                spec[kWinSamples - k] = std::conj(spec[k]);
            }
        }

        fft_640(spec.data(), true);

        if (has_tail_) {
            const size_t base = output.size();
            output.resize(base + kFrameSamples);
            for (size_t i = 0; i < kFrameSamples; ++i) {
                const float s      = tail_[i] + spec[i].real() * window_[i];
                output[base + i]   = clamp_pcm16(s);
            }
        }
        for (size_t i = 0; i < kFrameSamples; ++i) {
            tail_[i] = spec[kFrameSamples + i].real() * window_[kFrameSamples + i];
        }
        has_tail_ = true;
    }

    if (consumed > 0) {
        pending_.erase(pending_.begin(), pending_.begin() + static_cast<ptrdiff_t>(consumed));
    }
    return output;
}

} // namespace llama_voice::dsp
