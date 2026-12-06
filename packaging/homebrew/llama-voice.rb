class LlamaVoice < Formula
  desc "Local-first pure C++20 + ggml unified voice AI engine (TTS, STT, VAD, wake-word, speaker ID)"
  homepage "https://github.com/ArifiLabs/llama-voice.cpp"
  version "0.4.1"
  license "MIT"

  on_macos do
    on_arm do
      url "https://github.com/ArifiLabs/llama-voice.cpp/releases/download/v#{version}/llama-voice-v#{version}-macos-arm64-metal.tar.gz"
      # Updated automatically on each tagged release from SHA256SUMS.txt
      sha256 :no_check
    end
  end

  on_linux do
    on_intel do
      url "https://github.com/ArifiLabs/llama-voice.cpp/releases/download/v#{version}/llama-voice-v#{version}-linux-x64-vulkan.tar.gz"
      sha256 :no_check
    end
  end

  def install
    bin.install "llama-voice-cli", "llama-voice-server"
    Dir["libggml*.so*"].each { |lib| lib.install lib } if OS.linux?
  end

  def caveats
    <<~EOS
      Download the open-license MIT/Apache-2.0 starter voice pack (zero Python):
        llama-voice-cli --download starter-pack --models-dir ~/llama-voice-models

      Then launch the Web Voice Console & OpenAI/Wyoming server:
        llama-voice-server --kokoro ~/llama-voice-models/kokoro-82m-f16.gguf \
          --stt ~/llama-voice-models/whisper-tiny-q5_0.gguf \
          --vad ~/llama-voice-models/silero-vad-v5.gguf \
          --speaker-id ~/llama-voice-models/wespeaker-resnet34-f16.gguf \
          --http-port 10208
      Open http://127.0.0.1:10208/ in your browser!
    EOS
  end

  test do
    assert_match "starter-pack", shell_output("#{bin}/llama-voice-cli --list-models")
  end
end
