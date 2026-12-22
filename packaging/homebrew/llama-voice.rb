class LlamaVoice < Formula
  desc "Local-first pure C++20 + ggml unified voice AI engine (22 neural engines + 5 DSP stages)"
  homepage "https://arifilabs.com/llama-voice-cpp/"
  version "0.7.0"
  license :cannot_represent # LicenseRef-MITNC-1.0 (MIT + No Claude, see LICENSE)

  on_macos do
    on_arm do
      url "https://github.com/ArifiLabs/llama-voice.cpp/releases/download/v#{version}/llama-voice-v#{version}-macos-arm64-metal.tar.gz"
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
    bin.install "llama-voice-dictate" if File.exist?("llama-voice-dictate")
    Dir["libggml*.so*"].each { |lib| lib.install lib } if OS.linux?
  end

  def caveats
    <<~EOS
      Download the open-license MIT/Apache-2.0 smart-home or dictation pack (zero Python):
        llama-voice-cli --download dictation-pack --models-dir ~/llama-voice-models

      Launch the Web Voice Console & OpenAI/Wyoming server:
        llama-voice-server --profile dictation --models-dir ~/llama-voice-models --http-port 10208

      Or run instant local Push-to-Talk dictation:
        llama-voice-dictate --server http://127.0.0.1:10208 --copy
    EOS
  end

  test do
    assert_match "dictation-pack", shell_output("#{bin}/llama-voice-cli --list-models")
  end
end
