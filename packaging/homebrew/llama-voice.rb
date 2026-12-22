class LlamaVoice < Formula
  desc "Local-first pure C++20 + ggml unified voice AI engine (25 neural models + 5 CPU audio filters)"
  homepage "https://arifilabs.com/llama-voice-cpp/"
  version "0.7.3"
  license :cannot_represent # LicenseRef-MITNC-1.0 (see LICENSE)

  on_macos do
    on_arm do
      url "https://github.com/ArifiLabs/llama-voice.cpp/releases/download/v#{version}/llama-voice-v#{version}-macos-arm64-metal.tar.gz"
      sha256 "47a8685765e9f9c7dae87125ed4b997263c79a2f571c7d51120d33cf29c3dce6"
    end
  end

  on_linux do
    on_intel do
      url "https://github.com/ArifiLabs/llama-voice.cpp/releases/download/v#{version}/llama-voice-v#{version}-linux-x64-vulkan.tar.gz"
      sha256 "0db0db276b7def88720c5c17da2493b8074a230ec5ba2f547945ffe9fe135d0c"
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
