#!/usr/bin/env bash
# Build a portable, self-contained Linux x86-64-v3 Vulkan + CPU release tarball for llama-voice.cpp
# Bundles stripped llama-voice-server, llama-voice-cli, and libggml*.so with $ORIGIN RPATH (zero LD_LIBRARY_PATH needed).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VERSION="${1:-v0.5.0-rc}"
GGML_DIR="${LLAMA_VOICE_GGML_DIR:-${ROOT}/../llama.cpp/source/ggml}"
GGML_LIB_DIR="${LLAMA_VOICE_GGML_LIB_DIR:-}"
BUILD_DIR="${2:-/tmp/llama-voice-portable-build}"
OUT_DIR="${3:-${ROOT}/dist}"

echo "=== Building portable x86-64-v3 release (${VERSION}) ==="
echo "  GGML_DIR     : ${GGML_DIR}"
echo "  GGML_LIB_DIR : ${GGML_LIB_DIR:-<build from source>}"
echo "  BUILD_DIR    : ${BUILD_DIR}"
echo "  OUT_DIR      : ${OUT_DIR}"

CMAKE_ARGS=(
  -S "${ROOT}"
  -B "${BUILD_DIR}"
  -G Ninja
  -DCMAKE_BUILD_TYPE=Release
  -DLLAMA_VOICE_PORTABLE_RELEASE=ON
  -DLLAMA_VOICE_GGML_DIR="${GGML_DIR}"
  "-DCMAKE_INSTALL_RPATH=\$ORIGIN"
  -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON
)
if [[ -n "${GGML_LIB_DIR}" ]]; then
  CMAKE_ARGS+=(-DLLAMA_VOICE_GGML_LIB_DIR="${GGML_LIB_DIR}")
else
  CMAKE_ARGS+=(-DLLAMA_VOICE_GGML_BUILD_FROM_SOURCE=ON)
  if [[ -n "${VULKAN_INCLUDE_DIR:-}" && -f "${VULKAN_INCLUDE_DIR}/vulkan/vulkan.h" ]]; then
    CMAKE_ARGS+=(-DVulkan_INCLUDE_DIR="${VULKAN_INCLUDE_DIR}")
  elif [[ ! -f /usr/include/vulkan/vulkan.h && -f "${ROOT}/../../tools/llama.cpp/deps/Vulkan-Headers-1.4.354/include/vulkan/vulkan.h" ]]; then
    CMAKE_ARGS+=(-DVulkan_INCLUDE_DIR="${ROOT}/../../tools/llama.cpp/deps/Vulkan-Headers-1.4.354/include")
  fi
fi

cmake "${CMAKE_ARGS[@]}"
cmake --build "${BUILD_DIR}" -j"$(nproc)"
if [[ -n "${GGML_LIB_DIR}" ]]; then
  LD_LIBRARY_PATH="${GGML_LIB_DIR}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}" ctest --test-dir "${BUILD_DIR}" --output-on-failure -j"$(nproc)"
else
  ctest --test-dir "${BUILD_DIR}" --output-on-failure -j"$(nproc)"
fi

PKG_NAME="llama-voice-${VERSION}-linux-x64-vulkan"
STAGE="${BUILD_DIR}/${PKG_NAME}"
rm -rf "${STAGE}"
mkdir -p "${STAGE}" "${OUT_DIR}"

cp -L "${BUILD_DIR}/llama-voice-server"  "${STAGE}/llama-voice-server"
cp -L "${BUILD_DIR}/llama-voice-cli"     "${STAGE}/llama-voice-cli"
cp -L "${BUILD_DIR}/llama-voice-dictate" "${STAGE}/llama-voice-dictate"
strip --strip-unneeded "${STAGE}/llama-voice-server" "${STAGE}/llama-voice-cli" "${STAGE}/llama-voice-dictate"

# Copy shared ggml runtime libraries (preserving SONAME symlinks)
LIB_SRC="${GGML_LIB_DIR:-${BUILD_DIR}}"
find "${LIB_SRC}" -maxdepth 3 -not -path "${STAGE}/*" \( -name 'libggml*.so*' \) -exec cp -P {} "${STAGE}/" \;
test -e "${STAGE}/libggml.so" || { echo "ERROR: libggml.so missing from ${STAGE}"; exit 1; }
if command -v patchelf >/dev/null 2>&1; then
  patchelf --set-rpath '$ORIGIN' "${STAGE}/llama-voice-server" "${STAGE}/llama-voice-cli" "${STAGE}/llama-voice-dictate"
fi

cat > "${STAGE}/QUICKSTART.txt" <<'TXT'
ArifiLabs llama-voice.cpp (Portable Linux x86-64-v3 Vulkan + CPU Bundle)

1. Download MIT/Apache-2.0 GGUF starter or smart-home pack (SHA-256 verified, zero Python):
   ./llama-voice-cli --download smart-home-pack --models-dir models
   (CPU-only / 8 GB RAM machine: --download smart-home-cpu-pack)

2. Launch unified voice server + 5-Tab Web Voice Console:
   ./llama-voice-server --profile smart-home --models-dir models

3. Open http://127.0.0.1:10208/ in your browser.

Dedicated standalone GGUF repos: https://huggingface.co/ArifiLabs
Docs & drop-in recipes: https://github.com/ArifiLabs/llama-voice.cpp
TXT

TARBALL="${OUT_DIR}/${PKG_NAME}.tar.gz"
tar -C "${BUILD_DIR}" -czf "${TARBALL}" "${PKG_NAME}"
(cd "${OUT_DIR}" && sha256sum "$(basename "${TARBALL}")" > "$(basename "${TARBALL}").sha256")

echo "=== Release archive ready ==="
ls -lh "${TARBALL}" "${TARBALL}.sha256"
cat "${TARBALL}.sha256"
