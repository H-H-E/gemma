#!/bin/bash
set -euo pipefail
pin=3e09b6332076c062356d4fd3201247cb2d2b8d7d
export BASE="${BASE:-$PWD/work/base}"
mkdir -p "$BASE" work logs results recipes
if [ ! -d "$BASE/llama" ]; then
  curl --retry 3 -fsSL "https://codeload.github.com/ggml-org/llama.cpp/tar.gz/$pin" -o "$BASE/llama-src.tgz"
  mkdir -p "$BASE/llama"
  tar xzf "$BASE/llama-src.tgz" -C "$BASE/llama" --strip-components=1
fi
cmake -S "$BASE/llama" -B "$BASE/build" -G Ninja -DGGML_NATIVE=ON -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build "$BASE/build" -j"${JOBS:-4}" --target llama
bash compile.sh
bash runtime.sh
