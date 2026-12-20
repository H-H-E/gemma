#!/usr/bin/env bash
set -euo pipefail
target="$(pwd)"
args=()
if [[ $# -eq 1 ]]; then
    deps="$(cd "$1" && pwd)"
    args+=(-DUSE_E2M -I"$deps" -L"$deps/mapped" -Wl,-rpath,"$deps/mapped" -l:libllama.so.1)
else
    deps="$target"
    args+=(-L"$target/build/bin" -lllama)
fi
g++ -O3 -std=c++17 -march=native -fopenmp probe.cpp \
    -I"$deps/llama/include" -I"$deps/llama/ggml/include" \
    "${args[@]}" -L"$deps/build/bin" -Wl,-rpath,"$deps/build/bin" -lggml-base -lggml -o probe
