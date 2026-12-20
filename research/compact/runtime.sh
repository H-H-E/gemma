#!/bin/bash
set -euo pipefail
: "${BASE:?set BASE to the directory containing llama and build}"
mkdir -p work/reader logs results
python reader.py
g++ -O3 -std=c++17 -fopenmp -march=native runtime/distribute.cpp -o work/distribute
for src in runtime/generate.cpp measure.cpp;do
  name=$(basename "$src" .cpp)
  g++ -std=c++17 -O3 -march=native -fopenmp -DE2C "$src" -Iruntime -I"$BASE/llama/include" -I"$BASE/llama/ggml/include" -Lwork/reader -L"$BASE/build/bin" -Wl,-rpath,'$ORIGIN/reader' -Wl,-rpath,"$BASE/build/bin" -l:libllama.so.1 -lggml-base -lggml -o "work/$name-compact"
done
