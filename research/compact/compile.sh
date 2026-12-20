#!/bin/bash
set -euo pipefail
: "${BASE:?set BASE to the directory containing llama and build}"
mkdir -p work logs results
for x in tokenize measure freq;do
  if [[ -e "$x.cpp" ]];then
  g++ -march=native -O3 -std=c++17 "$x.cpp" -I"$BASE/llama/include" -I"$BASE/llama/ggml/include" -L"$BASE/build/bin" -Wl,-rpath,"$BASE/build/bin" -lllama -lggml-base -lggml -o "work/$x"
  fi
done
g++ -O3 -fopenmp -shared -fPIC quant.cpp -I"$BASE/llama/ggml/include" -L"$BASE/build/bin" -Wl,-rpath,"$BASE/build/bin" -lggml-base -o work/quant.so
