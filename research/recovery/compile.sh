#!/bin/bash
source init.sh
for program in impact score_model special; do
 [ -f "$program.cpp" ] || continue
 g++ -O3 -std=c++17 -Wno-deprecated-declarations -fopenmp -march=native "$program.cpp" -I"$CP" -I"$CP/runtime" -I"$BASE/llama/include" -I"$BASE/llama/ggml/include" -L"$CP/work/reader" -L"$BASE/build/bin" -Wl,-rpath,"$CP/work/reader:$BASE/build/bin" -l:libllama.so.1 -lggml-base -lggml -o "work/$program"
done
