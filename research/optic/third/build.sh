#!/bin/bash
source init.sh
for name in mcq diagnostic bench row_dump;do
  # Use exactly the locked scoring and decoding code, changing only the file reader.
  sed -e 's/#include "optic.hpp"/#include "adapter.hpp"/' -e 's/\bAdapter\b/CompactAdapter/g' "$name.cpp" >"work/third_$name.cpp"
  g++ -O3 -std=c++17 -Wno-deprecated-declarations -fopenmp -march=native "work/third_$name.cpp" -Ithird -I"$CP" -I"$CP/runtime" -I"$BASE/llama/include" -I"$BASE/llama/ggml/include" -L"$CP/work/reader" -L"$BASE/build/bin" -Wl,-rpath,"$CP/work/reader:$BASE/build/bin" -l:libllama.so.1 -lggml-base -lggml -o "work/third_$name"
done
