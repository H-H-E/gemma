# Reconstructing the experiments

For the new English study, see [the runnable compact model experiments](compact/README.md). The reconstruction notes below apply to the earlier pilot only.

This directory is a source reconstruction of the latest pilot from the recorded experiment settings. The original machine disconnected before the working directory could be uploaded. The numerical results in [results](../results/) were obtained on the original implementation. These replacement sources are provided for review and reproduction and have not been compiled or run end to end. The size and recorded-reply checks need no model. The standalone source can be run against an original GGUF to generate a separate baseline.

## Inputs

* Python 3.11 or later, NumPy 2.3.5, a C++17 compiler, CMake, OpenMP and Linux x86-64.
* [Pinned llama.cpp](https://github.com/ggml-org/llama.cpp/tree/3e09b6332076c062356d4fd3201247cb2d2b8d7d). The code uses the `ffn_geglu` callback and checks the width of every block.
* Either the original text GGUF or an independently rebuilt Gemma-E2B-Stack directory. The original is for a **new baseline**. Reproducing the published results requires `safe.e2m` and the matching mapped reader from the full archive.
* The scripts retrieve the six PUD r2.16 test files from their upstream treebanks. Each chosen sentence split is verified against its recorded digest. The source text is left out of Git.

Run these commands from this directory in a fresh checkout.

~~~bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy==2.3.5
python prepare.py
~~~

### Original checkpoint replication

~~~bash
git clone https://github.com/ggml-org/llama.cpp.git llama
git -C llama checkout --detach 3e09b6332076c062356d4fd3201247cb2d2b8d7d
cmake -S llama -B build -DGGML_CUDA=OFF -DLLAMA_CURL=OFF -DBUILD_SHARED_LIBS=ON
cmake --build build --target llama -j 4
bash compile.sh
python run.py --gguf /absolute/path/to/Q4_0.gguf
~~~

### Mapped model replication

Use the separate archived E2B stack build in a sibling directory with its pinned runtime already rebuilt. Its `mapped_file.py` supplies the decoded header. The source import in this mode must be from a trusted local copy.

~~~bash
bash compile.sh /absolute/path/to/stack
python run.py --stack /absolute/path/to/stack
~~~

The driver records fit energies, IDs, the masks, all teacher-forced measurements and the 20 greedy prompt sets in a new output directory. The masked results compare to the exact same model without zeroing. Output from an original GGUF run is a different experiment.

[English packer](english/README.md) · [Analysis notes](../docs/neurons.md) · [Result checks](../tools/check_results.py)
