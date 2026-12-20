# English compression for Gemma 4 E2B IT

[Results and interpretation](../../docs/compact.md) · [Experiment protocol](PROTOCOL.md) · [Prior work](PRIOR_ART.md) · [Source and licenses](NOTICE.md) · [Raw data](results/)

This study changes how much information Gemma stores for each input token. Its per-layer embedding (PLE) table takes up 1.615 GB of a 3.041 GB checkpoint. We kept the original vocabulary and output layer for the strongest candidates. We also built conventional vocabulary cuts to find out what we would lose.

## Inspect the results locally

From the repository root, use Python 3.12 on a fresh checkout. The offline check needs only NumPy. It rebuilds the score tables and compares them with the recorded files. The second check also retrieves the pinned English PUD corpus if it is missing.

~~~bash
cd research/compact
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy==2.3.5
python check.py
bash checks.sh
~~~

The checks inspect logged observations. Model runs require the checkpoint and the next steps. For reruns use a disposable copy, since score scripts regenerate derived CSVs.

## Build the measured package

The tested target is Linux x86-64 with 4 KiB memory pages, a little-endian CPU, GCC 14.2, OpenMP, Ninja, CMake, curl, tar, Bash and Python. Allow at least 12 GB of free disk for a single recipe, more for sweeps. The cloud host had 9.7 GiB of RAM. No GPU is required. All paths below are relative to this directory.

~~~bash
python -m pip install -r requirements.txt
export BASE="$PWD/work/base"
bash setup.sh
python download.py
bash pack.sh pu_12_0
bash distribute.sh pu_12_0
printf '%s\n' 'What is the capital of Canada? Reply with one word.' | bash run.sh work/pu_12_0.e2c 16
~~~

The download is the fixed [Unsloth checkpoint](https://huggingface.co/unsloth/gemma-4-E2B-it-GGUF/resolve/0314792d7f1f7e229411f620751375812bb9faf2/gemma-4-E2B-it-Q4_0.gguf). You may instead place it at `$BASE/Q4_0.gguf`. The scripts verify the 3,041,378,400-byte input against SHA-256 `31d3a3c630d4e71a7416498c42660dd3805066948acaec76a47e1ffac7010132`. Use the unmodified [llama.cpp revision](https://github.com/ggml-org/llama.cpp/tree/3e09b6332076c062356d4fd3201247cb2d2b8d7d) downloaded by setup. The patch builds a sibling library. Never use a different llama.cpp revision with the patch.

The private reproduction ZIP includes the fitted Q5_K cache at `work/pca.q5` to reproduce exact package bytes. The public repository omits model data. When the cache is absent the pack script fits it from the checkpoint. Floating-point reductions and randomized linear algebra can vary with BLAS or CPU. A file-hash mismatch halts the exact rebuild. Use a fresh full run to evaluate a refit on a different system. Check [the cache hash and fit statistics](results/pca.json).

Use the same commands with `pm_64_0` for the larger general model. The replay recipe is `reserved_plus`. It covers seven additional IDs obtained during a first pass over the same prompts. The custom GGUF and E2C reader runs in this project only. The plain `family` and `freq` cuts work with the stock pinned runtime. Use trusted, hash-checked data and binaries.

## Run a finite workload

~~~bash
bash pack.sh reserved
bash distribute.sh reserved
python -c 'import csv; print(next(csv.DictReader(open("bank/prompts.tsv"), delimiter="\t"))["prompt"])' | bash run.sh work/reserved.e2c 16
~~~

Use the wrapper and keep the original reserved filename. The wrapper loads the 32 KiB coverage mask from the recipe. Status 41 means that an input token needs a missing row. Status 42 means that continuing generation would need a missing row. Discard any partial answer and use the original model, or rebuild the bank with additional input coverage. Running a renamed model without the wrapper can bypass the coverage check. This is a prototype for fixed banks of material. The reserve mask in this repository only covers the tested workload and common pieces.

To build another bank in a disposable copy, put 48 passages and 24 prompts into the schemas under [bank](bank/), then run `BANK=1 python inputs.py` and `BANK=1 python reserve.py` after calibration. The fixed runner adds 40 PUD sentences. The bank construction script also builds the mixed comparison and needs the English prior, training counts and fitted cache. This builder intentionally reads input text. It does not read gold answers.

## Reproduce the sweeps

~~~bash
export BASE="$PWD/work/base"
bash reproduce.sh
~~~

Use a new checkout. The sweep moves the existing recipes and results into `work/recorded/`. Allow 25 GB of scratch space and tens of minutes on a shared CPU. The script uses the archived aggregate CPython counts. To reconstruct them independently, run `python calibrate.py` on CPython 3.12.16 after setup and compare `work/code.json` with [the published count vector](results/code.json). The word frequency prior can be rebuilt with `python english_prior.py` using wordfreq 3.1.1. Measured masks in [recipes](recipes/) suffice to rebuild the selected configurations without those corpora.

The screening set has 48 authored texts and 40 PUD passages, plus 24 chat questions. Each of two additional panels has the same dimensions. [The first independent check](results/confirm/pu_12_0.quality.json) is the test of the locked candidate. Additional rows in that folder are comparative diagnostics. Calibration, model selection, and the separate input-conditioned experiment have distinct information budgets.

## Reading the data

| File | Meaning |
|---|---|
| [Development](results/dev.csv) and [PUD coverage](results/pud.csv) | Token expansion and exact original ID sequences after remapping |
| [Selection record](results/locked.json) | Candidate list and frozen winner before confirmation |
| [Screen](results/summary.csv), [confirmation](results/confirm/summary.csv), [bank](results/bank/summary.csv) | Quality and process metrics. Byte counts are the underlying GGUF, even for a run from E2C |
| [Deployment records](results/transport/) | Physical E2C bytes and digests, verified by decoding and comparing every byte |
| [Decisions](results/confirm/answers.csv) and [loss by group](results/confirm/scores.csv) | Trimmed exact answer correctness, changed replies and UTF-8 bits per byte |
| [Exposure](results/confirm/exposure.csv) | Positions before and after the first nonexact input in a sequence |
| [Intervals](results/confirm/intervals.csv) | Stratified paired resampling of document loss ratios |
| [Independent audit](results/pu_12_0.audit.json) | Tensor, tokenizer, directory and reconstruction-code integrity |

Each model also has position-level loss, reply bytes, timing and peak RSS logs. Fields named delta and saved are fractions. Raw chat hex is the generated byte sequence. Mass is the mean original probability on removed output IDs at original prefixes, computed during the base run. The public logs retain the aggregate in mass.json. Full per-ID mass vectors can be regenerated with the evaluator. Timing from runs that shared CPU with other operations is unsuitable for inference comparisons. See the report for the matched observations.
