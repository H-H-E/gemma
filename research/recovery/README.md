# Fixed-width restoration and skill repair

[Research report](../../docs/recovery.md) · [Independent audit](AUDIT.md) · [Selection protocol](PROTOCOL.md) · [Specialist protocol](replication_protocol.md) · [Raw observations](results/)

This is a Linux CPU experiment on the text part of Gemma 4 E2B IT. It tests which per-layer input embeddings to store exactly, then asks whether narrow synthetic supervision can repair mistakes after compression. All 262,144 token IDs and the tied vocabulary matrix remain. These are experimental derivatives. The original [licenses and provenance](../compact/NOTICE.md) apply, including the [model license](../compact/runtime/LICENSE.model) and [llama.cpp license](../compact/runtime/LICENSE.llama). The new head adapters use only the supplied synthetic or dictionary-derived training data and local Gemma activations. See the [CMUdict license](specialist/LICENSE.cmudict). No base checkpoint or inference binary is included.

## Three ways to use the project

Run from the repository root on Linux. The workflow was tested with Python 3.12, GCC 14, CMake, Ninja, OpenMP, standard Linux utilities and a 4 KiB page size. Use a fresh checkout for reproduction. The direct E2C reader requires a patched CPU build of the pinned llama.cpp. The weight files do not load directly in an unmodified GGUF runner, MLX or Ollama.

### 1. Audit the recorded findings

~~~bash
cd research/recovery
bash verify.sh
~~~

This only needs Python's standard library and sha256sum. The checkers reconstruct tables from per-position likelihoods and hexadecimal generations. They check the split manifests, model byte totals, stored adapter metadata, and per-item wins and losses. The byte counts for English PUD are pinned for an offline audit. The corpus itself is obtained by the training scripts. The model was actually run to obtain the logs. Rechecking logs does not repeat inference.

### 2. Build one or two models and ask a question

~~~bash
cd research/recovery
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
bash bootstrap.sh lean bridge
source init.sh
printf '%s\n' 'Name the largest planet. One word only.' | python demo.py bridge
printf '%s\n' 'How many syllables are in butter? Give one lowercase number word.' | python demo.py guarded
~~~

Bootstrap downloads the pinned [3.041 GB mixed Q4_0 source](https://huggingface.co/unsloth/gemma-4-E2B-it-GGUF/tree/0314792d7f1f7e229411f620751375812bb9faf2), verifies its SHA-256, builds the reader and restores the chosen recipes and tiny adapters. Set the absolute BASE environment variable before the first command to use your existing pinned source at $BASE/Q4_0.gguf. Allow about 16 GB free disk for two model builds and 24 GB for the full sweep. Initial setup and downloads are separate from runtime memory.

The private experiment archive includes a 47,720,464-byte precomputed Q5_K cache at research/compact/work/pca.q5. Git excludes it. Bootstrap refits if missing. The exact basis can vary by BLAS implementation. A mismatch stops the byte-exact recipe build. Use the cache from the experiment archive to replicate the measured bytes, or run a separate refit and treat its results as new.

The demo accepts one request per line. Greedy decoding stops at the first end-of-generation marker or 16 tokens and reports whether it stopped. To ask longer questions of a non-adapted model, use the existing generate-compact CLI with an explicit token limit. The specialist runner is specific to the pinned model's 30-logit softcap.

| Recipe for bootstrap | Demo argument | Purpose |
|---|---|---|
| none | orig | Unpruned reference |
| lean | lean | 18,432 exact rows |
| lean | lean_lora | Same model plus trained rank-16 head residual |
| lean | syllables, guarded | Same model plus one of two rank-four specialists |
| script | script | Primary spelling-aware candidate |
| bridge | bridge, bridge_guarded | Same-codec follow-up with 21,984 exact rows, optionally with the regularized specialist |
| adaptive, freq, impact | same as recipe | Calibration and restoration controls |

Use space-separated recipe arguments in the shell. One specialist is active at a time. Their four possible corrections are applied to the first answer token of every prompt. The reader has no list of test questions. For the separately tested combination, substitute work/bridge.e2c and work/guarded.q4 in the following native command. It emits CSV plus the first-token hidden states for verification.

~~~bash
printf '%s\n' 'How many syllables are in butter? Give one lowercase number word.' |
  work/special work/bridge.e2c work/guarded.q4 work/probe
~~~

### 3. Refit everything

From research/recovery with dependencies installed, run the following in a clean copy. Use a disposable directory because this step writes fresh results. A single CPU run is slower than the offline audit.

~~~bash
bash reproduce.sh
~~~

The script starts by moving recorded results and recipes to work/recorded after setup, then rebuilds them. It requires the earlier compact project in the same tree. Training uses the recorded CPython counts and downloads the pinned public word and sentence corpora from the preceding study. The optional [transport archive test](codec/README.md) uses zstd. It is separate from the E2C measurements. See the recorded [same-format baseline](results/control.json) and [storage table](results/storage.csv).

For hardware or BLAS changes, compare the numerical outputs, hashes and counts in both trees. Recorded locks include measured timings, so independently generated locks will differ. The pinned audit checks publication integrity. It intentionally rejects changes to frozen material.

## File guide

| Evidence | Construction |
|---|---|
| [Impact scan](results/impact.csv), [layer probe](results/layers.csv) | shortlist.py, impact.cpp, layer_probe.py |
| [Row allocation](results/selection.csv), [verified recipes](recipes/) | build.py, refine.py and compact/independent_blocks.py |
| [Teacher fitting](results/lean_validation.csv), [specialist selection](results/specialist/validation.csv) | fit.py, special_fit.py |
| [Blind run 1](results/blind1/), [blind run 2](results/blind2/), [pooled](results/pooled/), [new run](results/blind3/) | score_model.cpp, summarize.py, followup.py |
| [Targeted tests](results/specialist/), [combined model](results/combined/) | special.cpp, special_summary.py, combine.py |
| [Runtime measurements](results/speed/) | speed.sh and speed.py |

The original Q5_K embedding row is 6,160 bytes. An approximated row uses one 176-byte Q5_K code, with a shared mean and basis. A full restoration costs 5,984 more bytes. No row is silently retrieved from the original at inference. See the [algorithms and controls](METHODS.md).

To repeat the optional archive study, run python layout.py from here with the initialized environment. Use work/source-meta.json as the tensor metadata for [the full codec comparison](codec/README.md). This helper excludes alignment padding from scalar tensor lengths. Its 601 tensor descriptors were verified against the source manifest.
