# E2EN storage experiment

[Measured sizes](../../results/storage.csv) · [Coverage results](../../docs/english.md)

This export removes selected per-layer input rows and their tied output embeddings. The prototype is a packed storage format. The interrupted generation trial cannot establish inference quality.

The scripts require a **trusted, built Gemma-E2B-Stack workspace**. It must include the original Q4_0.gguf, the mapped safe.e2m, select_rows.py, quant.so, meta.json, plans/safe.npz, eng.npz, namesignal.npz and cal_ids.bin. The package provides the prior frequency signals and the learned masks. The checked-in code has been reconstructed from the experiment. It checks the published byte count and digest on a new build.

~~~bash
export GEMMA_STACK=/absolute/path/to/stack
python -m pip install numpy==2.3.5 regex==2026.12.19
python policy.py
python pack.py /path/to/new-model.e2en
~~~

The output must be a fresh path on disk with at least 1.88 GB available. The original inputs are opened read-only. The packer rereads the original inputs and compares each emitted byte against the stored file. It separately requires the expected SHA-256.

## Layout

The 64-byte little-endian header is an eight-byte magic value followed by seven unsigned 64-bit integers.

| Field | Value |
|---|---:|
| Magic | E2EN0001 |
| Original IDs | 262,144 |
| Kept IDs | 141,373 |
| Unchanged E2M prefix | 72,624,704 |
| Selected PLE bytes | 680,885,392 |
| First frame bytes | 1,057 |
| Tied rows | 122,146,272 |
| Unchanged suffix | 994,108,393 |

The header is followed by 262,144 drop-count bytes and 32,768 little-bit-order bytes for the keep mask. Then come the five payloads in the order above, with no additional padding. The old tied frame region is replaced by a raw Q4_K row for each surviving ID, read from the original GGUF. Each kept ID retains 35 minus its recorded drop count of 176-byte Q5_K blocks. The E2M prefix still carries metadata for the original tokenizer.

An inference reader must map surviving IDs, define behavior for omitted inputs and exclude omitted outputs. Substituting a zero-filled row for an unavailable token without surfacing the mismatch invalidates a quality test.

## Coverage only

Use the previously built CPU runtime and the twelve PUD files obtained with the stack's data.py. After policy.py, run from this directory.

~~~bash
g++ -std=c++17 -O2 tokenize.cpp -I"$GEMMA_STACK/llama/include" -I"$GEMMA_STACK/llama/ggml/include" \
    -L"$GEMMA_STACK/build/bin" -lllama -lggml -lggml-base -o tokenize
LD_LIBRARY_PATH="$GEMMA_STACK/build/bin" python coverage.py
~~~

The coverage utility reads all PUD sentences without the BOS token, checks that adding BOS leaves other tokens intact, and verifies wordpiece and whole-text counts separately. The transcribed examples cover **77 of the original 80** prompts. Three diacritic cases were unavailable. The rerun labels that panel as a 17-item subset. The recorded 20-item measurements remain in [english.csv](../../results/english.csv). Do not compare that column as a byte-for-byte replication.
