# OPTIC stress diagnostic

A fixed, independently authored English instruction set with multilingual names. The 32 prompts cover name copying (12), general reasoning (8), Python (6) and arithmetic (6). Each name task has a distractor. The separate 24 prose passages split evenly among language, software and factual topics. All passages and prompts were written for this diagnostic. Names occur in fictional contexts. There were no model outputs used to select examples.

Pass only the prompt column to a generator. Allow at most 16 generated tokens, stop on the model's turn terminator or EOS and score the resulting assistant content by Python string equality after stripping outer whitespace. Retain case, spacing within answers and Unicode code points. Use the separate text file exclusively for teacher forcing. These small sets are diagnostic. They cannot establish equivalence of overall English or multilingual capability.

Run from this directory with Python 3. The verifier computes reference answers from the operations, constraint orderings and selected name fields separately from the answer key. It checks whole prompts, passages and full target names against available recovery TSVs after Unicode NFKC normalization, case folding and whitespace collapse. The initial run covered 18 prior files. Individual common words and numeric answers can recur. Keep the verifier and answer key out of calibration.

```sh
sha256sum -c SHA256SUMS
python3 verify.py
# Optional, with compact's vocabulary-only tokenizer and the reference GGUF
python3 verify.py --tokenizer ../../compact/work/tokenize ../../../../stack/Q4_0.gguf
```

The reference tokenizer round-tripped every row without chat framing. Mean lengths were 23.75 tokens for prompts, 2.25 tokens for answers and 20.625 tokens for teacher-forced text. The longest answer occupied six tokens. No inference is required.
