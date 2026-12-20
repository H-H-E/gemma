# What an English-only vocabulary could save

[Home](../README.md) · [All eight policies](../results/english.csv) · [Storage](storage.md)

The [follow-up study](compact.md) tests real generation with rebuilt tokenizers and a separate method that keeps every token. This page records the earlier storage-only experiment.

## 712 MB less, with a coverage problem

We physically packed **1,870,060,794 bytes**, a 27.57% saving against E2M and 38.51% against the original GGUF. The byte readback passed. Generation from this prototype was not verified. It is a storage result only.

A language is not an isolated set of IDs. English text uses borrowed words, abbreviations, proper names and code. Other languages also use Latin letters and symbols. These policies restrict the vocabulary. They do not remove a language from the model's internal knowledge.

| Rule | Kept IDs | Estimated GB | English texts intact / 1,000 | Non-Latin name texts intact / 20 | Code intact / 20 |
|---|---:|---:|---:|---:|---:|
| Latin letters plus individual characters | 186,231 | 2.116 | 1,000 | 6 | 20 |
| ASCII plus individual characters | 176,048 | 2.055 | 995 | 6 | 20 |
| English lexicon plus individual characters | 141,373 | **1.870 measured** | 905 | 6 | 14 |
| Frequency cap at 98,304 | 98,304 | 1.634 | 595 | 6 | 10 |
| Frequency cap at 65,536 | 65,536 | 1.465 | 283 | 5 | 4 |

Coverage was evaluated under the **original tokenizer**, counting the 23,389 content tokens in 1,000 English PUD texts. The lexical rule omitted 113 occurrences. The failures include familiar pieces such as BC, UK, III, BBC, HTTP, nullptr and setdefault. A different segmentation could handle some omissions, but would change token positions, context length and model outputs.

## Policy definitions

All options retain non-normal tokens, pieces containing digits, pieces without alphabetic characters, the recorded name-prior IDs and calibration IDs. The lexical set adds tokens observed in a word-frequency prior built from up to 240,000 English terms using a mixture of capitalization and leading spaces. The single-character condition applies after trimming whitespace.

* **latin** adds every piece with no alphabetic character outside the Latin script, plus all individual characters, to the lexicon.
* **ascii** adds all ASCII pieces and all individual characters to the lexicon.
* **lexical** adds all individual characters to the lexicon.
* **lean** adds only single ASCII characters to the lexicon.
* **ascii_base** keeps the shared protections and ASCII pieces.
* **topN** first retains all shared protections and individual characters, then fills the remaining IDs by decreasing English frequency with ties broken by ID.

## Physical layout

The lexical file uses a 64-byte E2EN0001 header followed by 262,144 single-byte drop counts, a 32,768-byte keep mask, the 72,624,704-byte E2M prefix, 680,885,392 bytes of retained per-layer blocks, the first dense frame, 122,146,272 bytes of retained raw tied embeddings and the remaining dense frames. The tied input and output embedding is counted once.

For each retained ID with k blocks removed in the structured model, charge 176 × (35 − k) bytes for per-layer storage and 864 for the tied embedding. The full E2M tied table occupied 214,412,347 encoded bytes. The prototype uses raw Q4_K for surviving tied rows, so the calculation charges their full retained payload and replaces the old encoded total. Keeping an original bitmap or restoring a runtime view can reduce practical memory gains.

## Recommendation

First test **latin**, which projects an additional 466.23 MB saving. It retains many non-English words. The independent audit found full coverage for all PUD sentences in English, French, German, Spanish, Italian and Portuguese. The safety problem is clearest for names. Preserve rare pieces in an optional side table or split them into available pieces, then run exact copying and task tests. Count that side table, extra tokens and cache memory in the deployment cost.
