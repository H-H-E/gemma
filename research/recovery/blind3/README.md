# Frozen English evaluation panel

This directory holds a new third panel for a separate follow-up experiment after the first two panels. All three share the same author and design. No generated replies informed the new items. All passages and questions are new synthetic examples in English. The people and scenes are fictional. Any resemblance to real people is coincidental.

| Category | Texts | Questions | Focus |
|---|---:|---:|---|
| General | 12 | 8 | Everyday and less common vocabulary, reading, recall and simple inference |
| Code | 12 | 8 | Technical writing, syntax, exact expression results and programming concepts |
| Math | 12 | 8 | Quantitative prose, multi-step arithmetic, geometry and numerical reasoning |
| Names | 12 | 8 | Original scripts, combining marks, diacritics and exact spelling in English contexts |

These three panels contain 60 distinct complete names. Each includes six passages and four copying requests with diacritics in Latin script and an equal number in other scripts.

## Evaluation discipline

1. Freeze recipes and generation settings before opening a panel. Keep its prompts and passage text out of calibration, vocabulary construction, adapter training, routing decisions and example selection. If a panel informs a change, report subsequent performance on it as development evidence.
2. Read only the text and prompt columns for inference. Use the same formatting, deterministic decoding and token cap for all variants. Keep all rows including refusals, truncations and errors. Record generation outputs before accessing the answer file or the validator.
3. Match the answer file by ID in question order. Preserve Unicode, capitalization and punctuation. At scoring time trim only surrounding whitespace. Require the specified stop condition and score any unfinished answer as a miss. Name copying intentionally includes the target in the prompt.
4. Use bits per original UTF-8 byte for matched passage comparisons and report the four groups separately. Small panels can reveal regressions but do not establish equivalence or language coverage beyond these probes.

## Integrity

All TSV files use NFC text, literal tabs, one input per line and UTF-8. From this directory in a full checkout run the following commands after generation.

~~~bash
sha256sum -c SHA256SUMS
python -B validate.py
~~~

The validator checks all three panels, their frozen file hashes, schemas, order, balance and uniqueness. It checks complete input overlap after case and punctuation normalization against the earlier three compact evaluation sets and English examples, and checks complete names literally. It checks code and arithmetic answers using independently specified constants or calculations. This does not exclude shared concepts, word fragments or prior model exposure. The validator checks for complete input and name collisions with the synthetic training and development files. The third panel must be reported separately from the original two.
