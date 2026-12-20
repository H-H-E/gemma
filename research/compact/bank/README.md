# Known tutoring workload

This synthetic bank contains 48 reading passages and 24 short-answer tasks. General English, names, code and mathematics each contribute 12 passages and six tasks. Examples and fictional classroom scenes were written before scoring. Full inputs and complete personal names were checked for literal overlap against the earlier holdout, confirmation set and English examples.

Use UTF-8 with tabs and a header. Keep the original spelling, spacing and case. Only the `text` field of `texts.tsv` and the `prompt` field of `prompts.tsv` are eligible for vocabulary preloading. Keep `gold.tsv` out of the build and generation steps. Join its answer key by ID after generation. The rows follow prompt order.

Limit generation to 16 tokens. For exact matching, strip only surrounding whitespace. A copying task naturally includes the expected spelling in its prompt. Other answers may require tokens absent from these inputs. Preloading makes this a test of a known workload. It cannot establish quality on unseen prompts.

Run `sha256sum -c SHA256SUMS` in this directory to verify the frozen files before the experiment.
