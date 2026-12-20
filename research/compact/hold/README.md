# English holdout

The two input TSVs were frozen before scoring. Preserve their order, UTF-8 spelling and case. Each row is an independent input. Each category has twelve text passages and six chat prompts.

| Category | Texts | Chat |
|---|---|---|
| general | Local scenes, place names and everyday descriptions | Short factual and verbal tasks |
| code | Technical prose, identifiers and programming syntax | Python expression results |
| names | Six names with diacritics and six with non-Latin scripts in English sentences | Exact copying of six distinct names |
| math | Quantities, geometry and verbal reasoning | Integer answers |

All examples were written for this study. Names are fictional and any resemblance is incidental. Only the text column or the prompt column goes into the model. Gold answers are single words, names or integers. Keep any scorer whitespace or punctuation rules explicit. The prompts use no private user data.

For a quick check from this directory run

~~~bash
sha256sum -c SHA256SUMS
python3 validate.py
~~~

The standalone checker recomputes both hashes, validates row counts, fields, unique IDs, word lengths, copied names and numeric answers. With the original checkout present, it also tests literal overlap against earlier reports and result files. Literal disjointness cannot exclude related ideas, prior training exposure or contamination elsewhere.

The set is small and deliberately stresses rare spellings. Even perfect scores cannot establish quality preservation. When tokenizations differ, compare matched text using byte-normalized loss and token expansion. A token-level probability comparison requires the same token sequence and a common output alphabet. Each chat gold has at most eight Unicode code points. Token counts depend on the retention mask and tokenizer and were not checked in this dataset-only pass.
