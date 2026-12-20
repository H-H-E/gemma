# English syllable-count recovery

This is a small synthetic skill diagnostic for Gemma 4 E2B. The inputs are short English instructions with no demonstrations. Responses should be the single lowercase word **one**, **two**, **three** or **four**. Show only the prompt to the model. The other fields support analysis and scoring.

| File | Items | Per class | Role |
|---|---:|---:|---|
| train.tsv | 64 | 16 | Fit a repair |
| val.tsv | 16 | 4 | Choose hyperparameters |
| test.tsv | 24 | 6 | Score new words and new phrasings after selection |
| test-controls.tsv | 12 | 3 | Check unrelated letter counting, subtraction and word counting with the same response format |

The vocabulary was hand-selected to avoid repeated roots, straightforward derivations and familiar dialect disagreements. No target is repeated or is a substring of another. Each split uses a separate template family. Each template occurs equally often with each gold class within a split. The earlier development failure was excluded. No other model evaluation files entered preparation, so incidental overlap with outside materials is possible. The English spelling and syllable counts may still be correlated. A good score alone cannot show phonological reasoning.

## Pronunciation evidence

The reference is the [Carnegie Mellon Pronouncing Dictionary](https://github.com/cmusphinx/cmudict), using the data bundled with [cmudict 1.1.3 on PyPI](https://pypi.org/project/cmudict/1.1.3/). The selected.dict file contains 116 original pronunciation lines covering 104 target words. Twelve words have multiple pronunciations. All listed variants of each selected word must agree on its syllable count. The original data license and attribution are preserved in LICENSE.cmudict. This repository includes the selected data, not the Python package or wheel.

For each pronunciation, count phoneme symbols ending in 0, 1 or 2. These mark unstressed, primary-stressed and secondary-stressed vowels respectively. Cross-check the result against the dictionary's vowel inventory. This operational definition is specific to the dictionary's North American English transcription. Other accents and connected speech may differ.

The 12 control labels are generated directly from ASCII word lengths, integer differences or whitespace word counts. Each family has one item per response class. All files use UTF-8 and literal tab delimiters. Category values are syllables or control. The deterministic shuffle seed is 241259.

## Reproduce

Run these commands from this directory with Python 3.12. No machine-learning dependencies are needed.

~~~bash
sha256sum -c SHA256SUMS
python build.py
~~~

For a separate check against the full upstream source, download the wheel without installing or importing it. The verifier checks the wheel and dictionary digests, data license, vowel inventory, complete set of selected variants, and every output TSV.

~~~bash
python -m pip download --only-binary=:all: --no-deps -d work cmudict==1.1.3
python build.py --wheel work/cmudict-1.1.3-py3-none-any.whl
~~~

Adding --write regenerates files. Use the test and control sets only after choosing the repair independently of these labels. Report changes item by item alongside exact-match totals. A 24-item test cannot establish broad transfer or protect unrelated model behavior.
