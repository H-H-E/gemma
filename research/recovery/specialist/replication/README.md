# Syllable-count replication

This is a second, separately frozen English test. Do not use any of its prompts, words or labels to choose an adapter, rank, prompt format, checkpoint or decoding rule. Feed only the prompt field to the model. The files use UTF-8 with tab separators and the same five fields as the initial study.

| Data | Items | Design |
|---|---:|---|
| test.tsv | 96 | 24 words each for one through four syllables. Four new prompt templates with six examples in each class and template combination. |
| controls.tsv | 16 | Nine number-word responses and seven other short responses. The wording can trigger a syllable specialist, but each question tests something else. |

The four templates use a direct question, a pronunciation quiz, a request for a count and a clapping analogy. There are no in-context examples. The required reply is a single lowercase English number word. The controls cover character frequencies, sorting, word order, arithmetic, calendar reasoning and related operations. A response habit such as always producing a number should lose credit on several controls.

## Lexical checks

The 96 target words were manually selected from common English vocabulary without reading model outputs. Deliberate exclusions include obvious shared stems with the earlier set, proper names and disputed counts. The verifier rejects a duplicate or a literal substring relationship in either direction between a new word and another new word or any of the original 104 words. These checks cannot establish etymological independence or rule out incidental overlap with other materials. The reporting unit is the word, with a single prompt per word.

Reference pronunciations come from the [Carnegie Mellon Pronouncing Dictionary](https://github.com/cmusphinx/cmudict), specifically the dictionary file inside the [cmudict 1.1.3 wheel](https://pypi.org/project/cmudict/1.1.3/) used for the first study. The selected.dict extract preserves 114 original entries covering all 96 targets. Eighteen words have multiple entries. For each entry, count all vowel symbols carrying a stress marker of 0, 1 or 2, including unstressed vowels. The verifier checks that this equals the number of symbols in the vowel inventory and that every listed variant gives the same target count. The original data attribution and redistribution terms are in LICENSE.cmudict.

This is a North American dictionary convention. Connected speech, dialect and individual pronunciations can differ. Strong results would establish transfer to these written prompts, not a general ability to reason about phonology.

## Verification

Run the following from this directory with Python 3.12. The checks read the initial study's selected.dict solely to test lexical separation. A single seeded shuffle uses seed 615772.

~~~bash
sha256sum -c SHA256SUMS
python build.py
~~~

To verify that the extract includes all dictionary entries for all selected words, fetch the exact wheel without installing it and check the pinned wheel and dictionary hashes.

~~~bash
python -m pip download --only-binary=:all: --no-deps -d ../work cmudict==1.1.3
python build.py --wheel ../work/cmudict-1.1.3-py3-none-any.whl
~~~

The optional --write flag rebuilds files. Keep original model and repair predictions per item, including invalid replies. Report paired gains and losses on the 96 primary questions, template-level scores, and the 16 interference probes separately.
