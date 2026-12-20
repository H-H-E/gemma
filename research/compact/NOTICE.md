# Attribution and scope

This work is an independent compression study of Google DeepMind's Gemma 4 E2B IT, using [Unsloth's mixed Q4_0 text checkpoint](https://huggingface.co/unsloth/gemma-4-E2B-it-GGUF/tree/0314792d7f1f7e229411f620751375812bb9faf2). The learned PCA data, if supplied with a private reproduction bundle, and any locally built models are modified derivatives. They replace part of the original per-layer table with a directory, Q5_K codes, a Q5_K mean and a Q5_K basis. Other experiments restrict vocabulary or tie lookup rows. The source model license is in [runtime/LICENSE.model](runtime/LICENSE.model).

The CPU reader patches the [pinned llama.cpp source](https://github.com/ggml-org/llama.cpp/tree/3e09b6332076c062356d4fd3201247cb2d2b8d7d) locally. See [runtime/LICENSE.llama](runtime/LICENSE.llama). The frame codec, mapping helper and generation CLI come from this project's previous E2B Stack study.

The lexical comparison uses [wordfreq 3.1.1](https://github.com/rspeer/wordfreq), Robyn Speer, 2022, [DOI](https://doi.org/10.5281/zenodo.7199437). Code counts are aggregate token counts over named CPython 3.12.16 standard-library sources. Other calibration texts come from [UD English EWT](https://universaldependencies.org/treebanks/en_ewt/index.html) and [WikiText-2](https://huggingface.co/datasets/Salesforce/wikitext). Public evaluation text comes from [UD English PUD](https://universaldependencies.org/treebanks/en_pud/index.html). The scripts fetch the referenced data separately. Each dataset has its own terms. The authored tests are synthetic examples.

The time and memory observations cover one shared Linux CPU. No Apple, NVIDIA, energy, long-context, multilingual competence, multimodal or general quality claims follow.
