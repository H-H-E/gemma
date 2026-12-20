# English vocabulary pruning in Gemma 4 E2B

## Published comparisons

The results below come from the authors. They use different checkpoints, storage formats and tests. We have not replicated them.

* [llm-vocab-trimmer](https://github.com/Nilanjan112233/llm-vocab-trimmer#how-it-works) reports shrinking a Q4_0 GGUF from 2.84 to 1.67 GB with 87,830 IDs. It uses English and code frequencies, case and spacing variants, and every intermediate piece needed to assemble a retained token. It remaps IDs and copies quantized rows directly. The [released model](https://huggingface.co/Nilmon/gemma-4-E2B-en50v-GGUF) is a close implementation baseline. Its calibration included benchmark prompts, so use fresh prompts to test generalization.
* [RNDRandoM’s E2B experiment](https://huggingface.co/RNDRandoM/gemma-4-e2b-pruning-exp) retained 103,351 IDs from English Wikipedia, special tokens, the base alphabet and intermediate pieces. Held-out bits per byte rose from 1.495 to 1.526. Encodable text can still become less probable after pruning. Suppress any extra padding rows during generation.
* [Singkul, The Vocabulary Tax](https://arxiv.org/abs/2611.19913) explains why deleting an intermediate byte-pair encoding merge can break a surviving token. The preprint uses counts of tokens seen once to estimate how much unseen text will split differently. That estimate addresses segmentation risk. Answer quality requires separate tests.

## What to test here

A second option keeps the original tokenizer and splits only missing final IDs into the shortest sequence of retained pieces reproducing their bytes. Protect control IDs and byte fallback. Check exact round trips including whitespace and combining marks. This preserves the original merge process but can lengthen context and change predictions.

For the [English packer](../english/pack.py), a retained ID costs `864 + 176 × (35 − k)` bytes before shared metadata, where `k` counts previously removed per-layer blocks. Compare frequency selection with estimated extra tokens avoided per stored byte at equal file size. Charge the tokenizer and maps to both builds.

Measure held-out bits per UTF-8 byte on identical text, extra tokens, copy accuracy for unseen names and code, and end-to-end latency. Track the original probability mass excluded from generation. Restricting the output vocabulary alone raises surviving probabilities at a fixed prefix. Improved likelihood on retained tokens can therefore mask losses.

Vocabulary pruning, merge closure and copying fixed-precision rows all have precedents. Any claimed improvement here needs a matched comparison.
