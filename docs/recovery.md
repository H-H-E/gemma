# Rare embeddings and targeted repair in Gemma 4 E2B IT

**20 December 2026 · Linux CPU · fixed mixed quantization**

[Reproduce this study](../research/recovery/README.md) · [Methods](../research/recovery/METHODS.md) · [Audit](../research/recovery/AUDIT.md) · [Raw evidence](../research/recovery/results/)

**Conclusion.** We can cut the runnable package in half at unchanged quantization. We have not established unchanged quality. Our best spelling-aware allocation kept every baseline success on 64 new prompts, with a small text loss penalty. The smaller same-format candidates had larger regressions. A 3,480-byte specialist trained on 64 labeled examples repaired some syllable-count errors and introduced others.

## What counts as half size?

We changed one large input lookup table, retaining the original tokenization, all output classes, and the other 600 tensors in the backbone. Every exact row costs 5,984 bytes more than its shared-basis approximation. Restored rows and the adapter headers count toward the budget. E2C is the directly runnable, losslessly packed Linux format. GGUF here means the unpacked weights, which need the modified reader after pruning.

| Model | Exact rows | Unpacked GB | Runnable GB | Saved vs raw download¹ | Saved E2C vs E2C |
|---|---:|---:|---:|---:|---:|
| Original | 262,144 | 3.041 | 2.867 | 5.74% | 0% |
| Previous | 31,389 | 1.664 | 1.490 | 51.02% | 48.04% |
| Spelling-aware | 36,512 | 1.695 | 1.520 | 50.02% | 46.97% |
| Lean | 18,432 | 1.587 | 1.412 | 53.57% | 50.74% |
| Bridge | 21,984 | 1.608 | 1.433 | 52.88% | 50.003% |
| Bridge + guarded head | 21,984 | 1.608 | 1.433 | 52.87% | 50.003% |

¹ This comparison includes 174,694,313 bytes of lossless packaging savings available to the original too. The raw structural reductions were 44.27% for the spelling-aware build, 47.83% for lean and 47.13% for bridge. The matched comparison is the stronger deployment test. [Exact byte ledger](../research/recovery/results/storage.csv) · [Original control](../research/recovery/results/control.json) · [Separate archive test](../research/recovery/codec/README.md)

## Experiment 1 · Identifying the rows worth keeping

We perturbed 6,144 previously approximated tokens individually after the beginning-of-sequence token. The top prediction changed for 2,463. At equal size we restored 5,123 rows by frequency or by distribution damage, with 835 different IDs in each arm. The damage-based choice covered 98.68% of the measured KL, versus 84.57% by frequency. That advantage did not translate into better exact answers. A stronger allocation used code and language traffic, orthography, synthetic examples and a clipped damage weight together. The isolated effect of each ingredient in this richer rule is unknown.

Two separately authored panels were withheld until the candidate list was frozen. They contain 64 questions, 96 authored texts, and 80 English PUD sentences from unused scoring offsets. PUD had appeared in a prior token coverage analysis. The first two tests gave 3,718 teacher-forced positions. Exact answers require whitespace-trimmed, case-sensitive matches and a stop within the 16-token loop. Bits per UTF-8 byte (BPB) measures how much probability the model assigns to the same target text. Lower is better.

![Same-codec savings and paired loss comparisons](recovery.svg)

| Candidate | Exact answers | Lost / gained | BPB change | Names | Worst group |
|---|---:|---:|---:|---:|---:|
| Reference | 46/64 | — | 0% | 0% | 0% |
| Previous | 46/64 | 1 / 1 | +1.38% | +3.44% | +3.44% |
| Frequency | 46/64 | 0 / 0 | +1.24% | +3.44% | +3.44% |
| Isolated damage | 45/64 | 1 / 0 | +1.20% | +3.10% | +3.10% |
| Adaptive | 46/64 | 0 / 0 | +0.93% | +2.38% | +2.38% |
| **Spelling-aware** | **46/64** | **0 / 0** | **+0.75%** | **+0.36%** | **+1.37%** |
| Lean | 46/64 | 0 / 0 | +1.40% | +2.80% | +2.80% |
| Lean + general rank 16 | 46/64 | 0 / 0 | +1.43% | +2.80% | +2.80% |

[Panel 1](../research/recovery/results/blind1/summary.csv) · [Panel 2](../research/recovery/results/blind2/summary.csv) · [Pooled results](../research/recovery/results/pooled/summary.csv) · [Per-group results](../research/recovery/results/pooled/details.csv)

The [development selection](../research/recovery/results/frozen.json) chose the spelling-aware model. Its +0.752% pooled BPB has a descriptive paired 95% interval of +0.20% to +1.39%. This met the pooled point thresholds, including the original download-based byte limit. Panel 1 missed both text thresholds at +1.24% overall and +2.36% on PUD. Panel 2 stayed inside at +0.21% overall. There were three changed replies and 292 changed top predictions overall. A score of 46/64 does not mean the models were interchangeable.

## Experiment 2 · A stricter same-format budget

We preserved all 18,432 lean rows and restored another 3,552, of which 2,762 were short non-ASCII fragments. This rule used the earlier aggregate findings. Only a new third panel evaluates this follow-up, so cross-panel score comparisons would be misleading.

| Third panel | Correct | Baseline successes lost | BPB change | Worst group |
|---|---:|---:|---:|---:|
| Original | 24/32 | — | — | — |
| Lean | 23/32 | 1 | +1.96% | +6.97% |
| Bridge | 23/32 | 1 | +1.60% | +5.26% |

On 88 texts the bridge model changed names BPB by +5.26%. Its 95% paired interval for the overall BPB change was +0.57% to +2.71%. It missed the finite quality screen. [Full third-panel results](../research/recovery/results/blind3/summary.csv) · [Breakdown](../research/recovery/results/blind3/details.csv)

## Experiment 3 · Can targeted synthetic supervision repair a lost skill?

First we fitted a rank-16 residual on 3,858 paired hidden states from 144 synthetic training documents and chats. It cost 27,664 bytes and reduced validation-state error by 5.81%. The corresponding 42.57% in-sample improvement did not carry over to better BPB. The average text result got slightly worse.

A development failure on the syllable count of *banana* suggested a narrower test. We excluded that word and used [verified pronunciations](../research/recovery/specialist/README.md) to train a rank-four correction for the first generated token. The four possible output shifts correspond to one, two, three and four. Every prompt gets the same intervention. This is a constrained output adapter with a fixed sparse factor. We did not train transformer-wide LoRA modules. The guarded alternative penalized drift on 72 unrelated synthetic prompt states.

| Fresh syllable tests | Original | Lean | Lean + specialist | Lean + guarded |
|---|---:|---:|---:|---:|
| First 24 words | 17 | 13 | 19 | 19 |
| Replication, 96 new words | 78 | 64 | 69 | 67 |
| One syllable, out of 24 | 23 | 15 | 24 | 20 |
| Two syllables, out of 24 | 23 | 18 | 16 | 17 |
| Three syllables, out of 24 | 20 | 18 | 7 | 8 |
| Four syllables, out of 24 | 12 | 13 | 22 | 22 |

The initial specialist fixed four of six pruning-induced losses. The larger replication used new words and four unfamiliar prompt templates. It repaired **9 of 17** pruning losses and added ten successes the original also missed. It broke **14** correct lean answers. The net gain of five is inconclusive (paired exact p = 0.487). The guarded alternative recovered six of the 17 and broke 12 lean successes (p = 0.701). Among the 78 originally correct answers, lean lost 17, the primary adapter lost 21 and the guarded adapter lost 22. Both heads overcounted 14 of 24 three-syllable words as four. The motivating example was fixed on the seen diagnostic, a misleading signal by itself.

Both variants left all 64 unrelated replies unchanged and scored 12/12 on the first controls. On 16 harder controls all models scored only 4/16, with three and two changed replies under the two specialists. [Paired results](../research/recovery/results/specialist/summary.csv) · [Confusion counts](../research/recovery/results/specialist/subgroups.csv)

### Combining restoration and targeted repair

The guarded head trained on lean was applied unchanged to bridge. The combined model used **1,433,250,479 bytes**, 91,564 below half the matching reference. This transfer is a secondary comparison on the same replication words. No specialist was fit on the bridge test.

| Paired transfer | Original | Bridge | Bridge + guarded | New losses vs bridge | Gains vs bridge |
|---|---:|---:|---:|---:|---:|
| Syllables | 78/96 | 65/96 | 68/96 | 13 | 16 |
| Hard controls | 4/16 | 5/16 | 5/16 | 0 | 0 |
| Third-panel chat | 24/32 | 23/32 | 23/32 | 0 | 0 |

The combined system recovered 6 of 16 syllable answers lost by bridge. It then broke 12 different answers that both the original and bridge had right. As a result it missed **22 of the original 78 successes**, up from 16. The net score improved because it also answered more items the original missed. The specialist affects the first assistant token only. We did not rerun a prose BPB test with this chat-only intervention. [Combined raw outputs](../research/recovery/results/combined/)

## Deployment measurements

On one shared Linux AMD EPYC 9V74 CPU we used six threads, one identical prompt, one warm-up and four measured 16-token replies per package. The rate covers the 15 decoding intervals after the first token. Times come from separate sequential runs. Peak process memory omits system-wide file cache and can vary with mapping residency.

| Package | Load, s | First token, ms | Decode, tokens/s | Peak process MiB |
|---|---:|---:|---:|---:|
| orig | 0.49 | 232.0 | 15.66 | 1508 |
| lean | 4.43 | 174.6 | 17.54 | 1558 |
| script | 3.62 | 191.1 | 15.73 | 1557 |
| bridge | 2.65 | 192.8 | 17.30 | 1557 |

[Timing logs](../research/recovery/results/speed/) · [Additional archive comparison](../research/recovery/codec/full.json)

Bridge showed a higher median decode rate on this short run, but the ranges overlapped and load time increased. Peak resident memory rose about 49 MiB. The lookup dominates stored bytes but only selected rows are read. The dense transformer and output matrix still run. No claim of a twofold speedup, reduced KV cache, energy savings or Mac performance follows from this storage result.

## Decision

Keep the spelling-aware allocation as the general experimental reference. Keep the narrower build for work that accepts measurable regressions. The next experiment should use held-out minimal contrasts between three- and four-syllable words with balanced endings, varying stress and several wordings per word. Train against the unmodified teacher on unrelated prompts, score exact recoveries and new failures separately, and reject a change that worsens any syllable-count group. Test a low-rank update earlier in the model to check whether the lost information reaches the output head at all.

The repository is useful for reproducible CPU research. Broader evaluations, a portable reader and measurements on the target devices would be needed for a consumer release. We found no evidence of a new mathematical theorem or a universally safe pruning rule.
