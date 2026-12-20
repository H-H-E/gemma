# How far can we prune English Gemma without losing answers?

[Home](../README.md) · [Rebuild the models](../research/compact/README.md) · [Protocol](../research/compact/PROTOCOL.md) · [Raw observations](../research/compact/results/) · [Prior work](../research/compact/PRIOR_ART.md)

**Finding.** We ran a 1.490 GB Gemma 4 E2B IT text model on a cloud CPU. It saved 51.02% on disk and preserved all 262,144 token IDs. On independent confirmation it lost two correct answers and used 3.73% more bits to predict the same text. A 1.694 GB alternative recovered some quality but still lost answers. Neither qualifies as a drop-in replacement.

![Observed model sizes and workload restrictions](english-size.svg)

## What changed

The original 3,041,378,400-byte mixed Q4_0 file devotes 1,614,807,040 bytes to a lookup table called the per-layer embedding, or PLE. Each token has 35 blocks of 256 numbers in Q5_K. The model reads the row when that token enters the network. A separate, tied table supplies both the main input embedding and the output scores.

That distinction gives a useful constraint. Changing an unused PLE row cannot change a prediction until that token has entered the context. Deleting an output class can change the probabilities for every other token immediately. So we kept the complete tokenizer and output distribution, then reduced the extra data read on input. The exact statement concerns the lookup dependency. Once a modified row is consumed there is no bound here on its downstream effect.

The selected model uses three operations.

1. Keep 12,288 high-priority IDs including controls and fallback bytes. The rank combines WikiText-2 and English EWT training counts with case, spacing and spelling variants. Add every non-ASCII single character in the vocabulary after translating the space marker. The union contains 31,389 exact rows.
2. For the remaining 230,755 tokens, replace the 8,960 values by a 256-value code. Fit a common mean and rank-256 PCA basis on 8,192 sampled rows from the original weights. Refit the projection against the quantized basis. Store the mean, basis and token codes at the original Q5_K precision. At lookup reconstruct the full vector for each requested rare token. A token code costs 176 bytes, down from 6,160.
3. Use the existing lossless frame codec on the other tensors. The 1,664,220,832-byte custom GGUF becomes 1,489,526,519 bytes. A byte-for-byte decode check passed and the confirmation run used the smaller container directly.

The [independent reader](../research/compact/independent_blocks.py) verified every directory entry, prefix, code and basis byte against the source or fitted cache. It also verified all [600 non-PLE tensors, including every tied row](../research/compact/results/pu_12_0.audit.json). This checks layout and preservation. It does not separately refit PCA.

## What the ablations say

On the same screening data, changing only how the omitted rows were handled made a substantial difference.

| Treatment of the 230,755 omitted rows | Custom GGUF | Change in bits per byte | Exact answers |
|---|---:|---:|---:|
| Zero vector | 1.622 GB | +8.13% | 19/24 |
| Single learned mean | 1.621 GB | +1.75% | 24/24 |
| Separate rank-256 code per token | 1.664 GB | **+0.30%** | 24/24 |
| Original | 3.041 GB | Reference | 24/24 |

The mean alone recovered every lost short answer in this panel. The separate codes improved predictive loss for about 43 MB of extra storage. The mean and zero formats have slightly different directory sizes. Although the rank-256 fit explained only [7.79% of centered variance on 4,096 additional rows](../research/compact/results/pca.json), its benefit over the mean was measurable on the network. Weight error by itself was a poor guide to behavioral damage.

Keeping four early blocks for every omitted ID with 16,384 full rows produced +6.08% loss and 20/24 correct. Under that same full-row budget a single PCA block per omitted ID gave +0.41% and 24/24. That smaller file still failed the name criterion. See [the full screening table](../research/compact/results/summary.csv) and [loss by group](../research/compact/results/scores.csv).

![Selected matched sweeps for vocabulary cuts, deletion, low-rank recovery and character protection](english-screen.svg)

## Why ordinary vocabulary cuts fell short

We built four directly loadable GGUFs for stock llama.cpp. At 81,920 IDs, preserving intermediate byte-pair encoding pieces and giving spelling families a prior cut the excess token count on 1,000 English PUD sentences from 5.49% to 1.70%. It also reduced the screening loss increase from 12.22% to 5.48%. Both models scored 23/24. Every sentence round-tripped, but only 713 retained the original token sequence with the spelling-aware policy. On names the latter model used 22.30% more bits per byte.

[Tokenizer measurements](../research/compact/results/pud.csv) compare a shared safety set plus direct frequency, estimated merge traffic, and merge traffic with extra EWT and spelling weights. Those last two adjustments are bundled. We cannot attribute their gain individually. The original vocabulary restriction was a [1.870 GB storage prototype](english.md), without a completed inference run. The new 1.490 GB file saves another 380.5 MB against that historical size, using a different architecture for storage.

## The test that changed the conclusion

We screened 15 compressed configurations before [locking one](../research/compact/results/locked.json). Each panel included 48 authored texts and 40 PUD sentences plus 24 independent short-answer requests. We required at most 1% higher pooled bits per byte, at most 2% higher in every text group, and no previously correct answer lost. The locked model met these criteria on the screen. Its independent panel did not.

| Panel | Original exact answers | 31,389 exact rows | 65,536 exact rows |
|---|---:|---:|---:|
| Screening | 24/24 | 24/24 · +0.30% BPB | — |
| Confirmation | 18/24 | **16/24 · +3.73%** | 17/24 · +2.43% |
| Third bank, open models | 20/24 | 17/24 · +1.34% | 18/24 · +0.46% |

BPB means bits per UTF-8 byte over identical text. The two extra comparisons, the larger model on confirmation and the smaller one on the third bank, are post hoc. The larger model kept 65,536 complete rows using a mixture of text, lexical and Python counts, spelling heuristics and single characters. It was selected without looking at the third bank inputs. Both open models retained the entire vocabulary.

On confirmation the locked model answered *Saturn* to the question about Phobos and Deimos. The original answered *Mars*. Another previously correct one-word answer became an explanation. The locked model lost 7.48% on name prediction, 5.02% on general English, 2.02% on code, 1.16% on math and 3.21% on the 40 public sentences, measured by higher BPB. The larger model still had a 7.22% name increase. The questions and passages were newly authored for this project. Two complete names on confirmation occurred in different sentences in an older English pilot. No claim of universal name novelty is warranted.

The [independent scoring pass](../research/compact/results/confirm/pu_12_0.quality.json) found no changed logged losses or top tokens across 579 positions before the first altered input. After exposure, 293 of 1,320 positions changed their top prediction. The [95% document bootstrap interval](../research/compact/results/confirm/intervals.csv) on the pooled increase was +2.45% to +5.16%. The 10,000 replicates resample documents in pairs within each category. This describes sensitivity to these documents. It does not correct for selection, estimate the full English distribution, or replace longer benchmarks.

[Actual confirmation replies](../research/compact/results/confirm/answers.csv) · [Confirmation scores](../research/compact/results/confirm/scores.csv) · [Third bank](../research/compact/results/bank/summary.csv)

## What the hardware gained

The comparison below used a shared AMD EPYC 9V74 cloud CPU, six threads, a 512-token context and three warm runs at the same 26-token prompt. The throughput probe counted 31 decode steps after the first response. Reported speed and first-token latency are medians. The load measurement includes context setup. Peak process RSS is sensitive to page residency and shared memory accounting.

| Confirmation run | Original | 31,389 exact rows | 65,536 exact rows |
|---|---:|---:|---:|
| Executed file, decimal GB | 3.041 | 1.490 | 1.694 |
| Peak process RSS, MiB | 1,685 | 1,681 | 1,929 |
| Load and setup, seconds | 0.86 | 3.88 | 2.91 |
| Warm first token, ms | 189 | 177 | 176 |
| Decode tokens/s | 21.22 | 18.18 | 17.45 |

The main savings were on disk. Decoding the lossless frames costs startup time and creates a memory-backed view of dense tensors. The selected file barely changed peak RSS and decoded more slowly in this comparison. No speedup, energy reduction, KV-cache improvement or Apple or NVIDIA result is claimed. Some exploratory timings overlap other jobs. In particular the frequency control and the 32 Ki zero control should be used for quality comparisons only.

## Fixed workloads


**A useful special case is a known set of English passages or a fixed prompt bank.** If the intended inputs are available at packaging time, collect their token IDs and reserve those exact PLE rows. Add a limited set of common and spelling-variant tokens for continuation. Keep the output layer intact. Before each forward pass, require that every input token has an exact row. If a row is absent, reject that step. This check is possible because Gemma's extra table is addressed by input token, independent of the hidden state.

With the same arithmetic and history, all used weights are then unchanged. Induction over decoding steps gives identical mathematical logits until the first miss. This argument assumes deterministic computation and a matching tokenizer. Floating-point kernels can still introduce differences. The experiment checked logged target losses and top tokens on passages, and bytes plus termination on chat.

We built the first version using only 88 input texts and 24 user prompts, including isolated words, a timing prompt, control IDs and a reserve of 8,192 training-ranked IDs. Its [9,468-row package](../research/compact/results/bank/conditional.json) matched every logged target loss and top token on 1,839 positions. All 24 generated text strings matched, but seven required a missing row to complete generation. We counted those as failures. Both bytes and stopping behavior matched on 17/24. An unrelated unsupported prompt exited before generation.

For a separate **in-sample replay**, we added exactly the seven missing chat IDs, one per interrupted request. One pre-existing padding row became useful, so the physical increase was 36,960 bytes. With the 32,768-byte guard the file now takes **1,311,330,583 bytes**, down **56.88%**. [All 24 replies and stops matched on replay](../research/compact/results/bank/replay/results.json), including the four answers the original missed. The [position-level loss log](../research/compact/results/bank/replay/reserved_plus.loss.csv) matched byte for byte. The separate 32-step speed probe still encountered a missing ID. No throughput estimate is reported for this version.

This is a way to specialize a known workload, not evidence of general English equivalence. The prompt-aware builder cannot be compared as a blind competitor. For a completely static Q&A list, caching the answers would be cheaper. The promising use is repeated scoring of supplied text or variable combinations of already-covered words. Novel continuations can require a full checkpoint or a separate row store, and keeping that full checkpoint locally erases the storage benefit.

## Recommendation and next test

Keep the original for unrestricted use. For a finite scoring job, build an exact-row package and reject unsupported inputs. For a general English model, the best next test is to rank exceptions by the extra prediction loss they cause on separate calibration sequences. Compare that rank with frequency, spelling coverage and PCA reconstruction error under the same byte budget. Freeze the winner before running a larger external corpus and long answers. Measure a fallback store in the total byte and latency budgets.

PCA, regression, vocabulary pruning and entropy coding are established methods. The measured result here is the separation of token identity, extra input data and the checks needed to preserve behavior. We have no evidence that a new arithmetic geometry theorem supplied this improvement. See [related work and limits on novelty](../research/compact/PRIOR_ART.md).
