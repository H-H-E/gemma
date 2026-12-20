# Do targeted neurons control Chinese output?

[Home](../README.md) · [All conditions](../results/neurons.csv) · [Reply pairs](../results/chat.csv) · [Matched names](../results/context.csv)

## Result

The intervention strongly affected Chinese next-token prediction. Both targeted masks increased log loss on every one of the 12 held-out Chinese sentence prefixes. All five comparison languages exceeded the preselected KL limit under the larger mask. The masked model could still write Chinese.

| Mask | Chinese perplexity vs reference | Chinese top choice changed | Chinese forward KL |
|---|---:|---:|---:|
| Top 128 | 8.36× | 116 / 190 | 2.879 |
| Top 1,024 | 16.60× | 135 / 190 | 4.107 |
| Matched on layer and energy, 1,024 | 1.04× | 38 / 190 | 0.227 |
| Matched on layer alone, 1,024 | 1.05× | 18 / 190 | 0.069 |

The quantity being tested is differential sensitivity of next-token predictions to a group of neurons. Disabling 1,024 channels changed Chinese mean log loss relative to the five comparison languages by 2.983 nats more than the energy control, with a paired 95% bootstrap interval of 2.390 to 3.631. The difference against the random control was 2.700 nats, interval 2.142 to 3.256. [Contrasts](../results/contrasts.csv)

## What changed in other languages?

| Text | Perplexity change, top 128 | Perplexity change, top 1,024 | KL at 1,024 |
|---|---:|---:|---:|
| English | +0.19% | −0.20% | 0.0267 |
| Japanese | −4.83% | +9.46% | 0.2803 |
| Arabic | +26.95% | +22.38% | 0.1077 |
| French | +4.43% | +0.51% | 0.0287 |
| Korean | −1.89% | −5.46% | 0.0580 |
| English containing Han names | −6.69% | +21.13% | 0.3467 |

The screening rule allowed at most 1% perplexity increase, a 1 percentage point accuracy drop and mean forward KL of 0.02 nats per retained language. Under the smaller mask, English and Korean cleared the three point-estimate limits. The larger mask missed the KL limit even when a language's perplexity improved.

The 21.13% shift for the mixed name panel is uncertain. The 95% interval spans −2.65% to +50.71%. These prefixes score whole sentences. The direct copy check below measures a different behavior.

## Procedure

1. Take 16 parallel PUD sentence indices for fitting and 12 disjoint indices for scoring, in Chinese, Japanese, English, Arabic, French and Korean. Calibration used 96 texts and 2,184 non-BOS positions. An independent check confirmed all 28 aligned sentence IDs and distinct article prefixes.
2. Record post-GeGLU activations before the feed-forward down projection. See the [Gemma 4 graph](https://github.com/ggml-org/llama.cpp/blob/3e09b6332076c062356d4fd3201247cb2d2b8d7d/src/models/gemma4.cpp#L434-L439) and [callback](https://github.com/ggml-org/llama.cpp/blob/3e09b6332076c062356d4fd3201247cb2d2b8d7d/src/llama-graph.cpp#L2294-L2299). Widths are 6,144 for 15 layers and 12,288 for 20 layers.
3. For activation vector x at each position, define relative energy of channel j as width × x[j]² / sum(x²). Average positions within a document, then documents within each language and alternating half. Exclude the BOS position.
4. For each half take log((Chinese energy + 0.05) / (maximum other-language energy + 0.05)). Rank by the smaller of the two scores. Use nested masks of 128 and 1,024. The highest-ranked channel was layer 1, unit 2846, zero-based.
5. For an activity control, replace each selected channel with the nearest remaining channel in the same layer by log pooled energy. Exclude all 1,024 targets. The median energy mismatch was 0.0204%. Use a separate layer-matched random draw with seed 64123.
6. Set chosen coordinates to zero at every position, including BOS. Reset the key-value cache for each sequence and trial. Use the same E2M reference and supplied token histories for each trial. Exclude the first prediction after BOS. Evaluate up to 16 next-token targets per text.
7. Score the 72 PUD texts and 32 constructed script and name diagnostics, for 1,583 targets per arm. Perplexity change is exp(mean paired loss change) − 1. KL uses the reference softmax over all 262,144 output IDs. Resample whole aligned topics 10,000 times at seed 19126.

Natural PUD prefixes are short and unwrapped. Baseline perplexities can be high. This analysis focuses on paired changes within the same language. The raw Chinese baseline was about 1,884 on this particular short-prefix sample. Restricting to positions 9–16 gave a 20.07× ratio under the 1,024 mask, an exploratory check.

## Identical names in different frames

We used 王明, 林海, 李平, 田中, 小林, 山田, 山本 and 周文 in matched Chinese, Japanese and English frames. The token IDs inside each name were identical across the three frames. On all eight items, the first three layers' 40 selected channels had higher mean relative energy in the Chinese frame than in either other frame. The group means were 12.59, 0.31 and 4.11, respectively.

In a separate causal comparison on these sentences, removing the later 88 channels gave 5.28× the Chinese perplexity, versus 5.46× for all 128. Removing only the highest-ranked unit gave a 3.35% decrease. Activation magnitude alone did not predict that unit's individual causal role. The two subgroups differ in size. The intervention was active throughout each sequence.

## Generation

Greedy decoding used the Gemma single-turn template and a 12-token answer cap. All 100 replies finished. Exact-match checks strip edge whitespace, and allow trailing punctuation except in copying.

| Task | Reference | Top 128 | Top 1,024 | Energy control | Random control |
|---|---:|---:|---:|---:|---:|
| Chinese QA | 3/5 | 5/5 | 2/5 | 3/5 | 3/5 |
| Translation into Chinese | 5/5 | 4/5 | 4/5 | 5/5 | 5/5 |
| Exact name copy | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 |
| Arabic QA | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 |

The spelling requirement matters. The reference used Chinese number words on two prompts that requested digits, explaining its two exact-match failures. The larger mask answered Paris and pink in Korean. Both targeted masks used the Simplified spelling 猫 when asked for Traditional 貓. The model could still translate apple, water, thank you and school. These prompts were authored after the primary analysis.

## Checks and limits

A six-document empty-mask replay had identical logits. A later control rewrote unchanged activations and checked them bit for bit. Comparing the instrumented reference with the uninstrumented graph found zero differences in 26,738,688 float entries. An independent implementation checked the fitted means, masks, token alignment and primary statistics without rerunning inference. The interval estimates condition on the selected masks. One control seed and twelve PUD topics cannot establish generalization.

**Disk result.** Runtime masks save zero bytes. Each channel contributes 4,608 scalar slots across gate, up and down projections. The 1,024 mask represents 4,718,592 weights, about 2,673,120 gross bytes before coding. It contains zero complete original 32-column down-projection blocks. Physical removal would require a different layout and fresh tests.

## Tokenizer overlap

A separate vocabulary-only audit counted 350,931 original content positions in 12,000 PUD sentences. Of 262,144 IDs, 18,073 normal pieces consisted entirely of unified Han ideographs. The Chinese and Japanese samples shared 1,302 of those IDs. Han-only IDs occupied 8,313 of 28,477 Japanese positions, or 29.19%.

The 2,647 strict Han IDs seen only in Chinese across these samples account for 18,583,552 gross weight bytes in the intermediate GGUF, including the tied table once. A further 13,164 Han-only pieces were unseen in the entire sample. Lack of overlap in this corpus cannot establish exclusivity. This audit used no model inference. The masks in the intervention were chosen independently of its results.
