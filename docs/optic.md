# Does protecting individual token rows improve OPTIC on Gemma 4 E2B?

**20 December 2026 · CPU experiment · Text only · Fixed numerical weight types**

[Reproduce](../research/optic/README.md) · [Method](../research/optic/METHOD.md) · [OPTIC audit](../research/optic/PRIOR.md) · [First decision](../research/optic/PROTOCOL.md) · [Replication](../research/optic/CONFIRM.md) · [12B analysis](../research/optic/TWELVE.md)

## Finding

We built an executable model that occupies **1,433,341,983 bytes**, 60 bytes under half of the equally packed original. Its capped retention reached **94.74%** on 320 questions and its raw accuracy fell from 63.13% to 60.63%. The two local OPTIC fits retained **96.18% and 97.09%** in smaller packages. A first-panel lead for the hybrid reversed on new questions.

The new approach did preserve more of the original model's correct answers. It also corrected fewer of the original's errors. Those are different outcomes for anyone trying to preserve the behavior of an existing model. The evidence does not establish a new state of the art.

![Model size, accuracy on two panels, pooled retention and paired uncertainty intervals](optic.svg)

## What was tested

The [OPTIC paper](https://arxiv.org/abs/2610.31309) exploits Gemma 4's per-layer input embeddings. The [authors' implementation](https://github.com/VILA-Lab/optic/tree/fab6a13d120ec7d9691c79f0c69fabc00e55c46d) includes E2B fit recipes and artifact hashes. I found released weights for E4B. The pinned E2B files in the manifests point to the authors' scratch paths. The paper's seven-task E2B W4A16 results at about 100× compression of the per-layer table are 91.5% for default and 93.0% for tiered OPTIC. Those ratios refer to the table's original BF16 resident bytes.

This experiment uses a different quantized parent, a shorter CPU fit, a Q5_K decoder, smaller calibration data and a four-task text evaluation. Its controls are **local OPTIC adaptations**. Our results cannot be used to rank us against the authors' published numbers.

The [Unsloth GGUF](https://huggingface.co/unsloth/gemma-4-E2B-it-GGUF/tree/0314792d7f1f7e229411f620751375812bb9faf2) stores 1.615 GB in that table alone. The remaining 600 tensors, vocabulary and tied output are byte-identical. All replacement numerical weights use Q5_K, just like the original table. Vector quantization represents four latent coefficients with an eight-bit index into a learned codebook. The representation changes even though we never lower a tensor's weight bit width. The comparison is therefore structural compression plus vector coding at fixed weight types. It is not a claim that half of the network's trainable scalar weights can simply be deleted.

We recorded the model's post-GELU gates on 3,858 training positions, constructed the output-weighted reconstruction metric and fitted shared dictionaries across all 35 layers. Each version used two 48-step optimization cycles with quantization and full-vocabulary code reassignment. [Calibration logs](../research/optic/results/fit.json) show the single-rate fit's weighted reconstruction objective falling from 0.11172 to 0.06530. The uniform-row component worsened from 0.18751 to 0.19263. Optimization took about 107 seconds for the single-rate fit and 148 seconds for the two-rate fit on top of a shared 73-second gate capture. These wall times cover the recorded fitting phases, not the entire experiment.

For our primary hybrid, keep a protected set of common, rare-name, script and high-impact rows, then allocate the remaining bytes where layer-specific output error is large. This is a heuristic derived from the output metric and the prior controlled-ablation study. It makes no claim of a new arithmetic geometry lemma. The model only reconstructs the rows requested by a prompt. Fully restored rows bypass the decoder.

## Test design

We selected the primary model on 40 separate development texts. The [first panel](../research/optic/tasks/index.tsv) contains 40 questions each from PIQA, MMLU-Redux, ARC-Challenge and BoolQ. Each slice has balanced correct letters, short inputs and one fixed prompt format. The runner compares next-token logits restricted to the allowed answer letters. PIQA and MMLU-Redux overlap with the authors' suite by name. There is no full multimodal evaluation, long-context test, or replication of their official harness.

For each task we divide compressed accuracy by baseline accuracy and cap at one. Retention is the geometric mean of those four ratios. That cap prevents gains in one area from offsetting damage in another. A model can have higher capped retention and fewer total correct answers. We separately count the actual baseline successes preserved. Confidence intervals use 20,000 paired bootstrap draws within tasks, preserving panel boundaries in the pooled analysis. Intervals address sampling variation within these slices, not model training randomness.

### First panel and model selection

| Build | Savings | Correct /160 | Capped retention | Correct /32 greedy | Text loss change |
|---|---:|---:|---:|---:|---:|
| Original | — | 103 | 100% | 17 | — |
| Previous PCA | 50.003% | 104 | 98.16% | 16 | +0.62% |
| OPTIC single | 54.847% | 103 | 94.39% | 17 | +0.82% |
| OPTIC tiered | 54.711% | 100 | 93.43% | 17 | +0.39% |
| Frequency only | 50.000% | 101 | 97.95% | 16 | +0.87% |
| Whole-row restoration | 50.000% | 103 | 97.21% | 16 | +0.71% |
| **Selected layers** | **50.000%** | **101** | **97.03%** | **16** | **+0.67%** |
| Smaller layer budget | 52.500% | 102 | 97.21% | 16 | +1.17% |
| Micro | 54.711% | 101 | 94.39% | 16 | +0.79% |

The selected model's 3.60-point retention advantage over tiered had a paired 95% interval of −3.13 to +10.13 points. It used 135,051,414 more bytes. The matched micro model was 486 bytes smaller than tiered. It won four questions and lost three against tiered, an inconclusive difference. The previous PCA model led the first panel. The simpler frequency rule also scored higher on capped retention than the selected layer policy.

The 24 teacher-forced texts comprise 2,533 UTF-8 bytes and 495 target tokens. The primary hybrid preserved all 12 exact name-copying successes. Its language subset still deteriorated from 2.064 to 2.119 bits per byte. The baseline correctly evaluated the uppercase reversed string in prompt s30 as **REBMA**. The primary hybrid returned **REA**. These diagnostics use a strict stop rule and a 16-token limit. The baseline passed zero of six arithmetic questions under that rule, leaving too little signal to establish reasoning preservation.

[All first-panel results](../research/optic/results/summary.csv) · [Task breakdown](../research/optic/results/strata.csv) · [Paired differences](../research/optic/results/pairs.csv) · [Changed answers](../research/optic/results/flips.csv)

### Replication on disjoint questions

On the [second 160 questions](../research/optic/tasks/replication.tsv) the original got 99 correct, the single-rate control 93, the tiered control 98, the selected model 93 and micro 92. The original primary beat neither OPTIC control on capped retention. The pooled difference against tiered was −2.34 points, with a paired 95% interval from −5.65 to +3.34. The primary's own 94.74% interval ranged from 89.92% to 98.06%. Thus its point estimate cleared 90%, but this test does not establish a 90% population floor.

| Across 320 questions | Correct | Original successes kept /202 | Original mistakes corrected /118 | Capped retention |
|---|---:|---:|---:|---:|
| Original | 202 | 202 | — | 100.00% |
| Previous PCA | 197 | 183 | 14 | 95.94% |
| Single rate | 196 | 174 | 22 | 96.18% |
| Two rates | 198 | 174 | 24 | 97.09% |
| Selected layers | 194 | 185 | 9 | 94.74% |
| Micro | 193 | 174 | 19 | 95.14% |

The selected model broke 17 original successes against 28 for tiered. On those originally correct questions it won 16 paired comparisons and lost five against tiered. On original errors it won two and lost 17. This exploratory decomposition was examined after seeing the results. It does not establish a general preference for either model.

[Replication and pooled results](../research/optic/results/replication.csv) · [Paired intervals](../research/optic/results/replication_pairs.csv) · [Preservation breakdown](../research/optic/results/preservation.csv)

## Third panel

The first two panels motivated [one additional experiment](../research/optic/third/PLAN.md). We kept the exact same 22,538 protected whole rows as restore, switched the approximate rows to the two-rate decoder and removed every unused address and redundant full-row mask. This saved 3,993,654 bytes compared with a naïve combination and brought the package to **1,433,253,323 bytes**, a **50.0031% saving**. The reader produced the same floats on 256 tested rows as the corresponding original or two-rate path. An independent byte check also covered every stored address and row. No further tuning used this panel.

On 160 more disjoint questions, the two-rate hybrid **did not beat either OPTIC control**. The two hybrids traded one win and one loss, with identical totals on each task. Switching the approximate decoder under a large set of identical protected rows did little for answer quality here.

| Model | Correct /160 | Capped retention | Correct answers preserved /109 |
|---|---:|---:|---:|
| Original | 109 | 100.00% | 109 |
| Single-rate OPTIC | 109 | 97.23% | 101 |
| Two-rate OPTIC | 108 | 97.31% | 101 |
| Single rate plus restored rows | 104 | 95.14% | 101 |
| Two rates plus restored rows | 104 | 95.14% | 101 |

The last model's retention interval was 88.73–98.89%. Its deficit to two-rate OPTIC was 2.17 percentage points with an interval of −5.77 to +1.65 for the signed difference. All four compressed models preserved 101 of the 109 original successes. The earlier preservation advantage therefore did not recur here for the whole-row policy. This follow-up involves a different candidate, so it would be misleading to combine its accuracy with the earlier hybrid's into a 480-question score.

[Held-out results](../research/optic/results/third/summary.csv) · [Paired changes](../research/optic/results/third/pairs.csv) · [Full address comparison](../research/optic/results/third/equivalence.json) · [Reused stress prompts and timing](../research/optic/results/third/diagnostics.csv)

## Hardware

One cloud Linux x86-64 CPU process per build, six llama.cpp threads, one unscored warm-up and three different fixed prompts. Each measurement includes a batch-one prefill and 12 forced single-token steps along an identical token trajectory. The decode step includes full-vocabulary logits and argmax. The timings exclude model load from time to first token. Peak RSS is per process on these short prompts. This measurement does not include every cold file-backed page or measure total machine RAM.

| Build | Complete file bytes | Median first token | Median tokens/s | Peak RSS |
|---|---:|---:|---:|---:|
| Original E2C | 2,866,684,087 | 269 ms | 15.63 | 1,531 MiB |
| Previous PCA | 1,433,246,999 | 206 ms | 16.22 | 1,545 MiB |
| Single rate | 1,294,383,207 | 231 ms | 18.16 | 1,595 MiB |
| Two rates | 1,298,290,569 | 220 ms | 16.13 | 1,607 MiB |
| Selected layers | 1,433,341,983 | 187 ms | 15.48 | 1,727 MiB |
| Micro | 1,298,290,083 | 222 ms | 17.24 | 1,599 MiB |

In a later, separate execution of the same three-prompt test, the two-rate whole-row build measured 264 ms to first token, 18.33 tokens/s and 1,739 MiB peak RSS. It scored 17/32 on the reused generation diagnostic with one gain and one loss and increased text loss by 0.52%. This run was outside the initial timing sequence.

The storage gain is real. The primary model decoded about 1% more slowly and used 196 MiB more peak RSS than the original in this short test. The reader holds the sidecar and expands decoder weights in memory while the original's large table is lazily mapped. Three samples are insufficient to claim a speedup or lower energy use. No Mac, GPU, VRAM, KV-cache reduction or user-device benchmark was involved.

[Raw timing](../research/optic/results/speed.csv) · [CPU summary](../research/optic/results/hardware.csv) · [Payload audit](../research/optic/results/payload_audit.json) · [Decoder checks](../research/optic/results/decoder.csv)

## What to do with the evidence

For this particular size and task mix, two-rate OPTIC is a strong default to test further. Choose the layer-selective build for an experiment on preserving already-correct responses. Do not deploy either based only on these small samples. The next decisive test is a matched artifact, model and evaluation harness with the authors' E2B checkpoint, enough held-out items to detect small differences, several fitting seeds and a memory-mapped exception reader. Gemma 4 E4B has the same type of table and a released OPTIC checkpoint. Gemma 4 12B has no such table. See the [file-level calculation for 12B](../research/optic/TWELVE.md).
