# Gemma compression lab

**How much smaller can Gemma 4 E2B IT get while keeping weight precision fixed?**

**The primary hybrid cut storage by 50.00% and retained 94.74% of the original score across 320 questions.** Local two-rate OPTIC saved 54.71% and retained 97.09%. Our hybrid kept more of the original correct answers, but it fixed fewer mistakes. The first test’s lead reversed on fresh questions. A follow-up two-rate hybrid saved 50.003% and retained 95.14% on another 160 questions, below both OPTIC controls.

[Read the study](docs/optic.md) · [Run the experiment](research/optic/README.md) · [Check the paired results](research/optic/results/replication_pairs.csv) · [What transfers to 12B?](research/optic/TWELVE.md)

![Storage and benchmark retention for the original and five compressed Gemma 4 E2B IT builds](docs/optic.svg)

The two controls are independent CPU fits based on [OPTIC](https://github.com/VILA-Lab/optic). This is a short text-only study. The results do not establish a win over the published seven-task evaluation. The file count includes every dictionary and exact exception. The model keeps all 262,144 IDs and the numerical weight types of the original mixed Q4_0 file.

[Separate follow-up on 160 further questions](research/optic/results/third/summary.csv) · [CPU measurements](research/optic/results/hardware.csv) · [Independent verification](research/optic/independent_notes.md)

## Earlier rare-token study

**We reached 50% smaller files at the same bit width. We still measured quality regressions.** Relative to an equally packed original, the earlier 1.433 GB build saves 50.003% and keeps every token ID. It scored 23/32 against 24/32 on a fresh panel. Its text loss on names rose 5.26%.

[Read the earlier study](docs/recovery.md) · [Build and run](research/recovery/README.md) · [Results](research/recovery/results/) · [Check the evidence](research/recovery/AUDIT.md)

### What did selective restoration buy?

| Model | On disk | Saved vs same format | Fresh answers | Text loss |
|---|---:|---:|---:|---:|
| Original reference | 2.867 GB | — | 46/64 | — |
| Previous allocation | 1.490 GB | 48.04% | 46/64, one loss and one gain | +1.38% |
| **Spelling-aware** | **1.520 GB** | **46.97%** | **46/64, all successes kept** | **+0.75%** |
| Lean | 1.412 GB | 50.74% | 46/64, all successes kept | +1.40% |

The 1.433 GB PCA model was designed after these tests. It has its [own 32-question evaluation](research/recovery/results/blind3/summary.csv). Mixing those questions into model selection would inflate the evidence.

![Matched-format storage savings, lost answers and paired text loss intervals](docs/recovery.svg)

## Can a small adapter recover the damage?

A **3,480-byte** rank-four update trained on 64 pronunciation-checked examples improved the lean model from 13 to 19 correct answers on a 24-word pilot. On 96 new words it moved from 64 to 69, against 78 for the original. It fixed nine of 17 pruning-induced mistakes and broke 14 previously correct lean answers. The benefit varied sharply with syllable count. [Training data](research/recovery/specialist/) · [Raw paired results](research/recovery/results/specialist/summary.csv) · [Combined experiment](research/recovery/results/combined/summary.csv)

## Previous English compression study

The previous **1.490 GB** model is **51.02% smaller** than the 3.041 GB original. On fresh English prompts it got **16/24** correct, down from **18/24**. A separate **1.311 GB** build matched the original on a fixed bank after adding seven missing rows. It stops when a new input needs a row it lacks.

[Read the study](docs/compact.md) · [Build and run](research/compact/README.md) · [Raw scores](research/compact/results/confirm/summary.csv) · [Observed replies](research/compact/results/confirm/answers.csv) · [Reproducibility](research/compact/PROTOCOL.md)

![English model file sizes and scope](docs/english-size.svg)

### What worked in the previous round

Gemma stores an extra 6,160-byte row for each input token. We kept all 262,144 token IDs and the full output layer. Frequent tokens kept their rows. Most others received a 176-byte code and a shared reconstruction matrix. All learned lookup data kept its original Q5_K precision.

| File for Linux CPU | On disk | Confirmation | Limits |
|---|---:|---:|---|
| Original text GGUF | 3.041 GB | 18/24 | Reference |
| 65,536 intact rows | 1.694 GB | 17/24 | Name loss rose 7.22% |
| 31,389 intact rows | 1.490 GB | 16/24 | Name loss rose 7.48% |
| 9,475 rows for a fixed workload | 1.311 GB | Separate replay | Requires input coverage and a guard |

On the smaller general model, warm throughput fell from 21.22 to 18.18 tokens/s in the confirmation run. Peak process memory barely moved. These builds save disk space. They require the included custom Linux reader. The repository contains recipes and measurement logs, with model weights obtained separately.

## Earlier experiments

[Original reports](reports/) · [Code](research/) · [Weight storage](docs/storage.md) · [English specialization](docs/english.md) · [Neuron interventions](docs/neurons.md) · [Measurements](results/) · [Research notes](docs/research.md)

![Measured model file sizes at fixed precision](docs/size.svg)

### Multilingual compression and ablation

| Intervention | Result | Main limitation |
|---|---:|---|
| Structured per-layer embedding compression | 235.71 MB saved | Learned approximation changes some predictions |
| Lossless encoding and mapping on top | Another 223.66 MB saved | Requires a custom Linux CPU loader |
| Chinese-selective ablation | Chinese perplexity rose 16.60× | Zero bytes saved. Other languages changed too |
| English vocabulary restriction | Another 711.95 MB saved from E2M | 95 of 1,000 English sentences used at least one omitted token |

The table uses measured file sizes and decimal units. The last two rows are separate experiments on the same checkpoint. The vocabulary experiment uses the unablated weights.

### What the earlier tests showed

**Multilingual.** On the short second evaluation, all 48 greedy replies matched the original. Aggregate conditional perplexity rose 0.247% and accuracy dropped 0.078 percentage points. Some language slices regressed more. Only 1,123 of the 114,431 modified token IDs were directly tested in the revision. Broad quality preservation remains unproven.

**Mechanistic interpretability.** We recorded 337,920 feed-forward channels and disabled small groups during inference. In one Chinese question, the model changed its answer for Paris from **巴黎** to **파리**. It still translated four of five words into the requested Chinese form. The intervention affected language choice without reliably removing the ability.

**English.** A small change in token coverage can affect many inputs. Our 141,373-token policy covered 99.52% of the observed English tokens but only 90.5% of complete sentences. A more conservative policy covered all 1,000 English sentences in that sample. It still missed 14 of 20 sentences containing non-Latin names.

### Original mapped runtime

| Six-thread Linux CPU | Original | Mapped |
|---|---:|---:|
| Warm throughput | 16.32 tok/s | 17.64 tok/s |
| Warm first token, 32-token prompt | 247 ms | 244 ms |
| Peak process RSS | 1,485 MiB | 1,614 MiB |
| Estimated cold first reply with preparation | 0.81 s | 13.88 s |

The file got smaller while startup slowed and measured memory rose. Four alternating pairs on a shared CPU are too few for a speed claim. [Timing data](results/stack-perf.csv) · [96 paired replies across both rounds](results/stack-replies.csv)

## Check the results

The compact ledger uses only Python's standard library.

~~~bash
git clone https://github.com/H-H-E/gemma.git
cd gemma
python3 tools/check_results.py
python3 tools/extract_reports.py
~~~

The [research directory](research/) contains the reconstructed activation probe and analysis. The [original seven reports](reports/) retain the figures and experimental details from the earlier rounds. The [archive inventory](docs/archives.md) lists the historical sources and runtime dependencies that remain separate.

Start with [the actual replies](results/chat.csv), [ablation controls](results/neurons.csv) and [the eight vocabulary policies](results/english.csv). See the [research record](docs/research.md) for scope, release history and missing artifacts.

## Where the work goes next

Use calibration loss to decide which rare tokens need their exact per-layer rows. Freeze the choice and test it on longer answers, code and unfamiliar names. Count the storage cost of every fallback.

This is independent research. See the [model source](https://huggingface.co/unsloth/gemma-4-E2B-it-GGUF), [upstream runtime](https://github.com/ggml-org/llama.cpp) and [Parallel Universal Dependencies](https://universaldependencies.org/treebanks/zh_pud/index.html). The model weights are separate from this repository.
