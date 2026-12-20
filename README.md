# Gemma compression lab

**How much smaller can Gemma 4 E2B IT get while keeping weight precision fixed?**

The CPU-tested build is **2.582 GB**, down **15.10%** from a 3.041 GB text checkpoint. An experimental English vocabulary cut brings the file to **1.870 GB**. That smaller file passed byte-level readback. Its generation quality is still unknown.

[Original reports](reports/) · [Code](research/) · [Weight storage](docs/storage.md) · [English specialization](docs/english.md) · [Neuron interventions](docs/neurons.md) · [Measurements](results/) · [Research notes](docs/research.md)

![Measured model file sizes at fixed precision](docs/size.svg)

## Results in brief

| Intervention | Result | Main limitation |
|---|---:|---|
| Structured per-layer embedding compression | 235.71 MB saved | Learned approximation changes some predictions |
| Lossless encoding and mapping on top | Another 223.66 MB saved | Requires a custom Linux CPU loader |
| Chinese-selective ablation | Chinese perplexity rose 16.60× | Zero bytes saved. Other languages changed too |
| English vocabulary restriction | Another 711.95 MB saved from E2M | 95 of 1,000 English sentences used at least one omitted token |

The table uses measured file sizes and decimal units. The last two rows are separate experiments on the same checkpoint. The vocabulary experiment uses the unablated weights.

## What the tests say

**Multilingual.** On the short second evaluation, all 48 greedy replies matched the original. Aggregate conditional perplexity rose 0.247% and accuracy dropped 0.078 percentage points. Some language slices regressed more. Only 1,123 of the 114,431 modified token IDs were directly tested in the revision. Broad quality preservation remains unproven.

**Mechanistic interpretability.** We recorded 337,920 feed-forward channels and disabled small groups during inference. In one Chinese question, the model changed its answer for Paris from **巴黎** to **파리**. It still translated four of five words into the requested Chinese form. The intervention affected language choice without reliably removing the ability.

**English.** A small change in token coverage can affect many inputs. Our 141,373-token policy covered 99.52% of the observed English tokens but only 90.5% of complete sentences. A more conservative policy covered all 1,000 English sentences in that sample. It still missed 14 of 20 sentences containing non-Latin names.

## The runtime tradeoff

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

Test the conservative vocabulary with lossless fallback for unusual names. Compare against the same E2M checkpoint on fresh English, multilingual names, code, math, long passages and instruction following. Report real file size, peak memory, speed and paired quality changes before recommending deployment.

This is independent research. See the [model source](https://huggingface.co/unsloth/gemma-4-E2B-it-GGUF), [upstream runtime](https://github.com/ggml-org/llama.cpp) and [Parallel Universal Dependencies](https://universaldependencies.org/treebanks/zh_pud/index.html). The model weights are separate from this repository.
