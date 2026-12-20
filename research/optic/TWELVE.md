# Would this work on Gemma 4 12B?

The per-layer table trick has **zero direct savings on Gemma 4 12B Unified**. The model still has its normal tied token embeddings. The apparent similarity in the vocabulary fields can be misleading.

| Model | Layers | Per-layer input width | Vocabulary × layers × width |
|---|---:|---:|---:|
| [E2B IT](https://huggingface.co/google/gemma-4-E2B-it/blob/main/config.json) | 35 | 256 | 2,348,810,240 |
| [E4B IT](https://huggingface.co/google/gemma-4-E4B-it/blob/main/config.json) | 42 | 256 | 2,818,572,288 |
| [12B IT](https://huggingface.co/google/gemma-4-12B-it/blob/main/config.json) | 48 | 0 | 0 |

The [model card](https://huggingface.co/google/gemma-4-12B/blob/main/README.md) describes the smaller models' per-layer embeddings. The Unified configuration has a nonzero vocabulary-size field for per-layer inputs, but the width is zero. The 12B file directory confirms that no such tensor is present.

## What is worth pruning instead?

I read the first 16 MiB of the [Unsloth Q4_0 file, fc034cf](https://huggingface.co/unsloth/gemma-4-12B-it-GGUF/blob/fc034cfff751157913579611efad8462ac1be606/gemma-4-12b-it-Q4_0.gguf), which covers its full 15,824,192-byte header. The 667 tensor records imply 566,231,040 bytes of tied embeddings and **4,799,692,800 bytes of feed-forward projection matrices** out of 6,738,475,840 bytes total. The gate and up projections are Q4_0. Of the down projections 42 are Q4_0 and six are Q4_1. The [implementation](https://github.com/huggingface/transformers/blob/main/src/transformers/models/gemma4_unified/modeling_gemma4_unified.py) uses three matrices per gated MLP, giving 48 × 3 × 3,840 × 15,360 = 8,493,465,600 scalar weights.

| MLP channels removed in each layer | Remaining width | Calculated saving | Estimated file size |
|---|---:|---:|---:|
| 5% | 14,592 | 240.0 MB | 6.498 GB |
| 10% | 13,824 | 480.0 MB | 6.259 GB |
| 20% | 12,288 | 959.9 MB | 5.779 GB |
| 30% | 10,752 | 1.440 GB | 5.299 GB |

These are projections with constant non-MLP overhead, decimal units and aligned widths. The file would have to lose about 70.2% of all feed-forward weights to halve its size by this route alone. Nothing here predicts the quality cost. No 12B inference, pruning or timing has been performed.

## First controlled experiment

For a gated hidden activation matrix H and down projection W, form groups of channels under the target width and fit the surviving projection to preserve H W. Compare random, activation magnitude and the actual held-out change in layer output when removed channels can be predicted from survivors. Refit with regularized least squares, then repack at the original matrix types and evaluate the repacked approximation. Retain the original down projection as a control for every selection rule. Restore the most damaging channel groups under the same total budget, swapping out an equal number elsewhere.

Use 5% and 10% first. Test token-level held-out loss, free generation, code, rare names, scripts, and 12B's image and audio ability separately. Only count a channel when its two input rows and corresponding output column are physically removed. Dense weights now carry information used on many tokens, so the E2B byte results cannot be extrapolated. E4B is the more direct next model for testing the current codec.

The [calculation](inspect_12b.py) and [metadata audit](results/architecture12b.json) use a range-limited request. No original 12B tensors are distributed.
