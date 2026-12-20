# How the file got smaller

[Home](../README.md) · [Byte ledger](../results/storage.csv) · [Vocabulary experiment](english.md)

## What stays fixed

The input is the text-only **gemma-4-E2B-it-Q4_0.gguf** at [Unsloth revision 0314792](https://huggingface.co/unsloth/gemma-4-E2B-it-GGUF/tree/0314792d7f1f7e229411f620751375812bb9faf2). The file uses several tensor formats, including Q5_K per-layer embeddings and a tied Q4_K table. The fixed-precision experiments retain the numeric formats for surviving weights. Some early studies considered other precision settings separately.

| Stage | Bytes | Change from previous | What changed |
|---|---:|---:|---|
| Source GGUF | 3,041,378,400 | — | Reference text model |
| Structured GGUF | 2,805,670,400 | −235,708,000 | Predict and store selected corrections |
| Coded E2C | 2,630,976,997 | −174,693,403 | Encode repeated patterns in tensor blocks |
| Mapped E2M | 2,582,009,317 | −48,967,680 | Compress metadata and bitmap, retain mapped table |
| English E2EN | 1,870,060,794 | −711,948,523 | Remove selected vocabulary rows, reframe tied rows |

## Structured model

The source per-layer table spans 262,144 IDs × 35 layers × 176 bytes = 1,614,807,040 bytes. This table is separate from the tied word embeddings. An input token chooses a small lookup for every layer.

The tested method preserves the first 15 layer blocks for each ID. For 114,431 selected IDs, a shared predictor uses the early blocks and existing word embedding to reconstruct the last 20 blocks. A bitmap identifies stored residual coordinates. The mask specifies which corrections survive, and the values stay in Q5_K blocks. The other 147,713 IDs retain their complete table.

The layer table shrinks to 1,300,862,816 bytes. Gross savings are 313,944,224 bytes. The new header, predictor, masks, offsets, framing and alignment consume another 78,236,224 bytes. Subtracting those costs gives 235,708,000 bytes of net structural savings.

The parameter count falls from 4,647,450,147 to 4,193,501,475 including the predictor, a 9.77% decrease. The remainder of the 15.10% file reduction comes from reversible byte coding and metadata storage. The E2B name does not specify the number of stored weight slots.

## What the CPU testing covers

The runtime used a modified [llama.cpp revision 3e09b63](https://github.com/ggml-org/llama.cpp/tree/3e09b6332076c062356d4fd3201247cb2d2b8d7d) on a Linux x86-64 cloud CPU. The mapped implementation keeps the retained Q5_K table accessible on demand and decodes other blocks into a runtime view. The file is a custom research format. Stock inference applications cannot load it directly.

The mapped version matched 48 short reference generations on the second cohort. Conditional perplexity rose by 0.247% overall. The accuracy difference was −0.078 percentage points. Hindi, Portuguese, Russian and Spanish each had a perplexity rise above 1%. These measurements do not establish equivalence or speedups on a Mac, mobile device or discrete GPU.

The larger ablation study uses **E2M itself** as its reference. Its changes cannot be added to the original-versus-E2M changes without a fresh paired comparison.

## Timings and alternative storage

The revised model had a 6.94 s one-time header preparation and verification step. Median model load was 6.65 s, compared with 0.50 s originally. With preparation charged once, estimated cold time to first reply was 13.88 s versus 0.81 s. The measured RSS increase was 128.47 MiB. The throughput difference on the shared CPU is descriptive. See [timing data](../results/stack-perf.csv) and [header accounting](../results/stack.json).

The optional fully coded E2S archive is 2,498,201,635 bytes (17.86% below the input) and requires decoding. Its saving overlaps E2M. The archive control for unmodified weights is 2,737,138,054 bytes (10.00% below input). That control preserves the exact original GGUF bytes. It is useful when transmission size matters more than running directly from disk.
