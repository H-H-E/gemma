# Release inventory

[Home](../README.md) · [View all seven reports](../reports/README.md) · [Reconstructed code](../research/README.md)

The original release packages were built as standalone ZIPs. The reports and the machine-readable datasets recovered from them are included here. The cloud machine became unavailable during transfer, so the original ZIP source trees, the complete mapped inference runtime and the raw activation captures remain outside this Git checkout.

| Release archive | Recorded bytes | Included report |
|---|---:|---|
| Compression-Lab.zip | 73,613,213 | [Foundations](../reports/Compression-Study.html) |
| Gemma-E2B-Lab.zip | 1,095,840 | [Source shortlist](../reports/Math-Shortlist.html) |
| Gemma-Fixed-Pruning.zip | 672,182 | [Fixed precision](../reports/Gemma-Pruning.html) |
| Gemma-E2B-Refit.zip | 105,998,807 | [Refitting](../reports/Gemma-E2B-Refit.html) |
| Gemma-E2B-Fixed-Width.zip | 226,000,325 | [Width sweep](../reports/Gemma-E2B-Results.html) |
| Gemma-E2B-10pct.zip | 355,351,797 | [10% study](../reports/Gemma-E2B-10pct.html) |
| Gemma-E2B-Stack.zip | 447,686,335 | [15% study](../reports/Gemma-E2B-Stack.html) |

## Which checks work with this checkout?

| Check | Required materials |
|---|---|
| Read the reports and inspect replies | This checkout and an offline browser |
| Recalculate sizes and reply hits | Python 3 and the compact ledger |
| Compare archived report payloads to the extracted tables | Python 3 and this checkout |
| Repeat the intervention on the original GGUF | Pinned upstream llama.cpp, compiler, NumPy, public PUD inputs and the specified checkpoint |
| Repeat on the same E2M or export E2EN | The built Gemma-E2B-Stack workspace and pinned original GGUF |
| Run the earlier E2EN prototype | Storage verification only. The new [English study](compact.md) has a separate tested reader |

The last archive is the main dependency for exact mapped-model work. It includes build instructions, the model patch, frozen calibration arrays and the custom reader. The standalone reports preserve the historical outputs for review without that runtime.

If the release packages are available locally, the optional [archive checker](../tools/archive_inventory.py) verifies their recorded byte lengths and ZIP checksums and lists members. A successful size and CRC test is not a provenance guarantee. No archive contents execute during that check.
