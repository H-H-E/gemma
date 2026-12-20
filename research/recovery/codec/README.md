# Lossless GGUF transport test

This archive preserves an already compressed GGUF byte for byte. Count its size as download or cold storage only. Inference needs the unpacked GGUF and any deployment sidecars. Keeping both files uses more disk than the GGUF alone. Compare like with like by applying the same archive to the baseline and reporting raw model sizes separately.

## Reproduce

Run from this directory. Tested on Linux x86-64, AMD EPYC 9V74, GCC 14.2.0, libzstd 1.5.7 (development headers), Python 3.12.16, one thread. The source includes `../../compact/runtime/codec.hpp` from this repository.

```sh
g++ -O3 -std=c++17 -march=native pack.cpp -lzstd -o repack
./repack pack original.gguf transport.arc original.layout 2>blocks.txt
./repack verify transport.arc original.gguf
./repack unpack transport.arc restored.gguf
cmp original.gguf restored.gguf
sha256sum original.gguf restored.gguf
```

Use fresh output paths. The layout contains the absolute start and exclusive end of the Q5_K per-layer embedding table on its first line, then ordered tensor type, absolute start and byte length for each remaining tensor. Pack logs the type, original bytes and stored bytes per region to stderr. The eight-byte magic and four-byte end marker add 12 bytes beyond the per-region totals. Verify reads every frame and compares every byte with the reference. Keep an independent original SHA-256. The per-frame CRC32C catches accidental damage but does not authenticate the archive or protect frame order.

## Method

The program processes at most 4 MiB of raw input per frame. It applies zstd level 5 to the metadata, splits the BF16 projection into two byte planes, and reuses the existing rANS encoder for quantized data. The prefix geometry assumes 1,536 × 8,960 BF16 values followed by 256 floats immediately before the table. Incorrect assumptions affect coding efficiency only.

For Q4_K and Q5_K the integer predictor for each 32-code group is the rounded ratio of the absolute minimum term to the absolute step, clipped to the code range. Zero step gives a zero predictor. Subtract that predictor modulo 16 or 32 and entropy-code the residuals. Q4_1 uses the block's absolute minimum and step directly. The decoder adds the predictor modulo the same alphabet and reassembles the original packed bits. Stored scales and minima are unchanged. Q4_0 codes are partitioned into six approximate quantiles based on the magnitude of the block scale. A frame falls back to raw bytes when coding would expand it.

## Reproducible slice comparison

Supply existing local artifacts. Python 3.11+ is required for the digest check.

```sh
g++ -O3 -std=c++17 -march=native ../../compact/runtime/distribute.cpp -o distribute
python slices.py /path/to/pu_12_0.e2c /path/to/pu_12_0.layout /path/to/Q4_0.gguf /path/to/meta.json ./repack ./distribute
```

This deterministic composite includes the whole historical pre-table region, 32,000 Q5_K blocks and small tail slices. It deliberately overrepresents metadata. Its ratio cannot be extrapolated to an entire model.

| Region | Raw bytes | E2C bytes | Transport bytes |
|---|---:|---:|---:|
| Pre-table | 47,032,416 | 47,032,416 | 24,787,340 |
| Q5_K | 5,632,000 | 5,632,000 | 5,355,428 |
| Q4_K | 3,999,888 | 3,792,748 | 3,735,542 |
| Q4_0 | 1,769,472 | 1,623,419 | 1,620,345 |
| Q4_1 | 4,000,000 | 4,000,012 | 3,556,446 |
| Float32 | 1,572,864 | 528,886 | 528,890 |
| Global overhead | 0 | 4,096 | 12 |
| Total | 64,006,640 | 62,613,577 | 39,584,003 |

External cmp and the built-in verifier passed. Input and unpacked SHA-256 were both `4cb329526acf6295b957b7bed7aeb186b5be2ea95a397b95f2c82d79ec2fdbfa`. Flipping a bit 100 bytes before the end caused rejection. The Q5_K sample saved 4.91%. The largest absolute saving came from the prefix.

## Full model measurement

From this directory, with the original model's tensor metadata and the adaptive run's E2C image and layout, run

```sh
nice -n 12 python full.py /path/to/Q4_0.gguf /path/to/meta.json ../work/adaptive.e2c ../work/adaptive.layout ../work/full-rerun.json
```

Use an unused result filename. The runner compiles without OpenMP, uses one thread and a short-lived directory in recovery/work, and deletes each test archive immediately after byte verification and hashing. Allow 3.5 GB of scratch disk plus 250 MB of headroom. It derives the original layout from the tensor manifest and checks the adaptive table offsets against the E2C header. It first packs the original GGUF. It then decodes the adaptive E2C into a temporary GGUF, verifies the E2C against those bytes and repeats the identical archive test. Repacking requires the layout. Unpacking only requires the archive and compiled decoder.

The full-model verification path compares every decoded byte and checks end of file. The independent external cmp check was run on the composite. The recorded hashes identify each input GGUF and output archive. The model file comparison excludes binaries, deployment sidecars, and LoRA adapters. Wall times come from single runs on a shared CPU at low scheduling priority and include file I/O. They do not measure inference speed.

### Recorded full run

Both archives verified byte for byte against their own GGUF. The adaptive source also passed all 816 E2C frame checks and direct-region comparison. This verifies the container's fidelity to each input. The model changes made upstream require separate quality tests.

| Same format | Original bytes | Adaptive bytes | Reduction |
|---|---:|---:|---:|
| GGUF | 3,041,378,400 | 1,694,876,864 | 44.27% |
| GGRARC1 | 2,755,765,454 | 1,475,996,641 | 46.44% |

Relative to the existing 1,520,182,551-byte adaptive E2C file, transport saves 44,185,910 bytes (2.91%). Comparing the adaptive archive with the original raw GGUF yields a 51.47% reduction across different formats. Applying the same archive format to both leaves the adaptive file 98,113,914 bytes above half the original archive size.

The temporary source and archive at the largest stage totaled 3,170,873,505 bytes. Temporary model files were removed after verification. See full.json for timings, SHA-256 values and per-region totals. Region 998 covers metadata, the leading normalizer and any layout padding. Other region numbers follow GGUF type IDs.
