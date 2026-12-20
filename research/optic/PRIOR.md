# OPTIC in Gemma 4 E2B

**Source and release audit · 20 December 2026**

Jiacheng Liu and coauthors describe the method in [arXiv:2610.31309v1](https://arxiv.org/abs/2610.31309v1), submitted 22 October 2026. This review uses [VILA-Lab/optic at fab6a13](https://github.com/VILA-Lab/optic/tree/fab6a13d120ec7d9691c79f0c69fabc00e55c46d), dated 29 October 2026. The public code carries an [Apache 2.0 license](https://github.com/VILA-Lab/optic/blob/fab6a13d120ec7d9691c79f0c69fabc00e55c46d/LICENSE). Upstream fitting and benchmark results below belong to those authors. Our checks cover source files, hashes of four code files, storage arithmetic and reaggregation of published results. They do not replicate the fit or inference run.

## Can we load the 46.75 MB artifact?

**I could not locate a public fitted E2B download.** The [E2B tiered W4A16 manifest](https://github.com/VILA-Lab/optic/blob/fab6a13d120ec7d9691c79f0c69fabc00e55c46d/configs/methods/frequency_tiered_optic_e2b_w4a16_r100.json) records 46,754,082 resident bytes, a 46,765,862-byte NPZ, and the SHA-256 below. Its path starts with `<SCRATCH_DIR>`. The [default E2B W4A16 manifest](https://github.com/VILA-Lab/optic/blob/fab6a13d120ec7d9691c79f0c69fabc00e55c46d/configs/methods/optic_e2b_w4a16_r100.json) references a separate local output under `artifacts/`. That directory and both NPZs are absent from this checkout. Searching the public model name and hashes turned up no matching download. This leaves open the possibility that the authors distribute files elsewhere.

| E2B source | Fitted representation | Resident bytes | NPZ file bytes |
|---|---|---:|---:|
| BF16 | [Default](https://github.com/VILA-Lab/optic/blob/fab6a13d120ec7d9691c79f0c69fabc00e55c46d/configs/methods/optic_e2b_bf16_r100.json) | 47,040,000 | 46,352,252 |
| BF16 | [Tiered](https://github.com/VILA-Lab/optic/blob/fab6a13d120ec7d9691c79f0c69fabc00e55c46d/configs/methods/frequency_tiered_optic_e2b_bf16_r100.json) | 46,754,082 | 46,765,778 |
| QAT parent for W4A16 | Default | 47,040,000 | 46,355,153 |
| QAT parent for W4A16 | Tiered | 46,754,082 | 46,765,862 |

The expected QAT-parent NPZ digests come from the manifests. The underlying files were unavailable for hash verification.

- Tiered `bcb2ba02f0bee9dd89a606581eab2c6115ac96ad8bc99062af34a964363f95b3`
- Default `f7f991f605c431b55605e8cba18057c9f2878e5ac5e55c929e0c3986dd995eb4`

The [public release](https://github.com/VILA-Lab/optic/blob/fab6a13d120ec7d9691c79f0c69fabc00e55c46d/README.md#evaluate-on-the-benchmarks) and [artifact pin](https://github.com/VILA-Lab/optic/blob/fab6a13d120ec7d9691c79f0c69fabc00e55c46d/configs/artifact.json) identify the default seed-0 BF16 **E4B** fit on [Hugging Face](https://huggingface.co/zcahjl3/gemma-4-E4B-it-OPTIC-100x) at revision `5395e0c5a3eb97101b09f40516e069d63a33db21`. The [GGUF guide](https://github.com/VILA-Lab/optic/blob/fab6a13d120ec7d9691c79f0c69fabc00e55c46d/docs/gguf.md) pins the same NPZ digest at revision `41e64d1d89b1a4dff4aa9dd7f5dfa631aa4acac9` and patches llama.cpp `f7c01c5226cac1de1052c17920ff38cdefea0ae6`. The [E4B fit](https://github.com/VILA-Lab/optic/blob/fab6a13d120ec7d9691c79f0c69fabc00e55c46d/configs/fit/optic_e4b_bf16.json) uses 42 layers versus 35 for E2B. Its decoders and assignments cannot simply be reused. The [converter](https://github.com/VILA-Lab/optic/blob/fab6a13d120ec7d9691c79f0c69fabc00e55c46d/scripts/convert_optic_gguf.py#L42-L103) validates the table geometry and expects default-format FP16 decoders. Tiered support would require extra token IDs, auxiliary codes, INT8 decoder scales and exact special rows.

## What was fit

[Table 8 and Appendix B.2](https://arxiv.org/pdf/2610.31309v1#page=14) and the repository distinguish three E2B checkpoint roles.

| Role | Pinned checkpoint |
|---|---|
| Original BF16 | [google/gemma-4-E2B-it, b446025c61ec](https://huggingface.co/google/gemma-4-E2B-it/tree/b446025c61ecea876162774ee247706056963aba) |
| Fit for W4A16 | [google/gemma-4-E2B-it-qat-q4_0-unquantized, 6befbaca7398](https://huggingface.co/google/gemma-4-E2B-it-qat-q4_0-unquantized/tree/6befbaca7398925921802abd1f277b495b78b738) |
| Evaluate W4A16 | [google/gemma-4-E2B-it-qat-w4a16-ct, 971342c08f60](https://huggingface.co/google/gemma-4-E2B-it-qat-w4a16-ct/tree/971342c08f607aa7779983f6b5289778b5d271a7) |

The [W4A16 evaluation config](https://github.com/VILA-Lab/optic/blob/fab6a13d120ec7d9691c79f0c69fabc00e55c46d/configs/models/e2b_w4a16.json) pins vLLM 0.19.1, Transformers 5.7.0 and EvalScope 1.8.1. Its original PLE stays in BF16. E2B has 262,144 tokens, 35 layers and 256 coordinates per layer. That is 4,697,620,480 BF16 bytes. The local [Q4_0 GGUF byte census](../recovery/codec/full.json) has 1,614,807,040 bytes of Q5_K PLE. Dividing by the tiered resident size gives 34.54× for this local table, compared with 100.48× for the paper's BF16 table. Neither ratio measures whole-model reduction.

**Illustrative budget only.** Replacing just those Q5_K bytes in the local 3,041,378,400-byte file with the reported tiered NPZ would give 1,473,337,222 bytes before format changes, runtime or adapters. That projects a 51.56% reduction. No such E2B file was obtained in this audit. The proposed indexed representation changes PLE precision and encoding even if every backbone tensor stays identical. Keep this separate from experiments preserving Q5_K throughout.

## Objective and optimization

[Sections 2.2–2.4, Equations 3–7](https://arxiv.org/pdf/2610.31309v1#page=3) and [Algorithm 1](https://arxiv.org/pdf/2610.31309v1#page=4) specify a learned vector quantizer. Each token stores a tuple of indices. Concatenating the selected codewords yields one latent vector shared by all layers. A layer-specific affine map gives the reconstructed row.

$$
z_t = [C_1[q_{t1}],\ldots,C_M[q_{tM}]],\qquad
\hat e_{t\ell} = A_\ell z_t+b_\ell .
$$

For calibration record $i$, the original hidden state supplies a frozen gate $g_{i\ell}$. With fixed projection $W_\ell$ and scale $\tau$, the continuous loss measures the change immediately before normalization and residual addition.

$$
L_{\rm path} = \frac{1}{nL}\sum_{i,\ell}
\left\| W_\ell \left[\tau g_{i\ell}\odot (\hat e_{t_i\ell}-e_{t_i\ell})\right]\right\|_2^2.
$$

The discrete reassignment step uses the average gate second moment across records. Let $G_\ell=(W_\ell^T W_\ell)\odot\mathbb E_i[g_{i\ell}g_{i\ell}^T]$. For each token, optimize one code group at a time against

$$
\sum_\ell (\hat e_{t\ell}-e_{t\ell})^T G_\ell (\hat e_{t\ell}-e_{t\ell})
+ \lambda \|z_t\|_2^2 .
$$

This metric averages context dependence. The continuous objective freezes gates, and the discrete surrogate also loses token-specific gating. Neither bounds end-to-end divergence after changing intermediate states. An experiment with $G_\ell=I$, diagonal-only weights, projected PCA alone or a single code assignment pass should be labeled an approximation. Use a matched storage budget and the same untouched test prompts when attributing improvements.

The [default recipe](https://github.com/VILA-Lab/optic/blob/fab6a13d120ec7d9691c79f0c69fabc00e55c46d/configs/fit/optic_e2b_w4a16.json) and [tiered recipe](https://github.com/VILA-Lab/optic/blob/fab6a13d120ec7d9691c79f0c69fabc00e55c46d/configs/fit/tiered_optic_e2b_w4a16_recipe.json) use 786,432 natural positions, an all-ones gate example per token and 2,300 extra examples per special token for 24 special IDs. This totals 1,103,776 positions. Natural data cover 136,038 token IDs in the default recipe. A full FP16 natural gate cache alone would occupy 14,092,861,440 bytes. The [fitting guide](https://github.com/VILA-Lab/optic/blob/fab6a13d120ec7d9691c79f0c69fabc00e55c46d/docs/fitting.md) describes NVIDIA GPU setup for E4B. Reproducing E2B requires the correct parent weights, gates and calibration files.

1. [Form the projected metric and initialize PCA](https://github.com/VILA-Lab/optic/blob/fab6a13d120ec7d9691c79f0c69fabc00e55c46d/builders/methods/optic.py#L128-L234) on centered, metric-weighted rows concatenated across layers. Default OPTIC balances eigenvalues across groups. Tiered OPTIC preserves contiguous principal coordinates.
2. Initialize each four-dimensional codebook with 25 k-means iterations and 256 centroids. The [training loop](https://github.com/VILA-Lab/optic/blob/fab6a13d120ec7d9691c79f0c69fabc00e55c46d/builders/methods/optic.py#L963-L1148) fits decoder parameters and codebooks in ten blocks of 500 AdamW steps, with 8,192 record-layer samples per batch, learning rate 0.0003 and seed 0.
3. Between blocks, [reassign codes](https://github.com/VILA-Lab/optic/blob/fab6a13d120ec7d9691c79f0c69fabc00e55c46d/builders/methods/optic.py#L280-L397) using two coordinate sweeps over all vocabulary rows. Ridge equals $10^{-8}$ times the mean diagonal of the latent metric. Reinitialize unused codewords from poorly fit tokens. [Appendix B.1](https://arxiv.org/pdf/2610.31309v1#page=13) specifies the last reassignment after step 4,500.

### Storage check

[Equation 3](https://github.com/VILA-Lab/optic/blob/fab6a13d120ec7d9691c79f0c69fabc00e55c46d/builders/methods/optic.py#L72-L102) charges the default E2B fit for 140 one-byte indices per token, 140 FP16 codebooks of shape 256 × 4, FP16 decoder weights of shape 35 × 256 × 560 and FP16 biases of shape 35 × 256.

[Appendix A.3, Equation 11](https://arxiv.org/pdf/2610.31309v1#page=12), the [tiered geometry](https://github.com/VILA-Lab/optic/blob/fab6a13d120ec7d9691c79f0c69fabc00e55c46d/configs/fit/tiered_optic_e2b_w4a16.json) and [finalizer](https://github.com/VILA-Lab/optic/blob/fab6a13d120ec7d9691c79f0c69fabc00e55c46d/scripts/finalize_tiered_optic.py#L258-L309) give the following independent sum.

| Tiered tensor | Byte calculation | Bytes |
|---|---:|---:|
| All token codes | 262,144 × 136 | 35,651,584 |
| Extra codes for frequent ordinary tokens | 110,411 × 34 | 3,753,974 |
| Frequent IDs | 110,411 × 4 | 441,644 |
| FP16 codebooks | 170 × 256 × 4 × 2 | 348,160 |
| INT8 decoder | 35 × 256 × 680 | 6,092,800 |
| FP16 scales and biases | 35 × 256 × 4 | 35,840 |
| Exact BF16 special rows | 24 × 35 × 256 × 2 | 430,080 |
| **Resident total** | | **46,754,082** |

Less frequent IDs share codeword zero in each extra group. Keeping special IDs exactly does not protect arbitrary rare names. For source verification, the SHA-256 of the [core builder](https://github.com/VILA-Lab/optic/blob/fab6a13d120ec7d9691c79f0c69fabc00e55c46d/builders/methods/optic.py), [default wrapper](https://github.com/VILA-Lab/optic/blob/fab6a13d120ec7d9691c79f0c69fabc00e55c46d/scripts/build_optic.py), [tiered finalizer](https://github.com/VILA-Lab/optic/blob/fab6a13d120ec7d9691c79f0c69fabc00e55c46d/scripts/finalize_tiered_optic.py) and [compact adapter](https://github.com/VILA-Lab/optic/blob/fab6a13d120ec7d9691c79f0c69fabc00e55c46d/src/ple_eval/compact_adapter.py) matched the corresponding fit and method manifests. The [tiered build wrapper](https://github.com/VILA-Lab/optic/blob/fab6a13d120ec7d9691c79f0c69fabc00e55c46d/scripts/build_tiered_optic.py) assembles a separate fit and finalization path.

## Published quality and its limits

The authors use the geometric mean of seven per-task score ratios. Each ratio is capped at one before averaging. [Equation 12](https://arxiv.org/pdf/2610.31309v1#page=13) and [Tables 12–13](https://arxiv.org/pdf/2610.31309v1#page=16) report the benchmark details. I recomputed E2B retention from the unrounded [seed-0 scores](https://github.com/VILA-Lab/optic/blob/fab6a13d120ec7d9691c79f0c69fabc00e55c46d/docs/figures/main-table.json), reproducing all four aggregates.

| E2B fit | BF16 retention | W4A16 retention |
|---|---:|---:|
| Default | 89.05% | 91.55% |
| Tiered | 90.00% | 93.00% |

| Official E2B W4A16 metric, % | Uncompressed PLE | Default | Tiered |
|---|---:|---:|---:|
| PIQA | 74.70 | 73.56 | 73.01 |
| GSM8K | 88.10 | 84.15 | 84.00 |
| GPQA Diamond | 41.79 | 30.68 | 31.69 |
| AIME 2026 | 25.00 | 30.00 | 25.00 |
| IFBench loose | 33.67 | 35.33 | 34.67 |
| InfographicVQA ANLS | 56.03 | 48.28 | 54.63 |
| MMLU-Redux | 68.10 | 61.67 | 59.47 |

The tiered result still loses 10.10 percentage points on GPQA and 8.63 points on MMLU-Redux. [Table 2](https://arxiv.org/pdf/2610.31309v1#page=6) gives 89.3–93.3% paired-bootstrap limits for the default W4A16 E2B aggregate. [Table 15](https://arxiv.org/pdf/2610.31309v1#page=18) gives 93.9% and 93.8% for default OPTIC near 20× and 40× PLE compression. Plain product quantization reaches 95.0% near 20×. Keep that baseline when testing larger tables. E4B serving speed and memory numbers cannot establish E2B CPU performance. The E2B manifests specify dense reconstruction for the quality tests.
