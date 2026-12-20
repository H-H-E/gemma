# From frozen gates to a stored token row

## 1. Model and samples

The [checkpoint](https://huggingface.co/unsloth/gemma-4-E2B-it-GGUF/tree/0314792d7f1f7e229411f620751375812bb9faf2) is a mixed-precision Q4_0 GGUF of Gemma 4 E2B IT. It has 262,144 input IDs. A row of the per-layer table has 35 blocks of 256 numbers. Each block has 176 bytes in GGML's Q5_K layout including scales. The dense table occupies exactly 1,614,807,040 bytes. Its 6,160-byte rows only enter the input side. The tied input/output vocabulary weights are independent of this table.

The 144 calibration sequences are the previous recovery study's seeded sample of [synthetic passages and instruction pairs](../recovery/synthetic/). See [prepare.py](../recovery/prepare.py). At each of 3,858 positions we recorded 35 post-GELU gates from the unmodified CPU model, before its multiplication by the per-layer input. All positions including BOS use native token IDs. The capture asserts 35 gate callbacks per batch. The fitted ID stream agreed with the original teacher-forced input sequence. There are only 755 distinct context IDs. We also use sampled embedding rows with all-one gates and the authors' 24 control IDs. All final token codes are assigned over the entire vocabulary.

## 2. The local versions of OPTIC

The exact source passages, release configurations and limitations appear in [PRIOR.md](PRIOR.md). The single-rate code follows [the authors' initializer and assignment implementation](https://github.com/VILA-Lab/optic/blob/fab6a13d120ec7d9691c79f0c69fabc00e55c46d/builders/methods/optic.py). The two-rate version follows the [E2B fit wrapper](https://github.com/VILA-Lab/optic/blob/fab6a13d120ec7d9691c79f0c69fabc00e55c46d/scripts/fit_tiered_optic.py) and its [frequency-adaptive primitives](https://github.com/VILA-Lab/optic/blob/fab6a13d120ec7d9691c79f0c69fabc00e55c46d/scripts/fit_tiered_optic_e4b.py). This is an independent CPU adaptation on an already quantized parent, with less data, less training and different storage precision.

For each layer, W is the actual 1536 × 256 projection and g is the measured gate. Holding the gate fixed, changing a row by e changes the signal before RMS normalization by W diag(g) e divided by the square root of two. Hence its squared norm averages to half the quadratic form with matrix

~~~text
M = (Wᵀ W) ⊙ E[g gᵀ].
~~~

This identity is exact for that linearized path. Changes in the gate, normalization and downstream attention are outside this calculation. It is neither a pruning safety certificate nor a language-specific decomposition.

1. [basis.py](basis.py) mixes observed second moments and all-one outer products in the proportions 786432 to 317344. Those are weights chosen from the official recipe. Only the 3,858 measured gates came from actual forward passes here. Eigenvalues are floored at one millionth of each layer's largest. A seeded sample of 15,062 distinct rows includes the calibration IDs and controls. The mean is rounded to Q5_K before centering.
2. Apply the blockwise square root of M, then use a randomized range finder with 32 oversampling columns and three applications of the covariance. Whiten back, store the transpose of the decoder in Q5_K and recompute the least-squares map against the decoded basis. Each latent column has 35 Q5_K blocks. The fit never allocates the entire FP32 vocabulary table.
3. [fit.py](fit.py) uses 25 Lloyd iterations on the sampled latent vectors. Each four-coordinate group has 256 centroids. The single-rate version uses 140 groups with greedy log-eigenvalue balancing. The tiered version has 136 contiguous groups for all rows and 34 extra groups for 110,411 high-frequency ordinary IDs. Other IDs use centroid zero in the extra groups. The codebooks themselves are Q5_K. One-byte indices address centroids. They do not change dense weight precision.
4. [assign.cpp](assign.cpp) handles full-vocabulary assignment. Let B be the decoder and A = Bᵀ M B with a ridge of 10⁻⁸ times the mean diagonal. For each token, solve for its continuous optimum z*, then sweep the discrete groups twice. With h = A(z − z*), picking centroid c for group j minimizes cᵀ Aⱼⱼ c + 2 cᵀ(hⱼ − Aⱼⱼ zⱼ). Update h after every change, skipping unavailable groups. The program checks the global quadratic error did not rise.
5. [refine_path.py](refine_path.py) alternates two blocks of 48 Adam steps with Q5_K rounding and two full reassignment sweeps each. A step uses 91 gated rows, 31 random identity-gated rows and six special rows, evaluating all 35 layers. Gradients use the frozen WᵀW matrices. Global norm clipping is one. Steps for decoder, mean and books use 0.00004, 0.0001 and 0.0003 respectively. The optimizer state resets between cycles. The calibration selector minimizes a weighted sum of relative squared errors with weights 0.7125, 0.2375 and 0.05. Both fits selected cycle 2. The last 512 gate positions were excluded from Adam sampling but included in initial gate statistics. This is a training diagnostic.
6. Q5_K protects the original storage type of floating-point model parameters in the replaced table. The representation and effective bytes per ID change substantially. The same parent, 24 mandatory rows, numerical storage type and evaluation harness apply to both controls and all hybrids. No vocabulary pruning, extra training adapter, hidden teacher, or reduced dense quantization is used.

## 3. Which exact blocks to spend bytes on

[select_rows.py](select_rows.py) uses the existing training counts, the [previous 6,144 isolated token impacts](../recovery/results/impact.csv), a spelling and script prior and the [prior mask](../recovery/recipes/bridge.json). All are applied before any benchmark scoring. The causal impacts came from the old PCA reconstruction. Transferring them to a different decoder is a heuristic. The simple frequency comparator uses the same corpora and synthetic counts with a weighted sum instead of square roots and token bonuses.

For the two layer-selective arms, keep the most highly ranked 8,192 or 4,096 rows exactly. From the top 65,536 IDs score each other token-layer pair using its decoded residual. Write v for the reference row block, e for its reconstruction error, and r for the token prior.

~~~text
u = (eᵀ M e) / (vᵀ M v + 0.05 median_i(vᵢᵀ M vᵢ))
score = r^1.7 (u + 0.005)^0.65
~~~

The median is per layer within each fixed 1,024-row candidate chunk. These exponents are heuristic. Greedily take the largest scores in descending order, charging 176 bytes per block and another 12 on first use of an ID. Stop at the last prefix under the byte cap. This does not solve the exact cost-constrained optimization problem. Whole-row restore keeps every previous bridge ID and fills the remaining slots. Micro spends only the tiered-control budget on the single-rate code with high-priority exceptions.

## 4. Exact byte accounting and execution

The source GGUF is 3,041,378,400 bytes. A lossless pack of the original occupies 2,866,684,087 and is verified against every original byte. All variants use the same frame compression of unaffected tensors. [body.py](body.py) preserves the original row zero as a sentinel plus a directory, leaving a 1,253,980,567-byte body. Every reported package includes this entire file plus one OPLE file.

| OPLE segment | Single rate | Two rates |
|---|---:|---:|
| Header | 32 | 32 |
| Q5_K mean | 6,160 | 6,160 |
| Q5_K decoder | 3,449,600 | 4,188,800 |
| Q5_K centroids | 98,560 | 119,680 |
| Base addresses | 36,700,160 | 35,651,584 |
| Active ID list and extra addresses | 0 | 4,195,618 |
| Before exact exceptions | 40,254,512 | 44,161,874 |

Each exception has a 32-bit token ID and a 64-bit mask, with selected original blocks in increasing layer order. The initial seven OPLE packages keep the full address arrays. The separate follow-up in [third/package.py](third/package.py) omits every unused address and uses implicit full-row masks. It keeps all 22,538 whole-row IDs from restore. OPLE0003 stores 239,606 base code vectors, 90,722 extra vectors with IDs, and 22,538 row IDs followed by 22,538 full rows. The compact format omits 3,993,654 bytes without affecting a used code or weight.

The [runtime](optic.hpp) reads the actual token tensor, reconstructs only those rows and overwrites the gather output before the per-layer projection. A fully exact row bypasses centroid decoding. Numerical decoder weights are expanded to FP32 in RAM. The decompressed dense model occupies a mapped in-memory file. A smaller disk image gives no guarantee of a proportionate peak memory or speed change.

The full vocabulary project-and-reassign step costs O(NDR + NGKd + NR²) for N tokens, D row width, R latent width, G groups, K centroids and d=4, per fixed number of sweeps. Per approximate token the dense decoder costs about 2DR operations, roughly ten million for single-rate and twelve million for tiered. A completely restored row only needs Q5_K unpacking. The layer selector computes per-layer quadratic forms for 65,536 rows and sorts up to 2.3 million candidate scores. Temporary training arrays and the source model are excluded from deployment bytes. They are not needed at inference.

## 5. How to challenge the result

The key controls are full-row frequency versus our priority rule with the exact same dictionary and file size, and micro versus tiered with near-identical total bytes. The large-budget spread versus default OPTIC comparison permits more memory. The two fits use different latent layouts, so that comparison cannot isolate one geometric choice. The earlier PCA model keeps its historical rank and mask. Use the independent sample and all raw outputs when interpreting rankings. No claim of formal equivalence, causal language separation or proof-based novelty follows from this study.
