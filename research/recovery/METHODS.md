# Allocation, recovery and evaluation

## What gets removed

The [pinned reference and runtime](../compact/NOTICE.md) contain 601 tensors. The only stored model tensor with removed elements is the per-layer token embedding table, abbreviated PLE. It is separate from Gemma's main input and output embedding. For each of 262,144 IDs the original holds 35 blocks of 256 channels. The other 600 tensors stay byte-identical in each underlying model. The tied projection and tokenizer remain complete, including controls and byte fallback. An approximated token has one Q5_K code, decoded using the shared Q5_K mean and 8,960 by 256 basis fitted in the [preceding experiment](../compact/pca.py). A code costs 176 bytes. Each restoration replaces that code with the original 6,160 bytes.

The directory and basis are embedded in the modified GGUF header. The runnable E2C file stores the updated header and PLE literally plus a losslessly encoded remainder. The measured E2C overhead and dense savings cancel identically for all original and modified packages. Compare E2C with E2C for deployment bytes and GGUF with GGUF for structural reduction. A package divided by the raw download mixes two sources of savings. The archive in [codec](codec) is an additional transport test with different runtime requirements.

## Which rows to restore

The earlier seed model stores 31,389 original rows. For tokens with approximated rows form a training prior

$$
p_i=\sqrt{w_i+4e_i}+2.5\sqrt{c_i}+\sqrt{3\cdot10^6 u_i}.
$$

Here the sources are WikiText training counts, English EWT training counts, aggregate Python code counts, and the English wordfreq token prior. Take the 6,144 most frequent previously compressed IDs under this score. For each ID, evaluate the original model on BOS followed by that token, then intervene only on that token's per-layer input. The damage estimate is the full forward KL divergence between the two next-token distributions, in nats. Shared BOS and isolated sequence IDs amortize the CPU workload. With $m$ candidate tokens, vocabulary $V$ and batch size $b$, work is two forward passes per token plus $O(mV)$ probability arithmetic. Scoring workspace scales as $O(bV)$. This is a local causal test under one context. It cannot establish token importance across other prompts.

| Allocation | Rule |
|---|---|
| Old | Use the preceding Unicode-aware 31,389-row mask. |
| Frequency | Add the first 5,123 shortlisted IDs. |
| Impact | Add the 5,123 largest individual forward KL estimates from the same shortlist. |
| Adaptive | Allocate 36,512 rows from scratch using the training prior, short-fragment bonus, capped synthetic counts, mandatory controls and Latin singletons. Multiply measured candidates by a clipped power of median-normalized KL. |
| Script | Extend adaptive selection to short non-ASCII fragments and whitespace-prefixed single characters. Protect alphabetic and other singletons below U+2000. |
| Lean | Take 18,432 rows using the adaptive rule. |
| Bridge | In the separate follow-up keep all lean rows and add 3,552 script rows ranked by traffic, spelling length and combining marks. |

All tie breaks and constants are in [build.py](build.py) and [refine.py](refine.py). Only the frequency versus impact comparison cleanly isolates KL. There is no matched run that removes just KL from the script rule. A gain there cannot be attributed to the mathematical inspiration alone.

In the layer experiment 96 evenly spaced shortlisted tokens received different subsets of their original blocks. Restoring the last 24 blocks gave mean KL 0.376 versus 0.560 for the first 24. The baseline with all blocks approximated gave 1.275. Restoring every block returned exactly zero. This diagnostic does not measure how much memory a noncontiguous implementation would save.

## Synthetic training and low-rank heads

[Calibration](synthetic/README.md) uses 2,000 labeled or narrative texts and 160 chat examples. Generate aggregate traffic on all of them. For the general adapter use a deterministic balanced subsample of 72 texts and 72 chat examples, 3,858 next-token positions. Distill from the original's post-normalization activations on the identical input IDs. Ground-truth answers in training chat examples are teacher-forced. Original model activations can still reflect teacher errors.

### General rank-16 update

With rows of $X$ equal to final hidden states of the lean model and $Y=H_{original}-X$, use column scaling $D_{jj}=\sqrt{\operatorname{mean}(X_j^2)+0.01}$ and $Z=XD^{-1}$. Solve the reduced-rank ridge problem

$$
\min_{\mathrm{rank}(C)\le r}\|Z C-Y\|_F^2 + n\lambda\|C\|_F^2.
$$

Set $P=(Z^\top Z+n\lambda I)^{-1} Z^\top Y$ and let $V_r$ be the leading eigenvectors of $Y^\top Z P$. The solution $C=P V_r V_r^\top$ yields factors $A=(D^{-1}P V_r)^\top$ and $B=V_r^\top$. Completing the square and truncating the singular values of the whitened target gives this solution. The float objective has an exact solution. Quantizing the factors changes it. Both factors use the original head's Q4_K format. At inference the runner replaces $h$ with $h+gB^\top Ah$ for column states. In real arithmetic the effective head update is $g W B^\top A$, of rank at most $r$. Quantized matrix multiplication adds rounding. The input embedding is unchanged.

Use documents whose index modulo five equals one to select a rank from 4, 16, 32 and 64, ridge coefficient from 0.01 through 100 on a log grid, and a scalar gain fitted to the validation residuals. Refit on all 144 documents. The 5.8% validation reduction is a selection statistic. The 42.6% training improvement is in-sample. Only the separate runs test generalization. Computation uses $O(nd^2+d^3)$ operations at $d=1536$ without a full model Jacobian. The 27,664-byte adapter includes its header and gain.

### Syllable-count specialists

The observed development failure motivated a narrow supervised repair with a [CMUdict-checked training set](specialist/README.md). All retained pronunciations must agree on syllable count. Use 64 training words and 16 validation words balanced among one to four syllables. The [replication](specialist/replication/README.md) uses new words and templates. No gradients flow through the transformer.

Let $S$ select four output rows for the single-token labels one, two, three and four. Fit $A$ of shape 4 by 1,536. At the **first answer token on every prompt**, add $S A h$ to pre-softcap logits. $S$ is a fixed one-hot column matrix with one row per vocabulary token. This is a constrained rank-at-most-four update to the output head. It is a specialized low-rank adapter with fixed output directions. The implementation inverts the model's known softcap on four scores, adds the correction, reapplies the cap, and leaves the other logits unchanged. Later tokens use the unmodified next-token rule. No task router is used. No model-wide perplexity improvement is inferred from it.

For optimization use the four candidate logits plus the largest competing score as a fifth class. This is a proxy for the full softmax. Penalize squared coefficients and optionally squared score shifts on 72 general synthetic first-answer states. Solve in the span of the training and preservation inputs using L-BFGS, then quantize four rows to Q4_K. Each candidate uses 3,456 bytes of learned factors and a 24-byte header with the four token IDs. The primary update breaks validation-accuracy ties by proxy loss. The guarded variant prioritizes smaller score shifts. These are two alternative heads. They are never summed. Cost per corrected prompt is four dot products plus the usual decoding. Details are in [special_fit.py](special_fit.py), [special.cpp](special.cpp) and the [factor checks](check_special.py).

## Scoring and uncertainty

Compare UTF-8 bits per byte on identical text and tokenization, including the first token predicted from BOS. Divide summed negative log likelihood by natural log of two and total UTF-8 bytes. The relative delta is the ratio of aggregate losses minus one. A paired percentile bootstrap resamples documents with replacement 5,000 times using seed 575. Template and corpus correlations limit interpretation. Point thresholds are empirical engineering criteria. A confidence interval extending beyond a margin remains a warning even when the point estimate passes.

Chat requires exact, case-sensitive equality after trimming surrounding whitespace and an actual end marker within the 16-token loop. Failure to stop counts as incorrect. Track gains and lost baseline successes separately. The two-sided exact McNemar calculation uses discordant pairs. It is descriptive for prompts clustered by template. The primary 96-word comparison was specified after seeing the smaller pilot and before seeing replication outcomes. The experiment locks are internal file hashes. They do not establish external preregistration or time priority.

An exact-history diagnostic checks positions whose entire input prefix uses only retained original rows. Identical weights on that path imply identical outputs given deterministic execution with the same kernels and batch layout. The [observed check](results/exposure.csv) compares top choices and target loss. It does not certify an unseen continuation after it reaches a compressed row. Output adapters also invalidate this simple unchanged-path argument.

## Precedents and scope

[LoRA](https://arxiv.org/abs/2106.09685) introduced low-rank adaptation. [LLM-Pruner](https://arxiv.org/abs/2305.11627) and [Recover-LoRA](https://arxiv.org/abs/2510.08600) provide relevant pruning or compression recovery precedents. See the previous [literature notes](../compact/PRIOR_ART.md) for vocabulary pruning, lookup tables and compression baselines. We have not reproduced those papers' training budgets. These experiments use distributional sensitivity, PCA, reduced-rank ridge regression and supervised residual logits. They provide no evidence that an arithmetic-geometry theorem improves pruning.
