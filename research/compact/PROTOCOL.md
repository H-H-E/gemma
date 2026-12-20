# Fixed-bit English experiment

Use the same original GGUF, CPU runtime, prompt formatting, and greedy decoding throughout. Only the tokenizer and rows in the two vocabulary-indexed tensors may change. No evaluation prompts or answers enter the ranking. Build masks from WikiText-2 raw training and English EWT training counts, vocabulary and merge metadata. Screen on EWT dev. Compare frequency and a merge-aware selection at equal ID budgets. Try 49,152, 65,536, 81,920, 98,304 and 114,688 IDs. Also investigate smaller budgets if practical.

Freeze the masks before reviewing PUD, held text, chat or model losses. Measure all 1,000 PUD texts for segmentation. Score all 48 holdout texts plus 40 PUD sentences at zero-based offsets 12, 37, ... 987. Include the first token given BOS. No EOS loss. Measure pooled UTF-8 bits per byte (BPB), separately for the four text categories and PUD. A different vocabulary changes the softmax normalizer and makes perplexity incomparable. Require exact round trips on evaluated text. Require at most 1% relative increase in pooled BPB and at most 2% on each subset. Require no previously correct chat answer lost, with exact match after stripping surrounding whitespace only, max 16 output tokens and a stop token. Show answer changes separately. A small screen passing cannot establish general equivalence. Identify any tradeoffs and the smallest passing tested file. Record further adaptively chosen points as exploratory.

Log timings and peak process RSS on Linux. For three warm runs force 32 steps after the same prompt, ignoring stop tokens during this timing probe only. Throughput is 31 further steps after the first response. Do not infer on-device or power savings. Include actual file bytes and hashes. Use the prior English archive only for size context because it used different tensor transformations and had no completed quality evaluation.

EWT development screen selected the family policy at the three smallest budgets and at 96 and 112 Ki IDs. Compare pure frequency on exactly 80 Ki and use the other policies as tokenizer controls. One Ki means 1,024 IDs. Model runs can be sequenced independently. Stop shrinking when the two smallest budgets clearly fail if compute is limited. Each candidate uses a single full-vocabulary reference run.

## Follow-up after reviewing vocabulary failures

This exploratory round keeps every original token, merge, tied embedding and output class. Remove infrequent rows only in the per-layer embedding (PLE), routing all missing rows to one shared zero vector. Select using training counts plus a spelling prior, with no direct holdout features. Compare 32, 64 and 16 Ki raw PLE rows. Use the same screen. Author a fresh independent confirmation set before choosing a finalist. Re-evaluate that one model and the original on 48 new passages and 24 chat prompts plus 40 additional PUD sentences, indices 5, 30, ... 980. These use the same thresholds. Keep all original suite results visible. Distinguish this custom reader from stock vocabulary cuts.

## Low-rank fallback experiment

Also test keeping a short token-specific code in place of each omitted row. Fit a rank-256 PCA basis on an ID sample selected without prompts from the same quantized PLE table. Save the mean, basis and all codes in the table's original Q5_K format. Preserve the full output vocabulary and a frequency-selected exact subset. Test 16 Ki and a smaller exact subset if feasible. Compare to zero at equal exact-row counts and compare final bytes separately. Confirm the smallest candidate passing the initial quality screen using one fresh run on the second panel. A failure on confirmation stands.

Block experiment tags use a prefix length after the number of exact rows in Ki. A zero tail is marked z and a PCA tail p. A g suffix prioritizes single characters and short ASCII and syntax pieces. We add this heuristic after observing elevated aggregate code and name losses. Test matched 16 Ki PCA against zero, a minimum of four original layers with zero tail for underrepresented tokens, and full-row protection for short spelling and syntax tokens. This is exploratory on the first panel. Use the fresh confirmation panel only once.

Additional coverage experiments use a mixture of prior English lexical frequencies, the two training corpora, spelling heuristics and frequency in a fixed list of Python 3.12.16 standard library sources. Rank without any prompt text. Try 64 Ki and 96 Ki exact rows, then an intermediate or smaller point as guided by panel 1. A final lossless transport layer is evaluated separately.

After 16 Ki PCA reduced the original screen's loss delta to 0.41%, prioritize adding exact rows to the PCA approach. Compare p_32_0 (more frequent IDs), pm_48_0 (mixed prior), and a smaller pu candidate (frequency plus Unicode singleton protection). The mixed zero control at the same budget isolates the influence of the shared basis. Report any changes to the exploratory schedule.

The 8 Ki Unicode supplement exceeded the code limit. Test an intermediate 12 Ki supplement and the 32 Ki mixed prior before locking a winner. Choose the minimum-physical-size first-panel pass, even if another candidate has lower loss. Run the zero ablation against the selected exact rows at the end.

## Controls for the locked model

Once the candidate was fixed, schedule a deletion ablation with its exact ID list, and a second control assigning only the fitted mean vector to every other ID. These controls use the original screening panel. They cannot alter the choice, the rules or the confirmation outcome.

## Restricted workload and safer open model

The locked compact file failed the second panel. Leave this result intact. A third bank tests two distinct questions with one new original comparison. Use another 40 PUD texts (offset 20 modulo 25), 48 independent passages, 24 prompts and separate answer file. The open candidate pm_64_0 uses only the previously defined mixture, 65,536 original rows and PCA codes elsewhere. Run it once, with no ranking changes or adjustments after seeing bank data. Its score is a new test and cannot reverse the earlier failure.

For a separate input-conditioned deployment, allow the prompt compiler to see the passage and prompt text, never generated responses, answers, logits, or the open-model results. Include all observed input IDs, their word-initial spelling variants, bytes and controls, plus a fixed reserve of 8,192 training-ranked tokens. The timed seed prompt is included as input. An unsupported continuation must halt before the token is consumed. Count any resulting chat as a failure. No open-domain quality claim follows from this restricted test. Compare exposed positions, actual file bytes and direct CPU generation with the original.

## Paired diagnostics after the bank test

For direct comparison on identical inputs, also run the 65,536-row model on the previously failed confirmation panel and the 31,389-row model on the bank. Use the lossless container and the existing references. These are post hoc diagnostics. The original choice, the independent confirmation failure and the initial set of scores stay fixed. Do not select another model by these results.

## Repair by replay

Seven bank replies stopped at omitted tokens. Add exactly the first missing ID per affected user request, ignoring the synthetic timing probe and without consulting the answer key. Repack once. Compare the same recorded prompts against the same original baseline. This tests a fixed trace and is excluded from all held-out comparisons.
