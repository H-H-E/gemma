# Evaluation lock · 20 December 2026

This is an internal selection record, with no external registration. The task and stress builders were separated from fitting. The reference, earlier model and local single-rate control began producing predictions before the choice of primary candidate. No test scores or model answers were used to make that choice. No gold labels enter either inference binary. The primary lock was written after evaluating five development configurations, before scoring any test predictions. Timing files and completion counts may be read throughout.

## Decision

Use **spread** as the primary. It had the lowest total development loss and the smallest loss increase on name passages among five candidates. It restores whole rows and selected high-error layers within half the original packed size. The pre-existing synthetic development set contains 40 texts, 827 teacher-forced targets. Its names, code, arithmetic and general strata each have ten examples. Relative to original total cross-entropy, spread scored −0.636%, restore −0.267%, small +0.530%, frequency +0.907% and single-rate +2.214%. These are tuning data.

| Arm | Purpose |
|---|---|
| ref | Unmodified mixed Q4_0 GGUF. Count the losslessly packed, byte-verified original for storage. |
| bridge | Previous Q5_K PCA and 21,984 protected tokens. |
| optic | CPU refit of single-rate OPTIC with 24 exact controls. |
| tiered | CPU refit of two-rate OPTIC, 136 + 34 groups for 110,411 ordinary IDs, 24 exact controls. |
| frequency | Same dictionary as optic, extra whole rows by pooled counts. |
| restore | Same as frequency with our prior spelling, impact and script policy. |
| spread | Primary, same total storage budget with selected layers. |
| small | Secondary, layer allocation under a 47.5% retained-byte ceiling. |
| micro | Secondary, whole rows only up to the actual tiered byte count. |

The single-rate and two-rate controls are local adaptations. The published evaluation and official E2B artifacts cannot be equated to these runs. First compare spread with both controls and frequency. Then compare micro with tiered under the smaller byte ceiling. Other comparisons are descriptive. Preserve all results, even if a different arm wins. Any later tuning needs fresh confirmatory data.

## Endpoints

1. Deployment cost includes the complete E2C body, sidecar header, codes, dictionaries, sorted indices, block masks, and every restored byte. Model format only, shared engine excluded. The original E2C is 2,866,684,087 bytes. A saving of at least half requires no more than 1,433,342,043. Compare the underlying GGUF separately. Every stored numerical PLE weight uses Q5_K, all other weight types are unchanged. Byte-valued code indices are addresses.
2. The primary capability metric is the geometric mean over four tasks of the smaller of one and model accuracy divided by reference accuracy, reported as a percentage. No chance correction. If a reference has zero correct, report undefined. Report raw accuracy, paired wins and losses, and the share of the original correct responses still correct. The target is ≥90% capped retention. An observed win requires strictly greater capped retention than both local OPTIC controls. These controls are allowed to be smaller. Explicitly disclose all storage differences.
3. Use complete 40-item balanced slices per task. No early stopping or choice of best prefix. For uncertainty, paired resampling within tasks with 20,000 draws, seed 9683. Report percentile 95% intervals and exact two-sided paired sign tests on raw correct vs incorrect flips. Treat any positive point gap with an interval crossing zero as inconclusive. There is no claim of broad benchmark superiority from these slices.
4. Use 24 blind texts for total bits per UTF-8 byte and paired teacher-forced comparisons, plus 32 blind greedy generations. A generation passes only with termination within the cap and exact case-sensitive string equality after trimming outer whitespace. Report gains and regressions separately. Stress metrics cannot rescue a primary endpoint failure.
5. All arms use identical sequence boundaries, accepted choices, BOS and turn formatting. The 160 questions have 9,596 input tokens with wrappers. Do not substitute batched timing for single-user speed. Overlapping runs can contend for CPU. Measure representative serial prompts again in an isolated sequence for speed comparisons.

These are text-only samples of short problems. They do not cover the full OPTIC suite or establish broad equivalence, multilingual preservation or a deployment speedup.
