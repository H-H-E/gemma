# Independent OPTIC checks

Run `python -B independent.py` in the study directory with Python 3.10 or later. The program uses only the standard library. It reads the nine completed triples under results/raw, results/labels.csv, the public benchmark index, the authored stress data, recipes, packed sizes, and the previous study's reference and bridge records. No checkpoint or network is required. Its JSON goes to standard output. A discrepancy in any deterministic summary field raises an error.

For a running experiment, `python -B independent.py --live` reads completed triples in work and uses the locally reconstructed tasks/test.tsv. It reports unfinished models explicitly and skips comparisons against the final table. It also compares the byte totals with local sidecar and body file lengths for complete arms. The two modes address the original 160-question panel only.

The verifier independently checks the following.

- Frozen file checksums, keyed task order, balanced answer labels, wrapper token counts, and batch boundaries.
- Restricted letter predictions recomputed from stored logits. Choice NLL normalizes only over the permitted letters. Letter changes also include switches between two incorrect choices.
- Each task's correct count, capped geometric retention, overall accuracy, raw correct-count ratio, reference successes retained, and paired gains and losses.
- Exact case-sensitive answers with only outer whitespace trimmed and an observed stop. Teacher-forced token sequences must match the reference. Total bits are divided by the original UTF-8 passage bytes, excluding separators and wrappers.
- Storage reconstructed from Q5_K block sizes, codebook dimensions, address widths, index records, and mask popcounts. This check uses the recorded packed reference and body sizes. Binary identity is a separate payload audit.

The summary comparison excludes the precise resampling endpoints. Add `--resample` to compute a separate paired percentile interval using 20,000 draws with Python's random generator seeded with 9683. Each resampled question index is shared across all models within its task. The random stream can differ from the primary analysis. The audit also reports the exact two-sided binomial probability for each model's discordant correct/incorrect pairs against the uncompressed reference. These comparisons are descriptive and do not replace paired comparisons between compressed arms.

This procedure recomputes results from the saved logs. It cannot authenticate model execution, rule out benchmark exposure in pretraining, or establish equivalence outside the sampled questions.

## Replication and follow-up

The companion `independent_panels.py` checks all 480 public-panel source IDs and normalized prompt hashes, recomputes restricted predictions from the raw logits, and checks the second, pooled and third-panel scores and paired comparisons. Its [saved result](results/panels_audit.json) covers all three indexes. It checks interval bounds. The original NumPy bootstrap is rerun separately by `verify.sh`. The unadjusted preservation analysis is exploratory.

The separate [payload audit](results/payload_audit.json) inspected all 2,772,057 restored Q5_K blocks of the first seven packages against the source. The [follow-up equivalence test](results/third/equivalence.json) compares the new package against those already audited weights. The loader uses the original reconstruction routine. The numerical cross-check compares 744 sample rows across seven packages and another 256 for the follow-up.
