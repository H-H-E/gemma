# Measurements

These compact tables transcribe the recorded runs. Displayed values are rounded. Use decimal MB and GB throughout. The storage digests identify the measured files.

| File | Unit of analysis |
|---|---|
| [storage.csv](storage.csv) | Physical file size for the same Gemma 4 E2B IT lineage. The English prototype has byte-level verification only. |
| [english.csv](english.csv) | Retained vocabulary, estimated size and coverage under the original tokenizer. Rows are mutually exclusive design options. |
| [neurons.csv](neurons.csv) | Change against the unmasked E2M checkpoint. Relative perplexity change is in percent. Accuracy change is in percentage points. |
| [contrasts.csv](contrasts.csv) | Change in Chinese mean log loss minus the equally weighted average change in five control languages, differenced between masks. |
| [context.csv](context.csv) | Eight bracketed names. Energy is normalized within layer. KL measures the distribution of the token following each name piece. |
| [chat.csv](chat.csv) | All 20 prompts and the five observed replies per prompt. The accepted strings use a vertical bar as separator. All 100 generations terminated within the 12-token cap. |

## Data recovered directly from the original reports

* [Full E2M results](stack.json) include both candidate runs, boot timings, archived byte layouts, decisions and paired outputs.
* [Group scores](stack-scores.csv), [language slices](stack-languages.csv), [paired replies](stack-replies.csv) and [runtime medians](stack-perf.csv) expose the same observations as CSV files.
* [Ten percent study](ten-percent.json) includes its languages and task evaluations.
* [Fixed-width sweep](fixed-width-grid.csv) contains 507 design points. The protection count is in thousands. The final column gives the count of passed panels out of 12.

The archived run names below are literal IDs. The first candidate was called ling. Its revision was called safe. These are experiment labels. The second evaluation used different prompts. Comparing the two cohort scores directly does not isolate the effect of the revision.

## Coverage denominators

| Panel | Original tokens | Complete texts |
|---|---:|---:|
| English PUD | 23,389 | 1,000 |
| Names with diacritics | 321 | 20 |
| Non-Latin names | 310 | 20 |
| Code | 319 | 20 |
| Math | 326 | 20 |

The English study counts complete input texts with zero omitted pieces. It excludes added chat tokens. Retaining all original input pieces leaves output normalization and decoding quality untested. The four constructed panels are diagnostics.

## Ablation labels

The PUD rows use zh, ja, en, ar, fr and ko. The remaining rows represent eight Simplified Chinese sentences (hans), eight matched Traditional versions (hant), eight English sentences containing names in Han characters (mix) and their Latin transcriptions (latin). The latter four panels were written for the study.

All 1,583 next-token targets per arm are conditional on the original prefixes. Each arm reuses the same reference and positions. The 95% intervals resample paired sentence indices as clusters, with 10,000 draws at seed 19126. They condition on the one model and fixed masks. Results use a single random control draw. See the [experiment notes](../docs/neurons.md).
