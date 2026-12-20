# Verification record

The experimental code and the audit code were written separately. They ran in the same cloud environment and on the same inference logs. This is an independent arithmetic, layout and implementation check. Independent model training and an external reproduction remain outstanding.

## Model and intervention

* The original SHA-256 was 31d3a3c630d4e71a7416498c42660dd3805066948acaec76a47e1ffac7010132. The supplied PCA cache has SHA-256 0ca6f32c44cf5641b06b488f250f4027683f31c56ee7f59e620710a13de83212.
* The construction pipeline ran a separate streaming GGUF verifier over each altered model before encoding and compared each decoded E2C with its input, including direct regions and all 816 tail frames. The original E2C control decoded exactly to all 3,041,378,400 source bytes. These checks establish that packaging adds no further loss. They do not make the PCA approximation lossless.
* An independent parser loaded the original tokenizer, training priors and stored masks. The five allocation masks, ranked candidate list, first 5,123 selections, stable tie order and 835 differences in each direction were reproduced. The follow-up verifier separately reconstructed all 3,552 additions. Approximate and exact sets were never selected from the unseen prompts.
* The impact scanner isolated sequences in the shared KV buffer. The auditor checked the pinned llama.cpp sequence and logit ordering. All 6,144 KL records satisfied the necessary binary-event lower bounds. A repeat on 96 IDs with a different batch size changed six KL values, with mean absolute change 0.00468, maximum 0.35442, one teacher winner flip and zero student winner flips. Substituting these repeats left the top 5,123 set unchanged. The full 35-block control matched the reference on all 96 records.

## Scoring and adapters

[The main checker](check_outcomes.py) reconstructed byte counts, exact IDs, target loss and stopped responses from the CSVs. It checked all individual panels, the pooled summaries, access to the same tokens, calibration-only row selection and the primary candidate chosen before inspection. [The separate follow-up](check_bridge.py) covers the matched-format budget and third panel. The [frozen file list](results/frozen.json) covers the primary recipes, inputs, selection tables and main model code. It does not pin every executable or analysis utility. The release archive additionally hashes the project files.

[The specialist checker](check_special.py) decoded the Q4_K factors using a separate implementation and recalculated training and validation proxy metrics. It replayed the four logit corrections from stored first-token states, checked the model's softcap, factor sizes and vocabulary IDs, and independently counted lost successes, gains and recoveries. Maximum logit error was below 0.000001 on the recorded lean-model runs. No response changed on the 64 unrelated chat prompts under either specialist. Baseline accuracy was only 4/16 on the harder interference controls. Equal counts there provide little evidence for general safety.

The [transfer check](check_transfer.py) matched all 144 first-answer score corrections to within 0.000001 and verified every paired cell. The 32 unadapted replies on the third panel were byte-identical under the three- and six-thread paths. Bootstrap intervals were outside the independent recalculation.

These are the full checks after a compatible local build and run. The offline audit omits checks that require base weights or ephemeral captures. The original captures are not part of the portable archive.

~~~bash
source init.sh
python -B check_outcomes.py dev blind1 blind2 --packages --source "$BASE/Q4_0.gguf"
python -B check_bridge.py --source "$BASE/Q4_0.gguf"
python -B check_special.py --source "$BASE/Q4_0.gguf" --hidden
python -B check_transfer.py --hidden
~~~

## Limits

The likelihood panels are small and partly formulaic. English PUD contributed to a prior tokenizer coverage analysis, while the new questions and authored texts were independently generated. This is no substitute for a broad external benchmark. Multiple numerical operations depend on CPU kernels and batch geometry. The bootstrap intervals are descriptive. Manual clock times and peak memory readings across overlapping jobs should not be used to claim speedups. Use the dedicated sequential CPU check for that limited comparison. No Mac, CUDA, mobile, long-context, energy or full multilingual claims were tested here.
