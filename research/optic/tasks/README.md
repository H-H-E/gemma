# Short public QA panel

Each model gets the same 160 questions, with a choice between two or four single-letter answers. An independent worker selected the questions before scoring any model. These public benchmarks may have been present in pretraining. Results characterize this short, balanced subset only.

| Key | Source and split | Eligible ≤70 tokens | Selected | Prompt tokens | License stated by source |
|---|---|---:|---:|---:|---|
| piqa | [Bisk et al., PIQA](https://yonatanbisk.com/piqa/), original dev archive | 1,302 | 40 | 1,633 | [AFL 3.0](https://opensource.org/license/AFL-3.0) |
| mmlu_redux | [Gema et al., MMLU-Redux 2.0](https://huggingface.co/datasets/edinburgh-dawg/mmlu-redux-2.0), 12 subject files | 500 | 40 | 2,002 | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| arc_challenge | [Clark et al., AI2 ARC](https://huggingface.co/datasets/allenai/ai2_arc), Challenge test | 764 | 40 | 2,149 | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) |
| boolq | [Clark et al., BoolQ](https://huggingface.co/datasets/google/boolq), validation | 254 | 40 | 2,372 | [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/) |

The public files contain identifiers, source versions, checksums, and reconstruction code. Keep downloaded archives, excerpts, and the local generated test file outside distributed packages. Dataset terms and underlying attribution requirements continue to apply, including those of Wikipedia passages. The license column reports the author's site for PIQA and the dataset cards for the remaining sources.

## Reproduce

Run these commands from this directory. The index check needs Python only. Regeneration uses standard public downloads pinned by SHA-256 and PyArrow. An existing matching cache works offline. The tokenizer is optional for reconstructing the frozen examples.

~~~bash
python -B validate.py
python -m pip install pyarrow==26.0.1
python -B prepare.py
python -B validate.py
~~~

To repeat the complete ranking and raw token count check, point to the vocabulary-only executable built from the [compact helper](../../compact/tokenize.cpp) and the original Q4_0 GGUF. The helper loads the tokenizer only. The --freeze flag is exclusively for the original creator and refuses to replace a frozen index.

~~~bash
python -B prepare.py --tokenize ../../compact/work/tokenize --gguf "$BASE/Q4_0.gguf"
~~~

The resulting test.tsv is UTF-8, with literal tabs, a single line per question, and the columns task, id, prompt, gold. The answer-free runner input can be generated with python -B ../mcq.py. Pass --per-task 16 or --per-task 32 for shorter runs. Take prefixes within each task. Never use this panel for calibration or selecting token rows.

## Sampling and scoring

1. Read the pinned source files in their original order. The index's row number is zero-based within the given source. Its source field records the original PIQA or ARC ID, Redux subject, or BoolQ split.
2. In MMLU-Redux, rank all 57 subject names by SHA-256 of the UTF-8 string formed by prefixing each with `optic-public-v1:`. Take the first 12. Use four-choice records marked `ok` only. This excludes disputed annotations. ARC requires source labels A through D in that order. PIQA takes the two solutions in order. BoolQ gives the entire passage and question, mapping yes to A and no to B.
3. Normalize whitespace to single spaces, retain choice order, add letter markers and the same short answer instruction, and reject duplicates, empty fields or non-round-tripping text. Prompt length includes options and instruction, excludes BOS and chat markers. All four tasks met the preselected cap of 70 raw Gemma tokens. No inputs were truncated.
4. Within each task and correct letter, order by SHA-256 of `seed|task|sample|id` with seed `optic-qa-20261220-v1`. Interleave one example per letter per cycle, ordering letters by SHA-256 of `seed|task|cycle|i|letter`, with cycles starting at zero. Use 40 examples per task. Any prefix ending at 16, 32 or 40 is exactly balanced. Gold labels affect stratification only. No model outputs enter sampling.
5. Use one user turn, no demonstrations, and the largest next-token logit among the allowed letters. Scores measure restricted-choice accuracy. The 16, 32 and 40 item prefixes overlap and do not count as independent replications. Long items and multimodal or open-ended tasks are outside this screen.

The [OPTIC repository](https://github.com/VILA-Lab/optic) and [evaluation guide](https://github.com/VILA-Lab/optic/blob/main/docs/evaluation.md) describe a seven-task evaluation using vLLM. This slice shares the PIQA and MMLU-Redux benchmark families, adds ARC-Challenge and BoolQ, and omits GSM8K, GPQA Diamond, AIME 2026, IFBench and InfographicVQA. Its prompt, label distribution, short-input filter, CPU runtime and scoring differ. Do not interpret aggregate accuracy here as the published seven-task geometric mean retention.
