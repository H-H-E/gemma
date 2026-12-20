# OPTIC with selective restoration on Gemma 4 E2B IT

[Results and limitations](../../docs/optic.md) · [Locked comparison](PROTOCOL.md) · [Second panel](CONFIRM.md) · [OPTIC sources](PRIOR.md) · [12B feasibility](TWELVE.md)

This directory runs two CPU adaptations of OPTIC and six hybrids on the text-only E2B checkpoint. It also evaluates the unmodified model and the previous PCA build. The original source, tokenizer and all 600 tensors outside the per-layer embedding table are unchanged. The shared E2C body is unusable on its own. Each hybrid requires exactly one OPLE sidecar, which is included in all size claims.

The separate [third-panel follow-up](third/PLAN.md) keeps the single-rate restore model’s exact row IDs and changes its decoder to the two-rate configuration. It removes unused addresses for each restored row. The primary results cover the original two panels.

## Reproduction levels

### 1. Verify scores offline

From this directory in the published snapshot, use Python 3.12. No network or model required. The independent checker needs only the standard library. The full offline replay uses NumPy.

~~~bash
python -B independent.py
python -m pip install numpy==2.3.5
bash verify.sh
~~~

The checker reconstructs letter choices from logits, checks the task counts and per-example pairing, and recomputes exact matches and text loss from saved outputs. The offline replay verifies all three panels, the published snapshots and paired intervals. This establishes arithmetic consistency. Rerunning inference is a separate test.

### 2. Run a compressed model

Use a Linux x86-64 CPU machine with 4 KiB pages, GCC with C++17 and OpenMP, CMake, Ninja, curl and Python 3.12. Set aside roughly 10 GB free disk for one rebuild, or 18 GB for a complete reproduction. A full source download is 3,041,378,400 bytes. All scoring here was on a cloud CPU. This custom loader has no Metal, MLX or CUDA implementation.

The accompanying research ZIP carries the two learned dictionaries as private binary caches, along with the earlier PCA cache. The Git repository has code and recipes only. If using Git alone, first follow step 3 in a fresh checkout.

~~~bash
cd research/optic
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r ../recovery/requirements.txt
bash bootstrap.sh spread
source init.sh
printf '%s\n' 'What is the capital of Canada? Answer with only the name.' | python -B demo.py spread
~~~

To reuse an existing pinned model directory, export BASE as its absolute path before the commands. The common setup builds the reader and the kernels from the pinned llama.cpp checkout. The demo is the scored greedy decoder with one independent prompt per line, up to 256 input tokens including template and 16 generated tokens. The stopped field tells you whether it hit a stop token. It is a short diagnostic, not a general-purpose chat UI. The runner can use the two generated model files without the source GGUF, training data or dictionary cache. Keep the reader libraries and runtime executable.

| Tag | Rebuild with | Contents |
|---|---|---|
| spread | bootstrap.sh spread | Primary selected-layer model |
| tier_restore | bootstrap.sh tier_restore | Two-rate follow-up, 22,538 restored rows |
| restore | bootstrap.sh restore | Spelling and impact rules, full rows |
| small | bootstrap.sh small | Layer selection, 52.5% saving |
| micro | bootstrap.sh micro | 657 exact rows, tiered-sized budget |
| frequency | bootstrap.sh frequency | Whole rows ranked by pooled counts |
| optic | bootstrap.sh optic | Single rate, 24 exact controls |
| tiered | bootstrap.sh tiered | Two rates, 24 exact controls |
| bridge | bootstrap.sh bridge | Earlier PCA, run from [recovery](../recovery/README.md) |
| ref | bootstrap.sh ref | Lossless E2C control for speed comparisons |

To verify the reconstructed binary payloads of the seven OPLE models, build all seven and invoke the following.

~~~bash
bash bootstrap.sh optic tiered frequency restore spread small micro
source init.sh
python -B verify_payload.py
python -B rows.py
~~~

### 3. Refit or rerun

Use a separate clean copy for experiments. Training, scoring and timing commands overwrite local recipes and result tables. To preserve the original records, keep a second copy. The recomputed floating-point bases and group assignments may differ across processors, compilers and BLAS versions. Use the measured caches for byte reproduction. A new fit is a scientific replication with its own digests. The byte checker intentionally pins the published caches.

~~~bash
# Fresh Git copy, from research/optic, with the packages from step 2 installed.
bash train.sh
~~~

The training script uses the published prior recovery masks, token impacts and aggregate code counts. It rebuilds training frequencies, generates the synthetic training input, captures gates from real inference and fits both dictionaries. It recreates the new restoration masks. The earlier [recovery directory](../recovery/README.md) and [compact study](../compact/README.md) document how to regenerate the priors. The first seven OPLE models use formats OPLE0001 and OPLE0002. The additional OPLE0003 model is constructed by the separate [follow-up script](third/run.sh). Its loader is compiled against the exact same scoring sources. The CPU schedule values are in [METHOD.md](METHOD.md). Do not confuse these fits with the authors' inaccessible E2B NPZs.

Use a fresh unpacked research ZIP for a full rerun with the original caches.

~~~bash
bash reproduce.sh
~~~

A fresh fit can be scored directly with evaluate.sh after fetching the task data and building the reference and previous model. Store any new digests in a separate run record. The published checks must remain pinned to the original snapshot. The full audit checks the measured sidecars against their own source and recipe. To rebuild the 12B metadata-only calculation separately, run `python -B inspect_12b.py`. This uses a bounded 16 MiB range request.

## Where the evidence lives

- [Training trace](results/fit.json) and [two-rate trace](results/tier_fit.json) record changes in gate-weighted reconstruction error. [Development losses](results/dev.csv) were used for model selection.
- [Task definitions](tasks/README.md), [public panel identifiers](tasks/index.tsv), [second panel identifiers](tasks/replication.tsv) and [independent stress tests](stress/README.md) specify the evaluation. The public datasets are obtained from their sources, with pinned hashes. The repository includes derived labels and predictions, not the public question texts.
- [First-panel predictions](results/raw/), [summary](results/summary.csv), [categories](results/strata.csv), [paired changes](results/pairs.csv), [failed and recovered items](results/flips.csv), [second-panel predictions](results/second/) and [replication estimates](results/replication.csv) allow offline checks.
- [Payload verification](results/payload_audit.json), [decoder cross-check](results/decoder.csv), [independent score audit](results/independent.json), [raw CPU measurements](results/speed.csv) and [summary](results/hardware.csv).

- [Follow-up results](results/third/summary.csv), [comparisons](results/third/pairs.csv) and [equivalence check](results/third/equivalence.json) cover the third disjoint panel. [Preservation](results/preservation.csv) splits reference successes from reference failures on the first two panels.

## Provenance

The source model, processor and runtime are covered by the [original notice](../compact/NOTICE.md), [model license](../compact/runtime/LICENSE.model) and [llama.cpp license](../compact/runtime/LICENSE.llama). Any fitted dictionaries and rebuilt models are modified derivatives. Our CPU implementation is independently written from the cited algorithms. See [PRIOR.md](PRIOR.md) for links to the paper, authors' code, exact artifact identifiers and differences from this work. No new arithmetic geometry result or novel pruning theorem is claimed.
