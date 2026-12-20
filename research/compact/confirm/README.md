# Second English holdout

These inputs were written independently of model outputs. They are frozen for confirmation only. Exclude both files from calibration, vocabulary ranking and model selection. The author saw the first set to avoid repeating it.

Each of the four categories has 12 independent single-line passages in `texts.tsv` and 6 short-answer tasks in `chat.tsv`. The categories cover uncommon English vocabulary, names in varied scripts, technical identifiers and mathematics. Names are fictional. All samples were authored for this experiment.

Read the files as UTF-8 with literal tabs and a header. Keep spelling, case, punctuation and combining marks intact. Only the text or prompt column goes to the model. Code examples are plain text. Compare each generated answer against the gold field after trimming surrounding whitespace only. This small set can reveal regressions but cannot establish general quality preservation.

From this directory run `sha256sum -c SHA256SUMS` before scoring. Keep these inputs unchanged across runs.
