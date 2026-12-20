# Research record

[Home](../README.md) · [Study design](neurons.md) · [Compact data](../results/)

## Question and progression

The original question was whether machinery for inferring global structure from local evidence could reveal removable language-model parameters. The experiments moved from synthetic redundancies to a fixed-bit-width Gemma deployment. No result here establishes that an arithmetic geometry theorem caused the compression gains.

| Round | Question | Evidence or limit |
|---|---|---|
| Foundations | Can a local score detect coordinated damage? | Synthetic controls, small-transformer trials, proof-source audit |
| Gemma baselines | What survives changes to weight representation? | Initial ablations and an exploratory quantization comparison |
| Fixed-width pruning | Can representative selection and constraints preserve useful channels? | K-median-style selection and constrained masks |
| Refitting | Can surviving neurons compensate after removal? | Fitted survivors and structured repacking |
| Token protection | How do names and rare text respond? | Multilingual and name-specific criteria |
| 10% target | Can per-layer token tables be shrunk? | A prior model served as a control for the later experiments |
| 15% target | Can byte coding and token protection coexist? | [Measured 15.10% reduction](storage.md) |
| Mechanistic follow-up | Are language-responsive channels dispensable? | [Selective damage and substantial spillover](neurons.md) |
| English specialization | What if we remove vocabulary rows? | [1.870 GB physically packed, generation unverified](english.md) |

## Source boundaries

The archive audit used [OpenAI/math at revision 25d68c0](https://github.com/openai/math/tree/25d68c071b4859f800ddbe07a3d51f37830104d2). The four starting manuscripts concern Birch–Swinnerton-Dyer rank, Tate–Shafarevich finiteness, elliptic-curve and symmetric-power Riemann hypotheses, and Tate for divisors. Lean comparator statements describe formal targets. Their presence alone cannot verify a manuscript proof. The applied procedures here are regression, structured sparsity, activation ranking, interventions, vocabulary restriction and reversible coding.

* [Tang et al., ACL 2024](https://aclanthology.org/2024.acl-long.309/) introduced language activation probability entropy for identifying language-specific neurons. This pilot instead ranks relative activation energy in two fixed subsets.
* [Distribution-aware Language Neuron Identification](https://arxiv.org/abs/2609.10993) considers full activation distributions. Our squared-energy statistic does not retain sign or the full distribution.
* [Language Arithmetics](https://arxiv.org/abs/2507.22608) studies activation interventions across languages. It provides precedent for studying language selection as a behavior.
* [LangCompress](https://aclanthology.org/2025.ijcnlp-long.112/) includes vocabulary simplification. Vocabulary specialization is prior art.
* [On the Limitations of Language-targeted Pruning](https://aclanthology.org/2026.tacl-1.9/) reports that preserving perplexity need not preserve downstream performance. This is why the study separates coverage, perplexity, KL and replies.

## Publication scope

The compact results were transcribed from the completed run summaries, with rounding as displayed. The full cloud working directory disconnected before all historical source files and per-token logs could be transferred. The checked-in research tools specify the methods and allow independent checks of the included measurements. Replaying the exact mapped model requires the separate build artifacts. No GGUF, proprietary credentials or personal inputs are included.

Treat the English format as experimental. A completed file readback does not demonstrate generation, speed, peak RAM savings or unchanged quality. The most useful replication is a separate evaluation of the Latin-retention policy with fallback and a fixed, previously unseen name and code set.
