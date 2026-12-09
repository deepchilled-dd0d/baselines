# SEEKR

SEEKR: Selective Attention-Guided Knowledge Retention for Continual Learning of Large Language Models

[Paper](https://aclanthology.org/2024.emnlp-main.190.pdf) · [Official repository](https://github.com/jinghan1he/SEEKR) · Survey row(s): 7

| Aspect | Review |
|---|---|
| Setting | Stored-example replay and selective attention distillation |
| Method | Select attention heads vulnerable to forgetting and distill their attention using a small historical-example buffer. |
| Finding | The survey reports SuperNI scores 57.04/58.26 with 1% replay. Stored teacher signals consume additional memory beyond the replay examples. |

## Training configuration

Paper evidence: Section 4.3, Table 3; Appendix B. Code evidence: [scripts/exp_seq_seekr.sh](https://github.com/jinghan1he/SEEKR/blob/main/scripts/exp_seq_seekr.sh).

| Item | Published or observed value |
|---|---|
| Backbone / replay | LLaMA-2-7B-chat / 1% |
| LR / effective global batch | 1e-5 / 128 |
| SuperNI epochs / scheduler | 10 / cosine |
| Query-budget discrepancy | Paper 100; script 0 |
| Dependencies | Python 3.10; torch 2.0.1 CUDA 11.8; flash-attn 2.5.5; requirements.txt |
| Hardware | Paper: 8 NVIDIA A800 |
| Unresolved | Precision, full seed set, revisions, data hashes, effective optimizer and unlisted settings; see `baseline_config.py`. |

## Reproducibility notes

- Paper query budget 100 differs from launcher value 0; inspect semantics before interpreting 0 as disabled.
- TRACE epochs are task-specific; the ten-epoch profile here is SuperNI only.
- Teacher attention/logit storage must count against memory budgets.

**Acquisition status:** blocked by shell network/DNS restrictions. This folder contains review artifacts only; upstream code is absent. Source branches are not commit-pinned. No training or dependency installation was performed.

The command template and the distinction between paper settings, parser defaults, and script overrides are recorded in `baseline_config.py`. Numerical results are author/survey reports, not reproduced measurements.
