# HiVe

HiVe: Beyond Static Prompts for Multitask Learning via Hierarchy-based Vertical Mixture-of-Experts

[Paper](https://aclanthology.org/2026.emnlp-main.1951.pdf) · [Official repository](https://github.com/HyeonJikBae/HiVe) · Survey row(s): 8

| Aspect | Review |
|---|---|
| Setting | Multitask hierarchical prompt tuning |
| Method | Build hierarchical task prompts and compose them with input-dependent vertical mixture-of-experts routing. |
| Finding | The paper reports MRQA in-domain F1 75.4 with approximately 87K trainable parameters. This is multitask and OOD evidence, not evidence of sequential forgetting mitigation. |

## Training configuration

Paper evidence: Section 4; Appendix D, Tables 8–9. Code evidence: [README.md](https://github.com/HyeonJikBae/HiVe/blob/main/README.md).

| Item | Published or observed value |
|---|---|
| Backbone / learning rate | Llama-3.2-1B-Instruct / 3e-3 |
| Reported batch / accumulation | 16 / 16; effective-batch semantics unresolved |
| Steps / warmup | 1000 / 100 |
| Prompt length / low-rank dimension | 40 / 36 |
| Dependencies | Python 3.10.19; torch 2.9.1+cu130; CUDA 13.0 (README) |
| Hardware | Paper: 1 RTX PRO 6000 Blackwell |
| Unresolved | Precision, full seed set, revisions, data hashes, effective optimizer and unlisted settings; see `baseline_config.py`. |

## Reproducibility notes

- Sequential conversion is a new experimental variant; retain native multitask evaluation.
- Batch-size semantics and stage allocation require launcher audit before deriving effective batch size.

**Acquisition status:** blocked by shell network/DNS restrictions. This folder contains review artifacts only; upstream code is absent. Source branches are not commit-pinned. No training or dependency installation was performed.

The command template and the distinction between paper settings, parser defaults, and script overrides are recorded in `baseline_config.py`. Numerical results are author/survey reports, not reproduced measurements.
