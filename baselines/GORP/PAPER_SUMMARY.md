# GORP

Continual Gradient Low-Rank Projection Fine-Tuning for LLMs (GORP)

[Paper](https://aclanthology.org/2025.acl-long.721.pdf) · [Official repository](https://github.com/Wcxwcxw/GORP) · Survey row(s): 4

| Aspect | Review |
|---|---|
| Setting | Gradient projection and hybrid adaptation; no replay |
| Method | Jointly update low-rank adapters and selected full-rank weights through a low-rank gradient projection. |
| Finding | The survey reports 79.8% standard and 76.0% long-sequence accuracy. Projection provides a useful counterpoint to parameter regularization; full-rank optimization requires explicit resource accounting. |

## Training configuration

Paper evidence: Sections 3–4; Appendix D. Code evidence: [scripts/order_1.sh](https://github.com/Wcxwcxw/GORP/blob/main/scripts/order_1.sh).

| Item | Published or observed value |
|---|---|
| Backbone / epochs | T5-large / 1 |
| Standard learning rates | LoRA 1e-3; full-rank 1e-5 |
| Script effective global batch | 4 × 2 accumulation × 8 GPUs = 64 |
| Projection | Rank 8; refresh every 10 updates (standard) |
| Dependencies | requirements.txt; versions need checkout audit |
| Hardware | Paper: 8 NVIDIA L20 |
| Unresolved | Precision, full seed set, revisions, data hashes, effective optimizer and unlisted settings; see `baseline_config.py`. |

## Reproducibility notes

- Paper device batch 8 corresponds to script microbatch 4 with accumulation 2.
- Long-order run.sh passes projection rank 32 and full-rank LR 1e-5; paper reports rank 8 and LR 1e-4. Resolve positional arguments after checkout.

**Acquisition status:** blocked by shell network/DNS restrictions. This folder contains review artifacts only; upstream code is absent. Source branches are not commit-pinned. No training or dependency installation was performed.

The command template and the distinction between paper settings, parser defaults, and script overrides are recorded in `baseline_config.py`. Numerical results are author/survey reports, not reproduced measurements.
