# O-LoRA

Orthogonal Subspace Learning for Language Model Continual Learning

[Paper](https://aclanthology.org/2023.findings-emnlp.715.pdf) · [Official repository](https://github.com/cmnfriend/O-LoRA) · Survey row(s): 2

| Aspect | Review |
|---|---|
| Setting | Subspace regularization; no replay |
| Method | Allocate task LoRA updates, freeze past updates, and penalize overlap between adaptation subspaces. |
| Finding | The survey reports 75.8% standard and 69.6% long-sequence accuracy. This is a foundational rehearsal-free reference; task boundaries remain necessary during training. |

## Training configuration

Paper evidence: Sections 3–4; Appendix A.1. Code evidence: [scripts/order_1.sh](https://github.com/cmnfriend/O-LoRA/blob/main/scripts/order_1.sh).

| Item | Published or observed value |
|---|---|
| Backbone / epochs | T5-large / 1 |
| Learning rate / global batch | 1e-3 / 64 |
| Script lengths | Source 512; target/generation 50 |
| Order 1 regularizers | lambda_1=0.5; lambda_2=0 |
| Dependencies | requirements.txt and vendored PEFT; versions need checkout audit |
| Hardware | Paper: 8 RTX 3090 |
| Unresolved | Precision, full seed set, revisions, data hashes, effective optimizer and unlisted settings; see `baseline_config.py`. |

## Reproducibility notes

- Long-sequence regularization coefficients vary by task and order (Appendix A.1).
- Task IDs are unavailable at inference, but instructions and task-name prefixes remain informative.

**Acquisition status:** blocked by shell network/DNS restrictions. This folder contains review artifacts only; upstream code is absent. Source branches are not commit-pinned. No training or dependency installation was performed.

The command template and the distinction between paper settings, parser defaults, and script overrides are recorded in `baseline_config.py`. Numerical results are author/survey reports, not reproduced measurements.
