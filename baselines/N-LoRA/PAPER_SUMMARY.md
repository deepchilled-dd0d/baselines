# N-LoRA

Is Parameter Collision Hindering Continual Learning in LLMs?

[Paper](https://aclanthology.org/2025.coling-main.286.pdf) · [Official repository](https://github.com/PKU-YuanGroup/N-LoRA) · Survey row(s): 3

| Aspect | Review |
|---|---|
| Setting | Collision regularization; no replay |
| Method | Encourage low-collision parameter updates to reduce interference between successive low-rank adaptations. |
| Finding | The survey reports 78.8% standard and 72.4% long-sequence accuracy. Its longer training schedule prevents attributing gains over original O-LoRA solely to the method. |

## Training configuration

Paper evidence: Sections 3–4, implementation details; Appendix A.6. Code evidence: [scripts/order_1.sh](https://github.com/PKU-YuanGroup/N-LoRA/blob/main/scripts/order_1.sh).

| Item | Published or observed value |
|---|---|
| Backbone / epochs / LR | T5-large / 10 / 1e-3 |
| Batch discrepancy | Paper 32; script 48 |
| Order 1 regularizer | lambda=0.4 |
| Script lengths | Source 512; target/generation 50 |
| Dependencies | requirements.txt and vendored PEFT; versions need checkout audit |
| Hardware | Paper: NVIDIA A6000 |
| Unresolved | Precision, full seed set, revisions, data hashes, effective optimizer and unlisted settings; see `baseline_config.py`. |

## Reproducibility notes

- Paper batch size is 32; inspected script uses 48 on one GPU.
- The paper states O-LoRA was rerun; do not assume its rerun used the original one-epoch schedule without logs.
- Long-order regularization differs; LLaMA schedules are task-specific.

**Acquisition status:** blocked by shell network/DNS restrictions. This folder contains review artifacts only; upstream code is absent. Source branches are not commit-pinned. No training or dependency installation was performed.

The command template and the distinction between paper settings, parser defaults, and script overrides are recorded in `baseline_config.py`. Numerical results are author/survey reports, not reproduced measurements.
