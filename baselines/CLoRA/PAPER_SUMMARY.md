# CLoRA

Controlled Low-Rank Adaptation with Subspace Regularization for Continued Training on Large Language Models

[Paper](https://aclanthology.org/2025.acl-long.940.pdf) · [Official repository](https://github.com/sutakori/CLoRA) · Survey row(s): 10

| Aspect | Review |
|---|---|
| Setting | Subspace regularization; no replay |
| Method | Regularize LoRA factors against fixed subspaces to limit output changes while retaining adaptation capacity. |
| Finding | The survey reports standard/long-sequence accuracy 79.0/70.8; the O-LoRA combination is a separate variant. Public code supplies a wrapper, not a complete CL pipeline. |

## Training configuration

Paper evidence: Section 5.2, Table 5. Code evidence: [clora.py](https://github.com/sutakori/CLoRA/blob/main/clora.py).

| Item | Published or observed value |
|---|---|
| Backbone / epochs / LR | T5-large / 1 / 1e-3 |
| Batch / LoRA rank | 64 / 8 |
| Regularization dimension | Paper 256; README example 512 |
| Implementation | Wrapper only; training harness required |
| Dependencies | torch and PEFT; compatible versions not pinned by wrapper |
| Hardware | Not resolved for selected CL profile |
| Unresolved | Precision, full seed set, revisions, data hashes, effective optimizer and unlisted settings; see `baseline_config.py`. |

## Reproducibility notes

- Paper CL k=256 differs from README illustrative k=512.
- Wrapper uses private PEFT API and returns tuples; trainer compatibility needs validation.
- Explicitly restore auxiliary regularization state on resume; wrapper save_pretrained only delegates/merges PEFT weights.
- A CL trainer, data loader, checkpoint strategy and coefficients must be supplied before running.

**Acquisition status:** blocked by shell network/DNS restrictions. This folder contains review artifacts only; upstream code is absent. Source branches are not commit-pinned. No training or dependency installation was performed.

The command template and the distinction between paper settings, parser defaults, and script overrides are recorded in `baseline_config.py`. Numerical results are author/survey reports, not reproduced measurements.
