# GainLoRA

Gated Integration of Low-Rank Adaptation for Continual Learning of Large Language Models

[Paper](https://arxiv.org/html/2505.15424v2) · [Official repository](https://github.com/liangyanshuo/gainlora) · Survey row(s): 9, 11

| Aspect | Review |
|---|---|
| Setting | Gated low-rank branch integration; no replay |
| Method | Learn task LoRA branches with gates that restrict new-branch interference; combine with O-LoRA or InfLoRA updates. |
| Finding | The survey reports improved performance and forgetting on SuperNI and LongSequence. The two update variants must be named explicitly; corrected validation splits affect reproducibility. |

## Training configuration

Paper evidence: Sections 3–4; Appendix B.2. Code evidence: [README.md](https://github.com/liangyanshuo/gainlora/blob/master/README.md).

| Item | Published or observed value |
|---|---|
| T5 optimizer / LR | AdamW / 3e-4 |
| T5 global batch / epochs | 32 / 100 |
| LoRA rank | 4 SuperNI; 8 long-sequence |
| Variant | Record O-LoRA or InfLoRA explicitly |
| Dependencies | Python 3.10.12; torch 2.1.0; transformers 4.30.2; datasets 2.14.6; deepspeed 0.11.2; accelerate 0.24.1 (README) |
| Hardware | Paper: single A6000 for T5; larger models distributed |
| Unresolved | Precision, full seed set, revisions, data hashes, effective optimizer and unlisted settings; see `baseline_config.py`. |

## Reproducibility notes

- Survey arXiv 2606.03979v2 is unrelated; use 2505.15424v2 and NeurIPS record.
- Repository README acknowledges previous identical validation/test splits and a later correction. Independently audit downloaded splits.
- Published 100-epoch T5 schedule differs greatly from O-LoRA and GORP.
- Default branch observed as master; scripts were not retrievable through web.

**Acquisition status:** blocked by shell network/DNS restrictions. This folder contains review artifacts only; upstream code is absent. Source branches are not commit-pinned. No training or dependency installation was performed.

The command template and the distinction between paper settings, parser defaults, and script overrides are recorded in `baseline_config.py`. Numerical results are author/survey reports, not reproduced measurements.
