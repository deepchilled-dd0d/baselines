# ProgressivePrompts

Progressive Prompts: Continual Learning for Language Models

[Paper](https://arxiv.org/html/2301.12314) · [Official repository](https://github.com/arazd/ProgressivePrompts) · Survey row(s): 1

| Aspect | Review |
|---|---|
| Setting | Prompt expansion; no replay |
| Method | Freeze the backbone and previous prompts; prepend accumulated task prompts when learning a new prompt. |
| Finding | The survey reports 75.1% standard-CL accuracy with T5-large. Historical prompts are preserved, but prompt selection and sequence growth complicate task-agnostic comparison. |

## Training configuration

Paper evidence: Sections 3–5; Appendix A.4, Table 7. Code evidence: [README.md](https://github.com/arazd/ProgressivePrompts/blob/main/README.md).

| Item | Published or observed value |
|---|---|
| Backbone / optimizer | T5-large / Adam |
| Batch / epochs / learning rate | 8 / 10 / 0.3 |
| Prompt length | 50 standard; 10 long-sequence |
| Selection | Best validation prompt |
| Dependencies | Python 3.8.5; torch 1.10.0; transformers 4.20.0; datasets 2.3.2 |
| Hardware | Not resolved for selected T5 profile |
| Unresolved | Precision, full seed set, revisions, data hashes, effective optimizer and unlisted settings; see `baseline_config.py`. |

## Reproducibility notes

- README example uses 10 prompt tokens; standard paper profile uses 50.
- Long-sequence low-data variants use 150/300 epochs for 200/20 samples; do not apply the 10-epoch profile universally.

**Acquisition status:** blocked by shell network/DNS restrictions. This folder contains review artifacts only; upstream code is absent. Source branches are not commit-pinned. No training or dependency installation was performed.

The command template and the distinction between paper settings, parser defaults, and script overrides are recorded in `baseline_config.py`. Numerical results are author/survey reports, not reproduced measurements.
