# SAFM

Sparse Adapter Fusion for Continual Learning in NLP

[Paper](https://aclanthology.org/2026.eacl-long.37.pdf) · [Official repository](https://github.com/OzymandiasChen/SAFM) · Survey row(s): 6

| Aspect | Review |
|---|---|
| Setting | Sparse adapter fusion plus pseudo-replay |
| Method | Search for adapter reuse, new adapters, or empty adapters, then tune sparse fusion with a layer-wise objective. |
| Finding | The survey reports scores 44.55/51.38 and positive BWT with fewer adapter parameters. Its published experiments include generated pseudo-replay, despite the architecture-based label. |

## Training configuration

Paper evidence: Sections 3–5; Section 4.3; Tables 1–3. Code evidence: [SAFM/settings_myadaptor.py](https://github.com/OzymandiasChen/SAFM/blob/main/SAFM/settings_myadaptor.py).

| Item | Published or observed value |
|---|---|
| Backbone / optimizer / LR | GPT-2 / AdamW / 1.75e-4 |
| Batch / decision / tuning | 8 / 6 epochs (3 warmup) / 12 epochs |
| Sparse / reuse factors | 0.11 / 0.08 |
| Pseudo-replay ratio | 0.2; parser default 0.05 is not paper setting |
| Dependencies | Custom mytransformers; requirements.txt and environment directory |
| Hardware | Paper: 1 H800 80GB; reported approximately 8/14 hours by scenario |
| Unresolved | Precision, full seed set, revisions, data hashes, effective optimizer and unlisted settings; see `baseline_config.py`. |

## Reproducibility notes

- Parser defaults differ from published training; do not execute them as reproduction settings.
- Pseudo-replay belongs in a separate access category from strict no-replay and stored-example replay.
- Launch command and task registration require inspection of scripts and orders after cloning.

**Acquisition status:** blocked by shell network/DNS restrictions. This folder contains review artifacts only; upstream code is absent. Source branches are not commit-pinned. No training or dependency installation was performed.

The command template and the distinction between paper settings, parser defaults, and script overrides are recorded in `baseline_config.py`. Numerical results are author/survey reports, not reproduced measurements.
