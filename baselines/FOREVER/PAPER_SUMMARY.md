# FOREVER

FOREVER: Forgetting Curve-Inspired Memory Replay for Language Model Continual Learning

[Paper](https://arxiv.org/html/2601.03938v2) · [Official repository](https://github.com/WoodScene/FOREVER) · Survey row(s): 5

| Aspect | Review |
|---|---|
| Setting | Stored-example replay with dynamic scheduling |
| Method | Schedule historical replay using optimizer-update magnitude and adapt retention regularization to update intensity. |
| Finding | The survey reports Qwen3-0.6B OP of 72.9/69.4/42.1 on standard/long/SuperNI tracks. Replay access and scheduling cost must be controlled separately. |

## Training configuration

Paper evidence: Section 3, Table 1; Appendix H. Code evidence: [scripts/run_train_cl_ours_qwen.sh](https://github.com/WoodScene/FOREVER/blob/main/scripts/run_train_cl_ours_qwen.sh).

| Item | Published or observed value |
|---|---|
| Backbone / replay | Qwen3-0.6B / 2% per task |
| Paper LR / batch / epochs | 3e-4 / 8 / 10 |
| Script batch / first-task epochs | 32 / 60 |
| Replay calibration / epochs | 24 / 2 |
| Dependencies | transformers 4.57.0; peft 0.17.1; torch >=2.0.0 (README) |
| Hardware | Paper: 8 NVIDIA H20 |
| Unresolved | Precision, full seed set, revisions, data hashes, effective optimizer and unlisted settings; see `baseline_config.py`. |

## Reproducibility notes

- Launch script has batch 32 and 60 first-task epochs, unlike Appendix H batch 8 and 10 epochs.
- Script references finetune_cl_ours_qwen.py; direct main-branch source fetch returned 404. Verify working directory and entrypoint after clone.
- MEM_RATIO=2 is a script argument; confirm percentage conversion in loader.

**Acquisition status:** blocked by shell network/DNS restrictions. This folder contains review artifacts only; upstream code is absent. Source branches are not commit-pinned. No training or dependency installation was performed.

The command template and the distinction between paper settings, parser defaults, and script overrides are recorded in `baseline_config.py`. Numerical results are author/survey reports, not reproduced measurements.
