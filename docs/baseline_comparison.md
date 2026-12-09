# Comparison of surveyed baselines

## Evidence and coverage

This review covers all 11 rows of `Paper survey - main picks.csv`, representing ten distinct methods. The original survey is unchanged. Findings below distinguish author-reported evidence from experimental conclusions: none of the results has been reproduced locally.

Paper methods, experimental sections, and relevant appendices were inspected through primary sources, together with available repository documentation and selected source files. This is a focused experimental review, not a proof-by-proof audit. Repository acquisition failed because GitHub DNS was unavailable to the shell; expanded access was rejected and the browser host was unavailable. Consequently, implementation completeness is assessed from web-visible files, not local execution. The [manifest](../baselines/manifest.json) records this limitation for every method. Individual summaries provide training tables and references; the configuration inventories identify unknowns rather than substituting assumed defaults.

## Method comparison

| Method | Retention mechanism | Access and evaluation setting | Main reported evidence | Principal comparison issue |
|---|---|---|---|---|
| [Progressive Prompts](../baselines/ProgressivePrompts/PAPER_SUMMARY.md) | Preserve and concatenate task prompts | No replay; task-specific prompt selection | Survey: T5-large standard accuracy 75.1% | Task identity, growing prompt length, and prompt-selection policy |
| [O-LoRA](../baselines/O-LoRA/PAPER_SUMMARY.md) | Penalize overlap of new and historical low-rank subspaces | No replay; task boundaries during training | Survey: standard/long accuracy 75.8/69.6% | Foundational comparator; original one-epoch schedule |
| [N-LoRA](../baselines/N-LoRA/PAPER_SUMMARY.md) | Reduce collisions between parameter updates | No replay; sequential low-rank adaptation | Survey: standard/long accuracy 78.8/72.4% | Ten epochs; paper/script batch discrepancy |
| [GORP](../baselines/GORP/PAPER_SUMMARY.md) | Project hybrid full-rank and low-rank updates | No replay; sequential adaptation | Survey: standard/long accuracy 79.8/76.0% | Additional optimization state; long-order launcher discrepancies |
| [FOREVER](../baselines/FOREVER/PAPER_SUMMARY.md) | Schedule replay by update magnitude | Stored-example replay | Survey: Qwen3-0.6B OP 72.9/69.4/42.1 | Replay work and first-task schedule differ from other baselines |
| [SAFM](../baselines/SAFM/PAPER_SUMMARY.md) | Search and sparsely fuse adapters | Native protocol includes pseudo-replay | Survey: similar/dissimilar score 44.55/51.38; positive BWT | Search and generated replay consume additional compute |
| [SEEKR](../baselines/SEEKR/PAPER_SUMMARY.md) | Distill selected attention heads | Stored-example replay with cached teacher signals | Survey: SuperNI 57.04/58.26 with 1% replay | Teacher storage and attention extraction overhead |
| [HiVe](../baselines/HiVe/PAPER_SUMMARY.md) | Hierarchical, input-dependent prompt composition | Joint multitask training and OOD evaluation | Paper: MRQA in-domain F1 75.4 | Native task access differs from sequential CL |
| [GainLoRA](../baselines/GainLoRA/PAPER_SUMMARY.md) | Gate historical and new LoRA branches | No example replay; O-LoRA/InfLoRA variants | Survey: improved SuperNI and long-sequence performance | Corrected splits, variant identity, and long training schedule |
| [CLoRA](../baselines/CLoRA/PAPER_SUMMARY.md) | Regularize adaptation subspaces | No replay; standalone and O-LoRA-combined variants | Survey: standard/long accuracy 79.0/70.8% | Public implementation is a wrapper requiring a CL harness |

The scores in this table describe evidence within each paper's setting. They do not form a common leaderboard. Backbone, task subset, task order, training exposure, metrics, and data access differ. In particular, a benchmark called “SuperNI” need not contain the same tasks or splits across papers.

## Corrections and reproducibility findings

- **GainLoRA identity:** Its [README](https://github.com/liangyanshuo/gainlora) acknowledges an earlier validation/test overlap and a correction. Verify downloaded contents independently.
- **SAFM access category:** the [paper, Section 4.3](https://aclanthology.org/2026.eacl-long.37.pdf) specifies pseudo-replay ratio 0.2. Architecture-based describes its main mechanism but does not imply absence of rehearsal.
- **O-LoRA versus N-LoRA:** inspected [O-LoRA](https://github.com/cmnfriend/O-LoRA/blob/main/scripts/order_1.sh) and [N-LoRA](https://github.com/PKU-YuanGroup/N-LoRA/blob/main/scripts/order_1.sh) scripts use one and ten epochs. N-LoRA's paper says O-LoRA was rerun; its exact rerun budget must not be inferred from the original script. N-LoRA's paper batch is 32, while its inspected script uses 48 on one GPU.
- **Additional budget mismatch:** [GainLoRA Appendix B.2](https://arxiv.org/html/2505.15424v2) specifies 100 T5 epochs and 50 Llama epochs. Thus matching the backbone alone does not yield a fair comparison.
- **Published settings versus runnable examples:** Progressive Prompts' README example is not its standard-benchmark prompt-length setting. GORP's long-order launcher arguments differ from Appendix D. FOREVER's launcher specifies 60 first-task epochs and batch 32, unlike Appendix H. SEEKR's query-budget argument differs from its paper. These are unresolved reproduction choices, not silently interchangeable configurations.
- **HiVe:** [Section 4 and Appendix D](https://aclanthology.org/2026.emnlp-main.1951.pdf) provide multitask results and configuration details. A sequential conversion would constitute an additional experimental method. Report native HiVe separately.
- **CLoRA:** [the repository](https://github.com/sutakori/CLoRA) provides a PEFT wrapper; it does not supply a complete benchmark runner. Its illustrative regularization dimension differs from the CL paper setting. Restore and checkpoint its auxiliary state explicitly in any future harness.

## Implications for the proposed method

The method remains unspecified. Relevance is therefore conditional on a sequential language-model adaptation objective. O-LoRA supplies a foundational control; GORP tests whether a new method improves on gradient-subspace optimization; GainLoRA tests whether it improves on gated branch composition. Replay-based claims additionally require FOREVER and SEEKR under matched access and memory. SAFM tests parameter reuse with synthetic rehearsal, while Progressive Prompts tests preservation through isolation. CLoRA offers a compact regularization comparator once integrated. HiVe is useful for joint-task specialization and OOD generalization, rather than native forgetting claims.

Implementation readiness and scientific importance are separate. No method is currently locally runnable: all ten await code acquisition, and several also require configuration reconciliation or integration.
