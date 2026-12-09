# Selection for small-scale evaluation

## Recommendation

Select **O-LoRA, GORP, and GainLoRA (O-LoRA variant)** for the next phase. This is a provisional scientific shortlist for sequential language-model adaptation. The proposed method and hardware budget remain unspecified, and no implementation has passed a local readiness check. Selection therefore reflects mechanism coverage and experimental value, not verified runtime feasibility.

| Priority | Paper | Reason for inclusion | Pilot question | Readiness condition |
|---|---|---|---|---|
| 1 | [O-LoRA](../baselines/O-LoRA/PAPER_SUMMARY.md) | Foundational subspace-regularization reference shared by later work | Does the proposed method improve retention and acquisition beyond orthogonal adaptation? | Acquire code; verify task-final checkpoint chain and vendored PEFT |
| 2 | [GORP](../baselines/GORP/PAPER_SUMMARY.md) | Strong gradient-projection comparator that changes the optimization space | Does improvement survive comparison against hybrid projected updates at measured cost? | Reconcile launcher arguments; verify projected full-rank optimizer state |
| 3 | [GainLoRA](../baselines/GainLoRA/PAPER_SUMMARY.md) | Complementary gated integration of historical branches | Are gains attributable to better integration rather than merely retaining more task parameters? | Audit corrected data splits; confirm variant and reduced-budget behavior |

O-LoRA anchors interpretation, GORP tests a different optimization mechanism, and GainLoRA tests branch integration. These roles make the three more informative together than selecting solely by reported accuracy. The evidence for their mechanisms and schedules is documented in the linked summaries and the [comparison](baseline_comparison.md).

## Pilot design and progression

Use the controlled four-task T5 protocol in the [evaluation strategy](evaluation_strategy.md): one shared dataset manifest, one backbone revision, identical sample counts and formatting, one current-task epoch, matched effective batch, three seeds, and ordinary LoRA as an additional inexpensive control. This is a deliberately reduced-budget experiment. In particular, GainLoRA's native T5 training uses 100 epochs ([Appendix B.2](https://arxiv.org/html/2505.15424v2)); its one-epoch pilot must be labelled a controlled adaptation.

Acquire and validate each implementation before scheduling training. Begin with one seed and complete every task boundary and score-matrix cell. Then run three seeds. Prioritize final performance, BWT, forgetting, acquisition, GPU-hours, peak memory, and retained state growth. Carry methods forward on their measured tradeoffs; the pilot does not justify a definitive ranking.

If only two methods fit the budget, retain **O-LoRA and GORP**. If GainLoRA cannot pass split/configuration checks within the preparation phase, use **N-LoRA** as the predefined third candidate and include its one-versus-ten-epoch sensitivity. Record the substitution and reason before comparing test scores.

## Why the remaining papers are deferred

| Method | Reason for deferral | Condition for promotion |
|---|---|---|
| N-LoRA | Important collision-based comparator, but overlaps the subspace lineage and has a material exposure mismatch | Promote for a collision/sparsity-focused method or if GainLoRA is blocked |
| CLoRA | Compact regularization alternative; requires construction of a CL training harness | Promote when the proposed contribution concerns output preservation or subspace constraints |
| Progressive Prompts | Valuable isolation reference with different inference routing and context-growth assumptions | Promote for prompt-based methods or task-identity-aware evaluation |
| FOREVER | Adds stored replay and scheduling rather than a matched rehearsal-free comparison | Promote immediately if the proposed method permits historical-example replay |
| SEEKR | Attention distillation introduces teacher-state and hardware demands | Promote for replay/distillation claims, with total memory accounting |
| SAFM | Native synthetic replay and architecture search require an additional access/compute track | Promote for adapter reuse, capacity growth, or synthetic-replay claims |
| HiVe | Native multitask objective does not measure sequential forgetting | Promote for joint-task specialization or OOD generalization |

All ten papers remain in the broader baseline collection. Deferral limits the next experimental phase; it does not exclude a method from the comprehensive evaluation. The shortlist should be reconsidered once the proposed method's access assumptions and mechanism are specified.
