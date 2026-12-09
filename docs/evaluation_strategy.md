# Evaluation strategy for continual language-model adaptation

## Experimental questions and comparison tracks

The evaluation should measure acquisition of new tasks, retention of earlier tasks, transfer, general capability retention, and computational cost. The proposed method is not yet specified; the following protocol is a default experimental design, not a claim of method-specific suitability. No experiments have been run.

Maintain two result sets. **Native reproduction** preserves each paper's backbone, data, access assumptions, and schedule, and measures agreement with its reported results. **Controlled comparison** uses identical task instances, splits, model/tokenizer revisions, input formatting, output scoring, and current-task exposure wherever implementations support them. Changes required for compatibility must be listed as adaptations. A native result must never be pooled with a controlled result.

| Track | Baselines and role | Data/model default | Interpretation |
|---|---|---|---|
| Standard CL | Progressive Prompts, O-LoRA, N-LoRA, GORP, CLoRA; GainLoRA as a controlled adaptation | T5-large; shared four-task standard order | Short sequential adaptation and retention |
| Long-sequence CL | All compatible sequential methods; FOREVER/SEEKR/SAFM in their separate access groups | Verified 15-task manifests; T5-large for compatible low-rank methods; decoder tracks for replay | Accumulated interference, reuse, and state growth |
| Instruction CL | GainLoRA, FOREVER, SEEKR; compatible remaining methods after explicit integration | Exact shared SuperNI task IDs/splits; one common decoder backbone per compatible group | Instruction transfer and generalization |
| Adapter reuse | Native SAFM, with sequential LoRA/replay controls and compatible alternatives | Native GPT-2 similar/dissimilar sequences | Reuse, synthetic rehearsal, architecture-search overhead |
| Multitask/OOD | Native HiVe and joint-training/prompt/LoRA controls | Llama-3.2-1B-Instruct; MRQA and summarization | Joint specialization and OOD transfer; no CL forgetting claim |

“Compatible” requires a verified forward pass, update, task transition, checkpoint reload, and scorer. T5 compatibility is not assumed for decoder-only implementations, nor is arbitrary LoRA-wrapper compatibility assumed. Retain unsupported cells as “not evaluated: integration required”; never substitute a score from another model. All ten methods retain a native evaluation role, even if a shared track is infeasible. HiVe may enter sequential experiments only as a separately named derived variant, with its future-task access removed.

Distinguish three access groups: no replay, stored-example replay, and generated pseudo-replay. SAFM's published setup belongs to the third group ([Section 4.3](https://aclanthology.org/2026.eacl-long.37.pdf)). Within each group, record all historical state: adapters, projection bases, prompts, teacher outputs, generated samples, and retained raw examples.

Task boundaries are available during training. At inference, report **task-identity-free routing** and **oracle task-identity routing** separately. Preserve native Progressive Prompts selection in the latter; any learned router is an additional variant with a measured cost. A method cannot receive a future task adapter or a test label. Natural-language task instructions may still reveal the task semantically; disclose this information even in the task-identity-free track.

## Data, budgets, and execution

Before execution, pin source commits and model/tokenizer revisions, reconcile every configuration discrepancy, and materialize immutable manifests containing task IDs, order, example IDs, split membership, hashes, label mappings, and metrics. Check exact and normalized-text duplicate overlap across train/validation/test and across tasks; document unavoidable benchmark overlap. If an upstream split is invalid, retain its reproduction only as a clearly qualified diagnostic and use a corrected split for the controlled comparison. GainLoRA's [acknowledged split correction](https://github.com/liangyanshuo/gainlora) makes this audit mandatory.

Use fixed published orders: three standard orders and three long orders where these coincide; preserve native SuperNI/SAFM orders in their own tracks. Do not infer equivalence from order numbers. Use seeds **17, 42, and 1234** for controlled training, shared sample selection, and replay-buffer construction. Report each seed/order cell, then mean and standard deviation across seeds within each order, then the mean across orders. Preserve native repetition counts separately.

For the controlled pilot, use T5-large with DBpedia → Amazon → Yahoo → AG News. Take 1,000 training examples per class, or all if fewer, from a shared deterministic sample. Use the official validation split where available; otherwise reserve a stratified 10% from training before sampling. Cap pilot validation and test at 200 examples per class from their respective splits. Store IDs and hashes. No train example may move into test. These caps define a feasibility experiment, not a reproduction of published scores.

Use source length 512, target/generation length 50, identical instructions and label verbalizers, greedy decoding, batch size 32 effective, one current-task epoch, and rank 8 for low-rank pilot branches. Preserve method-specific target layers and auxiliary objectives; count their parameter differences. On one GPU, begin with microbatch 1 and accumulation 32; increase microbatch to 2/4/8 only if it fits, reducing accumulation to preserve global batch. Record padding and non-padding token counts, including prompt tokens. For prompt methods, reserve an equal raw-input token budget and report the additional prompt cost; do not silently truncate more content for one method.

Use method-appropriate learning rates: paper T5 defaults are the initial anchors, not a shared scalar across prompt, low-rank, and full-rank parameter groups. Allow exactly three validation-only candidates per method: 0.5×, 1×, and 2× its documented anchor, scaling GORP's parameter-group rates together. Tune on seed 17, then freeze the selection for all final seeds/orders. Include tuning work in total compute. Keep published auxiliary coefficients unless a documented incompatibility prevents execution. Use task-final checkpoints in the controlled comparison; native validation-selected checkpoints remain in reproduction results. Hyperparameter selection must not consult the final test matrix.

After the one-epoch pilot, run a separate ten-epoch sensitivity comparison for O-LoRA, N-LoRA, and GORP before drawing conclusions about exposure fairness. GainLoRA's native 100-epoch T5 schedule is recorded in [Appendix B.2](https://arxiv.org/html/2505.15424v2); its reduced-budget performance is evidence of budget sensitivity, not a failed paper reproduction.

For stored replay, evaluate 1% and 2% retained training examples per task using the same selected examples. Record both retained counts/bytes and actual replay presentations/tokens. Evaluate the native replay schedule, then a compute-constrained comparison that stops at the same cumulative processed-token budget, counting current and replay tokens. Reserve extra bytes for SEEKR's teacher signals rather than equating example counts with total memory. For synthetic replay, evaluate SAFM's native 0.2 ratio and a zero-pseudo-replay ablation; charge generation and architecture-search work to its compute total. The zero-replay version is an ablation, not native SAFM.

Include sequential full fine-tuning where feasible, sequential ordinary LoRA, and ordinary experience replay with the same backbone and buffer. Include per-task independent training as an acquisition reference and joint training as an offline reference; neither is a deployable continual baseline or a guaranteed numerical upper bound.

## Measurements and interpretation

Let R[t,i] be the test score on task i after completing task t, with R[0,i] the unadapted backbone score. Use higher-is-better metrics on a 0–100 scale, retaining the native definition and scorer version for accuracy, F1, ROUGE-L, exact match, and other task metrics. Report task scores alongside macro-averages; mixed-metric averages summarize a fixed benchmark only.

| Quantity | Definition |
|---|---|
| Final average performance | mean over i=1…T of R[T,i] |
| Seen-task performance at t | mean over i=1…t of R[t,i] |
| Trajectory average | mean over t=1…T of seen-task performance at t |
| Backward transfer | mean over i=1…T−1 of R[T,i] − R[i,i] |
| Forgetting | mean over i=1…T−1 of max over k=i…T of R[k,i] − R[T,i] |
| Forward transfer | mean over i=2…T of R[i−1,i] − R[0,i], when inference on unseen tasks is defined |
| Acquisition | Mean diagonal score R[i,i], with per-task independent training as a separate reference |

Evaluate every task before training and after every task to obtain the full matrix, including future tasks. If a native method cannot infer on an unseen task without allocating/training its adapter, mark forward transfer unavailable and explain the restriction. Do not create future adapters using future training data. For T=1, backward transfer and forgetting are undefined. Include final-task k=T in the forgetting maximum so beneficial backward transfer does not produce negative forgetting. Do not substitute BWT for forgetting or reverse its sign without an explicit formula.

At each boundary, record active/trainable/retained parameters, model and auxiliary-state bytes, replay bytes, optimizer-state bytes, peak allocated/reserved GPU memory, GPU count, elapsed training time, GPU-hours, and processed tokens/optimizer updates. Count projection construction, routing, teacher extraction, pseudo-generation, search, and tuning. Measure inference latency and tokens/second on the same fixed inputs, batch sizes, decoding settings, and hardware, separating cold setup from warmed inference. Report state-growth and forgetting curves against both task index and measured compute.

Evaluate held-out general capabilities before and after the sequence. For decoder tracks, use a fixed ARC-Challenge/HellaSwag subset and scorer; for T5, use a held-out instruction-compatible task set excluded from training and tuning. Freeze the subsets before model comparison and report deltas within each backbone. Keep HiVe's native OOD tests separate. Pretraining contamination cannot be excluded by train/test duplicate checks alone.

Use paired comparisons on identical seed/order/data cells. Report all pilot cells rather than claiming significance from three seeds. For full runs, report paired mean differences and 95% bootstrap intervals over matched runs, clearly stating the resampling unit; seed/order cells are not independent test examples. Select methods by the performance–retention–resource tradeoff rather than a single aggregate score.

## Stages and acceptance criteria

1. **Readiness:** acquire code, pin dependencies separately, reconcile paper/script differences, verify split hashes, and run one-batch forward/backward and save/reload checks. Validate finite loss, expected trainable parameters, frozen-state invariants where applicable, and restored auxiliary state.
2. **Pilot:** run the selected three methods and ordinary LoRA on the shared four-task subset, initially seed 17. Proceed to all three seeds only when task transitions, output parsing, memory accounting, and the full score matrix are complete. Compare uninterrupted and resumed continuation on a short deterministic sequence.
3. **Expansion:** complete published task orders, longer sequences, replay/synthetic tracks, and native HiVe evaluation. Add task-order sensitivity, native ranks versus matched parameter budgets, and published versus matched-exposure schedules. Register deviations before examining test results.

Resource tiers are feasibility targets, not verified requirements. A 24 GB GPU first attempts the T5 pilot with microbatch 1; if it fails, use T5-base consistently for all pilot methods and label the result as a smaller-backbone study. A 48–80 GB GPU first targets T5-large and native GPT-2/0.6–1B decoder studies. Larger decoder/attention-distillation reproduction requires profiling and potentially multiple GPUs. Preserve native hardware reports in each baseline inventory; do not translate them into unmeasured minimum-memory claims.

A run is accepted only if its checkpoint chain is recoverable, all required matrix cells and predictions exist, metrics are reproducible from saved outputs, data isolation holds, and resource logs are complete. Record failures and OOMs as outcomes. Training is intentionally deferred to the next phase; this document specifies the protocol rather than supplying a unified executable harness.
