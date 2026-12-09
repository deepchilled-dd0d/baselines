# Baseline setup and execution

The three selected methods are Progressive Prompts, O-LoRA, and GORP, all run on the four-task sequence described in [dataset_benchmarks.md](dataset_benchmarks.md). Their Python wrappers use the checked-out upstream trainers, with a small checkpoint and evaluation repair for GORP explained below. A call without `--execute` prints every command and touches no run data; with `--execute`, it prepares the necessary inputs, trains through the four tasks, and evaluates each task after every boundary.

| Method | State carried from one task to the next | Code and wrapper |
|---|---|---|
| Progressive Prompts | The T5 backbone stays frozen while learned soft prompts accumulate; the upstream learner evaluates the growing prompt after each task. | [T5 trainer](../baselines/ProgressivePrompts/upstream/T5_codebase/train_t5_cl.py), [prog_prompt.py](prog_prompt.py) |
| O-LoRA | The next task loads the previous adapter and learns new low-rank directions under the upstream orthogonality penalty. | [UIE trainer](../baselines/O-LoRA/upstream/src/run_uie_lora.py), [olora.py](olora.py) |
| GORP | The next task loads the previous adapter while selected T5 weights and LoRA parameters receive projected gradient updates. | [UIE trainer](../baselines/GORP/upstream/src/run_uie_lora.py), [gorp.py](gorp.py) |

## Environment and model

Use a separate Python environment, or a fresh Colab runtime, for each method. Progressive Prompts documents Python 3.8.5, PyTorch 1.10.0, Transformers 4.20.0, and Datasets 2.3.2 in its [README](../baselines/ProgressivePrompts/upstream/README.md) and [environment file](../baselines/ProgressivePrompts/upstream/environment.yaml); O-LoRA and GORP provide their own [O-LoRA requirements](../baselines/O-LoRA/upstream/requirements.txt) and [GORP requirements](../baselines/GORP/upstream/requirements.txt), along with separate vendored PEFT code. Install a CUDA-compatible PyTorch build for the chosen runtime, then the method's dependencies. The checked-in versions are old enough that installation on a current Colab image may require a compatible Python runtime or dependency adjustments; no current Colab image has been verified with all three stacks.

The default model identifier is `t5-large`, which the upstream libraries can download if network access is available. A local model folder also works when passed with `--model`, and the wrapper resolves an existing relative path before starting; keep that folder available because the serialized adapters refer back to the base model. The UIE trainers interpret any initial path containing `adapter` as an adapter checkpoint, so the wrapper rejects such a base-model path. GORP also checks for the lowercase string `t5` when it chooses its adapter format, which means its local path must contain that string. GPU memory needs depend on the environment and have not been measured here.

## Commands and outputs

Run these from the repository root, in the appropriate environment. Inspect the printed plan first, then add `--execute` and a new output folder for each actual run:

```bash
python run/prog_prompt.py
python run/prog_prompt.py --execute --output run/outputs/prompt_seed17

python run/olora.py
python run/olora.py --execute --output run/outputs/olora_seed17

python run/gorp.py
python run/gorp.py --execute --output run/outputs/gorp_seed17
```

All three accept `--model`, `--seed`, `--epochs`, `--train-batch`, and `--output`. For O-LoRA and GORP, `--accumulation` defaults to 32 and combines with the default training microbatch of 1 for an effective batch of 32 on one GPU; `--eval-batch` defaults to 1. Progressive Prompts uses `--train-batch` directly and offers no accumulation option in its T5 entrypoint. The UIE wrappers use the original training files, which contain roughly 1,000 examples per class, and their derived validation and test files contain 200 per class by default. `--eval-per-class` changes that latter count, while `--split-seed` keeps the selected examples fixed across training seeds.

The prompt wrapper makes an isolated runtime copy of the upstream T5 Python files and extracts the bundled Amazon archive into it. The T5 loader asks for `good_id_yahoo_train.npy` and `good_id_yahoo_test.npy`, although this checkout supplies only the corresponding `*2.npy` files in its BERT codebase; the wrapper copies those arrays under the names the T5 loader expects. It seeds Python, NumPy, and PyTorch before invoking the upstream trainer, although the loader also applies its own fixed shuffle seed. Prompt training writes `results_dict.npy` and `prompts.npy` to the run folder.

O-LoRA and GORP each write a data manifest under `_prepared/`, followed by a task adapter under `01-dbpedia/`, `02-amazon/`, `03-yahoo/`, and `04-agnews/`. O-LoRA names each adapter directory `adapter`; GORP uses `t5_adapter`. After each adapter is saved, the wrapper makes four evaluation-only calls with single-task configs, placing their metrics under `matrix/after-XX-<trained-task>/<evaluated-task>/`. A missing adapter or failed subprocess stops the sequence, and the wrapper refuses to reuse a nonempty output folder. The original upstream training scripts use different test configs and may overwrite outputs, so the wrapper does not invoke those shell launchers directly.

The GORP checkout needs a specific adaptation to make that checkpoint chain meaningful. Its PEFT save routine omits the selected full-rank T5 weights, its trainer looks for the previous projection basis in the *new* adapter directory, and its evaluation-only path calls a training-gradient routine. [gorp_compat.py](scripts/_support/gorp_compat.py) applies exact-match source edits in memory: it saves and restores those full-rank weights, points later training stages at the preceding adapter's projection basis, and skips gradient-basis saving during prediction-only calls. The wrapper verifies both `full_rank.pt` and `rep_mats.pkl` after each training stage. These changes leave the vendored files untouched, but they make this run a **corrected GORP adaptation**, not an untouched reproduction of the authors' shell script; a GPU comparison against the native run is still needed to establish the effect of the repair.

When a run has finished, summarize its matrix with the matching method name:

```bash
python run/summarize.py prog_prompt run/outputs/prompt_seed17
python run/summarize.py olora run/outputs/olora_seed17
python run/summarize.py gorp run/outputs/gorp_seed17
```

The summary puts all scores on a 0–100 scale, then reports final mean score, backward transfer, and forgetting. It does not turn the three runs into a controlled comparison: Progressive Prompts still uses different source examples, split construction, input formatting, and label wording, and its batch exposure differs from that of the two UIE methods. The O-LoRA/GORP inputs are aligned by the derived manifest, but their adapter reload paths and full training sequences still need a GPU smoke test before the numbers are cited.

Each executed stage streams its upstream stdout and stderr to the console and to a named file under `logs/`. Between tasks, the launcher records the input model, the newly saved adapter, its size, available training metrics, and the four evaluation scores. Progressive Prompts runs as one upstream process, so the copied runtime code emits task-start and task-complete markers at the points where its learner crosses those boundaries; the logger converts its fractional task scores to percentages. `logs/events.jsonl` holds the structured boundary records, `logs/combined.log` grows while the run is active, and `run_report.json` records commands, elapsed times, exit codes, source commit, status, and the completed score summary. On completion or a handled failure, the launcher writes `logs/all_logs.txt`, which consolidates the streamed output and event records. The last `run_finished` event explains whether the workflow stopped normally or failed, and the stage log named in `run_report.json` shows the upstream traceback when one exists. A forced termination such as `kill -9` can prevent that final export, although the stage and combined logs written up to that point remain available.

Read `task_started.input_model` to see which state entered a task, then follow `training_completed.adapter` and `task_completed.scores_percent` to see what was saved and how the four tasks scored at that boundary. `stage_finished.elapsed_seconds` includes model loading and process startup, while `training_completed.train_runtime_seconds`, when upstream provides it, covers the trainer's own timing; the difference can help explain setup overhead. `checkpoint_bytes` measures files on disk rather than GPU memory, and a missing training metric is recorded as `null` instead of being estimated. The ordered `events.jsonl` records and the full upstream stage log provide the context behind a surprising score or an interrupted run.

The [Colab notebook](notebooks/baseline_four_task_colab.ipynb) packages the same workflow for a GPU runtime. Locally, `python -m py_compile run/*.py run/scripts/*.py run/scripts/_support/*.py` and the three plan-mode commands verify syntax and command construction without downloading a model. Training, adapter reload, dependency installation, and prediction outputs have not been verified on a GPU in this workspace.

Method details and native settings come from the checked-out [Progressive Prompts README](../baselines/ProgressivePrompts/upstream/README.md), [O-LoRA README](../baselines/O-LoRA/upstream/README.md), and [GORP README](../baselines/GORP/upstream/README.md), with papers by [Razdaibiedina et al.](https://arxiv.org/abs/2301.12314), [Wang et al. on O-LoRA](https://arxiv.org/abs/2310.14152), and [Wang et al. on GORP](https://aclanthology.org/2025.acl-long.721/).
