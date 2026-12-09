# Four-task baseline runs

Start with [dataset_benchmarks.md](dataset_benchmarks.md) for the dataset audit and score definitions, then read [baselines.md](baselines.md) for method setup and the limits of cross-method comparisons. The public commands are `prog_prompt.py`, `olora.py`, `gorp.py`, and `summarize.py` in this folder. Their notebook runtime code and [bundle builder](scripts/build_notebook_bundle.py) live in `scripts/`, while the [Colab notebook](notebooks/baseline_four_task_colab.ipynb) lives in `notebooks/`.

Build a small method-specific ZIP before opening Colab, for example `python run/scripts/build_notebook_bundle.py olora /tmp/olora_bundle.zip`. Use `gorp` or `prog_prompt` in place of `olora` for those methods. The ZIP includes only the selected method's runner, support code, upstream source and required data. Upload that ZIP in the notebook instead of the whole repository.

For a quick CPU-only check, run all cells in the [local toy notebook](notebooks/toy_four_task_local.ipynb). It uses synthetic stand-ins to write the expected 16 prediction files and call the real summarizer. Its scores are only a workflow check, not baseline results.

Running a baseline without `--execute` prints the commands and creates no output. An executed run uses a fresh directory under `run/outputs/` by default, with this layout:

```text
outputs/<method>/
├── _prepared/                 # O-LoRA/GORP derived data, configs, hashes
├── _runtime/                  # Progressive Prompts runtime copy and data
├── 01-dbpedia/ ... 04-agnews/ # O-LoRA/GORP training checkpoints
├── matrix/                    # one-task score files after each boundary
├── logs/
│   ├── <stage>.log            # one file per training or evaluation command
│   ├── events.jsonl           # task boundaries, scores, paths, and timing
│   ├── combined.log           # live merged output
│   └── all_logs.txt           # consolidated export written at run end
└── run_report.json            # arguments, source commit, stage results, status
```

Progressive Prompts writes its own `results_dict.npy` and `prompts.npy` in place of the `matrix/` and adapter folders, and the logger still records its four task boundaries. `all_logs.txt` and `run_report.json` are written after a completed run or a failure handled by the launcher; stage and combined logs are streamed during execution. The [baseline note](baselines.md) explains what each score means and which parts of the workflow still require a GPU check.
