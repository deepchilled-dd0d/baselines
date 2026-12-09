# Continual-learning baseline collection

This workspace reviews 11 survey rows covering 10 distinct methods. Each method has a `PAPER_SUMMARY.md`, a `baseline_config.py` inventory, and a local upstream checkout under [`baselines/`](baselines/). The review inventories record published and observed settings, proposed overrides, sources, and unresolved questions; they are not training configurations.

All ten `upstream/` folders currently contain Git checkouts. [`baselines/manifest.json`](baselines/manifest.json) and [`docs/baseline_validation.md`](docs/baseline_validation.md) still describe the earlier failed acquisition attempt, so their `acquisition_blocked` status and null commits are historical and do not describe the current files. Check each upstream repository's own Git HEAD when a pinned source revision matters.

## Four-task run workflow

The runnable four-task focus is **Progressive Prompts, O-LoRA, and GORP** on DBpedia, Amazon, Yahoo Answers, and AG News. The launchers and score summarizer live in [`run/scripts/`](run/scripts/); compatibility commands remain at `run/prog_prompt.py`, `run/olora.py`, `run/gorp.py`, and `run/summarize.py`. The [run guide](run/README.md) covers arguments, outputs, logging, and score definitions.

The [Colab notebook](run/notebooks/baseline_four_task_colab.ipynb) accepts one method-specific ZIP in a fresh GPU runtime. Prepared archives are:

| Method | ZIP |
|---|---|
| Progressive Prompts | [`prog_prompt_bundle.zip`](run/scripts/prog_prompt_bundle.zip) |
| O-LoRA | [`olora_bundle.zip`](run/scripts/olora_bundle.zip) |
| GORP | [`gorp_bundle.zip`](run/scripts/gorp_bundle.zip) |

Each ZIP contains the selected runner, required upstream code and data, and shared support files, rather than the whole repository. The archives are Git-ignored. To build a new ZIP from the current checkout, run `python run/scripts/build_notebook_bundle.py METHOD OUTPUT.zip` with `METHOD` set to `prog_prompt`, `olora`, or `gorp`; choose a new output path because the builder refuses to replace an existing archive.

For a local command-plan check, run any launcher without `--execute`, for example:

```sh
python run/olora.py
```

For a CPU-only workflow check, run all cells in the [toy notebook](run/notebooks/toy_four_task_local.ipynb). It trains on synthetic stand-ins, writes 16 prediction files, and calls the real summarizer. Its scores are not benchmark results. The toy notebook and isolated bundle command plans have run locally; dependency installation, full GPU training, checkpoint reload, and real-data prediction have not been verified here. Use a separate environment or Colab runtime per method because upstream dependencies differ.

## Research notes

Read the [baseline comparison](docs/baseline_comparison.md), [evaluation strategy](docs/evaluation_strategy.md), [pilot shortlist](docs/small_scale_shortlist.md), and [four-task dataset audit](run/dataset_benchmarks.md) before interpreting method scores. Progressive Prompts uses different source examples and formatting from the O-LoRA/GORP UIE workflow, so scores from the three methods are not a controlled head-to-head comparison.
