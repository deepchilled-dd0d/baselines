"""Plan or execute the four-task upstream baseline experiments."""

import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import traceback

from .runtime_log import RunLog
from run.scripts.summarize import load_promptmatrix, load_uiematrix, summarize

ROOT = Path(__file__).resolve().parents[3]
TASKS = ("dbpedia", "amazon", "yahoo", "agnews")
PROMPT_TASKS = ("dbpedia_14", "amazon", "yahoo_answers_topics", "ag_news")


def parser_for(method):
    p = argparse.ArgumentParser(description=f"Four-task {method} launcher")
    p.add_argument("--execute", action="store_true", help="prepare data, train, and evaluate")
    p.add_argument("--model", default="t5-large", help="HF model ID or local model path")
    p.add_argument("--output", type=Path, default=ROOT / "run" / "outputs" / method)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--train-batch", type=int, default=1)
    p.add_argument("--eval-batch", type=int, default=1)
    p.add_argument("--accumulation", type=int, default=32)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--split-seed", type=int, default=17,
                   help="fixed selection seed for O-LoRA/GORP validation and test data")
    p.add_argument("--eval-per-class", type=int, default=200,
                   help="disjoint validation and test examples per class for O-LoRA/GORP")
    return p


def checked_output(path, execute):
    path = path.expanduser().resolve()
    if execute and path.exists() and any(path.iterdir()):
        raise SystemExit(f"Output directory is nonempty; choose a new --output: {path}")
    if execute:
        path.mkdir(parents=True, exist_ok=True)
    return path


def source_commit(source):
    result = subprocess.run(["git", "-C", str(source), "rev-parse", "HEAD"],
                            text=True, capture_output=True, check=False)
    return result.stdout.strip() if result.returncode == 0 else None


def run_command(stage, command, cwd, logger, env=None, on_line=None):
    if logger is None:
        print(f"(cd {shlex.quote(str(cwd))} && {shlex.join(command)})", flush=True)
    else:
        logger.run(stage, command, cwd, env=env, on_line=on_line)


def prompt_line_handler(logger):
    def handle(line):
        for marker, event in (("__RUN_TASK_START__", "task_started"),
                              ("__RUN_TASK_BOUNDARY__", "task_completed")):
            if marker not in line:
                continue
            payload = json.loads(line.split(marker, 1)[1])
            if event == "task_completed":
                scores = payload.pop("scores_fraction")
                payload["scores_percent"] = {task: round(100 * float(score), 4)
                                             for task, score in scores.items()}
            logger.event(event, **payload)
            return
    return handle


def launch_prompt(args, logger):
    from .prepare_prompt import prepare as prepare_prompt, validate_sources as validate_prompt_sources
    upstream = ROOT / "baselines/ProgressivePrompts/upstream/T5_codebase"
    validate_prompt_sources()
    source = prepare_prompt(args.output) if logger else args.output / "_runtime/T5_codebase"
    if logger:
        logger.event("runtime_prepared", path=str(source),
                     yahoo_index_source="BERT_codebase/good_id_yahoo_*2.npy",
                     amazon_source="datasets/src/data/amazon/Archive.zip")
    env = os.environ.copy()
    env["BASELINE_SEED"] = str(args.seed)
    command = [sys.executable, str(ROOT / "run/scripts/_support/seeded_prompt.py"),
               str(source / "train_t5_cl.py"), "--task_list", *PROMPT_TASKS,
               "--model_name", args.model, "--save_dir", str(args.output.parent),
               "--save_name", args.output.name, "--num_epochs", str(args.epochs),
               "--batch_size", str(args.train_batch), "--select_k_per_class", "1000",
               "--freeze_weights", "1", "--progressive", "1", "--prefix_len", "10",
               "--lr", "0.3", "--seq_len", "512", "--early_stopping", "1",
               "--test_eval_after_every_task", "1"]
    run_command("prompt-sequence", command, source, logger, env, prompt_line_handler(logger) if logger else None)
    if logger:
        completed = [event for event in logger.report["events"] if event["event"] == "task_completed"]
        if len(completed) != len(PROMPT_TASKS):
            raise RuntimeError(f"Expected {len(PROMPT_TASKS)} prompt task-boundary records; found {len(completed)}")
        logger.set_summary(summarize(load_promptmatrix(args.output)))


def launch_lora(args, method, logger):
    from .prepare_uie_data import prepare as prepare_uie_data
    source = ROOT / "baselines" / method / "upstream"
    entry = source / "src/run_uie_lora.py"
    if not entry.is_file():
        raise SystemExit(f"{method} upstream entrypoint is missing: {entry}")
    if "adapter" in args.model:
        raise SystemExit("The UIE upstream code treats any --model path containing 'adapter' as an adapter checkpoint")
    if method == "GORP" and "t5" not in args.model:
        raise SystemExit("GORP upstream requires 't5' in the --model path or ID")
    if method == "GORP":
        from .gorp_compat import patched_source
        patched_source(entry)
    for task in TASKS:
        config = source / "configs/order1_configs" / task
        for name in ("train_tasks.json", "dev_tasks.json", "test_tasks.json"):
            if not (config / name).is_file():
                raise SystemExit(f"Missing task configuration: {config / name}")
    prepared = args.output / "_prepared"
    if logger:
        data_dir, config_root = prepare_uie_data(prepared, seed=args.split_seed,
                                                 per_class=args.eval_per_class)
        logger.event("data_prepared", manifest=str(prepared / "manifest.json"),
                     split_seed=args.split_seed, validation_and_test_per_class=args.eval_per_class)
    else:
        data_dir, config_root = prepared / "CL_Benchmark", prepared / "configs"
    env = os.environ.copy()
    env["WANDB_DISABLED"] = "true"
    previous = args.model
    program = ([sys.executable, str(ROOT / "run/scripts/_support/gorp_compat.py"), str(entry)]
               if method == "GORP" else [sys.executable, "src/run_uie_lora.py"])
    for number, task in enumerate(TASKS, 1):
        if logger:
            logger.event("task_started", position=number, task=task, input_model=str(previous))
        task_output = args.output / f"{number:02d}-{task}"
        command = [*program, "--do_train", "--model_name_or_path", str(previous),
                   "--data_dir", str(data_dir), "--task_config_dir", str(config_root / task),
                   "--instruction_file", "configs/instruction_config.json",
                   "--instruction_strategy", "single", "--output_dir", str(task_output),
                   "--per_device_train_batch_size", str(args.train_batch),
                   "--per_device_eval_batch_size", str(args.eval_batch),
                   "--gradient_accumulation_steps", str(args.accumulation),
                   "--learning_rate", "1e-3", "--num_train_epochs", str(args.epochs),
                   "--max_source_length", "512", "--max_target_length", "50",
                   "--generation_max_length", "50", "--add_task_name", "True",
                   "--add_dataset_name", "True", "--lr_scheduler_type", "constant",
                   "--warmup_steps", "0", "--evaluation_strategy", "no",
                   "--save_strategy", "no", "--seed", str(args.seed),
                   "--lamda_1", "0.5", "--lamda_2", "0"]
        if method == "GORP":
            command += ["--galore_rank", "8", "--galore_lr", "1e-5",
                        "--lora_modules", ".*SelfAttention.(q|v).*",
                        "--optim_target_modules", ".*EncDecAttention.(q|v).*",
                        "--proj_lora_modules", ".*SelfAttention.(q|v).loranew_A.*",
                        "--galore_scale", "1", "--galore_update_proj_gap", "10",
                        "--lamda_3", "0.05"]
            adapter = task_output / "t5_adapter"
        else:
            adapter = task_output / "adapter"
        run_command(f"{number:02d}-{task}-train", command, source, logger, env)
        if logger:
            if not adapter.is_dir():
                raise RuntimeError(f"Training ended without its expected adapter: {adapter}")
            if method == "GORP":
                for name in ("full_rank.pt", "rep_mats.pkl"):
                    if not (adapter / name).is_file():
                        raise RuntimeError(f"GORP checkpoint is incomplete: {adapter / name}")
            checkpoint_bytes = sum(path.stat().st_size for path in adapter.rglob("*") if path.is_file())
            metrics_path = task_output / "train_results.json"
            metrics = json.loads(metrics_path.read_text()) if metrics_path.is_file() else {}
            logger.event("training_completed", position=number, task=task,
                         adapter=str(adapter), checkpoint_bytes=checkpoint_bytes,
                         train_runtime_seconds=metrics.get("train_runtime"),
                         train_loss=metrics.get("train_loss"),
                         train_samples=metrics.get("train_samples"))
        scores = {}
        for eval_task in TASKS:
            eval_output = args.output / "matrix" / f"after-{number:02d}-{task}" / eval_task
            eval_command = [*program, "--do_predict", "--predict_with_generate",
                            "--model_name_or_path", str(adapter), "--data_dir", str(data_dir),
                            "--task_config_dir", str(config_root / eval_task),
                            "--instruction_file", "configs/instruction_config.json",
                            "--instruction_strategy", "single", "--output_dir", str(eval_output),
                            "--per_device_eval_batch_size", str(args.eval_batch),
                            "--max_source_length", "512", "--max_target_length", "50",
                            "--generation_max_length", "50", "--add_task_name", "True",
                            "--add_dataset_name", "True", "--seed", str(args.seed)]
            run_command(f"{number:02d}-{task}-eval-{eval_task}", eval_command, source, logger, env)
            if logger:
                score_file = eval_output / "predict_results.json"
                result = json.loads(score_file.read_text())
                score = float(result["predict_exact_match"])
                scores[eval_task] = score
                logger.event("evaluation_completed", position=number, trained_task=task,
                             evaluated_task=eval_task, exact_match_percent=score,
                             metrics_file=str(score_file))
        if logger:
            logger.event("task_completed", position=number, task=task,
                         scores_percent=scores, adapter=str(adapter))
        previous = adapter
    if logger:
        logger.set_summary(summarize(load_uiematrix(args.output)))


def main(method):
    args = parser_for(method).parse_args()
    if min(args.epochs, args.train_batch, args.eval_batch, args.accumulation,
           args.eval_per_class) < 1:
        raise SystemExit("Epochs, batch sizes, accumulation, and eval-per-class must be positive")
    model_path = Path(args.model).expanduser()
    if model_path.exists():
        args.model = str(model_path.resolve())
    args.output = checked_output(args.output, args.execute)
    if not args.execute:
        (launch_prompt(args, None) if method == "ProgressivePrompts"
         else launch_lora(args, method, None))
        return
    source = ROOT / "baselines" / method / "upstream"
    logger = RunLog(args.output, method, {key: str(value) if isinstance(value, Path) else value
                                          for key, value in vars(args).items()}, source_commit(source))
    try:
        if method == "ProgressivePrompts":
            launch_prompt(args, logger)
        else:
            launch_lora(args, method, logger)
    except BaseException as error:
        logger.event("launcher_exception", traceback=traceback.format_exc())
        logger.finish("failed", f"{type(error).__name__}: {error}")
        raise
    else:
        logger.finish("completed")


if __name__ == "__main__":
    main(sys.argv.pop(1))
