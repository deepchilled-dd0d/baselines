"""Build a small runtime copy around Progressive Prompts' unchanged T5 code."""

from pathlib import Path
import shutil
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[3]
UPSTREAM = ROOT / "baselines/ProgressivePrompts/upstream"

BOUNDARY_ANCHOR = """            # saving results dict after each task
            np.save(os.path.join(save_path, 'results_dict.npy'), results_dict)
"""
BOUNDARY_REPLACEMENT = """            # saving results dict after each task
            np.save(os.path.join(save_path, 'results_dict.npy'), results_dict)
            print("__RUN_TASK_BOUNDARY__" + json.dumps({
                "position": int(num + 1), "task": task,
                "scores_fraction": results_dict["test"].get(num, {}),
                "retained_prompt_tokens": int(self.previous_prompts.shape[0])
            }), flush=True)
"""
START_ANCHOR = """        for num, task in enumerate(task_list):
            eval_on_all_tasks = False if progressive or len(task_list)==1 else True
"""
START_REPLACEMENT = """        for num, task in enumerate(task_list):
            print("__RUN_TASK_START__" + json.dumps({
                "position": int(num + 1), "task": task
            }), flush=True)
            eval_on_all_tasks = False if progressive or len(task_list)==1 else True
"""


def validate_sources():
    required = [UPSTREAM / "T5_codebase" / name
                for name in ("train_t5_cl.py", "t5_continual.py", "t5_dataset.py")]
    required += [UPSTREAM / "BERT_codebase" / f"good_id_yahoo_{split}2.npy"
                 for split in ("train", "test")]
    required.append(UPSTREAM / "datasets/src/data/amazon/Archive.zip")
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(path)


def prepare(output):
    validate_sources()
    runtime = Path(output) / "_runtime"
    if runtime.exists():
        raise FileExistsError(f"Prompt runtime already exists: {runtime}")
    code = runtime / "T5_codebase"
    code.mkdir(parents=True)
    for name in ("train_t5_cl.py", "t5_continual.py", "t5_dataset.py"):
        shutil.copy2(UPSTREAM / "T5_codebase" / name, code / name)
    learner = code / "t5_continual.py"
    source = learner.read_text()
    if source.count(BOUNDARY_ANCHOR) != 1 or source.count(START_ANCHOR) != 1:
        raise ValueError("Progressive Prompts task-boundary anchors changed")
    source = "import json\n" + source.replace(START_ANCHOR, START_REPLACEMENT, 1)
    source = source.replace(BOUNDARY_ANCHOR, BOUNDARY_REPLACEMENT, 1)
    compile(source, str(learner), "exec")
    learner.write_text(source)
    for split in ("train", "test"):
        src = UPSTREAM / "BERT_codebase" / f"good_id_yahoo_{split}2.npy"
        if not src.is_file():
            raise FileNotFoundError(src)
        shutil.copy2(src, code / f"good_id_yahoo_{split}.npy")
    archive = UPSTREAM / "datasets/src/data/amazon/Archive.zip"
    amazon = runtime / "datasets/src/data/amazon"
    amazon.mkdir(parents=True)
    with ZipFile(archive) as zipped:
        for name in ("train.csv", "test.csv"):
            with zipped.open(name) as source, (amazon / name).open("wb") as dest:
                shutil.copyfileobj(source, dest)
    return code
