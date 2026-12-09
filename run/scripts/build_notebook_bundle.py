"""Package only the files needed by one four-task Colab notebook method."""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[2]
TASK_CATEGORIES = {"dbpedia": "TC", "amazon": "SC", "yahoo": "TC", "agnews": "TC"}
METHOD_UPSTREAM = {"olora": "O-LoRA", "gorp": "GORP"}


def required_files(method):
    paths = [ROOT / "run/__init__.py"]
    paths.extend(ROOT / "run/scripts" / name for name in ("__init__.py", f"{method}.py", "summarize.py"))
    support = ["__init__.py", "launch.py", "runtime_log.py"]
    support += (["prepare_prompt.py", "seeded_prompt.py"] if method == "prog_prompt"
                else ["prepare_uie_data.py"])
    if method == "gorp":
        support.append("gorp_compat.py")
    paths.extend(ROOT / "run/scripts/_support" / name for name in support)
    if method == "prog_prompt":
        base = ROOT / "baselines/ProgressivePrompts/upstream"
        paths.extend(base / "T5_codebase" / name for name in
                     ("train_t5_cl.py", "t5_continual.py", "t5_dataset.py"))
        paths.extend(base / "BERT_codebase" / f"good_id_yahoo_{split}2.npy"
                     for split in ("train", "test"))
        paths.append(base / "datasets/src/data/amazon/Archive.zip")
    else:
        name = METHOD_UPSTREAM[method]
        base = ROOT / "baselines" / name / "upstream"
        paths.extend(sorted((base / "src").rglob("*.py")))
        paths.extend((base / "configs/order1_configs" / task / f"{split}_tasks.json")
                     for task in TASK_CATEGORIES for split in ("train", "dev", "test"))
        paths.extend((base / "configs/instruction_config.json", base / "requirements.txt"))
        # The preparation code compares these source files across both methods.
        for upstream in ("O-LoRA", "GORP"):
            data = ROOT / "baselines" / upstream / "upstream/CL_Benchmark"
            paths.extend(data / category / task / filename
                         for task, category in TASK_CATEGORIES.items()
                         for filename in ("train.json", "dev.json", "test.json", "labels.json"))
    return sorted(set(paths))


def build(method, destination):
    paths = required_files(method)
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing bundle inputs:\n" + "\n".join(missing))
    destination = destination.resolve()
    if destination.exists():
        raise FileExistsError(f"Choose a new ZIP path: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    manifest = {"method": method, "files": {}}
    try:
        with ZipFile(destination, "w", ZIP_DEFLATED, compresslevel=6) as archive:
            for path in paths:
                relative = path.relative_to(ROOT).as_posix()
                content = path.read_bytes()
                archive.writestr(f"baseline_bundle/{relative}", content)
                manifest["files"][relative] = hashlib.sha256(content).hexdigest()
            archive.writestr("baseline_bundle/bundle_manifest.json",
                             json.dumps(manifest, indent=2) + "\n")
    except BaseException:
        destination.unlink(missing_ok=True)
        raise
    print(f"Created {destination} ({len(paths)} files, {destination.stat().st_size:,} bytes)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=("prog_prompt", "olora", "gorp"))
    parser.add_argument("output", type=Path, help="new method-specific ZIP path")
    args = parser.parse_args()
    build(args.method, args.output)


if __name__ == "__main__":
    main()
