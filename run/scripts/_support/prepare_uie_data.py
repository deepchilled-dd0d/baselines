"""Prepare disjoint four-task splits and single-task configs for O-LoRA/GORP.

This is a derived evaluation set, not a replacement for the authors' native data.
"""

from collections import defaultdict
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
TASK_CATEGORIES = {"dbpedia": "TC", "amazon": "SC", "yahoo": "TC", "agnews": "TC"}
SOURCE = ROOT / "baselines/O-LoRA/upstream/CL_Benchmark"
OTHER = ROOT / "baselines/GORP/upstream/CL_Benchmark"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def example_id(example):
    canonical = json.dumps(example, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def text_id(example):
    normalized = " ".join(example["sentence"].casefold().split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def prepare(output, seed=17, per_class=200):
    """Create data and configs; refuse to replace an existing preparation."""
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Preparation already exists: {output}")
    if per_class < 1:
        raise ValueError("per_class must be positive")
    manifest = {"seed": seed, "validation_and_test_per_class": per_class, "tasks": {}}
    for task, category in TASK_CATEGORIES.items():
        source_dir = SOURCE / category / task
        other_dir = OTHER / category / task
        hashes = {}
        for name in ("train.json", "dev.json", "test.json", "labels.json"):
            left, right = source_dir / name, other_dir / name
            if not left.is_file() or not right.is_file() or digest(left) != digest(right):
                raise ValueError(f"O-LoRA and GORP data differ or are missing: {category}/{task}/{name}")
            hashes[name] = digest(left)
        if hashes["dev.json"] != hashes["test.json"]:
            raise ValueError(f"Expected the audited duplicate dev/test source for {task}")
        train = json.loads((source_dir / "train.json").read_text())
        pool = json.loads((source_dir / "test.json").read_text())
        by_label = defaultdict(list)
        for example in pool:
            by_label[example["label"]].append(example)
        validation, test = [], []
        for label, examples in sorted(by_label.items()):
            ordered = sorted(examples, key=lambda e: hashlib.sha256(
                f"{seed}:{task}:{example_id(e)}".encode()).hexdigest())
            if len(ordered) < 2 * per_class:
                raise ValueError(f"{task}/{label}: need {2 * per_class}, found {len(ordered)}")
            validation.extend(ordered[:per_class])
            test.extend(ordered[per_class:2 * per_class])
        ids = {name: [example_id(e) for e in rows]
               for name, rows in (("train", train), ("dev", validation), ("test", test))}
        texts = {name: [text_id(e) for e in rows]
                 for name, rows in (("train", train), ("dev", validation), ("test", test))}
        if len(set(ids["train"])) != len(train) or len(set(ids["dev"])) != len(validation) or len(set(ids["test"])) != len(test):
            raise ValueError(f"Duplicate examples within a split of {task}")
        if any(set(ids[a]) & set(ids[b]) for a, b in (("train", "dev"), ("train", "test"), ("dev", "test"))):
            raise ValueError(f"Overlapping splits in {task}")
        if any(set(texts[a]) & set(texts[b]) for a, b in (("train", "dev"), ("train", "test"), ("dev", "test"))):
            raise ValueError(f"Normalized-text overlap across splits in {task}")
        target = output / "CL_Benchmark" / category / task
        write_json(target / "train.json", train)
        write_json(target / "dev.json", validation)
        write_json(target / "test.json", test)
        (target / "labels.json").write_bytes((source_dir / "labels.json").read_bytes())
        config = {key: ([{"sampling strategy": "full", "dataset name": task}]
                        if key == category else [])
                  for key in ("SC", "TC", "NLI", "QQP", "WiC", "MultiRC", "COPA", "BoolQA")}
        config_dir = output / "configs" / task
        for split in ("train", "dev", "test"):
            write_json(config_dir / f"{split}_tasks.json", config)
        manifest["tasks"][task] = {"category": category, "source_sha256": hashes,
                                   "counts": {key: len(value) for key, value in ids.items()},
                                   "example_sha256": ids, "normalized_text_sha256": texts}
    write_json(output / "manifest.json", manifest)
    return output / "CL_Benchmark", output / "configs"
