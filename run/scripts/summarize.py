"""Summarize the four-task score matrix saved by an upstream run."""

import argparse
import json
import math
from pathlib import Path

TASKS = ("dbpedia", "amazon", "yahoo", "agnews")
PROMPT_TASKS = ("dbpedia_14", "amazon", "yahoo_answers_topics", "ag_news")


def summarize(matrix):
    if len(matrix) != 4 or any(len(row) != 4 for row in matrix):
        raise ValueError("Expected a complete four-by-four score matrix")
    if any(not math.isfinite(value) or not 0 <= value <= 100
           for row in matrix for value in row):
        raise ValueError("Scores must be finite percentages between 0 and 100")
    final = sum(matrix[-1]) / 4
    bwt = sum(matrix[-1][i] - matrix[i][i] for i in range(3)) / 3
    forgetting = sum(max(matrix[k][i] for k in range(i, 4)) - matrix[-1][i]
                     for i in range(3)) / 3
    return {"tasks": TASKS, "unit": "percent", "matrix": matrix,
            "final_mean": final, "backward_transfer": bwt, "forgetting": forgetting}


def load_uiematrix(root):
    matrix = []
    for boundary, task in enumerate(TASKS, 1):
        row = []
        for evaluated in TASKS:
            file = root / "matrix" / f"after-{boundary:02d}-{task}" / evaluated / "predict_results.json"
            data = json.loads(file.read_text())
            if "predict_exact_match" not in data:
                raise ValueError(f"Missing predict_exact_match in {file}")
            row.append(float(data["predict_exact_match"]))
        matrix.append(row)
    return matrix


def load_promptmatrix(root):
    import numpy as np
    result = np.load(root / "results_dict.npy", allow_pickle=True).item()
    return [[100 * float(result["test"][boundary][task]) for task in PROMPT_TASKS]
            for boundary in range(4)]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("method", choices=("prog_prompt", "olora", "gorp"))
    p.add_argument("output", type=Path)
    args = p.parse_args()
    matrix = (load_promptmatrix if args.method == "prog_prompt" else load_uiematrix)(args.output)
    print(json.dumps(summarize(matrix), indent=2))


if __name__ == "__main__":
    main()
