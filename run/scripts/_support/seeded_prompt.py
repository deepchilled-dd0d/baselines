"""Seed the upstream prompt program, which has no seed command-line option."""

import os
from pathlib import Path
import random
import runpy
import sys

import numpy as np
import torch


def main():
    program = Path(sys.argv[1]).resolve()
    seed = int(os.environ["BASELINE_SEED"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    sys.path.insert(0, str(program.parent))
    sys.argv = [str(program), *sys.argv[2:]]
    runpy.run_path(str(program), run_name="__main__")


if __name__ == "__main__":
    main()
