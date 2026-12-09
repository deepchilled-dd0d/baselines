"""Compatibility entrypoint for the four-task score summarizer."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from run.scripts.summarize import (TASKS, PROMPT_TASKS, summarize, load_uiematrix, load_promptmatrix, main)

if __name__ == "__main__":
    main()
