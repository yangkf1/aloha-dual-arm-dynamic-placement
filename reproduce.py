"""Run the historical optimization baseline from the workspace root."""

from pathlib import Path
from runpy import run_path


if __name__ == "__main__":
    run_path(str(Path(__file__).resolve().parent / "baseline" / "reproduce.py"), run_name="__main__")
