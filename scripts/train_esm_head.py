#!/usr/bin/env python3
"""ESM2 preparation, extraction and head training, from any working directory."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from esm_training.cli import main


if __name__ == "__main__":
    raise SystemExit(main())
