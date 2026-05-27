"""Compatibility wrapper for the OmniAnomaly Phase-2 baseline."""

from __future__ import annotations

import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import train_phase2_baseline_swat as baseline


if __name__ == "__main__":
    if "--model" not in sys.argv:
        sys.argv.extend(["--model", "omnianomaly"])
    baseline.main()
