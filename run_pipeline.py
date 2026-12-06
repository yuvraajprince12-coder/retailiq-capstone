#!/usr/bin/env python3
"""Convenience launcher:  python run_pipeline.py [--help]"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from retailiq.run_pipeline import main  # noqa: E402

if __name__ == "__main__":
    main()
