"""Thin launcher for the canonical independent evaluation implementation."""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from lsda_gca.evaluation import main

if __name__ == '__main__':
    sys.exit(main())
