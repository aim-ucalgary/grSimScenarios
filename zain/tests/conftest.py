"""Make ``motion`` importable when pytest runs from the repo root or from zain/."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
