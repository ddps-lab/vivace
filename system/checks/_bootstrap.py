"""Make sibling packages importable when a check runs directly by filename."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
