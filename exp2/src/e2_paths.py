"""Path setup: Exp 2 reuses the Exp 1 modules in exp1/src without modifying them."""
from __future__ import annotations
import sys
from pathlib import Path

E2_SRC = Path(__file__).resolve().parent
EXP2 = E2_SRC.parent
ROOT = EXP2.parent
EXP1_SRC = ROOT / "exp1" / "src"

for p in (str(EXP1_SRC), str(E2_SRC)):
    if p not in sys.path:
        sys.path.insert(0, p)
