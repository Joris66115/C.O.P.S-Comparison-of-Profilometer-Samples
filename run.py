#!/usr/bin/env python3
"""Start C.O.P.S. (Comparison of Profilometer Samples) without installing it.

    python3 run.py              menu; folders are chosen with dialogs
    python3 run.py prepare ...  same commands and options as 'python -m profilometer_comparison'

Requires numpy and Pillow (python3 -m pip install numpy Pillow).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

try:
    import numpy  # noqa: F401
    import PIL  # noqa: F401
except ImportError:
    sys.exit("numpy and Pillow are needed. Install them with:\n  python3 -m pip install numpy Pillow")

from profilometer_comparison.__main__ import main

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))  # without arguments: the menu
