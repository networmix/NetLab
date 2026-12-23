"""Find the helpers that tests share, also when only the wheel is importable."""

import sys
from pathlib import Path

# Last on the path, so that an installed NetLab is not replaced by the checkout.
sys.path.append(str(Path(__file__).resolve().parents[2]))
