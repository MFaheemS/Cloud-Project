"""Input and output folders shared by the analysis scripts.

By default the scripts read the published measurements in experiments/raw/ and
write to results/ and paper/figures/. reproduce_all.py sets the two environment
variables below when it is given --raw or --out (or --check), so that new data
and test runs never overwrite the published files.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = Path(os.environ.get("G12_RAW_DIR", ROOT / "experiments" / "raw")).resolve()
_out = os.environ.get("G12_OUT_DIR")
OUT = Path(_out).resolve() if _out else ROOT / "results"
FIG = OUT / "figures" if _out else ROOT / "paper" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
