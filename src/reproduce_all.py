#!/usr/bin/env python3
"""
Regenerate every table and figure in the paper's Results section from the raw
measurements in experiments/raw/.

    python src/reproduce_all.py

Order matters: paper_stats.py reads results/ablation.csv written by
thermal_estimator.py.

  Paper item                         Script                      Output
  Table VII  estimator ablation      thermal_estimator.py        results/ablation*.csv
  Table VIII sensitivity (window)    headroom_analysis.py        results/headroom_*.csv
  Sec. XI    constrained fit         constrained_fit_test.py     results/constrained_fit_test.csv
  Table V    sustained behaviour     paper_stats.py              results/sustained_summary.csv
  Table VI   time constants          paper_stats.py              results/time_constants.csv
  Table VIII sensitivity (tau cap)   paper_stats.py              results/tau_cap_sensitivity.csv
  Table IX   placement backlog       paper_stats.py              results/placement_backlog.csv
  Sec. VIII-A significance tests     paper_stats.py              results/accuracy_stats.csv
  Fig. 1                             paper_stats.py              paper/figures/fig_sustained.pdf

The accuracy reproduction (Table IV) needs Ollama and the baseline's code; see
reproduction/README.md (run_repro.py, then finalize.py).
"""
import subprocess
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent
STEPS = ["thermal_estimator.py", "headroom_analysis.py", "constrained_fit_test.py", "paper_stats.py"]

for step in STEPS:
    print(f"\n===== {step} =====", flush=True)
    r = subprocess.run([sys.executable, str(SRC / step)], cwd=SRC.parent)
    if r.returncode != 0:
        sys.exit(f"{step} failed with exit code {r.returncode}")
print("\nAll results regenerated in results/ and paper/figures/.")
