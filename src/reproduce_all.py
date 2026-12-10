#!/usr/bin/env python3
"""
Regenerate the paper's telemetry results from the saved measurements. No GPU needed.

    python src/reproduce_all.py            rebuild results/ and paper/figures/
    python src/reproduce_all.py --check    rebuild in a temporary folder and compare
                                           with the published results/ (changes nothing)
    python src/reproduce_all.py --raw experiments/new_runs --out results_new
                                           analyse your own GPU runs

  Paper item                          Script                     Output in results/
  Table IV   sustained behaviour      paper_stats.py             sustained_summary.csv
  Table V    estimator ablation       thermal_estimator.py       ablation.csv, ablation_summary.csv
  Table VI   backlog                  paper_stats.py             placement_backlog.csv
  Fig. 1     framework diagram        fig_framework.py           paper/figures/fig_framework.pdf
  Fig. 2     protocol and estimators  make_figures.py            paper/figures/fig_method.pdf
  Fig. 3     throughput, temperature  paper_stats.py             paper/figures/fig_sustained.pdf
  Fig. 4     time constants           paper_stats.py             time_constants.csv
                                      make_figures.py            paper/figures/fig_time_constants.pdf
  Fig. 5     sensitivity              headroom_analysis.py       headroom_window_sweep.csv
                                      supplementary_checks.py    horizon_comparison.csv
                                      paper_stats.py             tau_cap_sensitivity.csv
                                      make_figures.py            paper/figures/fig_sensitivity.pdf
  Text       significance tests       paper_stats.py             accuracy_stats.csv
  Text       fit variants             constrained_fit_test.py    constrained_fit_test.csv
                                      headroom_analysis.py       headroom_forms.csv, headroom_oracle.csv
  Text       other quoted numbers     supplementary_checks.py    horizon_comparison.csv, delivered_rates.csv,
                                                                 run_conditions.csv, steady_state_test.csv,
                                                                 pilot_run.csv

Tables I and II are descriptive, so nothing is calculated for them. Table III (accuracy)
needs the models and Ollama: see reproduction/README.md.
"""
import argparse
import csv
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

SRC = Path(__file__).resolve().parent
ROOT = SRC.parent
PUBLISHED = ROOT / "results"
STEPS = ["thermal_estimator.py", "headroom_analysis.py", "constrained_fit_test.py",
         "paper_stats.py", "supplementary_checks.py", "make_figures.py"]
FIGURES = ["fig_framework", "fig_method", "fig_sustained", "fig_time_constants", "fig_sensitivity"]
TAGS = ["s05", "q4", "q8", "fp16"]
NUMBER = re.compile(r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")


def run_steps(raw, out):
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    env.pop("G12_RAW_DIR", None)
    env.pop("G12_OUT_DIR", None)
    if raw:
        env["G12_RAW_DIR"] = str(raw)
    if out:
        env["G12_OUT_DIR"] = str(out)
    for step in STEPS:
        print(f"\n===== {step} =====", flush=True)
        r = subprocess.run([sys.executable, str(SRC / step)], cwd=ROOT, env=env)
        if r.returncode != 0:
            sys.exit(f"{step} failed with exit code {r.returncode}")


def same(a, b):
    """Equal text, or equal numbers to within one unit in the last printed digit."""
    if a == b:
        return True
    if not (NUMBER.fullmatch(a) and NUMBER.fullmatch(b)):
        return False
    x, y = float(a), float(b)
    if "e" in (a + b).lower():
        return abs(x - y) <= 0.1 * max(abs(x), abs(y))
    if "." not in a and "." not in b:
        return False        # whole numbers (counts, settings, times) must match exactly
    digits = max(len(v.split(".")[1]) if "." in v else 0 for v in (a, b))
    return abs(x - y) <= 1.001 * 10 ** -digits


def rows_of(path):
    with open(path, newline="", encoding="utf8") as f:
        return list(csv.reader(f))


def compare(new_dir):
    expected = {p.name for p in PUBLISHED.glob("*.csv")}
    produced = {p.name for p in Path(new_dir).glob("*.csv")}
    failures = 0
    print("\n===== comparison with the published results =====")
    for name in sorted(expected | produced):
        if name not in produced:
            problem = "published, but not regenerated"
        elif name not in expected:
            problem = "regenerated, but not in the published results/"
        else:
            old, new = rows_of(PUBLISHED / name), rows_of(Path(new_dir) / name)
            problem = ""
            if [len(r) for r in old] != [len(r) for r in new]:
                problem = "different number of rows or columns"
            else:
                diffs = [(i, j, a, b) for i, (r1, r2) in enumerate(zip(old, new), 1)
                         for j, (a, b) in enumerate(zip(r1, r2)) if not same(a, b)]
                if diffs:
                    i, j, a, b = diffs[0]
                    problem = (f"{len(diffs)} value(s) differ; first: line {i}, column {old[0][j]!r}, "
                               f"published {a!r}, regenerated {b!r}")
        print(f"  {'FAIL' if problem else 'OK  '}  {name}{': ' + problem if problem else ''}")
        failures += bool(problem)
    for name in FIGURES:
        figure = Path(new_dir) / "figures" / f"{name}.pdf"
        figure_ok = figure.exists() and figure.stat().st_size > 0
        print(f"  {'OK  ' if figure_ok else 'FAIL'}  {name}.pdf (checks that it was created, not how it looks)")
        failures += not figure_ok
    return failures


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="compare with the published results without changing them")
    ap.add_argument("--raw", type=Path, help="folder with your own tc_<tag>_*.csv files (needs --out)")
    ap.add_argument("--out", type=Path, help="folder for the regenerated results")
    a = ap.parse_args()
    if a.check and (a.raw or a.out):
        ap.error("--check compares the published data, so it cannot be combined with --raw or --out")
    if a.raw and not a.out:
        ap.error("--raw needs --out, so that your results do not overwrite the published ones")
    if a.out and a.out.resolve() == PUBLISHED:
        ap.error("--out must not be the published results/ folder")
    if a.raw:
        missing = [f"tc_{t}_{k}.csv" for t in TAGS for k in ("reqs", "tel") if not (a.raw / f"tc_{t}_{k}.csv").exists()]
        if missing:
            ap.error(f"missing from {a.raw}: {', '.join(missing)} (all four runs are needed)")

    if a.check:
        with tempfile.TemporaryDirectory() as tmp:
            run_steps(None, Path(tmp))
            failures = compare(tmp)
        if failures:
            sys.exit(f"\nCHECK FAILED: {failures} problem(s).")
        print("\nCHECK PASSED: all result files match the published ones.")
    else:
        run_steps(a.raw.resolve() if a.raw else None, a.out.resolve() if a.out else None)
        print(f"\nDone. Results are in {a.out or 'results/ and paper/figures/'}.")


if __name__ == "__main__":
    main()
