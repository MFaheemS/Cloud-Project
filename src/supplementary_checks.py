#!/usr/bin/env python3
"""
Numbers quoted in the paper's text that the other scripts do not produce.

Outputs (in results/)
  horizon_comparison.csv   +A vs. +A+B at equal measurement time, 120-600 s
  delivered_rates.csv      decode rate vs. tokens delivered per second, and the
                           backlog if the device is loaded at its steady decode rate
  run_conditions.csv       GPU temperature at the start of load for each run
  steady_state_test.csv    Q4 vs. Q8 steady decode rate, and how independent the
                           requests within each run are
  pilot_run.csv            the uncontrolled pilot run (its model was not recorded)

Run:  python src/supplementary_checks.py
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paper_stats import (GPU_RESIDENT, NAMES, PEAK_W, STEADY_FROM, SW_THERMAL,  # noqa: E402
                         delivered, delivered_rate, load_req_tokens, load_tel, write_csv)
from paths import OUT, RAW  # noqa: E402
from thermal_estimator import fit_steady_state  # noqa: E402

HORIZONS = (120, 180, 240, 300, 360, 420, 450, 480, 540, 600)


def horizon_comparison():
    """Both methods get the same measurement time L. The error is against the
    mean decode rate after 700 s, over the three GPU-resident runs."""
    rows = []
    for L in HORIZONS:
        row = {"measurement_s": L}
        errs = {"+A": [], "+A+B": []}
        for tag in GPU_RESIDENT:
            el, _, y = load_req_tokens(tag)
            truth = y[el >= STEADY_FROM].mean()
            est = {
                "+A": y[(el >= L - 60) & (el <= L)].mean(),
                "+A+B": fit_steady_state([(t, v) for t, v in zip(el, y) if t <= L]),
            }
            for m, v in est.items():
                errs[m].append(abs(v - truth) / truth * 100)
                row[f"{m}_{tag}_err_pct"] = round(float(errs[m][-1]), 1)
        for m, e in errs.items():
            row[f"{m}_mape_pct"] = round(float(np.mean(e)), 1)
        row["lower_error"] = "+A+B" if np.mean(errs["+A+B"]) < np.mean(errs["+A"]) else "+A"
        rows.append(row)
    write_csv(OUT / "horizon_comparison.csv", rows)
    return rows


def delivered_rates():
    rows = []
    for tag in GPU_RESIDENT:
        el, _, y = load_req_tokens(tag)
        decode = float(y[el >= STEADY_FROM].mean())
        steady = delivered_rate(tag, STEADY_FROM, np.inf)
        _, dt, tok = delivered(tag)
        q = 0.0
        for d, k in zip(dt, tok):
            q = max(0.0, q + decode * d - k)
        rows.append({
            "tag": tag, "config": NAMES[tag],
            "first_60s_decode_tok_s": round(float(y[el <= PEAK_W].mean()), 1),
            "first_60s_delivered_tok_s": round(delivered_rate(tag, 0, PEAK_W), 1),
            "steady_decode_tok_s": round(decode, 1),
            "steady_delivered_tok_s": round(steady, 1),
            "delivered_below_decode_pct": round((1 - steady / decode) * 100, 1),
            "backlog_s_if_loaded_at_steady_decode_rate": round(q / steady, 1),
        })
    write_csv(OUT / "delivered_rates.csv", rows)
    return rows


def run_conditions():
    rows = []
    for tag in ["s05", "q4", "q8", "fp16"]:
        tel = load_tel(tag)
        rows.append({"tag": tag, "config": NAMES[tag],
                     "temp_at_load_start_c": round(float(tel["temp"][:20].mean()), 1),
                     "note": "mean of the first 20 samples (about 1 s) of load"})
    write_csv(OUT / "run_conditions.csv", rows)
    return rows


def steady_state_test():
    rows, samples = [], {}
    for tag in ("q4", "q8"):
        el, _, y = load_req_tokens(tag)
        v = samples[tag] = y[el >= STEADY_FROM]
        r1 = float(np.corrcoef(v[:-1], v[1:])[0, 1])
        rows.append({"quantity": f"{NAMES[tag]} steady decode rate (tok/s)",
                     "value": round(float(v.mean()), 2), "n": len(v),
                     "lag1_autocorrelation": round(r1, 2),
                     "approx_effective_n": round(len(v) * (1 - r1) / (1 + r1))})
    a, b = samples["q4"], samples["q8"]
    t = stats.ttest_ind(a, b, equal_var=False)
    ci = t.confidence_interval(0.95)
    rows.append({"quantity": f"Q4 minus Q8 (Welch p={t.pvalue:.3f}; 95% CI {ci.low:.2f} to {ci.high:.2f}; "
                             "assumes independent requests)",
                 "value": round(float(a.mean() - b.mean()), 2), "n": "",
                 "lag1_autocorrelation": "", "approx_effective_n": ""})
    write_csv(OUT / "steady_state_test.csv", rows)
    return rows


def pilot_run():
    if not (RAW / "pilot_reqs.csv").exists():
        print("pilot run: not in this data folder, skipped")
        return []
    with open(RAW / "pilot_tel.csv", encoding="utf8") as f:
        tel = list(csv.DictReader(f))
    with open(RAW / "pilot_reqs.csv", encoding="utf8") as f:
        req = list(csv.DictReader(f))
    t = np.array([float(r["ts"]) for r in tel])
    t -= t[0]
    temp = np.array([float(r["temp"]) for r in tel])
    mhz = np.array([float(r["sm_mhz"]) for r in tel])
    thr = np.array([int(r["throttle"]) for r in tel])
    el = np.array([float(r["elapsed"]) for r in req])
    y = np.array([float(r["tok_s"]) for r in req])
    first, last = y[el <= PEAK_W].mean(), y[el >= STEADY_FROM].mean()
    values = [
        ("first recorded temperature (C)", round(float(temp[0]), 1)),
        ("time to reach 87 C, from the start of recording (s)", round(float(t[np.argmax(temp >= 87)]), 1)),
        ("samples with thermal slowdown (%)", round(float(((thr & SW_THERMAL) > 0).mean() * 100), 1)),
        ("median SM clock, 0-60 s (MHz)", round(float(np.median(mhz[t < 60])))),
        ("decode rate, first 60 s (tok/s)", round(float(first), 1)),
        ("decode rate, after 700 s (tok/s)", round(float(last), 1)),
        ("loss (%)", round(float((1 - last / first) * 100), 1)),
    ]
    rows = [{"quantity": k, "value": v} for k, v in values]
    write_csv(OUT / "pilot_run.csv", rows)
    return rows


def main():
    for fn in (horizon_comparison, delivered_rates, run_conditions, steady_state_test, pilot_run):
        rows = fn()
        print(f"\n== {fn.__name__}")
        if rows:
            print(" | ".join(rows[0]))
        for r in rows:
            print(" | ".join(str(v) for v in r.values()))


if __name__ == "__main__":
    main()
