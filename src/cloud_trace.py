#!/usr/bin/env python3
"""
Placement runs with the response times of a real cloud service instead of the assumed 3 s. No GPU and no cloud account are needed.

    python src/cloud_trace.py                          use the stored results/campaign/cloud_trace_quantiles.csv and cloud_trace_services.csv
    python src/cloud_trace.py --trace BurstGPT_3.csv   first compute these two files again from the original file (232 MB)

Source: BurstGPT, a log of requests to the GPT services of Azure (Wang et al., KDD 2025, doi 10.1145/3711896.3737413, CC BY 4.0).
File: https://github.com/HPMLL/BurstGPT/releases/download/v2.0/BurstGPT_3.csv
The rules (campaign/ANALYSIS_PLAN.md, 2027-01-02) were written before any response time was looked at. None of the three policies
uses the cloud time to choose, so the recorded decisions of the real runs are valid for any cloud time.

Output in results/campaign/: cloud_trace_quantiles.csv, cloud_trace_services.csv, cloud_trace_placement.csv
"""
import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES, DATA = ROOT / "results" / "campaign", ROOT / "campaign" / "data" / "rtx-3050-laptop-gpu" / "placement"
SHA256 = "2299986a07388aa303ec2c41d1131e756db650a39ed6ef9dfe7cc3d7f9a43b8f"
TOKENS = (115, 141)                        # 128 tokens +- 10%
DRAWS, SEED = 1000, 20270102
LEVELS = np.linspace(0, 1, 1001)
NAMES = {"ChatGPT": "GPT-3.5", "GPT-4": "GPT-4"}


def read_trace(path):
    """{service: (selected response times, requests, requests without an answer)}"""
    times, n, failed = defaultdict(list), defaultdict(int), defaultdict(int)
    with open(path, newline="", encoding="utf8") as f:
        rows = csv.reader(f)
        head = next(rows)
        m, e, a = (head.index(k) for k in ("Model", "Elapsed time", "Response tokens"))
        for q in rows:
            tokens, name = float(q[a] or 0), NAMES[q[m]]
            n[name] += 1
            failed[name] += tokens == 0
            if q[e] and TOKENS[0] <= tokens <= TOKENS[1]:
                times[name].append(float(q[e]))
    return {k: (np.array(times[k]), n[k], failed[k]) for k in sorted(n)}


def late_shares(runs, quantiles, fail, rng, draws=DRAWS):
    """runs: [(latency or None for a cloud request, deadline)] -> late share in % for every draw, the 95th percentile of the
    latency, and the late share if a cloud request that took exactly the deadline is late too."""
    lat, deadline = runs
    cloud = np.array([x is None for x in lat])
    edge = np.array([0.0 if x is None else x for x in lat])
    late, p95, strict = np.empty(draws), np.empty(draws), np.empty(draws)
    for k in range(draws):
        x = edge.copy()
        t = np.interp(rng.random(cloud.sum()), LEVELS, quantiles)
        t[rng.random(cloud.sum()) < fail] = math.inf
        x[cloud] = t
        late[k] = 100 * np.mean(x > deadline)
        strict[k] = 100 * np.mean((x > deadline) | (cloud & (x >= deadline)))          # the log has whole seconds, so 5 s may be a little more
        p95[k] = np.sort(x)[math.ceil(0.95 * len(x)) - 1]
    return late, p95, strict


def write(name, head, rows):
    with open(RES / name, "w", newline="", encoding="utf8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(head), w.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trace", type=Path)
    a = ap.parse_args()
    if a.trace:
        h = hashlib.sha256()
        with open(a.trace, "rb") as f:
            while block := f.read(1 << 22):
                h.update(block)
        assert h.hexdigest() == SHA256, "this is not BurstGPT_3.csv of release v2.0"
        d = read_trace(a.trace)
        write("cloud_trace_services.csv", ("service", "requests", "without_answer", "selected", "median_s", "p95_s", "above_5s_pct"),
              [(k, n, bad, len(t), round(float(np.median(t)), 3), round(float(np.quantile(t, 0.95)), 3), round(100 * float(np.mean(t > 5)), 2))
               for k, (t, n, bad) in d.items()])
        write("cloud_trace_quantiles.csv", ("level", *d), [(round(float(q), 3), *(round(float(v), 3) for v in row))
                                                           for q, row in zip(LEVELS, np.column_stack([np.quantile(t, LEVELS) for t, _, _ in d.values()]))])
    with open(RES / "cloud_trace_quantiles.csv", newline="", encoding="utf8") as f:
        table = list(csv.DictReader(f))
    with open(RES / "cloud_trace_services.csv", newline="", encoding="utf8") as f:
        services = {r["service"]: r for r in csv.DictReader(f)}
    rows = []
    for name, s in services.items():
        print(name, s)
        q, fail = np.array([float(r[name]) for r in table]), int(s["without_answer"]) / int(s["requests"])
        for folder in sorted(DATA.iterdir()):
            m = json.loads((folder / "meta.json").read_text(encoding="utf8"))
            with open(folder / "arrivals.csv", newline="", encoding="utf8") as f:
                lat = [None if r["on_edge"] == "0" else float(r["latency_s"] or math.inf) for r in csv.DictReader(f)]
            late, p95, strict = late_shares((lat, m["deadline_s"]), q, fail, np.random.default_rng(SEED))
            rows.append((name, folder.name, m["policy"], len(lat), sum(x is None for x in lat), round(float(late.mean()), 2),
                         *(round(float(v), 2) for v in np.quantile(late, (0.025, 0.975))), round(float(np.median(p95)), 2) if np.isfinite(np.median(p95)) else "",
                         round(float(strict.mean()), 2)))
            print("  ", *rows[-1])
    write("cloud_trace_placement.csv", ("service", "run", "policy", "requests", "cloud_requests", "late_pct", "late_low", "late_high", "p95_s", "late_pct_if_5s_is_late"), rows)


if __name__ == "__main__":
    main()
