#!/usr/bin/env python3
"""
Additional analysis of the repeated runs, made after the second review (2027-01-02). It uses runs that already
existed, and rounds 3 to 5 of the placement runs, whose comparison was planned before they started. No setting is tuned: windows and averaging times are the ones fixed for the main analysis.

    python src/extra_analysis.py            writes results/campaign/extra_*.csv

  extra_estimators.csv   error of every estimator, with two that use the GPU clock and power, for decode and delivered rate
  extra_tradeoff.csv     measuring time against mean error, worst error and share of runs within 5%
  extra_settings_3050.csv  other settings of the stopping rule and of the fit, for the laptop that throttles only
  extra_delivered.csv    delivered (end-to-end) rate: tokens divided by all time, with prompt processing and gaps
  extra_clock_model.csv  time per token = c / clock + m, fitted to the fixed-clock runs
  extra_horizon.csv      the estimates of the 40-minute runs against the rate after 20 and after 40 minutes
  extra_placement.csv    placement runs: finished requests and latency, where an unfinished request counts with its waiting time
  extra_placement_pairs.csv  late requests of two policies compared round by round, with a 95% t interval of the differences
  extra_saturated.csv    the estimators on the five placement runs that sent every request to the GPU, against the 20-minute rate of the same run
  extra_service.csv      tokens per second of busy time (prompt processing included), and how busy the GPU was, from 960 to 1,200 s
  extra_clients.csv      four clients: decode rate, prompt processing and CPU load against the number of clients that started with a request
  extra_power_slope.csv  RTX 3050, 300 to 1,200 s of each continuous run: decode rate lost for each watt of GPU power lost

Run campaign_analysis.py first.
"""
import csv
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import campaign_analysis as ca  # noqa: E402
import estimators as est  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA, RES = ROOT / "campaign" / "data", ROOT / "results" / "campaign"
REF, COLD, LATE = ca.REFS["ref"], (0, est.COLD_S), (2160, 2400)
WINDOWS = (60, 120, 180, 240, 300, 360, 480, 600, 720, 900)
TOGETHER_S = (0.1, 0.25, 0.5)


def scaled(x, signal, limit):
    """Cold rate times the change of a telemetry signal: last 60 s of the window against the first 60 s."""
    return x.rate(COLD) * x.tel(signal, (limit - est.WINDOW_S, limit)) / x.tel(signal, COLD)


def delivered(x):
    """(end time, tokens per second of all elapsed time) for each request of a single client."""
    ends = [0.0] + [q["end_s"] for q in x.req]
    return [(q["end_s"], q["tokens"] / (q["end_s"] - before)) for q, before in zip(x.req, ends)]


def estimates(x, series):
    """Estimator -> (rate, seconds). The clock and power versions need the decode rate and skip other series."""
    out = {m: (f(series)["rate"], f(series)["cost_s"]) for m, f in ca.METHODS.items()}
    out["direct_900"] = (est.direct(series, 900)["rate"], 900)
    if series is x.series:
        out["clock_300"] = (scaled(x, x.clock, est.FIT_S), est.FIT_S)
        out["power_300"] = (scaled(x, x.power, est.FIT_S), est.FIT_S)
    return out


def busy(x, window):
    """Share of the window in which the GPU worked on a request (one request at a time)."""
    a, b = window
    return sum(max(0.0, min(q["end_s"], b) - max(q["start_s"], a)) for q in x.req) / (b - a)


def paired(a, b):
    """Mean of a - b over the rounds, and its 95% t interval."""
    d = np.subtract(a, b)
    half = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / math.sqrt(len(d))
    return d.mean(), d.mean() - half, d.mean() + half


def clock_model(mhz, rate):
    """Least squares for 1/rate = c/f + m; returns c, m, the share of m at the highest clock and R^2."""
    f, y = np.asarray(mhz, float), 1 / np.asarray(rate, float)
    a = np.c_[1 / f, np.ones_like(f)]
    (c, m), *_ = np.linalg.lstsq(a, y, rcond=None)
    return c, m, m / (c / f.max() + m), 1 - ((y - a @ [c, m]) ** 2).sum() / ((y - y.mean()) ** 2).sum()


def started_together(starts, width):
    s = np.asarray(starts)
    return np.array([int((np.abs(s - v) < width).sum()) - 1 for v in s])


def summary(rows):
    """rows: (configuration, error). Mean over configurations, worst run, share of runs within 5%."""
    by = defaultdict(list)
    for k, e in rows:
        by[k].append(abs(e))
    flat = [e for v in by.values() for e in v]
    return float(np.mean([np.mean(v) for v in by.values()])), max(flat), 100 * float(np.mean([e <= ca.RELIABLE_ERR for e in flat]))


def main():
    runs, _ = ca.load(DATA)
    r = ca.r
    single = [x for x in runs if x.part in ("main", "workload")]

    rows = []
    for x in single:
        kinds = [("decode", x.series, x.rate(REF))]
        if x.part == "main":
            s = delivered(x)
            kinds.append(("delivered", s, est.mean(est.window(s, *REF))))
        for kind, series, ref in kinds:
            for m, (rate, cost) in estimates(x, series).items():
                rows.append((x.device, x.part, x.id, x.tag, x.work, kind, m, r(rate), r(ref), r(100 * (rate / ref - 1)), r(cost, 0)))
    ca.write(RES, "extra_estimators.csv", ("device", "part", "run", "model", "workload", "rate_type", "estimator", "estimate_tok_s",
                                           "ref_tok_s", "error_pct", "measuring_s"), rows)

    rows, main_runs = [], [x for x in runs if x.part == "main"]
    versions = {"direct": lambda x, w: est.direct(x.series, w)["rate"], "fit": lambda x, w: est.exponential(x.series, w)["rate"],
                "clock": lambda x, w: scaled(x, x.clock, w), "power": lambda x, w: scaled(x, x.power, w)}
    for name, f in versions.items():
        for w in WINDOWS:
            e = [((x.device, x.tag), 100 * (f(x, w) / x.rate(REF) - 1)) for x in main_runs]
            hot = [(k, v) for k, v in e if "3050" in k[0]]
            rows.append((name, w, *(r(v) for v in summary(e)), *(r(v) for v in summary(hot))))
    ca.write(RES, "extra_tradeoff.csv", ("estimator", "window_s", "error_pct_mean", "error_pct_worst", "share_within_5pct",
                                         "rtx3050_mean", "rtx3050_worst", "rtx3050_share_within_5pct"), rows)

    rows, hot = [], [x for x in main_runs if "3050" in x.device]
    kinds = [("stopping_rule", f"tolerance {tol:.0%}, gap {gap:.0f} s", lambda s, tol=tol: est.plateau(s, tol), {"PLATEAU_GAP_S": gap, "PLATEAU_MIN_S": est.WINDOW_S + gap})
             for tol in (0.01, 0.02, 0.03, 0.05) for gap in (60.0, 120.0, 180.0)]
    kinds += [("fit_300", f"tau at most {top} s", est.exponential, {"TAU_GRID": [20.0 * k for k in range(1, top // 20 + 1)]}) for top in (300, 600, 900, 1200)]
    for name, setting, f, settings in kinds:                                 # the same settings as in campaign_analysis.py
        got = ca.with_settings(lambda f=f: [(x, f(x.series)) for x in hot], **settings)
        mean, worst, share = summary([(x.tag, 100 * (g["rate"] / x.rate(REF) - 1)) for x, g in got])
        rows.append((name, setting, r(mean), r(worst), r(share), r(np.mean([g["cost_s"] for _, g in got]), 0), sum(bool(g["flag"]) for _, g in got)))
    ca.write(RES, "extra_settings_3050.csv", ("estimator", "setting", "error_pct_mean", "error_pct_worst", "share_within_5pct", "measuring_s_mean", "runs_flagged"), rows)

    rows = []
    for (dev, tag), rs in ca.groups(main_runs, lambda x: (x.device, x.tag)).items():
        s = [delivered(x) for x in rs]
        c, h = (float(np.mean([est.mean(est.window(v, *w)) for v in s])) for w in (COLD, REF))
        rows.append((dev, tag, len(rs), r(c), r(h), r(100 * (1 - h / c))))
    ca.write(RES, "extra_delivered.csv", ("device", "model", "runs", "cold_tok_s", "rate_20min_tok_s", "loss_pct"), rows)

    lock = defaultdict(list)
    with open(RES / "q5_fixed_clocks.csv", newline="", encoding="utf8") as f:
        for q in csv.DictReader(f):
            lock[q["model"]].append((float(q["measured_mhz"]), float(q["tok_s"])))
    rows = []
    for tag, v in lock.items():
        c, m, share, r2 = clock_model(*zip(*v))
        rows.append((tag, len(v), r(1000 * c, 0), r(1000 * c / max(f for f, _ in v), 3), r(1000 * m, 3), r(100 * share, 1), r(r2, 4)))
    ca.write(RES, "extra_clock_model.csv", ("model", "runs", "kilocycles_per_token", "clock_part_ms_at_highest_clock", "fixed_part_ms", "fixed_share_pct", "r2"), rows)

    rows = [(x.device, x.id, m, r(rate), r(x.rate(REF)), r(x.rate(LATE)), r(100 * (rate / x.rate(REF) - 1)), r(100 * (rate / x.rate(LATE) - 1)))
            for x in runs if x.part == "long" for m, (rate, _) in estimates(x, x.series).items()]
    ca.write(RES, "extra_horizon.csv", ("device", "run", "estimator", "estimate_tok_s", "rate_20min", "rate_40min", "error_20min_pct",
                                        "error_40min_pct"), rows)

    rows, late = [], defaultdict(dict)
    for x in sorted((x for x in runs if x.part == "placement"), key=lambda x: x.id):
        with open(DATA / x.device / "placement" / x.id / "arrivals.csv", newline="", encoding="utf8") as f:
            q = [(float(i["arrival_s"]), float(i["latency_s"]) if i["latency_s"] else math.nan) for i in csv.DictReader(f)]
        wait = [lat if math.isfinite(lat) else x.meta["load_s"] - t for t, lat in q]        # at least this long
        done = sum(math.isfinite(lat) for _, lat in q)
        late[x.meta["policy"]][x.meta["seed"]] = 100 * sum(not lat <= x.meta["deadline_s"] for _, lat in q) / len(q)      # unfinished is late
        rows.append((x.device, x.id, x.meta["policy"], len(q), r(100 * done / len(q)), r(np.percentile(wait, 50)), r(np.percentile(wait, 95)),
                     int(done < len(q))))
    ca.write(RES, "extra_placement.csv", ("device", "run", "policy", "requests", "finished_pct", "p50_s", "p95_s", "latency_is_lower_bound"), rows)
    rows = []
    for a, b in (("split_cold", "split_stopping_rule"), ("split_stopping_rule", "deadline_moving_average")):
        assert sorted(late[a]) == sorted(late[b])                                          # the same arrivals in each round
        pairs = [(late[a][k], late[b][k]) for k in sorted(late[a])]
        rows.append((a, b, len(pairs), sum(i > j for i, j in pairs), *(r(v) for v in paired(*zip(*pairs)))))
    ca.write(RES, "extra_placement_pairs.csv", ("policy", "compared_with", "rounds", "rounds_with_more_late", "difference_points", "low95", "high95"), rows)

    placed = sorted((x for x in runs if x.part == "placement"), key=lambda x: x.id)
    rows = [(x.device, x.id, m, sec, r(rate), r(x.rate(REF)), r(100 * (rate / x.rate(REF) - 1)))
            for x in placed if x.meta["policy"] == "split_cold" for m, (rate, sec) in estimates(x, x.series).items()]
    ca.write(RES, "extra_saturated.csv", ("device", "run", "estimator", "measuring_s", "estimate_tok_s", "rate_20min_tok_s", "error_pct"), rows)
    rows = []
    for x in placed + [x for x in main_runs if (x.device, x.tag) == (placed[0].device, placed[0].tag)]:
        q = [i for i in x.req if REF[0] < i["end_s"] <= REF[1]]
        rows.append((x.part, x.id, x.meta.get("policy", "continuous load"), x.meta["started"][:10], r(100 * busy(x, REF)),
                     r(np.mean([i["tokens"] / (i["end_s"] - i["start_s"]) for i in q])), r(x.rate(REF))))
    ca.write(RES, "extra_service.csv", ("part", "run", "policy", "day", "busy_pct", "service_tok_s", "decode_tok_s"), rows)

    rows = []
    for x in (x for x in runs if x.work == "par4"):
        rate = np.array([q["tokens"] / q["decode_s"] for q in x.req])
        for width in TOGETHER_S:
            k = started_together([q["start_s"] for q in x.req], width)
            for n in range(4):
                if (k == n).any():
                    rows.append((x.device, x.id, width, n, int((k == n).sum()), r(np.median(rate[k == n])),
                                 r(np.median([q["prompt_s"] for q, i in zip(x.req, k) if i == n]), 3),
                                 r(np.mean([x.tel(x.cpu, (q["start_s"], q["end_s"])) for q, i in zip(x.req, k) if i == n]), 1)))
    ca.write(RES, "extra_clients.csv", ("device", "run", "together_within_s", "others_started_together", "requests", "median_decode_tok_s", "median_prompt_s", "cpu_pct"), rows)
    rows = []
    for x in (x for x in main_runs if "3050" in x.device):
        w = [(t, t + 60) for t in range(300, 1200, 60)]
        p, y = [x.tel(x.power, k) for k in w], [x.rate(k) for k in w]
        slope = np.polyfit(p, y, 1)[0]
        rows.append((x.device, x.id, r(min(p)), r(max(p)), r(slope), r(100 * slope / x.rate(REF)), r(np.corrcoef(p, y)[0, 1], 3)))
    ca.write(RES, "extra_power_slope.csv", ("device", "run", "power_min_w", "power_max_w", "tok_s_per_w", "pct_of_20min_rate_per_w", "correlation"), rows)
    print("wrote", ", ".join(sorted(p.name for p in RES.glob("extra_*.csv"))))


if __name__ == "__main__":
    main()
