#!/usr/bin/env python3
"""
Analysis of the repeated runs, exactly as fixed in campaign/ANALYSIS_PLAN.md.

    python src/campaign_analysis.py                    analyse campaign/data/
    python src/campaign_analysis.py --add data_x.zip   first unpack the file sent back by another machine
    python src/campaign_analysis.py --data D --out O   use other folders

Output in results/campaign/ (one source file for each number in the paper):
  devices.csv             machines, driver and software versions, idle and room temperature
  runs.csv                one row per valid run
  rejected.csv            every rejected run with its reason
  q1_loss.csv             question 1: loss from the cold to the 20-minute sustained rate
  q2_equivalence.csv      question 2: two one-sided tests, 4-bit against 8-bit
  q3_estimates.csv        question 3: every estimator on every run
  q3_summary.csv          question 3: error, time, flags, and the main comparison (question 4: other workloads)
  q3_sensitivity.csv      question 3: other settings
  q5_fixed_clocks.csv     question 5: rate and power at fixed clocks
  q5_prediction.csv       question 5: does the fixed-clock rate explain the sustained rate?
  long_run.csv            the 40-minute run
  time_constants.csv      exploratory (not in the plan): full-run time constants of rate and temperature
"""
import argparse
import csv
import gzip
import json
import math
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import estimators as est  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
REFS = {"ref": (960, 1200), "ref_900": (900, 1200), "ref_1080": (1080, 1200)}
COLD = (0, est.COLD_S)
FALLING_PCT_MIN = -0.5
MARGIN = math.log(1.05)          # symmetric on the log scale, so slightly stricter than -5%
RELIABLE_ERR, RELIABLE_SHARE = 5.0, 90.0
PREDICT_ERR = 5.0
THERMAL = 0x20 | 0x40            # NVML software and hardware thermal slowdown
BIN_S = 10.0                     # bins for the total rate of several clients
BOOT, SEED = 10000, 20261230
MODELS = {"q05b_q4": "Qwen2.5 0.5B 4-bit", "q15b_q4": "Qwen2.5 1.5B 4-bit", "q15b_q8": "Qwen2.5 1.5B 8-bit",
          "l1b_q4": "Llama 3.2 1B 4-bit", "l1b_q8": "Llama 3.2 1B 8-bit",
          "l3b_q4": "Llama 3.2 3B 4-bit", "l3b_q8": "Llama 3.2 3B 8-bit"}
METHODS = {
    "cold_60": est.cold,
    "direct_300": est.direct,
    "exp_300_free": lambda s: est.exponential(s, bounded=False),
    "exp_300_bounded": est.exponential,
    "stopping_rule": est.plateau,
}


# ------------------------------------------------------------------ loading
def total_rate(rows, load_s):
    """Total delivered tokens per second of all clients: each request's tokens are spread
    evenly from its start to its end, and summed in 10-s bins."""
    n = int(load_s // BIN_S)
    out = np.zeros(n)
    for r in rows:
        a, b = r["start_s"], r["end_s"]
        for k in range(int(a // BIN_S), min(n - 1, int(b // BIN_S)) + 1):
            out[k] += r["tokens"] * max(0.0, min(b, (k + 1) * BIN_S) - max(a, k * BIN_S)) / (b - a)
    return [((k + 1) * BIN_S, v / BIN_S) for k, v in enumerate(out)]


class Run:
    def __init__(self, folder):
        self.meta = json.loads((folder / "meta.json").read_text(encoding="utf8"))
        self.id, self.part, self.device = folder.name, folder.parent.name, folder.parents[1].name
        self.tag, self.work, self.rep = self.meta["model_tag"], self.meta["workload"], self.meta.get("rep")
        self.laptop = self.meta["machine"]["battery"]
        with open(folder / "requests.csv", newline="", encoding="utf8") as f:
            self.req = [{k: v if k == "done_reason" else float(v) for k, v in r.items()} for r in csv.DictReader(f)]
        with gzip.open(folder / "telemetry.csv.gz", "rt", newline="", encoding="utf8") as f:
            tel = [r for r in csv.DictReader(f) if r["phase"] == "load"]
        num = lambda k: np.array([float(r[k]) if r[k] else math.nan for r in tel])  # noqa: E731
        self.t = num("t") - self.meta["load_start_t"]
        self.temp, self.power, self.clock, self.cpu = num("temp_c"), num("power_w"), num("sm_mhz"), num("cpu_pct")
        self.thermal = np.array([bool(int(r["throttle"] or 0) & THERMAL) for r in tel])
        if self.meta["workload_settings"]["clients"] > 1:
            self.series = total_rate(self.req, self.meta["load_s"])
        else:
            self.series = [(r["end_s"], r["tok_s"]) for r in self.req]

    def rate(self, w):
        return est.mean(est.window(self.series, *w))

    def tel(self, values, w):
        return float(np.nanmean(values[(self.t > w[0]) & (self.t <= w[1])]))

    def joule_per_token(self, w):
        tokens = sum(r["tokens"] for r in self.req if w[0] < r["end_s"] <= w[1])
        return self.tel(self.power, w) * (w[1] - w[0]) / tokens

    def slope(self):
        """Slope from 800 to 1,200 s, in percent of the mean rate per minute."""
        p = np.array([(t, y) for t, y in self.series if 800 < t <= 1200])
        return 100 * 60 * np.polyfit(p[:, 0], p[:, 1], 1)[0] / p[:, 1].mean()


def load(data):
    runs, rejected = [], []
    for meta in sorted(Path(data).glob("*/*/*/meta.json")):
        if meta.parents[2].name.startswith("smoke_"):
            continue
        m = json.loads(meta.read_text(encoding="utf8"))
        if meta.parents[1].name == "rejected":
            rejected.append((meta.parents[2].name, meta.parent.name, m.get("started"), m.get("reason")))
        elif m.get("valid") is True:
            runs.append(Run(meta.parent))
    return runs, rejected


def add_zip(path, data):
    """Unpack data_<gpu>.zip without replacing any measured run."""
    with zipfile.ZipFile(path) as z:
        files = [i for i in z.infolist() if not i.is_dir()]
        clash = [i.filename for i in files if (Path(data) / i.filename).exists()
                 and (Path(data) / i.filename).read_bytes() != z.read(i)
                 and not i.filename.endswith(("room_log.csv", "idle_reference.json"))]
        if clash:
            sys.exit(f"{path}: {len(clash)} file(s) differ from runs already in {data}, for example {clash[0]}. Nothing was unpacked.")
        z.extractall(data, files)
    print(f"added {Path(path).name}: {sum(i.filename.endswith('meta.json') for i in files)} runs")


# ------------------------------------------------------------------ helpers
def r(x, n=2):
    return "" if x is None or (isinstance(x, float) and math.isnan(x)) else round(float(x), n)


def sd(xs):
    return float(np.std(xs, ddof=1)) if len(xs) > 1 else math.nan


def t_interval(xs, level=0.95):
    if len(xs) < 2:
        return math.nan, math.nan
    h = stats.t.ppf((1 + level) / 2, len(xs) - 1) * sd(xs) / math.sqrt(len(xs))
    return float(np.mean(xs)) - h, float(np.mean(xs)) + h


def groups(items, key):
    out = defaultdict(list)
    for i in items:
        out[key(i)].append(i)
    return dict(sorted(out.items(), key=lambda kv: str(kv[0])))


def write(out, name, header, rows):
    with open(out / name, "w", newline="", encoding="utf8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


# ------------------------------------------------------------------ runs and devices
def describe(runs, data, out):
    rows, warnings = [], []
    for dev, rs in groups(runs, lambda x: x.device).items():
        m = rs[0].meta["machine"]
        get = lambda k: sorted({str(x.meta["machine"].get(k)) for x in rs})  # noqa: E731
        idle, room = Path(data) / dev / "idle_reference.json", Path(data) / dev / "room_log.csv"
        temps = []
        if room.exists():
            with open(room, newline="", encoding="utf8") as f:
                temps = [float(x["room_c"]) for x in csv.DictReader(f) if x["room_c"]]
        rows.append((dev, m["gpu"], m["vram_mib"], m["default_power_limit_w"], m["max_sm_mhz"], "/".join(get("driver")),
                     "/".join(get("ollama")), "laptop" if m["battery"] else "desktop", len(rs),
                     json.loads(idle.read_text())["idle_c"] if idle.exists() else "",
                     min(temps, default=""), max(temps, default=""), len(temps)))
        for k in ("driver", "ollama", "vbios"):
            if len(get(k)) > 1:
                warnings.append(f"{dev}: {k} changed between runs: {', '.join(get(k))}")
    for tag, rs in groups(runs, lambda x: x.tag).items():
        if len({x.meta["model_digest"] for x in rs}) > 1:
            warnings.append(f"{tag}: the model file is not the same on every machine")
    write(out, "devices.csv", ("device", "gpu", "vram_mib", "power_limit_w", "max_clock_mhz", "driver", "ollama", "type",
                               "valid_runs", "idle_c", "room_min_c", "room_max_c", "room_readings"), rows)

    rows = []
    for x in runs:
        if x.part not in ("main", "workload", "long"):
            continue
        w = REFS["ref"]
        cold = x.rate(COLD)
        rows.append((x.device, x.part, x.id, x.tag, x.work, x.rep, x.meta["started"], x.meta["gate"]["start_c"],
                     r(cold), *(r(x.rate(v)) for v in REFS.values()), r(100 * (1 - x.rate(w) / cold)), r(x.slope(), 3),
                     int(x.slope() < FALLING_PCT_MIN), r(x.tel(x.temp, w), 1), r(x.tel(x.power, COLD), 1), r(x.tel(x.power, w), 1),
                     r(x.tel(x.clock, COLD), 0), r(x.tel(x.clock, w), 0), r(x.joule_per_token(COLD), 3), r(x.joule_per_token(w), 3),
                     r(100 * x.tel(x.thermal.astype(float), w), 1), r(np.nanmean(x.cpu), 1)))
    write(out, "runs.csv", ("device", "part", "run", "model", "workload", "rep", "started", "start_c", "cold_tok_s",
                            "ref_960_tok_s", "ref_900_tok_s", "ref_1080_tok_s", "loss_pct", "slope_pct_per_min", "still_falling",
                            "ref_temp_c", "cold_power_w", "ref_power_w", "cold_clock_mhz", "ref_clock_mhz", "cold_j_per_token",
                            "ref_j_per_token", "ref_thermal_slowdown_pct", "cpu_pct"), rows)
    return warnings


# ------------------------------------------------------------------ question 1 (and 4)
def q1(runs, out):
    rows = []
    for (dev, tag, work), rs in groups([x for x in runs if x.part in ("main", "workload")],
                                       lambda x: (x.device, x.tag, x.work)).items():
        cold, ref = [x.rate(COLD) for x in rs], [x.rate(REFS["ref"]) for x in rs]
        loss = {k: [100 * (1 - x.rate(w) / x.rate(COLD)) for x in rs] for k, w in REFS.items()}
        # No interval for the desktop or for two repeats: these are reported without tests.
        lo, hi = t_interval(loss["ref"]) if rs[0].laptop and len(rs) > 2 else (math.nan, math.nan)
        rows.append((dev, tag, work, len(rs), r(np.mean(cold)), r(sd(cold)), r(np.mean(ref)), r(sd(ref)),
                     r(np.mean(loss["ref"])), r(sd(loss["ref"])), r(lo), r(hi), r(min(loss["ref"])), r(max(loss["ref"])),
                     r(np.mean(loss["ref_900"])), r(np.mean(loss["ref_1080"])), sum(x.slope() < FALLING_PCT_MIN for x in rs)))
    write(out, "q1_loss.csv", ("device", "model", "workload", "runs", "cold_mean", "cold_sd", "ref_mean", "ref_sd", "loss_pct_mean",
                               "loss_pct_sd", "ci95_low", "ci95_high", "loss_min", "loss_max", "loss_ref_900", "loss_ref_1080",
                               "runs_still_falling"), rows)
    return rows


# ------------------------------------------------------------------ question 2
def tost(cells):
    """Two one-sided t tests on the mean log ratio. Each cell (device and family) has its own
    mean; the variance is common. Returns estimate, 90% and 95% interval, p and degrees of freedom."""
    cells = [np.asarray(c, float) for c in cells]
    df = sum(len(c) - 1 for c in cells)
    if df < 1:
        return None
    m = float(np.mean([c.mean() for c in cells]))
    s2 = sum(((c - c.mean()) ** 2).sum() for c in cells) / df
    se = math.sqrt(s2 * sum(1 / len(c) for c in cells)) / len(cells)
    if se == 0:
        return None
    p = max(stats.t.sf((m + MARGIN) / se, df), stats.t.cdf((m - MARGIN) / se, df))
    h90, h95 = stats.t.ppf(0.95, df) * se, stats.t.ppf(0.975, df) * se
    return m, (m - h90, m + h90), (m - h95, m + h95), float(p), df


def q2(runs, out):
    main = [x for x in runs if x.part == "main" and x.laptop]
    rows = []
    for name, w in REFS.items():
        cells = {}
        for dev in sorted({x.device for x in main}):
            for family in ("q15b", "l1b", "l3b"):
                rate = {(x.tag[-2:], x.rep): x.rate(w) for x in main if x.device == dev and x.tag.startswith(family + "_")}
                pairs = [math.log(rate["q4", k] / rate["q8", k]) for k in sorted({k for _, k in rate})
                         if ("q4", k) in rate and ("q8", k) in rate]
                if pairs:
                    cells[f"{dev} {family}"] = pairs
        for label, use in [("all laptop pairs (main test)", list(cells.values()))] + [(k, [v]) for k, v in cells.items()]:
            t = tost(use) if use else None
            if t is None:
                continue
            m, c90, c95, p, df = t
            pct = lambda v: r(100 * (math.exp(v) - 1))  # noqa: E731
            rows.append((name, label, sum(map(len, use)), pct(m), pct(c90[0]), pct(c90[1]), pct(c95[0]), pct(c95[1]), df,
                         f"{p:.3g}", "yes" if p < 0.05 else "not shown"))
    write(out, "q2_equivalence.csv", ("reference", "test", "pairs", "q4_vs_q8_pct", "ci90_low", "ci90_high", "ci95_low", "ci95_high",
                                      "df", "p_tost", "equivalent_within_5pct"), rows)
    return rows


# ------------------------------------------------------------------ question 3 (and 4)
def config(x):
    return x.device, x.tag, x.work


def by_config(values, rs):
    """Average runs within a configuration first, then configurations."""
    return float(np.mean([np.mean([values[x] for x in g]) for g in groups(rs, config).values()]))


def bootstrap(columns, rs):
    """Intervals from resampling runs within each configuration; the columns share the resamples."""
    rng = np.random.default_rng(SEED)
    total = np.zeros((BOOT, len(columns)))
    cfgs = list(groups(rs, config).values())
    for g in cfgs:
        v = np.array([[c[x] for c in columns] for x in g])
        total += v[rng.integers(0, len(g), (BOOT, len(g)))].mean(axis=1)
    return np.percentile(total / len(cfgs), [2.5, 97.5], axis=0)


def q3(runs, out):
    use = [x for x in runs if x.part in ("main", "workload")]
    result = {(m, x): f(x.series) for m, f in METHODS.items() for x in use}
    err = {(ref, m, x): 100 * abs(result[m, x]["rate"] / x.rate(w) - 1) for ref, w in REFS.items() for m in METHODS for x in use}
    write(out, "q3_estimates.csv", ("device", "part", "run", "model", "workload", "estimator", "estimate_tok_s", "ref_tok_s",
                                    "error_pct", "measuring_s", "flag", "tau_s"),
          [(x.device, x.part, x.id, x.tag, x.work, m, r(result[m, x]["rate"]), r(x.rate(REFS["ref"])),
            r(100 * (result[m, x]["rate"] / x.rate(REFS["ref"]) - 1)), r(result[m, x]["cost_s"], 0), result[m, x]["flag"],
            r(result[m, x].get("tau", math.nan), 0)) for x in use for m in METHODS])

    rows = []
    for part, rs in groups(use, lambda x: x.part).items():
        for ref in REFS:
            e = {m: {x: err[ref, m, x] for x in rs} for m in METHODS}
            c = {m: {x: result[m, x]["cost_s"] for x in rs} for m in METHODS}
            ci = bootstrap([e[m] for m in METHODS], rs)
            for k, m in enumerate(METHODS):
                v = list(e[m].values())
                flags = groups([result[m, x]["flag"] for x in rs if result[m, x]["flag"]], str)
                rows.append((part, ref, m, len(rs), r(by_config(e[m], rs)), r(ci[0][k]), r(ci[1][k]), r(sd(v)), r(max(v)),
                             r(by_config(c[m], rs), 0), r(max(c[m].values()), 0), r(100 * np.mean([a <= RELIABLE_ERR for a in v]), 1),
                             "; ".join(f"{f} {len(n)}" for f, n in flags.items())))
            de = {x: e["stopping_rule"][x] - e["exp_300_bounded"][x] for x in rs}
            dc = {x: c["stopping_rule"][x] - c["exp_300_bounded"][x] for x in rs}
            lo, hi = bootstrap([de, dc], rs)
            rows.append((part, ref, "stopping_rule minus exp_300_bounded: error", len(rs), r(by_config(de, rs)), r(lo[0]), r(hi[0]),
                         r(sd(list(de.values()))), "", "", "", "", ""))
            rows.append((part, ref, "stopping_rule minus exp_300_bounded: seconds", len(rs), r(by_config(dc, rs), 0), r(lo[1], 0),
                         r(hi[1], 0), r(sd(list(dc.values())), 0), "", "", "", "", ""))
    write(out, "q3_summary.csv", ("part", "reference", "estimator", "runs", "error_pct_mean", "ci95_low", "ci95_high", "error_pct_sd",
                                  "error_pct_worst", "measuring_s_mean", "measuring_s_max", "share_within_5pct", "flags"), rows)
    return rows, result, err


def with_settings(fn, **settings):
    """Run fn with other values of the constants in estimators.py, then restore them."""
    old = {k: getattr(est, k) for k in settings}
    try:
        for k, v in settings.items():
            setattr(est, k, v)
        return fn()
    finally:
        for k, v in old.items():
            setattr(est, k, v)


def sensitivity(runs, out):
    rs = [x for x in runs if x.part == "main"]
    if not rs:
        return
    rows = []

    def add(kind, setting, fn, **settings):
        got = with_settings(lambda: {x: fn(x.series) for x in rs}, **settings)
        e = {x: 100 * abs(got[x]["rate"] / x.rate(REFS["ref"]) - 1) for x in rs}
        rows.append((kind, setting, r(by_config(e, rs)), r(max(e.values())), r(by_config({x: got[x]["cost_s"] for x in rs}, rs), 0),
                     r(100 * np.mean([v <= RELIABLE_ERR for v in e.values()]), 1), sum(bool(got[x]["flag"]) for x in rs)))

    for tol in (0.01, 0.02, 0.03, 0.05):
        for gap in (60.0, 120.0, 180.0):
            add("stopping_rule", f"tolerance {tol:.0%}, gap {gap:.0f} s", lambda s: est.plateau(s, tol),
                PLATEAU_GAP_S=gap, PLATEAU_MIN_S=est.WINDOW_S + gap)
    for limit in (60, 90, 120, 180, 240, 300, 360, 420, 480, 600, 720, 900):
        add("direct", f"{limit} s", lambda s: est.direct(s, limit))
        add("exp_free", f"{limit} s", lambda s: est.exponential(s, limit, False))
        add("exp_bounded", f"{limit} s", lambda s: est.exponential(s, limit))
    for top in (300, 600, 900, 1200):
        grid = [20.0 * k for k in range(1, top // 20 + 1)]
        add("exp_free", f"300 s, tau at most {top} s", lambda s: est.exponential(s, bounded=False), TAU_GRID=grid)
        add("exp_bounded", f"300 s, tau at most {top} s", est.exponential, TAU_GRID=grid)
    write(out, "q3_sensitivity.csv", ("estimator", "setting", "error_pct_mean", "error_pct_worst", "measuring_s_mean",
                                      "share_within_5pct", "runs_flagged"), rows)


# ------------------------------------------------------------------ question 5
def q5(runs, out):
    rows, curve = [], defaultdict(list)
    for x in sorted((x for x in runs if x.part == "clocks"), key=lambda x: (x.device, x.tag, x.meta["locked_mhz"], x.rep)):
        w = (10, x.meta["load_s"])
        slow = bool(x.thermal.any())
        mhz, rate, watt = x.tel(x.clock, w), x.rate(w), x.tel(x.power, w)
        rows.append((x.device, x.tag, x.meta["locked_mhz"], x.rep, r(mhz, 0), r(rate), r(watt, 1), r(x.tel(x.temp, w), 1), int(slow)))
        if not slow:
            curve[x.device, x.tag, x.meta["locked_mhz"]].append((mhz, rate, watt))
    write(out, "q5_fixed_clocks.csv", ("device", "model", "locked_mhz", "rep", "measured_mhz", "tok_s", "power_w", "temp_c",
                                       "left_out_thermal_slowdown"), rows)

    rows = []
    for (dev, tag), keys in groups(curve, lambda k: k[:2]).items():
        points = np.array(sorted(tuple(np.mean(curve[k], axis=0)) for k in keys)) if len(keys) > 1 else None
        sustained = [x for x in runs if x.part == "main" and x.device == dev and x.tag == tag]
        if points is None or not sustained:
            continue
        clock = float(np.mean([x.tel(x.clock, REFS["ref"]) for x in sustained]))
        rate = float(np.mean([x.rate(REFS["ref"]) for x in sustained]))
        low, high = points[0, 0], points[-1, 0]
        # At most 10% beyond the measured clocks, along the nearest segment
        a, b = points[:2] if clock < low else points[-2:] if clock > high else (None, None)
        if a is None:
            predicted, where = float(np.interp(clock, points[:, 0], points[:, 1])), "inside"
        elif 0.9 * low <= clock <= 1.1 * high:
            predicted, where = float(a[1] + (clock - a[0]) * (b[1] - a[1]) / (b[0] - a[0])), "extended"
        else:
            predicted, where = math.nan, "outside, not testable"
        error = 100 * (predicted / rate - 1)
        rows.append((dev, tag, len(sustained), r(clock, 0), r(low, 0), r(high, 0), where, r(predicted), r(rate), r(error),
                     "" if math.isnan(error) else "yes" if abs(error) <= PREDICT_ERR else "no"))
    write(out, "q5_prediction.csv", ("device", "model", "main_runs", "sustained_clock_mhz", "lowest_fixed_mhz", "highest_fixed_mhz",
                                     "range", "predicted_tok_s", "sustained_tok_s", "error_pct", "within_5pct"), rows)
    return rows


# ------------------------------------------------------------------ 40-minute run and exploratory fits
def long_run(runs, out):
    rows = []
    for x in runs:
        if x.part == "long":
            a, b = x.rate(REFS["ref"]), x.rate((2160, 2400))
            rows.append((x.device, x.id, r(x.rate(COLD)), r(a), r(b), r(100 * (b / a - 1))))
    write(out, "long_run.csv", ("device", "run", "cold_tok_s", "rate_20min", "rate_40min", "change_pct"), rows)
    return rows


def tau_fit(t, y):
    """Least-squares y = a + b exp(-t / tau) over the whole run, tau from 5 to 1,200 s."""
    best = (math.inf, math.nan)
    for tau in range(5, 1201, 5):
        A = np.column_stack((np.ones_like(t), np.exp(-t / tau)))
        c, *_ = np.linalg.lstsq(A, y, rcond=None)
        best = min(best, (float(((A @ c - y) ** 2).sum()), tau))
    return best[1]


def time_constants(runs, out):
    rows = []
    for x in runs:
        if x.part != "main":
            continue
        s = np.array(x.series)
        keep = (x.t > 0) & (x.t <= 1200)
        t, c = x.t[keep][::10], x.temp[keep][::10]
        a, b = tau_fit(t, c), tau_fit(s[:, 0], s[:, 1])
        rows.append((x.device, x.id, x.tag, a, b, r(b / a, 1)))
    write(out, "time_constants.csv", ("device", "run", "model", "tau_temperature_s", "tau_rate_s", "ratio"), rows)


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=ROOT / "campaign" / "data")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "campaign")
    ap.add_argument("--add", type=Path, nargs="+", default=[])
    a = ap.parse_args()
    for z in a.add:
        add_zip(z, a.data)
    runs, rejected = load(a.data)
    if not runs:
        sys.exit(f"No finished runs in {a.data}.")
    a.out.mkdir(parents=True, exist_ok=True)
    warnings = describe(runs, a.data, a.out)
    write(a.out, "rejected.csv", ("device", "run", "started", "reason"), rejected)
    loss, equal = q1(runs, a.out), q2(runs, a.out)
    summary, *_ = q3(runs, a.out)
    sensitivity(runs, a.out)
    predicted = q5(runs, a.out)
    longer = long_run(runs, a.out)
    time_constants(runs, a.out)

    print(f"{len(runs)} valid runs, {len(rejected)} rejected")
    for w in warnings:
        print("WARNING:", w)
    print("\n1. Loss from the cold to the 20-minute sustained rate")
    for d, m, w, n, c, _, s, _, l, l_sd, lo, hi, *_ in loss:
        print(f"   {d:24} {MODELS.get(m, m):20} {w:7} {n} runs  {c:7} -> {s:7} tok/s  loss {l}% (sd {l_sd or '-'}, 95% CI {lo or '-'} to {hi or '-'})")
    print("\n2. 4-bit against 8-bit sustained rate, margin 5%")
    for ref, label, n, m, lo, hi, *_, p, verdict in equal:
        if ref == "ref":
            print(f"   {label:36} {n} pairs  {m:+}% (90% CI {lo} to {hi})  p = {p}  equivalent: {verdict}")
    print("\n3/4. Estimator error against the 20-minute sustained rate")
    for part, ref, m, n, e, lo, hi, _, worst, cost, _, share, flags in summary:
        if ref == "ref":
            print(f"   {part:9} {m:46} {e} (95% CI {lo} to {hi})" + (f"  worst {worst}  {cost:.0f} s  within 5%: {share}%  {flags}" if worst != "" else ""))
    main_rule = next((s for s in summary if s[:3] == ("main", "ref", "stopping_rule")), None)
    if main_rule:
        print(f"   Stopping rule reliable (at most {RELIABLE_ERR:.0f}% error in at least {RELIABLE_SHARE:.0f}% of runs): "
              f"{'yes' if main_rule[11] >= RELIABLE_SHARE else 'NO'}")
    print("\n5. Fixed-clock prediction of the sustained rate")
    for d, m, _, clock, _, _, where, p, s, e, ok in predicted:
        print(f"   {d:24} {MODELS.get(m, m):20} {clock:.0f} MHz ({where})  predicted {p}, sustained {s} tok/s, error {e}%  {ok}")
    for d, i, _, s20, s40, change in longer:
        print(f"\n40-minute run {i}: {s20} tok/s at 20 min, {s40} tok/s at 40 min ({change:+}%)")
    print(f"\nFiles written to {a.out}")


if __name__ == "__main__":
    main()
