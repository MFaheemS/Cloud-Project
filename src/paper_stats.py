#!/usr/bin/env python3
"""
Every manuscript number not already produced by thermal_estimator.py,
headroom_analysis.py or constrained_fit_test.py, plus Fig. 3.

All values are computed from experiments/raw/ and reproduction/results/.
Nothing here is simulated. The placement backlog is a deterministic
calculation from the measured request completion times.

Outputs
  results/sustained_summary.csv     Table IV: peak/sustained, clocks, power, J/token, throttling
  results/time_constants.csv        Fig. 4: fitted temperature and throughput time constants
  results/tau_cap_sensitivity.csv   Fig. 5(c): estimator error vs. upper bound of the tau grid
  results/placement_backlog.csv     Table VI: backlog if the edge is loaded at the estimated rate
  results/accuracy_stats.csv        significance tests behind Section VIII-A
  paper/figures/fig_sustained.pdf   Fig. 3 (vector, for Overleaf) and .png preview

Run:  python src/paper_stats.py
"""
from __future__ import annotations

import csv
import math
import sys
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import FIG, OUT, RAW, ROOT  # noqa: E402
from thermal_estimator import fit_steady_state, load as load_reqs  # noqa: E402

FIG.mkdir(parents=True, exist_ok=True)

PEAK_W = 60.0        # baseline window (s) -- same as thermal_estimator.SHORT_W
LONG_S = 300.0       # component A horizon (s)
STEADY_FROM = 700.0  # ground-truth steady state (s)
SW_THERMAL = 0x20    # nvmlClocksThrottleReasonSwThermalSlowdown
SW_POWER = 0x04      # nvmlClocksThrottleReasonSwPowerCap
GPU_RESIDENT = ["s05", "q4", "q8"]
NAMES = {"s05": "0.5B Q4_K_M", "q4": "1.5B Q4_K_M", "q8": "1.5B Q8_0",
         "fp16": "1.5B FP16 (CPU-offloaded)"}


# ----------------------------------------------------------------- loading
def load_tel(tag):
    """Load-phase telemetry with time measured from the start of load."""
    with open(RAW / f"tc_{tag}_tel.csv", encoding="utf8") as f:
        rows = [r for r in csv.DictReader(f) if r["phase"] == "load"]
    t0 = float(rows[0]["t"])
    return {
        "t": np.array([float(r["t"]) - t0 for r in rows]),
        "temp": np.array([float(r["temp"]) for r in rows]),
        "power": np.array([float(r["power"]) for r in rows]),
        "mhz": np.array([float(r["sm_mhz"]) for r in rows]),
        "thr": np.array([int(r["throttle"]) for r in rows]),
    }


def load_cool(tag):
    """Recovery-phase temperature, time measured from the end of load."""
    with open(RAW / f"tc_{tag}_tel.csv", encoding="utf8") as f:
        rows = [r for r in csv.DictReader(f) if r["phase"] == "cool"]
    t0 = float(rows[0]["t"])
    return (np.array([float(r["t"]) - t0 for r in rows]),
            np.array([float(r["temp"]) for r in rows]))


def load_req_tokens(tag):
    with open(RAW / f"tc_{tag}_reqs.csv", encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    return (np.array([float(r["elapsed"]) for r in rows]),
            np.array([float(r["tokens"]) for r in rows]),
            np.array([float(r["tok_s"]) for r in rows]))


def expfit(t, y, taus):
    """Least-squares fit of y = a + b*exp(-(t-t0)/tau) over a tau grid."""
    t = np.asarray(t, float)
    y = np.asarray(y, float)
    best = (np.inf, None)
    for tau in taus:
        x = np.exp(-(t - t[0]) / tau)
        A = np.column_stack([np.ones_like(x), x])
        coef, *_ = np.linalg.lstsq(A, y, rcond=None)
        sse = float(((A @ coef - y) ** 2).sum())
        if sse < best[0]:
            best = (sse, (float(coef[0]), float(coef[1]), float(tau)))
    return best[1]


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


# ------------------------------------------------- Table IV: sustained summary
def energy_per_token(tel, el, tok, lo, hi):
    """GPU energy (NVML board power, trapezoid) per generated token for the
    requests that completed in [lo, hi). Each request is charged the energy
    between the previous completion and its own; the first request is skipped
    because its interval contains model loading."""
    cum = np.concatenate([[0.0], np.cumsum(np.diff(tel["t"]) *
                                           0.5 * (tel["power"][1:] + tel["power"][:-1]))])
    e_at = np.interp(el, tel["t"], cum)
    e_req = np.diff(e_at)
    tok_req, el_req = tok[1:], el[1:]
    m = (el_req >= lo) & (el_req < hi)
    return float(e_req[m].sum() / tok_req[m].sum())


def sustained_summary():
    rows = []
    for tag in ["s05", "q4", "q8", "fp16"]:
        tel = load_tel(tag)
        el, tok, y = load_req_tokens(tag)
        pk, ss = y[el <= PEAK_W], y[el >= STEADY_FROM]
        early = (tel["t"] >= 20) & (tel["t"] < PEAK_W)
        steady = tel["t"] >= STEADY_FROM
        thermal = (tel["thr"] & SW_THERMAL) > 0
        first_thermal = float(tel["t"][np.argmax(thermal)]) if thermal.any() else float("nan")
        rows.append({
            "tag": tag, "config": NAMES[tag],
            "peak_tok_s": round(pk.mean(), 1), "peak_sd": round(pk.std(ddof=1), 2), "peak_n": len(pk),
            "sustained_tok_s": round(ss.mean(), 1), "sustained_sd": round(ss.std(ddof=1), 2),
            "sustained_n": len(ss),
            "loss_pct": round((1 - ss.mean() / pk.mean()) * 100, 1),
            "clock_early_median_mhz": round(float(np.median(tel["mhz"][early]))),
            "clock_steady_mean_mhz": round(float(tel["mhz"][steady].mean())),
            "power_early_w": round(float(tel["power"][tel["t"] < PEAK_W].mean()), 1),
            "power_steady_w": round(float(tel["power"][steady].mean()), 1),
            "j_per_token_peak": round(energy_per_token(tel, el, tok, 0, PEAK_W), 3),
            "j_per_token_steady": round(energy_per_token(tel, el, tok, STEADY_FROM, 1e9), 3),
            "temp_start_c": round(float(tel["temp"][tel["t"] < 10].mean()), 1),
            "temp_steady_c": round(float(tel["temp"][steady].mean()), 1),
            "sw_thermal_first_s": round(first_thermal, 1),
            "sw_thermal_pct": round(float(thermal.mean() * 100), 1),
            "sw_powercap_pct": round(float(((tel["thr"] & SW_POWER) > 0).mean() * 100), 1),
        })
    write_csv(OUT / "sustained_summary.csv", rows)
    return rows


# --------------------------------------------- Fig. 4: thermal time constants
def time_constants():
    rows = []
    for tag in GPU_RESIDENT:
        tel = load_tel(tag)
        el, _, y = load_req_tokens(tag)
        _, _, tau_y = expfit(el, y, np.arange(5, 1201, 5))
        _, _, tau_t = expfit(tel["t"], tel["temp"], np.arange(1, 301, 1))
        t_ss = tel["temp"][tel["t"] >= STEADY_FROM].mean()
        t_settle = float(tel["t"][np.argmax(tel["temp"] >= t_ss - 1.0)])
        pk, ss = y[el <= PEAK_W].mean(), y[el >= STEADY_FROM].mean()
        y_then = y[(el >= t_settle - 15) & (el <= t_settle + 15)].mean()
        after = tel["t"] >= 120
        y120 = y[(el >= 120) & (el < 150)].mean()
        cool = load_cool(tag)
        tau_c = (int(expfit(cool[0], cool[1], np.arange(1, 601, 1))[2])
                 if cool[0][-1] - cool[0][0] >= 600 else "")
        rows.append({
            "tag": tag, "config": NAMES[tag],
            "tau_temp_s": int(tau_t), "tau_tput_s": int(tau_y), "tau_cool_s": tau_c,
            "ratio": round(tau_y / tau_t, 1),
            "temp_within_1c_at_s": round(t_settle),
            "loss_realised_then_pct": round((pk - y_then) / (pk - ss) * 100),
            "temp_p5_after_120s": float(np.percentile(tel["temp"][after], 5)),
            "temp_p95_after_120s": float(np.percentile(tel["temp"][after], 95)),
            "tput_120_150s": round(float(y120), 1),
            "further_drop_after_120s_pct": round((1 - ss / y120) * 100),
        })
    write_csv(OUT / "time_constants.csv", rows)
    return rows


# ------------------------------------ Fig. 5(c): tau-grid upper-bound sweep
def tau_cap_sensitivity():
    truth = {}
    series = {}
    for tag in GPU_RESIDENT:
        s = load_reqs(tag)
        series[tag] = s
        truth[tag] = np.mean([y for t, y in s if t >= STEADY_FROM])
    rows = []
    for cap in (300, 400, 500, 600, 800, 1000, 1200):
        grid = [20.0 * k for k in range(1, cap // 20 + 1)]
        r = {"tau_max_s": cap}
        for arm, horizon in (("+B", PEAK_W), ("+A+B", LONG_S)):
            errs = []
            for tag in GPU_RESIDENT:
                a = fit_steady_state([p for p in series[tag] if p[0] <= horizon], grid)
                errs.append(abs(a - truth[tag]) / truth[tag] * 100)
                if arm == "+B":
                    r[f"+B_{tag}_err_pct"] = round(errs[-1], 1)
            r[f"{arm}_mape_pct"] = round(float(np.mean(errs)), 1)
            r[f"{arm}_worst_pct"] = round(float(np.max(errs)), 1)
        rows.append(r)
    write_csv(OUT / "tau_cap_sensitivity.csv", rows)
    return rows


# ------------------------------------------- Table VI: placement backlog
def delivered(tag):
    """Per-request delivery: completion time, interval, tokens.

    The interval runs from the previous completion to this one, so it includes
    prompt processing and the gap between requests as well as decoding. The
    first request is left out because its interval contains model loading."""
    el, tok, _ = load_req_tokens(tag)
    return el[1:], np.diff(el), tok[1:]


def delivered_rate(tag, lo, hi):
    """Tokens delivered per second of wall-clock time, for lo <= completion <= hi."""
    el, dt, tok = delivered(tag)
    m = (el >= lo) & (el <= hi)
    return float(tok[m].sum() / dt[m].sum())


def placement_backlog():
    """Fluid calculation in delivered tokens per second of wall-clock time.

    The edge device is given work at a constant estimated rate. After each
    completed request the backlog grows by the work that arrived and shrinks by
    the tokens actually delivered (never below zero). Every quantity, including
    the four estimates and the steady rate, uses the delivered rate.

    An earlier version used Ollama's decode rate as the service rate. That
    ignored the time spent outside decoding and understated the backlog."""
    rows = []
    for tag in GPU_RESIDENT:
        el, dt, tok = delivered(tag)
        steady = delivered_rate(tag, STEADY_FROM, np.inf)
        series = list(zip(el.tolist(), (tok / dt).tolist()))
        ests = {
            "baseline": delivered_rate(tag, 0, PEAK_W),
            "+A": delivered_rate(tag, LONG_S - 60, LONG_S),
            "+B": fit_steady_state([p for p in series if p[0] <= PEAK_W]),
            "+A+B": fit_steady_state([p for p in series if p[0] <= LONG_S]),
            "measured steady state": steady,
        }
        for method, rate in ests.items():
            q = 0.0
            for d, k in zip(dt, tok):
                q = max(0.0, q + rate * d - k)
            rows.append({
                "tag": tag, "config": NAMES[tag], "method": method,
                "estimate_delivered_tok_s": round(rate, 1),
                "steady_delivered_tok_s": round(steady, 1),
                "steady_overcommit_pct": round((rate / steady - 1) * 100, 1),
                "backlog_tokens": round(q),
                "backlog_s_of_work": round(q / steady, 1),
            })
    write_csv(OUT / "placement_backlog.csv", rows)
    return rows


# ------------------------------------------------ accuracy significance tests
def two_prop_p(p1, n1, p2, n2):
    """Two-sided two-proportion z-test with unpooled (Wald) standard error,
    the variant used for the reproduction table."""
    se = math.sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2)
    return 2 * stats.norm.sf(abs(p1 - p2) / se)


def accuracy_stats():
    with open(ROOT / "reproduction" / "results" / "comparison_table.csv", encoding="utf8") as f:
        acc = list(csv.DictReader(f))
    rows = []
    for r in acc:
        if r["accuracy_paper"]:
            ours, pub = float(r["accuracy_ours"]), float(r["accuracy_paper"])
            rows.append({"comparison": f"{r['model']} {r['dataset']} vs published",
                         "a": ours, "b": pub,
                         "p_n1000_vs_200": round(two_prop_p(ours, 1000, pub, 200), 3),
                         "p_n200_vs_200": round(two_prop_p(ours, 200, pub, 200), 3)})
    get = {(r["model"], r["dataset"]): float(r["accuracy_ours"]) for r in acc}
    for ds in ("commonsenseqa", "truthfulqa"):
        q4 = get[("qwen2.5:1.5b-instruct-q4_K_M", ds)]
        q8 = get[("qwen2.5:1.5b-instruct-q8_0", ds)]
        rows.append({"comparison": f"1.5B Q4 vs Q8 {ds}", "a": q4, "b": q8,
                     "p_n1000_vs_200": round(two_prop_p(q4, 1000, q8, 1000), 7),
                     "p_n200_vs_200": round(two_prop_p(q4, 200, q8, 200), 3)})
    # steady-state Q4 vs Q8 throughput (Welch)
    _, _, y4 = load_req_tokens("q4")
    el4 = load_req_tokens("q4")[0]
    el8, _, y8 = load_req_tokens("q8")
    a, b = y4[el4 >= STEADY_FROM], y8[el8 >= STEADY_FROM]
    t = stats.ttest_ind(a, b, equal_var=False)
    rows.append({"comparison": "steady tok/s Q4 vs Q8 (Welch t)", "a": round(a.mean(), 2),
                 "b": round(b.mean(), 2), "p_n1000_vs_200": round(float(t.pvalue), 3),
                 "p_n200_vs_200": f"t={t.statistic:.2f}"})
    write_csv(OUT / "accuracy_stats.csv", rows)
    return rows


# ------------------------------------------------------------- Fig. 3
def figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "font.size": 8, "axes.labelsize": 8, "legend.fontsize": 7,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "pdf.fonttype": 42,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#6b6b66", "xtick.color": "#3d3d3a", "ytick.color": "#3d3d3a",
    })
    style = {"q4": ("#2a78d6", "-", "Q4_K_M"), "q8": ("#eb6834", "--", "Q8_0")}
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(3.5, 3.6), sharex=True,
                                   gridspec_kw={"height_ratios": [1.25, 1]})
    for ax in (ax1, ax2):
        ax.axvspan(0, PEAK_W, color="#e6e6e3", lw=0, zorder=0)
        ax.axvline(STEADY_FROM, color="#8a8a85", lw=0.8, ls=":", zorder=1)
        ax.grid(axis="y", color="#ececea", lw=0.5)
        ax.set_axisbelow(True)

    for tag, (col, ls, lab) in style.items():
        el, _, y = load_req_tokens(tag)
        ax1.scatter(el, y, s=2, color=col, alpha=0.18, lw=0, zorder=2)
        roll = np.array([y[(el > t - 30) & (el <= t)].mean() for t in el])
        ax1.plot(el, roll, color=col, ls=ls, lw=1.3, label=lab, zorder=3)
        tel = load_tel(tag)
        sec = np.floor(tel["t"]).astype(int)
        t1 = np.unique(sec)
        T1 = np.array([tel["temp"][sec == s].mean() for s in t1])
        ax2.plot(t1, T1, color=col, ls=ls, lw=1.1, label=lab, zorder=3)

    ax1.set_ylabel("Decode throughput (tok/s)")
    ax1.set_ylim(55, 125)
    ax1.text(4, 57, "60-s\nwindow", ha="left", va="bottom", fontsize=6.5, color="#3d3d3a")
    ax1.text(STEADY_FROM + 8, 121, "steady state\n(ground truth)", ha="left", va="top",
             fontsize=6.5, color="#3d3d3a")
    ax1.text(150, 103, "Q4_K_M", color="#1c5cab", fontsize=7)
    ax1.text(215, 72, "Q8_0", color="#b4441b", fontsize=7)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.44, 1.0), frameon=False, ncol=2,
               handlelength=2.2, columnspacing=1.2)
    ax1.set_title("(a) Throughput: 30-s rolling mean over per-request values",
                  fontsize=7, loc="left")

    ax2.set_ylabel("GPU temperature (°C)")
    ax2.set_xlabel("Time under continuous load (s)")
    ax2.set_xlim(0, 905)
    ax2.set_title("(b) Temperature: 1-s mean of 20-Hz NVML samples", fontsize=7, loc="left")
    fig.tight_layout(h_pad=0.6)
    fig.savefig(FIG / "fig_sustained.pdf", metadata={"CreationDate": None})
    fig.savefig(FIG / "fig_sustained.png", dpi=220)
    plt.close(fig)


def main():
    s = sustained_summary()
    tc = time_constants()
    cap = tau_cap_sensitivity()
    bl = placement_backlog()
    acc = accuracy_stats()
    figure()
    for name, rows in (("sustained_summary", s), ("time_constants", tc),
                       ("tau_cap_sensitivity", cap), ("placement_backlog", bl),
                       ("accuracy_stats", acc)):
        print(f"\n== {name}")
        keys = list(rows[0].keys())
        print(" | ".join(keys))
        for r in rows:
            print(" | ".join(str(r[k]) for k in keys))
    print(f"\nFigure written to {FIG / 'fig_sustained.pdf'}")


if __name__ == "__main__":
    main()
