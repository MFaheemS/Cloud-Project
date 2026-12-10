#!/usr/bin/env python3
"""
Draw Figs. 1, 2, 4 and 5 of the paper. Fig. 3 (fig_sustained.pdf) is drawn by
paper_stats.py. Charts use the saved CSV files in results/ and the raw
measurements; nothing is measured or simulated.

  Fig. 1  fig_framework.pdf        framework of the study (diagram; fig_framework.py)
  Fig. 2  fig_method.pdf           protocol timeline and the four estimators on the 1.5B Q4 run
  Fig. 4  fig_time_constants.pdf   temperature, throughput and cooling time constants
  Fig. 5  fig_sensitivity.pdf      estimator error vs. fitting window, measurement time and tau limit

Run after the other analysis scripts:  python src/make_figures.py
"""
import csv
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import FIG, OUT, RAW  # noqa: E402

FIG.mkdir(parents=True, exist_ok=True)
BLUE, ORANGE, AQUA, GREY = "#2a78d6", "#eb6834", "#1baf7a", "#6b6b66"
INK, MUTED, LINE, BAND = "#1f1f1e", "#4a4a46", "#c9c9c4", "#ececea"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "font.size": 8, "axes.labelsize": 8, "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.titlesize": 7.5, "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": GREY, "xtick.color": MUTED, "ytick.color": MUTED, "axes.labelcolor": INK,
})


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf", metadata={"CreationDate": None})
    fig.savefig(FIG / f"{name}.png", dpi=220)
    plt.close(fig)
    print("wrote", FIG / f"{name}.pdf")


def rows(name):
    with open(OUT / name, newline="", encoding="utf8") as f:
        return list(csv.DictReader(f))


def fit_curve(series):
    """Same least-squares fit as thermal_estimator.fit_steady_state; also returns b and tau."""
    t0 = series[0][0]
    best = (math.inf, None)
    for tau in [20.0 * k for k in range(1, 31)]:
        xs = [math.exp(-(t - t0) / tau) for t, _ in series]
        ys = [y for _, y in series]
        n, sx, sy = len(xs), sum(xs), sum(ys)
        sxx, sxy = sum(x * x for x in xs), sum(x * y for x, y in zip(xs, ys))
        den = n * sxx - sx * sx
        if abs(den) < 1e-12:
            continue
        b = (n * sxy - sx * sy) / den
        a = (sy - b * sx) / n
        sse = sum((y - (a + b * x)) ** 2 for x, y in zip(xs, ys))
        if sse < best[0]:
            best = (sse, (a, b, tau, t0))
    return best[1]


# --------------------------------------------------------------- Fig. 1
# Drawn by fig_framework.py (framework diagram).
from fig_framework import fig_framework  # noqa: E402


# --------------------------------------------------------------- Fig. 2
def load_run(tag):
    with open(RAW / f"tc_{tag}_reqs.csv", newline="", encoding="utf8") as f:
        return [(float(r["elapsed"]), float(r["tok_s"])) for r in csv.DictReader(f)]


def fig_method():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 1.95), gridspec_kw={"width_ratios": [1, 1.25]})
    # (a) protocol timeline
    ax1.set_xlim(-420, 1830)
    ax1.set_ylim(0, 1)
    ax1.axis("off")
    segs = [(-400, 0, "#f1f1ef", "Cool to\n≤ 60 °C"), (0, 900, "#e3edf9", "Continuous load: 15 min"),
            (900, 1800, "#f1f1ef", "Idle recovery: 15 min\n(60 s for 0.5B)")]
    for a, b, c, t in segs:
        ax1.add_patch(Rectangle((a, 0.56), b - a, 0.22, fc=c, ec=GREY, lw=0.6))
        ax1.text((a + b) / 2, 0.67, t, ha="center", va="center", fontsize=6.3, color=INK)
    for t in (0, 900, 1800):
        ax1.text(t, 0.53, f"{t} s", ha="center", va="top", fontsize=6, color=MUTED)
    marks = [(0, 60, BLUE, "W = 60 s: baseline, +B", 0.36), (0, 300, ORANGE, "L = 300 s: +A, +A+B", 0.23),
             (700, 900, AQUA, "after 700 s: ground truth", 0.10)]
    for a, b, c, t, y in marks:
        ax1.add_patch(Rectangle((a, y), b - a, 0.07, fc=c, ec="none", alpha=0.85))
        ax1.text(b + 30, y + 0.035, t, ha="left", va="center", fontsize=6, color=INK)
    ax1.text(-420, 0.97, "(a) Protocol for each sustained run", fontsize=7.5, ha="left", va="top")
    # (b) estimators on the 1.5B Q4 run
    s = load_run("q4")
    truth = sum(y for t, y in s if t >= 700) / sum(1 for t, _ in s if t >= 700)
    ax2.scatter([t for t, _ in s if t <= 900], [y for t, y in s if t <= 900], s=2, color=BLUE, alpha=0.2, lw=0)
    ax2.axvspan(0, 60, color=BAND, lw=0, zorder=0)
    ax2.axvspan(240, 300, color="#fbe3d9", lw=0, zorder=0)
    base = sum(y for t, y in s if t <= 60) / sum(1 for t, _ in s if t <= 60)
    plus_a = sum(y for t, y in s if 240 <= t <= 300) / sum(1 for t, _ in s if 240 <= t <= 300)
    a, b, tau, t0 = fit_curve([p for p in s if p[0] <= 300])
    ts = [t0 + k for k in range(0, 900)]
    ax2.plot(ts, [a + b * math.exp(-(t - t0) / tau) for t in ts], color=ORANGE, lw=1.1, ls="--")
    ax2.axhline(truth, color=AQUA, lw=1.1)
    ax2.plot([0, 60], [base, base], color=INK, lw=1.4)
    ax2.plot([240, 300], [plus_a, plus_a], color=ORANGE, lw=1.6)
    ax2.text(64, base, f"baseline {base:.1f}", fontsize=6, va="center", color=INK)
    ax2.text(305, plus_a + 2, f"+A {plus_a:.1f}", fontsize=6, va="bottom", color="#b4441b")
    ax2.text(560, a + 2, f"+A+B fit on [0, 300 s] → a = {a:.1f}", fontsize=6, va="bottom", color="#b4441b")
    ax2.text(890, truth - 3, f"ground truth {truth:.1f}", fontsize=6, va="top", ha="right", color="#0f7a53")
    ax2.set_xlim(0, 905)
    ax2.set_ylim(55, 125)
    ax2.set_xlabel("Time under continuous load (s)")
    ax2.set_ylabel("Decode rate (tok/s)")
    ax2.set_title("(b) Estimates for the 1.5B Q4_K_M run", loc="left")
    ax2.grid(axis="y", color=BAND, lw=0.5)
    fig.tight_layout(w_pad=1.2)
    save(fig, "fig_method")


# --------------------------------------------------------------- Fig. 4
def fig_time_constants():
    r = rows("time_constants.csv")
    labels = {"s05": "0.5B Q4", "q4": "1.5B Q4", "q8": "1.5B Q8"}
    fig, ax = plt.subplots(figsize=(3.5, 2.05))
    h = 0.24
    for i, row in enumerate(r):
        y = len(r) - 1 - i
        bars = [(float(row["tau_temp_s"]), BLUE, "Temperature, heating (τ$_T$)", h),
                (float(row["tau_tput_s"]), ORANGE, "Decode throughput (τ$_y$)", 0)]
        if row["tau_cool_s"]:
            bars.append((float(row["tau_cool_s"]), GREY, "Temperature, cooling (τ$_c$)", -h))
        for v, c, lab, off in bars:
            ax.barh(y + off, v, height=h * 0.86, color=c, label=lab if i == 1 else None)
            ax.text(v + 6, y + off, f"{v:.0f}", va="center", fontsize=6, color=INK)
        if not row["tau_cool_s"]:
            ax.text(6, y - h, "cooling not measured (60-s recovery)", va="center", fontsize=5.8, color=MUTED)
        ax.text(402, y, f"{float(row['ratio']):.1f}×\n{row['loss_realised_then_pct']}%", va="center",
                ha="left", fontsize=6, color=INK, linespacing=1.15)
    ax.text(402, len(r) - 0.45, "ratio\nloss*", fontsize=5.8, color=MUTED, va="bottom", linespacing=1.1)
    ax.set_yticks(range(len(r)))
    ax.set_yticklabels([labels[row["tag"]] for row in r][::-1])
    ax.set_xlim(0, 450)
    ax.set_xticks([0, 100, 200, 300, 400])
    ax.set_xlabel("Fitted time constant (s)")
    ax.grid(axis="x", color=BAND, lw=0.5)
    ax.set_axisbelow(True)
    fig.legend(loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False, handlelength=1,
               columnspacing=0.7, fontsize=5.9)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    save(fig, "fig_time_constants")


# --------------------------------------------------------------- Fig. 5
def fig_sensitivity():
    win = rows("headroom_window_sweep.csv")
    hor = rows("horizon_comparison.csv")
    cap = rows("tau_cap_sensitivity.csv")
    base = float([r for r in rows("ablation_summary.csv") if r["method"] == "baseline"][0]["mape_pct"])
    fig, axs = plt.subplots(1, 3, figsize=(7.16, 2.0), sharey=False)
    ax = axs[0]
    x = [float(r["window_s"]) for r in win]
    ax.plot(x, [float(r["mape_pct"]) for r in win], color=ORANGE, marker="o", ms=3, lw=1.2, label="mean (MAPE)")
    ax.plot(x, [float(r["worst_pct"]) for r in win], color=ORANGE, ls=":", marker="o", ms=2.2, lw=1, label="worst case")
    ax.axhline(base, color=GREY, lw=0.8, ls="--")
    ax.text(600, base + 4, f"60-s baseline {base:.1f}%", ha="right", fontsize=6, color=MUTED)
    ax.set_title("(a) Fit on [0, W]: error vs. window W", loc="left")
    ax.set_xlabel("Fitting window W (s)")
    ax.set_ylabel("Error (%)")
    ax.legend(frameon=False, loc="upper right", bbox_to_anchor=(1.0, 0.86))
    ax = axs[1]
    x = [float(r["measurement_s"]) for r in hor]
    ax.plot(x, [float(r["+A_mape_pct"]) for r in hor], color=BLUE, marker="s", ms=3, lw=1.2,
            label="+A: mean of last 60 s")
    ax.plot(x, [float(r["+A+B_mape_pct"]) for r in hor], color=ORANGE, marker="o", ms=3, lw=1.2,
            label="+A+B: fitted asymptote")
    for r in hor:
        if r["lower_error"] == "+A+B":
            ax.axvspan(float(r["measurement_s"]) - 25, float(r["measurement_s"]) + 25, color="#fbe3d9", lw=0, zorder=0)
    ax.set_ylim(0, 50)
    ax.text(300, 1.2, "fit lower", ha="center", fontsize=6, color="#b4441b")
    ax.text(600, 47.5, "+A+B at 120 s: 112.9% (off scale)", fontsize=5.8, color=MUTED, va="top", ha="right")
    ax.set_title("(b) Equal measurement time L", loc="left")
    ax.set_xlabel("Measurement time L (s)")
    ax.set_ylabel("MAPE (%)")
    ax.legend(frameon=False, loc="center right", bbox_to_anchor=(1.0, 0.62))
    ax = axs[2]
    x = [float(r["tau_max_s"]) for r in cap]
    ax.plot(x, [float(r["+B_mape_pct"]) for r in cap], color=ORANGE, marker="o", ms=3, lw=1.2, label="+B (60 s)")
    ax.plot(x, [float(r["+A+B_mape_pct"]) for r in cap], color=BLUE, marker="s", ms=3, lw=1.2, label="+A+B (300 s)")
    ax.axvline(600, ymax=0.62, color=GREY, lw=0.7, ls="--")
    ax.text(615, 4, "used in Table V", fontsize=5.8, color=MUTED, va="bottom")
    ax.set_title("(c) Upper limit of the τ search", loc="left")
    ax.set_xlabel("τ$_{max}$ (s)")
    ax.set_ylabel("MAPE (%)")
    ax.set_ylim(0, 78)
    ax.legend(frameon=False, loc="upper left")
    for ax in axs:
        ax.grid(axis="y", color=BAND, lw=0.5)
        ax.set_axisbelow(True)
    fig.tight_layout(w_pad=1.0)
    save(fig, "fig_sensitivity")


if __name__ == "__main__":
    fig_framework()
    fig_method()
    fig_time_constants()
    fig_sensitivity()
