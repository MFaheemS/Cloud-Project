#!/usr/bin/env python3
"""
Figures of the revised paper, drawn from the repeated runs and their result files.

    python src/campaign_figures.py            writes paper/revised/figures/*.pdf (and .png previews)

  fig_framework.pdf       Fig. 1  framework of the study
  fig_method.pdf          Fig. 2  protocol and the estimators on one measured run
  fig_sustained.pdf       Fig. 3  decode rate and temperature on both laptops
  fig_sensitivity.pdf     Fig. 4  trade-off between measuring time and estimator error

  fig_time_constants.pdf  time constants of temperature and decode rate (not in the paper, its numbers are in Section V-C)

Run campaign_analysis.py and extra_analysis.py first.
"""
import csv
import math
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Circle, Rectangle  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import campaign_analysis as ca  # noqa: E402
import estimators as est  # noqa: E402
from fig_framework import arrow, bullets, rbox  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES, FIG = ROOT / "results" / "campaign", ROOT / "paper" / "revised" / "figures"
A, B = "rtx-3050-laptop-gpu", "rtx-4070-laptop-gpu"
BLUE, ORANGE, GREEN, GREY = "#2a78d6", "#eb6834", "#1baf7a", "#6b6b66"
INK, MUTED, LINE, BAND = "#1f1f1e", "#4a4a46", "#c9c9c4", "#ececea"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"], "mathtext.fontset": "stix",
    "font.size": 8, "axes.labelsize": 8, "legend.fontsize": 6.8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.titlesize": 7.8, "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": GREY, "xtick.color": MUTED, "ytick.color": MUTED, "axes.labelcolor": INK,
})


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf", metadata={"CreationDate": None})
    fig.savefig(FIG / f"{name}.png", dpi=220)
    plt.close(fig)
    print("wrote", name)


def table(name):
    with open(RES / name, newline="", encoding="utf8") as f:
        return list(csv.DictReader(f))


def smooth(t, y, grid, w=30):
    """Mean of the values in the w seconds before each grid point."""
    t, y = np.asarray(t), np.asarray(y)
    return np.array([y[(t > g - w) & (t <= g)].mean() if ((t > g - w) & (t <= g)).any() else np.nan for g in grid])


# ------------------------------------------------------------------ Fig. 1
STAGES = [
    ("#0f7a53", "#ecf7f2", "Sustained-load runs",
     ["Cool start, 20-min load, 3 runs",
      "Two laptop GPUs, two model families, Q4 and Q8",
      "NVML at 10 Hz: temperature, power, clock, throttling"],
     "Table III; Fig. 3"),
    ("#1c5cab", "#eef4fc", "Fixed-clock runs",
     ["Q4 and Q8 at four fixed clock settings, no throttling",
      "Does the clock predict the sustained rate? Limit: 5%",
      "Time per token split into a part that scales with the clock and a part that does not"],
     "Section V-B"),
    ("#b4441b", "#fdf0ea", "Offline estimators",
     ["Direct: 60, 300 and 900 s",
      "Clock ratio and power ratio",
      "Fit $y(t)=a+b\\,e^{-t/\\tau}$, free and bounded",
      "Stopping rule: measure until the rate stops falling",
      "Error against measuring time"],
     "Table IV; Figs. 2 and 4"),
    ("#6a4c93", "#f3effa", "Case study",
     ["Closed-loop runs, random arrivals, 5-s deadline",
      "Fixed split: needs an offline rate",
      "Queue-aware rule: uses its own recent rate",
      "Late, cloud and finished requests"],
     "Table V"),
]


def fig_framework(runs):
    x = next(r for r in runs if r.device == A and r.id == "q15b_q4_base_r1")
    loss = [float(r["loss_pct_mean"]) for r in table("q1_loss.csv") if r["device"] == A and r["workload"] == "base"]
    W, H = 7.16, 3.0
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W), ax.set_ylim(0, H), ax.axis("off")
    top, th = 2.40, 0.44
    ax.text(0.06, top + th + 0.04, "PROBLEM", fontsize=6.2, color=MUTED, weight="bold", va="bottom")
    chips = [(0.06, 1.62, "Short benchmark on a cool GPU", "gives the profiled service rate"),
             (1.86, 1.80, "Sustained load can throttle", f"RTX 3050: decode rate falls by {min(loss):.0f}–{max(loss):.0f}%"),
             (3.84, 1.62, "A number fixed in advance", "split, capacity plan, benchmark")]
    for i, (cx, w, a, b) in enumerate(chips):
        rbox(ax, cx, top, w, th, "#f5f5f3", LINE)
        ax.text(cx + w / 2, top + th - 0.095, a, fontsize=6.8, color=INK, ha="center", va="top", weight="bold")
        ax.text(cx + w / 2, top + 0.11, b, fontsize=6.3, color=MUTED, ha="center", va="bottom")
        if i < 2:
            arrow(ax, (cx + w + 0.03, top + th / 2), (chips[i + 1][0] - 0.03, top + th / 2))
    gx, gw = 5.70, 1.40
    ax.text(gx, top + th + 0.04, "GOAL", fontsize=6.2, color=MUTED, weight="bold", va="bottom")
    rbox(ax, gx, top, gw, th, "#fff7e0", "#c98500", lw=1.0)
    ax.text(gx + gw / 2, top + th - 0.095, "Predict the 20-min rate", fontsize=6.8, color=INK, ha="center", va="top", weight="bold")
    ax.text(gx + gw / 2, top + 0.11, "and the time this takes", fontsize=6.3, color=MUTED, ha="center", va="bottom")
    arrow(ax, (5.49, top + th / 2), (gx - 0.03, top + th / 2))

    ax.text(0.06, 2.315, "FOUR-STAGE FRAMEWORK", fontsize=6.2, color=MUTED, weight="bold", va="top")
    cw, gap, cy, ch, hh = 1.62, 0.16, 0.50, 1.70, 0.27
    for i, (dark, light, title, items, out) in enumerate(STAGES):
        cx = 0.06 + i * (cw + gap)
        rbox(ax, cx, cy, cw, ch, light, dark, lw=0.9)
        rbox(ax, cx, cy + ch - hh, cw, hh, dark, dark, lw=0.9)
        ax.add_patch(Circle((cx + 0.17, cy + ch - hh / 2), 0.085, fc="white", ec="none"))
        ax.text(cx + 0.17, cy + ch - hh / 2 - 0.004, str(i + 1), fontsize=7, color=dark, ha="center", va="center", weight="bold")
        ax.text(cx + 0.31, cy + ch - hh / 2, title, fontsize=7.1, color="white", ha="left", va="center", weight="bold")
        bullets(ax, cx + 0.08, cy + ch - hh - 0.09, items, 33)
        rbox(ax, cx + 0.08, cy + 0.07, cw - 0.16, 0.21, "white", dark, lw=0.7, r=0.03)
        ax.text(cx + cw / 2, cy + 0.175, "Output: " + out, fontsize=6.4, color=dark, ha="center", va="center", weight="bold")
        if i < 3:
            arrow(ax, (cx + cw + 0.015, cy + ch / 2), (cx + cw + gap - 0.015, cy + ch / 2))

    x2 = 0.06
    ins = fig.add_axes([(x2 + 0.24) / W, (cy + 0.40) / H, (cw - 0.38) / W, 0.25 / H])
    grid = np.arange(5, 1201, 5)
    t, y = zip(*x.series)
    ins.plot(grid, smooth(t, y, grid), color="#0f7a53", lw=1.0)
    ins.set_xlim(0, 1200), ins.set_ylim(60, 130)
    ins.set_xticks([0, 1200], ["0 s", "1,200 s"], fontsize=5.4, color=MUTED)
    ins.set_yticks([round(x.rate((960, 1200))), round(x.rate((0, 60)))])
    ins.tick_params(axis="y", labelsize=5.4, colors=MUTED, length=2, pad=1)
    ins.tick_params(axis="x", length=2, pad=1)
    for side in ("left", "bottom"):
        ins.spines[side].set_color(LINE)
    ins.patch.set_alpha(0)
    ins.text(1195, 128, "1.5B Q4, RTX 3050 (tok/s)", fontsize=5.3, color=MUTED, ha="right", va="top")

    rbox(ax, 0.06, 0.05, W - 0.12, 0.34, "#f5f5f3", LINE)
    ax.text(0.16, 0.22, "TESTBED\nAND DATA", fontsize=6.2, color=MUTED, weight="bold", va="center", linespacing=1.2)
    ax.text(1.0, 0.275, "NVIDIA RTX 3050 Laptop GPU (4 GB) and RTX 4070 Laptop GPU (8 GB)   |   Windows 11   |   Ollama 0.24.0 "
            "(llama.cpp, GGUF)   |   NVML", fontsize=6.3, color=INK, va="center")
    ax.text(1.0, 0.155, "Qwen2.5 1.5B and Llama 3.2 1B: Q4_K_M and Q8_0   |   setup checked with the accuracy of Husom et al. (Table VI)   |   "
            "raw logs, plan and scripts public", fontsize=6.3, color=INK, va="center")
    save(fig, "fig_framework")


# ------------------------------------------------------------------ Fig. 2
def fig_method(runs):
    x = next(r for r in runs if r.device == A and r.id == "q15b_q4_base_r1")
    s = x.series
    cold, direct, fit, rule, ref = est.cold(s), est.direct(s), est.exponential(s), est.plateau(s), x.rate((960, 1200))
    stop = rule["cost_s"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.16, 1.95), gridspec_kw={"width_ratios": [1, 1.25]})
    a1.set_xlim(-430, 1640), a1.set_ylim(0, 1), a1.axis("off")
    for a, b, c, txt in ((-410, 0, "#f1f1ef", "Cool until\nstable"), (0, 1200, "#e3edf9", "Continuous load: 20 min"),
                         (1200, 1630, "#f1f1ef", "Recovery:\n2 min")):
        a1.add_patch(Rectangle((a, 0.62), b - a, 0.21, fc=c, ec=GREY, lw=0.6))
        a1.text((a + b) / 2, 0.725, txt, ha="center", va="center", fontsize=6.3, color=INK)
    for t in (0, 1200):
        a1.text(t, 0.595, f"{t:,} s", ha="center", va="top", fontsize=6, color=MUTED)
    marks = [(0, 60, INK, "0–60 s: cold rate", 0.43), (0, 300, ORANGE, "0–300 s: direct, clock, power, fit", 0.31),
             (0, stop, BLUE, "stopping rule", 0.19), (960, 1200, GREEN, "960–1,200 s: 20-min rate", 0.07)]
    for a, b, c, txt, y in marks:
        a1.add_patch(Rectangle((a, y), b - a, 0.06, fc=c, ec="none"))
        a1.text(b + 25, y + 0.03, txt, ha="left", va="center", fontsize=6, color=INK)
    a1.text(-430, 0.99, "(a) Protocol for each sustained run", fontsize=7.8, ha="left", va="top")

    t, y = zip(*s)
    a2.scatter(t, y, s=2, color=GREY, alpha=0.28, lw=0)
    ts = np.arange(1, 1201)
    b0, tau = None, fit["tau"]
    pts = [(p, q) for p, q in s if p <= 300]
    e = np.array([math.exp(-(p - pts[0][0]) / tau) for p, _ in pts])
    b0 = float((e * (np.array([q for _, q in pts]) - fit["rate"])).sum() / (e * e).sum())
    a2.plot(ts, fit["rate"] + b0 * np.exp(-(ts - pts[0][0]) / tau), color=ORANGE, lw=1.1, ls="--")
    for lo, hi, v, c in ((0, 60, cold["rate"], INK), (240, 300, direct["rate"], ORANGE), (stop - 60, stop, rule["rate"], BLUE),
                         (960, 1200, ref, GREEN)):
        a2.axvspan(lo, hi, color=BAND, lw=0, zorder=0)
        a2.plot([lo, hi], [v, v], color=c, lw=2.0, solid_capstyle="butt")
    note = dict(fontsize=6.2, color=INK, bbox=dict(fc="white", ec="none", pad=0.6, alpha=0.8))
    a2.text(68, cold["rate"] + 1, f"cold {cold['rate']:.1f}", va="center", **note)
    a2.text(308, direct["rate"] + 6, f"direct {direct['rate']:.1f}", va="center", **note)
    a2.text(stop - 30, rule["rate"] + 9, f"stopping rule {rule['rate']:.1f}", va="center", ha="center", **note)
    a2.text(1200, ref + 9, f"20-min rate {ref:.1f}", va="center", ha="right", **note)
    a2.text(560, 60.5, f"bounded fit: a = {fit['rate']:.1f}", va="center", ha="center", **note)
    a2.set_xlim(0, 1210), a2.set_ylim(55, 128)
    a2.set_xlabel("Time under continuous load (s)"), a2.set_ylabel("Decode rate (tokens/s)")
    a2.set_title("(b) Estimates for one run (RTX 3050, 1.5B Q4_K_M)", loc="left")
    a2.grid(axis="y", color=BAND, lw=0.5)
    fig.tight_layout(w_pad=1.2)
    save(fig, "fig_method")


# ------------------------------------------------------------------ Fig. 3
def fig_sustained(runs):
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(3.5, 3.0), sharex=True, gridspec_kw={"height_ratios": [1.45, 1]})
    grid = np.arange(15, 1201, 5)
    for dev, style in ((A, "-"), (B, (0, (3, 1.2)))):
        for tag, c in (("q15b_q4", BLUE), ("q15b_q8", ORANGE)):
            rs = [r for r in runs if r.part == "main" and r.device == dev and r.tag == tag]
            ys = np.array([smooth(*zip(*r.series), grid) for r in rs])
            a1.fill_between(grid, ys.min(0), ys.max(0), color=c, alpha=0.22, lw=0)
            a1.plot(grid, ys.mean(0), color=c, lw=1.4, ls=style)
            hot = np.array([smooth(r.t, r.temp, grid, 10) for r in rs])
            a2.plot(grid, hot.mean(0), color=c, lw=1.2, ls=style)
    a1.axvspan(0, 60, color=BAND, lw=0, zorder=0), a2.axvspan(0, 60, color=BAND, lw=0, zorder=0)
    a1.axvspan(960, 1200, color="#e4f4ed", lw=0, zorder=0), a2.axvspan(960, 1200, color="#e4f4ed", lw=0, zorder=0)
    a1.text(520, 224, "RTX 4070, Q4_K_M", fontsize=6.5, color=INK, ha="center", va="center")
    a1.text(520, 152, "RTX 4070, Q8_0", fontsize=6.5, color=INK, ha="center", va="center")
    a1.text(330, 109, "RTX 3050, Q4_K_M", fontsize=6.5, color=INK, ha="left", va="center")
    a1.text(330, 58, "RTX 3050, Q8_0", fontsize=6.5, color=INK, ha="left", va="center")
    a1.set_ylim(40, 285), a1.set_ylabel("Decode rate (tokens/s)")
    a1.set_title("(a) Qwen2.5 1.5B, mean and range of three runs", loc="left")
    a1.legend([Line2D([], [], color=BLUE, lw=1.4), Line2D([], [], color=ORANGE, lw=1.4)], ["Q4_K_M", "Q8_0"], ncol=2, frameon=False,
              loc="upper right", bbox_to_anchor=(0.8, 1.02), handlelength=1.5, columnspacing=1)
    a2.text(520, 92.6, "RTX 3050", fontsize=6.5, color=INK, ha="center", va="center")
    a2.text(520, 66, "RTX 4070", fontsize=6.5, color=INK, ha="center", va="center")
    a2.set_ylim(40, 97), a2.set_xlim(0, 1200), a2.set_ylabel("GPU temp. (°C)"), a2.set_xlabel("Time under continuous load (s)")
    a2.set_title("(b) GPU temperature, mean of three runs", loc="left")
    for a in (a1, a2):
        a.grid(axis="y", color=BAND, lw=0.5), a.set_axisbelow(True)
    fig.tight_layout(h_pad=0.6)
    save(fig, "fig_sustained")


# ------------------------------------------------------------------ not in the paper
def fig_time_constants():
    names = {"q15b_q4": "Qwen 1.5B Q4", "q15b_q8": "Qwen 1.5B Q8", "l1b_q4": "Llama 1B Q4", "l1b_q8": "Llama 1B Q8"}
    rows = [r for r in table("time_constants.csv") if r["device"] == A]
    fig, ax = plt.subplots(figsize=(3.5, 1.75))
    for i, (tag, name) in enumerate(names.items()):
        y = len(names) - 1 - i
        rs = [r for r in rows if r["model"] == tag]
        for k, c, m in (("tau_temperature_s", BLUE, "o"), ("tau_rate_s", ORANGE, "D")):
            v = [float(r[k]) for r in rs]
            ax.plot([min(v), max(v)], [y, y], color=c, lw=1.2, alpha=0.6)
            ax.scatter(v, [y] * len(v), s=20, color=c, marker=m, lw=0.7, ec="white", zorder=3,
                       label=("Temperature" if m == "o" else "Decode rate") if i == 0 else None)
        ratio = [float(r["ratio"]) for r in rs]
        lo, hi = f"{min(ratio):.0f}", f"{max(ratio):.0f}"
        ax.text(1420, y, (lo if lo == hi else f"{lo}–{hi}") + "×", fontsize=6.8, color=INK, va="center", ha="left")
    ax.text(1420, len(names) - 0.42, "ratio", fontsize=6.5, color=MUTED, va="bottom", ha="left")
    ax.axvline(1200, color=GREY, lw=0.7, ls=":")
    ax.text(1180, -0.42, "run length", fontsize=6, color=MUTED, ha="right", va="center")
    ax.set_xscale("log"), ax.set_xlim(35, 1350)
    ax.set_xticks([50, 100, 200, 400, 800], ["50", "100", "200", "400", "800"]), ax.minorticks_off()
    ax.set_yticks(range(len(names)), list(names.values())[::-1]), ax.set_ylim(-0.6, len(names) - 0.5)
    ax.set_xlabel("Fitted time constant (s), log scale")
    ax.grid(axis="x", color=BAND, lw=0.5), ax.set_axisbelow(True)
    fig.legend(loc="upper center", ncol=2, frameon=False, handletextpad=0.3, columnspacing=1.2, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 0.99, 0.94))
    save(fig, "fig_time_constants")


# ------------------------------------------------------------------ Fig. 4
def fig_sensitivity():
    rows, trade = table("extra_settings_3050.csv"), table("extra_tradeoff.csv")          # the laptop that throttles
    n_runs = len([r for r in table("runs.csv") if r["part"] == "main" and "3050" in r["device"]])
    main = next(r for r in rows if r["estimator"] == "stopping_rule" and r["setting"] == "tolerance 2%, gap 120 s")
    fig, axs = plt.subplots(1, 3, figsize=(7.16, 2.15))
    for ax, col, own, title, top in ((axs[0], "rtx3050_mean", "error_pct_mean", "(a) Mean error", 70), (axs[1], "rtx3050_worst", "error_pct_worst", "(b) Error of the worst run", 92)):
        for name, c, m, lab in (("direct", GREY, "s", "direct"), ("clock", GREEN, "^", "clock ratio"), ("fit", ORANGE, "o", "bounded fit")):
            q = [r for r in trade if r["estimator"] == name]
            ax.plot([float(r["window_s"]) for r in q], [float(r[col]) for r in q], color=c, marker=m, ms=3.2, lw=1.2, label=lab)
        ax.plot(float(main["measuring_s_mean"]), float(main[own]), color=BLUE, marker="D", ms=5, lw=0, label="stopping rule")
        ax.axhline(5, color=GREY, lw=0.7, ls=":")
        ax.set_xlabel("Measuring time (s)"), ax.set_ylabel("Error (%)"), ax.set_ylim(0, top), ax.set_xlim(0, 940)
        ax.set_xticks([0, 300, 600, 900]), ax.set_title(title, loc="left")
    axs[0].legend(frameon=False, loc="upper right", handlelength=1.6)
    ax = axs[2]
    stable = lambda r: 100 * (1 - int(r["runs_flagged"]) / n_runs)  # noqa: E731
    for gap, c, m in ((60, GREY, "s"), (120, BLUE, "D"), (180, GREEN, "o")):
        q = [r for r in rows if r["estimator"] == "stopping_rule" and r["setting"].endswith(f"gap {gap} s")]
        ax.scatter([stable(r) for r in q], [float(r["error_pct_worst"]) for r in q], color=c, marker=m, s=16, lw=0, label=f"gap {gap} s", zorder=3)
    spots = defaultdict(list)                                              # settings at nearly the same place share one label
    for r in rows:
        if r["estimator"] == "stopping_rule":
            spots[round(stable(r)), round(float(r["error_pct_worst"]))].append(round(float(r["measuring_s_mean"])))
    for k, ((x, y), t) in enumerate(sorted(spots.items())):                  # labels alternate above and below
        left, below = x == 100, k % 2 == 1
        ax.annotate((f"{min(t)}" if min(t) == max(t) else f"{min(t)}–{max(t)}") + " s", (x, y), xytext=(-6, 0) if left else (0, -7 if below else 6),
                    textcoords="offset points", ha="right" if left else "center", va="center" if left else "top" if below else "bottom", fontsize=5.8, color=INK)
    ax.plot(stable(main), float(main["error_pct_worst"]), marker="o", ms=8.5, mfc="none", mec=INK, mew=0.8, lw=0, zorder=4)
    ax.axhline(5, color=GREY, lw=0.7, ls=":")
    ax.set_xlabel("Runs that became stable (%)"), ax.set_ylabel("Error of the worst run (%)"), ax.set_ylim(-4, 56), ax.set_xlim(-8, 108)
    ax.set_title("(c) Settings of the stopping rule", loc="left"), ax.legend(frameon=False, loc="upper left", handletextpad=0.1)
    for ax in axs:
        ax.grid(axis="y", color=BAND, lw=0.5), ax.set_axisbelow(True)
    fig.tight_layout(w_pad=1.0)
    save(fig, "fig_sensitivity")


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    runs, _ = ca.load(ROOT / "campaign" / "data")
    fig_framework(runs), fig_method(runs), fig_sustained(runs), fig_time_constants(), fig_sensitivity()


if __name__ == "__main__":
    main()
