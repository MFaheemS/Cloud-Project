"""Fig. 1: framework of the study (problem, goal, four stages, testbed)."""
import csv
import sys
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import FIG, RAW  # noqa: E402

INK, MUTED, GREY, LINE = "#1f1f1e", "#4a4a46", "#6b6b66", "#c9c9c4"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "pdf.fonttype": 42})

STAGES = [
    ("#1c5cab", "#eef4fc", "Baseline reproduction",
     ["Husom et al. scripts; prompts and scoring unchanged",
      "CommonsenseQA and TruthfulQA, 200 prompts × 5 repeats",
      "Q4_K_M reproduced; Q8_0 and FP16 added",
      "Two-proportion z-test against published accuracy"],
     "Table III (accuracy)"),
    ("#0f7a53", "#ecf7f2", "Sustained-load measurement",
     ["Cool to 60 °C or below; 15-min load; recovery",
      "Sequential requests to Ollama",
      "NVML at 20 Hz: temperature, power, clock, throttling"],
     "Table IV; Figs. 3 and 4"),
    ("#b4441b", "#fdf0ea", "Steady-state estimator",
     ["Fit $y(t)=a+b\\,e^{-t/\\tau}$; report $\\hat{y}_\\infty=a$",
      "Grid search over τ with closed-form least squares",
      "A: measure longer (L = 300 s)",
      "B: extrapolate the fit (W = 60 s)"],
     "Fig. 2"),
    ("#6a4c93", "#f3effa", "Evaluation",
     ["Ablation: baseline, +A, +B, +A+B",
      "Sensitivity: window, measurement time, τ limit",
      "Backlog using the delivered rate",
      "Ground truth: mean decode rate after 700 s",
      "Error: MAPE, worst case, measurement cost"],
     "Table V; Fig. 5; Table VI"),
]


def rbox(ax, x, y, w, h, fc, ec, lw=0.8, ls="-", r=0.05):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                fc=fc, ec=ec, lw=lw, ls=ls))


def arrow(ax, p, q, color=GREY, ls="-", lw=0.9):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=8, lw=lw, color=color, ls=ls,
                                 shrinkA=0, shrinkB=0))


def bullets(ax, x, y, items, width, size=6.4, step=0.112):
    for item in items:
        lines = textwrap.wrap(item, width) if "$" not in item else [item]
        for k, line in enumerate(lines):
            ax.text(x, y, ("•  " if k == 0 else "    ") + line, fontsize=size, color=INK, va="top", ha="left")
            y -= step
        y -= 0.035
    return y


def q4_trend():
    with open(RAW / "tc_q4_reqs.csv", newline="", encoding="utf8") as f:
        s = [(float(r["elapsed"]), float(r["tok_s"])) for r in csv.DictReader(f)]
    t = [p[0] for p in s]
    y = [sum(v for tt, v in s if p[0] - 30 < tt <= p[0]) / sum(1 for tt, _ in s if p[0] - 30 < tt <= p[0])
         for p in s]
    return t, y


def fig_framework():
    W, H = 7.16, 3.0
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")

    # ---------------- problem and goal band
    top, th = 2.40, 0.44
    ax.text(0.06, top + th + 0.04, "PROBLEM", fontsize=6.2, color=MUTED, weight="bold", va="bottom")
    chips = [(0.06, 1.62, "Short benchmark on a cool GPU", "gives the profiled service rate"),
             (1.86, 1.80, "Sustained load causes throttling", "decode rate falls by 26–43%"),
             (3.84, 1.62, "Placement trusts a stale rate", "the edge receives too much work")]
    for i, (x, w, a, b) in enumerate(chips):
        rbox(ax, x, top, w, th, "#f5f5f3", LINE)
        ax.text(x + w / 2, top + th - 0.095, a, fontsize=6.8, color=INK, ha="center", va="top", weight="bold")
        ax.text(x + w / 2, top + 0.11, b, fontsize=6.3, color=MUTED, ha="center", va="bottom")
        if i < 2:
            arrow(ax, (x + w + 0.03, top + th / 2), (chips[i + 1][0] - 0.03, top + th / 2))
    gx, gw = 5.70, 1.40
    ax.text(gx, top + th + 0.04, "GOAL", fontsize=6.2, color=MUTED, weight="bold", va="bottom")
    rbox(ax, gx, top, gw, th, "#fff7e0", "#c98500", lw=1.0)
    ax.text(gx + gw / 2, top + th - 0.095, "Estimate the sustained rate", fontsize=6.8, color=INK, ha="center",
            va="top", weight="bold")
    ax.text(gx + gw / 2, top + 0.11, "from a short measurement", fontsize=6.3, color=MUTED, ha="center",
            va="bottom")
    arrow(ax, (5.49, top + th / 2), (gx - 0.03, top + th / 2))

    # ---------------- four stages
    ax.text(0.06, 2.315, "FOUR-STAGE FRAMEWORK", fontsize=6.2, color=MUTED, weight="bold", va="top")
    cw, gap, cy, ch, hh = 1.62, 0.16, 0.50, 1.70, 0.27
    for i, (dark, light, title, items, out) in enumerate(STAGES):
        x = 0.06 + i * (cw + gap)
        rbox(ax, x, cy, cw, ch, light, dark, lw=0.9)
        rbox(ax, x, cy + ch - hh, cw, hh, dark, dark, lw=0.9)
        ax.add_patch(Circle((x + 0.17, cy + ch - hh / 2), 0.085, fc="white", ec="none"))
        ax.text(x + 0.17, cy + ch - hh / 2 - 0.004, str(i + 1), fontsize=7, color=dark, ha="center",
                va="center", weight="bold")
        ax.text(x + 0.31, cy + ch - hh / 2, title, fontsize=7.1, color="white", ha="left", va="center",
                weight="bold")
        bullets(ax, x + 0.08, cy + ch - hh - 0.09, items, 33)
        rbox(ax, x + 0.08, cy + 0.07, cw - 0.16, 0.21, "white", dark, lw=0.7, r=0.03)
        ax.text(x + cw / 2, cy + 0.175, "Output: " + out, fontsize=6.4, color=dark, ha="center", va="center",
                weight="bold")
        if i < 3:
            arrow(ax, (x + cw + 0.015, cy + ch / 2), (x + cw + gap - 0.015, cy + ch / 2))

    # real 1.5B Q4 decode-rate trend (30-s rolling mean) inside stage 2
    x2 = 0.06 + (cw + gap)
    ins = fig.add_axes([(x2 + 0.22) / W, (cy + 0.40) / H, (cw - 0.36) / W, 0.27 / H])
    t, y = q4_trend()
    ins.plot(t, y, color="#0f7a53", lw=1.0)
    ins.set_xlim(0, 900)
    ins.set_ylim(55, 125)
    ins.set_xticks([0, 900])
    ins.set_xticklabels(["0 s", "900 s"], fontsize=5.4, color=MUTED)
    ins.set_yticks([66, 116])
    ins.tick_params(axis="y", labelsize=5.4, colors=MUTED, length=2, pad=1)
    ins.tick_params(axis="x", length=2, pad=1)
    for side in ("top", "right"):
        ins.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ins.spines[side].set_color(LINE)
    ins.patch.set_alpha(0)
    ins.text(895, 122, "1.5B Q4 decode rate (tok/s)", fontsize=5.3, color=MUTED, ha="right", va="top")

    # ---------------- testbed band
    rbox(ax, 0.06, 0.05, W - 0.12, 0.34, "#f5f5f3", LINE)
    ax.text(0.16, 0.22, "TESTBED\nAND DATA", fontsize=6.2, color=MUTED, weight="bold", va="center",
            linespacing=1.2)
    ax.text(1.0, 0.275, "NVIDIA RTX 3050 Laptop GPU (4 GB)   |   Windows 11   |   Ollama 0.24.0 (llama.cpp, GGUF)"
            "   |   NVML via nvidia-ml-py", fontsize=6.3, color=INK, va="center")
    ax.text(1.0, 0.155, "Qwen2.5-Instruct 0.5B and 1.5B: Q4_K_M, Q8_0, FP16   |   raw logs and analysis scripts "
            "in the public repository (reproduce_all.py)", fontsize=6.3, color=INK, va="center")

    fig.savefig(FIG / "fig_framework.pdf", metadata={"CreationDate": None})
    fig.savefig(FIG / "fig_framework.png", dpi=220)
    plt.close(fig)
    print("wrote", FIG / "fig_framework.pdf")


if __name__ == "__main__":
    fig_framework()
