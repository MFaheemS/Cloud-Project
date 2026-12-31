#!/usr/bin/env python3
"""
Every measured number in the revised paper, taken from the result files and the raw runs.

    python src/paper_values.py          writes results/campaign/paper_values.csv (key, value, source)

src/build_article.py puts these values into paper/revised/article_template.tex, so no measured
number of the repeated runs is typed by hand. A value that is not measured yet is written as
\\nr{value}, which prints in red. Run campaign_analysis.py and placement.py first.
"""
import csv
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import campaign_analysis as ca  # noqa: E402
import estimators as est  # noqa: E402
import placement as pl  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "campaign"
DATA = ROOT / "campaign" / "data"
A, B = "rtx-3050-laptop-gpu", "rtx-4070-laptop-gpu"
DEV = {A: "3050", B: "4070"}
PENDING = r"\nr{value}"
REF = ca.REFS["ref"]


def table(name):
    with open(RES / name, newline="", encoding="utf8") as f:
        return list(csv.DictReader(f))


def num(x, n=1):
    """Fixed decimals, no negative zero, LaTeX minus sign."""
    s = f"{float(x):.{n}f}"
    if float(s) == 0:
        s = s.lstrip("-")
    return s.replace("-", "$-$")


def span(xs, n=1):
    lo, hi = num(min(xs), n), num(max(xs), n)
    return lo if lo == hi else f"{lo}--{hi}"


def raw_facts(x):
    """Facts of one main run that are not in runs.csv."""
    f = {}
    ref, cold, final = x.rate(REF), x.rate(ca.COLD), x.tel(x.temp, REF)
    if x.thermal.any():
        f["first_slow"] = float(x.t[np.argmax(x.thermal)])
        f["slow_share"] = 100 * float(x.thermal.mean())
        f["reach"] = float(x.t[np.argmax(x.temp >= final - 1)])
        near = est.mean(y for t, y in x.series if abs(t - f["reach"]) <= 15)
        f["loss_then"] = 100 * (cold - near) / (cold - ref)
        f["after120"] = 100 * (1 - ref / est.mean(y for t, y in x.series if 105 < t <= 135))
    late = x.temp[x.t > 120]
    f["t5"], f["t95"] = (float(np.percentile(late, q)) for q in (5, 95))
    return f


def build():
    V = {}

    def put(key, value, source):
        assert key not in V, key
        V[key] = (value, source)

    runs, rejected = ca.load(DATA)
    main = [x for x in runs if x.part == "main"]
    put("n_valid", str(len(runs)), "runs"), put("n_rejected", str(len(rejected)), "rejected.csv")
    put("n_main", str(len(main)), "runs")
    assert [r[3] for r in rejected] == ["the charger was disconnected during the run"]  # "one run was repeated" in the text
    rows = [r for r in table("runs.csv")]
    per = defaultdict(list)
    for r in rows:
        per[DEV[r["device"]], r["model"], r["workload"], r["part"]].append(r)
    col = lambda rs, k: [float(r[k]) for r in rs]  # noqa: E731

    # ---- question 1 and 4
    for r in table("q1_loss.csv"):
        d = DEV[r["device"]]
        k = f"{d}.{r['model']}" + ("" if r["workload"] == "base" else f".{r['workload']}")
        rs = per[d, r["model"], r["workload"], "main" if r["workload"] == "base" else "workload"]
        s = "q1_loss.csv"
        put(f"cold.{k}", num(r["cold_mean"]), s), put(f"cold_sd.{k}", num(r["cold_sd"]), s)
        put(f"ref.{k}", num(r["ref_mean"]), s), put(f"ref_sd.{k}", num(r["ref_sd"]), s)
        put(f"loss.{k}", num(r["loss_pct_mean"]), s), put(f"loss_sd.{k}", num(r["loss_pct_sd"]), s)
        put(f"loss_range.{k}", " and ".join(num(v) for v in sorted((float(r["loss_min"]), float(r["loss_max"])))), s)
        if r["ci95_low"]:
            put(f"loss_ci.{k}", f"{num(r['ci95_low'])} to {num(r['ci95_high'])}", s)
        for name, c, n in (("clock0", "cold_clock_mhz", 0), ("clock1", "ref_clock_mhz", 0), ("j0", "cold_j_per_token", 3),
                           ("j1", "ref_j_per_token", 3), ("temp", "ref_temp_c", 1), ("p0", "cold_power_w", 1),
                           ("p1", "ref_power_w", 1), ("slow", "ref_thermal_slowdown_pct", 1)):
            put(f"{name}.{k}", num(np.mean(col(rs, c)), n), "runs.csv")
        put(f"dj.{k}", num(100 * (np.mean(col(rs, "ref_j_per_token")) / np.mean(col(rs, "cold_j_per_token")) - 1)), "runs.csv")
    for d in ("3050", "4070"):
        rs = [r for r in rows if DEV[r["device"]] == d and r["part"] == "main"]
        s = "runs.csv"
        for name, c, n in (("clock0", "cold_clock_mhz", 0), ("clock1", "ref_clock_mhz", 0), ("temp", "ref_temp_c", 1),
                           ("p0", "cold_power_w", 1), ("p1", "ref_power_w", 1), ("slow", "ref_thermal_slowdown_pct", 1),
                           ("start", "start_c", 0), ("slope", "slope_pct_per_min", 2)):
            put(f"range.{name}.{d}", span(col(rs, c), n), s)
        put(f"falling.{d}", str(sum(int(r["still_falling"]) for r in rs)), s), put(f"n.{d}", str(len(rs)), s)
        means = [float(r["loss_pct_mean"]) for r in table("q1_loss.csv") if DEV[r["device"]] == d and r["workload"] == "base"]
        put(f"range.loss.{d}", span(means), "q1_loss.csv")
        over = [100 * (float(r["cold_mean"]) / float(r["ref_mean"]) - 1) for r in table("q1_loss.csv")
                if DEV[r["device"]] == d and r["workload"] == "base"]
        put(f"range.over.{d}", span(over), "q1_loss.csv")

    rs = [r for r in rows if r["part"] == "main"]
    put("maxloss.4070", num(max(abs(float(r["loss_pct"])) for r in rs if DEV[r["device"]] == "4070")), "runs.csv")
    put("slope_abs.3050", span([-float(r["slope_pct_per_min"]) for r in rs if DEV[r["device"]] == "3050"], 2), "runs.csv")
    assert min(float(r["ref_thermal_slowdown_pct"]) for r in rs if DEV[r["device"]] == "3050") > 95      # stated in the text
    for q in ("q4", "q8"):
        v = [100 * (1 - np.mean(col(per["3050", f"{f}_{q}", "base", "main"], "ref_clock_mhz")) /
                    np.mean(col(per["3050", f"{f}_{q}", "base", "main"], "cold_clock_mhz"))) for f in ("q15b", "l1b")]
        put(f"clockloss.{q}", span(v, 0), "runs.csv")

    # ---- 4-bit against 8-bit: cold (geometric mean of the paired runs), sustained (question 2), energy
    for d, fam in (("3050", "q15b"), ("3050", "l1b"), ("4070", "q15b")):
        pick = lambda q, c: {r["rep"]: float(r[c]) for r in per[d, f"{fam}_{q}", "base", "main"]}  # noqa: E731
        a, b = pick("q4", "cold_tok_s"), pick("q8", "cold_tok_s")
        put(f"adv0.{d}.{fam}", num(100 * (math.exp(np.mean([math.log(a[k] / b[k]) for k in a])) - 1)), "runs.csv")
        for w, c in (("0", "cold_j_per_token"), ("1", "ref_j_per_token")):
            put(f"jsave{w}.{d}.{fam}", num(100 * (1 - np.mean(list(pick("q4", c).values())) / np.mean(list(pick("q8", c).values())))), "runs.csv")
        a, b = pick("q4", "ref_960_tok_s"), pick("q8", "ref_960_tok_s")
        assert all(a[k] > b[k] for k in a)                                         # "stayed faster in all pairs"
        a, b = (-np.mean(list(pick(q, "slope_pct_per_min").values())) for q in ("q4", "q8"))
        put(f"slope4abs.{d}.{fam}", num(a, 2), "runs.csv"), put(f"slope8abs.{d}.{fam}", num(b, 2), "runs.csv")
    for r in table("q2_equivalence.csv"):
        if r["reference"] != "ref":
            continue
        k = "all" if r["test"].startswith("all") else f"{DEV[r['test'].split()[0]]}.{r['test'].split()[1]}"
        put(f"adv1.{k}", num(r["q4_vs_q8_pct"]), "q2_equivalence.csv")
        put(f"adv1r.{k}", num(r["q4_vs_q8_pct"], 0), "q2_equivalence.csv")
        put(f"adv1_ci.{k}", f"{num(r['ci90_low'])} to {num(r['ci90_high'])}", "q2_equivalence.csv")
        put(f"tost.{k}", r["equivalent_within_5pct"], "q2_equivalence.csv")

    # ---- temperature as a signal
    facts = [raw_facts(x) for x in main if x.device == A]
    for k, n in (("first_slow", 0), ("slow_share", 1), ("reach", 0), ("loss_then", 0), ("after120", 0)):
        put(f"range.{k}", span([f[k] for f in facts], n), "raw runs")
    lo, hi = min(f["t5"] for f in facts), max(f["t95"] for f in facts)
    put("t5_95", f"{lo:.0f}--{hi:.0f}", "raw runs"), put("t5_95and", f"{lo:.0f} and {hi:.0f}", "raw runs")
    tau = [r for r in table("time_constants.csv") if r["device"] == A]
    put("tau_t", span([float(r["tau_temperature_s"]) for r in tau], 0), "time_constants.csv")
    put("tau_y", "--".join(f"{f(float(r['tau_rate_s']) for r in tau):,.0f}" for f in (min, max)), "time_constants.csv")
    put("tau_ratio0", span([float(r["ratio"]) for r in tau], 0), "time_constants.csv")
    put("tau_ratio", span([float(r["ratio"]) for r in tau], 1), "time_constants.csv")

    # ---- question 3
    for r in table("q3_summary.csv"):
        if r["reference"] != "ref":
            if r["part"] == "main" and "minus" not in r["estimator"]:
                put(f"err_{r['reference']}.{r['estimator']}", num(r["error_pct_mean"]), "q3_summary.csv")
            continue
        k = f"{r['part']}.{r['estimator']}"
        if "minus" in k:
            continue
        put(f"err.{k}", num(r["error_pct_mean"]), "q3_summary.csv"), put(f"worst.{k}", num(r["error_pct_worst"]), "q3_summary.csv")
        put(f"err_ci.{k}", f"{num(r['ci95_low'])}--{num(r['ci95_high'])}", "q3_summary.csv")
        put(f"time.{k}", num(r["measuring_s_mean"], 0), "q3_summary.csv"), put(f"in5.{k}", num(r["share_within_5pct"]), "q3_summary.csv")
    e = [r for r in table("q3_estimates.csv") if r["part"] == "main"]
    for m in ca.METHODS:
        rs = [r for r in e if r["estimator"] == m]
        ok = sum(abs(float(r["error_pct"])) <= ca.RELIABLE_ERR for r in rs)
        put(f"in5n.{m}", f"{ok} of {len(rs)}", "q3_estimates.csv")
        put(f"flags.{m}", str(sum(bool(r["flag"]) for r in rs)), "q3_estimates.csv")
        for dev, d in DEV.items():
            q = [r for r in rs if r["device"] == dev]
            by = defaultdict(list)
            for r in q:
                by[r["model"]].append(r)
            put(f"err.{d}.{m}", num(np.mean([np.mean([abs(float(r["error_pct"])) for r in v]) for v in by.values()])), "q3_estimates.csv")
            put(f"time.{d}.{m}", num(np.mean([float(r["measuring_s"]) for r in q]), 0), "q3_estimates.csv")
    # Additional workloads, one laptop at a time: only the RTX 3050 throttles
    extra = [r for r in table("q3_estimates.csv") if r["part"] == "workload"]
    err = lambda d, works, ms=ca.METHODS: [abs(float(r["error_pct"])) for r in extra                          # noqa: E731
                                           if DEV[r["device"]] == d and r["workload"] in works and r["estimator"] in ms]
    put("maxerr.wl", num(max(err("4070", ("long", "duty50")))), "q3_estimates.csv")
    assert all(max(err("4070", ("par4",), (m,))) > 5 for m in ca.METHODS)              # "no estimator worked"
    for m in ca.METHODS:
        v = err("3050", ("long", "par4"), (m,))
        put(f"wl3050.{m}", num(np.mean(v)), "q3_estimates.csv"), put(f"wl3050_worst.{m}", num(max(v)), "q3_estimates.csv")
    mean = {m: np.mean(err("3050", ("long", "par4"), (m,))) for m in ca.METHODS}
    assert mean["stopping_rule"] < mean["direct_300"] < mean["exp_300_bounded"] < mean["cold_60"]   # order stated in the text
    for d, w in sorted({(DEV[r["device"]], r["workload"]) for r in extra}):
        for m in ca.METHODS:
            v = err(d, (w,), (m,))
            put(f"wl_err.{d}.{w}.{m}", span(v), "q3_estimates.csv"), put(f"wl_worst.{d}.{w}.{m}", num(max(v)), "q3_estimates.csv")
    capped = [r for r in e if r["estimator"] == "stopping_rule" and r["flag"] == "no_plateau"]
    put("capped", f"{len(capped)} of {sum(r['estimator'] == 'stopping_rule' and r['device'] == A for r in e)}", "q3_estimates.csv")
    assert all(r["device"] == A for r in capped)
    b = [r for r in e if r["estimator"] == "exp_300_bounded"]
    put("tau_high_n", str(sum(r["flag"] == "tau_high" for r in b)), "q3_estimates.csv")
    put("a_bound_n", str(sum(r["flag"] == "a_bound" for r in b)), "q3_estimates.csv")
    assert {(r["device"], r["model"][-2:]) for r in b if r["flag"] == "tau_high"} == {(A, "q8")} and V["tau_high_n"][0] == "6"
    assert [r["device"] for r in b if r["flag"] == "a_bound"] == [B] * 3               # both stated in the text
    short = {"direct": "direct", "exp_free": "free", "exp_bounded": "fit", "stopping_rule": "rule"}
    for r in table("q3_sensitivity.csv"):
        k = f"sens.{short[r['estimator']]}.{r['setting'].replace(' ', '').replace('%', 'pct').replace(',', '_')}"
        put(k, num(r["error_pct_mean"]), "q3_sensitivity.csv")
        put(f"{k}.worst", num(r["error_pct_worst"]), "q3_sensitivity.csv")
        put(f"{k}.time", num(r["measuring_s_mean"], 0), "q3_sensitivity.csv")

    # ---- placement (question 7)
    # key: mean over the runs of a policy; key.each: every run in the text; key.tab: every run in the table
    def each(key, texts, source):
        put(f"{key}.each", " and ".join([", ".join(texts[:-1]), texts[-1]] if len(texts) > 1 else texts), source)
        put(f"{key}.tab", " / ".join(texts), source)

    group = defaultdict(list)
    for r in sorted(table("placement_check.csv"), key=lambda r: r["run"]):
        group[f"{r['policy']}.{r['measure'].split('_')[0]}"].append((float(r["real_gpu"]), float(r["replay_mean"])))
    for k, v in group.items():
        for name, xs in (("real", [a for a, _ in v]), ("replay", [b for _, b in v]), ("diff", [abs(a - b) for a, b in v])):
            put(f"{name}.{k}", num(np.mean(xs)), "placement_check.csv"), each(f"{name}.{k}", [num(i) for i in xs], "placement_check.csv")
    assert len({len(v) for v in group.values()}) == 1                                  # the same number of runs for every policy
    put("n_place", str(len(next(iter(group.values())))), "placement_check.csv")
    group = defaultdict(list)
    for r in sorted(table("placement_cloud_time.csv"), key=lambda r: r["run"]):
        group[r["policy"]].append(float(r["late_pct_all_cloud_late"]))
    for k, xs in group.items():
        put(f"worst_cloud.{k}", num(np.mean(xs)), "placement_cloud_time.csv"), each(f"worst_cloud.{k}", [num(i) for i in xs], "placement_cloud_time.csv")
    assert min(group["split_cold"]) > max(group["split_stopping_rule"]) > min(group["split_stopping_rule"]) > max(group["deadline_moving_average"])   # the text says that the order stays
    parts = defaultdict(lambda: defaultdict(list))
    for x in sorted((x for x in runs if x.part == "placement"), key=lambda x: x.id):
        name = x.meta["policy"]
        with open(DATA / x.device / "placement" / x.id / "arrivals.csv", newline="", encoding="utf8") as f:
            q = list(csv.DictReader(f))
        s = pl.score([(float(i["arrival_s"]), i["on_edge"] == "1", float(i["latency_s"] or math.inf)) for i in q], x.meta["deadline_s"])
        parts["p95"][name].append(num(s["p95_s"]) if math.isfinite(s["p95_s"]) else "--$^{*}$")
        parts["edge_rate"][name].append(num(x.rate(REF))), parts["edge_clock"][name].append(num(x.tel(x.clock, REF), 0))
        parts["n_req"]["all"].append((x.meta["seed"], str(len(q))))
        if "demand" not in V:
            put("demand", num(x.meta["demand_tok_s"]), "meta.json")
            for k, v in x.meta["rates"].items():
                put(f"rate.{k}", num(v), "meta.json")

    each("n_req", [n for _, n in sorted(set(parts.pop("n_req")["all"]))], "arrivals.csv")   # one number per round
    for key, v in parts.items():
        for name, texts in v.items():
            each(f"{key}.{name}", texts, "placement run")

    # ---- facts behind the limitations
    cold = (0, 60)
    part = [x for x in runs if x.part == "placement" and x.meta["policy"] != "split_cold"]       # the edge got only a part of the requests
    put("arrivals.loss", span([100 * (1 - x.rate(REF) / x.rate(cold)) for x in part]), "placement run")
    put("arrivals.share", span([100 - float(r["cloud_pct"]) for r in table("placement_cloud_time.csv") if r["policy"] != "split_cold"], 0), "placement_cloud_time.csv")
    put("arrivals.slow", span([100 * float(np.mean(x.thermal[(x.t > REF[0]) & (x.t <= REF[1])])) for x in part], 0), "placement run")
    by = defaultdict(list)
    for x in main:
        by[DEV[x.device], x.tag].append(x)
    put("sd_max.3050", num(max(100 * np.std([x.rate(REF) for x in v], ddof=1) / np.mean([x.rate(REF) for x in v]) for (d, _), v in by.items() if d == "3050")), "runs.csv")
    v = by["4070", "q15b_q4"]
    warm = max(v, key=lambda x: x.meta["gate"]["start_c"])
    put("warm_start.diff", num(max(abs(100 * (warm.rate(REF) / x.rate(REF) - 1)) for x in v)), "runs.csv")
    err = {(r["run"], r["estimator"]): abs(float(r["error_pct"])) for r in e if r["device"] == A}
    names = sorted({k for k, _ in err})
    put("rule_beats_fit", f"{sum(err[k, 'stopping_rule'] < err[k, 'exp_300_bounded'] for k in names)} of {len(names)}", "q3_estimates.csv")
    put("rule_beats_direct", f"{sum(err[k, 'stopping_rule'] < err[k, 'direct_300'] for k in names)} of {len(names)}", "q3_estimates.csv")
    # GPU energy advantage of Q4 after 20 minutes, and its limit if the rest of the computer draws the same large power in both cases
    out = {m: np.mean([sum(i["tokens"] for i in x.req if REF[0] < i["end_s"] <= REF[1]) for x in by["3050", m]]) for m in ("q15b_q4", "q15b_q8")}
    put("energy_limit.q15b", num(100 * (1 - out["q15b_q8"] / out["q15b_q4"])), "requests.csv")
    rates = {k: float(V[f"rate.{k}"][0]) for k in ("true", "cold")}
    assert rates["true"] < float(V["demand"][0]) < rates["cold"]                       # the text says that the demand lies between them
    share = {k: float(V[f"real.{k}.cloud"][0]) for k in ("deadline_moving_average", "split_stopping_rule")}
    assert share["deadline_moving_average"] < share["split_stopping_rule"]             # fewer late and fewer cloud requests

    # ---- long run, workloads, room, devices
    long_rows = {DEV[r["device"]]: r for r in table("long_run.csv")}
    for d in ("3050", "4070"):
        r = long_rows.get(d)
        put(f"long.20.{d}", num(r["rate_20min"]) if r else PENDING, "long_run.csv")
        put(f"long.40.{d}", num(r["rate_40min"]) if r else PENDING, "long_run.csv")
        put(f"long.change.{d}", num(abs(float(r["change_pct"]))) if r else PENDING, "long_run.csv")
        put(f"long.dir.{d}", ("below" if float(r["change_pct"]) < 0 else "above") if r else PENDING, "long_run.csv")
    q = [i for x in runs if x.work == "long" for i in x.req]
    put("long_prompt", span([i["prompt_tokens"] for i in q], 0), "requests.csv")
    put("base_prompt", span([i["prompt_tokens"] for x in main for i in x.req], 0), "requests.csv")
    put("long_out", span([i["tokens"] for i in q], 0), "requests.csv")
    put("base_out", span([i["tokens"] for x in main for i in x.req], 0), "requests.csv")
    p4 = [x for x in runs if x.work == "par4" and DEV[x.device] == "4070"]             # the unexplained case
    bins = [x.rate((t, t + 120)) for x in p4 for t in range(0, 1200, 120)]
    put("par4_bins", span(bins, 0), "raw runs"), put("par4_clock", span([x.tel(x.clock, (t, t + 120)) for x in p4 for t in range(0, 1200, 120)], 0), "raw runs")
    for r in table("devices.csv"):
        d = DEV[r["device"]]
        put(f"driver.{d}", r["driver"], "devices.csv"), put(f"idle.{d}", r["idle_c"], "devices.csv")
        put(f"limit.{d}", str(int(r["idle_c"]) + 3), "devices.csv"), put(f"plimit.{d}", num(r["power_limit_w"], 0), "devices.csv")
    with open(ROOT / "campaign" / "room_readings.csv", newline="", encoding="utf8") as f:
        room = [float(r["room_c"]) for r in csv.DictReader(f)]
    for d in DEV:
        p = DATA / d / "room_log.csv"
        if p.exists():
            with open(p, newline="", encoding="utf8") as f:
                room += [float(r["room_c"]) for r in csv.DictReader(f) if r["room_c"]]
    put("room", span(room, 0), "room_readings.csv, room_log.csv"), put("room_n", str(len(room)), "room_readings.csv, room_log.csv")

    # ---- question 5: fixed clocks (RTX 3050); pending until measured
    pred = {r["model"]: r for r in table("q5_prediction.csv")}
    for m in ("q15b_q4", "q15b_q8"):
        r = pred.get(m)
        put(f"clk_pred.{m}", num(r["predicted_tok_s"]) if r else PENDING, "q5_prediction.csv")
        put(f"clk_err.{m}", num(abs(float(r["error_pct"]))) if r else PENDING, "q5_prediction.csv")
        put(f"clk_mhz.{m}", num(r["sustained_clock_mhz"], 0) if r else PENDING, "q5_prediction.csv")
    fixed = defaultdict(list)
    for r in table("q5_fixed_clocks.csv"):
        fixed[int(r["locked_mhz"]), r["model"]].append(r)
    levels = {k for k, _ in fixed}
    for name, k in (("low", min(levels, default=0)), ("high", max(levels, default=0))):
        a, b = fixed.get((k, "q15b_q4")), fixed.get((k, "q15b_q8"))
        put(f"clk_adv.{name}", num(100 * (np.mean(col(a, "tok_s")) / np.mean(col(b, "tok_s")) - 1)) if a and b else PENDING, "q5_fixed_clocks.csv")
        put(f"clk_real.{name}", span(sorted(np.mean(col(x, "measured_mhz")) for x in (a, b)), 0) if a and b else PENDING, "q5_fixed_clocks.csv")
        for m, x in (("q4", a), ("q8", b)):
            put(f"clk_w.{name}.{m}", num(np.mean(col(x, "power_w"))) if x else PENDING, "q5_fixed_clocks.csv")
    put("clk_levels", {2: "two", 3: "three", 4: "four"}.get(len(levels), PENDING), "q5_fixed_clocks.csv")

    # ---- accuracy, paired
    with open(ROOT / "reproduction" / "results" / "accuracy_paired.csv", newline="", encoding="utf8") as f:
        for r in csv.DictReader(f):
            if (r["model_1"], r["model_2"]) == ("q15b_q4", "q15b_q8"):
                k = {"commonsenseqa": "csqa", "truthfulqa": "tqa"}[r["dataset"]]
                put(f"mc_p.{k}", num(r["mcnemar_exact_p"], 4 if float(r["mcnemar_exact_p"]) < 0.01 else 2), "accuracy_paired.csv")
                put(f"mc_d.{k}", num(r["difference_2_minus_1"], 3), "accuracy_paired.csv")
                put(f"mc_ci.{k}", f"{num(r['ci95_low'], 3)} to {num(r['ci95_high'], 3)}", "accuracy_paired.csv")
    return V


def main():
    V = build()
    with open(RES / "paper_values.csv", "w", newline="", encoding="utf8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(("key", "value", "source"))
        w.writerows((k, v, s) for k, (v, s) in V.items())
    print(len(V), "values written;", sum(v == PENDING for v, _ in V.values()), "pending")


if __name__ == "__main__":
    main()
