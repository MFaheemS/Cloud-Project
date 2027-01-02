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
import extra_analysis as ex  # noqa: E402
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
        put(f"loss_min.{k}", num(r["loss_min"]), s), put(f"loss_max.{k}", num(r["loss_max"]), s), put(f"runs.{k}", r["runs"], s)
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
    # key: mean over the runs of a policy; key.span: lowest and highest run
    def both(key, xs, source, n=1, mark=""):
        put(key, num(np.mean(xs), n) + mark, source), put(f"{key}.span", span(xs, n) + mark, source)

    group = defaultdict(list)
    for r in sorted(table("placement_check.csv"), key=lambda r: r["run"]):
        group[f"{r['policy']}.{r['measure'].split('_')[0]}"].append((float(r["real_gpu"]), float(r["replay_mean"])))
    for k, v in group.items():
        for name, xs in (("real", [a for a, _ in v]), ("replay", [b for _, b in v]), ("diff", [abs(a - b) for a, b in v])):
            both(f"{name}.{k}", xs, "placement_check.csv")
    assert len({len(v) for v in group.values()}) == 1                                  # the same number of runs for every policy
    put("n_place", str(len(next(iter(group.values())))), "placement_check.csv")
    put("replay.max", num(max(abs(a - b) for k, v in group.items() if k.endswith(".late") for a, b in v)), "placement_check.csv")
    group = defaultdict(list)
    for r in sorted(table("placement_cloud_time.csv"), key=lambda r: r["run"]):
        group[r["policy"]].append(float(r["late_pct_all_cloud_late"]))
    for k, xs in group.items():
        both(f"worst_cloud.{k}", xs, "placement_cloud_time.csv")
    assert min(group["split_cold"]) > max(group["split_stopping_rule"]) > min(group["split_stopping_rule"]) > max(group["deadline_moving_average"])   # the text says that the order stays
    parts, unfinished, n_req = defaultdict(lambda: defaultdict(list)), defaultdict(bool), {}
    for x in sorted((x for x in runs if x.part == "placement"), key=lambda x: x.id):
        name = x.meta["policy"]
        with open(DATA / x.device / "placement" / x.id / "arrivals.csv", newline="", encoding="utf8") as f:
            q = list(csv.DictReader(f))
        s = pl.score([(float(i["arrival_s"]), i["on_edge"] == "1", float(i["latency_s"] or math.inf)) for i in q], x.meta["deadline_s"])
        row = next(r for r in table("extra_placement.csv") if r["run"] == x.id)
        unfinished[name] |= not math.isfinite(s["p95_s"])
        parts["p95"][name].append(s["p95_s"] if math.isfinite(s["p95_s"]) else float(row["p95_s"]))
        parts["finished"][name].append(float(row["finished_pct"])), parts["open"][name].append(100 - float(row["finished_pct"]))
        parts["edge_rate"][name].append(x.rate(REF))
        assert n_req.setdefault(x.meta["seed"], len(q)) == len(q)                      # the same arrivals for all policies of a round
        if "demand" not in V:
            put("demand", num(x.meta["demand_tok_s"]), "meta.json")
            for k, v in x.meta["rates"].items():
                put(f"rate.{k}", num(v), "meta.json")

    put("n_req", span(list(n_req.values()), 0), "arrivals.csv")
    for key, v in parts.items():
        for name, xs in v.items():
            both(f"{key}.{name}", xs, "placement run", mark="$^{*}$" if key == "p95" and unfinished[name] else "")
    for key, q in zip(("cold_rule", "rule_queue"), table("extra_placement_pairs.csv"), strict=True):
        assert q["rounds"] == q["rounds_with_more_late"] == V["n_place"][0] == "5" and float(q["low95"]) > 0      # rule of the plan for "better"; the text says five
        put(f"pair.{key}", num(q["difference_points"]), "extra_placement_pairs.csv")
        put(f"pair.{key}.ci", f"{num(q['low95'])} to {num(q['high95'])}", "extra_placement_pairs.csv")

    # ---- additional analysis (extra_analysis.py)
    rows_x = table("extra_estimators.csv")
    for m in sorted({r["estimator"] for r in rows_x}):
        for prefix, kind, part in (("x", "decode", "main"), ("xd", "delivered", "main")):
            q = [((DEV[r["device"]], r["model"]), float(r["error_pct"])) for r in rows_x if (r["estimator"], r["rate_type"], r["part"]) == (m, kind, part)]
            if q:
                mean, worst, share_ok = ex.summary(q)
                put(f"{prefix}.both.{m}", num(mean), "extra_estimators.csv"), put(f"{prefix}.worst.{m}", num(worst), "extra_estimators.csv")
                put(f"{prefix}.in5.{m}", num(share_ok), "extra_estimators.csv")
                for d in ("3050", "4070"):
                    of_d = ex.summary([i for i in q if i[0][0] == d])
                    put(f"{prefix}.{d}.{m}", num(of_d[0]), "extra_estimators.csv"), put(f"{prefix}.{d}.worst.{m}", num(of_d[1]), "extra_estimators.csv")
                    put(f"{prefix}.{d}.in5.{m}", num(of_d[2]), "extra_estimators.csv")
                    put(f"{prefix}.{d}.in5n.{m}", f"{sum(abs(e) <= 5 for k, e in q if k[0] == d)} of {sum(k[0] == d for k, _ in q)}", "extra_estimators.csv")
                    put(f"{prefix}.{d}.time.{m}", num(np.mean([float(r["measuring_s"]) for r in rows_x if (r["estimator"], r["rate_type"], r["part"], DEV[r["device"]]) == (m, kind, part, d)]), 0), "extra_estimators.csv")
        put(f"x.time.{m}", num(np.mean([float(r["measuring_s"]) for r in rows_x if (r["estimator"], r["rate_type"], r["part"]) == (m, "decode", "main")]), 0), "extra_estimators.csv")
        q = [(r["workload"], float(r["error_pct"])) for r in rows_x if r["estimator"] == m and r["part"] == "workload" and DEV[r["device"]] == "3050"]
        mean, worst, _ = ex.summary(q)
        put(f"xw.{m}", num(mean), "extra_estimators.csv"), put(f"xw_worst.{m}", num(worst), "extra_estimators.csv")
    f = lambda k: float(V[k][0].replace("$-$", "-"))  # noqa: E731
    for m in ca.METHODS:                                                               # both scripts must give the same errors
        assert V[f"x.both.{m}"][0] == V[f"err.main.{m}"][0] and V[f"x.worst.{m}"][0] == V[f"worst.main.{m}"][0], m
    assert f("x.3050.exp_300_bounded") < f("x.3050.clock_300") < f("x.3050.power_300") < f("x.3050.direct_300")       # stated in the text
    assert min(f(f"x.3050.{m}") for m in ("exp_300_bounded", "exp_300_free", "clock_300", "power_300", "direct_300")) > 10
    assert f("x.in5.direct_900") >= 90 > f("x.in5.stopping_rule") and f("x.both.direct_900") <= f("x.both.stopping_rule")
    for r in table("extra_tradeoff.csv"):
        for k, c in (("mean", "rtx3050_mean"), ("worst", "rtx3050_worst"), ("in5", "rtx3050_share_within_5pct")):   # the laptop that throttles
            put(f"tr.{r['estimator']}.{r['window_s']}.{k}", num(r[c]), "extra_tradeoff.csv")
    fits = {int(r["window_s"]): r for r in table("extra_tradeoff.csv") if r["estimator"] == "fit"}
    assert min(fits, key=lambda w: float(fits[w]["rtx3050_mean"])) == min(fits, key=lambda w: float(fits[w]["rtx3050_worst"])) == 480
    rule = [r for r in table("extra_settings_3050.csv") if r["estimator"] == "stopping_rule"]
    chosen = next(r for r in rule if r["setting"] == "tolerance 2%, gap 120 s")
    assert num(chosen["error_pct_mean"]) == V["x.3050.stopping_rule"][0] and num(chosen["measuring_s_mean"], 0) == V["x.3050.time.stopping_rule"][0]
    tau = [float(r["error_pct_mean"]) for r in table("extra_settings_3050.csv") if r["estimator"] == "fit_300"]
    put("tau_cap.low", num(min(tau)), "extra_settings_3050.csv"), put("tau_cap.high", num(max(tau)), "extra_settings_3050.csv")
    fast, safe = [r for r in rule if float(r["measuring_s_mean"]) < 600], [r for r in rule if float(r["error_pct_worst"]) < 8]
    put("rule_fast_worst", num(min(float(r["error_pct_worst"]) for r in fast)), "extra_settings_3050.csv")
    put("rule_fast_time", span([float(r["measuring_s_mean"]) for r in fast], 0), "extra_settings_3050.csv")
    assert len(fast) == 4 and len(safe) == 5 and not any(r in safe for r in fast)               # both numbers are in the text
    put("rule_safe_time", span([float(r["measuring_s_mean"]) for r in safe], 0), "extra_settings_3050.csv")
    put("rule_safe_capped", span([float(r["runs_flagged"]) for r in safe], 0), "extra_settings_3050.csv")
    assert len(rule) == 12
    put("d900.worst2", num(max(abs(float(r["error_pct"])) for r in rows_x if (r["estimator"], r["rate_type"], r["part"]) == ("direct_900", "decode", "main")), 2), "extra_estimators.csv")
    for r in table("extra_delivered.csv"):
        k = f"{DEV[r['device']]}.{r['model']}"
        put(f"del_cold.{k}", num(r["cold_tok_s"]), "extra_delivered.csv"), put(f"del_ref.{k}", num(r["rate_20min_tok_s"]), "extra_delivered.csv")
    put("del_loss.3050", span([float(r["loss_pct"]) for r in table("extra_delivered.csv") if DEV[r["device"]] == "3050"]), "extra_delivered.csv")
    for r in table("extra_clock_model.csv"):
        put(f"clk_fixed.{r['model']}", num(r["fixed_share_pct"], 0), "extra_clock_model.csv"), put(f"clk_r2.{r['model']}", num(r["r2"], 2), "extra_clock_model.csv")
    cyc = {r["model"]: float(r["kilocycles_per_token"]) for r in table("extra_clock_model.csv")}
    put("clk_cycles", num(100 * (cyc["q15b_q4"] / cyc["q15b_q8"] - 1), 0), "extra_clock_model.csv")
    for r in table("extra_horizon.csv"):
        if DEV[r["device"]] == "3050":
            for w in ("20", "40"):
                put(f"hor.{w}.{r['estimator']}", num(abs(float(r[f"error_{w}min_pct"]))), "extra_horizon.csv")
            if r["estimator"] in ("stopping_rule", "exp_300_bounded"):                 # "above" and "below" in the text
                assert all((float(r[f"error_{w}min_pct"]) > 0) == (r["estimator"] == "stopping_rule") for w in ("20", "40"))
    for d in ("3050", "4070"):
        for name, n in (("together", "3"), ("alone", "0")):
            v = [float(r["median_decode_tok_s"]) for r in table("extra_clients.csv")
                 if DEV[r["device"]] == d and r["together_within_s"] == "0.25" and r["others_started_together"] == n]
            put(f"{name}.{d}", span(v, 0), "extra_clients.csv")
    slope = table("extra_power_slope.csv")
    assert len(slope) == 12 and min(float(r["correlation"]) for r in slope) > 0.95
    put("watt.pct", span([float(r["pct_of_20min_rate_per_w"]) for r in slope]), "extra_power_slope.csv")
    clients = [r for r in table("extra_clients.csv") if DEV[r["device"]] == "4070" and r["together_within_s"] == "0.25"]
    put("clients.cpu", span([float(r["cpu_pct"]) for r in clients], 0), "extra_clients.csv"), put("clients.prompt", span([float(r["median_prompt_s"]) for r in clients], 2), "extra_clients.csv")
    x = next(x for x in runs if x.device == A and x.id == "q15b_q4_par4_r1")           # a step of the total rate while the clock did not change
    step = [(sum(q["tokens"] for q in x.req if a < q["end_s"] <= a + 60) / 60, x.tel(x.clock, (a, a + 60))) for a in (300, 360)]
    assert abs(step[0][1] - step[1][1]) < 1
    put("step.before", num(step[0][0]), "requests.csv"), put("step.after", num(step[1][0]), "requests.csv"), put("step.clock", num(step[0][1], 0), "requests.csv")
    # the five placement runs that kept the GPU busy, as a test of the estimators on runs made after their settings were fixed
    sat = defaultdict(list)
    for r in table("extra_saturated.csv"):
        sat[r["estimator"]].append(abs(float(r["error_pct"])))
    for m, xs in sat.items():
        assert len(xs) == 5
        put(f"sat.{m}", num(np.mean(xs)), "extra_saturated.csv"), put(f"sat.worst.{m}", num(max(xs)), "extra_saturated.csv"), put(f"sat.n5.{m}", str(sum(e <= 5 for e in xs)), "extra_saturated.csv")
    put("sat.best300", num(min(np.mean(xs) for m, xs in sat.items() if "300" in m)), "extra_saturated.csv")
    service = table("extra_service.csv")
    full = lambda r: float(r["busy_pct"]) > 99.9  # noqa: E731
    col_s = lambda q, k: [float(r[k]) for r in q]  # noqa: E731
    place = [r for r in service if r["part"] == "placement"]
    cold_s, rest = [r for r in place if r["policy"] == "split_cold"], [r for r in place if not full(r)]
    assert all(map(full, cold_s)) and len({r["day"] for r in cold_s}) == 3             # three days
    put("sat.decode", span(col_s(cold_s, "decode_tok_s")), "extra_service.csv")
    put("main.decode", span(col_s([r for r in service if r["part"] == "main"], "decode_tok_s")), "extra_service.csv")
    put("service.pause", span(col_s(rest, "service_tok_s")), "extra_service.csv"), put("service.pause.busy", span(col_s(rest, "busy_pct"), 0), "extra_service.csv")
    assert (len(rest), len(place) - len(rest), V["sat.n5.stopping_rule"][0], V["sat.n5.direct_900"][0]) == (8, 7, "3", "5")      # written as words in the text
    put("service.full", span(col_s([r for r in place if full(r)], "service_tok_s")), "extra_service.csv")
    rule_late = {r["run"]: float(r["real_gpu"]) for r in table("placement_check.csv") if r["policy"] == "split_stopping_rule" and r["measure"] == "late_pct"}
    worst_two = sorted(rule_late, key=rule_late.get)[-2:]
    assert {r["run"] for r in place if full(r) and r["policy"] == "split_stopping_rule"} == set(worst_two)     # stated in the text
    for k in ("stopping_rule", "cold"):
        put(f"edge_load.{k}", num(pl.TARGET * float(next(x for x in runs if x.part == "placement").meta["rates"][k])), "meta.json")
    assert float(V["edge_load.stopping_rule"][0]) < float(V["rate.true"][0]) < float(V["demand"][0]) < float(V["edge_load.cold"][0])
    services, drawn = {r["service"]: r for r in table("cloud_trace_services.csv")}, table("cloud_trace_placement.csv")
    for name, k in (("GPT-3.5", "gpt35"), ("GPT-4", "gpt4")):
        q = services[name]
        put(f"trace.{k}.median", num(float(q["median_s"]), 0), "cloud_trace_services.csv")
        put(f"trace.{k}.p95", num(float(q["p95_s"]), 0), "cloud_trace_services.csv")
        put(f"trace.{k}.fail", num(100 * int(q["without_answer"]) / int(q["requests"])), "cloud_trace_services.csv")
        late = {p: [float(r["late_pct"]) for r in drawn if r["service"] == name and r["policy"] == p] for p in ("split_cold", "split_stopping_rule", "deadline_moving_average")}
        assert min(late["split_cold"]) > max(late["split_stopping_rule"]) and min(late["split_stopping_rule"]) > max(late["deadline_moving_average"])   # the text says that the order stays
        for p, xs in late.items():
            both(f"trace.{k}.{p}", xs, "cloud_trace_placement.csv")
    put("trace.strict", num(max(float(r["late_pct_if_5s_is_late"]) - float(r["late_pct"]) for r in drawn)), "cloud_trace_placement.csv")
    put("trace.n", f"{sum(int(r['selected']) for r in services.values()):,}", "cloud_trace_services.csv")
    per_request = (53 * 0.50 + 128 * 1.50) / 1e6                                       # list price of GPT-3.5 Turbo in US dollars, 53 prompt tokens
    for p in ("split_stopping_rule", "deadline_moving_average"):
        share = np.mean([int(r["cloud_requests"]) / int(r["requests"]) for r in drawn if r["policy"] == p])
        put(f"trace.cost.{p}", num(1000 * share * per_request, 3), "cloud_trace_placement.csv")
    model = [r for r in table("thermal_model_check.csv")]
    assert len(model) == 45
    for name, rounds in (("", "12345"), (".first", "12"), (".new", "345")):
        for k, m in (("rate", "edge_decode_tok_s"), ("late", "late_pct")):
            put(f"model.{k}{name}", num(max(abs(float(r["difference"])) for r in model if r["measure"] == m and r["run"][-1] in rounds)), "thermal_model_check.csv")
    assert float(V["model.rate.first"][0]) > 5 and float(V["model.late.new"][0]) > 10             # the text says that the check failed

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
