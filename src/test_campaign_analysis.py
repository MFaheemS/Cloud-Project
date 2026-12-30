#!/usr/bin/env python3
"""
Test of campaign_analysis.py on ARTIFICIAL data with known answers. Nothing here is a measurement:
the files are created in a temporary folder and deleted. Run:  python src/test_campaign_analysis.py
"""
import csv
import gzip
import json
import math
import random
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent / "campaign_analysis.py"
TEL = ("t", "phase", "temp_c", "power_w", "sm_mhz", "mem_mhz", "throttle", "fan_pct", "cpu_pct", "on_ac")
REQ = ("client", "i", "start_s", "end_s", "prompt_tokens", "prompt_s", "tokens", "decode_s", "tok_s", "done_reason")
rng = random.Random(1)


def make(base, device, part, run_id, tag, work="base", rep=1, cold=100.0, floor=60.0, tau=200.0, noise=0.01,
         load_s=1200, clients=1, battery=True, clock=lambda t: 1000, throttle=0, valid=True, **extra):
    """One run whose decode rate is floor + (cold - floor) exp(-t / tau), times a run-level factor."""
    folder = base / device / part / run_id
    folder.mkdir(parents=True)
    level = 1 + rng.gauss(0, noise)
    reqs = []
    for c in range(clients):
        t, i = 0.0, 0
        while t < load_s:
            rate = level * (floor + (cold - floor) * math.exp(-t / tau)) / clients * (1 + rng.gauss(0, 0.01))
            d = 128 / rate
            reqs.append((c, i, round(t, 4), round(t + d, 4), 54, 0.01, 128, round(d, 5), round(rate, 3), "length"))
            t, i = t + d, i + 1
    with open(folder / "requests.csv", "w", newline="", encoding="utf8") as f:
        csv.writer(f).writerows([REQ] + sorted(reqs, key=lambda x: x[3]))
    with gzip.open(folder / "telemetry.csv.gz", "wt", newline="", encoding="utf8") as f:
        w = csv.writer(f)
        w.writerow(TEL)
        w.writerows((t, "idle", 50, 6, 210, 405, 1, "", 1.0, 1) for t in range(10))
        w.writerows((10 + t, "load", round(85 - 35 * math.exp(-t / 25), 3), 40, clock(t), 6000, throttle, "", 5.0, 1) for t in range(load_s + 1))
    meta = {"model_tag": tag, "model_digest": tag, "workload": work, "workload_settings": {"clients": clients}, "load_s": load_s,
            "gate": {"start_c": 50}, "started": "2000-01-01T00:00:00", "load_start_t": 10.0, "rep": rep, "valid": valid,
            "machine": {"gpu": device, "vram_mib": 8192, "driver": "1", "vbios": "1", "default_power_limit_w": 60,
                        "max_sm_mhz": 2000, "battery": battery, "ollama": "0.24.0"}, **extra}
    (folder / "meta.json").write_text(json.dumps(meta), encoding="utf8")


def analyse(base, out, *more):
    p = subprocess.run([sys.executable, str(SCRIPT), "--data", str(base), "--out", str(out), *more], capture_output=True, text=True)
    if p.returncode:
        sys.exit(f"analysis failed:\n{p.stdout}\n{p.stderr}")
    return p.stdout


def table(out, name):
    with open(out / name, newline="", encoding="utf8") as f:
        return list(csv.DictReader(f))


def one(rows, **want):
    found = [x for x in rows if all(x[k] == v for k, v in want.items())]
    assert len(found) == 1, f"{len(found)} rows for {want}"
    return found[0]


def near(value, target, tol, what):
    assert abs(float(value) - target) <= tol, f"{what}: got {value}, expected {target} +/- {tol}"
    print(f"ok  {what}: {value} (truth {target:g})")


def main():
    tmp = Path(tempfile.mkdtemp())
    try:
        base, out = tmp / "data", tmp / "out"
        for rep in (1, 2, 3):
            for dev in ("lap-a", "lap-b"):
                make(base, dev, "main", f"q4_r{rep}", "q15b_q4", rep=rep, cold=120, floor=60)
                make(base, dev, "main", f"q8_r{rep}", "q15b_q8", rep=rep, cold=100, floor=60)
            make(base, "lap-b", "main", f"l4_r{rep}", "l1b_q4", rep=rep, cold=80, floor=40)
            make(base, "lap-b", "main", f"l8_r{rep}", "l1b_q8", rep=rep, cold=70, floor=40)
        for rep in (1, 2):
            make(base, "desk", "main", f"q4_r{rep}", "q15b_q4", rep=rep, cold=200, floor=200, battery=False)
            make(base, "lap-a", "workload", f"par4_r{rep}", "q15b_q4", "par4", rep, cold=200, floor=120, clients=4)
            for tag, k in (("q15b_q4", 0.06), ("q15b_q8", 0.05)):
                for mhz in (800, 1000, 1200, 1600):
                    make(base, "lap-a", "clocks", f"{tag}_{mhz}_r{rep}", tag, rep=rep, cold=k * mhz, floor=k * mhz, noise=0,
                         load_s=40, clock=lambda t, m=mhz: m, throttle=0x20 if mhz == 1600 else 0, locked_mhz=mhz)
        make(base, "lap-a", "long", "long_r1", "q15b_q8", cold=100, floor=60, tau=700, load_s=2400, noise=0)
        make(base, "lap-a", "rejected", "q8_r9_x", "q15b_q8", valid=False, reason="the charger was disconnected during the run")
        make(base, "smoke_lap-a", "main", "smoke", "q05b_q4", load_s=60)
        print(analyse(base, out))

        loss = table(out, "q1_loss.csv")
        # The cold mean over 60 s is below the value at t = 0: mean of exp(-t/200) over 0-60 s is about 0.86
        cold = 60 + 60 * 200 / 60 * (1 - math.exp(-0.3))
        near(one(loss, device="lap-a", model="q15b_q4", workload="base")["loss_pct_mean"], 100 * (1 - 60.3 / cold), 1.5, "loss, 1.5B 4-bit")
        near(one(loss, device="desk", model="q15b_q4")["loss_pct_mean"], 0, 1, "no loss on the desktop")
        assert one(loss, device="desk", model="q15b_q4")["ci95_low"] == "", "the desktop must have no interval"
        near(one(loss, workload="par4")["ref_mean"], 120.4, 4, "total rate of four clients")

        eq = table(out, "q2_equivalence.csv")
        row = one(eq, reference="ref", test="all laptop pairs (main test)")
        assert (row["pairs"], row["df"]) == ("9", "6"), row
        near(row["q4_vs_q8_pct"], 0, 1.5, "equal sustained rates")
        assert row["equivalent_within_5pct"] == "yes", row
        assert len([x for x in eq if x["reference"] == "ref"]) == 4, "main test and three cells expected"

        s = table(out, "q3_summary.csv")
        # exp(-300/200) is left at 300 s, so a direct 300-s window is too high; the exponential model is exact here
        assert float(one(s, part="main", reference="ref", estimator="exp_300_bounded")["error_pct_mean"]) < 5
        assert float(one(s, part="main", reference="ref", estimator="cold_60")["error_pct_mean"]) > 30
        assert float(one(s, part="main", reference="ref", estimator="direct_300")["error_pct_mean"]) > 8
        assert one(s, part="main", reference="ref", estimator="stopping_rule")["runs"] == "20"      # 3 x 6 laptop runs + 2 desktop runs
        assert one(s, part="workload", reference="ref", estimator="stopping_rule")["runs"] == "2"
        assert max(float(x["measuring_s_max"]) for x in s if x["measuring_s_max"]) <= 900
        assert len(table(out, "q3_estimates.csv")) == (20 + 2) * 5
        base_row = one(table(out, "q3_sensitivity.csv"), estimator="stopping_rule", setting="tolerance 2%, gap 120 s")
        assert base_row["error_pct_mean"] == one(s, part="main", reference="ref", estimator="stopping_rule")["error_pct_mean"], \
            "the frozen settings must give the same error in both tables"
        print("ok  estimator tables")

        # 0.06 tok/s per MHz at 1000 MHz = 60 (true); 0.05 gives 50 instead of 60 (must fail). 1600 MHz is left out.
        pred = table(out, "q5_prediction.csv")
        good, bad = one(pred, device="lap-a", model="q15b_q4"), one(pred, device="lap-a", model="q15b_q8")
        near(good["predicted_tok_s"], 60, 1, "fixed-clock prediction")
        assert (good["within_5pct"], bad["within_5pct"], good["highest_fixed_mhz"]) == ("yes", "no", "1200.0"), (good, bad)
        lr = table(out, "long_run.csv")[0]
        a, b = 60 + 40 * math.exp(-1080 / 700), 60 + 40 * math.exp(-2280 / 700)
        near(lr["change_pct"], 100 * (b / a - 1), 1, "40-minute run")
        assert [x["reason"] for x in table(out, "rejected.csv")] == ["the charger was disconnected during the run"]
        tc = one(table(out, "time_constants.csv"), device="lap-a", run="q4_r1")
        near(tc["tau_temperature_s"], 25, 5, "temperature time constant")
        near(tc["tau_rate_s"], 200, 25, "rate time constant")
        assert not any(x["device"].startswith("smoke") for x in table(out, "runs.csv"))

        # A true difference of 10% must not be called equivalent, and one unfinished device must not stop the analysis
        base2, out2 = tmp / "data2", tmp / "out2"
        for rep in (1, 2, 3):
            make(base2, "lap-a", "main", f"q4_r{rep}", "q15b_q4", rep=rep, cold=120, floor=66)
            make(base2, "lap-a", "main", f"q8_r{rep}", "q15b_q8", rep=rep, cold=100, floor=60)
        make(base2, "lap-b", "main", "q4_r1", "q15b_q4", rep=1)
        analyse(base2, out2)
        row = one(table(out2, "q2_equivalence.csv"), reference="ref", test="lap-a q15b")
        assert row["equivalent_within_5pct"] == "not shown", row
        print(f"ok  a 10% difference is not called equivalent (estimate {row['q4_vs_q8_pct']}%)")

        # A file sent back by another machine: unpacked once, repeated without harm, refused if a run differs
        other = tmp / "other"
        make(other, "lap-c", "main", "q4_r1", "q15b_q4")
        z = shutil.make_archive(str(tmp / "data_lap-c"), "zip", other, "lap-c")
        for _ in range(2):
            assert "added data_lap-c.zip: 1 runs" in analyse(base2, out2, "--add", z)
        assert any(x["device"] == "lap-c" for x in table(out2, "runs.csv"))
        kept = base2 / "lap-c" / "main" / "q4_r1" / "requests.csv"
        text = kept.read_text().replace("length", "changed", 1)
        kept.write_text(text)
        p = subprocess.run([sys.executable, str(SCRIPT), "--data", str(base2), "--out", str(out2), "--add", z], capture_output=True, text=True)
        assert p.returncode and "Nothing was unpacked" in p.stderr and kept.read_text() == text, p.stderr
        print("ok  results from another machine are added, and never replace different data")
        print("\nALL TESTS PASSED (artificial data only)")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
