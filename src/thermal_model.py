#!/usr/bin/env python3
"""
Thermal model of the RTX 3050 laptop, meant for loads that were not measured. Uses existing runs only.

    python src/thermal_model.py --calibrate    fit the model to the three continuous runs and show the fit
    python src/thermal_model.py                calibrate, and check against the real placement runs

RESULT: THE CHECK FAILED, so the paper does not use this model. Late and cloud requests agree within the limit in all six runs, but the
decode rate on the edge differs by more than 5% in two of them. The model was not adjusted afterwards.

Model. The GPU temperature is the start temperature plus three first-order stages that are heated by the GPU power. Below the
throttling range the GPU uses its full power. Above it, the power falls linearly with the temperature. The time and the decode
rate of a request follow from the power, as measured in the continuous runs. Between requests, the power falls as in the cooling phase.
The rules for the check are in campaign/ANALYSIS_PLAN.md (2027-01-02) and were written before the comparison.

Output in results/campaign/: thermal_model.csv (fit to the continuous runs) and thermal_model_check.csv
"""
import argparse
import csv
import gzip
import json
import math
import sys
from collections import deque
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

sys.path.insert(0, str(Path(__file__).resolve().parent))
import estimators as est  # noqa: E402
import placement as pl  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DEVICE, TAG = "rtx-3050-laptop-gpu", "q15b_q4"
DT = 0.25                                   # time step of the simulation, s
LIMIT_POINTS, LIMIT_RATE = 10.0, 5.0        # limits of the check, fixed in the plan


def read(folder):
    """One continuous run: 1-s means of power and temperature during load and recovery, and its requests."""
    m = json.loads((folder / "meta.json").read_text(encoding="utf8"))
    with gzip.open(folder / "telemetry.csv.gz", "rt", newline="", encoding="utf8") as f:
        v = np.array([(float(x["t"]) - m["load_start_t"], float(x["temp_c"]), float(x["power_w"])) for x in csv.DictReader(f)])
    with open(folder / "requests.csv", newline="", encoding="utf8") as f:
        q = [(float(x["start_s"]), float(x["end_s"]), float(x["tok_s"])) for x in csv.DictReader(f)]
    sec = np.floor(v[:, 0]).astype(int)
    n = int(sec.max())
    temp, power = (np.array([v[sec == k, j].mean() for k in range(n)]) for j in (1, 2))
    return {"start_c": float(v[v[:, 0] < 0, 1].mean()), "idle_w": float(v[v[:, 0] < 0, 2].mean()), "temp": temp, "power": power,
            "load_s": int(m["load_s"]), "raw": v, "req": q}


class Model:
    """r, tau: the three thermal stages. full_w: power without throttling. on_c, slope: power limit = full_w - slope * (T - on_c)."""

    def __init__(self, theta, full_w, idle_w, cooling_w, curve):
        self.r, self.tau = np.array(theta[:3]), np.array(theta[3:6])
        self.on_c, self.slope = theta[6], theta[7]
        self.full_w, self.idle_w, self.cooling_w, self.curve = full_w, idle_w, cooling_w, curve

    def limit(self, temp):
        return min(self.full_w, max(self.idle_w, self.full_w - self.slope * (temp - self.on_c)))

    def waiting(self, seconds):
        """Power when the last request ended this many seconds ago."""
        return float(self.cooling_w[min(int(seconds), len(self.cooling_w) - 1)])

    def service(self, power):
        """Service time (s) and decode rate (tokens/s) of a 128-token request at this power."""
        w, s, y = self.curve
        return float(np.interp(power, w, s)), float(np.interp(power, w, y))


def continuous(model, start_c, seconds, load_s, dt=1.0):
    """Temperature and power under continuous load that ends at load_s."""
    x, keep = np.zeros(3), np.exp(-dt / model.tau)
    temp, power = np.empty(int(seconds / dt)), np.empty(int(seconds / dt))
    for k in range(len(temp)):
        t = k * dt
        p = model.limit(start_c + x.sum()) if t < load_s else model.waiting(t - load_s)
        x = x * keep + model.r * (p - model.idle_w) * (1 - keep)
        temp[k], power[k] = start_c + x.sum(), p
    return temp, power


def calibrate(runs):
    """Everything comes from the continuous runs: power curves directly, thermal stages and throttling range by least squares."""
    full_w = float(np.mean([r["power"][20:60].mean() for r in runs]))
    idle_w = float(np.mean([r["idle_w"] for r in runs]))
    # the last request ends up to two seconds after the load, so the cooling phase starts where the power falls
    tails = []
    for r in runs:
        end = max(q[1] for q in r["req"])
        v = r["raw"]
        tails.append([v[(v[:, 0] > end + k) & (v[:, 0] <= end + k + 1), 2].mean() for k in range(100)])
    cooling_w = np.mean(tails, axis=0)
    pts = np.array([(r["raw"][(r["raw"][:, 0] > a) & (r["raw"][:, 0] <= b), 2].mean(), b - a, y) for r in runs for a, b, y in r["req"]])
    edges = np.quantile(pts[:, 0], np.linspace(0, 1, 13))
    bins = [pts[(pts[:, 0] >= a) & (pts[:, 0] <= b)].mean(axis=0) for a, b in zip(edges, edges[1:])]
    curve = tuple(np.array(c) for c in zip(*sorted(map(tuple, bins))))
    make = lambda th: Model(th, full_w, idle_w, cooling_w, curve)  # noqa: E731

    def residual(log_theta):
        m, out = make(np.exp(log_theta)), []
        for r in runs:
            n = min(len(r["temp"]), r["load_s"] + 100)
            temp, power = continuous(m, r["start_c"], n, r["load_s"])
            out += [(temp - r["temp"][:n]), (power - r["power"][:n])[:r["load_s"]]]
        return np.concatenate(out)

    start = np.log([0.3, 0.4, 0.5, 5, 60, 500, 86, 8])
    fit = least_squares(residual, start, loss="soft_l1", f_scale=1.0)
    return make(np.exp(fit.x))


# ------------------------------------------------------------------ closed loop
def simulate(model, start_c, times, policy, cloud_s=pl.CLOUD_S, load_s=pl.LOAD_S, drain_s=pl.DEADLINE_S + 1, dt=DT):
    """One edge GPU, first come first served. Returns [(arrival, on_edge, latency)] and [(end, decode rate)] of the edge requests.
    Requests that are not finished drain_s after the load get an infinite latency, as in the real runs."""
    x, keep = np.zeros(3), np.exp(-dt / model.tau)
    gain = model.r * (1 - keep)
    queue, served, rates = deque(), [None] * len(times), []
    job = None                                          # [index, start, share of the work done, sum of rate * work]
    last_end, nxt, ahead = -1e9, 0, 0
    for k in range(int(round((load_s + drain_s) / dt))):
        now, stop = k * dt, (k + 1) * dt
        limit = model.limit(start_c + x.sum())          # the power limit is updated once per step, arrivals and ends are exact
        s, y = model.service(limit)
        energy = 0.0
        while now < stop - 1e-9:
            while nxt < len(times) and times[nxt] <= now + 1e-9:
                if policy.decide(times[nxt], ahead):
                    queue.append(nxt)
                    ahead += 1
                    served[nxt] = (times[nxt], True, math.inf)
                else:
                    served[nxt] = (times[nxt], False, cloud_s)
                nxt += 1
            if job is None and queue:
                job = [queue.popleft(), now, 0.0, 0.0]
            end = min(stop, times[nxt]) if nxt < len(times) else stop
            if job:
                end = min(end, now + (1 - job[2]) * s)
                job[2] += (end - now) / s
                job[3] += (end - now) / s / y
                energy += limit * (end - now)
                if job[2] >= 1 - 1e-9:
                    i = job[0]
                    served[i] = (times[i], True, end - times[i])
                    rates.append((end, 1 / job[3]))
                    policy.finished(end, pl.TOKENS / (end - job[1]))
                    ahead, job, last_end = ahead - 1, None, end
            else:
                energy += (model.waiting(now - last_end) if last_end > 0 else model.idle_w) * (end - now)
            now = end
        x = x * keep + gain * (energy / dt - model.idle_w)
    return served, rates


def check(model, data):
    rows = []
    for folder in sorted((data / DEVICE / "placement").iterdir()):
        m = json.loads((folder / "meta.json").read_text(encoding="utf8"))
        with open(folder / "arrivals.csv", newline="", encoding="utf8") as f:
            real = [(float(q["arrival_s"]), q["on_edge"] == "1", float(q["latency_s"] or math.inf)) for q in csv.DictReader(f)]
        with open(folder / "requests.csv", newline="", encoding="utf8") as f:
            real_rate = est.mean([float(q["tok_s"]) for q in csv.DictReader(f) if 960 < float(q["end_s"]) <= 1200])
        times = pl.arrivals(m["demand_tok_s"], m["seed"], m["load_s"])
        served, rates = simulate(model, m["gate"]["start_c"], times, pl.policies(m["rates"], m["demand_tok_s"])[m["policy"]]())
        a, b = pl.score(real), pl.score(served)
        sim_rate = est.mean([y for t, y in rates if 960 < t <= 1200])
        for k, x, y, limit, diff in (("late_pct", a["late_pct"], b["late_pct"], LIMIT_POINTS, b["late_pct"] - a["late_pct"]),
                                     ("cloud_pct", a["cloud_pct"], b["cloud_pct"], LIMIT_POINTS, b["cloud_pct"] - a["cloud_pct"]),
                                     ("edge_decode_tok_s", real_rate, sim_rate, LIMIT_RATE, 100 * (sim_rate / real_rate - 1))):
            rows.append((folder.name, m["policy"], k, round(x, 2), round(y, 2), round(diff, 2), limit, abs(diff) <= limit))
    return rows


def write(path, head, rows):
    with open(path, "w", newline="", encoding="utf8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(head), w.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=ROOT / "campaign" / "data")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "campaign")
    ap.add_argument("--calibrate", action="store_true")
    a = ap.parse_args()
    runs = [read(a.data / DEVICE / "main" / f"{TAG}_base_r{k}") for k in (1, 2, 3)]
    model = calibrate(runs)
    print("R (C/W)", model.r.round(3), "tau (s)", model.tau.round(1), "throttling from", round(model.on_c, 1), "C,", round(model.slope, 2), "W per C")
    print("full", round(model.full_w, 1), "W, idle", round(model.idle_w, 1), "W; service time and decode rate by power:")
    print(np.array(model.curve).round(2))
    fit = []
    for i, r in enumerate(runs, 1):
        n = r["load_s"] + 100
        temp, power = continuous(model, r["start_c"], n, r["load_s"])
        rate = np.array([model.service(p)[1] for p in power])
        for lo, hi in ((0, 60), (60, 300), (300, 960), (960, 1200)):
            y = est.mean([q[2] for q in r["req"] if lo < q[1] <= hi])
            fit.append((i, lo, hi, *(round(float(z), 2) for z in (r["temp"][lo:hi].mean(), temp[lo:hi].mean(), r["power"][lo:hi].mean(), power[lo:hi].mean(), y, rate[lo:hi].mean()))))
            print("run", *fit[-1])
    if a.calibrate:
        return
    a.out.mkdir(parents=True, exist_ok=True)
    write(a.out / "thermal_model.csv", ("run", "from_s", "to_s", "temp_c", "temp_c_model", "power_w", "power_w_model", "tok_s", "tok_s_model"), fit)
    rows = check(model, a.data)
    write(a.out / "thermal_model_check.csv", ("run", "policy", "measure", "real_gpu", "model", "difference", "limit", "within_limit"), rows)
    for x in rows:
        print(*x)
    print("CHECK PASSED" if all(x[-1] for x in rows) else "CHECK FAILED: the model is not used")


if __name__ == "__main__":
    main()
