#!/usr/bin/env python3
"""
Edge-cloud placement with different estimates of the edge rate.

    python src/placement.py                  replay all main runs in campaign/data/
    python src/placement.py --data D --out O

The policies below are used twice: here, with the measured runs replayed, and in
campaign/run_placement.py on the real GPU, which checks whether the replay is right.

Replay: requests of 128 tokens arrive at random (Poisson). The edge serves one request at a
time, first come first served, and a request that starts at time t takes as long as the request
measured at time t of that run. The run is measured under continuous load, so the replay is
only correct while the edge is busy most of the time; the real runs test this. The cloud is
an assumption, not a measurement: every request takes CLOUD_S. Estimates always come from
another run of the same configuration, never from the run that is replayed.

Output in results/campaign/: placement.csv, placement_sensitivity.csv, and placement_check.csv
(replay against the real closed-loop runs, with the same policy, rates and arrivals)
"""
import argparse
import csv
import math
import random
import sys
from bisect import bisect_right
from collections import defaultdict, deque
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import estimators as est  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TOKENS = 128
LOAD_S = 1200
DEADLINE_S = 5.0        # a request is late if it takes longer than this
CLOUD_S = 3.0           # assumed time of a cloud request, network included
DEMAND = 0.8            # offered load as a share of the cold delivered rate of the edge
TARGET = 0.9            # the fixed split aims at this share of the estimated edge rate
AVERAGE_S = 60.0        # window of the moving average
SEEDS = range(10)


# ------------------------------------------------------------------ policies
class Always:
    def __init__(self, edge):
        self.edge = edge

    def decide(self, now, ahead):
        return self.edge

    def finished(self, now, rate):
        pass


class Split(Always):
    """Send a fixed share of the requests to the edge. The share is chosen once, from the estimate."""

    def __init__(self, rate, demand):
        self.share, self.credit = min(1.0, max(0.0, TARGET * rate / demand)), 0.0

    def decide(self, now, ahead):
        self.credit += self.share
        if self.credit >= 1 - 1e-9:
            self.credit -= 1
            return True
        return False


class Deadline(Always):
    """Use the edge if the request would finish in time at the estimated rate.
    `ahead` is the number of requests waiting or running on the edge."""

    def __init__(self, rate, deadline):
        self.rate, self.deadline = rate, deadline

    def decide(self, now, ahead):
        return self.rate > 0 and (ahead + 1) * TOKENS / self.rate <= self.deadline


class MovingAverage(Deadline):
    """The same rule without a benchmark: the rate is the mean of the last 60 s of finished requests."""

    def __init__(self, deadline):
        super().__init__(math.inf, deadline)
        self.recent = deque()

    def finished(self, now, rate):
        self.recent.append((now, rate))

    def decide(self, now, ahead):
        while len(self.recent) > 1 and self.recent[0][0] < now - AVERAGE_S:
            self.recent.popleft()
        if self.recent:
            self.rate = est.mean(y for _, y in self.recent)
        return super().decide(now, ahead)


ESTIMATES = {"cold": est.cold, "fit": est.exponential, "stopping_rule": est.plateau}


def policies(rates, demand, deadline=DEADLINE_S):
    """rates: estimated delivered rate for each entry of ESTIMATES, and 'true' for the 20-minute rate."""
    out = {"all_edge": lambda: Always(True), "all_cloud": lambda: Always(False)}
    for name, rate in rates.items():
        out[f"split_{name}"] = lambda rate=rate: Split(rate, demand)
        out[f"deadline_{name}"] = lambda rate=rate: Deadline(rate, deadline)
    out["deadline_moving_average"] = lambda: MovingAverage(deadline)
    return out


# ------------------------------------------------------------------ replay
def arrivals(demand, seed, load_s=LOAD_S):
    """Poisson arrival times. The same seed gives every policy the same requests."""
    rng, t, out = random.Random(seed), 0.0, []
    while True:
        t += rng.expovariate(demand / TOKENS)
        if t >= load_s:
            return out
        out.append(t)


def replay(times, trace, policy, cloud_s=CLOUD_S):
    """trace: [(start_s, duration_s)] of a measured run. Returns [(arrival, on_edge, latency_s)]."""
    starts = [a for a, _ in trace]
    free, running, out = 0.0, deque(), []       # running: (finish time, service time)
    for t in times:
        while running and running[0][0] <= t:
            end, s = running.popleft()
            policy.finished(end, TOKENS / s)
        if policy.decide(t, len(running)):
            begin = max(t, free)
            s = trace[max(0, bisect_right(starts, begin) - 1)][1]
            free = begin + s
            running.append((free, s))
            out.append((t, True, free - t))
        else:
            out.append((t, False, cloud_s))
    return out


def score(served, deadline=DEADLINE_S):
    n = len(served)
    late = sorted(x[2] for x in served)
    return {"late_pct": 100 * sum(x > deadline for x in late) / n, "cloud_pct": 100 * sum(not e for _, e, _ in served) / n,
            "p95_s": late[min(n - 1, math.ceil(0.95 * n) - 1)], "longest_s": late[-1]}


# ------------------------------------------------------------------ measured runs
def delivered(run):
    """Delivered rate of each request, prompt processing and waiting for the server included."""
    return [(q["end_s"], q["tokens"] / (q["end_s"] - q["start_s"])) for q in run.req]


def true_rate(series):
    return est.mean(est.window(series, 960, 1200))


def estimates(series):
    return {k: f(series)["rate"] for k, f in ESTIMATES.items()}


def evaluate(runs, demand=DEMAND, deadline=DEADLINE_S, cloud_s=CLOUD_S, seeds=SEEDS):
    """{(device, model, policy): {run id: mean score}}: every run is replayed with the
    estimates of the other runs of its configuration, and with the same arrivals for all policies."""
    configs, out = defaultdict(list), defaultdict(dict)
    for x in runs:
        if x.part == "main":
            configs[x.device, x.tag].append(x)
    for (dev, tag), rs in configs.items():
        series = {x: delivered(x) for x in rs}
        for x in rs:
            others = [y for y in rs if y is not x]
            trace = [(q["start_s"], q["end_s"] - q["start_s"]) for q in x.req]
            got = defaultdict(list)
            for y in others:
                load = demand * est.cold(series[y])["rate"]
                rates = {**estimates(series[y]), "true": true_rate(series[x])}
                for seed in seeds:
                    times = arrivals(load, seed)
                    for name, new in policies(rates, load, deadline).items():
                        got[name].append(score(replay(times, trace, new(), cloud_s), deadline))
            for name, scores in got.items():
                out[dev, tag, name][x.id] = {k: est.mean(s[k] for s in scores) for k in scores[0]}
    return out


def check_replay(data, runs):
    """Late and cloud shares of each real closed-loop run, and what the replay predicts for it."""
    rows = []
    for x in runs:
        if x.part != "placement":
            continue
        with open(Path(data) / x.device / "placement" / x.id / "arrivals.csv", newline="", encoding="utf8") as f:
            real = score([(float(q["arrival_s"]), q["on_edge"] == "1", float(q["latency_s"] or math.inf)) for q in csv.DictReader(f)],
                         x.meta["deadline_s"])
        times = arrivals(x.meta["demand_tok_s"], x.meta["seed"], x.meta["load_s"])
        traces = [[(q["start_s"], q["end_s"] - q["start_s"]) for q in y.req] for y in runs
                  if y.part == "main" and (y.device, y.tag) == (x.device, x.tag)]
        new = policies(x.meta["rates"], x.meta["demand_tok_s"], x.meta["deadline_s"])[x.meta["policy"]]
        said = [score(replay(times, t, new(), x.meta["cloud_s"]), x.meta["deadline_s"]) for t in traces]
        for k in ("late_pct", "cloud_pct"):
            v = [s[k] for s in said]
            rows.append((x.device, x.id, x.meta["policy"], k, round(real[k], 2), round(est.mean(v), 2), round(min(v), 2), round(max(v), 2),
                         round(est.mean(v) - real[k], 2)))
    return rows


def other_cloud_times(data, runs):
    """Late share of each real run for cloud times other than the assumed one. No GPU is needed: none of the policies in
    the real runs uses the cloud time to choose, so another cloud time changes only the latency of the cloud requests."""
    rows = []
    for x in runs:
        if x.part != "placement":
            continue
        assert x.meta["policy"].startswith("split_") or x.meta["policy"] == "deadline_moving_average"
        with open(Path(data) / x.device / "placement" / x.id / "arrivals.csv", newline="", encoding="utf8") as f:
            q = list(csv.DictReader(f))
        edge_late = sum(i["on_edge"] == "1" and float(i["latency_s"] or math.inf) > x.meta["deadline_s"] for i in q)
        cloud = sum(i["on_edge"] == "0" for i in q)
        rows.append((x.device, x.id, x.meta["policy"], len(q), round(100 * cloud / len(q), 2), round(100 * edge_late / len(q), 2),
                     round(100 * (edge_late + cloud) / len(q), 2)))
    return rows


def main():
    from campaign_analysis import load, sd, write, r     # needs numpy and scipy; the GPU script does not
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=ROOT / "campaign" / "data")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "campaign")
    a = ap.parse_args()
    runs, _ = load(a.data)
    base = evaluate(runs)
    if not base:
        sys.exit("At least two main runs of one configuration are needed.")
    a.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for (dev, tag, name), v in base.items():
        cells = [[s[k] for s in v.values()] for k in ("late_pct", "cloud_pct", "p95_s", "longest_s")]
        rows.append((dev, tag, name, len(v), *(r(f(c)) for c in cells[:3] for f in (est.mean, sd)), r(max(cells[3]))))
    write(a.out, "placement.csv", ("device", "model", "policy", "runs", "late_pct", "late_sd", "cloud_pct", "cloud_sd",
                                   "p95_s", "p95_sd", "longest_s"), rows)
    print(f"{'device':22} {'model':8} {'policy':26} late %  cloud %  p95 s")
    for dev, tag, name, _, late, _, cloud, _, p95, *_ in rows:
        print(f"{dev:22} {tag:8} {name:26} {late:6.1f}  {cloud:7.1f}  {p95:5.1f}")

    rows = []
    for key, values in (("demand", (0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.2)), ("deadline", (4.0, 5.0, 7.5, 10.0)), ("cloud_s", (2.0, 3.0, 4.0))):
        for value in values:
            for (dev, tag, name), v in evaluate(runs, **{key: value}, seeds=range(3)).items():
                rows.append((key, value, dev, tag, name, *(r(est.mean(s[k] for s in v.values())) for k in ("late_pct", "cloud_pct", "p95_s"))))
    write(a.out, "placement_sensitivity.csv", ("setting", "value", "device", "model", "policy", "late_pct", "cloud_pct", "p95_s"), rows)
    rows = check_replay(a.data, runs)
    write(a.out, "placement_check.csv", ("device", "run", "policy", "measure", "real_gpu", "replay_mean", "replay_min", "replay_max",
                                         "difference_points"), rows)
    for _, run, _, k, real, said, *_ in rows:
        print(f"replay check {run:28} {k:9} real {real:5.1f}  replay {said:5.1f}")
    rows = other_cloud_times(a.data, runs)
    write(a.out, "placement_cloud_time.csv", ("device", "run", "policy", "requests", "cloud_pct", "late_pct_cloud_within_deadline",
                                              "late_pct_all_cloud_late"), rows)
    for _, run, _, _, cloud, best, worst in rows:
        print(f"cloud time {run:30} late {best:5.1f} if the cloud meets the deadline, {worst:5.1f} if every cloud request is late")
    print(f"\nFiles written to {a.out}")


if __name__ == "__main__":
    main()
