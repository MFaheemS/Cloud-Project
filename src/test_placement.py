#!/usr/bin/env python3
"""
Test of placement.py against queueing theory and simple cases. ARTIFICIAL data only.
Run:  python src/test_placement.py
"""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import placement as p  # noqa: E402


class FakeRun:
    """A measured run whose delivered rate falls from `cold` to `floor` tokens/s."""
    part, device, tag = "main", "artificial", "q15b_q4"

    def __init__(self, i, cold=110.0, floor=62.0, tau=200.0):
        self.id, self.req, t = f"r{i}", [], 0.0
        while t < p.LOAD_S:
            d = p.TOKENS / (floor + (cold - floor) * math.exp(-t / tau))
            self.req.append({"start_s": t, "end_s": t + d, "tokens": p.TOKENS})
            t += d


def check(ok, text):
    assert ok, text
    print("ok ", text)


def main():
    # Poisson arrivals, constant service time S: mean waiting time is rho S / (2 (1 - rho))
    s, rho = 1.0, 0.6
    n = 200000
    times = p.arrivals(rho * p.TOKENS / s, 1, n / rho)
    served = p.replay(times, [(0.0, s)], p.Always(True))
    wait = p.est.mean(x[2] - s for x in served)
    theory = rho * s / (2 * (1 - rho))
    check(abs(wait / theory - 1) < 0.03, f"mean wait {wait:.3f} s, queueing theory {theory:.3f} s ({len(times)} requests)")

    times = p.arrivals(100, 2)
    check(times == p.arrivals(100, 2) and times != p.arrivals(100, 3), "the same seed gives the same arrivals")
    split = p.score(p.replay(times, [(0.0, 1.0)], p.Split(50, 100)))
    check(abs(split["cloud_pct"] - (100 - 100 * p.TARGET * 0.5)) < 0.3, f"fixed split sends {split['cloud_pct']:.1f}% to the cloud (55 expected)")
    right = p.score(p.replay(times, [(0.0, 1.0)], p.Deadline(p.TOKENS / 1.0, 5.0)))
    check(right["late_pct"] == 0 and right["longest_s"] <= 5, "with the true constant rate, no accepted request is late")
    ma = p.MovingAverage(5.0)
    for t in range(200):
        ma.finished(t, 100.0 if t < 100 else 50.0)
    ma.decide(200, 0)
    check(ma.rate == 50.0, "the moving average forgets values older than 60 s")
    check(p.score(p.replay(times, [(0.0, 1.0)], p.Always(False)))["late_pct"] == 0, "all cloud: never late at 3 s and a 5 s limit")

    out = {k[2]: v for k, v in p.evaluate([FakeRun(i) for i in range(3)], seeds=range(3)).items()}
    late = {k: p.est.mean(s["late_pct"] for s in v.values()) for k, v in out.items()}
    cloud = {k: p.est.mean(s["cloud_pct"] for s in v.values()) for k, v in out.items()}
    for k in out:
        print(f"     {k:26} late {late[k]:5.1f}%  cloud {cloud[k]:5.1f}%")
    check(late["all_edge"] > 50, "overload: all edge is mostly late")
    check(late["split_cold"] > late["split_stopping_rule"] + 20, "a split based on the cold rate is late far more often")
    check(late["deadline_cold"] > late["deadline_true"], "the deadline rule with the cold rate is late more often than with the true rate")
    print("\nALL TESTS PASSED (artificial data only)")


if __name__ == "__main__":
    main()
