#!/usr/bin/env python3
"""Tests of src/thermal_model.py on artificial cases with known answers. No measured data is read.

    python src/test_thermal_model.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import placement as pl  # noqa: E402
import thermal_model as tm  # noqa: E402

CURVE = (np.array([10.0, 60.0]), np.array([128 / 20, 128 / 120]), np.array([20.0, 120.0]))


def model(on_c=1e6, slope=1.0, r=(0.3, 0.4, 0.5), tau=(2.0, 60.0, 400.0)):
    return tm.Model([*r, *tau, on_c, slope], 60.0, 10.0, np.full(100, 10.0), CURVE)


def test_steady_state():
    temp, power = tm.continuous(model(), 50.0, 5000, 5000)
    assert abs(temp[-1] - (50 + 1.2 * 50)) < 0.01 and power[-1] == 60          # start temperature + total R * extra power
    m = model(on_c=80, slope=5.0)                                              # P = 60 - 5 (T - 80) and T = 50 + 1.2 (P - 10)
    temp, power = tm.continuous(m, 50.0, 8000, 8000)
    p = (60 - 5 * (50 - 12 - 80)) / 7
    assert abs(power[-1] - p) < 0.01 and abs(temp[-1] - (50 + 1.2 * (p - 10))) < 0.01


def test_cooling():
    temp, _ = tm.continuous(model(), 50.0, 20000, 5000)
    assert abs(temp[-1] - 50) < 0.01


def test_queue_matches_replay():
    """Without throttling every request takes the same time, so the simulation must give the same result as the replay."""
    s = 128 / 120
    for seed in range(3):
        for demand in (60.0, 96.0, 115.0):
            times = pl.arrivals(demand, seed)
            for new in (lambda: pl.Always(True), lambda d=demand: pl.Split(70.0, d), lambda: pl.MovingAverage(5.0)):
                served, rates = tm.simulate(model(), 50.0, times, new(), drain_s=400, dt=0.05)
                ref = pl.replay(times, [(0.0, s)], new())
                assert all(abs(y - 120) < 1e-6 for _, y in rates)
                a, b = pl.score(served), pl.score(ref)
                assert abs(a["late_pct"] - b["late_pct"]) < 2 and abs(a["cloud_pct"] - b["cloud_pct"]) < 2, (demand, a, b)


def test_throttled_service():
    """Back-to-back requests in the closed loop must settle at the same rate as continuous load."""
    m = model(on_c=80, slope=5.0)
    _, power = tm.continuous(m, 50.0, 1200, 1200, dt=tm.DT)
    served, rates = tm.simulate(m, 50.0, [0.0] * 2000, pl.Always(True))
    assert abs(rates[-1][1] - m.service(power[-1])[1]) < 1.0
    assert sum(x[2] == float("inf") for x in served) > 0                       # the queue is not finished


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("ok", name)
    print("\nALL TESTS PASSED (artificial data only)")
