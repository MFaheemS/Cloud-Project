#!/usr/bin/env python3
"""Tests extra_analysis.py on artificial data with known answers.    python src/test_extra_analysis.py"""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import campaign_analysis as ca  # noqa: E402
import extra_analysis as ex  # noqa: E402


def near(got, want, tol, what):
    assert abs(got - want) <= tol, f"{what}: {got} instead of {want}"
    print(f"ok  {what}: {got:.4g} (truth {want:.4g})")


f = np.array([800, 1000, 1300, 1600])
c, m, share, r2 = ex.clock_model(f, 1 / (8 / f + 0.003))
near(c, 8, 1e-6, "clock part"), near(m, 0.003, 1e-9, "fixed part"), near(share, 0.003 / 0.008, 1e-6, "share of the fixed part"), near(r2, 1, 1e-9, "R2")

x = SimpleNamespace(req=[{"end_s": 2.0, "tokens": 100.0}, {"end_s": 6.0, "tokens": 100.0}])
assert ex.delivered(x) == [(2.0, 50.0), (6.0, 25.0)]
print("ok  delivered rate counts all elapsed time")

x = SimpleNamespace(clock=np.array([2000.0, 1000.0]), rate=lambda w: 100.0, tel=lambda v, w: v[0] if w[0] == 0 else v[1])
near(ex.scaled(x, x.clock, 300), 50, 1e-9, "a clock that halves halves the estimate")

x = SimpleNamespace(req=[{"start_s": 0.0, "end_s": 4.0}, {"start_s": 6.0, "end_s": 12.0}])
near(ex.busy(x, (2, 10)), 6 / 8, 1e-9, "busy share of a window")

d, low, high = ex.paired([3, 4, 5], [1, 1, 1])
near(d, 3, 1e-9, "paired difference"), near(high - d, 4.3027 / 3 ** 0.5, 1e-4, "half width of its t interval"), near(d - low, high - d, 1e-9, "symmetric interval")

assert list(ex.started_together([0, 0.1, 0.2, 5], 0.25)) == [2, 2, 2, 0]
print("ok  requests that started together")

mean, worst, share = ex.summary([("a", 2), ("a", -4), ("b", 9)])
near(mean, 6, 1e-9, "mean over configurations"), near(worst, 9, 1e-9, "worst run"), near(share, 200 / 3, 1e-9, "share within 5%")
assert ca.RELIABLE_ERR == 5
print("\nALL TESTS PASSED (artificial data only)")
