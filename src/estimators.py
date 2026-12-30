"""Sustained-rate estimators for the revised study.

The three 15-minute RTX 3050 runs in experiments/raw/ were used to choose these
methods and settings. They are development data only. All settings below are fixed
before the new runs, which are used only for testing (see campaign/ANALYSIS_PLAN.md).

Every estimator takes [(end_time_s, tokens_per_s)] and returns a dict with
  rate     estimated sustained rate
  cost_s   measurement time used
  flag     "" or why the result needs care ("tau_low", "tau_high", "a_bound", "no_plateau")
"""
import math

COLD_S = 60.0            # short benchmark window
WINDOW_S = 60.0          # averaging window for direct measurement
FIT_S = 300.0            # main fitting window
TAU_GRID = [20.0 * k for k in range(1, 31)]     # 20-600 s
PLATEAU_TOL = 0.02       # stop when the last 60 s is < 2% below the 60 s that ended two minutes earlier
PLATEAU_GAP_S = 120.0    # with exponential decay and tau = 350 s, a 2% drop over 120 s leaves about 5%
PLATEAU_HITS = 2         # ... at this many checks in a row
PLATEAU_STEP_S = 30.0
PLATEAU_MIN_S = WINDOW_S + PLATEAU_GAP_S
PLATEAU_MAX_S = 900.0


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else float("nan")


def window(series, lo, hi):
    return [y for t, y in series if lo < t <= hi]


def cold(series, w=COLD_S):
    return {"rate": mean(window(series, 0, w)), "cost_s": w, "flag": ""}


def direct(series, limit=FIT_S):
    """Mean of the last 60 s of a measurement of length `limit`."""
    return {"rate": mean(window(series, max(0.0, limit - WINDOW_S), limit)), "cost_s": limit, "flag": ""}


def _ols(xs, ys):
    n, sx, sy = len(xs), sum(xs), sum(ys)
    sxx, sxy = sum(x * x for x in xs), sum(x * y for x, y in zip(xs, ys))
    den = n * sxx - sx * sx
    if abs(den) < 1e-12:
        return None
    b = (n * sxy - sx * sy) / den
    return (sy - b * sx) / n, b


def exponential(series, limit=FIT_S, bounded=True):
    """Fit y = a + b exp(-t/tau) by least squares over a tau grid; the estimate is a.

    bounded=True adds the physical limits b >= 0 (the rate does not rise) and
    0 <= a <= the mean of the last 60 s (the rate does not recover under load)."""
    pts = [(t, y) for t, y in series if 0 < t <= limit]
    if len(pts) < 5:
        return {"rate": float("nan"), "cost_s": limit, "flag": "too_few"}
    t0, ys = pts[0][0], [y for _, y in pts]
    top = direct(series, limit)["rate"]
    best = None
    for tau in TAU_GRID:
        xs = [math.exp(-(t - t0) / tau) for t, _ in pts]
        fit = _ols(xs, ys)
        if fit is None:
            continue
        a, b, at_bound = fit[0], fit[1], False
        if bounded:
            if b < 0:                                   # flat or rising: no decay to extrapolate
                a, b, at_bound = min(mean(ys), top), 0.0, True
            elif not 0 <= a <= top:
                a, at_bound = min(max(a, 0.0), top), True
                b = max(0.0, sum(x * (y - a) for x, y in zip(xs, ys)) / sum(x * x for x in xs))
        sse = sum((y - a - b * x) ** 2 for x, y in zip(xs, ys))
        if best is None or sse < best[0]:
            best = (sse, a, tau, at_bound)
    _, a, tau, at_bound = best
    flag = "a_bound" if at_bound else "tau_low" if tau == TAU_GRID[0] else "tau_high" if tau == TAU_GRID[-1] else ""
    return {"rate": a, "cost_s": limit, "flag": flag, "tau": tau}


def plateau(series, tol=PLATEAU_TOL):
    """Measure until the rate stops falling, then report the last 60 s."""
    end, hits, limit = max(t for t, _ in series), 0, PLATEAU_MIN_S
    while limit <= min(PLATEAU_MAX_S, end):
        now = mean(window(series, limit - WINDOW_S, limit))
        before = mean(window(series, limit - WINDOW_S - PLATEAU_GAP_S, limit - PLATEAU_GAP_S))
        hits = hits + 1 if (before - now) / before < tol else 0
        if hits >= PLATEAU_HITS:
            return {"rate": now, "cost_s": limit, "flag": ""}
        limit += PLATEAU_STEP_S
    limit = min(PLATEAU_MAX_S, end)
    return {"rate": mean(window(series, limit - WINDOW_S, limit)), "cost_s": limit, "flag": "no_plateau"}
