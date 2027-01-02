#!/usr/bin/env python3
"""Tests of src/cloud_trace.py on artificial cases with known answers.

    python src/test_cloud_trace.py
"""
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cloud_trace as ct  # noqa: E402


def test_read():
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "t.csv"
        p.write_text("Timestamp,Session ID,Elapsed time,Model,Request tokens,Response tokens,Total tokens,Log Type\n"
                     "1,,2.5,ChatGPT,10,128,138,API log\n1,,9,ChatGPT,10,142,152,API log\n1,,1,ChatGPT,10,0,10,API log\n"
                     "1,,,ChatGPT,10,128,138,API log\n1,,7,GPT-4,10,115,125,API log\n", encoding="utf8")
        d = ct.read_trace(p)
    assert d["GPT-3.5"][0].tolist() == [2.5] and d["GPT-3.5"][1:] == (4, 1) and d["GPT-4"][0].tolist() == [7.0]


def test_late():
    lat = [1.0] * 60 + [9.0] * 10 + [float("inf")] * 10 + [None] * 20      # 20 late on the edge, 20 in the cloud
    rng = np.random.default_rng(0)
    assert ct.late_shares((lat, 5.0), np.full(1001, 3.0), 0.0, rng, 5)[0].tolist() == [20.0] * 5
    assert ct.late_shares((lat, 5.0), np.full(1001, 6.0), 0.0, rng, 5)[0].tolist() == [40.0] * 5
    assert ct.late_shares((lat, 5.0), np.full(1001, 3.0), 1.0, rng, 5)[0].tolist() == [40.0] * 5
    assert ct.late_shares((lat, 5.0), np.full(1001, 5.0), 0.0, rng, 5)[0].tolist() == [20.0] * 5
    assert ct.late_shares((lat, 5.0), np.full(1001, 5.0), 0.0, rng, 5)[2].tolist() == [40.0] * 5
    late, *_ = ct.late_shares((lat, 5.0), np.linspace(0, 10, 1001), 0.0, rng, 4000)     # half of the cloud requests are late
    assert abs(late.mean() - 30) < 0.3


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("ok", name)
    print("\nALL TESTS PASSED (artificial data only)")
