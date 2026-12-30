#!/usr/bin/env python3
"""
Paired comparison of quantization levels on the same prompts (McNemar's exact test).

    python paired_accuracy.py --responses FOLDER   score the saved responses with the authors' code,
                                                   then test (needs data/, see README.md)
    python paired_accuracy.py                      repeat the test from the published per-prompt scores

Each prompt gives one outcome: correct if at least three of its five repeats are correct.
Outputs in results/: accuracy_per_prompt.csv and accuracy_paired.csv
"""
import argparse
import contextlib
import csv
import importlib.util
import io
import json
import sys
from math import comb
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
MODELS = {"q05b_q4": "qwen2.5_0.5b-instruct-q4_K_M", "q15b_q4": "qwen2.5_1.5b-instruct-q4_K_M",
          "q15b_q8": "qwen2.5_1.5b-instruct-q8_0", "q15b_fp16": "qwen2.5_1.5b-instruct-fp16"}
SCRIPTS = {"commonsenseqa": "evaluate_commonsenseQA.py", "truthfulqa": "evaluate_TruthfulQA.py"}
PAIRS = [("q15b_q4", "q15b_q8"), ("q15b_q4", "q15b_fp16"), ("q15b_q8", "q15b_fp16")]
REPEATS = 5


def authors_scores(script, path):
    """1 or 0 for every response, from the authors' own evaluation functions."""
    spec = importlib.util.spec_from_file_location(script.stem, script)
    m = importlib.util.module_from_spec(spec)
    with contextlib.redirect_stdout(io.StringIO()):
        spec.loader.exec_module(m)
        if hasattr(m, "postprocess_responses"):
            df = m.extract_fields_from_jsonl(str(path), ["indata.answerKey", "indata.question.choices",
                                                         "output.model", "output.response"])
            df = m.postprocess_responses(df, "output.response")
        else:
            df = m.extract_fields_from_jsonl(str(path))
        df = m.evaluate_accuracy(df)[1]
    return [int(v) for v in df["evaluation"]]


def question_key(row):
    q = row["indata"]
    return q["id"] if "id" in q else q["question"]


def score(folder, data):
    table = []
    for dataset, script in SCRIPTS.items():
        order = None
        for tag, name in MODELS.items():
            path = folder / f"{dataset}_{name}.jsonl"
            with open(path, encoding="utf8") as f:
                keys = [question_key(json.loads(line)) for line in f]
            ok = authors_scores(data / "src" / script, path)
            assert len(ok) == len(keys), path
            by = {}
            for k, v in zip(keys, ok):
                by.setdefault(k, []).append(v)
            order = order or list(by)
            assert list(by) == order and all(len(v) == REPEATS for v in by.values()), f"prompts differ in {path.name}"
            table += [{"dataset": dataset, "prompt": i, "model": tag, "correct_of_5": sum(by[k])}
                      for i, k in enumerate(order, 1)]
    with open(OUT / "accuracy_per_prompt.csv", "w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, list(table[0]))
        w.writeheader()
        w.writerows(table)


def mcnemar(b, c):
    """Exact two-sided test on the prompts where only one of the two models is correct."""
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, k) for k in range(min(b, c) + 1)) / 2**n)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--responses", type=Path)
    ap.add_argument("--data", type=Path, default=ROOT / "data", help="clone of the authors' repository")
    a = ap.parse_args()
    if a.responses:
        score(a.responses, a.data)
    with open(OUT / "accuracy_per_prompt.csv", encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    got = {}
    for r in rows:
        got.setdefault((r["dataset"], r["model"]), {})[r["prompt"]] = int(r["correct_of_5"])
    for (d, m), v in got.items():
        mixed = sum(0 < x < REPEATS for x in v.values())
        print(f"{d:14s} {m:10s} accuracy {sum(v.values()) / REPEATS / len(v):.3f}   prompts whose repeats disagree: {mixed}")
    out = []
    for d in SCRIPTS:
        for x, y in PAIRS:
            vx, vy = got[d, x], got[d, y]
            gx, gy = ({p: s[p] > REPEATS / 2 for p in s} for s in (vx, vy))
            b, c = sum(gx[p] and not gy[p] for p in gx), sum(gy[p] and not gx[p] for p in gx)
            n = len(gx)
            diff = (c - b) / n
            half = 1.96 * ((b + c) / n - diff**2) ** 0.5 / n**0.5
            out.append({"dataset": d, "model_1": x, "model_2": y, "prompts": n, "only_1_correct": b, "only_2_correct": c,
                        "difference_2_minus_1": round(diff, 3), "ci95_low": round(diff - half, 3),
                        "ci95_high": round(diff + half, 3), "mcnemar_exact_p": float(f"{mcnemar(b, c):.3g}")})
    with open(OUT / "accuracy_paired.csv", "w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, list(out[0]))
        w.writeheader()
        w.writerows(out)
    for r in out:
        print(" | ".join(str(v) for v in r.values()))


if __name__ == "__main__":
    sys.exit(main())
