#!/usr/bin/env python3
"""
Score the model responses with the authors' evaluation scripts, and compare
them with Husom et al. (Table 8) and with our published results.

    python finalize.py                       score new_results/repeat_5/
    python finalize.py --repeat 1            score a trial run
    python finalize.py --responses FOLDER    score response files saved elsewhere

Nothing is scored unless all eight files have exactly the expected number of
responses. The new table is saved in new_results/; the published results/ folder
is never changed. Ollama is not needed for scoring.
"""
import argparse
import csv
import sys
from pathlib import Path

from common import (DATASETS, EVAL_MODULES, MODELS, NEW, PROMPTS, PUBLISHED,
                    count_responses, evaluate, preflight, response_file)

# Accuracy reported in Table 8 (p. 17). None means that the authors did not
# report a result: their script does not run the 1.5B model at q8_0 or fp16.
PAPER = {
    ("qwen2.5:0.5b-instruct-q4_K_M", "commonsenseqa"): 0.32,
    ("qwen2.5:0.5b-instruct-q4_K_M", "truthfulqa"): 0.26,
    ("qwen2.5:1.5b-instruct-q4_K_M", "commonsenseqa"): 0.62,
    ("qwen2.5:1.5b-instruct-q4_K_M", "truthfulqa"): 0.24,
}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repeat", type=int, default=5, help="value used with run_repro.py (default 5)")
    ap.add_argument("--responses", type=Path, help="folder with the eight .jsonl response files")
    a = ap.parse_args()
    preflight(EVAL_MODULES)
    folder = (a.responses or NEW / f"repeat_{a.repeat}").resolve()
    expected = PROMPTS * a.repeat

    cells = [(ds, m, response_file(folder, ds, m)) for ds in DATASETS for m in MODELS]
    counts = [(p, count_responses(p, m)) for _, m, p in cells]
    bad = [f"{p.name}: " + ("missing" if not p.exists() else "damaged or from another model" if n < 0
                            else f"{n} responses instead of {expected}")
           for p, n in counts if n != expected]
    if bad:
        sys.exit(f"Not scored. Problems in {folder}:\n  " + "\n  ".join(bad))

    with open(PUBLISHED / "comparison_table.csv", newline="", encoding="utf8") as f:
        published = {(r["model"], r["dataset"]): float(r["accuracy_ours"]) for r in csv.DictReader(f)}

    rows = []
    print(f"{'model':<32}{'dataset':<15}{'new':>7}{'published':>11}{'Husom':>7}")
    for ds, model, path in cells:
        acc = evaluate(path, ds)
        if acc is None:
            sys.exit("Scoring failed, so no table was saved.")
        paper = PAPER.get((model, ds))
        rows.append({
            "model": model, "dataset": ds, "generations": expected,
            "accuracy_ours": round(acc, 3),
            "accuracy_paper": "" if paper is None else paper,
            "difference": "" if paper is None else round(acc - paper, 3),
            "status": "new data point (not in Table 8)" if paper is None else "reproduction",
        })
        print(f"{model:<32}{ds:<15}{acc:>7.3f}{published[(model, ds)]:>11.3f}{'-' if paper is None else paper:>7}",
              flush=True)

    NEW.mkdir(exist_ok=True)
    out = NEW / f"comparison_table_repeat_{a.repeat}.csv"
    with open(out, "w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    same = sum(abs(r["accuracy_ours"] - published[(r["model"], r["dataset"])]) < 0.0005 for r in rows)
    print(f"\nSaved {out}\n{same} of {len(rows)} scores are identical to the published ones.")
    if same < len(rows):
        print("New responses can give slightly different scores. Look into any large differences (see README.md).")


if __name__ == "__main__":
    main()
