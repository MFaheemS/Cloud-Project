#!/usr/bin/env python3
"""
Generate the model responses for the accuracy reproduction of Husom et al.
(ACM TIOT 2025), using the authors' own inference.py.

    python run_repro.py            200 prompts x 5 repeats for each model and dataset
    python run_repro.py --repeat 1 a shorter trial run (kept in its own folder)

Responses are saved in new_results/repeat_N/. Finished files are kept, so an
interrupted run can be restarted. An unfinished file is renamed and that test
starts again, because the authors' script always adds to an existing file.
Run finalize.py afterwards to calculate the scores.
"""
import argparse
import subprocess
import sys
import time

from common import (DATA, DATASETS, ENV, EVAL_MODULES, MODELS, NEW, PROMPTS, PY, RUN_MODULES,
                    check_models, count_responses, preflight, response_file)

# The published Windows run had no per-prompt timeout (see README.md). On Linux
# and macOS a long limit avoids dropping slow responses.
TIMEOUT_S = "1200"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repeat", type=int, default=5, help="times each prompt is run (published results: 5)")
    repeat = ap.parse_args().repeat
    if repeat < 1:
        ap.error("--repeat must be at least 1")
    preflight(RUN_MODULES + EVAL_MODULES)
    check_models()

    expected = PROMPTS * repeat
    folder = NEW / f"repeat_{repeat}"
    folder.mkdir(parents=True, exist_ok=True)
    failed = []
    for dataset, (infile, dtype, _) in DATASETS.items():
        for model in MODELS:
            out = response_file(folder, dataset, model)
            n = count_responses(out, model)
            if n == expected:
                print(f"[done] {model} / {dataset}", flush=True)
                continue
            if out.exists():
                old = out.with_name(f"{out.name}.unfinished-{time.strftime('%Y%m%d-%H%M%S')}")
                out.rename(old)
                print(f"[restart] {model} / {dataset}: incomplete or invalid file renamed to {old.name}", flush=True)
            print(f"[run] {model} / {dataset} ({expected} responses)", flush=True)
            start = time.time()
            r = subprocess.run(
                [PY, "src/inference.py", "--input", infile, "--output", str(out), "--instruction",
                 "--dataset_type", dtype, "--model", model, "--repeat", str(repeat), "--timeout", TIMEOUT_S],
                cwd=DATA, capture_output=True, text=True, encoding="utf8", errors="replace", env=ENV)
            n = count_responses(out, model)
            if r.returncode != 0 or n != expected:
                print(f"[FAIL] {model} / {dataset}: {n} of {expected} responses. {(r.stderr or '')[-400:]}", flush=True)
                failed.append(f"{model} / {dataset}")
            else:
                print(f"[ok] {expected} responses in {(time.time() - start) / 60:.1f} min", flush=True)
    if failed:
        sys.exit("\nNot finished: " + "; ".join(failed) + "\nRun the same command again to retry.")
    option = "" if repeat == 5 else f" --repeat {repeat}"
    print(f"\nAll responses are saved. Next: python finalize.py{option}")


if __name__ == "__main__":
    main()
