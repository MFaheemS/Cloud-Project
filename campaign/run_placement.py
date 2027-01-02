#!/usr/bin/env python3
"""
Real closed-loop placement runs on the GPU. They check the replay in src/placement.py.

    python run_placement.py            3 policies, 2 repeats (6 runs of about 28 minutes)
    python run_placement.py --reps 5   5 repeats (15 runs); finished runs are kept
    python run_placement.py --smoke    1-minute test with made-up rates
    python run_placement.py --hours 2 --room none

Needs the finished main runs of this machine, because the policies use their rates.
Requests arrive at random; the policy sends each one to the GPU or to the cloud. The GPU work
is real. The cloud is emulated: its requests are only counted, with the assumed time CLOUD_S.
Stopping and starting again is safe: finished runs are kept.
"""
import argparse
import csv
import json
import queue
import random
import re
import shutil
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
import placement as p  # noqa: E402
import run_campaign as rc  # noqa: E402

TAG = "q15b_q4"                  # the model that loses most speed in the development data
POLICIES = ("split_cold", "split_stopping_rule", "deadline_moving_average")
DRAIN_S = p.DEADLINE_S + 1       # after this, every unfinished request is certainly late


def measured_rates(base):
    """Mean estimates from the finished main runs of this machine and model."""
    found = []
    for meta in sorted((base / "main").glob(f"{TAG}_base_r*/meta.json")):
        if rc.finished(meta.parent):
            with open(meta.parent / "requests.csv", newline="", encoding="utf8") as f:
                s = [(float(q["end_s"]), float(q["tokens"]) / (float(q["end_s"]) - float(q["start_s"]))) for q in csv.DictReader(f)]
            found.append({**p.estimates(s), "true": p.true_rate(s)})
    if len(found) < 2:
        sys.exit(f"Finish the main runs first: {len(found)} of at least 2 runs of {TAG} found.")
    return {k: p.est.mean(x[k] for x in found) for k in found[0]}


def closed_loop(policy, times, load_s):
    """Send every request when it arrives. Returns telemetry, GPU rows, decisions, errors and the start of the load."""
    tel, rows, errors, waiting, lock = rc.Telemetry(), [], [], queue.Queue(), threading.Lock()
    served, ahead = [None] * len(times), [0]          # served: (arrival, on_edge, latency or None)
    tel.start()
    time.sleep(rc.IDLE_S)
    tel.phase, t0 = "load", tel.now()
    now = lambda: tel.now() - t0  # noqa: E731

    def edge():
        while True:
            i = waiting.get()
            if i is None or errors:
                return
            a = now()
            try:
                q = rc.post("/api/generate", {"model": rc.MODELS[TAG], "prompt": rc.prompt(i, False), "stream": False, "keep_alive": -1,
                                              "options": {"num_predict": p.TOKENS, "temperature": 0, "seed": 0, "num_ctx": rc.NUM_CTX}})
            except Exception as e:                    # any failure makes the run invalid
                errors.append(f"request failed: {e}")
                return
            b = now()
            n, d = q.get("eval_count", 0), q.get("eval_duration", 0) / 1e9
            with lock:
                rows.append((0, i, round(a, 4), round(b, 4), q.get("prompt_eval_count", 0), round(q.get("prompt_eval_duration", 0) / 1e9, 5),
                             n, round(d, 5), round(n / d, 3) if d else 0, q.get("done_reason", "")))
                served[i] = (times[i], True, b - times[i])
                ahead[0] -= 1
                policy.finished(b, n / (b - a))

    worker = threading.Thread(target=edge, daemon=True)
    worker.start()
    for i, t in enumerate(times):
        while now() < t and not errors:
            time.sleep(min(0.05, max(0.0, t - now())))
        if errors:
            break
        with lock:
            if policy.decide(now(), ahead[0]):
                served[i] = (t, True, None)
                ahead[0] += 1
                waiting.put(i)
            else:
                served[i] = (t, False, p.CLOUD_S)
    while now() < load_s + DRAIN_S and not errors:
        time.sleep(0.2)
    tel.phase = "recover"
    with lock:
        done, result = list(rows), list(served)
    try:
        while True:                                   # drop what is still waiting; it is late already
            waiting.get_nowait()
    except queue.Empty:
        waiting.put(None)
    worker.join(60)
    tel.stopped.set()
    tel.join()
    return tel, done, result, errors, t0


def one_run(folder, name, rates, seed, limit_c, load_s, stable_s=rc.GATE_STABLE_S):
    if not rc.on_ac():
        raise rc.Rejected("the laptop is not plugged in")
    rc.SERVER.start(1)
    residency = rc.load_model(TAG)
    g = rc.gate(limit_c, stable_s)
    demand = p.DEMAND * rates["cold"]
    times = p.arrivals(demand, seed, load_s)
    meta = {"model_tag": TAG, "model": rc.MODELS[TAG], "model_digest": rc.digests().get(rc.MODELS[TAG]), "workload": "placement",
            "workload_settings": {"clients": 1}, "policy": name, "rates": rates, "demand_tok_s": demand, "seed": seed,
            "deadline_s": p.DEADLINE_S, "cloud_s": p.CLOUD_S, "target": p.TARGET, "load_s": load_s, "gate": g, "residency": residency,
            "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "machine": rc.machine()}
    print(f"    cold start at {g['start_c']} C, {len(times)} requests", flush=True)
    tel, rows, served, errors, t0 = closed_loop(p.policies(rates, demand)[name](), times, load_s)
    meta["load_start_t"] = round(t0, 3)
    target = folder
    try:
        rc.check(tel, rows, errors, load_s)
        meta["valid"] = True
    except rc.Rejected as e:
        meta.update(valid=False, reason=str(e))
        target = folder.parents[1] / "rejected" / f"{folder.name}_{time.strftime('%m%d_%H%M%S')}"
    tmp = target.with_name(target.name + ".part")
    shutil.rmtree(tmp, ignore_errors=True)
    rc.save(tmp, tel, rows, meta)
    with open(tmp / "arrivals.csv", "w", newline="", encoding="utf8") as f:
        w = csv.writer(f)
        w.writerow(("arrival_s", "on_edge", "latency_s"))
        w.writerows((round(s[0], 4), int(s[1]), "" if s[2] is None else round(s[2], 4)) for s in served if s)
    tmp.rename(target)
    if not meta["valid"]:
        raise rc.Rejected(meta["reason"])
    done = [(a, e, float("inf") if x is None else x) for a, e, x in served]
    s = p.score(done)
    print(f"    saved: {s['late_pct']:.1f}% late, {s['cloud_pct']:.1f}% to the cloud", flush=True)
    return done


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--hours", type=float, default=1e6)
    ap.add_argument("--room", help="room temperature in C; 'none' if not measured")
    ap.add_argument("--start-limit", type=int, help="highest GPU temperature in C at the start; default: idle temperature of this machine + 3")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    gpu = rc.optional(rc.nv.nvmlDeviceGetName, rc.GPU).lower().replace("nvidia", "").replace("geforce", "")
    name = re.sub(r"[^a-z0-9]+", "-", gpu).strip("-")
    base = HERE / "data" / ("smoke_" * a.smoke + name)
    rc.keep_awake()
    deadline = time.time() + a.hours * 3600
    try:
        if a.smoke:
            rates = {"cold": 110.0, "fit": 65.0, "stopping_rule": 65.0, "true": 65.0}
            rc.SERVER.start(1)
            rc.pull([TAG])
            shutil.rmtree(base / "placement", ignore_errors=True)
            for policy in ("split_stopping_rule", "deadline_moving_average"):
                one_run(base / "placement" / policy, policy, rates, 0, None, 30, 5)
            print("SMOKE TEST PASSED")
            return
        rates = measured_rates(base)
        limit = json.loads((base / "idle_reference.json").read_text())["idle_c"] + rc.GATE_MARGIN_C
        limit = a.start_limit or limit
        rc.SERVER.start(1)
        if rc.SERVER.version != rc.OLLAMA_VERSION:
            sys.exit(f"Ollama {rc.OLLAMA_VERSION} is needed, but this computer has {rc.SERVER.version}.")
        rc.ask_room(base, "at the start", a.room)
        rng, plan = random.Random(f"{rc.SEED}-placement"), []
        for rep in range(1, a.reps + 1):              # every policy once per block, in random order, with the same arrivals
            order = list(POLICIES)
            rng.shuffle(order)
            plan += [(f"{q}_r{rep}", q, rep) for q in order]
        for attempt in (1, 2):                        # the second pass repeats rejected runs
            for k, (run_id, policy, rep) in enumerate(plan, 1):
                folder = base / "placement" / run_id
                if rc.finished(folder):
                    continue
                if time.time() + rc.LOAD_S + 600 > deadline:
                    print("Time limit reached. Run again to continue.")
                    return
                print(f"[{k}/{len(plan)}] {run_id}  {time.strftime('%H:%M')}", flush=True)
                try:
                    one_run(folder, policy, rates, rep, limit, rc.LOAD_S)
                except (rc.Rejected, RuntimeError, OSError) as e:
                    print(f"    not used: {e}", flush=True)
                    rc.SERVER.stop()
        print(f"{sum(rc.finished(base / 'placement' / i) for i, *_ in plan)} of {len(plan)} runs finished.")
    except KeyboardInterrupt:
        print("\nStopped. Finished runs are saved; run again to continue.")
    finally:
        rc.SERVER.stop()


if __name__ == "__main__":
    main()
