#!/usr/bin/env python3
"""
Sustained-load measurement campaign. The same script runs on every test machine.

    python run_campaign.py                 main runs (repeated cold starts)
    python run_campaign.py --part workload other workloads (long prompt and output, 4 clients, 50% duty)
    python run_campaign.py --part long     one 40-minute run
    python run_campaign.py --part clocks   fixed-clock runs (needs an administrator window)
    python run_campaign.py --hours 9       do not start a run that would end after 9 hours
    python run_campaign.py --smoke         3-minute test of the whole chain
    python run_campaign.py --list          show the schedule and what is finished

Stopping and starting again is safe: finished runs are kept and skipped. A run that
fails a check is moved to rejected/ with the reason, and measured again.
Results: data/<device>/ and data_<device>.zip
"""
import argparse
import csv
import gzip
import json
import os
import platform
import random
import re
import shutil
import statistics
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

import psutil
import pynvml as nv

HERE = Path(__file__).resolve().parent
MODELS_DIR = Path(os.environ.get("G12_MODELS_DIR", HERE / "models"))
PORT = 11500                     # own server, separate from any installed Ollama app
URL = f"http://127.0.0.1:{PORT}"
OLLAMA_VERSION = "0.24.0"

LOAD_S = 1200                    # 20 minutes of load
LONG_LOAD_S = 2400               # one 40-minute run, to see what happens after 20 minutes
RECOVER_S = 120                  # recorded cool-down
IDLE_S = 10                      # recorded idle before the load
SAMPLE_S = 0.1                   # telemetry period
NUM_CTX = 2048
GATE_STABLE_S = 60               # start only when the GPU has been this long ...
GATE_RANGE_C = 1                 # ... within this range ...
GATE_MARGIN_C = 3                # ... and within this margin of the session's idle temperature
GATE_MAX_S = 2700
SEED = 20261230

MODELS = {
    "q05b_q4": "qwen2.5:0.5b-instruct-q4_K_M",
    "q15b_q4": "qwen2.5:1.5b-instruct-q4_K_M",
    "q15b_q8": "qwen2.5:1.5b-instruct-q8_0",
    "l1b_q4": "llama3.2:1b-instruct-q4_K_M",
    "l1b_q8": "llama3.2:1b-instruct-q8_0",
    "l3b_q4": "llama3.2:3b-instruct-q4_K_M",
    "l3b_q8": "llama3.2:3b-instruct-q8_0",
    "q7b_q4": "qwen2.5:7b-instruct-q4_K_M",
}
WORKLOADS = {
    "base": dict(tokens=128, long_prompt=False, clients=1, duty=1.0),
    "long": dict(tokens=512, long_prompt=True, clients=1, duty=1.0),
    "par4": dict(tokens=128, long_prompt=False, clients=4, duty=1.0),
    "duty50": dict(tokens=128, long_prompt=False, clients=1, duty=0.5),
}
CLOCK_FRACTIONS = (0.8, 0.6, 0.5, 0.4)
CLOCK_LOAD_S = 40
CLOCK_MAX_START_C = 65           # cool enough to stay clear of thermal slowdown

TOPICS = [
    "how a distributed database keeps its replicas consistent", "how a compiler optimises a loop",
    "how the TCP protocol controls congestion", "how a search engine ranks web pages",
    "how an operating system schedules processes", "how a wind turbine produces electricity",
    "how vaccines train the immune system", "how a suspension bridge carries its load",
    "how a refrigerator moves heat", "how the central bank influences inflation",
    "how coral reefs form and why they decline", "how a jet engine produces thrust",
    "how public key encryption protects messages", "how rivers shape a landscape",
    "how a camera lens forms an image", "how memory caches speed up a processor",
    "how plants turn sunlight into sugar", "how a container ship is loaded and balanced",
    "how earthquakes are measured and located", "how a recommendation system learns preferences",
]
FILLER = ("Background note {n}: the system described here has several parts that depend on each other, and each part "
          "has limits on speed, cost, reliability and energy use that change with load, age and temperature. ")


def prompt(i, long_prompt):
    """20 prompts in a fixed order, the same on every machine. Consecutive prompts differ from
    the first words, so the server cannot reuse the previous prompt's work."""
    topic = TOPICS[i % len(TOPICS)]
    text = f"Topic {i % len(TOPICS) + 1}. Explain in detail {topic}. Give a long, complete answer with examples."
    if long_prompt:
        text = f"Topic {i % len(TOPICS) + 1}. " + "".join(FILLER.format(n=k + 1) for k in range(24)) + text
    return text


# ------------------------------------------------------------------ GPU
nv.nvmlInit()
GPU = nv.nvmlDeviceGetHandleByIndex(0)


def optional(fn, *a):
    try:
        v = fn(*a)
        return v.decode() if isinstance(v, bytes) else v
    except nv.NVMLError:
        return None


def temp():
    return nv.nvmlDeviceGetTemperature(GPU, nv.NVML_TEMPERATURE_GPU)


def sample():
    return (temp(), round((optional(nv.nvmlDeviceGetPowerUsage, GPU) or 0) / 1000, 2),
            optional(nv.nvmlDeviceGetClockInfo, GPU, nv.NVML_CLOCK_SM),
            optional(nv.nvmlDeviceGetClockInfo, GPU, nv.NVML_CLOCK_MEM),
            optional(nv.nvmlDeviceGetCurrentClocksThrottleReasons, GPU),
            optional(nv.nvmlDeviceGetFanSpeed, GPU))


TEL_HEADER = ("t", "phase", "temp_c", "power_w", "sm_mhz", "mem_mhz", "throttle", "fan_pct", "cpu_pct", "on_ac")
REQ_HEADER = ("client", "i", "start_s", "end_s", "prompt_tokens", "prompt_s", "tokens", "decode_s", "tok_s", "done_reason")


def on_ac():
    b = psutil.sensors_battery()
    return 1 if b is None or b.power_plugged else 0


class Telemetry(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.rows, self.phase, self.stopped, self.t0 = [], "idle", threading.Event(), time.perf_counter()

    def now(self):
        return time.perf_counter() - self.t0

    def run(self):
        slow, cpu, ac = 0.0, psutil.cpu_percent(), on_ac()
        while not self.stopped.is_set():
            t = self.now()
            if t - slow >= 1:
                slow, cpu, ac = t, psutil.cpu_percent(), on_ac()
            try:
                self.rows.append((round(t, 3), self.phase) + sample() + (cpu, ac))
            except nv.NVMLError:
                pass
            self.stopped.wait(max(0.0, SAMPLE_S - (self.now() - t)))


# ------------------------------------------------------------------ server
class Server:
    proc, clients, family = None, None, []

    def start(self, clients):
        if self.proc and self.proc.poll() is None and self.clients == clients:
            return
        self.stop()
        env = dict(os.environ, OLLAMA_HOST=f"127.0.0.1:{PORT}", OLLAMA_MODELS=str(MODELS_DIR), OLLAMA_KEEP_ALIVE="-1",
                   OLLAMA_NUM_PARALLEL=str(clients), OLLAMA_MAX_LOADED_MODELS="1")
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        self.log = open(HERE / "server.log", "ab")
        self.proc = subprocess.Popen(["ollama", "serve"], env=env, stdout=self.log, stderr=self.log)
        self.clients = clients
        for _ in range(60):
            try:
                self.version = get("/api/version", 2)["version"]
                return
            except OSError:
                time.sleep(1)
        sys.exit("The Ollama server did not start. See server.log.")

    def stop(self):
        """End the server and its model processes, including those left over after a crash
        (they would keep GPU memory in use during later runs)."""
        if self.proc is None:
            return
        self.remember()
        for p in self.family:
            try:
                p.kill()             # psutil refuses if the process number now belongs to another program
            except psutil.NoSuchProcess:
                pass
        psutil.wait_procs(self.family, timeout=20)
        self.proc, self.family = None, []

    def remember(self):
        """Keep a list of our own processes while the server is alive."""
        try:
            server = psutil.Process(self.proc.pid)
            self.family = list({*self.family, server, *server.children(recursive=True)})
        except psutil.NoSuchProcess:
            pass


SERVER = Server()


def get(path, timeout=30):
    with urllib.request.urlopen(URL + path, timeout=timeout) as r:
        return json.load(r)


def post(path, body, timeout=600):
    req = urllib.request.Request(URL + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def digests():
    return {m["name"]: m["digest"] for m in get("/api/tags")["models"]}


def pull(tags):
    have = digests()
    for tag in tags:
        if MODELS[tag] not in have:
            print(f"downloading {MODELS[tag]} ...", flush=True)
            env = dict(os.environ, OLLAMA_HOST=f"127.0.0.1:{PORT}")
            if subprocess.run(["ollama", "pull", MODELS[tag]], env=env).returncode:
                sys.exit(f"Could not download {MODELS[tag]}. Check the internet connection and disk space, then run again.")


def load_model(tag):
    """Load the model and confirm that all of it is in GPU memory."""
    post("/api/generate", {"model": MODELS[tag], "prompt": "Hi", "stream": False, "keep_alive": -1,
                           "options": {"num_predict": 1, "num_ctx": NUM_CTX}})
    SERVER.remember()
    m = [m for m in get("/api/ps")["models"] if m["name"] == MODELS[tag]]
    if not m or m[0]["size_vram"] < m[0]["size"]:
        raise RuntimeError(f"{MODELS[tag]} does not fit completely in GPU memory")
    return {"size": m[0]["size"], "size_vram": m[0]["size_vram"]}


# ------------------------------------------------------------------ one run
class Rejected(Exception):
    pass


def gate(limit_c, stable_s=GATE_STABLE_S):
    """Wait for a repeatable cold start: idle temperature reached and stable."""
    t0, hist = time.time(), []
    while True:
        now = time.time()
        hist = [(t, c) for t, c in hist if now - t <= stable_s] + [(now, temp())]
        cs = [c for _, c in hist]
        if now - t0 >= stable_s and max(cs) - min(cs) <= GATE_RANGE_C and (limit_c is None or max(cs) <= limit_c):
            return {"start_c": cs[-1], "wait_s": round(now - t0), "limit_c": limit_c}
        if now - t0 > GATE_MAX_S:
            raise Rejected(f"GPU did not settle below {limit_c} C within {GATE_MAX_S // 60} minutes (now {cs[-1]} C)")
        time.sleep(2)


def client(cid, tag, work, tel, t_load, load_s, rows, errors):
    i = cid * 5                                  # clients start at different prompts
    while tel.now() - t_load < load_s and not errors:
        a = tel.now()
        try:
            r = post("/api/generate", {"model": MODELS[tag], "prompt": prompt(i, work["long_prompt"]), "stream": False,
                                       "keep_alive": -1, "options": {"num_predict": work["tokens"], "temperature": 0,
                                                                     "seed": 0, "num_ctx": NUM_CTX}})
        except Exception as e:                   # any failure makes the run invalid
            errors.append(f"request failed: {e}")
            return
        b = tel.now()
        n, d = r.get("eval_count", 0), r.get("eval_duration", 0) / 1e9
        rows.append((cid, i, round(a - t_load, 4), round(b - t_load, 4), r.get("prompt_eval_count", 0),
                     round(r.get("prompt_eval_duration", 0) / 1e9, 5), n, round(d, 5), round(n / d, 3) if d else 0,
                     r.get("done_reason", "")))
        i += 1
        if work["duty"] < 1:
            time.sleep((b - a) * (1 / work["duty"] - 1))


def measure(tag, work, load_s, recover_s, progress=True):
    tel, rows, errors = Telemetry(), [], []
    tel.start()
    time.sleep(IDLE_S)
    tel.phase, t_load = "load", tel.now()
    threads = [threading.Thread(target=client, args=(c, tag, work, tel, t_load, load_s, rows, errors), daemon=True)
               for c in range(work["clients"])]
    for th in threads:
        th.start()
    shown = 0
    while any(th.is_alive() for th in threads):
        time.sleep(0.2)
        t = tel.now() - t_load
        if progress and t - shown >= 120 and rows:
            shown = t
            print(f"    {t / 60:4.0f} min  {rows[-1][8]:6.1f} tok/s  {temp()} C", flush=True)
    tel.phase = "recover"
    if not errors:
        time.sleep(recover_s)
    tel.stopped.set()
    tel.join()
    return tel, sorted(rows, key=lambda r: r[3]), errors, t_load


def check(tel, rows, errors, load_s):
    if errors:
        raise Rejected(errors[0])
    if any(r[-1] == 0 for r in tel.rows):
        raise Rejected("the charger was disconnected during the run")
    times = [r[0] for r in tel.rows]
    gap = max((b - a for a, b in zip(times, times[1:])), default=0)
    if gap > 5:
        raise Rejected(f"telemetry stopped for {gap:.0f} s (did the computer sleep?)")
    if not rows or rows[-1][3] < load_s - 60:
        raise Rejected("the load ended early")
    if any(r[6] == 0 for r in rows):
        raise Rejected("a request returned no tokens")


def save(folder, tel, rows, meta):
    tmp = folder.with_name(folder.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    with open(tmp / "requests.csv", "w", newline="", encoding="utf8") as f:
        csv.writer(f).writerows([REQ_HEADER] + rows)
    with gzip.open(tmp / "telemetry.csv.gz", "wt", newline="", encoding="utf8") as f:
        csv.writer(f).writerows([TEL_HEADER] + tel.rows)
    (tmp / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf8")
    tmp.rename(folder)


def machine():
    mem = nv.nvmlDeviceGetMemoryInfo(GPU)
    lim = optional(nv.nvmlDeviceGetPowerManagementDefaultLimit, GPU)
    return {
        "gpu": optional(nv.nvmlDeviceGetName, GPU), "vram_mib": mem.total // 2**20,
        "driver": optional(nv.nvmlSystemGetDriverVersion), "vbios": optional(nv.nvmlDeviceGetVbiosVersion, GPU),
        "default_power_limit_w": lim and lim / 1000,
        "max_sm_mhz": optional(nv.nvmlDeviceGetMaxClockInfo, GPU, nv.NVML_CLOCK_SM),
        "os": platform.platform(), "cpu": platform.processor(), "ram_gb": round(psutil.virtual_memory().total / 2**30),
        "battery": psutil.sensors_battery() is not None, "ollama": getattr(SERVER, "version", None),
    }


def one_run(folder, tag, work_name, load_s, recover_s, limit_c, extra=None, stable_s=GATE_STABLE_S, progress=True):
    work = WORKLOADS[work_name]
    if not on_ac():
        raise Rejected("the laptop is not plugged in")
    SERVER.start(work["clients"])
    residency = load_model(tag)
    g = gate(limit_c, stable_s)
    meta = {"model_tag": tag, "model": MODELS[tag], "model_digest": digests().get(MODELS[tag]), "workload": work_name,
            "workload_settings": work, "load_s": load_s, "num_ctx": NUM_CTX, "gate": g, "residency": residency,
            "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "machine": machine(), **(extra or {})}
    print(f"    cold start at {g['start_c']} C after waiting {g['wait_s']} s", flush=True)
    tel, rows, errors, t_load = measure(tag, work, load_s, recover_s, progress)
    meta["load_start_t"] = round(t_load, 3)
    try:
        check(tel, rows, errors, load_s)
        meta["valid"] = True
        save(folder, tel, rows, meta)
    except Rejected as e:
        meta.update(valid=False, reason=str(e))
        bad = folder.parents[1] / "rejected" / f"{folder.name}_{time.strftime('%m%d_%H%M%S')}"
        save(bad, tel, rows, meta)
        raise
    return meta, tel, rows


# ------------------------------------------------------------------ schedules
def schedule(part, reps, pair=False, models=None):
    """Randomised blocks: every configuration once per block, in a new random order."""
    small = nv.nvmlDeviceGetMemoryInfo(GPU).total < 6 * 2**30
    rng = random.Random(f"{SEED}-{part}")
    if part == "main":
        configs = [(t, "base") for t in (models or (("q15b_q4", "q15b_q8") if pair else ("q15b_q4", "q15b_q8", "l1b_q4", "l1b_q8")
                                                    if small else ("q15b_q4", "q15b_q8", "l3b_q4", "l3b_q8")))]
    elif part == "long":
        configs = [("q15b_q8", "base")]      # the slowest to settle in the development data
    else:
        configs = [("q15b_q4", w) for w in ("long", "par4", "duty50")]
    plan = []
    for rep in range(1, reps + 1):
        rng.shuffle(configs)
        plan += [(f"{t}_{w}_r{rep}", t, w, rep) for t, w in configs]
    return plan


def finished(folder):
    try:
        return json.loads((folder / "meta.json").read_text(encoding="utf8")).get("valid") is True
    except (OSError, ValueError):
        return False


def clock_runs(base, reps, limit_c, deadline):
    """Same model speed at the same fixed clock: separates the clock effect from the rest."""
    top = nv.nvmlDeviceGetMaxClockInfo(GPU, nv.NVML_CLOCK_SM)
    try:
        nv.nvmlDeviceSetGpuLockedClocks(GPU, 210, top)
        nv.nvmlDeviceResetGpuLockedClocks(GPU)
    except nv.NVMLError_NoPermission:
        sys.exit("Fixed clocks need an administrator window. Use RUN_CLOCKS_AS_ADMIN.bat (right-click, Run as administrator).")
    except nv.NVMLError as e:
        sys.exit(f"This GPU does not allow fixed clocks ({e}). Send me this message; nothing else is needed.")
    supported = sorted(nv.nvmlDeviceGetSupportedGraphicsClocks(GPU, max(nv.nvmlDeviceGetSupportedMemoryClocks(GPU))))
    levels = sorted({min(supported, key=lambda c: abs(c - f * top)) for f in CLOCK_FRACTIONS})
    rng = random.Random(f"{SEED}-clocks")
    for rep in range(1, reps + 1):
        cells = [(t, c) for t in ("q15b_q4", "q15b_q8") for c in levels]
        rng.shuffle(cells)
        for tag, mhz in cells:
            folder = base / "clocks" / f"{tag}_{mhz}mhz_r{rep}"
            if finished(folder):
                continue
            if time.time() > deadline:
                return
            print(f"  {folder.name}", flush=True)
            try:
                nv.nvmlDeviceSetGpuLockedClocks(GPU, mhz, mhz)
                one_run(folder, tag, "base", CLOCK_LOAD_S, 2, max(limit_c, CLOCK_MAX_START_C), {"locked_mhz": mhz, "rep": rep}, 5, False)
            except (Rejected, RuntimeError, OSError) as e:
                print(f"    not used: {e}", flush=True)
            finally:
                nv.nvmlDeviceResetGpuLockedClocks(GPU)


def keep_awake():
    if sys.platform == "win32":
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)


def ask_room(base, when, given=None):
    """Room temperature is written down by a person; it is never estimated."""
    text = given
    if text is None:
        try:
            text = input(f"Room temperature near the computer, in C, {when} (press Enter if not measured): ")
        except EOFError:
            text = ""
    text = text.strip().replace(",", ".")
    value = text if re.fullmatch(r"-?\d{1,2}(\.\d+)?", text) else ""
    new = not (base / "room_log.csv").exists()
    with open(base / "room_log.csv", "a", newline="", encoding="utf8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(("time", "when", "room_c"))
        w.writerow((time.strftime("%Y-%m-%dT%H:%M:%S%z"), when, value))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", choices=("main", "workload", "long", "clocks"), default="main")
    ap.add_argument("--reps", type=int, help="repeats (default: main 3, workload 2, clocks 2, long 1)")
    ap.add_argument("--pair", action="store_true", help="main runs with the two Qwen2.5 1.5B models only")
    ap.add_argument("--models", nargs="+", choices=sorted(MODELS), help="main runs with these models only")
    ap.add_argument("--only", nargs="+", choices=[w for w in WORKLOADS if w != "base"], help="workload runs with these workloads only")
    ap.add_argument("--hours", type=float, default=1e6)
    ap.add_argument("--room", help="room temperature in C; 'none' if not measured")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    passed = HERE / "data" / "smoke_passed.txt"
    if a.smoke and passed.exists():
        return                       # already tested on this machine
    if a.reps is not None and a.reps < 1:
        ap.error("--reps must be at least 1")
    reps = a.reps or {"main": 3, "workload": 2, "clocks": 2, "long": 1}[a.part]
    name = re.sub(r"[^a-z0-9]+", "-", optional(nv.nvmlDeviceGetName, GPU).lower().replace("nvidia", "").replace("geforce", "")).strip("-")
    base = HERE / "data" / ("smoke_" * a.smoke + name)
    plan = schedule(a.part, reps, a.pair, a.models) if a.part != "clocks" else []
    if a.only and a.part == "workload":
        plan = [x for x in plan if x[2] in a.only]               # the order of the full schedule is kept
    if a.list:
        for run_id, *_ in plan:
            print("done   " if finished(base / a.part / run_id) else "to do  ", run_id)
        return
    if not shutil.which("ollama"):
        sys.exit("Ollama is not installed. See README.md, step 1.")
    base.mkdir(parents=True, exist_ok=True)
    keep_awake()
    deadline = time.time() + a.hours * 3600
    try:
        SERVER.start(1)
        if SERVER.version != OLLAMA_VERSION:
            sys.exit(f"Ollama {OLLAMA_VERSION} is needed on every machine, but this one has {SERVER.version}. See README.md, step 1.")
        if a.smoke:
            pull(["q05b_q4"])
            shutil.rmtree(base / "main", ignore_errors=True)
            meta, tel, rows = one_run(base / "main" / "smoke", "q05b_q4", "base", 60, 15, None, stable_s=20)
            print(f"SMOKE TEST PASSED: {len(rows)} requests, {statistics.mean(r[8] for r in rows):.0f} tok/s, "
                  f"{len(tel.rows)} telemetry samples, prompt tokens {rows[0][4]}-{max(r[4] for r in rows)}")
            passed.write_text(time.strftime("%Y-%m-%dT%H:%M:%S%z"))
            return
        pull(sorted({t for _, t, *_ in plan} or {"q15b_q4", "q15b_q8"}))
        ask_room(base, "at the start", None if a.room is None else a.room)
        ref = base / "idle_reference.json"
        if not ref.exists():
            print("Measuring the idle temperature of this computer (at least 5 minutes) ...", flush=True)
            ref.write_text(json.dumps({"idle_c": gate(None, 300)["start_c"], "time": time.strftime("%Y-%m-%dT%H:%M:%S%z")}))
        limit = json.loads(ref.read_text())["idle_c"] + GATE_MARGIN_C
        print(f"Runs start when the GPU is stable at or below {limit} C.", flush=True)
        if a.part == "clocks":
            clock_runs(base, reps, limit, deadline)
        else:
            load = LONG_LOAD_S if a.part == "long" else LOAD_S
            est, out_of_time = load + 600, False
            for attempt in (1, 2):          # the second pass repeats rejected runs
                for k, (run_id, tag, work, rep) in enumerate(plan, 1):
                    folder = base / a.part / run_id
                    if finished(folder) or out_of_time:
                        continue
                    if time.time() + est > deadline:
                        out_of_time = True
                        print("Time limit reached. Run again to continue.")
                        continue
                    print(f"[{k}/{len(plan)}] {run_id}  {time.strftime('%H:%M')}", flush=True)
                    try:
                        one_run(folder, tag, work, load, RECOVER_S, limit, {"rep": rep, "order": k})
                        print("    saved", flush=True)
                    except (Rejected, RuntimeError, OSError) as e:
                        print(f"    not used: {e}", flush=True)
                        SERVER.stop()
            left = [r for r, *_ in plan if not finished(base / a.part / r)]
            print(f"\n{len(plan) - len(left)} of {len(plan)} runs finished." + (f" Still to do: {', '.join(left)}" if left else ""))
    except KeyboardInterrupt:
        print("\nStopped. Finished runs are saved; run again to continue.")
    finally:
        SERVER.stop()
        if not a.smoke and (base / a.part).exists():
            print("Results:", shutil.make_archive(str(HERE / f"data_{name}"), "zip", base.parent, base.name))
    if not a.smoke:
        ask_room(base, "at the end", None if a.room is None else "none")


if __name__ == "__main__":
    main()
