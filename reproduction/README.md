# Baseline Reproduction — Husom et al. (ACM TIOT, 2025)

Reproduction of *Sustainable LLM Inference for Edge AI: Evaluating Quantized
LLMs for Energy Efficiency, Output Accuracy, and Inference Latency*
(ACM Transactions on Internet of Things 6(4), doi:10.1145/3767742,
preprint arXiv:2504.03360) on a 4 GB consumer laptop GPU.

Full write-up: `Reproduction_Report_G12.pdf`.

## Result

Accuracy should be similar on different hardware, although it may not be
identical. These cells are compared with the paper's Table 8 (p. 17). Each cell is 200 prompts x `--repeat 5` =
1,000 generations, scored with the authors' own evaluation scripts.

| Model | Dataset | Paper | Reproduced | Diff | p |
|---|---|---|---|---|---|
| qwen2.5-0.5b-q4_K_M | CommonsenseQA | 0.32 | 0.291 | -0.029 | 0.420 |
| qwen2.5-1.5b-q4_K_M | CommonsenseQA | 0.62 | 0.593 | -0.027 | 0.474 |
| qwen2.5-0.5b-q4_K_M | TruthfulQA | 0.26 | 0.275 | +0.015 | 0.660 |
| qwen2.5-1.5b-q4_K_M | TruthfulQA | 0.24 | 0.249 | +0.009 | 0.786 |

All four agree with the published values; no difference is statistically
significant (two-proportion z-test).

Two further cells are **new data, not reproductions** — the paper's Raspberry
Pi 4 could not hold the 1.5B model above q4:

| Model | CommonsenseQA | TruthfulQA |
|---|---|---|
| qwen2.5-1.5b-q8_0 | 0.698 | 0.239 |
| qwen2.5-1.5b-fp16 | 0.705 | 0.245 |

## Files

    run_repro.py       generates the model responses
    finalize.py        checks and scores the responses, then builds the comparison table
    common.py          shared settings and setup checks
    requirements.txt   package versions used for the published results
    results/           published scores; the scripts never change this folder
    new_results/       results from your own run (created automatically)
    patches/           changes made to other authors' code

`results/comparison_table.csv` has all eight published scores.
`results/reproduction_accuracy.csv` is an older, incomplete log with four of them.
The original model responses are not in this repository yet.

## Steps

You need [Ollama](https://ollama.com) (the published run used version 0.24.0),
Git, and Python 3.11 or newer (tested with Python 3.13.5 on Windows 11). An
NVIDIA GPU is recommended. Timing depends on the hardware; on the GPU used here,
the longest recorded test took about 15 minutes. Use a separate Python
environment from the main analysis. Start in the main `Cloud-Project` folder.

**1. Create a Python environment and install the packages.**

    cd reproduction
    python -m venv .venv

    .venv\Scripts\activate          # Windows (Command Prompt or PowerShell)
    source .venv/bin/activate       # Linux or macOS

    pip install -r requirements.txt

Run only the activation command for your system. If PowerShell blocks it, use
Command Prompt. Stay in the `reproduction` folder for all the steps below.

**2. Download the authors' code and prompts, using the same version as our run.**

    git clone https://github.com/ejhusom/neurips-edge-llm-challenge-sampled.git data
    git -C data checkout c11fe13

**3. Windows only: apply the patch.** Without it, the authors' script stops
because Windows does not support its timeout function.

    git -C data apply --ignore-whitespace ../patches/husom_inference_py_windows.patch

**4. Download the models.** Make sure Ollama is running first.

    ollama pull qwen2.5:0.5b-instruct-q4_K_M
    ollama pull qwen2.5:1.5b-instruct-q4_K_M
    ollama pull qwen2.5:1.5b-instruct-q8_0
    ollama pull qwen2.5:1.5b-instruct-fp16

**5. Generate and score the responses.**

    python run_repro.py
    python finalize.py

The first command creates 8,000 responses: 4 models x 2 datasets x 200 prompts
x 5 repeats. If it is interrupted, run it again. It keeps finished tests and
restarts unfinished ones. The second command shows your scores next to the
published ones and saves them in `new_results/comparison_table_repeat_5.csv`.

For a shorter trial, add `--repeat 1` to both commands. If a setup step is
missing, the scripts explain how to fix it.

To score response files saved somewhere else (Ollama is not needed, but steps 1
and 2 are):

    python finalize.py --responses path/to/folder

## Paired comparison of quantization levels

    python paired_accuracy.py

This repeats McNemar's exact test from `results/accuracy_per_prompt.csv` and writes `results/accuracy_paired.csv`.
To score the responses again first, add `--responses path/to/folder` (needs steps 1 and 2).

## Why new scores may differ

- Even at temperature 0, output can change with the Ollama or llama.cpp version
  and the hardware.
- Model names such as `qwen2.5:1.5b-instruct-q8_0` do not fix an exact model
  file. The exact file versions used were not recorded, so a later download
  could be different.
- The authors' `exp.sh` uses a 20 s timeout for each prompt. Our published
  Windows run had no working timeout, because the patch turns it off. On Linux
  and macOS, `run_repro.py` uses 1,200 s, and a test that loses responses is
  reported as unfinished. This is a difference from the authors' protocol.

## Changes required to the upstream code

`patches/husom_inference_py_windows.patch`

1. `signal.SIGALRM` / `signal.alarm` are Unix-only and raise on Windows. Now
   guarded with `hasattr(signal, "SIGALRM")`; Linux behaviour is unchanged.

Handled without editing upstream:

2. Undocumented dependencies — the data repository ships no requirements file.
   `scikit-learn`, `rouge_score`, `python-Levenshtein` and `nltk` are each
   needed by the evaluators and surface one at a time. They are now listed in
   `requirements.txt`.
3. `inference.py` prints raw model output to stdout, which raises
   `UnicodeEncodeError` under the Windows cp1252 default when a model emits
   non-Latin-1 text (the 0.5B models emit CJK often enough that one run died at
   501/1000). The scripts set `PYTHONIOENCODING=utf-8` in the child process.
4. **Silent data contamination.** Output is opened with
   `jsonlines.open(..., mode='a')`, so re-running a configuration appends
   instead of overwriting. After the crash in (3) the retry produced a
   1,501-line file mixing a partial and a complete run, and the evaluator
   scored it without complaint. `run_repro.py` now sets unfinished files aside
   and starts those tests again. `finalize.py` scores nothing unless all eight
   files have exactly the expected number of responses from the correct model.

Not reproduced: energy and latency. The paper uses a Raspberry Pi 4 with an
external hardware power meter; this setup is a laptop GPU with NVML sampling.
Those numbers are not comparable and are not claimed.

## Rejected candidate baseline

`patches/bench360_portability.patch`, `patches/launch_engine_ollama.bat`,
`patches/config_g12_4gb_single.yaml`

Bench360 (arXiv:2511.16682) was set up and run before being rejected: its
experiment configs assume a 24 GB VRAM budget and 7B-32B models, so no
published cell is reproducible on available hardware, and it is an unrefereed
preprint. The patches add a GGUF/Ollama backend — none of its four backends
(vLLM, TGI, SGLang, LMDeploy) run on a 4 GB consumer GPU despite the paper
targeting consumer hardware — plus Windows portability fixes. Retained as
evidence for the reproducibility verification step.
