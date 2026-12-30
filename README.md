# Thermally Mandated Offloading: Why Quantization Gains Vanish Under Sustained Edge LLM Inference

Measurement scripts, raw data, and analysis for a study of sustained LLM
inference on a thermally constrained consumer GPU.

Group G12, Cloud Computing 100-Day Research Assignment. Approved direction:
Edge–Cloud Intelligence. Faheem (23i-0728, Primary Researcher) and
Irtaza Kazmi (23i-6001, Co-Researcher).

## What can be reproduced

| Part | What you need | Expected result |
|---|---|---|
| **A. Analysis:** Tables IV–VI, Figs. 1–5, and other telemetry numbers in the text | Python only; about 1 minute | Matches the files in `results/` |
| **B. Accuracy:** Table III | Ollama and four models; an NVIDIA GPU is recommended | Similar scores, not necessarily identical |
| **C. New GPU measurements** | NVIDIA GPU, Ollama; about 2 hours plus cooling time | The same overall pattern, not the same numbers |

Tables I and II are descriptive, so nothing is calculated for them. Table and figure numbers refer to the article source, `paper/main.tex`.
`paper/G12_Overleaf_Ready.zip` contains the same article with its figures, ready to upload to Overleaf.
The compiled PDF and the plain-text copy in `paper/` are an older version (29 November 2026),
so their backlog numbers differ (see below).

**Known difference from older article versions.** The backlog table (Table VI; Table IX in older versions) was corrected in December 2026.
The earlier version used Ollama's decode rate as the device's full service rate,
which left out the time between decoding steps. The scripts now use tokens
delivered per second. Article versions with the old backlog table, "264–507 s", or
"8.5-minute delay" do not match `results/placement_backlog.csv`. Versions that
give delivered rates of 129.9, 56.7 and 57.5 tokens/s differ from
`results/delivered_rates.csv` by 0.1.

## A. Reproduce the analysis (no GPU needed)

You need Git and Python 3.11 or newer (tested with Python 3.13.5 on Windows 11).

**1. Download the repository and create a Python environment.**

    git clone https://github.com/MFaheemS/Cloud-Project.git
    cd Cloud-Project
    python -m venv .venv

**2. Activate the environment.**

    .venv\Scripts\activate          # Windows (Command Prompt or PowerShell)
    source .venv/bin/activate       # Linux or macOS

If PowerShell blocks the activation script, use Command Prompt.

**3. Install the packages and run the check.**

    pip install -r requirements.txt
    python src/reproduce_all.py --check

The check rebuilds all the results in a temporary folder and compares them with
the published CSV files. It does not change any files. It should end with:

    CHECK PASSED: all result files match the published ones.

Decimal values may differ by one unit in the last digit, values in scientific
notation by 10%, and whole numbers must match exactly. For the five figures, the
check only confirms that each file was created.

To rebuild the files in `results/` and `paper/figures/` instead, run:

    python src/reproduce_all.py

| Paper item | Script in `src/` | Output in `results/` |
|---|---|---|
| Table IV (sustained behaviour) | `paper_stats.py` | `sustained_summary.csv` |
| Table V (estimator ablation) | `thermal_estimator.py` | `ablation.csv`, `ablation_summary.csv` |
| Table VI (backlog) | `paper_stats.py` | `placement_backlog.csv` |
| Fig. 1 (framework diagram) | `fig_framework.py` (run by `make_figures.py`) | `paper/figures/fig_framework.pdf` |
| Fig. 2 (protocol and estimators) | `make_figures.py` | `paper/figures/fig_method.pdf` |
| Fig. 3 (throughput and temperature) | `paper_stats.py` | `paper/figures/fig_sustained.pdf` |
| Fig. 4 (time constants) | `paper_stats.py`, `make_figures.py` | `time_constants.csv`, `paper/figures/fig_time_constants.pdf` |
| Fig. 5(a) (fitting window) | `headroom_analysis.py`, `make_figures.py` | `headroom_window_sweep.csv`, `paper/figures/fig_sensitivity.pdf` |
| Fig. 5(b) (equal measurement time) | `supplementary_checks.py`, `make_figures.py` | `horizon_comparison.csv` |
| Fig. 5(c) (τ limit) | `paper_stats.py`, `make_figures.py` | `tau_cap_sensitivity.csv` |
| Text: significance tests | `paper_stats.py` | `accuracy_stats.csv` |
| Text: decode and delivered rates | `supplementary_checks.py` | `delivered_rates.csv` |
| Text: GPU temperature at the start of load | `supplementary_checks.py` | `run_conditions.csv` |
| Text: Q4 and Q8 steady-rate comparison | `supplementary_checks.py` | `steady_state_test.csv` |
| Text: pilot run | `supplementary_checks.py` | `pilot_run.csv` |
| Text: other versions of the fit | `constrained_fit_test.py`, `headroom_analysis.py` | `constrained_fit_test.csv`, `headroom_forms.csv`, `headroom_oracle.csv` |

## B. Reproduce the accuracy results

Follow the steps in [`reproduction/README.md`](reproduction/README.md). The
published scores are in `reproduction/results/comparison_table.csv`. The original
model responses are not in this repository yet, so those scores cannot be
recalculated without running the models again.

## C. Repeat the GPU measurements

You need an NVIDIA GPU, [Ollama](https://ollama.com) (the published runs used
version 0.24.0), and the environment from part A. The four runs take about 1 hour
50 minutes in total, plus the time the GPU needs to cool before each run.

**1. Download the models.** Make sure Ollama is running first.

    ollama pull qwen2.5:0.5b-instruct-q4_K_M
    ollama pull qwen2.5:1.5b-instruct-q4_K_M
    ollama pull qwen2.5:1.5b-instruct-q8_0
    ollama pull qwen2.5:1.5b-instruct-fp16

**2. Prepare the computer.** Plug it in, close other programs that use the GPU,
keep the same power and fan settings for every run, and record the room temperature.

**3. Run the four measurements one at a time, from the main project folder.** The
values after each model name are the load time (s), recovery time (s), file tag,
and maximum starting temperature (°C).

    python src/thermal_tc.py qwen2.5:0.5b-instruct-q4_K_M 900 60 s05 60
    python src/thermal_tc.py qwen2.5:1.5b-instruct-q4_K_M 900 900 q4 60
    python src/thermal_tc.py qwen2.5:1.5b-instruct-q8_0 900 900 q8 60
    python src/thermal_tc.py qwen2.5:1.5b-instruct-fp16 900 900 fp16 60

- The 0.5B run has 60 s of recovery, as in the published data.
- During each run, use `ollama ps` in another terminal to see how the model is
  split between the CPU and GPU. On the 4 GB GPU used here, FP16 was split
  23%/77%. On a larger GPU it may fit completely, so it would not be comparable.
- The script stops if the GPU is still above the limit after 15 minutes. If you
  use a higher limit, use the same one for every run and report it.
- Files are saved in `experiments/new_runs/`. Existing files are never replaced.

**4. Analyse the new data.** This leaves the published results unchanged.

    python src/reproduce_all.py --raw experiments/new_runs --out results_new

All four runs are needed. `accuracy_stats.csv` in the new folder still uses the
published accuracy scores. Do not use `--check` for new data.

**What to expect.** The exact numbers depend on the GPU, cooling, room
temperature, power settings, and software versions. Each published configuration
was run only once, so the normal variation between runs is unknown. On a similar
thermally limited GPU, check whether:

- decode throughput keeps falling after temperature has nearly settled;
- Q4 starts faster than Q8, and that gap becomes much smaller under sustained load;
- the first 60 s overstates the sustained rate.

A GPU with better cooling may not show this pattern.

## D. Repeated runs on several machines (in progress)

The runs above were measured once per configuration. They are now used only as development data. The repeated
runs, their analysis plan and the scripts for the test machines are in [campaign/](campaign/README.md). The plan was
written before the new runs, and it lists its changes with dates: [campaign/ANALYSIS_PLAN.md](campaign/ANALYSIS_PLAN.md).

    python src/test_campaign_analysis.py          test the analysis on artificial data with known answers
    python src/test_placement.py                  test the placement replay against queueing theory
    python src/campaign_analysis.py               analyse campaign/data/ (add files from other machines with --add)
    python src/placement.py                       compare the placement policies

## Main findings

The published runs used an RTX 3050 Laptop GPU (4 GB) and Ollama. Each run had 15
minutes of continuous load, with one run per configuration. Decode throughput is
the mean for requests completed in the first 60 s (peak) and after 700 s (sustained).

| Configuration | Peak (tok/s) | Sustained (tok/s) | Loss | GPU temperature at start of load |
|---|---|---|---|---|
| 0.5B Q4_K_M | 243.6 | 179.9 | 26.2% | 60.5 °C |
| 1.5B Q4_K_M | 115.8 | 66.2 | 42.9% | 60.8 °C |
| 1.5B Q8_0 | 95.4 | 66.8 | 30.0% | 55.5 °C |
| 1.5B FP16 (23% on CPU) | 25.3 | 24.6 | 3.0% | 53.8 °C |

1. **The Q4 speed advantage was not seen under sustained load.** Q4 was 21.4%
   faster than Q8 in the first 60 s. After 700 s, no significant difference was
   detected (p = 0.32). This does not prove that the rates are equal: there was one
   run of each, requests within a run are not fully independent, and Q4 started
   about 5 °C warmer.
2. **Temperature settled before throughput.** The fitted time constants were
   20–30 s for temperature and 100–350 s for throughput, a ratio of 5.0–11.7 in
   the three runs that were fully on the GPU.
3. **The estimator helped only at some measurement times.** Of the times tested,
   the fit (+A+B) had a lower average error than direct measurement (+A) only at
   240, 300 and 360 s. At 420 s and later, direct measurement was better. This
   comes from three single runs, with no separate test data.
4. **Delivered throughput was lower than decode throughput.** In the three
   GPU-resident runs, steady delivered throughput was 14–28% below the decode rate,
   because it also includes prompt processing and the time between requests.

The FP16 run should not be read as an effect of quantization, because both the
precision and the CPU/GPU split changed. Why Q4 lost its speed advantage has not
been tested.

## Limitations

- One GPU, one model family, and one run per configuration.
- Room temperature was not recorded, and starting GPU temperatures differed.
- The requests used one fixed prompt and 128 output tokens, and ran one at a time.
- The estimator settings were chosen and tested on the same runs.
- The backlog calculation is a simplified model. No placement system was tested.
- The pilot run's model was not recorded, so it cannot be compared directly with
  the other runs.

Planned work includes repeated runs, a second GPU, a 3B model, recorded room
temperature, and fixed-clock tests.

## Repository layout

    src/reproduce_all.py         runs the analysis and the automatic check
    src/paths.py                 input and output folders
    src/estimators.py            estimators for the repeated runs, with fixed settings
    src/campaign_analysis.py     analysis of the repeated runs
    src/placement.py             placement policies and their replay
    campaign/                    scripts and analysis plan for the repeated runs
    src/paper_stats.py           Tables IV and VI, Fig. 3, data for Figs. 4-5, significance tests
    src/thermal_estimator.py     estimator and Table V
    src/make_figures.py          Figs. 1, 2, 4 and 5 (Fig. 1 via src/fig_framework.py)
    src/headroom_analysis.py     fitting windows (Fig. 5a) and other fit types
    src/constrained_fit_test.py  fit limited to physically possible values
    src/supplementary_checks.py  other numbers quoted in the paper
    src/thermal_tc.py            runs a new GPU measurement
    src/analyze_tc.py            early 63.2%-crossing analysis, not used for the paper's tables
    experiments/raw/             original measurements
    results/                     published analysis results
    reproduction/                accuracy reproduction (Table III)
    paper/                       manuscript and figure
    proposal/                    approved project proposal
    CONTRIBUTIONS.md             contribution log

## Measurement notes

- GPU sensors are read through NVML at 20 Hz. Calling `nvidia-smi` repeatedly was
  too slow (about 3.7 readings per second).
- `nvmlDeviceGetUtilizationRates` was unreliable on this hybrid-graphics laptop,
  so it is not used.

## License

MIT
