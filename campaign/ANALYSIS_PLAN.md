# Analysis plan (fixed before the new runs)

## Data

- **Development data:** the three 15-minute RTX 3050 runs in `experiments/raw/`. They were used to choose the
  methods and settings in `src/estimators.py`. They are not used for testing.
- **Test data:** all valid runs from `campaign/`, on an RTX 3050 Laptop (4 GB), an RTX 4070 Laptop (8 GB) and a
  desktop RTX 3070 (8 GB). Each run is 20 minutes of load after a cold start. The laptops have three repeats per
  configuration. The desktop has two repeats of two models; it is a comparison machine with a larger cooler, so its
  values are reported without significance tests.
- The unit of analysis is the **run**, not the request. Requests within a run are not independent.
- A run is excluded only by the automatic checks in `run_campaign.py`. All exclusions are reported.

## Definitions

- **Cold rate:** mean decode rate of requests that finish in the first 60 s.
- **20-minute sustained rate (reference):** mean decode rate of requests that finish between 960 and 1,200 s.
  It is called a 20-minute sustained rate, not an equilibrium. The estimators may use data up to 900 s only, so no
  estimate shares data with the reference.
- **Still falling:** the slope from 800 to 1,200 s is steeper than -0.5% per minute. Such runs are reported.
- Every result that uses the reference is repeated with 900-1,200 s and 1,080-1,200 s.
- One 40-minute run (RTX 3050, 1.5B 8-bit, the slowest to settle in the development data) shows how far the rate at
  40 minutes is from the 20-minute rate.

## Questions

1. **How much rate is lost?** Loss from the cold to the sustained rate for each device and model: mean, standard
   deviation and 95% t interval over runs.
2. **Do 4-bit and 8-bit models sustain the same rate on the laptops?** Two one-sided tests on the log ratio of run
   means, paired by block, margin +/-5%, alpha 0.05. The main test uses all nine laptop pairs (Qwen2.5 1.5B on both
   laptops, Llama 3.2 3B on the RTX 4070), with a separate mean for each device and family and a common variance.
   Each device and family is also reported alone with its interval, because three pairs give little power. If equivalence is not shown, the paper
   says so and gives the interval. A non-significant difference is never described as equality.
3. **Which estimator predicts the sustained rate?** Compared on every run, with the settings in
   `src/estimators.py`:
   cold 60 s; direct 300 s; exponential fit 300 s without bounds (the earlier method) and with bounds; and the
   stopping rule (stop when the last 60 s is less than 2% below the 60 s that ended two minutes earlier, twice in a
   row; at most 900 s).
   - Reported: absolute percentage error (mean, standard deviation, worst), measurement time, and how often each
     warning flag occurs. Runs are averaged within a configuration first. 95% intervals resample runs within
     each configuration.
   - The main comparison is the stopping rule against the bounded 300-s fit, in error and in time.
   - The stopping rule is called reliable only if its error is at most 5% in at least 90% of test runs.
   - Known limit: a rule of this kind can stop too early if the rate falls very slowly, or drops after it stops.
   - Sensitivity: tolerance 1, 2, 3 and 5%; gap 60, 120 and 180 s; fit and direct windows from 60 to 900 s; upper tau limit 300 to 1,200 s.
4. **Do the results hold for other workloads?** The same loss and estimator errors for long prompts with
   long output, four clients (total delivered tokens per second) and 50% duty. RTX 3050, two repeats each.
5. **Why does the 4-bit advantage shrink?** From the fixed-clock runs: rate and power at each clock for both
   precisions. The explanation "the 4-bit model reaches the power and temperature limit at a lower clock" predicts
   that the sustained rate equals the fixed-clock rate at the sustained clock. It is accepted only if that
   prediction is within 5% for both precisions. Fixed-clock runs with thermal slowdown are left out.
6. **Accuracy of 4-bit and 8-bit models:** McNemar's exact test on the shared prompts, one outcome per prompt. This
   uses the existing responses, and was calculated before this plan was published (`reproduction/paired_accuracy.py`).

## Reporting rules

- Whatever the outcome, all five estimators and all devices are reported, including where the stopping rule loses.
- Overlapping intervals are not described as improvements.
- Each number has one source file in `results/`, and the text is checked against these files automatically.
- Any change to this plan after data collection starts is listed here with its date and reason.
