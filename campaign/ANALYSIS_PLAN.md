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

## Additions on 2026-12-30, before any new run was analysed

The analysis code (`src/campaign_analysis.py`, `src/placement.py`) was written and tested on artificial data
(`src/test_campaign_analysis.py`, `src/test_placement.py`). Nothing above was changed. Writing the code made these
details explicit:

- Question 2: the margin is +/-ln(1.05) on the log ratio, which is slightly stricter than -5% on the lower side. The
  main test has 6 degrees of freedom with nine pairs. The 90% interval belongs to this test.
- Question 3: the intervals resample only three runs per configuration, so they are probably too narrow. The paper says so.
- Question 4: the total rate of four clients spreads the tokens of each request evenly over its duration, in 10-s bins.
- Question 5: rate and power are averages from second 10 of each fixed-clock run. If the sustained clock is outside the
  fixed clocks, the line is extended by at most 10%. Beyond that, the explanation counts as not testable.
- Time constants of temperature and rate over the full run are exploratory and are labelled so.

7. **Does a better rate estimate improve edge-cloud placement?** Requests of 128 tokens arrive at random (Poisson) at
   80% of the cold delivered rate. Each goes to the edge or to the cloud. A request is late after 5 s.
   - Policies: all edge; all cloud; a fixed split (edge share = 90% of the estimated rate / demand); a deadline rule
     that also sees the edge queue. The split and the deadline rule use the cold rate, the bounded 300-s fit, the
     stopping rule, or the true 20-minute rate. The deadline rule is also run with a 60-s moving average, which needs no
     benchmark.
   - Reported for every policy: share of late requests, share sent to the cloud, and 95th percentile of the latency.
   - Method: replay of the measured main runs. Estimates come from the other runs of the same configuration, never from the
     replayed run. Ten arrival sequences are averaged; the run is the unit of analysis.
   - The cloud is an assumption (3 s for each request), not a measurement. Sensitivity: cloud 2 to 4 s, deadline 4 to
     10 s, demand 50 to 120%.
   - Check on the real GPU (RTX 3050, Qwen2.5 1.5B 4-bit, `campaign/run_placement.py`): three policies, two repeats, with
     the same arrivals. The replay is accepted if late and cloud shares are within 10 percentage points of the real
     run in every case. Otherwise the paper reports the difference and draws no conclusion from the replay alone.
   - If the moving average is as good as the estimators, the paper says so. The estimators are then useful only where the
     split must be fixed before the system runs.

## Changes

- **2026-12-30, before any result of the new runs was seen.** Reason: download size and time on the test machines.
  - The RTX 4070 measures the two Qwen2.5 1.5B models (`--pair`) and no fixed clocks. Llama 3.2 3B is not measured.
  - The RTX 3050 measures Qwen2.5 1.5B and Llama 3.2 1B, each with 4 and 8 bits. Llama 3.2 1B replaces the 3B model as the
    second model family, because it is smaller and fits in 4 GB. Qwen2.5 0.5B is measured last, if there is time.
  - The other workloads (question 4) and the 40-minute run are measured on the RTX 4070 instead of the RTX 3050.
  - Question 2 still has nine laptop pairs: Qwen2.5 1.5B on both laptops and Llama 3.2 1B on the RTX 3050.
  - Question 5 uses the RTX 3050 only.
  - The real placement runs (question 7) start with one repeat of each policy. The second repeat follows if there is time, and
    the paper states the number.
- Room temperature is read by hand from a thermometer in the room where both laptops stand (`campaign/room_readings.csv`).
- **Publication of this version.** The additions and changes of 2026-12-30 were written before the first new run started, but
  they were published only that night, after the main runs on both laptops had finished and before `src/campaign_analysis.py`
  or the replay in `src/placement.py` was run on any new data. One use came earlier, as planned: `campaign/run_placement.py`
  estimated the rates for the real placement runs from the three RTX 3050 runs of Qwen2.5 1.5B 4-bit. Seen by then: the
  progress lines of RTX 3050 runs (speed and temperature every two minutes), the number of requests and the start temperature
  of every run, and the late and cloud shares of the first two placement runs. No setting, margin or method was changed after
  the first new run started.
- **2026-12-30 23:59, after the analysis of the main runs.** The 40-minute run is also measured on the RTX 3050 (Qwen2.5 1.5B 8-bit),
  as first planned. Reason: all 12 main runs on the RTX 3050 were still falling at 20 minutes, and the RTX 4070 did not lose
  speed, so its 40-minute run cannot show what happens after 20 minutes on a hot GPU. Both 40-minute runs are reported.
- **2026-12-31 12:19, after the first round of placement runs was analysed.** The second round (question 7), which was planned from
  the start, is measured with unchanged settings and a new arrival sequence. Both rounds are reported, whatever the result.
- **2026-12-31, added after the first round was seen.** The real placement runs are also scored for other cloud times
  (`results/campaign/placement_cloud_time.csv`). This needs no new runs, because none of the three policies uses the cloud time
  to choose. The extreme case counts every cloud request as late.
- **2026-12-31 14:35, before these runs started.** Long prompts and four clients (question 4) are also measured on the RTX 3050, two
  repeats each, with unchanged settings. Reason: the RTX 4070 did not throttle, so its workload runs cannot show what these
  workloads do on a hot GPU. The 50% load is left out on this laptop to save time, because the placement runs already gave it
  a partial load. The results are reported whatever they show.
- **2026-12-31, not measured.** The desktop RTX 3070 and Qwen2.5 0.5B, for lack of time. No run of either was started, so no result is
  left out. The paper covers the two laptops.
- **2027-01-02, after the second review. No new runs.** All results were known when these analyses were added, so they are
  exploratory. No setting of an existing estimator was changed, and the new estimators have no fitted setting.
  `src/extra_analysis.py` writes them to `results/campaign/extra_*.csv`:
  - two more estimators, which multiply the cold rate by the ratio of the GPU clock or of the GPU power (last 60 s of a 300-s
    window divided by the first 60 s), and the direct measurement of 900 s, which was already part of the window sweep;
  - mean error, worst error and share of finished runs against the measuring time;
  - the delivered rate (all tokens divided by all elapsed time), and the error of the estimators for this rate;
  - the split of the time per token into a part that scales with the GPU clock and a part that does not;
  - the error of the estimators against the rate after 40 minutes, for the one 40-minute run on the RTX 3050;
  - the 95th percentile of the latency with unfinished requests included, and the share of finished requests;
  - the decode rate against the overlap of the requests in the runs with four clients on the RTX 4070.
- **2027-01-02, presentation.** The equivalence test is reported for each GPU and model family. The planned test over all nine pairs
  did not show equivalence either, and the paper says so. Losses and errors are called 20-minute values, because the rate was
  still falling. The replay is no longer shown in a table, because it did not pass its check.
- **2027-01-02, room temperature.** The paper gives no value any more. The two readings in `campaign/room_readings.csv` were taken by
  hand from a household thermometer of unknown accuracy. The file is kept as it was recorded. The
  paper says that the room was cool and that its temperature was not controlled.
- **2027-01-02, thermal model, written before it was compared with any placement run.** The replay failed because it uses traces of a fully
  loaded GPU. `src/thermal_model.py` replaces the traces by a model of heating and cooling: GPU temperature follows GPU power through three
  first-order stages, the power limit falls when the temperature reaches the throttling range, and the service time of a request
  follows from the power. No new runs are needed.
  - Calibration: only the three continuous runs of Qwen2.5 1.5B 4-bit on the RTX 3050, with their cooling phase. The six placement runs are
    not used for it. Their results were known when the model was designed, so this is a check and not a blind prediction.
  - Check: each of the six placement runs is simulated once, with its own arrivals, rates and policy. The model is used only if all six
    runs agree within 10 percentage points for late requests (the limit of the replay) and for cloud requests, and if the decode rate on the
    edge from 960 to 1,200 s agrees within 5%.
  - If it fails, it is reported as failed and not adjusted. If it passes, the three policies are simulated for loads from 0.5 to 1.2 times the cold
    delivered rate, with random and with bursty arrivals, 20 arrival sequences each. All results of the model are called simulated.
- **2027-01-02, result of this check: failed.** Late requests agree within 6.1 points and cloud requests within 2.2 points in all six runs, but the
  decode rate on the edge is 7.8% and 7.5% too low in two of them (limit 5%). The model is not used and was not adjusted, and no other
  loads were simulated. A mistake in the simulator (time lost between two requests) was found by `src/test_thermal_model.py` and corrected
  before the check was run.
- **2027-01-02, speed per watt.** `extra_power_slope.csv` gives the decode rate that is lost for each watt of GPU power, from 300 to 1,200 s of the
  12 main runs on the RTX 3050. The paper uses it to say in which direction a warmer room would change the results.
- **2027-01-02, response times of a real cloud service, written before any response time was looked at.** The cloud time of 3 s in the placement
  runs is an assumption. None of the three policies uses it to choose, so the recorded decisions stay valid for any other cloud time.
  `src/cloud_trace.py` therefore replaces the 3 s by response times from BurstGPT (Wang et al., KDD 2025, doi 10.1145/3711896.3737413), a public log
  of requests to the GPT services of Azure. No new runs are needed.
  - File: `BurstGPT_3.csv` of release v2.0, the only one with response times (column `Elapsed time`, from sending a request to its last token).
  - Selection: answers of 115 to 141 tokens (128 tokens +- 10%) with a response time. GPT-3.5 ("ChatGPT") and GPT-4 are two separate services.
    The prompt length is not restricted, so many prompts are longer than ours (53 tokens).
  - Every cloud request of the real runs gets one response time at random, 1,000 times. The share of requests without an answer
    (0 tokens) is taken from the same log for each service, and such a request counts as late.
  - Reported whatever it shows: median, 95th percentile and share above the deadline of 5 s for each service, and the late requests of each run.
  - Limits: a service with larger models, measured by others in another network and at another time.
- **2027-01-02, added after the response times were seen.** The log has whole seconds, so an answer that is logged with 5 s may have taken a little more.
  `cloud_trace_placement.csv` therefore also gives the late requests if exactly 5 s counts as late. The order of the policies does not change.
- **2027-01-02, results for each laptop.** The paper now leads with the errors on the RTX 3050, the laptop that throttles, and gives the average over both
  laptops, which was planned, next to them. Reason: the average makes the errors look smaller, because there is nothing to predict on the RTX 4070.
  The planned reliability target is still judged over all 18 runs. `extra_settings_3050.csv` repeats the analysis of other settings for the RTX 3050.
- **2027-01-02 14:50, before these runs started.** The real placement runs (question 7) are repeated three more times for each policy
  (`campaign/run_placement.py --reps 5`, 9 runs), so that each policy has five runs. Reason: the second review says that two runs per policy
  are too few. The results of the first two rounds were known.
  - Unchanged: model, rates of the policies, demand, deadline, cold start, order from the same random generator. Rounds 3 to 5 have new arrival
    sequences, and all policies of a round get the same one.
  - The number of rounds is fixed at five. No round is added or left out because of its result. Rejected runs are repeated by the script
    and stay in `rejected/`.
  - Reported for each policy: mean, lowest and highest run. Two comparisons of the late requests, paired by round: stopping rule against cold rate, and
    queue-aware rule against stopping rule, each with a 95% t interval of the five differences. One policy is called better only if it is better
    in all five rounds and the interval does not include zero.
  - The response times of the real cloud service are applied to all 15 runs with the same rules as before.
  - The replay and the thermal model stay rejected, whatever the new runs show.
  - Room temperature is not controlled and not measured. The GPU start temperature is logged, as before.
- **2027-01-02 15:13, before any of these runs started.** The highest GPU temperature at the start is 52 C for all nine new runs, instead of 51 C.
  Reason: the laptop idles warmer today and settled at 52 C. Both limits are in the `meta.json` of each run (`limit_c`). The limit is the same for
  all policies, so the comparison within a round is not affected. The first attempt at 14:50 was stopped while it waited for the cold start, and
  nothing was measured.
- **2027-01-02, result of the added placement runs.** All nine runs are valid, and none was rejected. Both comparisons meet the rule: the order of the
  three policies is the same in all five rounds (`extra_placement_pairs.csv`). The late requests of the split with the stopping rule vary much more than
  the first two rounds showed (5.6 to 35.1%), and the paper reports this. The replay and the thermal model were compared with the new runs as well, without any
  change. Both are outside their limits there too.
- **2027-01-02 20:11, after all 15 placement runs were known. No new runs, exploratory.** `src/extra_analysis.py` also writes:
  - `extra_saturated.csv`: all estimators, with unchanged settings, on the five placement runs of the split with the cold rate. These runs sent every request to the
    GPU, which had no pause from 960 to 1,200 s. All estimators and all five runs are reported. Early gaps between the random arrivals affect the
    clock and power estimates most, because the telemetry includes the pauses.
  - `extra_service.csv`: the rate at which the GPU served requests (prompt processing included), and the share of time in which it was busy;
  - `extra_clients.csv`: CPU load and prompt processing time were added, to see if they explain the slowdown with four clients.

## Reporting rules

- Whatever the outcome, all five estimators and all devices are reported, including where the stopping rule loses.
- Overlapping intervals are not described as improvements.
- Each number has one source file in `results/`, and the text is checked against these files automatically.
- Any change to this plan after data collection starts is listed here with its date and reason.
