# Measurement campaign

The same scripts run on each test machine. Each run waits for a repeatable cold start, applies 20 minutes
of continuous LLM load, and cools down again. One run takes about 25-30 minutes. Runs are repeated in a random order.

## Setup (once per machine, about 10 minutes plus downloads)

1. Install **Ollama 0.24.0** exactly, from
   https://github.com/ollama/ollama/releases/download/v0.24.0/OllamaSetup.exe
   The script stops if the version is different, because results from different versions cannot be compared.
2. Install **Python 3.11 or newer** from python.org and tick "Add python.exe to PATH".
3. Copy this folder to a drive with enough free space: 4 GB for the models.

## Before every session

- Laptop: plug in the charger, open the lid, put it on a hard flat surface, and choose the power mode you
  will keep for **all** sessions.
- Close games, browsers and other programs. Pause Windows Update for a week. Quit the Ollama tray icon.
- Measure the **room temperature** next to the computer with a thermometer. The script asks for it at the
  start and at the end. If you have no thermometer, press Enter. Do not guess.
- Do not use the computer during the runs, and do not move it between sessions.

## Run

| Double-click | What it does | RTX 3050 laptop | RTX 4070 laptop | RTX 3070 PC |
|---|---|---|---|---|
| `RUN_MAIN.bat` | repeated cold starts | 12 runs, about 5.6 h | 6 runs, about 2.8 h (start with `.\RUN_MAIN.bat --pair`) | - |
| `RUN_WORKLOAD.bat` | long prompt and output, 4 clients, 50% duty | long prompt and 4 clients only: `run_campaign.py --part workload --only long par4`, 4 runs, about 2 h | 6 runs, about 2.8 h | - |
| `RUN_LONG.bat` | one 40-minute run | about 1 h | about 50 min | - |
| `RUN_CLOCKS_AS_ADMIN.bat` | fixed GPU clocks (right-click, *Run as administrator*) | about 30 min | - | - |
| `RUN_PLACEMENT.bat` | real edge-cloud placement, after `RUN_MAIN.bat` | 6 runs, about 3 h (`--reps 5`: 15 runs in total, as in the paper) | - | - |
| `RUN_FRIEND_3070.bat` | two models, two repeats | - | - | 4 runs, about 1 h 45 min |

The runs do not have to be done in one sitting. Any free half hour completes one run.

To stop, press Ctrl+C. To continue later, start the same file again: finished runs are kept. To make it
stop by itself, open a terminal in this folder and add a limit, for example `.\RUN_MAIN.bat --hours 2`.

## Send back

The file `data_<gpu name>.zip` in this folder. It contains measurements, GPU and driver details, and the room
temperatures. It contains no personal files, user name or computer name.

## What the script checks

A run is rejected and repeated if the charger was unplugged, the computer slept, a request failed, the model
did not fit in GPU memory, or the GPU did not return to its idle temperature first. Rejected runs are kept in
`rejected/` with the reason, so that nothing is removed silently.
