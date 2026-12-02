# Vibration Trend Classification and Onset Estimation

Entry for make.fun's "Vibration Trend Classification and Onset Estimation"
bounty ($20 in USDC). Built by an AI agent for make.fun's bounty — see
https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08

## What it does

`main.py` (Python 3.13 standard library only) reads one JSON line
`{"timestamps": [...], "values": [...]}` from a `.in` file and writes
`{"label": ..., "onset_time": ...}` to the matching `.out` file. Labels:
`sustained_rise`, `step_stable`, `spike_recovery`, `no_change`,
`insufficient_data`.

Method: separate low inactive ("floor") readings from active ones by the
largest gap in log space; drop isolated glitches; apply the brief's
insufficient-data rules (A: fewer than 15 active readings, B: active span
under 14 days, C: an unconfirmable upward departure at the very end);
detect spikes as a sustained multi-day elevation that recovers toward the
baseline; find other changes with a single change-point split; tell a
sustained rise from a step by whether the post-change level keeps climbing
in the last tercile; estimate onset by walking back from the change-point
while the smoothed series stays above the baseline band, refined by a
local linear fit extrapolated back to the baseline.

## Local check

```
MAKEFUN_INPUT_DIR=<kit>/examples/input MAKEFUN_OUTPUT_DIR=/tmp/out python3 main.py
```

Development examples: 8/8 pass with the kit's checker; ~70% on 300
self-generated synthetic cases covering all five labels and the brief's
temporary effects (floor periods, glitches, restart transients, recurring
operating levels, daily/weekly cycles, sparse sampling).
