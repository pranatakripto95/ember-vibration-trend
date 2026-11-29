# Ember Vibration Trend

[![make.fun](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/competitions/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/pranatakripto95/ember-vibration-trend/rank.svg)](https://make.fun/competitions/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/pranatakripto95/ember-vibration-trend/reward.svg)](https://make.fun/competitions/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

Vibration trend classification and onset estimation for the make.fun bounty:
`main.py` (Python 3.13, standard library only) reads one JSON line per case
from `MAKEFUN_INPUT_DIR` and writes `{"label", "onset_time"}` to the matching
`.out` file in `MAKEFUN_OUTPUT_DIR`.

The classifier separates low inactive floor readings from active ones,
removes isolated sensor glitches, smooths the log-amplitude series with a
median filter that averages out daily/weekly cycles without straddling long
sampling gaps, and then detects sustained rises, steps to a new plateau,
spikes with recovery, no change, or insufficient data under the brief's
rules A, B and C (including the tail-departure rule and the confirmed-change
count/span requirements). Onset is the foot of the departure, refined from
the smoothed series, so it lands inside the bracketing interval even when
the change falls in a sampling gap.

## Usage

```sh
MAKEFUN_INPUT_DIR=/input MAKEFUN_OUTPUT_DIR=/output python3 main.py
```

Labels: `sustained_rise`, `step_stable`, `spike_recovery`, `no_change`,
`insufficient_data`.
