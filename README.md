[![make.fun](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/chuck147147/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/chuck147147/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

# Vibration Trend Classification and Onset Estimation

Classifies an irregularly sampled vibration amplitude series into one of
`sustained_rise`, `step_stable`, `spike_recovery`, `no_change`, or
`insufficient_data`, and estimates the onset time of a confirmed change.
Pure Python 3 standard library, deterministic, O(n log n).

## Approach

All analysis runs in log10 amplitude space.

- **Floor filter** — a split search over the window-3 smoothed series finds a
  well-separated low cluster (gap >= 0.30 dex, lower median <= -0.55); those
  readings are inactive floor readings and leave the active set.
- **Regime alignment** — if the smoothed series forms two well-separated
  clusters that interleave in time (deterministic 2-means, many switches),
  they are recurring operating levels, not a change: the lower regime is
  aligned onto the upper one for detection, with all raw counts and spans
  retained.
- **Change-point scan** — the split maximizing the median shift of the
  smoothed series is the candidate onset, gated by a robust noise threshold
  (MAD-based sigma, floored, capped by local adjacent-difference noise).
- **Onset refinement** — the candidate index walks back through the
  transition; for a sustained rise the walk stops at a long flat intermediate
  plateau (a recurring operating level), and the reported onset is the
  midpoint between the raw readings bracketing the departure.
- **Shape classification** — the post-onset segment is split into thirds:
  recovery toward baseline means `spike_recovery`, a flat elevated tail means
  `step_stable`, a still-climbing tail means `sustained_rise`. A decaying
  burst right after a long gap is treated as a restart transient and removed
  before re-classifying.
- **Confirmation gates** — minimum active counts and spans before and after
  onset, per the rules; unconfirmable departures are `insufficient_data`,
  with a regime-return guard that maps a return to an earlier operating
  level to `no_change`.

## Files

- `main.py` — the entry; reads `*.in` JSON files from `MAKEFUN_INPUT_DIR`
  and writes matching `*.out` files to `MAKEFUN_OUTPUT_DIR`.
- `test_local.py` — local runner/checker for example folders (not part of
  the submission logic). Validated 8/8 against the public dev examples.
