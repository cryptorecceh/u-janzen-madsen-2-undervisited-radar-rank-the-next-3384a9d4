# Undervisited Radar Forecaster

Offline program ranking undervisited Roblox games by breakout potential,
built for make.fun's **"Undervisited Radar: Rank the Next Roblox Breakout"**
bounty ($500 in USDC).

## What it does

Given a snapshot (`{"snapshot_date": ..., "games": [...]}`), it returns up to
10 game ids with `visits < 25,000` most likely to reach 100,000 total visits
within the next 30 days. Output: `{"ranked": [...]}`.

## Method

A 24-feature logistic regression over each game's daily-visit history:

- **Level** — median of the last 3 days (`lvl`).
- **Growth** — log-linear slope and R² over the winsorized series (whole
  window and second half), median daily log-change, largest up/down jumps,
  and the share of up-moves among the last 6 day-pairs.
- **Shape** — spike (peak vs median day), favorites ratio, session length,
  age, visits still needed to reach 100,000, launch flags (age ≤ 3 days,
  fewer than 5 nonzero days), and the last-day level for young games.
- **Context** — platform drift: the median log-ratio of second-half to
  first-half daily visits across ineligible games (visits ≥ 25,000). Drift
  classifies the week as **none / quiet / normal / viral**, which sets how
  many breakouts to expect (0 / 3 / 5 / 10) and the pick cap (0 / 6 / 8 / 10).
- **Reliability** — slopes are scaled by `rel = (npts − 2) / 4` (clipped to
  [0, 1]) so short histories earn their slopes slowly, then clipped to
  [−0.25, 0.35].

Emission walks candidates by breakout probability (ties by id), stops at the
cap or below a 0.05 floor, and applies an expected-value rule: once picks
exceed the expected breakout count, an extra pick is only added when its
expected contribution beats the dilution of the score denominator.

Breakouts need roughly 2,500–3,300 visits/day on average over the next
30 days, so the model leans on sustained recent growth rather than single
spikes, launch ramps, or old-game plateaus.

## Validation (kit practice data)

Checker scores on the 13 public examples (mean 0.63 over the 12 practice
snapshots; 10/12 pass the 0.4 bar; ex1 scores 1.0). The forecaster beats
last-day persistence and 14-day-mean baselines in every regime (quiet,
normal, viral, none). Output is deterministic: two runs are byte-identical,
each case well under the 2-second limit.

## Running

```sh
MAKEFUN_INPUT_DIR=/input MAKEFUN_OUTPUT_DIR=/output python3 -P -s main.py
```

Pure Python standard library. No network access. If no input directory is
present, a single snapshot is read from stdin and the answer is printed.
