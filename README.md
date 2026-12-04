# Undervisited Radar — Rank the Next Roblox Breakout

Offline program that reads one snapshot of Roblox game records and writes
a ranked shortlist of the undervisited games (under 25,000 total visits)
most likely to pass 100,000 visits within the 30 days after the snapshot.

Pure Python standard library only. No network, no randomness, no clock —
the same input always produces the same output bytes.

## How it works

**1. Read the week.** Established games (25,000+ visits, never picked)
reveal how the whole platform is moving: the median log growth of their
daily visits from the first half of the 14-day window to the second half.
That drift classifies the week as `none`, `quiet`, `normal`, or `viral`.
In a `none` week the program picks nothing — an empty list is the only
answer that scores there.

**2. Score every eligible game.** Each game gets 24 features from its
14-day history: its recent level, the slope and fit of a log-linear trend
over a winsorised series (single-day spikes are capped at 2.5× the
median nonzero day, so one spike cannot fake a trend), the same trend
over the second half only, the median day-to-day change, how consistently
the last pairs of days rise, how spiky the series is, the favourite
share, session length, age, how far it still needs to go to 100,000,
and flags for very new or very young games. Slopes are shrunk toward
zero for games with only a few nonzero days, because a 2–3 day launch
ramp is not growth. A logistic regression fitted on the 12 public
practice snapshots turns the features into a breakout probability.

**3. Emit picks by expected value.** Candidates are taken in probability
order, at most 10, each with probability at least 0.05, and at most a
per-week cap (6 quiet / 8 normal / 10 viral). A candidate is only taken
while adding it does not lower the running score the grader's formula
would give — extra picks past the expected number of breakouts dilute
the score, so the list stops as soon as the next pick would hurt.

## Running it

The grader runs `python3 -P -s /bot/main.py` with the snapshot mounted
at `$MAKEFUN_INPUT_DIR/<id>.in` and expects the answer at
`$MAKEFUN_OUTPUT_DIR/<id>.out`. Locally:

```sh
mkdir -p /tmp/in /tmp/out
cp <snapshot>.in /tmp/in/
MAKEFUN_INPUT_DIR=/tmp/in MAKEFUN_OUTPUT_DIR=/tmp/out python3 -P -s main.py
cat /tmp/out/*.out
```

## Validation

Tested on all 13 public examples with the kit's own checker; scores,
determinism (byte-identical repeat runs), timing, and negative cases
(empty snapshot, all games over 25,000 visits, missing fields, broken
JSON, all-zero days, 7-day records) are recorded in BUILD-REPORT.md
next to this repository.

Referral: `zdkc9vmx`
