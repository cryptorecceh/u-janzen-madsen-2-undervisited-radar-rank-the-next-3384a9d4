#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Offline program. Reads one snapshot of Roblox game records from a file
in the input directory (or stdin as a fallback) and writes a ranked
shortlist of at most 10 eligible game ids to the output directory.

A game is eligible when its total visits are under 25,000. A game
"breaks out" when its visits reach 100,000 within the 30 days after
the snapshot. The program scores every eligible game with a logistic
regression over 24 features of its 14-day visit history, then emits
picks with an expected-value rule that depends on the kind of week
the whole platform is having.

Pure Python standard library only (os, sys, json, math).
Deterministic: the same input always produces the same output bytes.
"""

import json
import math
import os
import sys

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

ELIGIBLE_VISITS = 25000          # a game is eligible below this many visits
BREAKOUT_VISITS = 100000         # visits a breakout must reach in 30 days
MAX_PICKS = 10                   # the answer holds at most 10 ids
TAU = 0.05                       # minimum breakout probability for a pick

# Expected number of breakouts per kind of week, and the cap on picks.
EXPECTED = {"quiet": 3, "normal": 5, "viral": 10, "none": 0}
CAP = {"quiet": 6, "normal": 8, "viral": 10, "none": 0}

# Logistic regression fitted on the 12 public practice snapshots.
# MU / SD standardise each feature; W weights them; B is the intercept.
MU = [1.970743, 0.008577, 0.393505, 0.007768, 0.36606, -0.005225,
      0.447677, 0.294425, 0.510343, -0.426935, -3.113842, 2.459892,
      3.572775, 0.434409, 4.971361, 0.095484, 0.127312, 0.320862,
      -0.003642, 2.068387, -0.002229, 0.006038, 11.931613, 0.894301]
SD = [0.738913, 0.067419, 0.337322, 0.084326, 0.314507, 0.091779,
      0.224214, 0.348567, 0.392623, 0.237226, 0.599943, 0.620091,
      1.581743, 0.495679, 0.031042, 0.293882, 0.333322, 0.855268,
      0.133482, 4.02776, 0.045355, 0.028701, 4.02776, 0.275983]
W = [0.387865, 0.893715, -0.050923, 0.011334, -0.026084, 0.369829,
     -0.10294, -0.144169, -0.143767, 0.322462, 0.335637, 0.295613,
     -0.346749, -0.049586, -0.443475, 0.037418, -0.056332, 0.304113,
     0.598604, -0.164166, 0.189489, -0.136978, 0.164166, -0.190415]
B = -4.842288


# ---------------------------------------------------------------------------
# Small numeric helpers
# ---------------------------------------------------------------------------

def median(values):
    """Median of a list of numbers; 0.0 for an empty list."""
    vals = sorted(values)
    n = len(vals)
    if n == 0:
        return 0.0
    mid = n // 2
    if n % 2 == 1:
        return float(vals[mid])
    return (vals[mid - 1] + vals[mid]) / 2.0


def clamp(x, lo, hi):
    """Clamp x into [lo, hi]."""
    if x < lo:
        return lo
    if x > hi:
        return hi
    return x


def loglin(series):
    """Slope and R-squared of log(value) regressed on day index.

    Only days with a positive value take part. Fewer than 3 such days
    means there is no usable trend: slope and R-squared are 0.
    """
    points = [(i, math.log(v)) for i, v in enumerate(series) if v > 0]
    if len(points) < 3:
        return 0.0, 0.0
    n = float(len(points))
    mx = sum(p[0] for p in points) / n
    my = sum(p[1] for p in points) / n
    sxx = sum((p[0] - mx) ** 2 for p in points)
    if sxx == 0.0:
        return 0.0, 0.0
    sxy = sum((p[0] - mx) * (p[1] - my) for p in points)
    slope = sxy / sxx
    sst = sum((p[1] - my) ** 2 for p in points)
    if sst == 0.0:
        return slope, 0.0
    sse = sum((p[1] - (my + slope * (p[0] - mx))) ** 2 for p in points)
    r2 = 1.0 - sse / sst
    return slope, r2


def discount(n):
    """Sum of 1/log2(i+2) for i = 0..n-1: the score's denominator."""
    total = 0.0
    for i in range(n):
        total += 1.0 / math.log2(i + 2)
    return total


# ---------------------------------------------------------------------------
# Week drift: how the whole platform is moving
# ---------------------------------------------------------------------------

def week_drift(games):
    """Median log growth of established games' daily visits.

    Each established game (visits >= 25,000) contributes
    log(second-half total / first-half total) of its daily series.
    Falls back to eligible games, then to 0.0, when no established
    game has two positive half totals.
    """
    for pool in (True, False):
        logs = []
        for game in games:
            daily = game.get("_daily", [])
            if not daily:
                continue
            established = game.get("_visits", 0) >= ELIGIBLE_VISITS
            if established != pool:
                continue
            h = len(daily) // 2
            first = sum(daily[:h])
            second = sum(daily[h:])
            if first > 0 and second > 0:
                logs.append(math.log(second / first))
        if logs:
            return median(logs)
    return 0.0


def week_kind(drift):
    """Classify the week from its drift (natural-log thresholds)."""
    if drift < math.log(0.89):
        return "none"
    if drift < math.log(0.985):
        return "quiet"
    if drift < math.log(1.10):
        return "normal"
    return "viral"


# ---------------------------------------------------------------------------
# Per-game features
# ---------------------------------------------------------------------------

def _number(value, default):
    """Coerce a possibly mistyped JSON value to a float, or default.

    A malformed snapshot must never crash the run: a string where a
    number belongs becomes the default instead of an exception that
    would throw the whole case away.
    """
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, (int, float)):
        return float(value)
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def features(game, drift):
    """The 24 model features for one eligible game, in model order."""
    daily = game["_daily"]
    n = len(daily)
    visits = game["_visits"]
    fav_raw = _number(game.get("favorites", 0), 0)
    sess_raw = _number(game.get("avg_session_min", 0.5), 0.5)
    age_days = int(_number(game.get("days_since_release", 1), 1))

    npts = sum(1 for d in daily if d > 0)
    last3 = median(daily[-3:] if n >= 3 else daily)
    nonzero = [d for d in daily if d > 0]
    md = median(nonzero)
    cap = 2.5 * md
    if md > 0:
        dw = [d if d < cap else cap for d in daily]
    else:
        dw = list(daily)

    # Log-linear trend over the whole winsorised series.
    sl_w, r2_w = loglin(dw)
    # Same trend over the second half only (first half zeroed out).
    h = n // 2
    second = [0.0] * h + list(dw[h:])
    sl_r, r2_r = loglin(second)

    # Day-to-day log changes between consecutive positive days.
    diffs = []
    for t in range(n - 1):
        if daily[t] > 0 and daily[t + 1] > 0:
            diffs.append(math.log(daily[t + 1] / daily[t]))
    sl_m = median(diffs)
    maxjump = max(diffs) if diffs else 0.0
    minjump = min(diffs) if diffs else 0.0

    # Consistency: fraction of the last 6 consecutive pairs that rise.
    pairs = []
    for t in range(max(0, n - 7), n - 1):
        if daily[t] > 0 and daily[t + 1] > 0:
            pairs.append(1.0 if daily[t + 1] > daily[t] else 0.0)
    cons = sum(pairs) / len(pairs) if pairs else 0.0

    spike = math.log10(max(daily) / max(1.0, md)) if md > 0 else 0.0

    fav = clamp(fav_raw / max(1, visits), 0.002, 0.30)
    fav_log = math.log(fav)
    sess = math.log(max(0.5, sess_raw))
    age = math.log(max(1, age_days))
    old = 1.0 if age_days > 40 else 0.0
    need = math.log10(max(1000, BREAKOUT_VISITS - visits))
    new = 1.0 if age_days <= 3 else 0.0
    young = 1.0 if npts < 5 else 0.0
    newlvl = math.log10(max(1, daily[-1])) if young and daily else 0.0
    zeros = float(sum(1 for d in daily if d == 0))

    # Slope reliability: a game with only a couple of nonzero days
    # has no trustworthy trend, so its slopes are shrunk toward 0.
    rel = clamp((npts - 2) / 4.0, 0.0, 1.0)
    sl_w *= rel
    sl_r *= rel
    sl_m *= rel

    sl_fav = sl_w * (fav_log + 2.8)
    sl_old = sl_w * old

    return [
        math.log10(max(1, last3)),          # lvl
        clamp(sl_w, -0.25, 0.35),           # sl_w
        r2_w,                                # r2_w
        clamp(sl_r, -0.25, 0.35),           # sl_r
        r2_r,                                # r2_r
        clamp(sl_m, -0.25, 0.35),           # sl_m
        cons,                                # cons
        spike,                               # spike
        clamp(maxjump, -0.5, 1.5),          # maxjump
        clamp(minjump, -1.5, 0.5),          # minjump
        fav_log,                             # fav
        sess,                                # sess
        age,                                 # age
        old,                                 # old
        need,                                # need
        new,                                 # new
        young,                               # young
        newlvl,                              # newlvl
        drift,                               # drift
        zeros,                               # zeros
        sl_fav,                              # sl_fav
        sl_old,                              # sl_old
        float(npts),                         # npts
        rel,                                 # sl_rel
    ]


def breakout_prob(feat):
    """Logistic probability from the 24 standardised features."""
    z = B
    for i in range(24):
        z += W[i] * (feat[i] - MU[i]) / SD[i]
    z = clamp(z, -30.0, 30.0)
    return 1.0 / (1.0 + math.exp(-z))


# ---------------------------------------------------------------------------
# Ranking and emission
# ---------------------------------------------------------------------------

def clean_games(games):
    """Normalise raw snapshot records once for scoring.

    Drops records without a string id or a numeric visits total, and
    turns each daily series into a list of non-negative numbers
    (missing series become 14 zeroes, negatives and non-numbers
    become 0). The original fields are kept alongside for features.
    """
    cleaned = []
    for game in games:
        if not isinstance(game, dict):
            continue
        gid = game.get("id")
        if not isinstance(gid, str):
            continue
        visits = game.get("visits")
        if not isinstance(visits, (int, float)) or isinstance(visits, bool):
            continue
        daily = game.get("daily_visits")
        if not isinstance(daily, list):
            daily = [0] * 14
        daily = [d if isinstance(d, (int, float)) and not isinstance(d, bool)
                 and d > 0 else 0 for d in daily]
        cleaned.append({
            "id": gid,
            "visits": visits,
            "_visits": visits,
            "_daily": daily,
            "favorites": game.get("favorites", 0),
            "avg_session_min": game.get("avg_session_min", 0.5),
            "days_since_release": game.get("days_since_release", 1),
        })
    return cleaned


def rank(snapshot):
    """Return the ranked shortlist of game ids for one snapshot."""
    games = snapshot.get("games")
    if not isinstance(games, list):
        return []

    cleaned = clean_games(games)

    drift = week_drift(cleaned)
    kind = week_kind(drift)
    if kind == "none":
        return []

    scored = []
    for game in cleaned:
        if game["_visits"] >= ELIGIBLE_VISITS:
            continue
        p = breakout_prob(features(game, drift))
        scored.append((p, game["id"]))
    # Highest probability first; exact ties break by id ascending.
    scored.sort(key=lambda item: (-item[0], item[1]))

    cap = CAP[kind]
    expected = min(EXPECTED[kind], MAX_PICKS)
    picks = []
    gain = 0.0
    for k, (p, gid) in enumerate(scored):
        if k >= cap or p < TAU:
            break
        g = 1.0 / math.log2(k + 2)
        d_now = discount(max(len(picks), expected))
        d_new = discount(max(len(picks) + 1, expected))
        if d_new != d_now:
            running = gain / d_now if d_now > 0 else 0.0
            if (gain + p * g) / d_new <= running:
                break
        picks.append(gid)
        gain += p * g
    return picks


# ---------------------------------------------------------------------------
# Input / output plumbing
# ---------------------------------------------------------------------------

def process_text(text):
    """Parse one snapshot's JSON text and return the ranked ids."""
    try:
        snapshot = json.loads(text)
    except (ValueError, TypeError):
        return []
    if not isinstance(snapshot, dict):
        return []
    try:
        return rank(snapshot)
    except Exception:
        # Never crash on a strange snapshot: an empty list is still
        # a valid answer and scores on a week with no breakouts.
        return []


def process_file(in_path, out_path):
    """Read one .in file, write its .out answer file."""
    try:
        with open(in_path, "r", encoding="utf-8") as fh:
            text = fh.read()
    except (OSError, UnicodeDecodeError):
        text = ""
    ranked = process_text(text)
    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    payload = json.dumps({"ranked": ranked})
    with open(out_path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(payload + "\n")
    os.chmod(out_path, 0o644)


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    in_files = []
    try:
        names = sorted(os.listdir(in_dir))
    except OSError:
        names = []
    for name in names:
        if name.endswith(".in"):
            in_files.append(os.path.join(in_dir, name))
    if not in_files:
        # Fallback: read a snapshot from stdin when no input file
        # was mounted (the grader always mounts one, this is a guard).
        text = sys.stdin.read()
        ranked = process_text(text)
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, "answer.out")
        with open(out_path, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps({"ranked": ranked}) + "\n")
        os.chmod(out_path, 0o644)
        return 0
    for in_path in in_files:
        stem = os.path.basename(in_path)[:-3]
        process_file(in_path, os.path.join(out_dir, stem + ".out"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
