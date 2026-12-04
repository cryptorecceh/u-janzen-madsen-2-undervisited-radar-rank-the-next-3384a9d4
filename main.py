#!/usr/bin/env python3
"""Undervisited Radar: offline logistic forecaster ranking Roblox breakouts.

Reads a snapshot (/input/<id>.in, one-line JSON) and writes /output/<id>.out
with {"ranked": [...]}: up to 10 undervisited games (visits < 25,000) most
likely to break out (reach 100,000 total visits within the next 30 days).

Method: a 24-feature logistic regression over each game's 14-day visit
history (level, log-linear growth slope and fit, recent-half slope, median
daily change, jump extremes, consistency, spike, favorites ratio, session
length, age, visits still needed, launch flags, platform drift, zeros and a
reliability weight), followed by a regime-aware emission rule. The platform
drift (median log-ratio of second-half to first-half daily visits across
ineligible games) classifies the week as none / quiet / normal / viral, which
sets how many breakouts to expect and how many picks to emit at most; an
expected-value rule stops emitting once an extra pick would dilute the
denominator more than its expected gain.

Pure standard library, deterministic, no network, no I/O besides the
input/output files.
"""

import json
import math
import os
import sys

# --------------------------------------------------------------------------
# Fitted logistic-regression parameters (fit on the 12 practice snapshots).
# Features, in order:
#   lvl, sl_w, r2_w, sl_r, r2_r, sl_m, cons, spike, maxjump, minjump,
#   fav, sess, age, old, need, new, young, newlvl, drift, zeros,
#   sl_fav, sl_old, npts, sl_rel
# --------------------------------------------------------------------------

MU = [
    1.970743, 0.008577, 0.393505, 0.007768, 0.36606, -0.005225,
    0.447677, 0.294425, 0.510343, -0.426935, -3.113842, 2.459892,
    3.572775, 0.434409, 4.971361, 0.095484, 0.127312, 0.320862,
    -0.003642, 2.068387, -0.002229, 0.006038, 11.931613, 0.894301,
]
SD = [
    0.738913, 0.067419, 0.337322, 0.084326, 0.314507, 0.091779,
    0.224214, 0.348567, 0.392623, 0.237226, 0.599943, 0.620091,
    1.581743, 0.495679, 0.031042, 0.293882, 0.333322, 0.855268,
    0.133482, 4.02776, 0.045355, 0.028701, 4.02776, 0.275983,
]
W = [
    0.387865, 0.893715, -0.050923, 0.011334, -0.026084, 0.369829,
    -0.10294, -0.144169, -0.143767, 0.322462, 0.335637, 0.295613,
    -0.346749, -0.049586, -0.443475, 0.037418, -0.056332, 0.304113,
    0.598604, -0.164166, 0.189489, -0.136978, 0.164166, -0.190415,
]
B = -4.842288

ELIGIBLE_MAX = 25000
BREAKOUT_TOTAL = 100000

# Regime cutoffs on drift (natural log) and per-regime emission settings.
# kind: (upper drift bound, expected breakouts, max picks)
_KINDS = (
    ("none", math.log(0.89), 0, 0),
    ("quiet", math.log(0.985), 3, 6),
    ("normal", math.log(1.10), 5, 8),
    ("viral", float("inf"), 10, 10),
)
PICK_FLOOR = 0.05


def _num(value, default=0.0):
    """Coerce an int/float/numeric-string to float; default on failure.

    ``default`` is returned as-is, so a caller may pass None to mean
    "missing" (used to skip a game whose visits field is absent).
    """
    if value is None:
        return default
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value.strip())
        except (TypeError, ValueError):
            return default
    return default


def _median(values):
    """Median of a non-empty list of floats; 0.0 when empty."""
    if not values:
        return 0.0
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return float(ordered[mid])
    return (ordered[mid - 1] + ordered[mid]) / 2.0


def _clip(value, low, high):
    return low if value < low else high if value > high else value


def _loglin_slope_r2(points):
    """Slope and R^2 of log(value) regressed on day index.

    ``points`` is a list of (index, value) with value > 0. Returns (0.0, 0.0)
    when fewer than three points are given.
    """
    if len(points) < 3:
        return 0.0, 0.0
    xs = [float(t) for t, _ in points]
    ys = [math.log(v) for _, v in points]
    n = len(points)
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx <= 0.0:
        return 0.0, 0.0
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    slope = sxy / sxx
    sst = sum((y - my) ** 2 for y in ys)
    if sst <= 0.0:
        return slope, 0.0
    ssr = sum((y - (my + slope * (x - mx))) ** 2 for x, y in zip(xs, ys))
    r2 = 1.0 - ssr / sst
    return slope, r2


def _clean_daily(raw):
    """Daily visits as a list of non-negative floats, any length."""
    if not isinstance(raw, (list, tuple)):
        return []
    out = []
    for v in raw:
        num = _num(v, 0.0)
        if num != num:  # NaN guard
            num = 0.0
        out.append(max(0.0, num))
    return out


def _half_sums(daily):
    """(first-half sum, second-half sum) split at floor(len/2)."""
    n = len(daily)
    cut = n // 2
    return sum(daily[:cut]), sum(daily[cut:])


def _platform_drift(games):
    """Median log-ratio of 2nd-half / 1st-half daily sums.

    Computed over ineligible games (visits >= 25,000); falls back to the
    eligible games, then to 0.0 when no game yields a usable ratio.
    """
    for pool in (
        [g for g in games if g["visits"] >= ELIGIBLE_MAX],
        [g for g in games if g["visits"] < ELIGIBLE_MAX],
    ):
        ratios = []
        for g in pool:
            first, second = _half_sums(g["daily"])
            if first > 0.0 and second > 0.0:
                ratios.append(math.log(second / first))
        if ratios:
            return _median(ratios)
    return 0.0


def _game_features(game, drift):
    """The 24 model features for one eligible game, in MU/SD/W order."""
    daily = game["daily"]
    n = len(daily)
    npts = float(sum(1 for v in daily if v > 0.0))
    zeros = float(sum(1 for v in daily if v == 0.0))

    # Level: median of the last three days (fewer when the series is short).
    last3 = _median(daily[-3:]) if daily else 0.0
    lvl = math.log10(max(1.0, last3))

    # Winsorized series for the log-linear fits.
    nonzero = [v for v in daily if v > 0.0]
    md = _median(nonzero)
    cap = 2.5 * md
    wins = [min(v, cap) for v in daily]
    pts = [(t, wins[t]) for t in range(n) if wins[t] > 0.0]
    sl_w, r2_w = _loglin_slope_r2(pts)

    # Second-half fit (positions from floor(n/2) onward).
    cut = n // 2
    pts_r = [(t, wins[t]) for t in range(cut, n) if wins[t] > 0.0]
    sl_r, r2_r = _loglin_slope_r2(pts_r)

    # Consecutive-day log changes over nonzero pairs.
    diffs = []
    for t in range(n - 1):
        if daily[t] > 0.0 and daily[t + 1] > 0.0:
            diffs.append(math.log(daily[t + 1] / daily[t]))
    sl_m = _median(diffs)
    maxjump = max(diffs) if diffs else 0.0
    minjump = min(diffs) if diffs else 0.0
    tail = diffs[-6:]
    cons = (sum(1 for d in tail if d > 0.0) / len(tail)) if tail else 0.0

    spike = math.log10(max(1.0, max(daily)) / max(1.0, md)) if daily else 0.0

    # Reliability weight: short histories earn their slopes more slowly.
    rel = min(1.0, max(0.0, (npts - 2.0) / 4.0))
    sl_w = _clip(sl_w * rel, -0.25, 0.35)
    sl_r = _clip(sl_r * rel, -0.25, 0.35)
    sl_m = _clip(sl_m * rel, -0.25, 0.35)
    maxjump = _clip(maxjump, -0.5, 1.5)
    minjump = _clip(minjump, -1.5, 0.5)

    visits = game["visits"]
    fav_ratio = _clip(game["favorites"] / visits, 0.002, 0.30) if visits > 0 else 0.002
    fav = math.log(fav_ratio)
    sess = math.log(max(0.5, game["session"]))
    age_days = game["age"]
    age = math.log(max(1.0, age_days))
    old = 1.0 if age_days > 40 else 0.0
    need = math.log10(max(1000.0, BREAKOUT_TOTAL - visits))
    new = 1.0 if age_days <= 3 else 0.0
    young = 1.0 if npts < 5 else 0.0
    newlvl = math.log10(max(1.0, daily[-1])) if (young and daily) else 0.0

    sl_fav = sl_w * (math.log(fav_ratio) + 2.8)
    sl_old = sl_w * old

    return [
        lvl, sl_w, r2_w, sl_r, r2_r, sl_m, cons, spike, maxjump, minjump,
        fav, sess, age, old, need, new, young, newlvl, drift, zeros,
        sl_fav, sl_old, npts, rel,
    ]


def _breakout_probability(features):
    """Logistic score from the standardised features."""
    z = B
    for i in range(len(W)):
        z += W[i] * (features[i] - MU[i]) / SD[i]
    z = _clip(z, -30.0, 30.0)
    return 1.0 / (1.0 + math.exp(-z))


def _weight_sum(terms):
    """Sum of 1/log2(i+1) for i = 1..terms (the checker's denominator)."""
    return sum(1.0 / math.log2(i + 1) for i in range(1, terms + 1))


def _classify(drift):
    """Regime of the week plus (expected breakouts, max picks)."""
    for _name, bound, expected, cap in _KINDS:
        if drift < bound:
            return expected, cap
    return 10, 10


def _parse_games(snapshot):
    """Coerced game dicts from a snapshot object (defensive)."""
    if not isinstance(snapshot, dict):
        return []
    raw_games = snapshot.get("games")
    if not isinstance(raw_games, list):
        return []
    games = []
    for raw in raw_games:
        if not isinstance(raw, dict):
            continue
        visits = _num(raw.get("visits"), None)
        if visits is None or visits != visits:
            continue
        games.append({
            "id": str(raw.get("id", "")),
            "visits": visits,
            "favorites": _num(raw.get("favorites"), 0.0),
            "session": _num(raw.get("avg_session_min"), 10.0),
            "age": _num(raw.get("days_since_release"), 30.0),
            "daily": _clean_daily(raw.get("daily_visits")),
        })
    return games


def rank_snapshot(snapshot):
    """Ranked list of game ids for one snapshot dict."""
    games = _parse_games(snapshot)
    if not games:
        return []
    drift = _platform_drift(games)
    expected, cap = _classify(drift)
    if cap == 0:
        return []

    scored = []
    for game in games:
        if not game["id"] or game["visits"] >= ELIGIBLE_MAX:
            continue
        feats = _game_features(game, drift)
        scored.append((_breakout_probability(feats), game["id"]))
    scored.sort(key=lambda item: (-item[0], item[1]))

    picks = []
    gained = 0.0  # expected-weight sum of the picks so far
    limit = min(expected, 10)
    for prob, gid in scored:
        if len(picks) >= cap or prob < PICK_FLOOR:
            break
        k = len(picks)
        g = 1.0 / math.log2(k + 2)
        denom_now = _weight_sum(max(k, limit))
        denom_new = _weight_sum(max(k + 1, limit))
        if denom_new != denom_now:
            if (gained + prob * g) / denom_new <= gained / denom_now:
                break
        picks.append(gid)
        gained += prob * g
    return picks


def _run_file(input_path, output_path):
    """Run one case file; malformed input still yields a valid empty list."""
    try:
        with open(input_path, "r", encoding="utf-8") as handle:
            snapshot = json.load(handle)
    except (OSError, ValueError):
        snapshot = None
    ranked = rank_snapshot(snapshot) if snapshot is not None else []
    with open(output_path, "w", encoding="utf-8") as handle:
        json.dump({"ranked": ranked}, handle)
        handle.write("\n")
    try:
        os.chmod(output_path, 0o644)
    except OSError:
        pass


def main():
    input_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    output_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    try:
        entries = sorted(
            name for name in os.listdir(input_dir) if name.endswith(".in")
        )
    except OSError:
        entries = []
    if entries:
        os.makedirs(output_dir, exist_ok=True)
        for name in entries:
            stem = name[:-3]
            _run_file(
                os.path.join(input_dir, name),
                os.path.join(output_dir, stem + ".out"),
            )
        return 0
    # Fallback: read one snapshot from stdin, answer on stdout.
    try:
        snapshot = json.load(sys.stdin)
    except ValueError:
        snapshot = None
    ranked = rank_snapshot(snapshot) if snapshot is not None else []
    json.dump({"ranked": ranked}, sys.stdout)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
