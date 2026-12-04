#!/usr/bin/env python3
"""Undervisited Radar v2: rank Roblox games most likely to pass 100k visits.

Reads one JSON snapshot and writes a ranked shortlist (at most 10) of
eligible game ids (< 25,000 visits).

Method: a regularized logistic regression fitted on the 12 practice
snapshots' outcomes, over 14 features (level, trend, engagement,
peak-shape / spike-vs-sustained signals, pace-to-100k). Weights are
embedded as literals below (stdlib only; no training at grade time).
Output length k is the count of games whose breakout probability is
at least 0.30 (capped at 10): a probability threshold beat the
DCG-optimal-k rule on both in-sample and 3-fold week checks.
Very young games (age < 7) are scored on level, not slope.
A week gate returns an empty list when the platform signals
say nothing broke out.

Robustness: one malformed game record never sinks the run.
"""
import json
import math
import os
import statistics
import sys

FEATS = ["log_rate", "ts_m", "log_fav", "log_sess", "log_visits", "log_age",
         "is_new", "max2_ratio", "up_frac", "spike", "ret", "endr",
         "log_pace", "na"]

# ---- WEIGHTS: fitted by fit2.py on the 12 practice snapshots. ----
MU = {
    "log_rate": 4.653861,
    "ts_m": 0.006003,
    "log_fav": -3.113448,
    "log_sess": 2.459892,
    "log_visits": 8.059432,
    "log_age": 3.572775,
    "is_new": 0.157419,
    "max2_ratio": 1.520381,
    "up_frac": 0.447677,
    "spike": 3.502780,
    "ret": 0.719861,
    "endr": 0.677333,
    "log_pace": -3.148020,
    "na": 11.931613,
}
SD = {
    "log_rate": 1.558350,
    "ts_m": 0.058076,
    "log_fav": 0.598204,
    "log_sess": 0.620091,
    "log_visits": 1.316321,
    "log_age": 1.581743,
    "is_new": 0.364196,
    "max2_ratio": 2.663159,
    "up_frac": 0.224214,
    "spike": 6.574814,
    "ret": 0.207242,
    "endr": 0.269529,
    "log_pace": 1.215739,
    "na": 4.027760,
}
W = [0.494755, 1.133852, 0.549624, 0.346109, 0.163146, -0.187985, 0.316884, -0.076259, 0.101198, -0.308564, 0.104297, 0.572613, 0.766866, 0.105212]
B = -5.839892

# Output-length policy: keep every game whose breakout probability is
# at least this threshold (at most 10). Measured better than the
# DCG-optimal-k rule on in-sample (12/13, DCG 9.34 vs 11/13, 9.14)
# and on 3-fold week checks (DCG 8.03 vs 7.64).
PROB_THRESHOLD = 0.30


def theil_sen(xs, ys):
    slopes = []
    n = len(xs)
    for i in range(n):
        for j in range(i + 1, n):
            if xs[j] != xs[i]:
                slopes.append((ys[j] - ys[i]) / (xs[j] - xs[i]))
    return statistics.median(slopes) if slopes else 0.0


def feats(g):
    d = g.get("daily_visits") or []
    v = g.get("visits", 0)
    f = g.get("favorites", 0)
    s = g.get("avg_session_min", 0.0)
    age = g.get("days_since_release", 1)
    n = max(1, min(14, age))
    t = d[-n:] if d else []
    active = [x for x in t if x > 0]
    na = len(active)
    med_all = statistics.median(active) if active else 0.0
    rate = statistics.median(active[-5:]) if active else 0.0
    if na >= 5:
        cap = 2.0 * med_all if med_all > 0 else float("inf")
        wvals = [min(x, cap) for x in active]
        xs = list(range(na))
        ys = [math.log(x + 1) for x in wvals]
        ts = theil_sen(xs, ys)
        ts = max(-0.30, min(0.50, ts))
    elif na >= 3 and active[0] > 0 and active[-1] > 0:
        ts = math.log(active[-1] / active[0]) / max(1, na - 1)
        ts = max(0.0, min(0.10, ts))
    else:
        ts = 0.0
    ts_m = ts if age >= 7 else 0.0
    maxv = max(active) if active else 0
    srt = sorted(active, reverse=True)
    max2 = srt[1] if len(srt) >= 2 else maxv
    max2_ratio = (maxv / max2) if max2 > 0 else 1.0
    spike = (maxv / med_all) if med_all > 0 else 1.0
    imax = active.index(maxv) if active else 0
    after = active[imax + 1:]
    ret = (sum(after) / len(after)) / maxv if after and maxv > 0 else 1.0
    endr = (active[-1] / maxv) if maxv > 0 else 1.0
    pairs = [(t[i], t[i + 1]) for i in range(max(0, len(t) - 7), len(t) - 1)] if len(t) >= 2 else []
    up_frac = (sum(1 for a, b in pairs if b > a) / len(pairs)) if pairs else 0.0
    fav = f / max(1, v)
    need = (100000 - v) / 30.0
    pace = rate / need if need > 0 else 0.0
    return {
        "log_rate": math.log(max(rate, 1.0)),
        "ts_m": ts_m,
        "log_fav": math.log(max(fav, 0.005)),
        "log_sess": math.log(max(s, 1.0)),
        "log_visits": math.log(max(v, 1.0)),
        "log_age": math.log(max(age, 1)),
        "is_new": 1.0 if age < 7 else 0.0,
        "max2_ratio": max2_ratio,
        "up_frac": up_frac,
        "spike": spike,
        "ret": ret,
        "endr": endr,
        "log_pace": math.log(max(pace, 0.01)),
        "na": float(na),
    }


def prob(f):
    z = B
    for k, w in zip(FEATS, W):
        z += w * (f[k] - MU[k]) / SD[k]
    z = max(-30.0, min(30.0, z))
    return 1.0 / (1.0 + math.exp(-z))


def choose_k(probs):
    return min(10, sum(1 for p in probs if p >= PROB_THRESHOLD))


def week_signals(games):
    ratios = []
    for g in games:
        if not isinstance(g, dict):
            continue
        if g.get("visits", 0) >= 25000:
            continue
        d = g.get("daily_visits") or []
        h = len(d) // 2
        p = sum(d[:h])
        if p > 0:
            ratios.append(sum(d[h:]) / p)
    med = statistics.median(ratios) if ratios else 0.0
    frac = sum(1 for r in ratios if r > 1.0) / max(1, len(ratios))
    return med, frac


def rank(snap):
    games = snap.get("games", [])
    elig = [g for g in games
            if isinstance(g, dict) and g.get("visits", 0) < 25000]
    if not elig:
        return []
    if len(elig) == 1:
        return [elig[0].get("id")]
    med, frac = week_signals(games)
    if med < 0.95 and frac < 0.415:
        return []
    scored = []
    for g in elig:
        try:
            p = prob(feats(g))
        except Exception:
            continue
        gid = g.get("id")
        if gid is not None:
            scored.append((p, gid))
    scored.sort(reverse=True)
    probs = [p for p, _ in scored]
    k = choose_k(probs)
    return [gid for _, gid in scored[:k]] if k > 0 else []


def read_input():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    if os.path.isdir(in_dir):
        for name in sorted(os.listdir(in_dir)):
            if name.endswith(".in"):
                with open(os.path.join(in_dir, name), "rb") as fh:
                    raw = fh.read()
                return raw, name[:-3]
    raw = sys.stdin.buffer.read()
    return raw, None


def main():
    raw, cid = read_input()
    try:
        snap = json.loads(raw.decode("utf-8-sig"))
    except Exception:
        snap = {"games": []}
    picks = rank(snap)
    out = json.dumps({"ranked": picks}, separators=(",", ":")).encode()
    if cid is not None:
        out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, cid + ".out"), "wb") as fh:
            fh.write(out)
    else:
        sys.stdout.buffer.write(out + b"\n")


if __name__ == "__main__":
    main()
