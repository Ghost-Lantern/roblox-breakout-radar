#!/usr/bin/env python3
"""Undervisited Radar: rank Roblox games most likely to pass 100k visits.

Reads one JSON snapshot (games with 14 daily visit counts) and writes a
ranked shortlist (at most 10) of eligible game ids (< 25,000 visits).

Method: for each game, estimate its daily growth with a winsorized
Theil-Sen slope on log daily visits and its current level from the median
of the last few active days; project the level 15 days out. Boost by
favorites share and session length (staying power), penalise one-day
spikes that decay. The number of picks adapts to the week's platform
drift: a week where the platform is flat and few games rise gets an empty
list (nothing broke out); a viral week gets the full 10.

Robustness: one malformed game record never sinks the run -- a game that
fails to analyse is skipped, and the rest still rank.
"""
import json
import math
import os
import statistics
import sys


def median(xs):
    return statistics.median(xs) if xs else 0.0


def theil_sen(xs, ys):
    slopes = []
    n = len(xs)
    for i in range(n):
        xi, yi = xs[i], ys[i]
        for j in range(i + 1, n):
            if xs[j] != xi:
                slopes.append((ys[j] - yi) / (xs[j] - xi))
    return median(slopes)


def analyse(g):
    d = g.get("daily_visits") or []
    v = g.get("visits", 0)
    f = g.get("favorites", 0)
    s = g.get("avg_session_min", 0.0)
    active = [x for x in d if x > 0]
    na = len(active)
    med = median(active)
    rate = median(active[-5:])
    if na >= 5:
        cap = 2.0 * med if med > 0 else float("inf")
        wvals = [min(x, cap) for x in active]
        ts = theil_sen(list(range(na)), [math.log(x + 1) for x in wvals])
        ts = max(-0.30, min(0.50, ts))
    elif na >= 3 and active[0] > 0 and active[-1] > 0:
        ts = math.log(active[-1] / active[0]) / max(1, na - 1)
        ts = max(0.0, min(0.10, ts))
    else:
        ts = 0.0
    maxv = max(active) if active else 0
    spike = maxv / med if med > 0 else 1.0
    imax = active.index(maxv) if active else 0
    after = active[imax + 1:]
    ret = (sum(after) / len(after)) / maxv if after and maxv > 0 else 1.0
    endr = active[-1] / maxv if maxv > 0 else 1.0
    return {
        "v": v, "fav": f / max(1, v), "sess": s, "na": na,
        "rate": rate, "ts": ts, "spike": spike, "ret": ret, "endr": endr,
    }


# Composite score: projected level (log) plus engagement, minus
# spike/decay penalties for one-day surges that do not hold.
def score(a):
    proj = a["rate"] * math.exp(a["ts"] * 15.0)
    sc = math.log(max(proj, 1.0))
    sc += 0.3 * math.log(max(a["fav"], 0.005) / 0.05)
    sc += 0.3 * math.log(max(a["sess"], 1.0) / 13.0)
    if a["na"] >= 5:
        sp = max(0.0, math.log(max(a["spike"], 1.0)) - math.log(4.0))
        sc -= 0.5 * sp * (1.0 - a["ret"])
        if a["endr"] < 0.5:
            sc -= 1.0 * (0.5 - a["endr"]) * 4.0
    return sc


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
    med = median(ratios)
    frac = sum(1 for r in ratios if r > 1.0) / max(1, len(ratios))
    return med, frac


def rank(snap):
    games = snap.get("games", [])
    elig = [g for g in games
            if isinstance(g, dict) and g.get("visits", 0) < 25000]
    if not elig:
        return []
    med, frac = week_signals(games)
    if med < 0.95 and frac < 0.415:
        return []
    if frac >= 0.75:
        k = 10
    elif frac >= 0.55:
        k = 7
    else:
        k = 4
    scored = []
    for g in elig:
        try:
            sc = score(analyse(g))
        except Exception:
            continue
        gid = g.get("id")
        if gid is not None:
            scored.append((sc, gid))
    scored.sort(reverse=True)
    return [gid for _, gid in scored[:k]]


def read_input():
    """Grader: <input dir>/<id>.in -> <output dir>/<id>.out.

    The mount paths come from MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR
    (in a container they are /input and /output; the local process
    driver points them at host temp dirs). Fallback: stdin/stdout.
    """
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
