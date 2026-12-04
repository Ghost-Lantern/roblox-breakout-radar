import glob
import json
import math
import os
import statistics
import sys

MEANS = [4.653861, 0.006231, -3.113448, 2.459892, 8.059432, 3.572775, 0.157419, 1.520381, 0.447677, 3.50278, 0.719861, 0.677333, -3.14802, 11.931613]
SDS = [1.55835, 0.059031, 0.598204, 0.620091, 1.316321, 1.581743, 0.364196, 2.663159, 0.224214, 6.574814, 0.207242, 0.269529, 1.215739, 4.02776]
W = [0.475069, 1.209585, 0.587601, 0.351003, 0.149821, -0.167956, 0.393942, -0.064116, 0.084097, -0.384977, 0.015478, 0.66548, 0.864935, 0.16022]
BIAS = -5.997549
# THRESH 0.30 validated on practice: 0.25 dropped DCG 9.39 -> 9.26 (extra picks dilute).
THRESH = 0.30

def features(g):
    visits = g['visits']
    fav = g['favorites']
    sess = g['avg_session_min']
    age = g['days_since_release']
    daily = g['daily_visits']
    n = min(14, age)
    window = daily[-n:] if n > 0 else []
    active = [x for x in window if x > 0]
    na = len(active)
    tail = active[-5:]
    rate = statistics.median(tail) if tail else 0.0
    log_rate = math.log(max(rate, 1.0))
    ts = 0.0
    if na >= 5:
        med = statistics.median(active)
        cap = 2.0 * med
        logs = [math.log(min(v, cap)) for v in active]
        slopes = []
        for i in range(len(logs)):
            li = logs[i]
            for j in range(i + 1, len(logs)):
                slopes.append((logs[j] - li) / (j - i))
        ts = statistics.median(slopes)
        if ts > 0.50:
            ts = 0.50
        elif ts < -0.30:
            ts = -0.30
    elif na >= 3:
        if active[0] > 0 and active[-1] > 0:
            med = statistics.median(active)
            cap = 2.0 * med
            first = min(active[0], cap)
            last = min(active[-1], cap)
            slope = (math.log(last) - math.log(first)) / (na - 1)
            if slope > 0.10:
                slope = 0.10
            elif slope < 0.0:
                slope = 0.0
            ts = slope
    ts_m = ts if age >= 7 else 0.0
    log_fav = math.log(max(fav / max(visits, 1), 0.005))
    log_sess = math.log(max(sess, 1.0))
    log_visits = math.log(max(visits, 1))
    log_age = math.log(max(age, 1))
    is_new = 1.0 if age < 7 else 0.0
    if na >= 2:
        srt = sorted(active, reverse=True)
        max2_ratio = srt[0] / srt[1] if srt[1] > 0 else 1.0
    else:
        max2_ratio = 1.0
    if len(window) >= 2:
        pairs = window[-7:]
        ups = 0
        for i in range(len(pairs) - 1):
            if pairs[i + 1] > pairs[i]:
                ups += 1
        up_frac = ups / (len(pairs) - 1)
    else:
        up_frac = 0.0
    if na > 0:
        med = statistics.median(active)
        spike = max(active) / med if med > 0 else 1.0
    else:
        spike = 1.0
    if window:
        mxv = max(window)
        if mxv > 0:
            idx = window.index(mxv)
            after = window[idx + 1:]
            if after:
                ret = (sum(after) / len(after)) / mxv
            else:
                ret = 1.0
        else:
            ret = 1.0
    else:
        ret = 1.0
    if na > 0:
        mx = max(active)
        endr = active[-1] / mx if mx > 0 else 1.0
    else:
        endr = 1.0
    denom = (100000 - visits) / 30.0
    pace = rate / denom if denom > 0 else rate
    log_pace = math.log(max(pace, 0.01))
    return [log_rate, ts_m, log_fav, log_sess, log_visits, log_age,
            is_new, max2_ratio, up_frac, spike, ret, endr, log_pace, float(na)]

def week_gate(games):
    ratios = []
    for g in games:
        d = g['daily_visits']
        first = sum(d[:7])
        if first <= 0:
            continue
        ratios.append(sum(d[7:14]) / first)
    if len(ratios) < 20:
        return False
    med = statistics.median(ratios)
    frac = sum(1 for r in ratios if r > 1.0) / len(ratios)
    return med < 0.95 and frac < 0.415

def sigmoid(z):
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)

def rank_snapshot(snap):
    games = snap.get('games', [])
    elig = []
    for g in games:
        try:
            if isinstance(g, dict) and g.get('visits', 0) < 25000:
                elig.append(g)
        except Exception:
            continue
    if not elig:
        return []
    if week_gate(elig):
        return []
    scored = []
    for g in elig:
        try:
            x = features(g)
            z = BIAS
            for j in range(14):
                z += W[j] * (x[j] - MEANS[j]) / SDS[j]
            p = sigmoid(z)
            gid = g.get('id')
            if gid is not None:
                scored.append((p, gid))
        except Exception:
            continue
    scored.sort(reverse=True)
    return [gid for pr, gid in scored if pr >= THRESH][:10]

def main():
    in_dir = os.environ.get('MAKEFUN_INPUT_DIR')
    if not in_dir and os.path.isdir('/input'):
        in_dir = '/input'
    out_dir = os.environ.get('MAKEFUN_OUTPUT_DIR')
    if not out_dir and os.path.isdir('/output'):
        out_dir = '/output'
    in_paths = []
    if in_dir:
        in_paths = sorted(glob.glob(os.path.join(in_dir, '*.in')))
    if in_paths:
        for path in in_paths:
            cid = os.path.splitext(os.path.basename(path))[0]
            try:
                with open(path, 'r', encoding='utf-8') as f:
                    snap = json.load(f)
                picks = rank_snapshot(snap)
            except Exception:
                picks = []
            if out_dir:
                os.makedirs(out_dir, exist_ok=True)
                with open(os.path.join(out_dir, cid + '.out'), 'w', encoding='utf-8') as f:
                    json.dump({'ranked': picks}, f)
            else:
                print(json.dumps({'ranked': picks}))
    else:
        try:
            snap = json.loads(sys.stdin.read())
            picks = rank_snapshot(snap)
        except Exception:
            picks = []
        print(json.dumps({'ranked': picks}))

if __name__ == '__main__':
    main()
