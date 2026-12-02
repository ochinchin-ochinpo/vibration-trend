#!/usr/bin/env python3
"""Vibration Trend Classification and Onset Estimation.

Reads one JSON line per .in file in MAKEFUN_INPUT_DIR (default /input):
{"timestamps": [...], "values": [...]} and writes {"label", "onset_time"}
to the matching .out file in MAKEFUN_OUTPUT_DIR (default /output).

Pure Python 3.13 standard library. No network, no files outside the repo.

Method
------
1. Separate low inactive ("floor") readings from active ones by the
   largest gap in log space among the low readings, capped at 0.25
   absolute so a genuine low operating level is never called floor.
2. Drop isolated glitches (a reading >3x / <1/3x its neighbours).
3. Rules A (fewer than 15 active readings) and B (active span < 14 days)
   -> insufficient_data.
4. Spike detector: a sustained multi-day elevation (rolling median peak
   >= 1.5x the early baseline) that recovers toward baseline.
5. One change-point split (maximising between-segment variance) with a
   significance test -> step / sustained rise, or no change.
6. Tail departures that cannot be confirmed -> rule C / insufficient_data.
7. Onset by a local linear fit around the first 1.15x crossing,
   extrapolated back to the baseline (exact for linear ramps and rises).
"""
import json
import math
import os
import sys

LOG115 = math.log(1.15)
LOG112 = math.log(1.12)


def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    m = n // 2
    if n % 2:
        return s[m]
    return 0.5 * (s[m - 1] + s[m])


def rolling_median(vals, w=5):
    n = len(vals)
    half = w // 2
    out = []
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        out.append(median(vals[lo:hi]))
    return out


def detect_floor(values):
    """True where the reading is a low inactive (floor) reading."""
    n = len(values)
    if n < 4:
        return [False] * n
    logs = [math.log10(v) if v > 0 else -12.0 for v in values]
    order = sorted(range(n), key=lambda i: logs[i])
    slog = [logs[i] for i in order]
    cands = []
    upper = max(3, int(0.95 * n))
    for j in range(3, min(upper, n)):
        cands.append((slog[j] - slog[j - 1], j))
    cands.sort(reverse=True)
    for gap, j in cands:
        if gap < 0.18:  # ~1.5x; smaller gaps are noise, not a floor
            break
        # robust spread of the low cluster (5th-95th percentile), so one
        # extreme glitch reading cannot veto the split
        lo_i = slog[int(0.05 * (j - 1))]
        hi_i = slog[int(0.95 * (j - 1))]
        if hi_i - lo_i > 1.0:
            continue
        # a compound low cluster (floor + a whole lower level inside it,
        # e.g. a step's pre-change level) has a big gap of its own: skip
        # it and let the inner gap be considered instead
        inner = max((slog[k] - slog[k - 1] for k in range(2, j)), default=0.0)
        if inner >= max(0.3, 0.5 * gap):
            continue
        mid = 0.5 * (slog[j - 1] + slog[j])
        thr = min(10.0 ** mid, 0.25)
        is_floor = [v < thr for v in values]
        if sum(is_floor) < 1:
            continue
        return is_floor
    return [False] * n


def detect_glitches(vals):
    """Isolated readings far from their neighbours."""
    n = len(vals)
    out = [False] * n
    for i in range(n):
        neigh = [vals[k] for k in (i - 2, i - 1, i + 1, i + 2)
                 if 0 <= k < n]
        if len(neigh) < 2:
            continue
        med = median(neigh)
        if med <= 0:
            continue
        if vals[i] > 3.0 * med or vals[i] < med / 3.0:
            out[i] = True
    return out


def best_split(y):
    """Best single split of log values y by between-segment variance
    (binary segmentation). before >= 6, after >= 7 readings.
    Returns (index, mean_diff, se) or None. O(n) via prefix sums."""
    n = len(y)
    if n < 13:
        return None
    pref = [0.0] * (n + 1)
    pref2 = [0.0] * (n + 1)
    for i, v in enumerate(y):
        pref[i + 1] = pref[i] + v
        pref2[i + 1] = pref2[i] + v * v
    total = pref[n]
    mean_all = total / n
    best = None
    for s in range(6, n - 6):  # after >= 7
        n1, n2 = s, n - s
        m1 = pref[s] / n1
        m2 = (total - pref[s]) / n2
        score = n1 * (m1 - mean_all) ** 2 + n2 * (m2 - mean_all) ** 2
        if best is None or score > best[0]:
            v1 = max(pref2[s] / n1 - m1 * m1, 0.0)
            v2 = max((pref2[n] - pref2[s]) / n2 - m2 * m2, 0.0)
            se = math.sqrt(v1 / n1 + v2 / n2)
            best = (score, s, m2 - m1, se)
    if best is None:
        return None
    return best[1], best[2], best[3]


def ols(xs, ys):
    """Slope, intercept, standard error of slope for y ~ a + b*x."""
    n = len(xs)
    if n < 3:
        return 0.0, (ys[0] if ys else 0.0), 1e9
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx <= 0:
        return 0.0, my, 1e9
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    b = sxy / sxx
    a = my - b * mx
    resid = [y - (a + b * x) for x, y in zip(xs, ys)]
    s2 = sum(r * r for r in resid) / max(n - 2, 1)
    se = math.sqrt(s2 / sxx) if s2 > 0 else 0.0
    return b, a, se


def find_onset(ct, cv, base, split_idx):
    """Onset of the change at split_idx. Two estimators, both erring late,
    so the earlier one wins:
    - walk back from the split while the 7-reading median stays above
      1.08x baseline (two consecutive dips below end the walk);
    - a local linear fit on the nine readings after the split,
      extrapolated back to the baseline (exact for linear ramps and
      rises; used only when its slope is significant and the readings
      really rise across the window, so a flat plateau cannot drag the
      estimate absurdly early)."""
    m = len(ct)
    if m < 10 or base <= 0:
        return ct[split_idx] if 0 <= split_idx < m else ct[-1]
    s = min(max(split_idx, 0), m - 1)
    sm7 = rolling_median(cv, 7)
    # walk-back threshold adapts to how noisy the baseline is: the band
    # must contain ordinary baseline readings, or the walk runs back
    # through noise long before the change. sigma from the first quarter
    # of readings (robust MAD); the 7-reading median shrinks the scatter
    # by ~sqrt(7), which the threshold accounts for.
    k0 = max(8, m // 4)
    pre_logs = [math.log(v) if v > 0 else 0.0 for v in cv[:k0]]
    med0 = median(pre_logs)
    sig = max(0.03, 1.4826 * median([abs(x - med0) for x in pre_logs]))
    thr = base * math.exp(max(0.08, 2.5 * sig / math.sqrt(7)))
    j = s
    below = 0
    while j > 0:
        if sm7[j - 1] <= thr:
            below += 1
            if below >= 2:
                break
        else:
            below = 0
        j -= 1
    onset_w = ct[j]
    hi = min(m, s + 9)
    if hi - s >= 6:
        b, a, se = ols(ct[s:hi], cv[s:hi])
        span = ct[hi - 1] - ct[s]
        if b > 0 and b > 2.0 * max(se, 1e-9) and b * span >= 0.08 * base:
            onset = (base - a) / b
            if ct[s] - 14.0 <= onset <= ct[s]:
                return min(onset, onset_w)
    return onset_w


def classify(ts, vs):
    n = len(ts)
    if n == 0:
        return "insufficient_data", None
    # --- 1. floor / active separation -------------------------------
    is_floor = detect_floor(vs)
    act_t = [t for t, f in zip(ts, is_floor) if not f]
    act_v = [v for v, f in zip(vs, is_floor) if not f]
    # --- rules A and B (glitches count as active readings) ---------
    if len(act_t) < 15:
        return "insufficient_data", None
    if act_t[-1] - act_t[0] < 14.0:
        return "insufficient_data", None
    # --- glitch removal (timestamps kept for rule C) ---------------
    gl = detect_glitches(act_v)
    ct = [t for t, g in zip(act_t, gl) if not g]
    cv = [v for v, g in zip(act_v, gl) if not g]
    if len(ct) < 10:
        return "insufficient_data", None
    m = len(ct)
    y = [math.log(v) if v > 0 else math.log(1e-9) for v in cv]

    # early baseline: median of the first quarter of clean readings
    q = max(6, m // 4)
    base0 = median(cv[:q])

    # --- 2. spike detector ------------------------------------------
    sm5 = rolling_median(cv, 5)
    peak_i = max(range(m), key=lambda i: sm5[i])
    peak = sm5[peak_i]
    if base0 > 0 and peak >= base0 * 1.5 and 6 <= peak_i <= m - 8:
        # sustained multi-day elevation?
        lo = peak_i
        while lo - 1 >= 0 and sm5[lo - 1] > base0 * 1.3:
            lo -= 1
        hi = peak_i
        while hi + 1 < m and sm5[hi + 1] > base0 * 1.3:
            hi += 1
        run_len = hi - lo + 1
        run_span = ct[hi] - ct[lo] if run_len else 0.0
        late = median(cv[-max(6, m // 4):])
        # the peak must stand out from everything before it (a recurring
        # high operating level or a noisy stretch is not a spike) and the
        # run itself must be elevated on the whole, not one lucky window
        pre_sm = sorted(sm5[:lo]) if lo > 0 else [base0]
        pre_p90 = pre_sm[min(len(pre_sm) - 1, int(0.9 * len(pre_sm)))]
        run_med = median(cv[lo:hi + 1])
        rises_to_peak = peak_i - lo >= max(1, run_len // 4)
        recovered = late <= base0 * 1.45 and peak >= late * 1.35
        pre_ok = lo >= 6 and ct[lo - 1] - ct[0] >= 10.0
        post_ok = (m - lo) >= 7 and (ct[-1] - ct[lo]) >= 14.0
        # a real spike is a contiguous block of elevated readings; a
        # recurring operating level scatters its high readings, so a few
        # of them can line up by chance -- demand most of the run high
        above = sum(1 for v in cv[lo:hi + 1] if v > base0 * 1.3)
        if run_len >= 3 and run_span >= 2.0 and rises_to_peak \
                and recovered and pre_ok and post_ok \
                and peak >= 1.4 * pre_p90 and run_med >= base0 * 1.35 \
                and above >= 4 and above >= 0.7 * run_len:
            return "spike_recovery", find_onset(ct, cv, base0, lo)

    # --- 3. change-point split ---------------------------------------
    sp = best_split(y)
    if sp is not None:
        s, diff, se = sp
        med_diff = median(y[s:]) - median(y[:s])
        if abs(diff) >= LOG115 and abs(diff) >= 4.0 * max(se, 1e-6) \
                and abs(med_diff) >= LOG112:
            pre_n, post_n = s, m - s
            pre_span = ct[s - 1] - ct[0]
            post_span = ct[-1] - ct[s]
            base = median(cv[:s])
            post_med = median(cv[s:])
            # recurring operating level: the post level already occurred
            # often before the split -> not a new change
            frac = 0.0
            if post_med > 0 and pre_n:
                frac = sum(1 for v in cv[:s] if v >= 0.9 * post_med) / pre_n
            if frac >= 0.25:
                return "no_change", None
            if pre_n < 6 or pre_span < 10.0:
                return "no_change", None
            if post_n < 7 or post_span < 14.0:
                return tail_verdict(ct, cv, base, s)
            return classify_change(ct, cv, base, s)

    # --- 4. no significant split: check the tail (rule C) ------------
    return tail_check(ct, cv)


def tail_verdict(ct, cv, base, s):
    """A significant split exists but the post-onset group cannot confirm
    a change. Tail departure -> insufficient_data; transient / return to
    an earlier regime -> no_change."""
    tail = cv[s:]
    if not tail:
        return "no_change", None
    tail_med = median(tail)
    if tail_med < base * 1.2:
        return "no_change", None
    if cv[-1] < base * 1.15:  # decayed back: restart transient
        return "no_change", None
    frac = sum(1 for v in cv[:s] if v >= 0.9 * tail_med) / max(s, 1)
    if frac >= 0.25:
        return "no_change", None
    return "insufficient_data", None


def tail_check(ct, cv):
    """No significant split. A clear upward departure in the last 2-5
    clean readings is rule C (insufficient_data) unless it decayed back
    (transient) or matches an earlier regime (return)."""
    m = len(ct)
    for k in range(5, 1, -1):
        if m - k < 6:
            continue
        base = median(cv[:m - k])
        if base <= 0:
            continue
        tail = cv[m - k:]
        if median(tail) <= base * 1.25:
            continue
        if sum(1 for v in tail if v > base * 1.2) < k - 1:
            continue
        if cv[-1] < base * 1.15:  # decayed back
            return "no_change", None
        frac = sum(1 for v in cv[:m - k] if v >= 0.9 * median(tail)) / max(m - k, 1)
        if frac >= 0.25:
            return "no_change", None
        return "insufficient_data", None
    return "no_change", None


def classify_change(ct, cv, base, s):
    """Confirmed change. Shape it: spike (already screened), rise, step."""
    m = len(ct)
    post = cv[s:]
    third = max(1, len(post) // 3)
    early = median(post[:third])
    late = median(post[-third:])
    sm = rolling_median(post, 5)
    peak = max(sm) if sm else late
    # spike missed by the peak detector (e.g. late peak): peak well above
    # baseline, late level recovered most of the way
    if base > 0 and peak >= base * 1.5 and (late - base) <= 0.5 * (peak - base) \
            and peak >= late * 1.4:
        return "spike_recovery", find_onset(ct, cv, base, s)
    # sustained rise: split the post segment into terciles by reading
    # count. A rise keeps climbing (late tercile above the middle one);
    # a step's ramp is done by the middle tercile, so its last two
    # terciles agree. (Count-based, not time-based: sparse sampling can
    # leave a time tercile nearly empty.)
    post_t = ct[s:]
    post_y = [math.log(v) if v > 0 else 0.0 for v in post]
    npost = len(post)
    third = max(1, npost // 3)
    terc = [post_y[:third], post_y[third:2 * third], post_y[2 * third:]]
    if all(len(x) >= 2 for x in terc):
        m1, m2, m3 = (median(x) for x in terc)
        if m3 - m1 >= math.log(1.20) and m3 - m2 >= 0.05:
            return "sustained_rise", find_onset(ct, cv, base, s)
    return "step_stable", find_onset(ct, cv, base, s)


def process(inp_path, out_path):
    with open(inp_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    ts = data["timestamps"]
    vs = data["values"]
    label, onset = classify(ts, vs)
    if label in ("sustained_rise", "step_stable", "spike_recovery"):
        if onset is None:
            onset = ts[0]
        onset = min(max(float(onset), float(ts[0])), float(ts[-1]))
    else:
        onset = None
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(json.dumps({"label": label, "onset_time": onset}) + "\n")


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    names = sorted(fn for fn in os.listdir(in_dir) if fn.endswith(".in"))
    if not names:
        sys.stderr.write("no .in files in %s\n" % in_dir)
        return 1
    for fn in names:
        stem = fn[:-3]
        process(os.path.join(in_dir, fn), os.path.join(out_dir, stem + ".out"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
