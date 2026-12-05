"""Vibration trend classification and onset estimation.

Reads one JSON line per case from MAKEFUN_INPUT_DIR and writes
{"label", "onset_time"} to the matching .out file in MAKEFUN_OUTPUT_DIR.
Python 3.13, standard library only.

Approach: work in log amplitude. Low inactive floor readings are peeled
off first, isolated glitches are dropped, then a centred median filter
smooths away daily/weekly cycles without ever reaching across a long
sampling gap. The baseline is a low percentile of the smoothed series
over the first part of the span. Departures from that baseline are
grouped into segments; a segment that lasts to the end is a rise or a
step, a segment that returns to baseline is a spike, and the brief's
rules A, B and C plus the confirmation counts decide insufficient_data.
Onset is the foot of the smoothed departure, taken as the midpoint of
the bracketing pair when the change falls inside a gap.
"""

import json
import math
import os
import statistics

MEDIAN = statistics.median


def _spread(vals, centre):
    return MEDIAN([abs(x - centre) for x in vals]) if vals else 0.0


def _median_smooth(times, logs, half=5, gap_cap=10.0):
    """Centred median filter; a window never spans a gap over gap_cap."""
    n = len(logs)
    out = []
    for i in range(n):
        near = [logs[j] for j in range(max(0, i - half), min(n, i + half + 1))
                if abs(times[j] - times[i]) <= gap_cap]
        if len(near) < 3:
            near = logs[max(0, i - half):min(n, i + half + 1)]
        out.append(MEDIAN(near))
    return out


def _active_indices(times, vals):
    """Drop low floor readings: a low cluster split from the rest by a
    large log gap, whose median is far below the upper median, and which
    is either scattered through the active regime or extremely low."""
    cur = list(range(len(vals)))
    for _ in range(3):
        if len(cur) < 8:
            break
        ordered = sorted(vals[i] for i in cur)
        widest = None
        for a, b in zip(ordered, ordered[1:]):
            gap = math.log(b / a) if a > 0 else 0.0
            if widest is None or gap > widest[0]:
                widest = (gap, a, b)
        if widest is None or widest[0] < 0.40:
            break
        _, low_edge, high_edge = widest
        low = [i for i in cur if vals[i] <= low_edge]
        high = [i for i in cur if vals[i] >= high_edge]
        if len(low) < 2 or len(high) < 5:
            break
        low_med = MEDIAN([vals[i] for i in low])
        high_med = MEDIAN([vals[i] for i in high])
        if low_med > 0.35 * high_med:
            break
        high_times = sorted(times[i] for i in high)
        established = high_times[min(2, len(high_times) - 1)]
        late_low = [i for i in low if times[i] > established + 10.0]
        scattered = (len(late_low) >= 3 and
                     max(times[i] for i in late_low) -
                     min(times[i] for i in late_low) > 7.0)
        low_range = math.log(max(vals[i] for i in low) /
                             max(min(vals[i] for i in low), 1e-12))
        if scattered or low_med < 0.12 * high_med or \
                (low_range < 1.0 and low_med < 0.2 * high_med):
            cur = high
        else:
            break
    return cur


def _glitch_mask(times, logs):
    """True for readings to keep; isolated points far from their
    neighbours (whose neighbours agree with each other) are glitches."""
    n = len(logs)
    keep = [True] * n
    for i in range(n):
        near = [logs[j] for j in range(max(0, i - 3), min(n, i + 4)) if j != i]
        if len(near) < 3:
            continue
        centre = MEDIAN(near)
        dev = _spread(near, centre)
        if abs(logs[i] - centre) > max(0.7, 6.0 * max(dev, 0.05)) and dev < 0.35:
            keep[i] = False
    return keep


def _segments(times, smoothed, base, delta):
    """Runs of smoothed values above base+delta, merging gaps of at most
    two indices, never joining across a sampling gap over 10 days."""
    above = [s > base + delta for s in smoothed]
    runs = []
    i = 0
    n = len(smoothed)
    while i < n:
        if not above[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and times[j + 1] - times[j] <= 10.0 and (
                above[j + 1] or (j + 2 < n and above[j + 2] and
                                 times[j + 2] - times[j] <= 10.0)):
            j += 1
        while j > i and not above[j]:
            j -= 1
        runs.append((i, j))
        i = j + 1
    return runs


def _onset(times, smoothed, base, delta, start):
    """Walk back from a segment start while the smoothed level stays
    clearly above baseline; return the midpoint of the bracketing pair."""
    k = start
    while k > 0 and smoothed[k - 1] > base + 0.95 * delta and \
            times[k] - times[k - 1] <= 5.0:
        k -= 1
    if k == 0:
        return times[0]
    return (times[k - 1] + times[k]) / 2.0


def _confirmed(times, onset):
    """Confirmation: >=6 readings strictly before onset spanning >=10
    days, and >=7 at/after onset spanning >=14 days."""
    before = [t for t in times if t < onset]
    after = [t for t in times if t >= onset - 1e-9]
    if len(before) < 6 or len(after) < 7:
        return False
    return (before[-1] - before[0] >= 10.0 and
            after[-1] - after[0] >= 14.0)


def classify(times, vals):
    if len(times) < 4:
        return "insufficient_data", None
    act = _active_indices(times, vals)
    ta = [times[i] for i in act]
    va = [vals[i] for i in act]
    # Rules A and B use active readings; glitches still count as active
    # timestamps here, so they are applied before deglitching.
    if len(ta) < 15 or ta[-1] - ta[0] < 14.0:
        return "insufficient_data", None
    logs = [math.log(max(x, 1e-12)) for x in va]
    keep = _glitch_mask(ta, logs)
    tg = [ta[i] for i in range(len(ta)) if keep[i]]
    lg = [logs[i] for i in range(len(ta)) if keep[i]]
    if len(tg) < 10:
        tg, lg = ta, logs
    sm = _median_smooth(tg, lg)
    m = len(tg)
    total_span = tg[-1] - tg[0]
    early = [sm[k] for k in range(m) if tg[k] <= tg[0] + 0.40 * total_span]
    if len(early) < 6:
        early = sm[:min(12, m)]
    # Discrete 40th-percentile index (not interpolated): a lower baseline
    # would let noise start a slow rise's segment days too early.
    ordered_early = sorted(early)
    base = ordered_early[int(0.40 * (len(ordered_early) - 1))]
    noise = _spread(early, MEDIAN(early))
    delta = min(max(0.16, 3.5 * noise), 0.35)
    runs = _segments(tg, sm, base, delta)

    def level(frac_lo, frac_hi, start):
        span = tg[-1] - tg[start] if m > start else 0.0
        sel = [sm[k] for k in range(start, m)
               if frac_lo <= (tg[k] - tg[start]) / max(span, 1e-9) < frac_hi]
        return MEDIAN(sel) if sel else None

    # --- spike candidates in the smoothed series ---------------------
    spike = None
    for a, b in runs:
        if b >= m - 2:
            continue
        peak = max(sm[a:b + 1])
        span = tg[b] - tg[a]
        rest = sm[b + 1:]
        recovered = MEDIAN(rest[:max(5, len(rest) // 3)]) if rest else base
        if peak - base >= 0.30 and (b - a + 1) >= 6 and span >= 2.5 and \
                recovered < base + 0.35 and recovered < peak - 0.25:
            spike = (a, b)
            break

    # --- raw-excursion spikes: sparse spikes can hide inside the ------
    # median window, so look for runs of raw readings well above
    # baseline that later settle far below their peak.
    raw_spike = None
    raw_thr = base + max(0.30, delta)
    raw_up = [x > raw_thr for x in lg]
    j = 0
    while j < m:
        if not raw_up[j]:
            j += 1
            continue
        a2 = b2 = j
        while b2 + 1 < m and (raw_up[b2 + 1] or
                              (b2 + 2 < m and raw_up[b2 + 2])):
            b2 += 1
        while b2 > a2 and not raw_up[b2]:
            b2 -= 1
        hits = sum(1 for k in range(a2, b2 + 1) if raw_up[k])
        peak_raw = max(lg[a2:b2 + 1])
        tail = lg[b2 + 1:]
        if len(tail) >= 7 and hits >= 5 and tg[b2] - tg[a2] >= 2.5 and \
                peak_raw - base >= 0.45:
            tail_med = MEDIAN(tail)
            if tail_med < base + 0.35 and tail_med < peak_raw - 0.30:
                raw_spike = (a2, b2)
                break
        j = b2 + 1

    last = runs[-1] if runs else None
    reaches_end = bool(last) and last[1] >= m - 2

    if reaches_end:
        # An earlier genuine spike beats a weak plateau at the end.
        for cand in (raw_spike, spike):
            if cand is None:
                continue
            sa, sb = cand
            onset = _onset(tg, sm, base, delta, sa)
            if not _confirmed(tg, onset):
                continue
            if cand is spike:
                end_lvl = MEDIAN(sm[-5:])
                if end_lvl - base >= 0.45 or \
                        max(lg[sa:sb + 1]) - end_lvl <= 0.35:
                    continue
            return "spike_recovery", onset
        a, b = last
        onset = _onset(tg, sm, base, delta, a)
        post_n = sum(1 for k in range(m) if tg[k] >= onset - 1e-9)
        if 2 <= post_n <= 5:
            # Rule C: a clear departure only at the very end, with the
            # last active time less than 7 days past the midpoint
            # between the last pre-departure active time (glitches
            # included) and the first elevated tail time.
            pre_full = [x for x in ta if x < tg[a]]
            if pre_full:
                mid = (pre_full[-1] + tg[a]) / 2.0
                if ta[-1] - mid < 7.0:
                    tail_lv = lg[a:]
                    decaying = len(tail_lv) >= 2 and \
                        tail_lv[-1] < tail_lv[0] - 0.15
                    lvl = MEDIAN(lg[a:])
                    seen_high = any(abs(sm[k] - lvl) < 0.15
                                    for k in range(max(0, a - 20)))
                    if not (decaying or seen_high):
                        return "insufficient_data", None
        if not _confirmed(tg, onset):
            return "insufficient_data", None
        span = tg[-1] - tg[a] if m > a else 0.0
        mid_lvl = level(0.30, 0.45, a)
        end_lvl = level(0.80, 1.01, a)
        if end_lvl is None:
            end_lvl = MEDIAN(sm[-5:])
        if mid_lvl is None:
            mid_lvl = end_lvl
        late = [(tg[k], sm[k]) for k in range(a, m)
                if tg[k] >= tg[a] + 0.5 * span]
        slope = 0.0
        if len(late) >= 4 and late[-1][0] > late[0][0]:
            first_half = MEDIAN([s for _, s in late[:len(late) // 2]])
            second_half = MEDIAN([s for _, s in late[len(late) // 2:]])
            slope = (second_half - first_half) / max(late[-1][0] - late[0][0], 1e-9)
        rise = (end_lvl - mid_lvl) + max(0.0, slope) * 0.5 * span
        return ("sustained_rise" if rise > 0.15 else "step_stable"), onset

    for cand in (spike, raw_spike):
        if cand is None:
            continue
        onset = _onset(tg, sm, base, delta, cand[0])
        if _confirmed(tg, onset):
            return "spike_recovery", onset
        return "insufficient_data", None

    # A level change so early the baseline window is already the new
    # level cannot be confirmed: insufficient, not no change.
    first_n = max(4, m // 10)
    last_n = max(4, m // 5)
    if MEDIAN(lg[-last_n:]) - MEDIAN(lg[:first_n]) > 0.30:
        return "insufficient_data", None
    return "no_change", None


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        stem = name[:-3]
        label, onset = "no_change", None
        times = None
        try:
            with open(os.path.join(in_dir, name), encoding="utf-8") as f:
                data = json.loads(f.read())
            times = [float(x) for x in data["timestamps"]]
            vals = [float(x) for x in data["values"]]
            if len(times) != len(vals) or len(times) < 4:
                raise ValueError("bad input arrays")
            label, onset = classify(times, vals)
        except Exception:
            label, onset = "no_change", None
        if label in ("no_change", "insufficient_data"):
            onset = None
        if onset is not None and times:
            onset = min(max(onset, times[0]), times[-1])
        with open(os.path.join(out_dir, stem + ".out"), "w",
                  encoding="utf-8") as f:
            f.write(json.dumps({"label": label, "onset_time": onset}) + "\n")


if __name__ == "__main__":
    main()
