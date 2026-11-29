import json, math, os, statistics


def med(a):
    return statistics.median(a)


def mad(a, c):
    return med([abs(x - c) for x in a]) if a else 0.0


def smooth(t, y, w=11, max_dt=10.0):
    """Centred index median filter (wide enough to average daily/weekly
    cycles and to suppress brief transients), never straddling a long
    sampling gap."""
    n = len(y)
    h = w // 2
    out = []
    for i in range(n):
        sel = [y[j] for j in range(max(0, i - h), min(n, i + h + 1))
               if abs(t[j] - t[i]) <= max_dt]
        if len(sel) < 3:
            sel = y[max(0, i - h):min(n, i + h + 1)]
        out.append(med(sel))
    return out


def split_floor(t, v):
    """Return indices of active readings (floor/inactive readings removed).
    Floor = a low cluster separated by a big log gap, with a very low
    median vs the rest, that is either interleaved with active readings
    or extremely low (ratio < 0.12)."""
    idx = list(range(len(v)))
    cur = idx[:]
    for _ in range(3):
        if len(cur) < 8:
            break
        sv = sorted(v[i] for i in cur)
        best = None
        for a, b in zip(sv, sv[1:]):
            g = math.log(b / a) if a > 0 else 0.0
            if best is None or g > best[0]:
                best = (g, a, b)
        if best is None or best[0] < 0.40:
            break
        g, a, b = best
        low = [i for i in cur if v[i] <= a]
        up = [i for i in cur if v[i] >= b]
        if len(low) < 2 or len(up) < 5:
            break
        lm = med([v[i] for i in low])
        um = med([v[i] for i in up])
        if lm > 0.35 * um:
            break
        # interleaved? low readings scattered well inside the upper
        # regime (not just near a fast transition): at least 3 of them,
        # spread over more than 7 days, after the upper level is
        # established (3rd upper reading, so one early glitch cannot
        # fake the establishment time).
        up_times = sorted(t[i] for i in up)
        first_up_t = up_times[min(2, len(up_times) - 1)]
        later = [i for i in low if t[i] > first_up_t + 10.0]
        inter = 0
        if len(later) >= 3 and \
                max(t[i] for i in later) - min(t[i] for i in later) > 7.0:
            inter = len(later)
        tight = (math.log(max(v[i] for i in low) / max(min(v[i] for i in low), 1e-12)) < 1.0)
        if inter >= 3 or lm < 0.12 * um or (tight and lm < 0.2 * um):
            cur = up
        else:
            break
    return cur


def deglitch(t, lv):
    """Flag isolated outliers (single readings far from neighbours)."""
    n = len(lv)
    keep = [True] * n
    for i in range(n):
        nb = [lv[j] for j in range(max(0, i - 3), min(n, i + 4)) if j != i]
        if len(nb) < 3:
            continue
        m = med(nb)
        s = mad(nb, m)
        if abs(lv[i] - m) > max(0.7, 6.0 * max(s, 0.05)):
            # neighbours must agree with each other
            if s < 0.35:
                keep[i] = False
    return keep


def classify(t, v):
    n = len(t)
    if n < 4:
        return "insufficient_data", None
    act_idx = split_floor(t, v)
    ta = [t[i] for i in act_idx]
    va = [v[i] for i in act_idx]
    na = len(ta)
    # Rules A / B use active readings (glitches count as active timestamps)
    if na < 15:
        return "insufficient_data", None
    if ta[-1] - ta[0] < 14.0:
        return "insufficient_data", None
    lv = [math.log(max(x, 1e-12)) for x in va]
    keep = deglitch(ta, lv)
    tg = [ta[i] for i in range(na) if keep[i]]
    lg = [lv[i] for i in range(na) if keep[i]]
    if len(tg) < 10:
        tg, lg = ta, lv
    sm = smooth(tg, lg)
    m = len(tg)
    # baseline from the first 40% of the active time span: a low-ish
    # percentile of the smoothed values there, so a brief early transient
    # or an onset inside the window cannot drag it up, and a slow drift
    # in the first window is averaged out.
    span_all = tg[-1] - tg[0]
    q = [sm[k] for k in range(m) if tg[k] <= tg[0] + 0.40 * span_all]
    if len(q) < 6:
        q = sm[:min(12, m)]
    qs = sorted(q)
    b0 = qs[int(0.40 * (len(qs) - 1))]
    sig = mad(q, med(q))
    delta = max(0.16, 3.5 * sig)
    delta = min(delta, 0.35)
    # find departure segments in smoothed series
    above = [s > b0 + delta for s in sm]
    # segments: runs of above, merging gaps <=2 indices, but never
    # across a long sampling gap (a spike before a gap and a level
    # after it are separate segments, not one lasting change)
    segs = []
    i = 0
    while i < m:
        if above[i]:
            j = i
            while j + 1 < m and tg[j + 1] - tg[j] <= 10.0 and (
                    above[j + 1] or (j + 2 < m and above[j + 2]
                                     and tg[j + 2] - tg[j] <= 10.0)):
                j += 1
                if not above[j]:
                    pass
            while j > i and not above[j]:
                j -= 1
            segs.append((i, j))
            i = j + 1
        else:
            i += 1
    def seg_stats(a, b):
        pts = [k for k in range(a, b + 1)]
        return {
            "n": len(pts),
            "span": tg[b] - tg[a] if b > a else 0.0,
            "peak": max(sm[k] for k in pts),
            "end": med(sm[max(a, b - 4):b + 1]),
        }

    # lasting segments: reach the end (last smoothed point above)
    last_seg = segs[-1] if segs else None
    reaches_end = bool(last_seg) and last_seg[1] >= m - 2

    def onset_for(a):
        # Refine onset from the smoothed series: walk back from the
        # segment while the smoothed level stays clearly above baseline
        # (three quarters of the departure threshold). Raw readings are
        # too noisy for this (cycle tops before onset exceed a raw
        # threshold for days); the smoothed foot of the rise is the
        # onset, and the midpoint across a time gap is the safest
        # point inside a bracketing gap.
        k = a
        while k > 0 and sm[k - 1] > b0 + 0.95 * delta \
                and tg[k] - tg[k - 1] <= 5.0:
            k -= 1
        # k is the first index above local baseline; step back one more
        # while the previous point is also clearly above it
        if k == 0:
            return tg[0]
        return (tg[k - 1] + tg[k]) / 2.0

    def confirmed(onset, a, b):
        pre = [k for k in range(m) if tg[k] < onset]
        post = [k for k in range(m) if tg[k] >= onset - 1e-9]
        # use onset bracketing: pre strictly before onset time
        if len(pre) < 6 or len(post) < 7:
            return False
        if not pre or not post:
            return False
        if tg[pre[-1]] - tg[pre[0]] < 10.0:
            return False
        if tg[post[-1]] - tg[post[0]] < 14.0:
            return False
        return True

    # lasting segments: reach the end (last smoothed point above)
    last_seg = segs[-1] if segs else None
    reaches_end = bool(last_seg) and last_seg[1] >= m - 2
    # spike candidates: segments ending well before end with return to baseline
    spike = None
    for (a, b) in segs:
        if b < m - 2:
            st = seg_stats(a, b)
            # recovery: smoothed after segment returns near baseline
            after = sm[b + 1:]
            rec = med(after[:max(5, len(after) // 3)]) if after else b0
            if st["peak"] - b0 >= 0.30 and st["n"] >= 6 and st["span"] >= 2.5 \
                    and rec < b0 + 0.35 and rec < st["peak"] - 0.25:
                spike = (a, b, st)
                break
    # Raw excursion spikes: a sparse spike can be a minority inside the
    # 11-point median window, so the smoothed series may miss it. Look
    # for runs of raw readings well above baseline that then settle to a
    # level far below the peak (a step ramp settles high, a brief
    # overshoot has too few readings).
    raw_spike = None
    thr_raw = b0 + max(0.30, delta)
    raw_above = [x > thr_raw for x in lg]
    j = 0
    while j < m:
        if raw_above[j]:
            a2 = j
            b2 = j
            while b2 + 1 < m and (raw_above[b2 + 1] or
                                 (b2 + 2 < m and raw_above[b2 + 2])):
                b2 += 1
            while b2 > a2 and not raw_above[b2]:
                b2 -= 1
            n_above = sum(1 for k in range(a2, b2 + 1) if raw_above[k])
            peak_raw = max(lg[a2:b2 + 1])
            after_lg = lg[b2 + 1:]
            if len(after_lg) >= 7 and n_above >= 5 and \
                    tg[b2] - tg[a2] >= 2.5 and peak_raw - b0 >= 0.45:
                after_med = med(after_lg)
                if after_med < b0 + 0.35 and after_med < peak_raw - 0.30:
                    raw_spike = (a2, b2)
                    break
            j = b2 + 1
        else:
            j += 1
    if reaches_end:
        # a raw spike earlier in the series beats a weak plateau at the
        # end (partial recovery still counts as a spike)
        if raw_spike is not None:
            ra, rb = raw_spike
            ronset = onset_for(ra)
            if confirmed(ronset, ra, rb):
                return "spike_recovery", ronset
        # a genuine spike earlier in the series beats a weak "step" at
        # the end: the post-spike level is only slightly above baseline
        # (e.g. drift after a long gap), not a new plateau.
        if spike is not None:
            sa, sb, sst = spike
            end_lvl0 = med(sm[-5:])
            raw_peak = max(lg[sa:sb + 1])
            if end_lvl0 - b0 < 0.45 and raw_peak - end_lvl0 > 0.35:
                sonset = onset_for(sa)
                if confirmed(sonset, sa, sb):
                    return "spike_recovery", sonset
        a, b = last_seg
        onset = onset_for(a)
        st = seg_stats(a, b)
        # tail / rule C check: elevated readings at very end only
        # count elevated (glitch-removed) readings from onset to end
        post_n = sum(1 for k in range(m) if tg[k] >= onset - 1e-9)
        post_span = tg[-1] - onset if post_n else 0.0
        # find first elevated tail index in raw (glitch-removed) terms:
        # use segment start a as first elevated
        if 2 <= post_n <= 5:
            # rule C: midpoint between last pre-departure active ts
            # (full active set, incl glitches) and first tail ts
            pre_full = [x for x in ta if x < tg[a]]
            first_tail = tg[a]
            if pre_full:
                mid = (pre_full[-1] + first_tail) / 2.0
                if ta[-1] - mid < 7.0:
                    # restart transient / return to earlier high regime /
                    # lone glitch do not trigger C: check shape
                    # transient: values already decaying within tail
                    tail_lv = lg[a:]
                    decaying = len(tail_lv) >= 2 and tail_lv[-1] < tail_lv[0] - 0.15
                    # earlier high regime at same level?
                    earlier_high = False
                    lvl = med(lg[a:])
                    for k in range(max(0, a - 20)):
                        if abs(sm[k] - lvl) < 0.15:
                            earlier_high = True
                            break
                    if not (decaying or earlier_high):
                        return "insufficient_data", None
        if not confirmed(onset, a, b):
            # if post span is in ambiguous 7..14 or counts low -> insufficient
            return "insufficient_data", None
        # shape: rise vs step using post-onset levels
        post_sm = sm[a:]
        post_t = tg[a:]
        span = post_t[-1] - post_t[0] if len(post_t) > 1 else 0.0
        # levels: early-post (after transition, 40-65% of span) vs late (last 20%)
        def level_in(f0, f1):
            sel = [sm[k] for k in range(a, m)
                   if f0 <= (tg[k] - post_t[0]) / max(span, 1e-9) < f1]
            return med(sel) if sel else None
        mid_lvl = level_in(0.30, 0.45)
        end_lvl = level_in(0.80, 1.01)
        if end_lvl is None:
            end_lvl = med(sm[-5:])
        if mid_lvl is None:
            mid_lvl = end_lvl
        # slope over last half of post
        late = [(tg[k], sm[k]) for k in range(a, m)
                if tg[k] >= post_t[0] + 0.5 * span]
        slope = 0.0
        if len(late) >= 4 and late[-1][0] > late[0][0]:
            slope = (med([s for _, s in late[len(late) // 2:]]) -
                     med([s for _, s in late[:len(late) // 2]])) / max(
                         late[-1][0] - late[0][0], 1e-9)
        rise_score = (end_lvl - mid_lvl) + max(0.0, slope) * 0.5 * span
        if rise_score > 0.15:
            return "sustained_rise", onset
        return "step_stable", onset
    if spike is not None:
        a, b, st = spike
        onset = onset_for(a)
        if confirmed(onset, a, b):
            return "spike_recovery", onset
        return "insufficient_data", None
    if raw_spike is not None:
        ra, rb = raw_spike
        ronset = onset_for(ra)
        if confirmed(ronset, ra, rb):
            return "spike_recovery", ronset
        return "insufficient_data", None
    # A level change so early that the baseline window itself is the new
    # level cannot be confirmed (too few pre-onset readings): that is
    # insufficient data, not no change.
    first_n = max(4, m // 10)
    last_n = max(4, m // 5)
    if med(lg[-last_n:]) - med(lg[:first_n]) > 0.30:
        return "insufficient_data", None
    # segments exist but none reaches end and none is a spike -> transient only
    return "no_change", None


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        stem = name[:-3]
        try:
            with open(os.path.join(in_dir, name), encoding="utf-8") as f:
                data = json.loads(f.read())
            t = [float(x) for x in data["timestamps"]]
            v = [float(x) for x in data["values"]]
            if len(t) != len(v) or len(t) < 4:
                raise ValueError("bad input arrays")
            label, onset = classify(t, v)
        except Exception:
            label, onset = "no_change", None
        if label in ("no_change", "insufficient_data"):
            onset = None
        if onset is not None:
            onset = min(max(onset, t[0]), t[-1])
        out = {"label": label, "onset_time": onset}
        with open(os.path.join(out_dir, stem + ".out"), "w",
                  encoding="utf-8") as f:
            f.write(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
