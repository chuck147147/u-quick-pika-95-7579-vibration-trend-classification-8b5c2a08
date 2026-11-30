"""Robust, deterministic vibration trend classification (standard library only)."""
import bisect
import json
import math
import os
from statistics import median


def smooth(values):
    return [median(values[max(0, i - 1):i + 2]) for i in range(len(values))]


def working(active):
    n = len(active)
    if n <= 800:
        return [(t, y) for t, y, _ in active]
    return [(median([p[0] for p in active[i*n//800:(i+1)*n//800]]),
             median([p[1] for p in active[i*n//800:(i+1)*n//800]]))
            for i in range(800)]


def shape(values, b, threshold):
    n = len(values)
    if n < 3:
        return 'step_stable'
    m1, m2, m3 = (median(values[:n//3]), median(values[n//3:2*n//3]),
                  median(values[2*n//3:]))
    end = median(values[-max(4, n//4):])
    peak = max(m1, m2, m3)
    if end-b < 0.45*(peak-b) and end-b < 0.12 and peak-b >= threshold:
        return 'spike_recovery'
    # A tail that keeps climbing through most of the segment is a (possibly
    # saturating) rise, not a step: a genuine step spends at least half of
    # the post segment within 0.05 dex of its final level.
    if (m3-b >= threshold and m3-m1 >= 0.10 and m2 >= m1-0.03 and m3 >= m2-0.03
            and sum(1 for v in values if v >= m3-0.05) < 0.5*n):
        return 'sustained_rise'
    if m3-b >= threshold:
        if abs(m3-m2) <= 0.06 or (n >= 4 and abs(
                median(values[3*n//4:])-median(values[n//2:3*n//4])) <= 0.06):
            return 'step_stable'
        if m3 >= m2 >= m1-0.03 and m3-m1 >= 0.08:
            return 'sustained_rise'
        # Bound the secondary scan too; raw counts remain untouched.
        sample = values if n <= 800 else [median(values[i*n//800:(i+1)*n//800]) for i in range(800)]
        for k in range(max(5, len(sample)//5), len(sample)-4):
            if median(sample[k:])-median(sample[:k]) >= 0.12:
                return 'sustained_rise'
        return 'step_stable'
    return 'no_change'


def walk_back_rise(ay, ka, level, tol, b):
    # Walk the onset back through the climb. A long flat run (>= 8 readings)
    # above the level is an intermediate plateau. A low plateau (less than
    # 0.18 dex over the baseline) is a recurring operating level that merely
    # mimics a change: stop, the climb starts at ka. A high plateau is a
    # genuine first stage of the rise: step onto its start and keep walking.
    # Returns (ka, plateau_seen).
    plateau_seen = False
    while ka > 0 and ay[ka-1] > level:
        j = ka-1
        lo = hi = ay[j]
        while j > 0 and max(hi, ay[j-1])-min(lo, ay[j-1]) <= tol:
            j -= 1
            lo = min(lo, ay[j])
            hi = max(hi, ay[j])
        if ka-j >= 8 and lo > level:
            plateau_seen = True
            if lo-b >= 0.18:
                ka = j
                continue
            break
        ka -= 1
    return ka, plateau_seen


def spike_scan(active, raw_times, ay, b, threshold):
    # Dedicated spike detector for when the level-shift scan found nothing:
    # a run of elevated smoothed readings that returns to near the baseline.
    n = len(active)
    best = None
    i = 0
    while i < n:
        if ay[i] <= b+threshold:
            i += 1
            continue
        s = i
        while i < n and ay[i] > b+threshold:
            i += 1
        e = i
        if e >= n:
            continue
        if e-s < 3:
            # Short smoothed runs still count as a spike when the peak
            # towers over the noise: a lone glitch can never lift a
            # window-3 median, so even one elevated smoothed point means
            # at least two elevated raw readings within one window.
            peak0 = max(ay[s:e])-b
            two = e-s == 2 and active[e-1][0]-active[s][0] >= 1.5 and peak0 >= 0.25
            one = e-s == 1 and peak0 >= 0.30
            if not (two or one):
                continue
        peak = max(ay[s:e])
        recovery = median(ay[e:e+10])
        if not (recovery-b < 0.12 and recovery-b < 0.45*(peak-b)):
            continue
        if s < 6 or active[s-1][0]-active[0][0] < 10:
            continue
        if n-s < 7 or active[-1][0]-active[s][0] < 14:
            continue
        # Restart transient: short decaying burst right after a long gap.
        r = active[s][2]
        seg = ay[s:e]
        if (e-s <= 6 and r > 0 and active[s][0]-raw_times[r-1] >= 3
                and seg[-1] <= seg[0]-0.1
                and sum(v2 < v1 for v1, v2 in zip(seg, seg[1:])) >= (len(seg)-1)/2):
            continue
        if best is None or peak-b > best[0]:
            best = (peak-b, s, peak)
    if best is None:
        return 'no_change', None
    _, s, peak = best
    level = b+0.5*(peak-b)
    while s > 0 and ay[s-1] >= level:
        s -= 1
    r = active[s][2]
    onset = raw_times[0] if r == 0 else (raw_times[r-1]+raw_times[r])/2
    return 'spike_recovery', max(raw_times[0], min(raw_times[-1], onset))


def detect(active, raw_times, retry=True):
    n = len(active)
    if n < 15 or active[-1][0]-active[0][0] < 14:
        return 'insufficient_data', None
    # Recurring operating levels are not inactivity and not a one-way change.
    # If the smoothed series splits into two well-separated clusters that
    # interleave in time (many switches), they are two operating regimes:
    # align the lower one onto the upper for detection, retaining all raw
    # counts and spans. A step or a rise has only one or two switches and is
    # left untouched. Deterministic 2-means on the smoothed values.
    raw_y = [p[1] for p in active]
    ay0 = smooth(raw_y)
    ordered0 = sorted(ay0)
    c_lo, c_hi = ordered0[len(ordered0)//4], ordered0[3*len(ordered0)//4]
    assign = [0]*len(ay0)
    for _ in range(50):
        assign = [0 if abs(v-c_lo) <= abs(v-c_hi) else 1 for v in ay0]
        lo_vals = [v for v, a in zip(ay0, assign) if a == 0]
        hi_vals = [v for v, a in zip(ay0, assign) if a == 1]
        if not lo_vals or not hi_vals:
            break
        new_lo, new_hi = median(lo_vals), median(hi_vals)
        if new_lo == c_lo and new_hi == c_hi:
            break
        c_lo, c_hi = new_lo, new_hi
    if lo_vals and hi_vals:
        switches = sum(a != b for a, b in zip(assign, assign[1:]))
        offset = c_hi-c_lo
        if offset >= 0.35 and switches >= 4 and min(len(lo_vals), len(hi_vals)) >= 5:
            active = [(t, y+offset if a == 0 else y, r)
                      for (t, y, r), a in zip(active, assign)]
    w = working(active)
    ys = smooth([p[1] for p in w])
    ay = smooth([p[1] for p in active])
    nb = max(6, min(15, len(w)//3))
    b = median(ys[:nb])
    sigma = max(0.015, 1.4826*median([abs(v-b) for v in ys[:nb]]))
    # Adjacent differences avoid inflating noise from an early transient.
    local_noise = median([abs(a-c) for a, c in zip(ys, ys[1:])])/0.954
    sigma = max(0.015, min(sigma, local_noise))
    threshold = max(0.07, 3*sigma)
    shifts = [(median(ys[k:])-median(ys[:k]), k) for k in range(6, len(w)-4)]
    shift, k = max(shifts, key=lambda p: p[0])
    absolute_shift = max(shifts, key=lambda p: abs(p[0]))[0]
    if shift < threshold:
        return spike_scan(active, raw_times, ay, b, threshold)
    b = median(ys[:k])
    ka = bisect.bisect_left([p[0] for p in active], w[k][0])
    label = shape(ay[ka:], b, threshold)
    plateau = False
    if label == 'sustained_rise':
        level = b+max(0.02, 0.8*sigma)
        ka, plateau = walk_back_rise(ay, ka, level, max(0.04, 1.5*sigma), b)
    else:
        # Half level from the post level (median, or the first readings when
        # the split already sits inside the transition). If the split landed
        # before the transition, advance to the first sustained crossing of
        # the half level before walking back to it.
        post_level = max(median(ay[ka:]), median(ay[ka:ka+7]))
        level = b+0.5*(post_level-b)
        if level-b >= 0.5*threshold:
            j = ka
            while j < n:
                if ay[j] >= level and median(ay[j:j+5]) >= level:
                    break
                j += 1
            if j < n:
                ka = j
        walk_level = max(level, b+0.5*threshold)
        while ka > 0 and ay[ka-1] >= walk_level:
            ka -= 1
    label = shape(ay[ka:], b, threshold)
    # A scan near the end of a gradual rise can initially look like a plateau.
    # Revisit refinement after exposing the longer post-change trajectory.
    if label == 'sustained_rise':
        b = median(ys[:nb])
        level = b+max(0.02, 0.8*sigma)
        ka, pl2 = walk_back_rise(ay, ka, level, max(0.04, 1.5*sigma), b)
        plateau = plateau or pl2
        label = shape(ay[ka:], b, threshold)
    if label == 'spike_recovery'  and retry:
        stop = ka
        while stop < n and ay[stop] > b+threshold:
            stop += 1
        r = active[ka][2]
        elevated = ay[ka:stop]
        if (1 < len(elevated) <= 6 and r > 0
                and active[ka][0]-raw_times[r-1] >= 3
                and elevated[-1] <= elevated[0]-0.1
                and sum(v2 < v1 for v1, v2 in zip(elevated, elevated[1:])) >= (len(elevated)-1)/2):
            return detect(active[:ka]+active[stop:], raw_times, False)
    post_count = n-ka
    if (ka < 6 or active[ka-1][0]-active[0][0] < 10
            or post_count < 7 or active[-1][0]-active[ka][0] < 14):
        if post_count <= 5:
            post_level = median(ay[ka:])
            if sum(abs(v-post_level) <= 0.08 for v in ay[:ka]) >= 6:
                return 'no_change', None
        return 'insufficient_data', None
    if label == 'no_change':
        return label, None
    r = active[ka][2]
    onset = raw_times[0] if r == 0 else (raw_times[r-1]+raw_times[r])/2
    return label, max(raw_times[0], min(raw_times[-1], onset))


def classify(data):
    try:
        t, v = data['timestamps'], data['values']
        if not isinstance(t, list) or not isinstance(v, list) or len(t) != len(v) or len(t) < 4:
            raise ValueError('Invalid arrays')
        if (any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) for x in t+v)
                or any(x <= 0 for x in v) or any(a >= b for a, b in zip(t, t[1:]))):
            raise ValueError('Invalid readings')
        y = [math.log10(x) for x in v]
        # Floor split on the window-3 smoothed series: isolated raw readings
        # can bridge the gap between the floor cluster and the active regime
        # and hide the split; smoothing removes those bridges. Membership of
        # each reading is decided by its smoothed value.
        ys_all = smooth(y)
        ordered = sorted(ys_all)
        cutoff, largest = -math.inf, -math.inf
        for k in range(2, len(y)-1):
            gap = ordered[k]-ordered[k-1]
            lower_median = (ordered[(k-1)//2]+ordered[k//2])/2
            if gap >= 0.30 and lower_median <= -0.55 and gap > largest:
                cutoff, largest = ordered[k-1], gap
        active = [(time, value, i) for i, (time, value) in enumerate(zip(t, y)) if ys_all[i] > cutoff]
        label, onset = detect(active, t)
    except (KeyError, TypeError, ValueError, OverflowError):
        label, onset = 'insufficient_data', None
    return {'label': label, 'onset_time': onset}


def main():
    source = os.environ.get('MAKEFUN_INPUT_DIR', '/input')
    target = os.environ.get('MAKEFUN_OUTPUT_DIR', '/output')
    os.makedirs(target, exist_ok=True)
    for name in sorted(os.listdir(source)):
        if not name.endswith('.in'):
            continue
        try:
            with open(os.path.join(source, name), encoding='utf-8') as handle:
                result = classify(json.load(handle))
        except (ValueError, UnicodeError):
            result = {'label': 'insufficient_data', 'onset_time': None}
        with open(os.path.join(target, name[:-3]+'.out'), 'w', encoding='utf-8') as handle:
            json.dump(result, handle, allow_nan=False)
            handle.write('\n')


if __name__ == '__main__':
    main()
