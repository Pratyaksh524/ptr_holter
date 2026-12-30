"""Conservative escape-beat classification for the 12-lead Holter report.

Escape beats are deliberately kept separate from PVC/PAC labels.  A beat is
an escape candidate only when it follows a locally abnormal late RR interval;
the detector then uses QRS width and the existing 12-lead P-wave measurement
to distinguish ventricular, atrial and junctional origin.  Ambiguous beats
are left untouched for physician review.  The beats that carry a junctional
escape beat on, regular and with a normal QT and T wave, are marked as its
junctional escape rhythm (_mark_junctional_escape_rhythm).  An early N/S
beat with a narrow QRS and no P, or a retrograde one, is marked
junctional_premature; its P is read against the TP segment before it and
its QRS with that P kept out of the onset (_junctional_retrograde,
_narrow_without_p).
"""

from typing import Any, Dict, List, Optional


WIDE_QRS_MS = 120.0
MIN_ESCAPE_PAUSE_MS = 900.0
ESCAPE_RATIO = 1.25
PREMATURE_RATIO = 0.85
RHYTHM_MIN_BEATS = 3

# Junctional escape rhythm (_mark_junctional_escape_rhythm; 2026-12-24, the
# user: "QT aur T normal ... ye condition bhi honi chaiye junctional escape
# rhythm k liye", "Rhythm regular ... ye bhi condition honi chaiye"): every
# RR between its beats within RHYTHM_RR_TOL of their median, QTc (Bazett) at
# most QTC_NORMAL_MAX_MS -- qt_dispersion.QT_LIMITS[0], ICH E14's first
# limit, the QT page's; kept here, not imported, so that module stays out
# of the detector's cache fingerprint. Its beats are P-measured
# RHYTHM_P_BLOCK at a time while it grows.
RHYTHM_RR_TOL = 0.10
QTC_NORMAL_MAX_MS = 450.0
RHYTHM_P_BLOCK = 30


def _times(beats):
    return [float(b.get('timestamp', 0.0) or 0.0) for b in beats]


def _median(values):
    values = sorted(float(v) for v in values if v and v > 0)
    if not values:
        return None
    n = len(values)
    m = n // 2
    return values[m] if n % 2 else (values[m - 1] + values[m]) / 2.0


def _local_baseline(intervals, i):
    # Intervals around the candidate, excluding the late interval itself.
    around = [intervals[j] for j in range(max(0, i - 3), min(len(intervals), i + 3))
              if j not in (i, i + 1)]
    return _median(around) or _median(intervals[:i] + intervals[i + 2:])


def _in_bad_segment(t: float, segments) -> bool:
    """True when `t` is inside an Artifact / Unidentified / Ventricular
    Fibrillation / Asystole segment: a long RR there comes from the
    unreadable stretch, not from an escape."""
    return bool(segments) and any(
        float(s.get('start_sec', -1)) <= t <= float(s.get('end_sec', -1))
        and str(s.get('label', '')).lower() in
        {'artifact', 'unidentified', 'ventricular fibrillation', 'asystole'}
        for s in segments)


def _p_measure(reader, t: float, junctional: bool = False) -> Optional[Dict[str, Any]]:
    """Measure P/QRS around one candidate without making the whole recording
    resident in memory.  Failure is intentionally treated as ambiguity.
    ``junctional``: with pqrst_measure's junctional fields as well (the
    junctional premature check: _junctional_retrograde, _narrow_without_p)."""
    try:
        from .pqrst_measure import measure_beats
        rows = measure_beats(reader, max(0.0, t - 0.08), t + 0.08, junctional=junctional)
        if not rows:
            return None
        return min(rows, key=lambda x: abs(float(x.get('t', t)) - t))
    except Exception:
        return None


def _junctional_retrograde(p: Optional[Dict[str, Any]]) -> bool:
    """The junctional premature check's retrograde P: inverted in lead II
    and in III / aVF against the TP segment before the P, each lead only
    where the P stands clear of that segment, PR < 120 ms (pqrst_measure
    'p_retrograde_tp', 2026-12-28 E93). The PR-segment reading
    ('p_retrograde', as before) where that baseline can't be read (None:
    the window sits on the previous beat's T wave, lead II's window is not
    flat, or no P)."""
    if not p:
        return False
    tp = p.get('p_retrograde_tp')
    return bool(tp) if tp is not None else bool(p.get('p_retrograde'))


def _narrow_without_p(p: Optional[Dict[str, Any]]) -> bool:
    """True when the beat's QRS onset lay inside its own P wave and, with
    the P kept out, the QRS is under WIDE_QRS_MS (pqrst_measure
    'qrs_onset_in_p' / 'qrs_ms_junctional', 2026-12-28 E93). Seen: the
    inverted P's terminal limb started the QRS 28 ms early, 116-120 ms
    where the beat's QRS is ~90 (2026-12-23_16-26-39_Unknown)."""
    return bool(p and p.get('qrs_onset_in_p') and p.get('qrs_ms_junctional') is not None
                and float(p['qrs_ms_junctional']) < WIDE_QRS_MS)


def _p_shape_distance(candidate: Optional[Dict[str, Any]], reference: Optional[Dict[str, Any]]) -> Optional[float]:
    """Distance between scale-normalised multi-lead P signatures."""
    a = candidate.get('p_morphology') if candidate else None
    b = reference.get('p_morphology') if reference else None
    if not isinstance(a, list) or not isinstance(b, list) or len(a) != len(b) or not a:
        return None
    return sum((float(x) - float(y)) ** 2 for x, y in zip(a, b)) / len(a)


def _sinus_p_reference(reader, beats, candidate_index: int, cache):
    """Find a nearby non-ectopic beat to use as the sinus P template."""
    for distance in range(1, 5):
        for j in (candidate_index - distance, candidate_index + distance):
            if j < 0 or j >= len(beats) or str(beats[j].get('label', 'N')) != 'N':
                continue
            if j not in cache:
                cache[j] = _p_measure(reader, float(beats[j].get('timestamp', 0.0) or 0.0))
            row = cache[j]
            if row and row.get('p_present') and row.get('p_morphology'):
                return row
    return None


def classify_escape_beats(reader, beats: List[Dict[str, Any]],
                          segments=None) -> List[Dict[str, Any]]:
    """Annotate readable delayed beats with ``escape_type``, and the beats of
    a junctional escape rhythm with ``escape_rhythm``
    (_mark_junctional_escape_rhythm).

    Existing ``label`` values are never changed.  The function is therefore
    safe to run after the PVC/PAC detector and safe for existing Lorenz,
    Template, Overview and Replay consumers.
    """
    if not beats or len(beats) < 3:
        return beats
    times = _times(beats)
    intervals = [(times[i] - times[i - 1]) * 1000.0 for i in range(1, len(times))]
    out = [dict(b) for b in beats]
    p_cache = {}
    blocked = {'Q', 'P', 'V', 'S'}
    for i in range(1, len(out) - 1):
        b = out[i]
        prev_rr = intervals[i - 1]
        baseline = _local_baseline(intervals, i - 1)
        if not baseline:
            continue
        p = None
        retrograde = False
        # A narrow, early beat without a measurable P, or with a retrograde
        # one, is a junctional premature candidate.  It remains S/N for the
        # legacy consumers; the report gets a separate clinical count.
        # The P read against the TP segment before it, and the QRS with
        # that P kept out of its onset (2026-12-28 E93: _junctional_retrograde,
        # _narrow_without_p) -- so a wide S beat is measured too: its own P
        # may be what widened it.
        narrow = float(b.get('qrs_ms') or 999.0) < WIDE_QRS_MS
        if (str(b.get('label', 'N')) in ('N', 'S') and
                (narrow or str(b.get('label', 'N')) == 'S') and
                prev_rr < baseline * PREMATURE_RATIO):
            p = _p_measure(reader, times[i], junctional=True)
            retrograde = _junctional_retrograde(p)
            if p is not None and (narrow or _narrow_without_p(p)) and (not p.get('p_present') or retrograde):
                b['junctional_premature'] = True
                b['junctional_confidence'] = 'moderate'
                b['junctional_p_retrograde'] = retrograde
        # An S label remains a PAC only when an upright preceding P is
        # actually measurable.  If P is absent/retrograde, let the junctional
        # escape decision below classify the beat instead of blocking it.
        if str(b.get('label', 'N')) == 'S' and p is None and prev_rr >= max(MIN_ESCAPE_PAUSE_MS, baseline * ESCAPE_RATIO):
            p = _p_measure(reader, times[i])
            retrograde = bool(p and p.get('p_retrograde'))
        if str(b.get('label', 'N')) in blocked and not (
                str(b.get('label', 'N')) == 'S' and p is not None and
                (not p.get('p_present') or retrograde)):
            continue
        if prev_rr < max(MIN_ESCAPE_PAUSE_MS, baseline * ESCAPE_RATIO):
            continue
        # A long RR caused by an unreadable/artifact segment is not an escape.
        if _in_bad_segment(times[i], segments):
            continue
        qrs = b.get('qrs_ms')
        if qrs is None:
            continue
        if p is None:
            p = _p_measure(reader, times[i])
        p_present = bool(p and p.get('p_present'))
        qrs_ms = float(qrs)
        if qrs_ms >= WIDE_QRS_MS:
            kind = 'ventricular'
        elif p_present and not bool(p and p.get('p_retrograde')):
            reference = _sinus_p_reference(reader, out, i, p_cache)
            distance = _p_shape_distance(p, reference)
            morphology_different = distance is not None and distance > 0.08
            b['escape_p_shape_distance'] = round(distance, 4) if distance is not None else None
            b['escape_p_morphology_different'] = morphology_different
            if not morphology_different:
                continue
            kind = 'atrial'
        else:
            kind = 'junctional'
        b['escape_type'] = kind
        b['escape_pause_ms'] = round(prev_rr, 1)
        b['escape_qrs_ms'] = round(qrs_ms, 1)
        b['escape_p_present'] = p_present
        b['escape_p_retrograde'] = bool(p and p.get('p_retrograde'))
        b['escape_confidence'] = 'moderate' if p is not None else 'low'
    _mark_junctional_escape_rhythm(reader, out, times, intervals, segments)
    return out


def _rows_at(reader, ts: List[float]) -> List[Optional[Dict[str, Any]]]:
    """pqrst_measure.measure_beats row (P, QT) of the beat at each time in
    `ts` (in time order), one read for all of them; None where no measured
    beat is within 60 ms of it or the measurement failed."""
    try:
        from .pqrst_measure import measure_beats
        rows = measure_beats(reader, max(0.0, ts[0] - 0.08), ts[-1] + 0.08)
    except Exception:
        return [None] * len(ts)
    out = []
    for t in ts:
        best = min(rows, key=lambda r: abs(float(r.get('t', -1e9)) - t)) if rows else None
        out.append(best if best is not None and abs(float(best.get('t', -1e9)) - t) <= 0.06 else None)
    return out


def _regular(rrs: List[float]) -> bool:
    """Every RR within RHYTHM_RR_TOL of their median."""
    med = _median(rrs)
    return bool(med) and all(abs(r - med) <= RHYTHM_RR_TOL * med for r in rrs)


def _t_wave_normal(reader, ts: List[float]) -> Optional[bool]:
    """True when the beats at the times `ts` have neither a T Inversion nor a
    Tall T Wave, measured and judged as the ST / T page does
    (ischemia_detection: _read_chunk, _chunk_t_wave on these beats,
    _t_chunk_label, _tall_t_chunk_label); False when they have one; None
    when it cannot be measured there -- _chunk_t_wave needs at least
    ischemia_detection._MIN_BEATS beats of one shape, a narrow QRS and a
    regular RR."""
    try:
        from . import ischemia_detection as isc
        fs = float(getattr(reader, 'fs', 500) or 500)
        total = float(getattr(reader, 'duration_sec', 0.0) or 0.0)
        names = list(getattr(reader, 'lead_names', []) or [])
        if not names or total <= 0:
            return None
        t0, t1 = max(0.0, ts[0] - 0.5), min(total, ts[-1] + 0.7)
        data = isc._read_chunk(reader, t0, t1, total, fs)
        if data is None:
            return None
        p0 = max(0.0, t0 - isc._CHUNK_PAD_SEC)            # where _read_chunk starts
        peaks = [int(round((t - p0) * fs)) for t in ts]
        ref = next((n for n in ('II', 'V5', 'I', 'V6') if n in names), names[0])   # as t_wave_chunks
        result = isc._chunk_t_wave(data, names[:data.shape[0]], fs,
                                   lambda _x, fs=None: peaks, names.index(ref))
        if result is None:
            return None
        t_mv = result[0]
        return isc._t_chunk_label(t_mv)[0] is None and isc._tall_t_chunk_label(t_mv)[0] is None
    except Exception:
        return None


def _rhythm_continues(out, intervals, times, k: int, segments) -> bool:
    """Beat `k` could carry a junctional escape rhythm on, before its P is
    looked at: an N beat (not an atrial / ventricular escape), narrow
    (< WIDE_QRS_MS), at an escape rate (its RR at least MIN_ESCAPE_PAUSE_MS),
    outside an unreadable segment."""
    b = out[k]
    if str(b.get('label', 'N')) != 'N' or b.get('escape_type') in ('atrial', 'ventricular'):
        return False
    qrs = b.get('qrs_ms')
    if qrs is None or float(qrs) >= WIDE_QRS_MS:
        return False
    return intervals[k - 1] >= MIN_ESCAPE_PAUSE_MS and not _in_bad_segment(times[k], segments)


def _mark_junctional_escape_rhythm(reader, out, times, intervals, segments) -> None:
    """Mark the junctional escape rhythms of `out` in place. One starts at a
    junctional escape beat (classify_escape_beats); the beats after it carry
    it on while each is _rhythm_continues, has a measured P that is absent or
    retrograde, and its RR is within RHYTHM_RR_TOL of the median of the RRs
    already in it (the first one starts them). From its end, beats come off
    until every RR between its beats is within RHYTHM_RR_TOL of their median
    (regular). It is a junctional escape rhythm with RHYTHM_MIN_BEATS beats
    or more, QTc (Bazett: the median QT of its beats over the square root of
    their median RR) at most QTC_NORMAL_MAX_MS and a normal T wave
    (_t_wave_normal) -- a QT or T wave that cannot be measured is not called
    normal, so a run of three beats, too few for the T wave
    (ischemia_detection._MIN_BEATS = 4), is not one. Then every beat of it gets 'escape_rhythm' True,
    'escape_rhythm_rr_ms' and 'escape_rhythm_qtc_ms', and the beats after
    the first become junctional escape beats (escape_type 'junctional',
    their own pause / QRS / P, confidence 'moderate') -- so Full Disclosure
    marks each and the report counts them (summarize_escape_beats). Labels
    are not changed. Was: a junctional escape rhythm only where three
    junctional escape beats came in a row, each 1.25x its neighbours' RR,
    which a steady rhythm never gives (12 synthetic N beats at 50/min after
    sinus at 75/min: one escape beat, no rhythm); nothing about its
    regularity, QT or T wave was judged."""
    n = len(out)
    i = 0
    while i < n:
        if out[i].get('escape_type') != 'junctional' or out[i].get('escape_rhythm'):
            i += 1
            continue
        run, rows = [i], {}
        k = i + 1
        while k < n:
            block = []
            while (k + len(block) < n and len(block) < RHYTHM_P_BLOCK and
                   _rhythm_continues(out, intervals, times, k + len(block), segments)):
                block.append(k + len(block))
            if not block:
                break
            grown = 0
            for x, row in zip(block, _rows_at(reader, [times[x] for x in block])):
                if row is None or (row.get('p_present') and not row.get('p_retrograde')):
                    break
                rrs = [intervals[y - 1] for y in run[1:]]
                med = _median(rrs)
                if med and abs(intervals[x - 1] - med) > RHYTHM_RR_TOL * med:
                    break
                run.append(x)
                rows[x] = row
                grown += 1
            if grown < len(block) or len(block) < RHYTHM_P_BLOCK:
                break        # a beat in the block stopped it, or the next beat is no candidate
            k = block[-1] + 1
        while len(run) >= RHYTHM_MIN_BEATS and not _regular([intervals[y - 1] for y in run[1:]]):
            run.pop()
        if len(run) < RHYTHM_MIN_BEATS:
            i += 1
            continue
        rr_med = _median([intervals[y - 1] for y in run[1:]])
        first_row = _rows_at(reader, [times[i]])[0]
        qts = [float(r['qt_ms']) for r in [first_row] + [rows[y] for y in run[1:]]
               if r and r.get('qt_ms')]
        qtc = (_median(qts) / (rr_med / 1000.0) ** 0.5) if qts and rr_med else None
        if qtc is None or qtc > QTC_NORMAL_MAX_MS or not _t_wave_normal(reader, [times[y] for y in run]):
            i += 1
            continue
        for y in run:
            b = out[y]
            b['escape_rhythm'] = True
            b['escape_rhythm_rr_ms'] = round(rr_med, 1)
            b['escape_rhythm_qtc_ms'] = round(qtc, 1)
            if y != i:
                b['escape_type'] = 'junctional'
                b['escape_pause_ms'] = round(intervals[y - 1], 1)
                b['escape_qrs_ms'] = round(float(b['qrs_ms']), 1)
                b['escape_p_present'] = bool(rows[y].get('p_present'))
                b['escape_p_retrograde'] = bool(rows[y].get('p_retrograde'))
                b['escape_confidence'] = 'moderate'
        i = run[-1] + 1


def summarize_escape_beats(beats) -> Dict[str, Any]:
    """Return report-only counts; does not alter PVC/PAC totals. An escape
    rhythm is RHYTHM_MIN_BEATS or more escape beats of one kind in a row;
    for junctional ones each beat must be a junctional escape rhythm's
    (_mark_junctional_escape_rhythm: regular, QT and T normal) or the
    doctor's escape mark (beat_label_edits, confidence 'manual')."""
    names = ('atrial', 'junctional', 'ventricular')
    counts = {f'{n}_escape': 0 for n in names}
    rhythm = {f'{n}_escape_rhythm': 0 for n in names}
    premature = {'junctional_premature': sum(1 for b in beats or [] if b.get('junctional_premature'))}
    prev_kind = None
    run = 0
    for b in sorted(beats or [], key=lambda x: float(x.get('timestamp', 0.0) or 0.0)):
        kind = b.get('escape_type')
        if kind in names:
            counts[f'{kind}_escape'] += 1
        if kind == 'junctional' and not (b.get('escape_rhythm') or b.get('escape_confidence') == 'manual'):
            kind = None      # a junctional escape beat on its own: no rhythm run
        if kind in names:
            if kind == prev_kind:
                run += 1
            else:
                if prev_kind in names and run >= RHYTHM_MIN_BEATS:
                    rhythm[f'{prev_kind}_escape_rhythm'] += 1
                prev_kind, run = kind, 1
        else:
            if prev_kind in names and run >= RHYTHM_MIN_BEATS:
                rhythm[f'{prev_kind}_escape_rhythm'] += 1
            prev_kind, run = None, 0
    if prev_kind in names and run >= RHYTHM_MIN_BEATS:
        rhythm[f'{prev_kind}_escape_rhythm'] += 1
    counts.update(rhythm)
    counts.update(premature)
    return counts
