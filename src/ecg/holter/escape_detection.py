"""Conservative escape-beat classification for the 12-lead Holter report.

Escape beats are deliberately kept separate from PVC/PAC labels.  A beat is
an escape candidate only when it follows a locally abnormal late RR interval;
the detector then uses QRS width and the existing 12-lead P-wave measurement
to distinguish ventricular, atrial and junctional origin.  Ambiguous beats
are left untouched for physician review.
"""

from typing import Any, Dict, List, Optional


WIDE_QRS_MS = 120.0
MIN_ESCAPE_PAUSE_MS = 900.0
ESCAPE_RATIO = 1.25
PREMATURE_RATIO = 0.85
RHYTHM_MIN_BEATS = 3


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


def _p_measure(reader, t: float) -> Optional[Dict[str, Any]]:
    """Measure P/QRS around one candidate without making the whole recording
    resident in memory.  Failure is intentionally treated as ambiguity."""
    try:
        from .pqrst_measure import measure_beats
        rows = measure_beats(reader, max(0.0, t - 0.08), t + 0.08)
        if not rows:
            return None
        return min(rows, key=lambda x: abs(float(x.get('t', t)) - t))
    except Exception:
        return None


def classify_escape_beats(reader, beats: List[Dict[str, Any]],
                          segments=None) -> List[Dict[str, Any]]:
    """Annotate readable delayed beats with ``escape_type``.

    Existing ``label`` values are never changed.  The function is therefore
    safe to run after the PVC/PAC detector and safe for existing Lorenz,
    Template, Overview and Replay consumers.
    """
    if not beats or len(beats) < 3:
        return beats
    times = _times(beats)
    intervals = [(times[i] - times[i - 1]) * 1000.0 for i in range(1, len(times))]
    out = [dict(b) for b in beats]
    blocked = {'Q', 'P', 'V', 'S'}
    for i in range(1, len(out) - 1):
        b = out[i]
        prev_rr = intervals[i - 1]
        baseline = _local_baseline(intervals, i - 1)
        if not baseline:
            continue
        # A narrow, early beat without a measurable P is a junctional
        # premature candidate.  It remains S/N for the legacy consumers; the
        # report gets a separate clinical count.
        if (str(b.get('label', 'N')) in ('N', 'S') and
                float(b.get('qrs_ms') or 999.0) < WIDE_QRS_MS and
                prev_rr < baseline * PREMATURE_RATIO):
            p = _p_measure(reader, times[i])
            if p is not None and not p.get('p_present'):
                b['junctional_premature'] = True
                b['junctional_confidence'] = 'moderate'
        if str(b.get('label', 'N')) in blocked:
            continue
        if prev_rr < max(MIN_ESCAPE_PAUSE_MS, baseline * ESCAPE_RATIO):
            continue
        # A long RR caused by an unreadable/artifact segment is not an escape.
        if segments:
            t = times[i]
            bad = any(float(s.get('start_sec', -1)) <= t <= float(s.get('end_sec', -1))
                      and str(s.get('label', '')).lower() in
                      {'artifact', 'unidentified', 'ventricular fibrillation', 'asystole'}
                      for s in segments)
            if bad:
                continue
        qrs = b.get('qrs_ms')
        if qrs is None:
            continue
        p = _p_measure(reader, times[i])
        p_present = bool(p and p.get('p_present'))
        qrs_ms = float(qrs)
        if qrs_ms >= WIDE_QRS_MS:
            kind = 'ventricular'
        elif p_present:
            kind = 'atrial'
        else:
            kind = 'junctional'
        b['escape_type'] = kind
        b['escape_pause_ms'] = round(prev_rr, 1)
        b['escape_qrs_ms'] = round(qrs_ms, 1)
        b['escape_p_present'] = p_present
        b['escape_confidence'] = 'moderate' if p is not None else 'low'
    return out


def summarize_escape_beats(beats) -> Dict[str, Any]:
    """Return report-only counts; does not alter PVC/PAC totals."""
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
