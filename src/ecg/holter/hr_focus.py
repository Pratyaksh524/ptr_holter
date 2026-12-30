"""Heart-rate focus points of a recording -- the EDIT SEGMENTS cards: Max /
Min HR and Sinus Max / Min HR, each with the moment (s) it happens.

Max / Min: the report's page-1 Heart Rate (report_generator.hr_beat_pairs,
_hr_min_avg_max): the PVC / PAC detector's beats, the fastest / slowest mean
RR of HR_AVG_BEATS beats in a row, the pairs with an unreadable 'Q' beat or
inside Ventricular Fibrillation / Unidentified / Asystole left out -- the
same value at the same time as the report, OVERVIEW and REPLAY. (Until
2026-12-09 the Full Disclosure strip's own beats, one RR each: 273 bpm on
artifact waves at 2026-10-29 16:39:52.)

Sinus Max / Min: read as Max / Min are -- the fastest / slowest mean RR of
HR_AVG_BEATS beats in a row (the same number of pairs as Max / Min,
report_generator._hr_window_width; centiseconds, the first stretch with it)
-- but only from stretches whose every interval is a sinus one:
  - both of its beats are the PVC / PAC detector's 'N' and next to each
    other (no PVC, PAC or unclassified beat between them),
  - neither beat is inside a non-sinus auto segment (NON_SINUS_LABELS, with
    the doctor's label changes) or an Asystole span, and the pair touches no
    span Max / Min leave out (Unidentified, VFib, Asystole),
  - it is within SINUS_STEP_FRACTION of the interval before it in the
    stretch: a dropped beat, a missed or an extra beat is not the sinus
    rate. On 2026-11-12_13-54-02 a wide beat 326 ms early at 14:07:59.21 and
    the 2248 ms gap after it read 184 / 27 bpm, and every 8th beat dropped
    (1500 ms) at 13:57:51-13:58:21 read 40 bpm.
So every sinus stretch is one of Max / Min's: Sinus Max is never above Max
HR, Sinus Min never below Min HR (as in a clinical Holter: the sinus rate is
part of the heart rate). None when no sinus stretch is that long.
Was:
  - until 2026-12-29 one sinus N-N interval alone (2026-12-14_11-13-55:
    Sinus Max 96 bpm at 11:58:42 with Max HR 94 at 11:58:40;
    2026-11-13_12-24-38: Sinus Max 90 at 12:24:52, Max HR 82; 6 of 9
    analysed copies had Sinus Max above Max HR or Sinus Min below Min HR);
  - before that (summary_utils.derive_hr_focus_summary) the live 5 s chunk
    with the highest / lowest mean HR among chunks whose live labels looked
    sinus -- 50 bpm at 14:08:42 on 2026-11-12_13-54-02, inside Ventricular
    Fibrillation.

Everything is read from the saved analysis (recording_analysis); a value
whose source is not saved is None and the caller keeps its old one.
"""

import os
from typing import Dict, Optional, Tuple

# Auto segment labels that are not sinus rhythm (auto_segment_edits.LABEL_GROUPS
# names). Sinus rhythm with 1st-degree AV block or a bundle branch block,
# sinus brady / tachy / arrhythmia stay sinus. Plain "Tachycardia" /
# "Bradycardia" are the detector's labels when it could not confirm P waves.
NON_SINUS_LABELS = (
    'Ventricular Fibrillation', 'Ventricular Tachycardia',
    'Third-degree AV Block', 'Second-degree AV Block (Mobitz II)',
    'Second-degree AV Block (2:1)', 'Second-degree AV Block (Mobitz I)',
    'Atrial Fibrillation', 'Atrial Flutter', 'Supraventricular Tachycardia (SVT)',
    'Atrial Tachycardia', 'Tachycardia', 'Bradycardia',
    'Unidentified', 'Artifact',
)

# An N-N interval more than this far from the one before it is not counted.
SINUS_STEP_FRACTION = 0.20

# Pairs the report's HR leaves out (report_generator, page-1 Heart Rate).
_REPORT_HR_SKIP_LABELS = ('Unidentified', 'Ventricular Fibrillation')

Point = Tuple[float, float]          # (bpm, time of the pair's first beat, s)


def _spans(items, labels=None):
    out = []
    for s in items or []:
        if labels is not None and str(s.get('label', '')) not in labels:
            continue
        try:
            out.append((float(s['start_sec']), float(s['end_sec'])))
        except (KeyError, TypeError, ValueError):
            continue
    return out


def _sinus_extremes(beats, bad_spans, skip_spans, width, hr) -> Tuple[Optional[Point], Optional[Point]]:
    """(fastest, slowest) sinus heart rate as (bpm, the stretch's first beat
    s), each None when there is none (see the module note): stretches of
    `width` sinus intervals in a row (`width`: _hr_window_width of the Max /
    Min pairs), read by report_generator._hr_windows as Max / Min are.
    `skip_spans`: the spans the Max / Min pairs leave out; `bad_spans`: the
    non-sinus segments and Asystole; `hr`: Max / Min (_hr_min_avg_max). A
    sinus stretch as fast as Max HR to the centisecond (RRs within 10 ms are
    equal there) is Max HR, so the value is never above it -- likewise Min."""
    from .report_generator import _hr_windows

    def inside(t):
        return any(a <= t <= b for a, b in bad_spans)

    if not width or not hr:
        return None, None
    # the beats in hr_beat_pairs' order, so a sinus pair is one of its pairs
    seq = sorted((float(b.get('timestamp', 0.0) or 0.0), str(b.get('label', 'N'))) for b in beats or [])
    chains, chain = [], []             # stretches of sinus intervals in a row
    for (t0, l0), (t1, l1) in zip(seq, seq[1:]):
        rr = t1 - t0
        sinus = (l0 == 'N' and l1 == 'N' and rr > 0 and not inside(t0) and not inside(t1)
                 and not any(s <= t1 and t0 <= e for s, e in skip_spans))
        if sinus and chain and abs(rr - chain[-1][2]) <= SINUS_STEP_FRACTION * chain[-1][2]:
            chain.append((t0, t1, rr))
            continue
        if chain:
            chains.append(chain)
        # a sinus interval too far from the one before starts a new stretch
        chain = [(t0, t1, rr)] if sinus else []
    if chain:
        chains.append(chain)
    fast = slow = None
    for ch in chains:
        for cs, mean_rr, t_first in _hr_windows(ch, width):
            if slow is None or cs > slow[0]:
                slow = (cs, mean_rr, t_first)
            if fast is None or cs < fast[0]:
                fast = (cs, mean_rr, t_first)
    fastest = (min(60.0 / fast[1], float(hr['max'])), fast[2]) if fast else None
    slowest = (max(60.0 / slow[1], float(hr['min'])), slow[2]) if slow else None
    return fastest, slowest


def hr_focus_points(session_dir: str) -> Dict[str, Optional[Point]]:
    """{'max_hr', 'min_hr', 'sinus_max_hr', 'sinus_min_hr'} -> (bpm, s) or
    None (its source not saved / nothing to read)."""
    out: Dict[str, Optional[Point]] = {'max_hr': None, 'min_hr': None,
                                       'sinus_max_hr': None, 'sinus_min_hr': None}
    path = os.path.join(session_dir or '', 'recording.ecgh')
    if not session_dir or not os.path.exists(path):
        return out
    try:
        from .auto_segment_arrthymia_detection import get_cached_asystole, get_cached_detection
        from .auto_segment_edits import apply_edits_to_segments
        segments = apply_edits_to_segments(get_cached_detection(path), session_dir) or []
        asystole = get_cached_asystole(path) or []
    except Exception as e:
        print(f"[HR focus] auto segments unavailable: {e}")
        segments, asystole = [], []

    try:
        from .beat_label_edits import edited_cached_beats
        beats = edited_cached_beats(path)       # the doctor's beat labels (beat_label_edits)
    except Exception as e:
        print(f"[HR focus] PVC / PAC beats unavailable: {e}")
        beats = None
    if not beats:
        return out

    # Max / Min: exactly the report's page-1 numbers
    skip = _spans(segments, _REPORT_HR_SKIP_LABELS) + _spans(asystole)
    pairs, hr = [], None
    try:
        from .report_generator import _hr_min_avg_max, hr_beat_pairs
        pairs = hr_beat_pairs(beats, skip)
        hr = _hr_min_avg_max(pairs)
        if hr:
            out['max_hr'] = (float(hr['max']), float(hr['max_t']))
            out['min_hr'] = (float(hr['min']), float(hr['min_t']))
    except Exception as e:
        print(f"[HR focus] Max / Min HR unavailable: {e}")

    # Sinus Max / Min: Max / Min's stretches of sinus N-N intervals only
    try:
        from .report_generator import _hr_window_width
        bad = _spans(segments, NON_SINUS_LABELS) + _spans(asystole)
        out['sinus_max_hr'], out['sinus_min_hr'] = _sinus_extremes(
            beats, bad, skip, _hr_window_width(pairs), hr)
    except Exception as e:
        print(f"[HR focus] sinus HR unavailable: {e}")
    return out
