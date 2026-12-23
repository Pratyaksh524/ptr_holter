"""Heart-rate turbulence (HRT) from the analysed beat annotations.

The implementation follows the ISHNE HRT consensus: isolated premature
ventricular beats are used as triggers, turbulence onset (TO) is calculated
from the two RR intervals before and after the compensatory pause, and
turbulence slope (TS) is the steepest five-point regression in the first
15 post-PVC sinus intervals.  HRT is an RR/timing analysis; the beat labels
come from the existing 12-lead ectopy classifier and doctor edits.
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np


MIN_VALID_EVENTS = 5
POST_INTERVALS = 15
MIN_RR_MS = 300.0
MAX_RR_MS = 2000.0
PREMATURITY_FRACTION = 0.80
PAUSE_FRACTION = 1.20


def _rr(value) -> Optional[float]:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return v if MIN_RR_MS <= v <= MAX_RR_MS else None


def _is_n(beat: dict) -> bool:
    return (str(beat.get('label', '')).strip().upper() in {'N', 'NORMAL', 'SINUS'}
            and not beat.get('is_artifact') and not beat.get('escape_type'))


def _regression_slope(values: np.ndarray) -> float:
    x = np.arange(values.size, dtype=float)
    return float(np.polyfit(x, values, 1)[0])


def _candidate(beats, i: int):
    """Return one accepted tachogram around beat i, or None."""
    if i < 5 or i + 2 + POST_INTERVALS >= len(beats):
        return None
    if str(beats[i].get('label', '')).strip().upper() not in {'V', 'PVC', 'VE'}:
        return None
    # An HRT trigger must be isolated: sinus before and after the PVC.
    if not _is_n(beats[i - 1]) or not _is_n(beats[i + 1]):
        return None
    if any(not _is_n(beats[j]) for j in range(i + 2, i + 2 + POST_INTERVALS)):
        return None

    pre5 = [_rr(beats[j].get('rr_ms')) for j in range(i - 5, i)]
    pre2 = [_rr(beats[j].get('rr_ms')) for j in (i - 2, i - 1)]
    coupling = _rr(beats[i].get('rr_ms'))
    pause = _rr(beats[i + 1].get('rr_ms'))
    post = [_rr(beats[j].get('rr_ms')) for j in range(i + 2, i + 2 + POST_INTERVALS)]
    if any(v is None for v in pre5 + pre2 + [coupling, pause] + post):
        return None

    baseline = float(np.mean(pre5))
    if coupling > PREMATURITY_FRACTION * baseline:
        return None
    if pause < PAUSE_FRACTION * baseline:
        return None
    # Reject a noisy/missed interval around the trigger.  This is the
    # consensus filter against large beat-to-beat jumps and false PVCs.
    # The coupling interval and compensatory pause are intentionally
    # different from the sinus RR.  Apply the false-beat/noise jump filter
    # to the sinus intervals, not to those two defining PVC intervals.
    sinus_rr = np.asarray(pre5 + post, dtype=float)
    if np.any(np.abs(np.diff(sinus_rr)) > 200.0):
        return None
    if np.any(np.abs(np.asarray(pre5) - baseline) > 0.20 * baseline):
        return None

    # Reference-style tachogram positions are -3 ... +17.  -3 and +17 are
    # context points; TO uses -2/-1 and the first two post-pause points.
    context_pre = _rr(beats[i - 3].get('rr_ms'))
    context_post = _rr(beats[i + 2 + POST_INTERVALS].get('rr_ms'))
    if context_pre is None or context_post is None:
        return None
    sequence = np.asarray([context_pre, pre2[0], pre2[1], coupling, pause] + post + [context_post], dtype=float)
    to = 100.0 * ((post[0] + post[1]) - (pre2[0] + pre2[1])) / (pre2[0] + pre2[1])
    local_slopes = [_regression_slope(np.asarray(post[j:j + 5], dtype=float))
                    for j in range(POST_INTERVALS - 4)]
    return {
        'timestamp': float(beats[i].get('timestamp', 0.0) or 0.0),
        'sequence': sequence,
        'to': float(to),
        'ts': max(local_slopes) if local_slopes else None,
        'coupling_ms': float(coupling),
        'pause_ms': float(pause),
    }


def calculate_hrt(beats) -> Dict[str, object]:
    """Calculate HRT from ordered analysed beats."""
    events = []
    for i in range(len(beats or [])):
        item = _candidate(beats, i)
        if item is not None:
            events.append(item)

    if events:
        sequences = np.vstack([e['sequence'] for e in events])
        tachogram = np.mean(sequences, axis=0)
        post = tachogram[5:5 + POST_INTERVALS]
        slopes = [_regression_slope(post[j:j + 5]) for j in range(POST_INTERVALS - 4)]
        ts = max(slopes) if slopes else None
        to = float(np.mean([e['to'] for e in events]))
        tachogram_min = np.min(sequences, axis=0)
        tachogram_max = np.max(sequences, axis=0)
    else:
        tachogram = np.full(3 + 1 + 1 + POST_INTERVALS + 1, np.nan)
        tachogram_min = tachogram.copy()
        tachogram_max = tachogram.copy()
        to, ts = None, None

    if not events:
        status = 'No valid HRT events; HRT not assessable'
        classification = 'Not assessable'
    elif len(events) < MIN_VALID_EVENTS:
        status = 'Insufficient eligible PVCs for reliable HRT'
        classification = 'Not reliable'
    else:
        to_normal = to is not None and to < 0.0
        ts_normal = ts is not None and ts > 2.5
        classification = 'Normal HRT' if to_normal and ts_normal else 'Abnormal HRT'
        status = classification
    return {
        'events': events,
        'tachogram': tachogram,
        'tachogram_min': tachogram_min,
        'tachogram_max': tachogram_max,
        'positions': np.arange(-3, 18, dtype=int),
        'to': to,
        'ts': ts,
        'eligible_pvcs': len(events),
        'total_pvcs': sum(1 for b in (beats or []) if str(b.get('label', '')).strip().upper() in {'V', 'PVC', 'VE'}),
        'status': status,
        'classification': classification,
        'minimum_events': MIN_VALID_EVENTS,
        'reference': {'to': '< 0%', 'ts': '> 2.5 ms/RR'},
    }


def hrt_from_session(session_dir: str) -> Optional[Dict[str, object]]:
    """Load the same doctor-edited beat stream used by the Holter UI."""
    if not session_dir:
        return None
    try:
        from .beat_label_edits import edited_cached_beats
        beats = edited_cached_beats(session_dir + '/recording.ecgh')
    except Exception:
        return None
    if not beats:
        return None
    return calculate_hrt(beats)
