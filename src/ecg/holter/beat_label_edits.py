"""A doctor's changes to the labels of single beats -- the PVC / PAC
detector's N / S / V / Q / P (ectopic_beats_detector) -- kept with the
recording.

On the HISTOGRAM tab, a right-click on a beat tile opens the labels below;
the one picked replaces the beat's label (2026-12-09, the user: a Q beat the
doctor reads as N or V). The change is saved in the recording folder
(beat_label_edits.json) and applied wherever the detector's beats are read:
the report and its summary numbers (OVERVIEW / REPLAY), Lorenz (both plots),
HRV (the NN intervals), the HISTOGRAM tab, Full Disclosure, the event lists,
the Template cards, the sleep apnea screening. A changed beat carries
'edited': True and 'original_label' (the detector's label).

A changed beat is one the doctor has read, so it is not noise:
lorenz_beats.beat_classes does not put it under the noise rules of the
segment around it (Unidentified -> U, Artifact -> X, Ventricular
Fibrillation -> left out); the rhythm rules (VT -> V, SVT -> S,
AF / Flutter -> AF) still hold, as for any beat. 'Q' is still U.

Reanalyse (recording_analysis.discard_doctor_changes) takes the file off
the recording with the doctor's other changes (to discarded_changes/). A
change finds its beat by time and the detector's label (as auto_segment_edits
does for segments): when a new detector result moves the beat or gives it
another label, the change is not applied.

A beat changed from V loses its R-on-T marks (only a PVC has them); one
changed to V has none (the detector judges R-on-T on its own PVCs).

This module is not imported by the detectors, so it is not part of their
cache fingerprint: changing it does not throw saved analyses away.
"""

import json
import os
from collections import OrderedDict
from typing import Any, Dict, List, Optional

EDITS_FILENAME = 'beat_label_edits.json'

# The labels a doctor can give a beat: label -> its name in the menu.
# Paced ('P') is not one: the detector calls a beat paced from its pacing
# spike, a doctor's label cannot add one.
LABELS = OrderedDict([
    ('N', 'Normal'),
    ('S', 'SVE (PAC)'),
    ('V', 'VE (PVC)'),
    ('E', 'Escape beat'),
    ('Q', 'Unreadable (Q)'),
])

_SAME_SEC = 0.02     # a saved change finds its beat by time within this (beats are >= 0.2 s apart)

# keys only a PVC has (ectopic_beats_detector.mark_r_on_t) / only a paced beat
_V_ONLY_KEYS = ('r_on_t', 'r_on_t_index', 'r_on_t_coupling_ms', 'r_on_t_qt_ms')
_P_ONLY_KEYS = ('pace',)
_ESCAPE_KEYS = ('escape_type', 'escape_pause_ms', 'escape_qrs_ms',
                'escape_p_present', 'escape_confidence',
                # a junctional escape rhythm's beat (escape_detection)
                'escape_rhythm', 'escape_rhythm_rr_ms', 'escape_rhythm_qtc_ms')


def _path(session_dir: str) -> str:
    return os.path.join(session_dir, EDITS_FILENAME)


def load_edits(session_dir: Optional[str]) -> List[Dict[str, Any]]:
    """[{t (s), original_label, label}] -- the detector's beat (its time and
    label) and the label the doctor gave it."""
    if not session_dir:
        return []
    try:
        with open(_path(session_dir), 'r', encoding='utf-8') as f:
            data = json.load(f)
    except (OSError, ValueError):
        return []
    out = []
    for e in data if isinstance(data, list) else []:
        try:
            row = {'t': float(e['t']), 'original_label': str(e['original_label']),
                   'label': str(e['label'])}
            if e.get('escape_type') in ('atrial', 'junctional', 'ventricular'):
                row['escape_type'] = e['escape_type']
            out.append(row)
        except (KeyError, TypeError, ValueError):
            continue
    return out


def save_edits(session_dir: str, edits: List[Dict[str, Any]]) -> bool:
    """Write the changes (in time order); none left: the file removed.
    False when it could not be written."""
    path = _path(session_dir)
    try:
        if not edits:
            if os.path.exists(path):
                os.remove(path)
            return True
        with open(path + '.tmp', 'w', encoding='utf-8') as f:
            json.dump(sorted(edits, key=lambda e: e['t']), f, indent=2)
        os.replace(path + '.tmp', path)
        return True
    except OSError as e:
        print(f"[Beat label edits] Could not save {EDITS_FILENAME}: {e}")
        return False


def edits_state(session_dir: Optional[str]):
    """(size, mtime ns) of the changes file, None without one -- for a
    reader that keeps the beats it read."""
    if not session_dir:
        return None
    try:
        st = os.stat(_path(session_dir))
        return (st.st_size, st.st_mtime_ns)
    except OSError:
        return None


def _session_dir_of(path: Optional[str]) -> Optional[str]:
    return os.path.dirname(os.path.abspath(path)) if path else None


def apply_beat_edits(beats, session_dir: Optional[str]):
    """The detector's `beats` with the doctor's labels: a changed beat is a
    copy with the new 'label', 'edited' True and 'original_label' (and
    without the R-on-T / pace keys its new label cannot have); the others are
    the beats themselves, in the same order. The list itself when there is no
    change. None stays None."""
    if beats is None:
        return None
    edits = load_edits(session_dir)
    if not edits:
        return beats
    times = []
    for b in beats:
        try:
            times.append(float(b.get('timestamp', 0.0) or 0.0))
        except (TypeError, ValueError):
            times.append(float('nan'))
    order = sorted((t, k) for k, t in enumerate(times) if t == t)
    sorted_t = [t for t, _k in order]
    import bisect
    out = list(beats)
    for e in edits:
        j = bisect.bisect_left(sorted_t, e['t'] - _SAME_SEC)
        while j < len(sorted_t) and sorted_t[j] <= e['t'] + _SAME_SEC:
            k = order[j][1]
            b = beats[k]
            if str(b.get('label', 'N')) == e['original_label']:
                new = dict(b)
                new['label'] = e['label']
                new['edited'] = True
                new['original_label'] = e['original_label']
                if e['label'] != 'V':
                    for key in _V_ONLY_KEYS:
                        new.pop(key, None)
                if e['label'] != 'P':
                    for key in _P_ONLY_KEYS:
                        new.pop(key, None)
                if e['label'] == 'E':
                    # E is the doctor's explicit escape-beat mark.  The
                    # V/S dropdown supplies the subtype; old E edits without
                    # that field remain ventricular for backward compatibility.
                    new['escape_type'] = (e.get('escape_type') or
                                          new.get('escape_type') or 'ventricular')
                    new['escape_confidence'] = 'manual'
                else:
                    for key in _ESCAPE_KEYS:
                        new.pop(key, None)
                out[k] = new
                break
            j += 1
    return out


def edited_cached_beats(path: Optional[str]):
    """ectopic_beats_detector.get_cached_ectopic_beats(path) with the
    doctor's labels (apply_beat_edits); None when the beats are not saved."""
    from .ectopic_beats_detector import get_cached_ectopic_beats
    return apply_beat_edits(get_cached_ectopic_beats(path), _session_dir_of(path))


def set_beat_label(session_dir: str, t: float, original_label: str, new_label: str,
                   escape_type: Optional[str] = None) -> bool:
    """Give the detector's beat at `t` (its own label `original_label`) the
    label `new_label` and save it; back to the detector's own label removes
    the change. False when the file could not be written."""
    if new_label not in LABELS and new_label != original_label:
        raise ValueError(f"not a beat label: {new_label!r}")
    if escape_type not in (None, 'atrial', 'junctional', 'ventricular'):
        raise ValueError(f"not an escape subtype: {escape_type!r}")
    t = float(t)
    edits = [e for e in load_edits(session_dir)
             if not (abs(e['t'] - t) <= _SAME_SEC and e['original_label'] == original_label)]
    if new_label != original_label or new_label == 'E':
        edit = {'t': t, 'original_label': str(original_label), 'label': str(new_label)}
        if new_label == 'E' and escape_type:
            edit['escape_type'] = escape_type
        edits.append(edit)
    return save_edits(session_dir, edits)
