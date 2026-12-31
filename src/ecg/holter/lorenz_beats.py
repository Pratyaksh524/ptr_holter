"""Lorenz (RR scatter) points of a recording, one per beat, with the class
the filter buttons of both Lorenz plots (REPLAY and the LORENZ tab) use.

A point is beat n: x = RR(n), the interval that ends on it, y = RR(n+1), the
interval to the very next beat -- always the real next beat, whatever filter
is on (the old plots filtered the RRs first and then paired each with the
next one of the same class: a PVC's RR with the RR of a PVC minutes later).

The beats are the PVC / PAC detector's (ectopic_beats_detector -- the same
beats as the report's VE / SVE, the Template cards and Full Disclosure), not
the live 5 s chunks' labels (a healthy human recording read 124 S there, 13
here). The class of a beat (beat_class), first rule that holds -- the way
a clinical Holter counts (2026-12-04, the user's choice):
  P      a paced beat (detector 'P': a pacing spike made it) -- before the
         segment rules: the pacing spikes themselves made the segment
         detector read a paced rhythm as Unidentified (muscle noise) or AF
         (2026-11-27_14-23-01 / 14-38-41)
  Other  inside an auto Ventricular Fibrillation segment (waves, not beats)
  X      artifact: a beat inside an auto "Artifact" segment -- the Full
         Disclosure Artifact label (50 / 60 Hz mains). The user's choice
         (2026-12-04): X Total is those beats, and they are not counted
         again as N / V / S (before, they were both: 1529 X on 2026-11-28
         15:04:51, 1520 of them in the total as N too)
  U      unidentified: a complex whose QRS could not be read (detector 'Q')
         or any beat inside an auto "Unidentified" segment (muscle noise,
         a test signal, a lead off) -- the Unidentified label has these.
         The detector calls a beat there 'N' when its shape is the
         dominant beat's (since 2026-12-08, for the HRV NN run); here it
         is still U
  V      a PVC (detector 'V') or a beat of an auto Ventricular Tachycardia
         -- every beat of a VT run is a ventricular beat
  S      a PAC (detector 'S') or a beat of an auto SVT segment -- every beat
         of an SVT run is a supraventricular ectopic beat
  AF     a beat of an auto Atrial Fibrillation / Atrial Flutter segment
         (a rhythm, its beats are not SVE)
  VE     ventricular escape (automatic escape annotation or the doctor's E
         mark under V); AE is atrial escape and JE is junctional escape. Their
         real long preceding R-R is retained and none is part of the N cloud
  N      a normal beat (detector 'N') anywhere else (sinus rhythm, sinus
         brady / tachy, AV blocks, BBB: their QRS is the conducted one)
  Other  anything else
A beat whose label the doctor changed (beat_label_edits: 'edited') has been
read, so it is not noise: the VFib, Artifact and Unidentified segment rules
(Other, X, U) are skipped for it -- a 'Q' the doctor calls N inside an
Unidentified segment is N, one called V is V; one the doctor calls 'Q' is
still U. The other rules hold as for any beat.
"Other" points are left out of the plots (and the RR trend) altogether. The
summary numbers (report_generator.recording_stats: OVERVIEW / REPLAY; the
report's report_count_beats) count the same classes: V Total = V, S Total =
S, X Total = X, Total = N + V + S + AF + P (X, U and VFib left out) -- but a
beat the detector itself labelled V / S under an Artifact label is counted
V / S there, not X (report_generator.keep_detector_ectopic_under_artifact,
the report since 2026-12-22, OVERVIEW / REPLAY since 2026-12-29), and a
junctional premature beat is not in S / X Total but in Total and its own row
(junctional_premature_class; since 2026-12-31 every beat Full Disclosure marks
JP). The Lorenz plots'
points (lorenz_points) have the Artifact exception too since 2026-12-30
(the user: "Lorenz ko bhi report wala exception de do" -- on
2026-12-23_12-22-57 the tiles said VE 85 and the plot V 0, all 85 PVCs
under a 14 min Artifact label). Since 2026-12-31 a junctional premature beat
is JP there by the same rule, so the plot's count is the "Junctional
premature" row's (same recording: 12, 5 of them S, 5 X, 1 U and 1 N before): the
plots' J button shows JP and, from its menu, JE (the user: "lorenz me J name
se option dedo jisme JP default ho or uske dropdown me Junctional escape bhi
aaye"). A beat with none before or after it has no point.
beat_classes / saved_beat_classes themselves have neither: X, and S / N.
Results are read from the saved analysis (recording_analysis); None when it
is not there, and the plots then keep their old live-chunk points.
"""

import os
from typing import List, Optional, Tuple

CLASS_NAMES = {
    'N': 'normal (sinus)', 'S': 'supraventricular', 'V': 'ventricular', 'P': 'paced',
    'E': 'escape', 'VE': 'ventricular escape', 'AE': 'atrial escape',
    'JE': 'junctional escape', 'JP': 'junctional premature', 'AF': 'AF / atrial flutter',
    'X': 'artifact', 'U': 'unidentified', 'Other': 'other',
}

# The plots' filter buttons that hold two classes (LORENZ tab and REPLAY): a
# click on the button shows the first, its menu has both.
BUTTON_CLASSES = {'S': ('S', 'AE'), 'J': ('JP', 'JE'), 'V': ('V', 'VE')}
# What a button says before its count, where that is not the class itself.
BUTTON_NAMES = {'all': 'All', 'U': 'Unidentified', 'JP': 'J'}

_U_LABELS = ('Unidentified',)
_X_LABELS = ('Artifact',)        # the Full Disclosure Artifact label (50 / 60 Hz mains)
_VF_LABELS = ('Ventricular Fibrillation',)
_VT_LABELS = ('Ventricular Tachycardia',)
_SVT_LABELS = ('Supraventricular Tachycardia (SVT)',)
_AF_LABELS = ('Atrial Fibrillation', 'Atrial Flutter')


def button_class(button: str, current: str) -> str:
    """The class the filter button `button` stands for while the filter is
    `current`: the one of its two classes picked in its menu, else its first
    (BUTTON_CLASSES). The button is on when that is `current`."""
    classes = BUTTON_CLASSES.get(button, (button,))
    return current if current in classes else classes[0]


def is_junctional_premature(beat) -> bool:
    """True for a beat Full Disclosure marks JP (holter_full_disclosure.
    ectopic_mark_code reads this): escape_detection marked it junctional
    premature, it is no escape beat, and the doctor has not relabelled it.
    The one rule of every junctional premature count -- report page 1,
    OVERVIEW, both Lorenz plots' J button, the TEMPLATE JP cards, the event
    list (2026-12-31, the user: "FD me jitne hai, vo sahi hai, ussi k
    according sabme dikhna chaiye"). Before, on 2026-12-23_12-22-57 (12
    marks): the row 12, the J button 5 (class S only)."""
    return (bool(beat.get('junctional_premature')) and not beat.get('edited')
            and str(beat.get('escape_type') or '').lower() not in ('ventricular', 'atrial', 'junctional'))


def junctional_premature_class(beat, cls: str, name: str = 'J') -> str:
    """The report class of `beat`, `cls` by beat_classes and the Artifact
    exception: `name` for a junctional premature beat, wherever it lies
    (sinus, SVT, AF, under Artifact, Unidentified or VFib: counted in Total,
    not as SVE) -- but one in a VT run stays 'V', so V Total and the V runs
    stay whole; it is in the junctional premature count as well."""
    return name if cls != 'V' and is_junctional_premature(beat) else cls


def _spans(segments, labels):
    out = []
    for s in segments or []:
        if str(s.get('label', '')) in labels:
            try:
                out.append((float(s['start_sec']), float(s['end_sec'])))
            except (KeyError, TypeError, ValueError):
                continue
    return out


def _inside(t: float, spans) -> bool:
    return any(a <= t <= b for a, b in spans)


def beat_classes(beats, segments) -> List[str]:
    """The class of every beat of `beats` (the PVC / PAC detector's, in
    their order, with the doctor's beat labels) against the auto `segments`
    (with the doctor's label changes): the rules in the module docstring."""
    u_spans = _spans(segments, _U_LABELS)
    x_spans = _spans(segments, _X_LABELS)
    vf_spans = _spans(segments, _VF_LABELS)
    vt_spans = _spans(segments, _VT_LABELS)
    svt_spans = _spans(segments, _SVT_LABELS)
    af_spans = _spans(segments, _AF_LABELS)

    def classify(b) -> str:
        t = float(b.get('timestamp', 0.0) or 0.0)
        lab = str(b.get('label', 'N'))
        if lab == 'P':
            return 'P'
        if lab == 'E' or b.get('escape_type'):
            return {'ventricular': 'VE', 'atrial': 'AE', 'junctional': 'JE'}.get(
                b.get('escape_type'), 'VE')
        read = bool(b.get('edited'))         # the doctor's label: not noise
        if not read and _inside(t, vf_spans):
            return 'Other'
        if not read and _inside(t, x_spans):
            return 'X'
        if lab == 'Q' or (not read and _inside(t, u_spans)):
            return 'U'
        if lab == 'V' or _inside(t, vt_spans):
            return 'V'
        if lab == 'S' or _inside(t, svt_spans):
            return 'S'
        if _inside(t, af_spans):
            return 'AF'
        if lab == 'N':
            return 'N'
        return 'Other'
    return [classify(b) for b in beats or []]


def saved_beat_classes(session_dir: str):
    """(beats sorted by time, their classes) of the recording in
    `session_dir` from its saved PVC / PAC beats and auto segments (the
    doctor's beat and segment label changes included); None when they are
    not saved."""
    if not session_dir:
        return None
    path = os.path.join(session_dir, 'recording.ecgh')
    if not os.path.exists(path):
        return None
    try:
        from .auto_segment_arrthymia_detection import get_cached_detection
        from .beat_label_edits import edited_cached_beats
        from .auto_segment_edits import apply_edits_to_segments
        beats = edited_cached_beats(path)       # the doctor's beat labels (beat_label_edits)
        # the doctor's label changes count (auto_segment_edits)
        segments = apply_edits_to_segments(get_cached_detection(path), session_dir)
    except Exception as e:
        print(f"[Lorenz] Could not read the saved beats: {e}")
        return None
    if beats is None or segments is None:
        return None
    beats = sorted(beats, key=lambda b: float(b.get('timestamp', 0.0) or 0.0))
    return beats, beat_classes(beats, segments)


def lorenz_points(session_dir: str) -> Optional[List[Tuple[float, float, float, str]]]:
    """[(t of beat n (s), RR(n) ms, RR(n+1) ms, class, junctional premature)]
    of every beat that has a beat before and after it; None when the recording's PVC / PAC beats
    or auto segments are not saved. The class is saved_beat_classes' with
    the report's Artifact exception (report_generator.
    keep_detector_ectopic_under_artifact; module docstring): a beat the
    detector or the doctor labelled V / S under an Artifact label is V / S,
    as the VE / SVE numbers beside the plot count it -- not X; and a
    junctional premature beat is JP (junctional_premature_class). The last
    field is True for every one of those, the ones in a VT run too (class V):
    the J button counts and shows them all (class_counts, plot_data)."""
    got = saved_beat_classes(session_dir)
    if got is None:
        return None
    beats, classes = got
    from .report_generator import keep_detector_ectopic_under_artifact
    classes = keep_detector_ectopic_under_artifact(beats, classes)
    classes = [junctional_premature_class(b, c, 'JP') for b, c in zip(beats, classes)]
    times = [float(b.get('timestamp', 0.0) or 0.0) for b in beats]
    points = []
    for n in range(1, len(beats) - 1):
        rr = (times[n] - times[n - 1]) * 1000.0
        rr_next = (times[n + 1] - times[n]) * 1000.0
        if rr <= 0 or rr_next <= 0:
            continue
        cls = classes[n]
        if cls == 'Other':
            # not shown (VFib waves): no button for them and their white
            # cloud hid the real beats. (An unreadable 'Q' complex is U.)
            # The other points keep their real next beat (the times above).
            continue
        points.append((times[n], rr, rr_next, cls, is_junctional_premature(beats[n])))
    return points


def class_counts(points):
    """{class: how many of `points` (lorenz_points) its filter button shows}:
    the points of the class, for JP every junctional premature one."""
    from collections import Counter
    counts = Counter(p[3] for p in points)
    counts['JP'] = sum(1 for p in points if p[4])
    return counts


def plot_range(values) -> Tuple[float, float]:
    """The plots' axis range: 5th..95th percentile of the shown RRs, at least
    1000 ms wide, 50 ms margin (as before)."""
    import numpy as np
    lo = float(np.percentile(values, 5))
    hi = float(np.percentile(values, 95))
    if hi - lo < 250:
        center = float(np.median(values))
        lo, hi = center - 500.0, center + 500.0
    return max(0.0, lo - 50.0), hi + 50.0


def plot_data(points, filter_key: str):
    """(xs, ys, classes, rr_points, x_range, empty_text) for LorenzCanvas.
    set_data: the points of the filter's class (all of them for "all"; for
    "JP" every junctional premature one, as class JP -- one in a VT run is a
    V point otherwise).
    With none: empty lists and the text the canvas shows ("No ventricular
    beats") -- never the other classes' points in their place."""
    if filter_key == 'JP':
        shown = [(p[0], p[1], p[2], 'JP') for p in points if p[4]]
    else:
        shown = [p for p in points if filter_key == 'all' or p[3] == filter_key]
    if not shown:
        name = CLASS_NAMES.get(filter_key, filter_key)
        return [], [], [], [], None, (f"No {name} beats" if filter_key != 'all' else "No RR data")
    xs = [p[1] for p in shown]
    ys = [p[2] for p in shown]
    return xs, ys, [p[3] for p in shown], [(p[0], p[1], p[3]) for p in shown], plot_range(xs + ys), None
