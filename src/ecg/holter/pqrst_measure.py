"""P / QRS / T measurement of recorded beats, beat by beat, for display
(Full Disclosure top bar, report). Parts of it are used by arrhythmia
detection too: the auto detector (choose_p, frame_status, ...), the ectopic
beat detector's QRS width (_global_qrs) and the escape step
(escape_detection, which also reads the junctional fields of
_junctional_fields).

Measured against the Fluke ProSim 8 reference table
(ecg.metrics.reference_intervals) on the "Test_case TT" recording
(2026-10-30_16-03-13), normal sinus 60-160 bpm: PR 168 ms (ref 166), QRS 90
(ref 85-91), QT 242-346 (ref 246-363, 4-17 ms short; tangent T end).

  - Beats: Pan-Tompkins on leads I, V1 and V6; a beat counts when >= 2 of
    them find it within 100 ms. One lead alone drops beats where its QRS
    shrinks (seen: V5 halved on LBBB-shaped beats, 7.5 s with no beat).
  - Mains (50 / 60 Hz) is first subtracted where it is present
    (mains_cancel.MainsCancelledReader on the read window), before anything
    else: the baseline medians below read the raw samples, and a 3.5 mV
    mains bent them -- on LBBB beats QRS read 180-204 ms (true 158) and QT
    564-616 ms (true 372) on a quarter of the beats (2026-11-17_11-37-06,
    11:38:11-21 and 11:39:01-11). Where there is no mains the samples are
    untouched.
  - Baseline wander, for P / PR and QRS: at <= 120 bpm (median RR >= 500
    ms) a cubic spline through every beat's PR-segment level (the 20-4 ms
    before its global QRS onset) is subtracted from each lead; faster, the
    two-stage median as before. The medians lean toward the QRS and T on a
    steep slope: with a respiration wander of 7 mV / s the PR segment sat
    0.25-0.5 mV off, PR read 70-80 or 204-220 ms (true 152) on a third of
    the beats and LBBB QRS 180-186 (true 158) (2026-11-17_11-37-06,
    11:37:46-58 and 11:38:46-11:39:04).
  - Baseline wander, for the T wave (QT): the two-stage median, as before.
    The spline there moved the T end on a human recording (a U wave and
    noise near the PR levels; 2026-10-30_13-51-44, QT spread 13 -> 44 ms);
    so under a steep wander a few T ends are still off (QT 560-640 on the
    steepest beats of 2026-11-17_11-37-06, 11:38:56-11:39:04 -- shown as
    '--' by the spread check).
  - P / PR: Lead II, 50/60 Hz notch + 0.5 Hz DFT high-pass + 25 Hz low-pass,
    measure_beat(strict_pr=True) at Lead II's own dominant QRS deflection
    (40 ms before to 100 ms after the beat). Without the high-pass a 0.36 Hz
    baseline wander moved PR 96-300 ms beat to beat at 150 bpm. The P / R
    amplitude collision check runs only when the beat's RR is under 333.3 ms
    (>= 180 bpm): on a 150 bpm sinus run with a small R it rejected the
    real P on every beat. Where the strict search finds no PR and RR >= 500
    ms, the non-strict search (most prominent wave) is used, as the bundle
    branch block rule does -- and also where the most prominent wave is
    >= 2.5x the strict pick's height above the PR segment (the level just
    before the global QRS onset), inside the strict search's own window
    (R-300 .. R-50 ms) and after the previous beat's T end: the strict pick
    is then the tall P's own undershoot or the PR segment itself (seen: PR
    70 beside 152 on RBBB beats, PR 132-164 beside 240 on Mobitz II beats,
    both under respiration wander, 2026-11-17_11-37-06 / 12-10-06). Was
    also: any strict pick within 3% of R of that level -> the most
    prominent wave; on INCART I13 (human) that dropped real P waves next to
    the QRS and PR went from 160 shown to '--' in 7 of 10 frames.
  - QRS: global, across leads I, II, aVL, V1, V2, V5, V6 (0.5-40 Hz +
    notch): from where their combined slope first rises above 10% of its
    peak to where it stays under 10% for 16 ms (20% when a discordant ST-T
    keeps it up) -- the bundle branch block rule's measurement. A single
    lead starts the QRS late (lead II: 32 ms before R, global: ~48 ms) and
    cuts off a slurred terminal S / R'.
  - QT: global QRS onset to the latest T end on leads II, V2, V3, V5; T end
    by the tangent method (see _t_end). The T wave is searched within the
    beat's own RR -- a fixed 600 ms window ran into the next beat's QRS at
    >= 120 bpm (QT 465-637 ms read). Lead II alone read QT 30 ms short.
    Not shown in Atrial Flutter (NO_QT_RHYTHMS: the F waves hide the T end).
"""

from typing import Any, Dict, Iterable, List, Optional, Sequence

import numpy as np
from scipy.signal import butter, filtfilt, savgol_filter

FRAME_SEC = 10.0
UNIDENTIFIED = 'Unidentified'
UNIDENTIFIED_COLOR = '#808080'

# A real ECG's lead I and V1 differ (correlation 0.37-0.72 on the test
# recording). The ProSim 8 performance waveforms (triangle / pulse / square
# trains) are the same signal on every lead: 0.96-1.00. Its VFib is too, so
# a frame with a rhythm label of its own (VFib ...) keeps that label.
IDENTICAL_LEADS = ('I', 'V1', 'V5')
IDENTICAL_LEADS_CORR = 0.95
# Among those, a test signal is mostly flat: the share of Lead II samples
# whose step is <= 0.2% of the range -- square wave 0.84, triangle / pulse
# trains 0.64-0.74; the simulator's VFib 0.03-0.21.
TEST_SIGNAL_FLAT_STEP = 0.002
TEST_SIGNAL_FLAT_FRACTION = 0.5
# A test wave that is not flat-stepped (a 10 Hz sine, a 2 Hz triangle) is
# still the same on every lead AND repeats cycle for cycle: the normalised
# autocorrelation of Lead II (_periodicity) is 0.99-1.0 for it. The
# simulator's VFib is the same on every lead too, but repeats nothing: 0.45-
# 0.50 in every VFib window of every recording (113 recordings, 10 s frames).
TEST_SIGNAL_PERIODICITY = 0.97
STATUS_CONTEXT_SEC = 2.0


def _periodicity(x, fs: float) -> float:
    """How exactly `x` repeats itself: the highest normalised (unbiased)
    autocorrelation at a lag past the first drop below 0.5 and up to half the
    signal -- ~1.0 for a periodic wave (sine / triangle / square, any
    frequency with >= 2 cycles), ~0.5 for the simulator's VFib, lower for
    anything else. 0.0 when it never drops below 0.5 or is too short."""
    x = np.asarray(x, dtype=float)
    x = x - float(np.mean(x))
    n = x.size
    if n < int(2 * fs) or not np.any(x):
        return 0.0
    f = np.fft.rfft(x, 2 * n)
    ac = np.fft.irfft(f * np.conj(f))[:n]
    r = (ac / np.maximum(n - np.arange(n), 1)) / (ac[0] / n)
    below = np.flatnonzero(r < 0.5)
    if below.size == 0:
        return 0.0
    lo, hi = int(below[0]), n // 2
    if hi <= lo + 2:
        return 0.0
    return float(np.max(r[lo:hi]))


def span_status(reader, start_sec: float, end_sec: float) -> str:
    """frame_status of a short stretch (one RR interval), judged on at least
    STATUS_CONTEXT_SEC of signal centred on it."""
    mid = 0.5 * (start_sec + end_sec)
    total = float(getattr(reader, 'duration_sec', end_sec) or end_sec)
    lo = max(0.0, min(start_sec, mid - STATUS_CONTEXT_SEC / 2.0))
    hi = min(total, max(end_sec, mid + STATUS_CONTEXT_SEC / 2.0))
    return frame_status(reader, lo, hi)

# Rhythms with no P wave to measure a PR from (or P waves not conducted).
NO_PR_RHYTHMS = (
    'atrial fibrillation', 'atrial flutter', 'ventricular fibrillation',
    'ventricular tachycardia', 'supraventricular tachycardia', 'third-degree av block', 'asystole',
)
NO_QRS_RHYTHMS = ('ventricular fibrillation', 'asystole')
# Rhythms whose QT is not measurable (2026-12-08, the user): in Atrial
# Flutter the ventricles still repolarise, but the F waves (~300 / min, held
# at a fixed place after each QRS by the fixed conduction) lie over the T
# wave, so its end can't be told from an F wave's. The tangent T end lands on
# whichever F wave is a hair deeper: 2026-11-28_15-04-51, Flutter 5:1 at 60
# bpm, QT 560 at 15:20:01 and 359 / 362 at 15:21:31 / 15:21:51 (the QT
# Dispersion page 566 at 15:20:01, 368 at 15:21:41). The doctor can measure
# it by hand on a lead where the T end shows. Atrial Fibrillation is not
# here: its f waves are small and not tied to the QRS, the T wave mostly
# shows, and a frame whose beats' QTs disagree is '--' already (the spread
# check). Callers pass the frame's Flutter segments whether or not "Auto
# Arrhythmia Detection" has been clicked (auto_segment_edits.rhythm_spans):
# the button only shows the marks.
NO_QT_RHYTHMS = ('atrial flutter',)
# summarize(narrow_qrs_non_ecg=True): on a 'non_ecg' / 'test_signal' frame
# with one of these rhythm segments, QRS is shown without the duty-cycle test.
# Matched as the whole label: 'ventricular tachycardia' is also inside
# 'supraventricular tachycardia (svt)'.
VT_QRS_RHYTHMS = ('ventricular tachycardia',)
# A VT's QRS is wide by definition; a narrower value is not taken from this
# rule (seen: 68 ms on a wide, large VT near the ADC rails,
# 2026-11-04_17-31-21 at 300 s) -- the frame goes on to the duty-cycle test
# as before.
VT_QRS_MIN_MS = 120.0
# PR changes beat to beat by definition: shown as a range.
VARIABLE_PR_RHYTHMS = ('second-degree av block (mobitz i)',)

# A value is shown for a frame when >= 75% of its beats have it and their
# spread (interquartile range) is within this many ms.
MIN_BEAT_FRACTION = 0.75
SPREAD_MS = {'pr_ms': 25.0, 'qrs_ms': 20.0, 'qt_ms': 30.0}
# Max QRS/RR duty cycle (each beat's own QRS as a fraction of its own RR)
# for summarize(narrow_qrs_non_ecg=True). A real QRS complex is always a
# small fraction of its own cycle, at any rate; confirmed directly: two
# genuine QRS-shaped (R+S) test pulses measured 5.6-14.6% on every beat,
# a square test wave measured 63% (160 ms QRS at a 250 ms RR) -- well
# clear of this bound either way.
QRS_DUTY_CYCLE_MAX = 0.25

BEAT_LEADS = ('I', 'V1', 'V6')
QRS_LEADS = ('I', 'II', 'aVL', 'V1', 'V2', 'V5', 'V6')
T_LEADS = ('II', 'V2', 'V3', 'V5')
PAD_SEC = 2.0
BEAT_MERGE_SEC = 0.10
COLLISION_RR_MS = 333.3
RELAXED_P_MIN_RR_MS = 500.0
T_LIMB_FRACTION = 0.25   # _t_end: the T wave's descending limb ends where it falls to this fraction of its peak
# _t_end above 250 bpm (next RR under this): T peak searched from 30 ms (not
# 60 ms) after the QRS end, and the T end must come 40 ms before the next R.
FAST_T_MAX_RR_MS = 240.0


def _beat_samples(data: np.ndarray, lead_names: Sequence[str], fs: float) -> List[int]:
    """Beats (sample index into data) found on >= 2 of BEAT_LEADS within
    BEAT_MERGE_SEC; Lead II alone when fewer than two of them exist."""
    from ecg.pan_tompkins import pan_tompkins
    idx = [lead_names.index(n) for n in BEAT_LEADS if n in lead_names]
    if len(idx) < 2:
        idx = [lead_names.index('II')] if 'II' in lead_names else idx[:1]
        need = 1
    else:
        need = 2
    found = sorted((int(p), li) for li in idx for p in pan_tompkins(np.asarray(data[li], dtype=float), fs=fs))
    merge = max(1, int(BEAT_MERGE_SEC * fs))
    beats = []
    k = 0
    while k < len(found):
        group = [found[k]]
        while k + 1 < len(found) and found[k + 1][0] - group[0][0] < merge:
            k += 1
            group.append(found[k])
        k += 1
        if len({li for _, li in group}) >= need:
            beats.append(group[0][0])
    return beats


def _global_qrs(leads: np.ndarray, qrs_idx: Sequence[int], r: int, fs: float,
                quiet_before: Optional[int] = None):
    """(onset, offset) sample indices of one beat's global QRS, or None.
    ``quiet_before`` (a sample; only _junctional_fields passes it): the
    combined slope before it, up to its peak, counts as quiet in the onset
    search -- a P wave that ends there is kept out of the QRS. The peak,
    the threshold and the offset are the same with or without it."""
    w_lo, w_hi = r - int(0.15 * fs), r + int(0.20 * fs)
    if w_lo < 0 or w_hi > leads.shape[1] or len(qrs_idx) < 3:
        return None
    p_lo, p_hi = int(0.07 * fs), int(0.27 * fs)
    velocity = np.zeros(w_hi - w_lo)
    for i in qrs_idx:
        x = np.asarray(leads[i][w_lo:w_hi], dtype=float)
        if x.size >= 11:
            x = savgol_filter(x, 11, 3)
        size = float(np.ptp(x[p_lo:p_hi])) or 1.0
        velocity += np.abs(np.gradient(x)) / size
    peak = p_lo + int(np.argmax(velocity[p_lo:p_hi]))
    if quiet_before is not None:
        velocity[:max(0, min(quiet_before - w_lo, peak))] = 0.0
    quiet = max(1, int(0.016 * fs))

    def edge(threshold, step):
        run = 0
        rng = range(peak, -1, -1) if step < 0 else range(peak, velocity.size)
        for k in rng:
            run = run + 1 if velocity[k] < threshold else 0
            if run >= quiet:
                return k + quiet - 1 if step < 0 else k - quiet + 1
        return None

    onset = edge(0.10 * float(velocity[peak]), -1)
    offset = edge(0.10 * float(velocity[peak]), +1)
    if offset is None:
        offset = edge(0.20 * float(velocity[peak]), +1)
    if onset is None or offset is None or offset <= onset:
        return None
    return w_lo + onset, w_lo + offset


QUIET_LEAD_ACTIVITY = 0.02
QUIET_WINDOW_MIN_RR_MS = 700.0


def _quiet_qrs_leads(leads: np.ndarray, qrs_idx: Sequence[int], r: int, prev_rr_ms: Optional[float],
                     fs: float) -> List[int]:
    """The QRS-width leads whose signal is quiet before the QRS (median slope
    150-400 ms before the beat <= 2% of the QRS's steepest slope), at least
    three. In Atrial Fibrillation the f waves on some leads run into the QRS
    edges and moved them 50-60 ms (seen: 88 ms QRS read 124-184 ms on a
    third of the beats; 88 ms on all of them without those leads). Only
    when the previous RR is >= 700 ms -- faster, that window holds the
    previous beat's T wave (130 bpm sinus read 78 ms instead of 90, SVT
    230 bpm the same)."""
    lo, hi = r - int(0.40 * fs), r - int(0.15 * fs)
    if prev_rr_ms is None or prev_rr_ms < QUIET_WINDOW_MIN_RR_MS or lo < 0 or r + int(0.10 * fs) > leads.shape[1]:
        return list(qrs_idx)
    activity = []
    for i in qrs_idx:
        steepest = float(np.max(np.abs(np.gradient(leads[i][r - int(0.07 * fs):r + int(0.10 * fs)])))) or 1.0
        activity.append((float(np.median(np.abs(np.gradient(leads[i][lo:hi])))) / steepest, i))
    activity.sort()
    quiet = [i for a, i in activity if a <= QUIET_LEAD_ACTIVITY]
    return quiet if len(quiet) >= 3 else [i for _, i in activity[:3]]


def _t_end(x: np.ndarray, onset: int, offset: int, r: int, next_rr_ms: float, fs: float) -> Optional[int]:
    """T end (sample index) on one lead, or None: the tangent method -- where
    the tangent at the steepest descent of the T wave crosses the PR
    baseline. The T peak is searched from 60 ms after the QRS end to 55% of
    the next RR (at most 450 ms) -- later, the next P wave rising toward the
    window end was taken for the T peak at 150 bpm; its end up to 75% of the
    next RR (at most 600 ms).

    The steepest descent is looked for only on the T wave's own descending
    limb (peak to where it first falls to 25% of the peak, + 20 ms), with
    the slope over +-10 ms. Was: the first point under 5% of the peak, the
    tangent only where that never came. On human recordings the signal after
    the T wave does not come back to the PR baseline -- the PR segment sits
    30-48 ADC below the TP segment (atrial repolarization) and a U wave
    follows -- and settled right at the 5% level (2026-10-28_17-39-47, V2 /
    V3: T peak ~1230 ADC, after it +55..+120), so the end jumped between
    ~400 and the window edge (~600 ms) beat to beat: QT shown on 20 of 153
    frames, mostly ~575 ms; now all 153, 362-394 ms. Simulator (no Ta / U
    wave): QT unchanged within -12..+1 ms (Test_case TT -6..+2 ms). A
    one-sample slope over the whole tail picked noise spikes after the T
    wave (T end ~580-620 ms on single beats), hence the limb and the
    +-10 ms slope.

    Above 250 bpm (next RR < FAST_T_MAX_RR_MS) the T peak (~R+95 ms at 270
    bpm) came before R + QRS end + 60 ms (R+108 ms), so no QT was read from
    260 bpm up. There the search starts 30 ms after the QRS end -- the ST
    segment is gone at that rate -- and a T end at or after the next R
    - 40 ms is dropped. 55% of the RR still keeps the next P out. Slower
    beats are measured as before."""
    fast = next_rr_ms < FAST_T_MAX_RR_MS
    base_lo, base_hi = onset - int(0.04 * fs), onset - int(0.01 * fs)
    lo = offset + int((0.03 if fast else 0.06) * fs)
    peak_hi = min(x.size, r + int(min(0.45, 0.55 * next_rr_ms / 1000.0) * fs))
    end_hi = min(x.size, r + int(min(0.60, 0.75 * next_rr_ms / 1000.0) * fs))
    if base_lo < 0 or peak_hi - lo < 10:
        return None
    base = float(np.median(x[base_lo:base_hi]))
    w = x[lo:peak_hi] - base
    k = int(np.argmax(np.abs(w)))
    if abs(float(w[k])) <= 0:
        return None
    t_peak = lo + k
    seg = (x[t_peak:end_hi] - base) * np.sign(w[k])
    # Only up to the trough after the T wave: at 150 bpm the next P wave
    # starts right after the T, the signal never fell under 5% between them
    # and the end was read at the window edge (QT ~345 ms on half the beats
    # beside ~240 ms on the rest).
    seg = seg[:int(np.argmin(seg)) + 1]
    if seg.size < 5:
        return None
    below = np.where(seg <= T_LIMB_FRACTION * seg[0])[0]
    limb_end = min(seg.size, (int(below[0]) if below.size else seg.size) + int(0.02 * fs) + 1)
    hw = max(1, int(0.01 * fs))
    steepest, slope = None, 0.0
    for i in range(hw, limb_end - hw):
        s = (seg[i + hw] - seg[i - hw]) / (2.0 * hw)
        if s < slope:
            steepest, slope = i, s
    if steepest is None:
        return None
    level = float(np.mean(seg[steepest - hw:steepest + hw + 1]))
    cross = steepest + level / -slope
    if t_peak + cross > end_hi + 0.05 * fs:
        return None
    end = t_peak + int(round(cross))
    if fast and end >= r + int((next_rr_ms - 40.0) / 1000.0 * fs):
        return None
    return end


class _WindowReader:
    """The samples already read, as a reader (seconds from their start) --
    so MainsCancelledReader finds and subtracts the mains of this window
    alone, not by scanning the whole recording on every call."""

    def __init__(self, data: np.ndarray, fs: float, lead_names: Sequence[str]):
        self._data = data
        self.fs = fs
        self.lead_names = list(lead_names)
        self.duration_sec = data.shape[1] / fs

    def read_range(self, start_sec: float, end_sec: float) -> np.ndarray:
        a = max(0, int(start_sec * self.fs))
        b = min(self._data.shape[1], int(end_sec * self.fs))
        return self._data[:, a:max(a, b)]


def _mains_subtracted(data: np.ndarray, fs: float, lead_names: Sequence[str]) -> np.ndarray:
    """data with 50 / 60 Hz subtracted where it is present (see the module
    docstring); unchanged where it is not."""
    try:
        from .mains_cancel import MainsCancelledReader
    except ImportError:
        from ecg.holter.mains_cancel import MainsCancelledReader
    try:
        wr = _WindowReader(data, fs, lead_names)
        out = MainsCancelledReader(wr).read_range(0.0, wr.duration_sec)
        if out is not None and out.shape == data.shape:
            return np.asarray(out, dtype=float)
    except Exception:
        pass
    return data


# Baseline by a cubic spline through the PR-segment levels (see the module
# docstring): at <= 120 bpm only; the level is the median of the samples
# KNOT_FROM_MS .. KNOT_TO_MS before the beat's global QRS onset.
KNOT_MIN_RR_MS = 500.0
# measure_beats: the most prominent wave replaces the strict P pick when it is
# this many times the pick's height above the PR segment (see the docstring).
P_OVER_STRICT = 2.5
KNOT_FROM_MS = 20.0
KNOT_TO_MS = 4.0


def _knot_baseline(x: np.ndarray, onsets: Sequence[Optional[int]], fs: float) -> Optional[np.ndarray]:
    """Cubic spline through x's PR-segment level at every onset (held flat
    before the first and after the last); None with fewer than 3 levels."""
    from scipy.interpolate import CubicSpline
    a, b = int(KNOT_FROM_MS / 1000.0 * fs), int(KNOT_TO_MS / 1000.0 * fs)
    tk, vk = [], []
    for o in onsets:
        if o is None or o - a < 0 or o - b > x.size:
            continue
        t = float(o - (a + b) // 2)
        if tk and t <= tk[-1]:
            continue
        tk.append(t)
        vk.append(float(np.median(x[o - a:o - b])))
    if len(tk) < 3:
        return None
    base = CubicSpline(np.asarray(tk), np.asarray(vk), bc_type='natural')(np.arange(x.size, dtype=float))
    base[:int(tk[0])] = vk[0]
    base[int(tk[-1]) + 1:] = vk[-1]
    return base


def pr_segment_onsets(leads: np.ndarray, lead_names: Sequence[str], beats: Sequence[int],
                      fs: float) -> Optional[List[Optional[int]]]:
    """The global QRS onset (sample) of every beat, or None for a beat
    where it can't be read -- the PR-segment anchors of _knot_baseline and
    choose_p. None at > 120 bpm (median RR < KNOT_MIN_RR_MS) or with fewer
    than 3 beats. ``leads``: every lead, band-passed (0.5-40 Hz + notches)."""
    if len(beats) < 3 or float(np.median(np.diff(beats))) * 1000.0 / fs < KNOT_MIN_RR_MS:
        return None
    qrs_idx = [lead_names.index(n) for n in QRS_LEADS
               if n in lead_names and lead_names.index(n) < leads.shape[0]]
    onsets = []
    for k, r in enumerate(beats):
        prev_rr = (r - beats[k - 1]) * 1000.0 / fs if k > 0 else None
        bnd = _global_qrs(leads, _quiet_qrs_leads(leads, qrs_idx, r, prev_rr, fs), r, fs)
        onsets.append(bnd[0] if bnd else None)
    return onsets


def choose_p(lead_ii: np.ndarray, anchor: int, fs: float, prev_rr: Optional[float], collision: bool,
             onset: Optional[int] = None, prev_t_end: Optional[int] = None) -> Optional[Dict[str, Any]]:
    """measure_beat() of the beat at ``anchor`` with its P wave chosen as in
    the module docstring: the strict search; the most prominent wave where
    it finds none (RR >= RELAXED_P_MIN_RR_MS); and the most prominent wave
    instead of a strict pick P_OVER_STRICT times smaller above the PR
    segment (the level 20-4 ms before ``onset``, the beat's global QRS
    onset), inside R-300 .. R-50 ms and after ``prev_t_end`` (the previous
    beat's T end). Shared by the display (measure_beats) and the auto
    detector's bundle branch block rules, so both read the same P."""
    from ecg.arrhythmia_detector import measure_beat
    m = measure_beat(lead_ii, anchor, fs, strict_pr=True, prev_rr_ms=prev_rr, p_collision_check=collision)
    relaxed_ok = prev_rr is not None and prev_rr >= RELAXED_P_MIN_RR_MS
    if (m is None or m.get('pr_ms') is None) and relaxed_ok:
        relaxed = measure_beat(lead_ii, anchor, fs, strict_pr=False, prev_rr_ms=prev_rr,
                               p_collision_check=collision)
        if relaxed and relaxed.get('pr_ms') is not None:
            m = relaxed
    if (m and m.get('pr_ms') is not None and m.get('p_peak') is not None and onset is not None
            and onset - int(0.02 * fs) >= 0 and relaxed_ok and prev_t_end is not None):
        pq_level = float(np.median(lead_ii[onset - int(0.02 * fs):onset - int(0.004 * fs)]))
        strict_h = abs(float(lead_ii[int(m['p_peak'])]) - pq_level)
        relaxed = measure_beat(lead_ii, anchor, fs, strict_pr=False, prev_rr_ms=prev_rr,
                               p_collision_check=collision)
        if (relaxed and relaxed.get('pr_ms') is not None and relaxed.get('p_peak') is not None
                and relaxed.get('p_onset') is not None
                and abs(float(lead_ii[int(relaxed['p_peak'])]) - pq_level) >= P_OVER_STRICT * strict_h
                and anchor - int(0.30 * fs) <= int(relaxed['p_peak']) <= anchor - int(0.05 * fs)
                and int(relaxed['p_onset']) > prev_t_end + int(0.02 * fs)):
            m = relaxed
    return m


# measure_beats(..., junctional=True): the P and QRS of the junctional
# premature check (escape_detection) alone, as a 12-lead ECG reads them
# (2026-12-28, E93; the user: "P baseline aur QRS onset fix se / issi logic
# k liye krna bss"). The other fields of a row are the same with or without
# it. Seen on 2026-12-23_16-26-39_Unknown (14 premature beats, PR 78-80 ms,
# P -150 / -260 / -205 in II / III / aVF against the TP segment): the PR
# segment the P polarity is read against lay on the inverted P itself (P
# minus it -0.2 .. -9.7, and +0.1 / +0.1 / +0.3 = "upright" at 16:26:48.837),
# and the P's terminal limb started the global QRS at -70 .. -74 ms instead
# of ~-44 (the sinus beats'), QRS 116-120 ms.
# On human 12-lead data (INCART) the TP reading alone, ">= 2 of II / III /
# aVF negative", made 8 sinus beats / PACs retrograde: a lead with a P at
# noise level voted (I01 223.6 s: II +13, III -15, aVF -1, the TP window's
# own spread 4-7), lead II upright was outvoted (I08 1255.9 s: II +48, III
# -74 on a window sloping 48), and a TP window on a noisy / sloping
# baseline (I20 1374.6 s: lead II's spread 31 against a P of 47). So (the
# user, 2026-12-28: "haa teeno sudhaar jodo"): lead II must be inverted and
# III / aVF with it; a lead reads the P only when the P stands clear of its
# TP window (JUNCTIONAL_P_OVER_NOISE, JUNCTIONAL_P_MIN); and where lead II's
# TP window is not flat (JUNCTIONAL_TP_FLAT) the old PR-segment reading
# stays. The 16-26-39 premature beats: P 13-19x the window's spread, the
# window 0.5-3% of the QRS.
JUNCTIONAL_TP_MS = 20.0       # P baseline: the TP segment, the 20 ms before the P onset
JUNCTIONAL_TP_FLAT = 0.05     # the TP window is flat when its spread is <= 5% of that lead's QRS (r -/+ 80 ms)
JUNCTIONAL_P_OVER_NOISE = 4.0 # a lead reads the P when it is >= 4x the window's spread ...
JUNCTIONAL_P_MIN = 0.05       # ... and >= 5% of that lead's QRS
JUNCTIONAL_IN_P = 0.5         # QRS onset inside the P: >= half the P's height still there (0.70-0.80 seen)
JUNCTIONAL_P_BACK = 0.25      # the P has ended once it is back within a quarter of its height ...
JUNCTIONAL_BACK_MS = 8.0      # ... and stays there 8 ms (16-20 ms seen before the QRS)
RETROGRADE_PR_MS = 120.0      # a retrograde P's PR is under 120 ms (as p_retrograde)


def _junctional_fields(leads: np.ndarray, t_leads: np.ndarray, lead_names: Sequence[str],
                       beats: Sequence[int], k: int, qrs_idx: Sequence[int], t_idx: Sequence[int],
                       bounds, m: Optional[Dict[str, Any]], p_present: bool, pr_ms: Optional[float],
                       fs: float) -> Dict[str, Any]:
    """measure_beats' junctional fields of beat ``k`` (see JUNCTIONAL_TP_MS):

      'p_polarity_tp': the P peak against the TP segment before the P (the
          median of the JUNCTIONAL_TP_MS before choose_p's P onset), the
          reference a 12-lead ECG reads P amplitude from, instead of the PR
          segment (20-4 ms before the QRS onset) p_polarity uses. A lead
          reads the P only where its TP window is flat (spread <=
          JUNCTIONAL_TP_FLAT of its QRS) and the P is >=
          JUNCTIONAL_P_OVER_NOISE x that spread and >= JUNCTIONAL_P_MIN of
          its QRS. 'inverted': lead II reads it negative and III / aVF too
          (every one of them that reads it, at least one); 'upright': lead
          II reads it positive; None otherwise.
      'p_retrograde_tp': True when inverted that way with PR <
          RETROGRADE_PR_MS; False when not -- also where lead II's P is too
          small to read (no inverted P to see); None where that baseline
          can't be read: no P, fewer than 2 of II / III / aVF, the window
          starts before the previous beat's T end (it would sit on the T
          wave; that T end measured here as measure_beats measures QT), or
          lead II's window is not flat (a noisy / sloping baseline).
          The QRS onset below is looked at only where it is True (the
          check needs it only then; it reads that TP baseline too).
      'qrs_onset_in_p': the global QRS onset lay inside that P -- the QRS
          leads still >= JUNCTIONAL_IN_P of the P's height away from their
          TP levels there (summed over the leads) -- and was moved out.
      'qrs_ms_junctional': the global QRS with the P's span counted quiet
          (_global_qrs quiet_before) up to where the P has ended: back within
          JUNCTIONAL_P_BACK of its height for JUNCTIONAL_BACK_MS. Where the
          P never comes back before the R (it runs into the QRS) nothing is
          moved. Otherwise, and where the onset was not inside the P, it is
          qrs_ms."""
    out = {'p_polarity_tp': None, 'p_retrograde_tp': None, 'qrs_onset_in_p': False,
           'qrs_ms_junctional': None if bounds is None else (bounds[1] - bounds[0]) * 1000.0 / fs}
    inferior = [lead_names.index(n) for n in ('II', 'III', 'aVF')
                if n in lead_names and lead_names.index(n) < leads.shape[0]]
    if not p_present or not m or m.get('p_onset') is None or m.get('p_peak') is None or len(inferior) < 2:
        return out
    r = beats[k]
    po, pp = int(m['p_onset']), int(m['p_peak'])
    lo = po - int(JUNCTIONAL_TP_MS / 1000.0 * fs)
    if lo < 0 or not (po < pp < leads.shape[1]):
        return out
    if k > 0:
        rp = beats[k - 1]
        rr_p = (rp - beats[k - 2]) * 1000.0 / fs if k > 1 else None
        b_prev = _global_qrs(leads, _quiet_qrs_leads(leads, qrs_idx, rp, rr_p, fs), rp, fs)
        if b_prev is not None:
            ends = [e for e in (_t_end(t_leads[i], b_prev[0], b_prev[1], rp, (r - rp) * 1000.0 / fs, fs)
                                for i in t_idx) if e is not None]
            if ends and lo < max(ends):
                return out

    half = int(0.08 * fs)
    read = {}      # lead -> (TP window flat, the P's height where the lead reads it else None)
    for i in inferior:
        x = leads[i]
        spread = float(np.ptp(x[lo:po]))
        size = float(np.ptp(x[max(0, r - half):r + half]))
        a = float(x[pp]) - float(np.median(x[lo:po]))
        flat = spread <= JUNCTIONAL_TP_FLAT * size
        clear = abs(a) >= JUNCTIONAL_P_OVER_NOISE * spread and abs(a) >= JUNCTIONAL_P_MIN * size
        read[lead_names[i]] = (flat, a if flat and clear else None)
    flat_ii, a_ii = read.get('II', (False, None))
    if not flat_ii:
        return out
    if a_ii is None:
        out['p_retrograde_tp'] = False
        return out
    others = [read[n][1] for n in ('III', 'aVF') if n in read and read[n][1] is not None]
    if a_ii < 0.0 and others and all(a < 0.0 for a in others):
        out['p_polarity_tp'] = 'inverted'
    elif a_ii > 0.0:
        out['p_polarity_tp'] = 'upright'
    out['p_retrograde_tp'] = bool(out['p_polarity_tp'] == 'inverted'
                                  and pr_ms is not None and pr_ms < RETROGRADE_PR_MS)
    if not out['p_retrograde_tp']:
        return out

    if bounds is None:
        return out
    prev_rr = (r - beats[k - 1]) * 1000.0 / fs if k > 0 else None
    quiet = _quiet_qrs_leads(leads, qrs_idx, r, prev_rr, fs)
    base = [float(np.median(leads[i, lo:po])) for i in quiet]
    height = sum(abs(float(leads[i, pp]) - b) for i, b in zip(quiet, base))
    if height <= 1e-9:
        return out

    def left(s):   # how much of the P is still there at sample s (1 at its peak, 0 at the TP level)
        return sum(abs(float(leads[i, s]) - b) for i, b in zip(quiet, base)) / height

    on = int(bounds[0])
    if not (po < on < r) or left(on) < JUNCTIONAL_IN_P:
        return out
    hold = max(1, int(round(JUNCTIONAL_BACK_MS / 1000.0 * fs)))
    back = next((s for s in range(max(on, pp) + 1, r - hold)
                 if all(left(x) <= JUNCTIONAL_P_BACK for x in range(s, s + hold + 1))), None)
    if back is None:
        return out
    moved = _global_qrs(leads, quiet, r, fs, quiet_before=back)
    if moved is not None and moved[0] > on:
        out['qrs_onset_in_p'] = True
        out['qrs_ms_junctional'] = (moved[1] - moved[0]) * 1000.0 / fs
    return out


def measure_beats(reader, start_sec: float, end_sec: float,
                  junctional: bool = False) -> List[Dict[str, Any]]:
    """Every beat whose time falls in [start_sec, end_sec), measured as in the
    module docstring. Each beat: 't' (s), 'rr_ms' (from the previous beat,
    or None), 'pr_ms', 'qrs_ms', 'qt_ms' (None where not measurable),
    'p_present'. ``junctional``: also the junctional premature check's own
    'p_polarity_tp', 'p_retrograde_tp', 'qrs_onset_in_p' and
    'qrs_ms_junctional' (_junctional_fields); the other fields are the same."""
    from ecg.arrhythmia_detector import measure_beat
    from ecg.enhanced_filter import make_notch
    from ecg.ecg_filters import apply_dft_filter
    from .analysis_pipeline import SignalPreprocessor, HolterConfig

    lead_names = list(getattr(reader, 'lead_names', []) or [])
    fs = float(getattr(reader, 'fs', 500) or 500)
    total = float(getattr(reader, 'duration_sec', end_sec) or end_sec)
    if 'II' not in lead_names:
        return []
    p0 = max(0.0, start_sec - PAD_SEC)
    p1 = min(total, end_sec + PAD_SEC)
    data = reader.read_range(p0, p1)
    if data is None or data.shape[1] < int(fs):
        return []
    data = _mains_subtracted(np.asarray(data, dtype=float), fs, lead_names)

    # Beats first: they mask the QRS + T when the baseline wander is taken
    # out of every lead (two_stage_median_baseline_filter) ahead of the
    # filters below -- the 0.5 Hz high-pass left ~1 mV of a 5-8 mV wander
    # and QT read 2-8 ms long, PR +-10 ms (2026-11-12_16-19-27). At <= 120
    # bpm the PR-segment spline (_knot_baseline) is used instead for P / PR
    # and QRS, lead by lead where it has >= 3 levels; the T wave (QT) is
    # always measured on the medians (see the module docstring).
    from .two_stage_median_baseline_filter import remove_baseline_wander_r
    beats = _beat_samples(data, lead_names, fs)
    preproc = SignalPreprocessor(fs=fs, config=HolterConfig.from_clinical_config())
    notch_60 = make_notch(60.0, fs)
    qrs_idx = [lead_names.index(n) for n in QRS_LEADS if n in lead_names]
    onsets = None
    if len(beats) >= 3 and float(np.median(np.diff(beats))) * 1000.0 / fs >= KNOT_MIN_RR_MS:
        onsets = pr_segment_onsets(
            np.vstack([filtfilt(notch_60.b, notch_60.a, np.asarray(preproc.process(lead), dtype=float))
                       for lead in data]), lead_names, beats, fs)
    medianed = np.vstack([remove_baseline_wander_r(lead, fs, beats) for lead in data])
    knotted = []
    for i, lead in enumerate(data):
        base = _knot_baseline(lead, onsets, fs) if onsets is not None else None
        knotted.append(medianed[i] if base is None else lead - base + float(np.median(lead)))
    data = np.vstack(knotted)

    lead_ii = data[lead_names.index('II')]
    for notch in (make_notch(50.0, fs), make_notch(60.0, fs)):
        lead_ii = filtfilt(notch.b, notch.a, lead_ii)
    lead_ii = np.asarray(apply_dft_filter(lead_ii, fs, "0.5"), dtype=float)
    b, a = butter(2, 25.0 / (fs / 2.0), btype='lowpass')
    lead_ii = filtfilt(b, a, lead_ii)

    # The preprocessor notches 50 Hz only; 60 Hz is notched here too, for
    # these measurements alone. Seen: 60 Hz interference kept the QRS slope
    # above its 10% end level -- QRS read 114-154 ms (true 90) or not at
    # all, and QT with it. The detector's own use of the preprocessor is
    # unchanged.
    leads = np.vstack([filtfilt(notch_60.b, notch_60.a, np.asarray(preproc.process(lead), dtype=float))
                       for lead in data])
    t_leads = np.vstack([filtfilt(notch_60.b, notch_60.a, np.asarray(preproc.process(lead), dtype=float))
                         for lead in medianed])
    t_idx = [lead_names.index(n) for n in T_LEADS if n in lead_names]

    out = []
    prev_t_end = None   # the previous measured beat's T end (sample), for the P choice
    for k, r in enumerate(beats):
        t = p0 + r / fs
        if not (start_sec <= t < end_sec):
            continue
        prev_rr = (r - beats[k - 1]) * 1000.0 / fs if k > 0 else None
        next_rr = (beats[k + 1] - r) * 1000.0 / fs if k + 1 < len(beats) else None
        beat = {
            't': t, 'rr_ms': prev_rr, 'pr_ms': None, 'qrs_ms': None,
            'qt_ms': None, 'p_present': False,
            'p_polarity': None, 'p_inverted_inferior_leads': 0,
            'p_retrograde': False,
            'p_morphology': None,
        }
        m = None
        bounds = _global_qrs(leads, _quiet_qrs_leads(leads, qrs_idx, r, prev_rr, fs), r, fs)

        a_lo, a_hi = max(0, r - int(0.04 * fs)), min(lead_ii.size, r + int(0.10 * fs))
        if a_hi > a_lo:
            local = lead_ii[max(0, r - int(fs)):r + int(fs)]
            anchor = a_lo + int(np.argmax(np.abs(lead_ii[a_lo:a_hi] - np.median(local))))
            collision = prev_rr is None or prev_rr < COLLISION_RR_MS
            m = choose_p(lead_ii, anchor, fs, prev_rr, collision,
                         bounds[0] if bounds is not None else None, prev_t_end)
            if m and m.get('pr_ms') is not None:
                beat['pr_ms'] = float(m['pr_ms'])
                beat['p_present'] = True

        # Lead II's own QRS onset can't come before the earliest onset over
        # all leads: where it does, its search ran into the PR segment (seen:
        # 150 bpm, lead II R shrunk to ~200-390, onset 52 ms before the beat
        # vs 42 ms globally, PR 106 ms instead of ~116 -- ref 125). PR is then
        # measured to the global onset; elsewhere lead II's own onset stays
        # (PR 168 at 60 bpm, ref 166).
        if bounds is not None and beat['pr_ms'] is not None and m and m.get('q_onset') is not None \
                and int(m['q_onset']) < bounds[0]:
            pr = (bounds[0] - int(m['p_onset'])) * 1000.0 / fs
            beat['pr_ms'] = pr if 60.0 <= pr <= 400.0 else None
            beat['p_present'] = beat['pr_ms'] is not None
        if bounds is not None:
            onset, offset = bounds
            beat['qrs_ms'] = (offset - onset) * 1000.0 / fs
            if beat['p_present'] and m and m.get('p_peak') is not None:
                p_idx = int(m['p_peak'])
                base_lo = max(0, onset - int(0.020 * fs))
                base_hi = max(base_lo + 1, onset - int(0.004 * fs))
                if base_hi <= data.shape[1] and base_hi > base_lo:
                    deltas = []
                    for lead_name in ('II', 'III', 'aVF'):
                        if lead_name not in lead_names or not (0 <= p_idx < leads.shape[1]):
                            continue
                        li = lead_names.index(lead_name)
                        baseline = float(np.median(leads[li, base_lo:base_hi]))
                        deltas.append(float(leads[li, p_idx]) - baseline)
                    negative = sum(delta < 0.0 for delta in deltas)
                    positive = sum(delta > 0.0 for delta in deltas)
                    all_deltas = []
                    for li in range(leads.shape[0]):
                        baseline = float(np.median(leads[li, base_lo:base_hi]))
                        all_deltas.append(float(leads[li, p_idx]) - baseline)
                    scale = max((abs(v) for v in all_deltas), default=0.0)
                    if scale > 1e-9:
                        beat['p_morphology'] = [round(v / scale, 4) for v in all_deltas]
                    beat['p_inverted_inferior_leads'] = int(negative)
                    if negative >= 2:
                        beat['p_polarity'] = 'inverted'
                        beat['p_retrograde'] = bool(beat.get('pr_ms') is not None and beat['pr_ms'] < 120.0)
                    elif positive >= 2:
                        beat['p_polarity'] = 'upright'
            if next_rr is not None:
                ends = [e for e in (_t_end(t_leads[i], onset, offset, r, next_rr, fs) for i in t_idx) if e is not None]
                if ends:
                    beat['qt_ms'] = (max(ends) - onset) * 1000.0 / fs
        prev_t_end = (bounds[0] + int(round(beat['qt_ms'] * fs / 1000.0))) if (
            bounds is not None and beat['qt_ms'] is not None) else None
        if junctional:
            beat.update(_junctional_fields(leads, t_leads, lead_names, beats, k, qrs_idx, t_idx, bounds, m,
                                           beat['p_present'], beat['pr_ms'], fs))
        out.append(beat)
    return out


def frame_status(reader, start_sec: float, end_sec: float) -> str:
    """'test_signal' (the same waveform on every lead and Lead II flat over
    >= TEST_SIGNAL_FLAT_FRACTION of the samples -- a square / triangle /
    pulse test train -- or repeating cycle for cycle, _periodicity >=
    TEST_SIGNAL_PERIODICITY -- a sine / triangle), 'non_ecg' (the same
    waveform on every lead otherwise -- e.g. the simulator's VFib), 'noise' (Lead II signal quality under
    sqi_min) or 'ok'. At least 2 s of signal; shorter reads 'ok'."""
    from .analysis_pipeline import SignalPreprocessor, SignalQuality, HolterConfig
    lead_names = list(getattr(reader, 'lead_names', []) or [])
    fs = float(getattr(reader, 'fs', 500) or 500)
    data = reader.read_range(start_sec, end_sec)
    if data is None or data.shape[1] < int(2 * fs):
        return 'ok'
    cfg = HolterConfig.from_clinical_config()
    idx = [lead_names.index(n) for n in IDENTICAL_LEADS if n in lead_names]
    if len(idx) == len(IDENTICAL_LEADS):
        preproc = SignalPreprocessor(fs=fs, config=cfg)
        x = np.vstack([np.asarray(preproc.process(np.asarray(data[i], dtype=float)), dtype=float) for i in idx])
        if np.all(np.std(x, axis=1) > 0):
            corr = np.corrcoef(x)
            if np.all(corr[np.triu_indices(len(idx), 1)] >= IDENTICAL_LEADS_CORR):
                if 'II' in lead_names:
                    lead_ii = np.asarray(data[lead_names.index('II')], dtype=float)
                    step = np.abs(np.diff(lead_ii))
                    flat = float(np.mean(step <= TEST_SIGNAL_FLAT_STEP * float(np.ptp(lead_ii))))
                    if flat >= TEST_SIGNAL_FLAT_FRACTION:
                        return 'test_signal'
                    if _periodicity(lead_ii, fs) >= TEST_SIGNAL_PERIODICITY:
                        return 'test_signal'
                return 'non_ecg'
    if 'II' in lead_names:
        scores, _ = SignalQuality(fs=fs, config=cfg).lead_scores(
            np.asarray(data[lead_names.index('II')], dtype=float)[None, :])
        if float(scores[0]) < cfg.sqi_min:
            return 'noise'
    return 'ok'


def _robust_value(beats: List[Dict[str, Any]], key: str) -> Optional[float]:
    values = [float(b[key]) for b in beats if b.get(key) is not None]
    if not beats or len(values) < max(2, MIN_BEAT_FRACTION * len(beats)):
        return None
    q1, q3 = np.percentile(values, [25, 75])
    if q3 - q1 > SPREAD_MS[key]:
        return None
    return float(np.median(values))


def summarize(beats: List[Dict[str, Any]], rhythms: Iterable[str] = (), status: str = 'ok',
              narrow_qrs_non_ecg: bool = False) -> Dict[str, Any]:
    """PR / QRS / QT of one frame for display: {'pr_ms', 'qrs_ms', 'qt_ms'}
    (None = not reliably measurable, shown as '--') plus 'pr_range' (min,
    max) for a rhythm whose PR varies beat to beat. `rhythms`: labels of
    the rhythm segments in the frame. See the rules at the top of the
    module (NO_PR_RHYTHMS, NO_QRS_RHYTHMS, NO_QT_RHYTHMS: no QT in Atrial
    Flutter).

    narrow_qrs_non_ecg: on a 'non_ecg' or 'test_signal' frame (the same
    waveform on every lead, the second additionally flat-stepped), still
    give QRS -- only QRS -- when every measured beat's own QRS is a small
    fraction of that beat's own RR (QRS_DUTY_CYCLE_MAX), i.e. it looks
    like a real QRS complex regardless of its exact width or the
    recording's rate, and the usual _robust_value checks still pass.
    'noise' status is not included -- that is signal actually too
    degraded to trust, not a same-everywhere test waveform.
    Seen: two genuine QRS-shaped (R+S) simulator pulses, 56-64 ms at a
    1000 ms RR and 144-146 ms at a 1000 ms RR, both shown as '--' before
    this; a test square wave (160 ms QRS at a 250 ms RR -- 64% duty
    cycle) and a triangle wave (QRS never resolved on any beat) both
    correctly stay '--' with this on. Off by default: only the on-screen
    label asks for it.
    In a Ventricular Tachycardia segment (VT_QRS_RHYTHMS) the duty-cycle
    test is skipped -- QRS only, with the _robust_value checks: the
    simulator's VT is the same waveform on I / V1 / V5 (0.99) and repeats
    exactly, so its frames are 'test_signal' / 'non_ecg', and its wide QRS
    is 67% of the RR (250 ms at 374 ms), as much as a square wave's -- it
    read '--' on every VT frame (2026-11-12_13-54-02). The VT detector has
    already judged those beats a rhythm; a test wave gets no VT segment.
    A value under VT_QRS_MIN_MS (a VT's QRS is wide) is not shown by this
    rule; the frame then goes through the duty-cycle test as before."""
    out = {'pr_ms': None, 'qrs_ms': None, 'qt_ms': None, 'pr_range': None}
    labels = [str(r).lower() for r in rhythms]
    has = lambda names: any(any(n in lbl for n in names) for lbl in labels)
    if narrow_qrs_non_ecg and status in ('non_ecg', 'test_signal') and beats:
        if has(NO_QRS_RHYTHMS):
            return out
        if any(lbl in VT_QRS_RHYTHMS for lbl in labels):
            qrs = _robust_value(beats, 'qrs_ms')
            if qrs is not None and qrs >= VT_QRS_MIN_MS:
                out['qrs_ms'] = qrs
                return out
        duty = [
            float(b['qrs_ms']) / float(b['rr_ms'])
            for b in beats
            if b.get('qrs_ms') is not None and b.get('rr_ms')
        ]
        if duty and all(d <= QRS_DUTY_CYCLE_MAX for d in duty):
            out['qrs_ms'] = _robust_value(beats, 'qrs_ms')
        return out
    if status != 'ok' or not beats:
        return out
    if not has(NO_QRS_RHYTHMS):
        out['qrs_ms'] = _robust_value(beats, 'qrs_ms')
        if not has(NO_QT_RHYTHMS):
            out['qt_ms'] = _robust_value(beats, 'qt_ms')
    if has(VARIABLE_PR_RHYTHMS):
        prs = [float(b['pr_ms']) for b in beats if b.get('pr_ms') is not None]
        if len(prs) >= 2:
            out['pr_range'] = (min(prs), max(prs))
    elif not has(NO_PR_RHYTHMS):
        out['pr_ms'] = _robust_value(beats, 'pr_ms')
    return out


_CACHE_FILENAME = 'pqrst_cache.json'
_frames_memory: Dict[str, List[Dict[str, Any]]] = {}


def _frames_cache_key(path: str) -> List[Any]:
    """The recording file (size, modification time), the code the frames
    depend on (this module and everything of the ecg package it imports --
    cache_fingerprint.code_fingerprint follows the imports itself; the
    hand-bumped _CACHE_VERSION it replaces missed every change to a
    dependency) and the clinical configuration the run loaded. In a frozen
    build (no sources) the code part is the build's fingerprint
    (cache_fingerprint.frozen_build_fingerprint); it is '' only when neither
    can be read, and the disk cache is then not used."""
    import os
    from .cache_fingerprint import clinical_config_fingerprint, code_fingerprint
    stat = os.stat(path)
    code = code_fingerprint([os.path.abspath(__file__)])
    return [os.path.abspath(path), stat.st_size, stat.st_mtime_ns, code, clinical_config_fingerprint()]


def recording_frames(path: str) -> List[Dict[str, Any]]:
    """Every FRAME_SEC frame of the recording at `path`: {'start', 'end',
    'status', 'beats': [[t, rr_ms, pr_ms, qrs_ms, qt_ms], ...]}. Cached in
    memory and next to the recording (pqrst_cache.json), keyed by the file,
    the code and the clinical configuration (_frames_cache_key)."""
    import json
    import os
    import threading
    from .file_format import ECGHFileReader
    key = _frames_cache_key(path)
    mem_key = json.dumps(key)
    if mem_key in _frames_memory:
        return _frames_memory[mem_key]
    disk = bool(key[3])
    cache_path = os.path.join(os.path.dirname(os.path.abspath(path)), _CACHE_FILENAME)
    if disk:
        try:
            with open(cache_path, 'r', encoding='utf-8') as f:
                saved = json.load(f)
            if isinstance(saved, dict) and saved.get('key') == key and isinstance(saved.get('frames'), list):
                _frames_memory[mem_key] = saved['frames']
                return saved['frames']
        except (OSError, ValueError):
            pass
    reader = ECGHFileReader(path)
    try:
        total = float(reader.duration_sec)
        frames = []
        t = 0.0
        while t < total:
            chunk_end = min(t + 6 * FRAME_SEC, total)
            beats = measure_beats(reader, t, chunk_end)
            f0 = t
            while f0 < chunk_end:
                f1 = min(f0 + FRAME_SEC, chunk_end)
                frames.append({
                    'start': f0,
                    'end': f1,
                    'status': frame_status(reader, f0, f1),
                    'beats': [[b['t'], b['rr_ms'], b['pr_ms'], b['qrs_ms'], b['qt_ms']]
                              for b in beats if f0 <= b['t'] < f1],
                })
                f0 = f1
            t = chunk_end
    finally:
        reader.close()
    _frames_memory[mem_key] = frames
    if not disk:
        return frames
    # a temp name of its own: the report and another process can save at once
    tmp = f"{cache_path}.{os.getpid()}.{threading.get_ident()}.tmp"
    try:
        with open(tmp, 'w', encoding='utf-8') as f:
            json.dump({'key': key, 'frames': frames}, f)
        os.replace(tmp, cache_path)
    except OSError as e:
        print(f"[PQRST] Could not save cache: {e}")
        try:
            os.remove(tmp)
        except OSError:
            pass
    return frames


def interval_stats(path: str, rhythm_segments: Iterable[Dict[str, Any]] = ()) -> Dict[str, List[float]]:
    """{'pr_ms', 'qrs_ms', 'qt_ms', 'qtc_ms'}: one value per frame where it
    can be read (summarize), over the whole recording. QTc is Bazett's, from
    the frame's QT and median RR. `rhythm_segments`: the auto-marked
    segments ({'label', 'start_sec', 'end_sec'})."""
    segments = [(float(s.get('start_sec', 0.0) or 0.0), float(s.get('end_sec', 0.0) or 0.0),
                 str(s.get('label', '') or '')) for s in rhythm_segments or []]
    stats = {'pr_ms': [], 'qrs_ms': [], 'qt_ms': [], 'qtc_ms': []}
    for frame in recording_frames(path):
        beats = [{'t': b[0], 'rr_ms': b[1], 'pr_ms': b[2], 'qrs_ms': b[3], 'qt_ms': b[4]} for b in frame['beats']]
        rhythms = [lbl for s, e, lbl in segments if s < frame['end'] and e > frame['start']]
        values = summarize(beats, rhythms, frame['status'])
        for key in ('pr_ms', 'qrs_ms', 'qt_ms'):
            if values[key] is not None:
                stats[key].append(values[key])
        rrs = [b['rr_ms'] for b in beats if b['rr_ms']]
        if values['qt_ms'] is not None and rrs:
            stats['qtc_ms'].append(values['qt_ms'] / np.sqrt(float(np.median(rrs)) / 1000.0))
    return stats
