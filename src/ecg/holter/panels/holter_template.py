from __future__ import annotations

import gc
import json
import math
import os
import re
import shutil
import sys
import time
from datetime import datetime, timedelta
from typing import Dict, List, Optional

import numpy as np

from PyQt5.QtCore import QEvent, QPoint, QPointF, QRect, QThread, QTimer, Qt, QObject, pyqtSignal
from PyQt5.QtGui import QBrush, QColor, QFont, QPainter, QPainterPath, QPalette, QPen, QPixmap, QValidator
from PyQt5.QtWidgets import (
    QApplication, QAbstractItemView, QButtonGroup, QComboBox, QDialog, QDoubleSpinBox, QFileDialog,
    QFrame, QGridLayout, QGroupBox, QHBoxLayout, QHeaderView, QLabel, QLineEdit, QMenu, QMessageBox,
    QProgressBar, QPushButton, QScrollArea, QScrollBar, QSlider, QSizePolicy, QSpinBox, QSplitter,
    QStackedWidget, QTabWidget, QTableWidget, QTableWidgetItem, QTextEdit, QToolButton, QVBoxLayout,
    QWidget, QInputDialog
)

try:
    import pyqtgraph as pg
    HAS_PG = True
except Exception:
    pg = None
    HAS_PG = False

from ..theme import (
    ADC_TO_MV, COL_BEAT_S, COL_BG, COL_BLACK, COL_BTN_ACTIVE_BG, COL_BTN_ACTIVE_TEXT, COL_DARK,
    COL_GRAY, COL_GREEN, COL_GREEN_DRK, COL_GREEN_MID, COL_GRID_MAJOR, COL_GRID_MINOR, COL_RED,
    COL_TEXT, COL_TIMESTAMP, COL_WAVE_ORANGE, COL_WAVE_RED, COL_WHITE, COL_YELLOW, GAINS,
    PAPER_SPEEDS, TOOL_CALIPER, TOOL_MAGNIFY, TOOL_RULER, TOOL_SELECT,
)
from ..holter_helpers import (
    UI_ACCENT, UI_ACCENT_HOVER, UI_BG, UI_BORDER, UI_CARD, UI_MUTED, UI_PANEL, UI_PANEL_ALT,
    UI_SUCCESS, UI_TEXT, UI_WARNING, _class_matches_filter, _find_latest_completed_session,
    _format_system_time, _get_recording_start_end_times, _metrics_duration_sec,
    _normalize_beat_class, _normalize_patient_info, _resolve_recordings_dir, _sec_to_hms,
    _style_active_btn, _style_btn, _style_filter_btn, _table_style, _template_filter_key,
)
# the app's message box with readable buttons (holter_helpers' kept the OK
# black on #0B1220 under this panel's stylesheet)
from .holter_hrv import themed_message_box as _show_message_box

from .holter_widgets import ECGStripCanvas, HistogramCanvas, LorenzCanvas, MagnifierOverlay, STCanvas, STTMarkerCanvas


# ---------------------------------------------------------------------------
# Template cards from the recorded beats + the auto segment detection.
# Since 2026-12-31 these are the cards only until the recording is analysed
# (and while recording); after that the cards are the report's beat classes
# (_report_class_rows, the note above it).
#
# One card per beat morphology.  The live beat labels (metrics.jsonl
# all_beats / template_summary, analysis_worker._label_beat) are N / S / V;
# Tachy / Brady / Pause are carried separately as rate context and are shown
# only as optional extra rate cards.  They never become morphology templates.
# The AF, AFL and Unidentified cards therefore come from the auto segment
# detection (auto_segment_arrthymia_detection.detect_arrhythmias, the same
# result the "Auto Arrhythmia Detection" button shows; it is used here
# whether or not the button was pressed):
#   * every recorded beat inside an Atrial Fibrillation / Atrial Flutter /
#     Unidentified segment is taken out of its own label's card (where
#     segments overlap, AF / AFL wins over Unidentified),
#   * the AF / AFL / Unidentified card counts the R peaks of those segments,
#     found on Lead II with Pan-Tompkins (the recorded beat list does not
#     cover every beat, e.g. 61 of 752 beats on 2026-11-04_09-33-24).
#     Unidentified is signal with no readable P / QRS / T, so its "beats"
#     are whatever Pan-Tompkins picks there; the card is shown even with
#     none, so the stretch can still be looked at.
# N is the card of sinus beats: a recorded N beat inside any auto segment
# that is not a sinus rhythm (the AV blocks, bundle branch blocks, SVT, VT ...)
# is not one. The live label is only rate + QRS width (an RBBB beat at a
# steady rate is "N"), so it moves to the Other card (see _NSR_COMPATIBLE).
# The card's beat (first_timestamp: the 12-lead view and the seek on click)
# is a beat ectopic_beats_detector found too (see _SAME_BEAT_SEC), whose
# 12-lead view has no mains hum, muscle noise, baseline wander / step or
# clipping (_view_badness, _cleanest_view): for N a detector N beat between
# two N beats at a steady RR with no auto segment in its view window, for the
# other live labels their live beats the detector has as N (clear of
# Artifact / Unidentified first); AF / AFL likewise among their own beats.
# Until the detector's beats are there, as before: the label's first recorded
# beat outside those segments, for N first looked for where no auto segment
# touches its view window (else a beat from the first stretch with no segment).
# V (PVC) and S (PAC) come from ectopic_beats_detector, not from the live
# labels, whenever the recording can be read (_ectopic_cards): the same beats
# the strip marks V / S and the summary counts. The live V is any wide beat
# and the live S any narrow early one -- seen (2026-11-17_13-39-33): the V
# card's beat was a clipped, flat-topped complex at 14:00:38.67 where the
# simulator switched rhythm under 50 Hz mains, a beat the PVC detector itself
# leaves unclassified ('Q'), and 25 of the 71 live V beats were VT, 19
# bundle branch block. The live V / S rows are then not used at all.
# ---------------------------------------------------------------------------
_SEGMENT_CARD_KINDS = {'Atrial Fibrillation': 'AF', 'Atrial Flutter': 'AFL',
                       'Unidentified': 'Unidentified'}
_SEGMENT_CARDS = ('AF', 'AFL', 'Unidentified')
_ECTOPIC_CARD_LABELS = ('V', 'S')            # PVC / PAC cards (_ectopic_cards)
_NOISE_SEGMENT_LABELS = ('Artifact', 'Unidentified')
# Segments an N beat may sit in: the sinus rate labels, the rate-only labels and
# Artifact (noise: the rhythm under it is unknown, so its beats stay as they are).
_NSR_COMPATIBLE = ('Bradycardia', 'Tachycardia', 'Artifact')
_TEMPLATE_VIEW_PRE_SEC = 0.60    # _update_detail_grid shows first_timestamp
_TEMPLATE_VIEW_POST_SEC = 0.90   # -0.60 s .. +0.90 s
_R_PEAK_PIECE_SEC = 60.0         # Lead II is read in pieces of this length
_R_PEAK_PAD_SEC = 1.0            # overlap so peaks at a piece edge are found
_NSR_SEARCH_MAX_SEC = 60.0       # signal searched per gap for a sinus beat


def _nsr_compatible(label):
    label = str(label or '')
    return label.startswith('Sinus ') or label in _NSR_COMPATIBLE


def _segment_spans(segments):
    """(card spans as (start, end, 'AF'|'AFL'|'Unidentified'), every span as
    (start, end), spans of every segment that is not a sinus rhythm as
    (start, end)) from detect_arrhythmias() segments; empty lists for None."""
    af_spans, all_spans, non_nsr_spans = [], [], []
    for seg in segments or []:
        try:
            s, e = float(seg['start_sec']), float(seg['end_sec'])
        except (KeyError, TypeError, ValueError):
            continue
        if e <= s:
            continue
        all_spans.append((s, e))
        kind = _SEGMENT_CARD_KINDS.get(str(seg.get('label', '')))
        if kind:
            af_spans.append((s, e, kind))
        elif not _nsr_compatible(seg.get('label')):
            non_nsr_spans.append((s, e))
    af_spans.sort()
    all_spans.sort()
    non_nsr_spans.sort()
    return af_spans, all_spans, non_nsr_spans


def _in_spans(ts, spans):
    return any(s <= ts < e for s, e in spans)


def _span_kind(ts, af_spans):
    """'AF' / 'AFL' / 'Unidentified' when ts is inside such a span (AF / AFL
    first where they overlap), else None."""
    found = None
    for s, e, kind in af_spans:
        if s <= ts < e:
            if kind != 'Unidentified':
                return kind
            found = kind
    return found


def _view_clear_of_spans(ts, spans):
    """True when the beat's whole 12-lead view window touches no span (a
    beat just past a segment's end, e.g. 4 ms after an SVT, is not sinus)."""
    a, b = ts - _TEMPLATE_VIEW_PRE_SEC, ts + _TEMPLATE_VIEW_POST_SEC
    return not any(s < b and a < e for s, e in spans)


def _lead_ii_r_peaks(reader, start, end):
    """R peak times (s) between start and end on Lead II (Pan-Tompkins),
    reading the signal in _R_PEAK_PIECE_SEC pieces."""
    from ...pan_tompkins import pan_tompkins
    fs = float(reader.fs)
    names = list(getattr(reader, 'lead_names', []) or [])
    lead = names.index('II') if 'II' in names else min(1, max(len(names) - 1, 0))
    duration = float(getattr(reader, 'duration_sec', end) or end)
    peaks = []
    t = float(start)
    while t < end:
        t_end = min(t + _R_PEAK_PIECE_SEC, end)
        a, b = max(0.0, t - _R_PEAK_PAD_SEC), min(duration, t_end + _R_PEAK_PAD_SEC)
        data = reader.read_range(a, b)
        if isinstance(data, np.ndarray) and data.ndim == 2 and data.shape[0] > lead and data.shape[1] > int(0.5 * fs):
            for p in pan_tompkins(np.asarray(data[lead], dtype=float), fs=fs):
                ts = a + float(p) / fs
                if t <= ts < t_end:
                    peaks.append(round(ts, 3))
        t = t_end
    return peaks


def _viewable_beat(peaks, start, end):
    """First peak whose whole 12-lead view window lies inside [start, end),
    else the first peak, else None."""
    for ts in peaks:
        if ts - _TEMPLATE_VIEW_PRE_SEC >= start and ts + _TEMPLATE_VIEW_POST_SEC <= end:
            return ts
    return peaks[0] if peaks else None


def _sinus_beat_from_signal(reader, all_spans):
    """A beat from the first stretch with no auto segment at all (the
    detector found nothing there), for an N card whose recorded N beats all
    sit inside auto segments.  None when there is no such stretch."""
    duration = float(getattr(reader, 'duration_sec', 0.0) or 0.0)
    gaps, t = [], 0.0
    for s, e in sorted(all_spans):
        if s > t:
            gaps.append((t, s))
        t = max(t, e)
    if duration > t:
        gaps.append((t, duration))
    min_len = _TEMPLATE_VIEW_PRE_SEC + _TEMPLATE_VIEW_POST_SEC + 1.0
    for s, e in gaps:
        if e - s < min_len:
            continue
        e = min(e, s + _NSR_SEARCH_MAX_SEC)
        ts = _viewable_beat(_lead_ii_r_peaks(reader, s, e), s, e)
        if ts is not None:
            return ts
    return None


def _noise_spans(segments):
    """(start, end) of the Artifact / Unidentified auto segments."""
    spans = []
    for seg in segments or []:
        try:
            if str(seg.get('label', '')) in _NOISE_SEGMENT_LABELS:
                spans.append((float(seg['start_sec']), float(seg['end_sec'])))
        except (KeyError, TypeError, ValueError):
            continue
    return spans


# A card's beat (the 12-lead view) is a beat ectopic_beats_detector found
# too. The live beat list (metrics.jsonl all_beats) is the 5 s chunks' own
# R-peak pass: it holds about a quarter of the beats and things that are not
# beats -- seen (2026-11-17_13-39-33): the N card showed 75.90 s
# (13:40:49.25), a baseline step (Lead II 2345 -> 1170 ADC in 0.2 s) with the
# real QRSs 0.48 s either side; the PVC detector has those at 75.42 and
# 76.42 s (N, QRS 90 ms, RR 1000 ms) and nothing at 75.90.
_SAME_BEAT_SEC = 0.10        # a live beat this close to a detector beat is that beat
_SINUS_RR_STEADY = 0.15      # N card: RR after the beat within this of the RR before it


def _detector_n_index(ectopic_beats):
    """(sorted times, labels) of the detector's beats."""
    beats = sorted(ectopic_beats or [], key=lambda b: float(b.get('timestamp', 0.0) or 0.0))
    return (np.asarray([float(b.get('timestamp', 0.0) or 0.0) for b in beats], dtype=float),
            [str(b.get('label', '')) for b in beats])


def _detector_beat(times, labels, ts, label='N'):
    """The detector's own time of the beat at `ts` when the detector found
    a beat there (within _SAME_BEAT_SEC) and labelled it `label`, else None."""
    if times.size == 0:
        return None
    k = int(np.searchsorted(times, ts))
    best = None
    for j in (k - 1, k):
        if 0 <= j < times.size and abs(times[j] - ts) <= _SAME_BEAT_SEC and labels[j] == label:
            if best is None or abs(times[j] - ts) < abs(times[best] - ts):
                best = j
    return None if best is None else float(times[best])


# The rate cards' view beats come from the detector's whole beat list by the
# live label's own RR bounds (analysis_worker._label_beat), not only from
# the card's live beats: those are a few (Brady: 14 on 2026-11-17_13-39-33)
# and every one of them had baseline drift in view, so the Brady card showed
# a baseline tilting across the view (148.88 s, 13:42:02); now 188.36 s
# (13:42:41), inside the Sinus Bradycardia, clean.
_RATE_PAUSE_MS = 4000.0      # RR >= this: Pause
_RATE_BRADY_MS = 1050.0      # RR >= this: Brady
_RATE_TACHY_MS = 600.0       # RR <= this: Tachy
_RATE_CARD_LABELS = ('N', 'Brady', 'Tachy', 'Pause')


def _rate_class(rr_ms):
    """analysis_worker._label_beat's rate label for an RR (ms)."""
    if rr_ms >= _RATE_PAUSE_MS:
        return 'Pause'
    if rr_ms >= _RATE_BRADY_MS:
        return 'Brady'
    if rr_ms <= _RATE_TACHY_MS:
        return 'Tachy'
    return 'N'


def _rate_card_beats(label, times, labels, avoid_spans):
    """View beats for a rate card (N / Brady / Tachy / Pause), in time order:
    detector N beats whose RR before (and, but for Pause, the RR after, within
    _SINUS_RR_STEADY of it) is of that rate, both neighbours N, view window
    clear of `avoid_spans` (the segments that are not sinus rhythm, and noise)."""
    out = []
    for j in range(1, times.size - 1):
        if labels[j - 1] != 'N' or labels[j] != 'N' or labels[j + 1] != 'N':
            continue
        before, after = times[j] - times[j - 1], times[j + 1] - times[j]
        if before <= 0 or _rate_class(1000.0 * before) != label:
            continue
        if label != 'Pause' and (_rate_class(1000.0 * after) != label
                                 or abs(after - before) > _SINUS_RR_STEADY * before):
            continue
        if _view_clear_of_spans(float(times[j]), avoid_spans):
            out.append(float(times[j]))
    return out


def _other_card_beats(times, labels, segments, card_beats, avoid_spans):
    """View beats for the Other card: detector N beats inside the segments
    (not sinus rhythm) that hold the card's own beats (`card_beats`), the
    rhythm with the most of them first (seen: 60 of the 79 on
    2026-11-17_13-39-33 were LBBB; an SVT beat was shown, a rhythm none of
    them came from), view window clear of `avoid_spans` (AF / AFL /
    Unidentified / Artifact)."""
    spans_of, hits = {}, {}
    for seg in segments or []:
        label = str(seg.get('label', ''))
        if _nsr_compatible(label) or label in _SEGMENT_CARD_KINDS:
            continue
        try:
            s, e = float(seg['start_sec']), float(seg['end_sec'])
        except (KeyError, TypeError, ValueError):
            continue
        n = sum(1 for ts in card_beats if s <= ts < e)
        if n:
            spans_of.setdefault(label, []).append((s, e))
            hits[label] = hits.get(label, 0) + n
    out = []
    for label in sorted(hits, key=lambda k: -hits[k]):
        spans = spans_of[label]
        out.extend(float(t) for t, lbl in zip(times, labels)
                   if lbl == 'N' and _in_spans(float(t), spans) and _view_clear_of_spans(float(t), avoid_spans)
                   and float(t) not in out)
    return out


def _real_card_beats(candidates, times, labels, avoid_spans):
    """For a live-label card (Tachy, Brady, Other ...): its live beats the
    detector also has as N beats (at the detector's time), those whose view
    window touches none of `avoid_spans` first."""
    real = [t for t in (_detector_beat(times, labels, ts) for ts in sorted(candidates)) if t is not None]
    return [t for t in real if _view_clear_of_spans(t, avoid_spans)] + \
           [t for t in real if not _view_clear_of_spans(t, avoid_spans)]


# The card's 12-lead view (-0.60 .. +0.90 s) is chosen on the signal itself
# too: segments do not cover mains hum, baseline wander / respiration, steps
# or clipping everywhere (seen, 2026-11-17_13-39-33: a 1000 ADC baseline step
# at 75.90 s and 78.4 s inside no segment; 50 Hz at 53% of Lead II's power at
# 30.45 s). _view_badness rates the window on the measured leads (I, II,
# V1-V6; III / aVR / aVL / aVF are made from I and II), each against the
# largest QRS (R +-60 ms) of the window, the worst lead counting:
#   mains   -- 50 + 60 Hz (the part two notches take out), outside the QRSs;
#   muscle  -- > 35 Hz after the notches, outside the QRSs;
#   baseline -- the PR-segment level (R -90 .. -50 ms) of the detector's N
#     beats from 1.2 s before to 1.5 s after the beat: its spread is
#     wander, respiration or a step; with fewer than 2 such beats, the range
#     of a 300 then 800 ms median filter (wide QRSs leak into it, so the N
#     beats' PR level comes first);
#   clipping -- samples at the ADC rail (a lead dead at the rail for > 90% of
#     the window is left out: no other beat changes that).
# Each over its limit below; badness = the largest ratio, <= 1 is clean.
# Measured on known windows of 13-39-33: clean sinus beat 0.23, the baseline
# steps 8.1 / 5.0, the mains stretch 9.1, the clipped 1265.33 s 8.1. The
# baseline limit was 15% first: a view at 13% still showed the tilt. A card
# takes its first clean candidate, else the least bad one read (at most
# _VIEW_SCAN_MAX, ~4 ms each).
_VIEW_LEADS = ('I', 'II', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6')
_VIEW_MAINS_MAX = 0.02
_VIEW_MUSCLE_MAX = 0.02
_VIEW_BASELINE_MAX = 0.10
_VIEW_CLIP_MAX = 10
_VIEW_SCAN_MAX = 150
_ADC_RAIL_LOW, _ADC_RAIL_HIGH = 1, 4094


def _view_badness(reader, t, beat_times=None, n_times=None):
    """Noise of the 12-lead view window around `t` (see the note above):
    the largest of mains / muscle / baseline / clipping over its limit, or
    None when the window cannot be read. beat_times / n_times: the detector's
    beats and N beats (sorted s); without them Lead II Pan-Tompkins beats
    mark the QRSs and the median-filter baseline is used."""
    from scipy.signal import butter, filtfilt, iirnotch, medfilt
    fs = float(reader.fs)
    names = list(getattr(reader, 'lead_names', []) or [])
    duration = float(getattr(reader, 'duration_sec', t + 2.0) or (t + 2.0))
    a, b = max(0.0, t - 2.0), min(duration, t + 2.0)
    try:
        d = np.asarray(reader.read_range(a, b), dtype=float)
    except Exception:
        return None
    if d.ndim != 2 or d.shape[1] < int(fs):
        return None
    w0 = max(0, int(round((t - _TEMPLATE_VIEW_PRE_SEC - a) * fs)))
    w1 = min(d.shape[1], int(round((t + _TEMPLATE_VIEW_POST_SEC - a) * fs)))
    k = int(round((t - a) * fs))
    if beat_times is None:
        from ...pan_tompkins import pan_tompkins
        lead_ii = names.index('II') if 'II' in names else 0
        peaks = [int(p) for p in pan_tompkins(d[lead_ii], fs=fs)]
    else:
        peaks = [int(round((bt - a) * fs)) for bt in beat_times if a <= bt < b]
    outside_qrs = np.zeros(d.shape[1], bool)
    outside_qrs[w0:w1] = True
    qz = int(0.10 * fs)
    for p in peaks + [k]:
        outside_qrs[max(0, p - qz):p + qz] = False
    pr_at = [int(round((bt - a) * fs)) for bt in (n_times or [])
             if t - 1.2 <= bt <= t + 1.5 and bt - 0.09 >= a]
    n50, d50 = iirnotch(50.0 / (fs / 2.0), 30.0)
    n60, d60 = iirnotch(60.0 / (fs / 2.0), 30.0)
    hb, ha = butter(2, 35.0 / (fs / 2.0), 'high')
    step = max(1, int(round(fs / 50.0)))
    per = []
    for name in _VIEW_LEADS:
        if name not in names or names.index(name) >= d.shape[0]:
            continue
        x = d[names.index(name)]
        xw = x[w0:w1]
        rail = (xw <= _ADC_RAIL_LOW) | (xw >= _ADC_RAIL_HIGH)
        if xw.size == 0 or np.ptp(xw) < 20 or rail.mean() > 0.9:
            continue
        qrs = float(np.ptp(x[max(0, k - int(0.06 * fs)):k + int(0.06 * fs)]))
        clean = filtfilt(n60, d60, filtfilt(n50, d50, x))
        mains = float(np.sqrt(2.0 * np.mean((x - clean)[outside_qrs] ** 2))) if outside_qrs.any() else 0.0
        muscle = float(np.sqrt(np.mean(filtfilt(hb, ha, clean)[outside_qrs] ** 2))) if outside_qrs.any() else 0.0
        if len(pr_at) >= 2:
            pr = [float(np.median(clean[p - int(0.09 * fs):p - int(0.05 * fs)])) for p in pr_at]
            baseline = max(pr) - min(pr)
        else:
            base = medfilt(medfilt(clean[::step], int(0.3 * fs / step) | 1), int(0.8 * fs / step) | 1)
            baseline = float(np.ptp(base[w0 // step:max(w0 // step + 1, w1 // step)]))
        per.append((qrs, mains, muscle, baseline, int(rail.sum())))
    if not per:
        return None
    ref = max(p[0] for p in per)
    if ref <= 0:
        return None
    return max(max(p[1] for p in per) / ref / _VIEW_MAINS_MAX,
               max(p[2] for p in per) / ref / _VIEW_MUSCLE_MAX,
               max(p[3] for p in per) / ref / _VIEW_BASELINE_MAX,
               max(p[4] for p in per) / _VIEW_CLIP_MAX)


def _cleanest_view(reader, candidates, beat_times=None, n_times=None):
    """The first of `candidates` (times, in preference order) whose view
    window is clean (_view_badness <= 1), else the least bad one read, else
    the first candidate; None without candidates. Of more than
    _VIEW_SCAN_MAX candidates, _VIEW_SCAN_MAX spread evenly over the list
    (kept in order) are read, so a clean stretch late in a long recording is
    found too, not only the first minutes."""
    if not candidates:
        return None
    if reader is None:
        return candidates[0]
    if len(candidates) > _VIEW_SCAN_MAX:
        pick = np.linspace(0, len(candidates) - 1, _VIEW_SCAN_MAX).round().astype(int)
        scan = [candidates[i] for i in sorted(set(pick.tolist()))]
    else:
        scan = list(candidates)
    best, best_bad = None, None
    for ts in scan:
        bad = _view_badness(reader, ts, beat_times, n_times)
        if bad is None:
            continue
        if bad <= 1.0:
            return ts
        if best_bad is None or bad < best_bad:
            best, best_bad = ts, bad
    return best if best is not None else candidates[0]


def _ectopic_cards(ectopic_beats, segments, af_spans, all_spans, reader=None):
    """V (PVC) and S (PAC) cards from ectopic_beats_detector's beats.

    Count: the detector's V / S beats outside the AF / AFL / Unidentified
    segments (a beat there is on that card, as for every other label). The
    detector itself already leaves noise unclassified ('Q': Artifact other
    than 50 / 60 Hz mains, VFib, clipped leads; inside Unidentified it calls
    no V / S, only N or 'Q'), and a beat in a VT segment is not V. A PVC under mains hum stays a PVC, as on the
    strip. RR / QRS: the detector's own per beat.
    The card's beat: the first with a clean view window (_cleanest_view) of
    those whose window touches no auto segment, then those whose window
    touches no Artifact / Unidentified segment, then the rest."""
    noise_spans = _noise_spans(segments)
    det_times, det_labels = _detector_n_index(ectopic_beats)
    n_times = [float(t) for t, lbl in zip(det_times, det_labels) if lbl == 'N']
    items = {}
    for label in _ECTOPIC_CARD_LABELS:
        beats = sorted((b for b in ectopic_beats or []
                        if b.get('label') == label
                        and not _span_kind(float(b.get('timestamp', 0.0) or 0.0), af_spans)),
                       key=lambda b: float(b.get('timestamp', 0.0) or 0.0))
        if not beats:
            continue
        stamps = [float(b.get('timestamp', 0.0) or 0.0) for b in beats]
        clear = [t for t in stamps if _view_clear_of_spans(t, all_spans)]
        quiet = [t for t in stamps if t not in clear and _view_clear_of_spans(t, noise_spans)]
        rest = [t for t in stamps if t not in clear and t not in quiet]
        view = _cleanest_view(reader, clear + quiet + rest, list(det_times), n_times)
        items[label] = {
            'label': label, 'count': len(beats),
            'rr': [float(b['rr_ms']) for b in beats if b.get('rr_ms')],
            'qrs': [float(b['qrs_ms']) for b in beats if b.get('qrs_ms')],
            'first_timestamp': view,
        }
    return items


def _build_template_rows(metrics_list, segments=None, reader=None, ectopic_beats=None):
    """Template card rows (one per beat label, plus AF / AFL / Unidentified) from the
    metrics chunks and the auto segment detection; see the note above.
    Without segments or a reader the cards are the recorded labels only.
    With a reader the V / S cards are ectopic_beats_detector's (`ectopic_beats`,
    _ectopic_cards) and the live V / S rows are left out; while that
    detection is still running (`ectopic_beats` None) there are no V / S cards."""
    af_spans, all_spans, non_nsr_spans = _segment_spans(segments)
    if reader is None:
        af_spans = []          # segment beats cannot be counted: leave them
    detector_ectopics = reader is not None
    items = {}
    for metric in metrics_list or []:
        beats = [b for b in (metric.get('all_beats') or []) if isinstance(b, dict)]
        # New analysis records keep rate context separately from morphology:
        # ``label`` remains N/V/S/P while ``rate_label`` can be Brady/Tachy/
        # Pause.  Build the extra rate cards from that field so a normal sinus
        # beat can appear in both the Normal morphology card and the relevant
        # rate-context card without changing its morphology identity.
        for b in beats:
            rate_label = str(b.get('rate_label', '') or '').strip()
            if rate_label not in ('Brady', 'Tachy', 'Pause'):
                continue
            ts = float(b.get('timestamp', 0.0) or 0.0)
            if _span_kind(ts, af_spans) or _in_spans(ts, non_nsr_spans):
                continue
            item = items.setdefault(rate_label, {
                'label': rate_label, 'count': 0, 'rr': [], 'qrs': [],
                'first_timestamp': None, '_sinus_ts': None,
            })
            item['count'] += 1
            item.setdefault('_rate_live_cands', []).append(ts)
            item.setdefault('_cands', []).append(ts)
            if item.get('_seen') is None or ts < item['_seen']:
                item['_seen'] = ts
            if item['first_timestamp'] is None:
                item['first_timestamp'] = ts
            if b.get('rr_ms') is not None:
                item['rr'].append(float(b.get('rr_ms') or 0.0))
            if b.get('qrs_ms') is not None:
                item['qrs'].append(float(b.get('qrs_ms') or 0.0))
        # Recorded beats inside AF / AFL / Unidentified leave their label's
        # card (counts per label per chunk match template_summary exactly).
        moved = {}
        for b in beats:
            if _span_kind(float(b.get('timestamp', 0.0) or 0.0), af_spans):
                lbl = str(b.get('label', 'N') or 'N')
                moved[lbl] = moved.get(lbl, 0) + 1
        # N beats outside AF / AFL / Unidentified but inside another non-sinus
        # segment: counted on the Other card instead
        not_sinus = [float(b.get('timestamp', 0.0) or 0.0) for b in beats
                     if str(b.get('label', 'N') or 'N').strip() == 'N'
                     and not _span_kind(float(b.get('timestamp', 0.0) or 0.0), af_spans)
                     and _in_spans(float(b.get('timestamp', 0.0) or 0.0), non_nsr_spans)]
        for row in (metric.get('template_summary') or []):
            label = str(row.get('label', 'N') or 'N').strip() or 'N'
            if detector_ectopics and label in _ECTOPIC_CARD_LABELS:
                continue           # V / S come from ectopic_beats_detector
            count = int(row.get('count', 0) or 0)
            take = min(count, moved.get(label, 0))
            moved[label] = moved.get(label, 0) - take
            count -= take
            if label == 'N' and not_sinus and count > 0:
                to_other = min(count, len(not_sinus))
                count -= to_other
                del not_sinus[:to_other]
                other = items.setdefault('Other', {
                    'label': 'Other', 'count': 0, 'rr': [], 'qrs': [],
                    'first_timestamp': None, '_sinus_ts': None,
                })
                other['count'] += to_other
                other['rr'].append(float(row.get('avg_rr_ms', 0.0) or 0.0))
                other['qrs'].append(float(row.get('avg_qrs_ms', 0.0) or 0.0))
                if other['first_timestamp'] is None:
                    other['first_timestamp'] = float(row.get('first_timestamp', metric.get('t', 0.0)) or 0.0)
            if count <= 0:
                continue
            item = items.setdefault(label, {
                'label': label, 'count': 0, 'rr': [], 'qrs': [],
                'first_timestamp': None, '_sinus_ts': None,
            })
            item['count'] += count
            item['rr'].append(float(row.get('avg_rr_ms', 0.0) or 0.0))
            item['qrs'].append(float(row.get('avg_qrs_ms', 0.0) or 0.0))
            # fallback until a beat of this label is seen below
            if item['first_timestamp'] is None:
                item['first_timestamp'] = float(row.get('first_timestamp', metric.get('t', 0.0)) or 0.0)
        for b in beats:
            label = str(b.get('label', 'N') or 'N').strip() or 'N'
            ts = float(b.get('timestamp', 0.0) or 0.0)
            if label == 'N' and not _span_kind(ts, af_spans) and _in_spans(ts, non_nsr_spans):
                label = 'Other'    # not a sinus beat (see the note above)
            item = items.get(label)
            if item is None or _span_kind(ts, af_spans):
                continue
            item.setdefault('_cands', []).append(ts)
            if item.get('_seen') is None or ts < item['_seen']:
                item['_seen'] = ts
            if _view_clear_of_spans(ts, all_spans) and (item['_sinus_ts'] is None or ts < item['_sinus_ts']):
                item['_sinus_ts'] = ts

    # The card's beat: a beat the PVC / PAC detector found too (see
    # _SAME_BEAT_SEC above), with a clean 12-lead view (_cleanest_view): for
    # N / Brady / Tachy / Pause a detector N beat of that rate in a steady
    # run with only sinus rhythm in view (_rate_card_beats); for Other a
    # detector N beat in the rhythm segments its own beats are in
    # (_other_card_beats); then the card's own live beats the detector has
    # as N. Without the detector's beats (still running, or no reader), as
    # before: the first live beat.
    det_times, det_labels = _detector_n_index(ectopic_beats)
    n_times = [float(t) for t, lbl in zip(det_times, det_labels) if lbl == 'N']
    noise_spans = _noise_spans(segments)
    # segments a rate card's beat must not have in view: all but sinus rhythm
    not_sinus_spans = sorted(non_nsr_spans + [(s, e) for s, e, _k in af_spans] + noise_spans)
    for label, item in items.items():
        is_rate_card = label in _RATE_CARD_LABELS
        if det_times.size:
            if is_rate_card:
                cands = _rate_card_beats(label, det_times, det_labels, not_sinus_spans)
                # Rate cards are an extra feature, but they must represent a
                # valid consecutive rate pattern rather than one isolated
                # short/long RR from the live chunk classifier.
                item['count'] = len(cands)
                item['_rate_cands'] = cands
                if not cands:
                    item['_drop'] = True
                    continue
            elif label == 'Other':
                cands = _other_card_beats(det_times, det_labels, segments, item.get('_cands', []),
                                          [(s, e) for s, e, _k in af_spans] + noise_spans)
            else:
                cands = []
            # the card's own live beats the detector has as N come after
            own = [] if is_rate_card else _real_card_beats(
                item.get('_cands', []), det_times, det_labels,
                all_spans if label == 'N' else noise_spans)
            cands = cands + [t for t in own if t not in set(cands)]
            beat = _cleanest_view(reader, cands, list(det_times), n_times)
            if beat is not None:
                item['first_timestamp'] = beat
                continue
        if item.get('_seen') is not None:
            item['first_timestamp'] = item['_seen']
        if label == 'N' and all_spans:
            sinus = item['_sinus_ts']
            if sinus is None and reader is not None:
                sinus = _sinus_beat_from_signal(reader, all_spans)
            if sinus is not None:
                item['first_timestamp'] = sinus

    if detector_ectopics:
        items.update(_ectopic_cards(ectopic_beats, segments, af_spans, all_spans, reader))

    for kind in _SEGMENT_CARDS:
        spans = [(s, e) for s, e, k in af_spans if k == kind]
        peaks, rr, view_ts = [], [], None
        inside = []
        for s, e in spans:
            # an Unidentified peak inside an overlapping AF / AFL span is
            # counted on that card only
            p = [ts for ts in _lead_ii_r_peaks(reader, s, e) if _span_kind(ts, af_spans) == kind]
            inside.extend(ts for ts in p if ts - _TEMPLATE_VIEW_PRE_SEC >= s and ts + _TEMPLATE_VIEW_POST_SEC <= e)
            if view_ts is None:
                view_ts = _viewable_beat(p, s, e)
            rr.extend(float(v) * 1000.0 for v in np.diff(p))
            peaks.extend(p)
        # AF / AFL: a beat whose whole view is inside the segment, with a
        # clean view (_cleanest_view). Unidentified is the noise card: as is.
        if kind != 'Unidentified' and inside:
            view_ts = _cleanest_view(reader, inside, list(det_times) or None, n_times or None)
        if peaks or (spans and kind == 'Unidentified'):
            if view_ts is None:      # Unidentified with no peak: its start
                view_ts = spans[0][0] + _TEMPLATE_VIEW_PRE_SEC
            items[kind] = {
                'label': kind, 'count': len(peaks), 'rr': rr, 'qrs': [],
                'first_timestamp': view_ts,
            }

    rows = sorted((it for it in items.values()
                   if not it.get('_drop') and int(it.get('count', 0) or 0) > 0),
                  key=lambda it: it['count'], reverse=True)
    out = []
    for i, it in enumerate(rows, start=1):
        out.append({
            'template_key': it['label'],
            'template_id': f'T{i}',
            'label': it['label'],
            'count': it['count'],
            'rr': it['rr'],
            'qrs': it['qrs'],
            'first_timestamp': float(it['first_timestamp'] or 0.0),
            'viewed': True,
            'ambiguous': False,
            'inserted': False,
            'demix': False,
            'auto_update': False,
        })
    return out

# ---------------------------------------------------------------------------
# Cards from the report's beat classes (2026-12-31, the user: "card counts
# report wale beat classes se kr do").
#
# Once the recording is analysed (the PVC / PAC detector's beats and the auto
# segments are there), a card is one class of report_generator.
# recording_stats -- lorenz_beats.beat_classes with the report's Artifact
# exception and the junctional premature beats on their own -- and its count
# is that class's beats, so the cards say what OVERVIEW / REPLAY and report
# page 1 say (_report_class_rows):
#   N, V (PVCs + VT beats = V Total), S (PACs + SVT beats = S Total),
#   P (paced), AF and AFL (the AF class, by the segment the beat is in),
#   JP (junctional premature), VE / AE / JE (escape beats) -- these add up to
#   "Total beats", recording_stats' total_beats;
#   X (under an Artifact label), Unidentified (U) and Other (VFib complexes)
#   -- shown, not in "Total beats", as the report leaves them out.
# Tachy / Brady / Pause stay extra rate cards (their beats are N beats, on the
# N card too): not in "Total beats" nor in the "All" button's count.
# Before (_build_template_rows, now only the cards until the analysis is
# there or while recording): N / Other / the rate cards from the live 5 s
# chunks, V / S the detector's labels alone, AF / AFL / Unidentified a Lead II
# R-peak count of their segments, no Paced or Artifact card -- no count was
# another screen's. 2026-12-10_10-54-52: N 1054 (report N 2368), V 279 (V
# Total 571), S 5 (S Total 519), 376 paced beats on no card, "Total beats"
# 2,917 (Total 3975).
# ---------------------------------------------------------------------------
# report class -> (card label, counted in "Total beats")
_REPORT_CLASS_CARDS = {
    'N': ('N', True), 'V': ('V', True), 'S': ('S', True), 'P': ('P', True),
    'J': ('JP', True), 'VE': ('VE', True), 'AE': ('AE', True), 'JE': ('JE', True),
    'X': ('X', False), 'U': ('Unidentified', False), 'Other': ('Other', False),
}
_RATE_ONLY_CARDS = ('Brady', 'Tachy', 'Pause')
_NO_VIEW_SCAN_CARDS = ('X', 'Unidentified', 'Other')   # noise: no clean view to look for


def _report_class_rows(segments, reader, ectopic_beats):
    """The card rows from the report's beat classes (the note above):
    `ectopic_beats` the PVC / PAC detector's beats with the doctor's labels,
    `segments` the auto segments with the doctor's label changes -- what
    report_generator.recording_stats classifies. None without beats.
    A card's beat (first_timestamp) is one of its own beats with a clean
    12-lead view (_cleanest_view): for N a steady sinus beat
    (_rate_card_beats) first; else the beats the detector itself gave the
    card's letter first, those whose view touches no auto segment before
    those clear of Artifact / Unidentified only, then the rest. The noise
    cards (X, Unidentified, Other) show their first beat. Rows carry
    'counted' (in "Total beats") and 'extra' (a rate card)."""
    if not ectopic_beats:
        return None
    from ..lorenz_beats import beat_classes
    from ..report_generator import keep_detector_ectopic_under_artifact, junctional_premature_not_sve
    beats = sorted(ectopic_beats, key=lambda b: float(b.get('timestamp', 0.0) or 0.0))
    classes = keep_detector_ectopic_under_artifact(beats, beat_classes(beats, segments or []))
    classes = ['J' if junctional_premature_not_sve(b, c) else c for b, c in zip(beats, classes)]
    afl_spans = []
    for seg in segments or []:
        try:
            if str(seg.get('label', '')) == 'Atrial Flutter':
                afl_spans.append((float(seg['start_sec']), float(seg['end_sec'])))
        except (KeyError, TypeError, ValueError):
            continue
    af_spans, all_spans, non_nsr_spans = _segment_spans(segments)
    noise_spans = _noise_spans(segments)
    not_sinus_spans = sorted(non_nsr_spans + [(s, e) for s, e, _k in af_spans] + noise_spans)
    det_times, det_labels = _detector_n_index(beats)
    all_times = list(det_times)
    n_times = [float(t) for t, lbl in zip(det_times, det_labels) if lbl == 'N']

    items = {}
    for b, cls in zip(beats, classes):
        t = float(b.get('timestamp', 0.0) or 0.0)
        if cls == 'AF':
            label, counted = ('AFL' if _in_spans(t, afl_spans) else 'AF'), True
        else:
            label, counted = _REPORT_CLASS_CARDS.get(cls, ('Other', False))
        item = items.setdefault(label, {'label': label, 'count': 0, 'rr': [], 'qrs': [],
                                        'counted': counted, 'extra': False, '_own': [], '_lettered': []})
        item['count'] += 1
        item['_own'].append(t)
        if str(b.get('label', '')) == label:
            item['_lettered'].append(t)
        if b.get('rr_ms'):
            item['rr'].append(float(b['rr_ms']))
        if b.get('qrs_ms'):
            item['qrs'].append(float(b['qrs_ms']))

    def by_view(times):
        clear = [t for t in times if _view_clear_of_spans(t, all_spans)]
        taken = set(clear)
        quiet = [t for t in times if t not in taken and _view_clear_of_spans(t, noise_spans)]
        taken.update(quiet)
        return clear + quiet + [t for t in times if t not in taken]

    for label, item in items.items():
        own = item.pop('_own')
        lettered = item.pop('_lettered')
        if label in _NO_VIEW_SCAN_CARDS:
            item['first_timestamp'] = own[0]
            continue
        lettered_set = set(lettered)
        cands = by_view(lettered) + by_view([t for t in own if t not in lettered_set])
        if label == 'N':
            own_set = set(own)
            steady = [t for t in _rate_card_beats('N', det_times, det_labels, not_sinus_spans) if t in own_set]
            steady_set = set(steady)
            cands = steady + [t for t in cands if t not in steady_set]
        view = _cleanest_view(reader, cands, all_times, n_times)
        item['first_timestamp'] = view if view is not None else own[0]

    for label in _RATE_ONLY_CARDS:
        cands = _rate_card_beats(label, det_times, det_labels, not_sinus_spans)
        if not cands:
            continue
        view = _cleanest_view(reader, cands, all_times, n_times)
        items[label] = {'label': label, 'count': len(cands), 'rr': [], 'qrs': [],
                        'counted': False, 'extra': True,
                        'first_timestamp': view if view is not None else cands[0]}

    rows = sorted(items.values(), key=lambda it: it['count'], reverse=True)
    return [{
        'template_key': it['label'],
        'template_id': f'T{i}',
        'label': it['label'],
        'count': it['count'],
        'rr': it['rr'],
        'qrs': it['qrs'],
        'first_timestamp': float(it['first_timestamp'] or 0.0),
        'viewed': True,
        'ambiguous': False,
        'inserted': False,
        'demix': False,
        'auto_update': False,
        'counted': it['counted'],
        'extra': it['extra'],
    } for i, it in enumerate(rows, start=1)]


# 8. HOLTER TEMPLATE PANEL (template gallery)
# The card classes, (label, menu title), in order -- one list for the card's
# class box, the right-click "Template properties", the "Merge template" type
# and the filter buttons (2026-12-08, the user: "sync ko sabko"). Tachy /
# Brady / Pause (the auto rate cards, _rate_class) are extra rate cards; the Merge list's own
# Atrial Fibrillation (Q) / Atrial Flutter (R) / Blocked PAC (O) went: R and O
# fell under Other, and no other list had them. Atrial Flutter (AFL, the auto
# Atrial Flutter segments' card) its own class the same day (the user): it was
# under AF -- a different rhythm (regular F waves, fixed conduction).
_CARD_CLASSES = (
    ("N", "Normal (N)"),
    ("S", "Atrial Premature (S)"),
    ("V", "Ventricular Premature (V)"),
    ("P", "Paced (P)"),
    ("AF", "Atrial Fibrillation (AF)"),
    ("AFL", "Atrial Flutter (AFL)"),
    ("X", "Artifact (X)"),
    ("Tachy", "Tachycardia (Tachy)"),
    ("Brady", "Bradycardia (Brady)"),
    ("Pause", "Pause (Rate)"),
    ("Other", "Other"),
    ("Unidentified", "Unidentified"),
)

# -- TEMPLATE look: one colour per beat class, as the Lorenz plots draw them
# (Tachy / Brady / Pause are extra rate-context cards, not morphology classes;
# AFL has its own card since 2026-12-08 and is in the Lorenz AF class) --
_TEMPLATE_CLASS_COLORS = {"all": "#2F80ED", "N": "#00D215", "S": "#FF3333", "V": "#FF9900", "P": "#00E5FF",
                          "AF": "#FFD700", "AFL": "#B8E01A", "X": "#888888", "Tachy": "#FF4FA3", "Brady": "#3D7BFF",
                          "Pause": "#B36BFF",
                          "Other": "#9AAECB", "unidentified": "#C878FF"}


def _card_class(label) -> str:
    """The class (filter button, colour) of a card label: Unidentified,
    Tachy, Brady, Pause and AFL their own -- Tachy / Brady / Pause were under Other and
    AFL under AF until 2026-12-08 (the user) --, else _template_filter_key's
    (AF for AF / F / Q, Other for unclassified labels)."""
    text = str(label or "").strip()
    low = text.lower()
    if low == "unidentified":
        return "unidentified"
    if low in ("afl", "atrial flutter"):
        return "AFL"
    if low in ("tachy", "tachycardia"):
        return "Tachy"
    if low in ("brady", "bradycardia"):
        return "Brady"
    if low in ("pause", "pause episode"):
        return "Pause"
    code = _template_filter_key(text)
    return "AF" if code in ("F", "Q") else code


def _template_class_color(label: str) -> str:
    """The colour of a template label ("AF", "AFL", "Tachy", "Unidentified" ...)
    by its class (_card_class, as the filter buttons group them)."""
    return _TEMPLATE_CLASS_COLORS.get(_card_class(label), _TEMPLATE_CLASS_COLORS["Other"])


def _template_filter_style(active: bool, color: str) -> str:
    """A filter button: tinted with its class colour when on."""
    c = QColor(color)
    if active:
        return (f"QPushButton{{background:rgba({c.red()},{c.green()},{c.blue()},60);color:#FFFFFF;"
                f"border:1px solid {color};border-radius:7px;padding:3px 10px;font-size:11px;font-weight:bold;}}")
    return ("QPushButton{background:#13213A;color:#C9D4E5;border:1px solid #243552;border-radius:7px;"
            "padding:3px 10px;font-size:11px;font-weight:bold;}"
            f"QPushButton:hover{{border:1px solid {color};color:#FFFFFF;}}")


def _template_dot_icon(color: str):
    from PyQt5.QtGui import QIcon
    pm = QPixmap(10, 10)
    pm.fill(QColor(0, 0, 0, 0))
    painter = QPainter(pm)
    painter.setRenderHint(QPainter.Antialiasing)
    painter.setPen(Qt.NoPen)
    painter.setBrush(QColor(color))
    painter.drawEllipse(1, 1, 8, 8)
    painter.end()
    return QIcon(pm)


class _TemplateMetricCard(QFrame):
    def __init__(self, title: str, value: str = "", accent: str = COL_GREEN, parent=None):
        super().__init__(parent)
        self.setObjectName("tpMetricCard")
        self.setStyleSheet(f"QFrame#tpMetricCard{{background:{UI_PANEL_ALT};border:1px solid {UI_BORDER};border-left:3px solid {accent};border-radius:8px;}}")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 7, 12, 7)
        layout.setSpacing(2)
        lbl = QLabel(title.upper())
        lbl.setStyleSheet(f"color:{UI_MUTED};font-size:9px;font-weight:700;letter-spacing:1px;border:none;background:transparent;")
        self.value = QLabel(value)
        self.value.setTextFormat(Qt.AutoText)       # Beat distribution shows coloured class chips
        self.value.setStyleSheet(f"color:{UI_TEXT};font-size:17px;font-weight:800;border:none;background:transparent;")
        layout.addWidget(lbl)
        layout.addWidget(self.value)

class _LeadTagLabel(QLabel):
    """Header text of one lead cell in the Template view. Callers
    set plain "II  Tachy"; it is shown as the lead name in bold white and
    the template class in the accent colour."""

    def setText(self, text):
        from html import escape
        parts = str(text or "").split(None, 1)
        lead = escape(parts[0]) if parts else ""
        cls = escape(parts[1].strip()) if len(parts) > 1 else ""
        html = f"<span style='color:{COL_WHITE};font-weight:800;'>{lead}</span>"
        if cls:
            html += (f"&nbsp;&nbsp;<span style='color:{UI_MUTED};'>•</span>&nbsp;&nbsp;"
                     f"<span style='color:{UI_ACCENT_HOVER};font-weight:700;'>{cls}</span>")
        super().setText(html)


class _NoWheelComboBox(QComboBox):
    """The card's class box. A mouse wheel / trackpad scroll over it is
    passed on to the card list (which scrolls) instead of changing the class:
    scrolling the cards past it re-labelled the card under the pointer. The
    class changes only from the list a click opens."""

    def wheelEvent(self, event):
        event.ignore()


class _TemplateIdValidator(QValidator):
    """The card's template ID box takes only "T" followed by a number
    (T1, T12 ... up to 4 digits), like the IDs the template list makes.
    Any other letter or character -- typed or pasted -- is refused, so the
    box never shows it. A small "t" is turned into "T" and spaces are
    dropped. A half-typed ID ("" or "T") may stay while the user types; if
    they leave the box like that, fixup() puts back the card's last shown ID
    (the card's _shown_template_id), so the template is never renamed to
    "T" or to nothing."""

    _FULL = re.compile(r"T\d{1,4}")

    def __init__(self, card):
        super().__init__(card)
        self._card = card

    def validate(self, text, pos):
        clean = re.sub(r"\s+", "", text or "")
        if clean[:1] == "t":
            clean = "T" + clean[1:]
        pos = max(0, min(int(pos) - (len(text or "") - len(clean)), len(clean)))
        if self._FULL.fullmatch(clean):
            return QValidator.Acceptable, clean, pos
        if clean in ("", "T"):
            return QValidator.Intermediate, clean, pos
        return QValidator.Invalid, text, pos

    def fixup(self, text):
        last = str(getattr(self._card, "_shown_template_id", "") or "")
        return last if self._FULL.fullmatch(last) else text


class TemplateCardWidget(QFrame):
    clicked = pyqtSignal(object, object)  # (card, event)
    double_clicked = pyqtSignal(object)   # (card)
    template_id_changed = pyqtSignal(object, str)
    class_changed = pyqtSignal(object, str)
    viewed_changed = pyqtSignal(object, bool)

    def __init__(self, parent=None, accent: str = UI_BORDER):
        super().__init__(parent)
        self._accent = accent or UI_BORDER
        self._selected = False
        self._hovered = False
        self._template_key = ""
        self.setObjectName("templateCard")
        self.setCursor(Qt.PointingHandCursor)
        self.setContextMenuPolicy(Qt.DefaultContextMenu)
        self._build_ui()
        self.set_accent(self._accent)

    def _find_template_host(self):
        parent = self.parentWidget()
        while parent is not None:
            if hasattr(parent, "_show_template_card_menu"):
                return parent
            parent = parent.parentWidget()
        window = self.window()
        if window is not None and hasattr(window, "_show_template_card_menu"):
            return window
        return None

    def _build_ui(self):
        self.setMinimumHeight(170)
        self.setFixedWidth(320)
        self.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)

        self._card_style = """
            QFrame#templateCard {{
                background: qlineargradient(x1:0,y1:0,x2:0,y2:1, stop:0 {bg_top}, stop:1 {bg_bottom});
                border: 1px solid {border};
                border-radius: 14px;
            }}
            QLineEdit, QComboBox {{
                background: {ui_bg};
                color: {ui_text};
                border: 1px solid {border};
                border-radius: 7px;
                padding: 4px 7px;
                font-size: 11px;
            }}
            QComboBox QAbstractItemView {{
                background: {ui_panel};
                color: {ui_text};
                selection-background-color: #1E3A5F;
                selection-color: {ui_text};
                border: 1px solid {border};
                outline: 0;
            }}
            QComboBox QAbstractItemView::item {{
                padding: 4px 8px;
                min-height: 18px;
            }}
            QComboBox::drop-down {{ border: none; width: 16px; }}
            QLineEdit:focus, QComboBox:focus {{ border-color: {ui_accent}; }}
            QLabel {{ background: transparent; }}
        """

        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(6)

        header = QHBoxLayout()
        header.setSpacing(6)
        self.id_edit = QLineEdit("T1")
        self.id_edit.setFixedWidth(70)
        self.id_edit.setPlaceholderText("T ID")
        # Only "T" + a number can be typed (_TemplateIdValidator); leaving the
        # box half-typed puts back the last shown ID (set_template_data).
        self._shown_template_id = "T1"
        self.id_edit.setValidator(_TemplateIdValidator(self))
        self.class_combo = _NoWheelComboBox()
        # Options: _CARD_CLASSES -- N, S, V, P, AF, AFL, X, Tachy, Brady, Pause,
        # Other, Unidentified (was Unconfirmed; Unidentified = the auto
        # detector's no-readable-signal stretches; Tachy / Brady -- the auto
        # rate cards' labels -- and AFL always in the list since 2026-12-08,
        # the user: before only on such a card)
        self.class_combo.addItems([code for code, _ in _CARD_CLASSES])
        self.class_combo.setFixedWidth(95)  # wide enough for "Unidentified"
        self.count_pill = QLabel("0 beats")
        self.count_pill.setAlignment(Qt.AlignCenter)
        self.count_pill.setStyleSheet(f"color:{UI_TEXT};font-size:11px;font-weight:800;background:{UI_PANEL_ALT};border:1px solid {self._accent};border-radius:10px;padding:4px 8px;")
        header.addWidget(self.id_edit)
        header.addWidget(self.class_combo)
        header.addStretch()
        header.addWidget(self.count_pill)
        layout.addLayout(header)

        self.badge_container = QWidget()
        badge_row = QHBoxLayout(self.badge_container)
        badge_row.setContentsMargins(0, 0, 0, 0)
        badge_row.setSpacing(5)
        badge_row.addStretch()
        self.badge_labels = {}
        badges_info = [
            ("ambiguous", "?", "It means that at least one classification channel of the beat under the template is not similar, so the template ECG waveform is empty, which is represented by '?'"),
            ("inserted", "+", "Templates classified by beats of inserting beats, creating new templates, or merging templates are marked with '+'"),
            ("demix", "DEMIX", "In the figure, DEMIX represents the template generated by overlay beat, new template operation after reclassification or interval reanalysis, and II represents the overlay channel used by the template."),
            ("auto_update", "AUTO", "Template generated by updating the beat is represented by 'N'")
        ]
        for key, txt, tooltip in badges_info:
            badge = QLabel(txt)
            badge.setToolTip(tooltip)
            badge.setAlignment(Qt.AlignCenter)
            badge.setVisible(False)
            badge.setStyleSheet(f"color:{UI_TEXT};font-size:10px;font-weight:800;background:{UI_PANEL_ALT};border:1px solid {UI_BORDER};border-radius:8px;padding:2px 6px;")
            self.badge_labels[key] = badge
            badge_row.addWidget(badge)
        self.setToolTip("It means that all the beat forms under the template are similar in the template")
        self.badge_container.setVisible(False)
        layout.addWidget(self.badge_container)

        self.thumb = ECGStripCanvas(height=68, color="#39D353", pen_width=1.0)
        self.thumb.setStyleSheet(f"background:{COL_BLACK};border:1px solid {self._accent};border-radius:10px;")
        layout.addWidget(self.thumb, 1)

        bottom = QHBoxLayout()
        bottom.setSpacing(6)
        self.template_no = QLabel("#T1")
        self.template_no.setStyleSheet(f"color:{UI_MUTED};font-size:11px;font-weight:700;border:none;background:transparent;")
        self.view_toggle = QToolButton()
        self.view_toggle.setCheckable(True)
        self.view_toggle.setChecked(True)
        self.view_toggle.setText("\u25c9")
        self.view_toggle.setToolTip("Viewed / not viewed")
        self.view_toggle.setFixedSize(26, 26)
        self.view_toggle.setStyleSheet(f"""
            QToolButton {{
                border: 1px solid {UI_BORDER};
                border-radius: 13px;
                color: {UI_TEXT};
                background: {UI_BG};
                font-weight: 900;
            }}
            QToolButton:hover {{
                border-color: {UI_ACCENT_HOVER};
                background: {UI_PANEL_ALT};
            }}
            QToolButton:checked {{
                background: {UI_SUCCESS};
                color: #07111F;
                border-color: {UI_SUCCESS};
            }}
        """)
        bottom.addWidget(self.template_no)
        bottom.addStretch()
        bottom.addWidget(self.view_toggle)
        layout.addLayout(bottom)

        self.id_edit.editingFinished.connect(self._on_id_edit_finished)
        self.class_combo.currentTextChanged.connect(self._on_class_changed)
        self.view_toggle.toggled.connect(self._on_view_toggle)

        for widget in [self.id_edit, self.class_combo, self.count_pill, self.badge_container, self.thumb, self.template_no, self.view_toggle]:
            try:
                widget.installEventFilter(self)
            except Exception:
                pass
        for badge in self.badge_labels.values():
            try:
                badge.installEventFilter(self)
            except Exception:
                pass

    def eventFilter(self, watched, event):
        if event.type() == QEvent.MouseButtonPress and event.button() == Qt.LeftButton:
            if watched not in (self.id_edit, self.class_combo, self.view_toggle):
                self.clicked.emit(self, event)
                return False
        elif event.type() == QEvent.MouseButtonDblClick and event.button() == Qt.LeftButton:
            if watched not in (self.id_edit, self.class_combo, self.view_toggle):
                self.double_clicked.emit(self)
                return True
        return super().eventFilter(watched, event)

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.clicked.emit(self, event)
        return super().mousePressEvent(event)

    def mouseDoubleClickEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.double_clicked.emit(self)
        return super().mouseDoubleClickEvent(event)

    def contextMenuEvent(self, event):
        host = self._find_template_host()
        if host is not None and hasattr(host, "_show_template_card_menu"):
            host._show_template_card_menu(self, event.globalPos())
            event.accept()
            return
        return super().contextMenuEvent(event)

    def _on_view_toggle(self, checked: bool):
        self.view_toggle.setText("\u25c9" if checked else "\u25cb")
        self.viewed_changed.emit(self, bool(checked))

    def _on_id_edit_finished(self):
        # Qt sends editingFinished only for a valid ID ("T" + number, checked
        # by _TemplateIdValidator), or after its fixup() put the old ID back.
        try:
            self.template_id_changed.emit(self, self.id_edit.text())
        except Exception as e:
            print(f"Error in _on_id_edit_finished: {e}")

    def _on_class_changed(self, text: str):
        try:
            # Defer processing to avoid destroying widget during signal emission
            QTimer.singleShot(0, lambda: self._handle_class_changed(text))
        except Exception as e:
            print(f"Error in _on_class_changed: {e}")
    
    def _handle_class_changed(self, text: str):
        try:
            self.class_changed.emit(self, text)
        except Exception as e:
            print(f"Error in _handle_class_changed: {e}")

    def _apply_styles(self):
        if self._selected:
            border = UI_ACCENT_HOVER
            bg_top = "#1A2C49"
            bg_bottom = UI_PANEL_ALT
        else:
            border = UI_ACCENT_HOVER if self._hovered else self._accent
            bg_top = UI_PANEL_ALT if self._hovered else UI_PANEL
            bg_bottom = UI_PANEL if self._hovered else UI_CARD
        self.setStyleSheet(self._card_style.format(border=border, bg_top=bg_top, bg_bottom=bg_bottom, ui_text=UI_TEXT, ui_accent=UI_ACCENT, ui_bg=UI_BG, ui_panel=UI_PANEL))
        self.count_pill.setStyleSheet(f"color:{UI_TEXT};font-size:11px;font-weight:800;background:{UI_PANEL_ALT};border:1px solid {border};border-radius:10px;padding:4px 8px;")
        self.thumb.setStyleSheet(f"background:{COL_BLACK};border:1px solid {border};border-radius:10px;")

    def set_accent(self, accent: str):
        self._accent = accent or UI_BORDER
        self._apply_styles()

    def set_selected(self, selected: bool):
        self._selected = bool(selected)
        self._apply_styles()

    def enterEvent(self, event):
        self._hovered = True
        self._apply_styles()
        return super().enterEvent(event)

    def leaveEvent(self, event):
        self._hovered = False
        self._apply_styles()
        return super().leaveEvent(event)

    def set_template_data(self, data: dict):
        self._template_key = str(data.get("template_key") or data.get("template_id") or data.get("id") or "")
        template_id = str(data.get("template_id", data.get("id", "T?")))
        label = str(data.get("label", "N"))
        count = int(data.get("count", 0) or 0)
        self.id_edit.blockSignals(True)
        self.class_combo.blockSignals(True)
        self.view_toggle.blockSignals(True)
        self.id_edit.setText(template_id)
        self._shown_template_id = template_id  # _TemplateIdValidator.fixup puts this back
        if label and self.class_combo.findText(label) < 0:
            self.class_combo.addItem(label)
        self.class_combo.setCurrentText(label if self.class_combo.findText(label) >= 0 else (label[:1] if label else "N"))
        self.count_pill.setText(f"{count} beats")
        idx = data.get("index")
        self.template_no.setText(f"#{idx}" if idx is not None else template_id)

        flags = {
            "ambiguous": bool(data.get("ambiguous")),
            "inserted": bool(data.get("inserted")),
            "demix": bool(data.get("demix")),
            "auto_update": bool(data.get("auto_update")),
        }
        any_badge = False
        for key, badge in self.badge_labels.items():
            visible = flags.get(key, False)
            any_badge = any_badge or visible
            badge.setVisible(visible)
            if key == "ambiguous":
                badge.setStyleSheet(f"color:{UI_WARNING};font-size:10px;font-weight:900;background:#221F12;border:1px solid {UI_WARNING};border-radius:8px;padding:2px 6px;")
            elif key == "inserted":
                badge.setStyleSheet(f"color:{UI_TEXT};font-size:10px;font-weight:900;background:#17311F;border:1px solid {UI_SUCCESS};border-radius:8px;padding:2px 6px;")
            elif key == "demix":
                badge.setStyleSheet(f"color:{UI_TEXT};font-size:10px;font-weight:900;background:#122C46;border:1px solid #2D9CDB;border-radius:8px;padding:2px 6px;")
            elif key == "auto_update":
                badge.setStyleSheet(f"color:{UI_TEXT};font-size:10px;font-weight:900;background:{UI_PANEL_ALT};border:1px solid {UI_MUTED};border-radius:8px;padding:2px 6px;")
        self.badge_container.setVisible(any_badge)

        self.view_toggle.blockSignals(True)
        self.view_toggle.setChecked(bool(data.get("viewed", True)))
        self.view_toggle.setText("\u25c9" if self.view_toggle.isChecked() else "\u25cb")
        self.view_toggle.blockSignals(False)
        self.id_edit.blockSignals(False)
        self.class_combo.blockSignals(False)

        waveform = data.get("waveform")
        if waveform is not None:
            x = np.linspace(0, len(waveform) / 500.0, len(waveform)) if len(waveform) else []
            self.thumb.set_data(x, waveform)
        else:
            self.thumb.set_data([], [])


def _ask_item(parent, title: str, label: str, items: List[str]):
    """One of `items` picked in the app's theme -- the Merge template type
    (2026-12-08, the user: "text no visible"). QInputDialog.getItem took this
    panel's dark background and kept black text and the platform's buttons:
    its label, list and OK / Cancel could not be read. The same small dialog
    as the HRV tab's template name (holter_hrv._ask_text). Returns (item, ok)
    as QInputDialog.getItem."""
    from .holter_hrv import _dialog_style
    dlg = QDialog(parent)
    dlg.setWindowTitle(title)
    dlg.setWindowFlags(dlg.windowFlags() & ~Qt.WindowContextHelpButtonHint)
    dlg.setStyleSheet(
        f"QDialog {{ background:{UI_PANEL}; }}" + _dialog_style()
        + f"QComboBox {{ background:{UI_PANEL_ALT}; color:{UI_TEXT}; border:1px solid {UI_BORDER};"
          f" border-radius:6px; padding:4px 8px; font-size:12px; min-height:20px; }}"
          f"QComboBox:hover, QComboBox:focus, QComboBox:on {{ border-color:{UI_ACCENT}; }}"
          f"QComboBox QAbstractItemView {{ background:{UI_PANEL}; color:{UI_TEXT}; border:1px solid {UI_BORDER};"
          f" selection-background-color:#1E3A5F; selection-color:{UI_TEXT}; outline:0; }}")
    lay = QVBoxLayout(dlg)
    lay.setContentsMargins(18, 16, 18, 16)
    lay.setSpacing(10)
    lay.addWidget(QLabel(label))
    combo = QComboBox()
    combo.addItems(list(items))
    combo.setMinimumWidth(280)
    combo.setCursor(Qt.PointingHandCursor)
    # the open list styled on itself, its rows by a styled delegate: the
    # platform's own rows kept dark text with a bright blue / orange focus row
    from PyQt5.QtWidgets import QStyledItemDelegate
    combo.setItemDelegate(QStyledItemDelegate(combo))
    combo.view().setStyleSheet(
        f"QAbstractItemView {{ background:{UI_PANEL}; color:{UI_TEXT}; border:1px solid {UI_BORDER}; outline:0; }}"
        f"QAbstractItemView::item {{ color:{UI_TEXT}; }}"
        f"QAbstractItemView::item:hover, QAbstractItemView::item:selected {{ background:#1E3A5F; color:#FFFFFF; }}")
    lay.addWidget(combo)
    row = QHBoxLayout()
    row.addStretch(1)
    ok_btn, cancel_btn = QPushButton('OK'), QPushButton('Cancel')
    for b in (ok_btn, cancel_btn):
        b.setCursor(Qt.PointingHandCursor)
        row.addWidget(b)
    ok_btn.setDefault(True)
    ok_btn.clicked.connect(dlg.accept)
    cancel_btn.clicked.connect(dlg.reject)
    lay.addLayout(row)
    dlg._combo = combo
    ok = dlg.exec_() == QDialog.Accepted
    return combo.currentText(), ok


class HolterBeatTemplatePanel(QWidget):
    seek_requested = pyqtSignal(float)
    # The cards (a copy of the rows) every time they change -- built, rebuilt
    # when the detection is done, renamed, given another class, merged,
    # deleted (all through _refresh_stats). The OVERVIEW tab's Templates
    # table shows these same cards (holter_overview.set_template_rows).
    templates_changed = pyqtSignal(list)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setStyleSheet(f"background:{UI_BG};")
        self._template_rows = []
        self._current_filter = "all"
        self._selected_template_key = ""
        self._selected_template_keys = []
        self._card_widgets = []
        self._waveform_cache = {}
        self._replay_engine = None
        self._last_metrics = []
        self._last_summary = {}
        self._segments_pending_path = None
        self._build_ui()

    def _find_template_host(self):
        parent = self.parentWidget()
        while parent is not None:
            if hasattr(parent, "_show_template_card_menu"):
                return parent
            parent = parent.parentWidget()
        window = self.window()
        if window is not None and hasattr(window, "_show_template_card_menu"):
            return window
        return None
    def _build_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(8)

        title = QLabel("Template System")
        title.setStyleSheet(f"QLabel{{color:{UI_TEXT};font-size:13px;font-weight:bold;background:transparent;border:none;border-left:3px solid {UI_ACCENT};padding:4px 10px;}}")
        layout.addWidget(title)

        stats = QGridLayout()
        stats.setHorizontalSpacing(8)
        stats.setVerticalSpacing(8)
        self._stat_cards = {
            "total": _TemplateMetricCard("Total beats", "0", "#8B9BB4"),
            "templates": _TemplateMetricCard("Templates", "0", "#2F80ED"),
            # beats on the Unidentified card(s) (was "Unconfirmed": cards not viewed)
            "unidentified": _TemplateMetricCard("Unidentified", "0", _TEMPLATE_CLASS_COLORS["unidentified"]),
            "beat_distribution": _TemplateMetricCard("Beat distribution", "N: 0", "#16C172"),
        }
        self._stat_cards["total"].setToolTip(
            "N + V + S + Paced + AF / AFL + escape and junctional premature beats, as Total on OVERVIEW / REPLAY\n"
            "and report page 1. Artifact (X), Unidentified and VFib (Other) complexes are not in it;\n"
            "Tachy / Brady / Pause cards are N beats counted on the N card.")
        stats.addWidget(self._stat_cards["total"], 0, 0)
        stats.addWidget(self._stat_cards["templates"], 0, 1)
        stats.addWidget(self._stat_cards["unidentified"], 0, 2)
        stats.addWidget(self._stat_cards["beat_distribution"], 0, 3)
        stats.setColumnStretch(0, 1)
        stats.setColumnStretch(1, 1)
        stats.setColumnStretch(2, 1)
        stats.setColumnStretch(3, 3)       # the class chips need the room
        layout.addLayout(stats)

        filter_row = QHBoxLayout()
        filter_row.setSpacing(8)
        filter_lbl = QLabel("Filter")
        filter_lbl.setStyleSheet(f"color:{UI_MUTED};font-size:11px;font-weight:700;border:none;background:transparent;")
        filter_row.addWidget(filter_lbl)
        self._filter_buttons = {}
        for key, text in [
            ("all", "All"),
            ("N", "N"),
            ("S", "S"),
            ("V", "V"),
            ("P", "P"),
            ("AF", "AF"),
            ("AFL", "AFL"),             # 2026-12-08 (the user): was under AF
            ("X", "X"),
            ("Tachy", "Tachy"),         # 2026-12-08 (the user): were under Other
            ("Brady", "Brady"),
            ("Pause", "Pause"),
            ("Other", "Other"),
            # was "Unconfirmed" (cards marked not viewed); now the cards of
            # the auto detector's Unidentified segments (see _build_template_rows)
            ("unidentified", "Unidentified"),
        ]:
            btn = QPushButton(text)
            btn.setCheckable(True)
            btn.setChecked(key == "all")
            btn.setToolTip({
                "all": "Show all templates",
                "N": "Show normal templates",
                "S": "Show supraventricular templates",
                "V": "Show ventricular templates",
                "P": "Show paced templates",
                "AF": "Show atrial fibrillation templates",
                "AFL": "Show atrial flutter templates",
                "X": "Show artifact templates",
                "Tachy": "Show tachycardia templates",
                "Brady": "Show bradycardia templates",
                "Pause": "Show pause rate-context templates",
                "Other": "Show uncategorized templates",
                "unidentified": "Show the Unidentified template (signal with no readable P / QRS / T)",
            }.get(key, text))
            btn.setFixedHeight(28)
            btn.setCursor(Qt.PointingHandCursor)
            if key != "all":
                btn.setIcon(_template_dot_icon(_TEMPLATE_CLASS_COLORS.get(key, "#FFFFFF")))
            btn.setStyleSheet(_template_filter_style(key == "all", _TEMPLATE_CLASS_COLORS.get(key, "#FFFFFF")))
            btn.clicked.connect(lambda checked=False, k=key: self._set_filter(k))
            self._filter_buttons[key] = btn
            filter_row.addWidget(btn)
        filter_row.addStretch()
        layout.addLayout(filter_row)

        self._scroll = QScrollArea()
        self._scroll.setWidgetResizable(True)
        self._scroll.setFrameShape(QFrame.NoFrame)
        self._scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self._scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self._scroll.setStyleSheet(f"QScrollArea{{background:{UI_BG};border:none;}}")
        self._cards_host = QWidget()
        self._cards_host.setStyleSheet(f"background:{UI_BG};")
        self._cards_layout = QGridLayout(self._cards_host)
        self._cards_layout.setContentsMargins(0, 0, 0, 0)
        self._cards_layout.setSpacing(7)
        self._cards_layout.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        self._scroll.setWidget(self._cards_host)

        self._splitter = QSplitter(Qt.Horizontal)
        self._splitter.addWidget(self._scroll)

        # 12-lead view of the selected template, in the same card style as
        # the metric cards / template cards above it.
        self._detail_grid_host = QFrame()
        self._detail_grid_host.setObjectName("tpDetailCard")
        self._detail_grid_host.setStyleSheet(
            f"QFrame#tpDetailCard{{background:{UI_PANEL};border:1px solid {UI_BORDER};border-radius:10px;}}")
        detail_outer = QVBoxLayout(self._detail_grid_host)
        detail_outer.setContentsMargins(10, 8, 10, 10)
        detail_outer.setSpacing(8)

        detail_head = QHBoxLayout()
        detail_head.setSpacing(10)
        detail_title = QLabel("Template View")
        detail_title.setStyleSheet(f"QLabel{{color:{UI_TEXT};font-size:13px;font-weight:bold;background:transparent;"
                                   f"border:none;border-left:3px solid {UI_ACCENT};padding:4px 10px;}}")
        detail_hint = QLabel("Click a template card to see its beat on all 12 leads")
        detail_hint.setStyleSheet(f"color:{UI_MUTED};font-size:11px;background:transparent;border:none;")
        detail_hint.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        detail_hint.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)  # never widens the panel
        detail_head.addWidget(detail_title)
        detail_head.addWidget(detail_hint, 1)
        detail_outer.addLayout(detail_head)

        self._detail_layout = QGridLayout()
        self._detail_layout.setContentsMargins(0, 0, 0, 0)
        self._detail_layout.setHorizontalSpacing(8)
        self._detail_layout.setVerticalSpacing(8)
        detail_outer.addLayout(self._detail_layout, 1)
        self._detail_canvases = []
        lead_names_12 = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
        for i in range(12):
            lead_name = lead_names_12[i]
            frame = QFrame()
            frame.setObjectName("tpLeadFrame")
            frame.setStyleSheet(f"QFrame#tpLeadFrame{{background:qlineargradient(x1:0,y1:0,x2:0,y2:1,"
                                f"stop:0 {UI_PANEL_ALT}, stop:1 {UI_CARD});border:1px solid {UI_BORDER};"
                                f"border-radius:10px;}}")
            flayout = QVBoxLayout(frame)
            flayout.setContentsMargins(6, 4, 6, 6)
            flayout.setSpacing(4)

            info = QWidget()
            info.setFixedHeight(20)
            info.setStyleSheet("background:transparent;border:none;")
            info_layout = QHBoxLayout(info)
            info_layout.setContentsMargins(2, 0, 2, 0)
            info_layout.setSpacing(4)
            lbl_type = _LeadTagLabel()
            lbl_type.setTextFormat(Qt.RichText)
            lbl_type.setStyleSheet("font-size:11px;border:none;background:transparent;")
            lbl_type.setText(lead_name)
            info_layout.addWidget(lbl_type)
            info_layout.addStretch()
            flayout.addWidget(info)

            canvas = ECGStripCanvas(height=60, color=COL_GREEN, pen_width=1.0, lead_name=lead_name, show_vertical_lines=False, show_annotations=True, show_rr_numbers=False, disable_all_coloring=False)
            canvas.set_paper_speed(25)
            canvas.set_gain(1.5)
            # Fill the cell: the trace height scales with the canvas height.
            canvas.setMinimumHeight(44)
            canvas.setMaximumHeight(16777215)
            canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
            flayout.addWidget(canvas, 1)

            self._detail_layout.addWidget(frame, i // 3, i % 3)
            self._detail_canvases.append({"frame": frame, "canvas": canvas, "type": lbl_type, "lead_name": lead_name})
        for r in range(4):
            self._detail_layout.setRowStretch(r, 1)
        for c in range(3):
            self._detail_layout.setColumnStretch(c, 1)

        # Cards column wide enough for one whole card (320 px) + scrollbar.
        self._scroll.setMinimumWidth(340)
        self._splitter.addWidget(self._detail_grid_host)
        self._splitter.setSizes([360, 1000])
        self._splitter.setStretchFactor(0, 0)
        self._splitter.setStretchFactor(1, 1)
        self._splitter.setChildrenCollapsible(False)
        layout.addWidget(self._splitter, 1)

    def update_from_metrics(self, metrics_list: list, summary: dict):
        """Build the cards. Analysed recording (the detector's beats and the
        auto segments are there): one per report beat class, counted as
        OVERVIEW / REPLAY and report page 1 count them (_report_class_rows).
        Until then, and while recording: one per beat label plus AF / AFL /
        Unidentified (see
        _build_template_rows).  The chunks' own template ids (C01, C02 ...)
        restart in every chunk, so they are not used to join chunks: joined
        by id, chunk 1's N, V and Tachy clusters all became one card.
        The auto segments come from the detection cache; when the detection
        has not run yet it is started in the background and the cards are
        rebuilt when it is done (independent of the Auto Arrhythmia
        Detection button)."""
        self._last_metrics = metrics_list
        self._last_summary = summary
        engine = self._get_replay_engine()
        reader = getattr(engine, "_reader", None) if engine is not None else None
        segments = self._auto_segments(reader)
        ectopic_beats = self._ectopic_beats(reader) if segments is not None else None
        # analysed: the cards are the report's beat classes (2026-12-31)
        rows = None
        if reader is not None and segments is not None and ectopic_beats:
            try:
                rows = _report_class_rows(segments, reader, ectopic_beats)
            except Exception as e:
                print(f"[Template] report class cards unavailable: {e}")
        if rows is not None:
            self._template_rows = rows
        else:
            try:
                self._template_rows = _build_template_rows(metrics_list, segments, reader, ectopic_beats)
            except Exception as e:
                print(f"[Template] AF / AFL / Unidentified cards unavailable: {e}")
                self._template_rows = _build_template_rows(metrics_list, None, None)
        self._waveform_cache.clear()      # a card's beat may have moved
        self._refresh_stats()
        self._render_cards()

    def _auto_segments(self, reader):
        """detect_arrhythmias() segments for the recording, or None while the
        detection is still running (it then rebuilds the cards when done)."""
        path = getattr(reader, "path", None) if reader is not None else None
        if not path:
            return None
        try:
            from ..auto_segment_arrthymia_detection import detect_arrhythmias_async, get_cached_detection
        except Exception as e:
            print(f"[Template] Auto segment detection unavailable: {e}")
            return None
        cached = get_cached_detection(path)
        if cached is not None:
            # with the doctor's label changes (auto_segment_edits)
            from ..auto_segment_edits import apply_edits_to_segments
            return apply_edits_to_segments(cached, os.path.dirname(os.path.abspath(path)))
        if getattr(self, "_segments_pending_path", None) != path:
            self._segments_pending_path = path

            def _on_ready(_segments, p=path):
                if self._segments_pending_path != p:
                    return
                self._segments_pending_path = None
                eng = self._get_replay_engine()
                if getattr(getattr(eng, "_reader", None), "path", None) == p:
                    self.update_from_metrics(self._last_metrics, self._last_summary)

            detect_arrhythmias_async(path, _on_ready)
        return None

    def _ectopic_beats(self, reader):
        """ectopic_beats_detector's beats for the recording (the V / S cards;
        the doctor's beat labels applied, beat_label_edits), or None while
        that detection is still running (it then rebuilds the cards when
        done). A result delivered without a cache entry (the detection
        failed) is kept for this recording, so the rebuild does not start it
        again."""
        path = getattr(reader, "path", None) if reader is not None else None
        if not path:
            return None
        try:
            from ..ectopic_beats_detector import detect_ectopic_beats_async
            from ..beat_label_edits import apply_beat_edits, edited_cached_beats
        except Exception as e:
            print(f"[Template] PVC / PAC detection unavailable: {e}")
            return None
        cached = edited_cached_beats(path)
        if cached is not None:
            return cached
        done = getattr(self, "_ectopic_result", None)
        if done is not None and done[0] == path:
            return apply_beat_edits(done[1], os.path.dirname(os.path.abspath(path)))
        if getattr(self, "_ectopic_pending_path", None) != path:
            self._ectopic_pending_path = path

            def _on_ready(beats, p=path):
                if self._ectopic_pending_path != p:
                    return
                self._ectopic_pending_path = None
                self._ectopic_result = (p, list(beats or []))
                eng = self._get_replay_engine()
                if getattr(getattr(eng, "_reader", None), "path", None) == p:
                    self.update_from_metrics(self._last_metrics, self._last_summary)

            detect_ectopic_beats_async(path, _on_ready)
        return None

    def set_replay_engine(self, engine):
        self._replay_engine = engine
        self._waveform_cache.clear()
        self._render_cards()

    def _row_key(self, row: dict) -> str:
        return str(row.get("template_key") or row.get("template_id") or row.get("label") or "")

    def _filtered_rows(self):
        """The cards of the chosen filter button: All, or those whose label's
        class (_card_class) is the button's -- Unidentified, Tachy and Brady
        only under their own button, not Other; AFL under its own, not AF. A
        class with no button of its own (the escape cards VE / AE / JE) is
        under Other, as JP is."""
        filtered = []
        buttons = getattr(self, "_filter_buttons", {})
        for row in self._template_rows:
            label = str(row.get("label", "N") or "N").strip() or "N"
            cls = _card_class(label)
            if cls not in buttons:
                cls = "Other"
            if self._current_filter == "all" or cls == self._current_filter:
                filtered.append(row)
        return filtered

    def _refresh_stats(self):
        """The stat cards and the filter buttons' counts from the cards; then
        templates_changed with the cards (every change of the cards ends
        here, so the OVERVIEW Templates table follows each one).
        "Total beats": the cards counted in the report's Total ('counted':
        N, V, S, P, AF, AFL, JP and the escapes -- not X, Unidentified, Other
        nor the rate cards; _report_class_rows), so it is OVERVIEW's / REPLAY's
        Total. The "All" button: every complex, the rate cards ('extra')
        left out -- their beats are on the N card already. Rows without
        those keys (the cards before the analysis, _build_template_rows): all
        counted, as before."""
        total_beats = sum(int(row.get("count", 0) or 0) for row in self._template_rows
                          if row.get("counted", True))
        unidentified = sum(int(row.get("count", 0) or 0) for row in self._template_rows
                           if str(row.get("label", "")).strip() == "Unidentified")
        label_totals = {}
        for row in self._template_rows:
            label = str(row.get("label", "N") or "N").strip() or "N"
            label_totals[label] = label_totals.get(label, 0) + int(row.get("count", 0) or 0)
        self._stat_cards["total"].value.setText(f"{int(total_beats):,}")
        self._stat_cards["templates"].value.setText(str(len(self._template_rows)))
        self._stat_cards["unidentified"].value.setText(f"{int(unidentified):,}")

        preferred = [code for code, _ in _CARD_CLASSES if code != "Other"]
        dist_parts = []
        for key in preferred:
            value = int(label_totals.pop(key, 0) or 0)
            if value > 0:
                dist_parts.append(f"{key}: {value:,}")
        for key in sorted(label_totals):
            value = int(label_totals.get(key, 0) or 0)
            if value > 0:
                dist_parts.append(f"{key}: {value:,}")
        # the class chips in their class colours (same names and order as before)
        chips = []
        for part in dist_parts:
            name, _, num = part.partition(": ")
            chips.append(f"<span style='color:{_template_class_color(name)};'>&#9679;</span>&nbsp;"
                         f"<span style='color:#C9D4E5;font-weight:700;'>{name}</span>&nbsp;"
                         f"<span style='color:#FFFFFF;font-weight:800;'>{num}</span>")
        self._stat_cards["beat_distribution"].value.setText(
            "&nbsp;&nbsp;&nbsp;".join(chips) if chips else "No beat classes")
        # each filter button shows how many beats it holds (the rows _filtered_rows would give)
        _names = {"all": "All", "unidentified": "Unidentified"}
        _saved_filter = self._current_filter
        for _k, _btn in getattr(self, "_filter_buttons", {}).items():
            self._current_filter = _k
            _n = sum(int(r.get("count", 0) or 0) for r in self._filtered_rows()
                     if _k != "all" or not r.get("extra"))
            _btn.setText(f"{_names.get(_k, _k)}  {_n:,}")
        self._current_filter = _saved_filter
        self.templates_changed.emit([dict(row) for row in self._template_rows])

    def _set_selected_keys(self, keys):
        ordered = []
        for key in keys or []:
            value = str(key or "").strip()
            if value and value not in ordered:
                ordered.append(value)
        self._selected_template_keys = ordered
        self._selected_template_key = ordered[0] if ordered else ""
        self._sync_card_selection()

    def _sync_card_selection(self):
        selected = set(self._selected_template_keys)
        visible = []
        for card in self._card_widgets:
            try:
                is_selected = card._template_key in selected
                card.set_selected(is_selected)
                if is_selected:
                    visible.append(card._template_key)
            except Exception:
                pass
        if visible:
            self._selected_template_key = visible[0]
        elif self._selected_template_keys:
            self._selected_template_key = self._selected_template_keys[0]
        else:
            self._selected_template_key = ""

        # The 12-lead view follows a card that is on screen.  With no card
        # (a filter with no templates, e.g. AF before any AF beat) it is
        # cleared instead of keeping the previous filter's template.
        if visible:
            self._update_detail_grid(self._selected_template_key)
        elif not self._card_widgets:
            self._clear_detail_grid()

    def _clear_detail_grid(self):
        for item in getattr(self, "_detail_canvases", []):
            item["canvas"].set_data([], [])
            item["type"].setText(item["lead_name"])

    def _row_for_key(self, template_key: str):
        template_key = str(template_key or "")
        for row in self._template_rows:
            if self._row_key(row) == template_key:
                return row
        return None

    def _selected_rows(self):
        selected = set(self._selected_template_keys)
        return [row for row in self._template_rows if self._row_key(row) in selected]

    def _selected_keys_for_card(self, card):
        card_key = str(getattr(card, "_template_key", "") or "")
        if self._selected_template_keys and card_key in set(self._selected_template_keys):
            return list(self._selected_template_keys)
        return [card_key] if card_key else []

    def _rename_template_key(self, old_key: str, new_key: str):
        old_key = str(old_key or "")
        new_key = str(new_key or "")
        if not old_key or not new_key or old_key == new_key:
            return
        for row in self._template_rows:
            if self._row_key(row) == old_key:
                row["template_key"] = new_key
        if old_key in self._waveform_cache:
            self._waveform_cache[new_key] = self._waveform_cache.pop(old_key)
        self._selected_template_keys = [new_key if key == old_key else key for key in self._selected_template_keys]
        if self._selected_template_key == old_key:
            self._selected_template_key = new_key

    def _apply_template_label(self, keys, label: str):
        key_set = set(keys or [])
        changed = False
        for row in self._template_rows:
            if self._row_key(row) in key_set:
                row["label"] = str(label or "N").strip() or "N"
                changed = True
        if changed:
            self._refresh_stats()
            self._render_cards()

    def _apply_template_viewed(self, keys, viewed: bool):
        key_set = set(keys or [])
        changed = False
        for row in self._template_rows:
            if self._row_key(row) in key_set:
                row["viewed"] = bool(viewed)
                changed = True
        if changed:
            self._refresh_stats()
            self._render_cards()

    def _select_all_visible(self):
        self._set_selected_keys([self._row_key(row) for row in self._filtered_rows()])

    def _reverse_visible_selection(self):
        visible = [self._row_key(row) for row in self._filtered_rows()]
        selected = set(self._selected_template_keys)
        new_keys = [key for key in self._selected_template_keys if key not in visible]
        new_keys.extend(key for key in visible if key not in selected)
        self._set_selected_keys(new_keys)
    def _set_filter(self, key: str):
        try:
            self._current_filter = key
            for k, btn in self._filter_buttons.items():
                is_active = (k == key)
                btn.setChecked(is_active)
                btn.setStyleSheet(_template_filter_style(is_active, _TEMPLATE_CLASS_COLORS.get(k, "#FFFFFF")))
            self._refresh_stats()
            self._render_cards()
        except Exception as e:
            print(f"Error in _set_filter: {e}")
            import traceback
            traceback.print_exc()

    def _on_card_template_id_changed(self, card, text: str):
        try:
            old_key = str(getattr(card, "_template_key", "") or "")
            new_id = str(text or "").strip() or old_key
            row = self._row_for_key(old_key)
            if row is None:
                return
            row["template_id"] = new_id
            row["template_key"] = new_id
            if old_key != new_id:
                self._rename_template_key(old_key, new_id)
            self._refresh_stats()
            # Defer card rendering to avoid destroying card during signal
            QTimer.singleShot(10, self._render_cards)
        except Exception as e:
            print(f"Error in _on_card_template_id_changed: {e}")

    def _on_card_class_changed(self, card, text: str):
        try:
            key = str(getattr(card, "_template_key", "") or "")
            row = self._row_for_key(key)
            if row is None:
                return
            row["label"] = str(text or "N").strip() or "N"
            row["viewed"] = True  # choosing a class marks the card viewed
            
            self._refresh_stats()
            # Defer card rendering to avoid destroying card during signal
            QTimer.singleShot(10, self._render_cards)
        except Exception as e:
            print(f"Error in _on_card_class_changed: {e}")

    def _on_card_viewed_changed(self, card, viewed: bool):
        try:
            key = str(getattr(card, "_template_key", "") or "")
            row = self._row_for_key(key)
            if row is None:
                return
            row["viewed"] = bool(viewed)
            self._refresh_stats()
            # Defer card rendering to avoid destroying card during signal
            QTimer.singleShot(10, self._render_cards)
        except Exception as e:
            print(f"Error in _on_card_viewed_changed: {e}")

    def _delete_selected_templates(self, keys=None):
        keys = list(keys or self._selected_template_keys)
        if not keys:
            return
        if _show_message_box(self, QMessageBox.Question, "Delete templates",
                             f"Delete {len(keys)} selected template(s)?",
                             QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
            return
        key_set = set(keys)
        self._template_rows = [row for row in self._template_rows if self._row_key(row) not in key_set]
        for key in key_set:
            self._waveform_cache.pop(key, None)
        self._selected_template_keys = []
        self._selected_template_key = ""
        self._refresh_stats()
        self._render_cards()

    def _confirm_delete_templates(self, count: int) -> bool:
        # the app's message box (holter_hrv.themed_message_box): this box's own
        # 'QMessageBox QPushButton' style did not reach its Yes / No
        return _show_message_box(self, QMessageBox.Question, "Delete templates",
                                 f"Delete {count} selected template(s)?",
                                 QMessageBox.Yes | QMessageBox.No, QMessageBox.No) == QMessageBox.Yes
    def _merge_selected_templates(self, keys=None):
        keys = list(keys or self._selected_template_keys)
        key_set = set(keys)
        rows = [row for row in self._template_rows if self._row_key(row) in key_set]
        
        # Check if only one template is selected
        if len(rows) < 2:
            _show_message_box(
                self,
                QMessageBox.Information,
                "Merge Templates",
                "Only one template selected.\n\n"
                "Ctrl + Click to select manually to merge template\n"
                "Shift + Click to select all to merge template"
            )
            return
        
        labels = []
        for row in rows:
            label = str(row.get("label", "N") or "N").strip() or "N"
            if label not in labels:
                labels.append(label)
        if len(labels) == 1:
            merged_label = labels[0]
        else:
            # the card classes (_CARD_CLASSES, as the card's class box); the
            # app's own dialog: QInputDialog's text could not be read (_ask_item)
            titles = {title: code for code, title in _CARD_CLASSES}
            choice, ok = _ask_item(self, "Merge template", "Choose the merged template type:", list(titles))
            if not ok:
                return
            merged_label = titles.get(choice, choice)
        base = dict(rows[0])
        total_count = sum(int(row.get("count", 0) or 0) for row in rows)
        rr_values = []
        qrs_values = []
        for row in rows:
            rr_values.extend([float(v) for v in (row.get("rr", []) or []) if v is not None])
            qrs_values.extend([float(v) for v in (row.get("qrs", []) or []) if v is not None])
        base["label"] = merged_label
        base["count"] = total_count
        base["rr"] = rr_values
        base["qrs"] = qrs_values
        base["first_timestamp"] = min(float(row.get("first_timestamp", 0.0) or 0.0) for row in rows)
        base["viewed"] = all(bool(row.get("viewed", True)) for row in rows)
        base["ambiguous"] = any(bool(row.get("ambiguous", False)) for row in rows)
        base["inserted"] = True  # Always show "+" badge for merged templates
        base["demix"] = any(bool(row.get("demix", False)) for row in rows)
        base["auto_update"] = any(bool(row.get("auto_update", False)) for row in rows)
        base["_original_templates"] = [dict(row) for row in rows]  # Store original templates for unmerge
        base.setdefault("template_id", base.get("template_id") or f"T{len(self._template_rows) + 1}")
        base["template_key"] = base.get("template_id") or base.get("label") or "T"
        new_rows = []
        inserted = False
        for row in self._template_rows:
            key = self._row_key(row)
            if key in key_set:
                self._waveform_cache.pop(key, None)
                if not inserted:
                    new_rows.append(base)
                    inserted = True
            else:
                new_rows.append(row)
        self._template_rows = new_rows
        self._selected_template_keys = [base["template_key"]]
        self._selected_template_key = base["template_key"]
        self._refresh_stats()
        self._render_cards()

    def _unmerge_template(self, template_key):
        row = self._row_for_key(template_key)
        if row is None or "_original_templates" not in row:
            return
        
        original_templates = row["_original_templates"]
        if not original_templates:
            return
        
        # Replace the merged template with the original templates
        new_rows = []
        found = False
        for r in self._template_rows:
            key = self._row_key(r)
            if key == template_key:
                found = True
                # Add back the original templates, removing the _original_templates field to avoid recursion
                for orig in original_templates:
                    orig_copy = dict(orig)
                    orig_copy.pop("_original_templates", None)
                    new_rows.append(orig_copy)
            else:
                new_rows.append(r)
        
        if found:
            self._template_rows = new_rows
            self._waveform_cache.pop(template_key, None)
            # Select the first original template
            if original_templates:
                first_key = self._row_key(original_templates[0])
                self._selected_template_keys = [first_key]
                self._selected_template_key = first_key
            self._refresh_stats()
            self._render_cards()

    def _open_overlay_analysis(self, card):
        host = self.window()
        if host is None:
            return
        try:
            if hasattr(host, "_focus_tab"):
                host._focus_tab("REPLAY")
            template_key = str(getattr(card, "_template_key", "") or "")
            row = self._row_for_key(template_key)
            if row is not None and hasattr(host, "set_magnifier_focus"):
                host.set_magnifier_focus(card.thumb, card.thumb._magnifier_source_payload(), QPoint(max(8, card.thumb.width() // 2), max(8, card.thumb.height() // 2)))
                self.seek_requested.emit(float(row.get("first_timestamp", 0.0) or 0.0))
        except Exception:
            pass

    def _open_lorenz_plots(self, card):
        """The card menu's "Lorenz plots": the LORENZ tab (2026-12-08, the
        user; was REPLAY), the replay moved to the template's first beat as
        before. Found by its panel: holter_ui's tab name aliases send
        'lorenz' to REPLAY."""
        host = self.window()
        if host is None:
            return
        try:
            tabs = getattr(host, "_tabs", None)
            lorenz = getattr(host, "_lorenz_tab_panel", None)
            if tabs is not None and lorenz is not None and tabs.indexOf(lorenz) >= 0:
                tabs.setCurrentWidget(lorenz)
            row = self._row_for_key(str(getattr(card, "_template_key", "") or ""))
            if row is not None:
                self.seek_requested.emit(float(row.get("first_timestamp", 0.0) or 0.0))
        except Exception:
            pass

    def _show_template_card_menu(self, card, global_pos):
        card_key = str(getattr(card, "_template_key", "") or "")
        if not card_key:
            return
        if not self._selected_template_keys or card_key not in set(self._selected_template_keys):
            self._set_selected_keys([card_key])
        target_keys = list(self._selected_template_keys) or [card_key]
        menu = QMenu(self)
        menu.setStyleSheet(f"QMenu {{ background: {UI_PANEL}; color: {UI_TEXT}; border: 1px solid {UI_BORDER}; padding: 6px; }} QMenu::item {{ padding: 6px 20px 6px 18px; border-radius: 4px; }} QMenu::item:selected {{ background: #1E3A5F; color: {UI_TEXT}; }} QMenu::separator {{ height: 1px; background: {UI_BORDER}; margin: 6px 4px; }}")
        prop_menu = menu.addMenu("Template properties")
        # Options: _CARD_CLASSES, as the card's class box and Merge template
        # (Unidentified was Unconfirmed; Tachy / Brady since 2026-12-08)
        for code, title in _CARD_CLASSES:
            action = prop_menu.addAction(title)
            action.triggered.connect(lambda checked=False, c=code: self._apply_template_label(target_keys, c))
        func_menu = menu.addMenu("Function")
        func_menu.addAction("Delete").triggered.connect(lambda: self._delete_selected_templates(target_keys))
        func_menu.addAction("Select All").triggered.connect(self._select_all_visible)
        func_menu.addAction("Reverse Selection").triggered.connect(self._reverse_visible_selection)
        merge_action = menu.addAction("Merge template")
        merge_action.setEnabled(True)  # Always enable - let merge function handle validation
        merge_action.triggered.connect(lambda: self._merge_selected_templates(target_keys))
        
        # Add Unmerge Template option
        unmerge_action = menu.addAction("Unmerge template")
        # Enable only if we have a single selected template that has original templates stored
        has_original = len(target_keys) == 1
        if has_original:
            row = self._row_for_key(target_keys[0])
            has_original = row is not None and "_original_templates" in row
        unmerge_action.setEnabled(has_original)
        unmerge_action.triggered.connect(lambda: self._unmerge_template(target_keys[0]))
        
        ok_menu = menu.addMenu("Template OK/Cancel")
        ok_menu.addAction("Confirm").triggered.connect(lambda: self._apply_template_viewed(target_keys, True))
        ok_menu.addAction("Unconfirm").triggered.connect(lambda: self._apply_template_viewed(target_keys, False))
        menu.addAction("Overlay beat analysis").triggered.connect(lambda: self._open_overlay_analysis(card))
        menu.addAction("Lorenz plots").triggered.connect(lambda: self._open_lorenz_plots(card))
        menu.exec_(global_pos)
    def _on_card_clicked(self, card, event):
        template_key = str(getattr(card, "_template_key", "") or "")
        if not template_key:
            return
        
        modifiers = event.modifiers() if event else Qt.NoModifier
        ctrl_pressed = bool(modifiers & Qt.ControlModifier)
        shift_pressed = bool(modifiers & Qt.ShiftModifier)
        
        filtered = self._filtered_rows()
        filtered_keys = [self._row_key(row) for row in filtered]
        
        if ctrl_pressed:
            # Toggle selection
            current = list(self._selected_template_keys)
            if template_key in current:
                current.remove(template_key)
            else:
                current.append(template_key)
            self._set_selected_keys(current)
        elif shift_pressed and self._selected_template_keys:
            # Range selection
            last_key = self._selected_template_keys[-1]
            try:
                last_idx = filtered_keys.index(last_key)
                curr_idx = filtered_keys.index(template_key)
                start = min(last_idx, curr_idx)
                end = max(last_idx, curr_idx)
                self._set_selected_keys(filtered_keys[start:end+1])
            except ValueError:
                self._set_selected_keys([template_key])
        else:
            # Single selection
            self._set_selected_keys([template_key])
        
        row = self._row_for_key(template_key)
        if template_key and row and not ctrl_pressed and not shift_pressed:
            self.seek_requested.emit(float(row.get("first_timestamp", 0.0) or 0.0))
            
        self._update_detail_grid(template_key)

    def _on_card_double_clicked(self, card):
        """On double-click, select the card and immediately load 12-lead waveforms."""
        template_key = str(getattr(card, "_template_key", "") or "")
        if not template_key:
            return
        # Select only this card
        self._set_selected_keys([template_key])
        # Scroll the detail grid into view if splitter is collapsed
        if hasattr(self, "_splitter"):
            sizes = self._splitter.sizes()
            if sizes and len(sizes) == 2 and sizes[1] < 100:
                total = sum(sizes)
                self._splitter.setSizes([220, max(100, total - 220)])
        # Load all 12 leads for this template
        self._update_detail_grid(template_key)

    def _get_replay_engine(self):
        if self._replay_engine is not None:
            return self._replay_engine
        win = self.window()
        if win is not None and getattr(win, "_replay_engine", None) is not None:
            self._replay_engine = win._replay_engine
            return self._replay_engine
        parent = self.parentWidget()
        while parent is not None:
            if getattr(parent, "_replay_engine", None) is not None:
                self._replay_engine = parent._replay_engine
                return self._replay_engine
            parent = parent.parentWidget()
        return None

    def _update_detail_grid(self, template_key: str):
        if not hasattr(self, "_detail_canvases"):
            return

        row = self._row_for_key(template_key)
        if row is None and self._template_rows:
            row = self._template_rows[0]

        label = "N"
        first_ts = 0.0
        rr_med   = 0.0
        qrs_med  = 0.0
        if row:
            label     = str(row.get("label", "N") or "N").strip() or "N"
            first_ts  = float(row.get("first_timestamp", 0.0) or 0.0)
            rr_list   = row.get("rr", []) or []
            qrs_list  = row.get("qrs", []) or []
            rr_med    = float(np.median(rr_list))  if rr_list  else 0.0
            qrs_med   = float(np.median(qrs_list)) if qrs_list else 0.0

        engine = self._get_replay_engine()
        data   = None
        n_real = 0
        pre    = 0.60
        post   = 0.90
        t_start = max(0.0, first_ts - pre)

        if engine is not None and hasattr(engine, "_reader") and engine._reader is not None:
            try:
                t_end = min(float(engine.duration_sec), first_ts + post)
                raw_data = engine._reader.read_range(t_start, t_end)
                if (isinstance(raw_data, np.ndarray)
                        and raw_data.ndim == 2
                        and raw_data.shape[0] >= 1
                        and raw_data.shape[1] > 10):
                    data   = raw_data
                    n_real = data.shape[0]
            except Exception as e:
                print(f"[12-lead] read_range error: {e}")

        beat_annotations = [{"timestamp": first_ts, "label": label, "short_code": label, "type": "beat"}]

        for i, item in enumerate(self._detail_canvases):
            canvas = item["canvas"]
            canvas.set_gain(1.5)

            if data is not None and i < n_real:
                lead_raw = np.asarray(data[i], dtype=float)
                n_pts = len(lead_raw)
                x = np.arange(n_pts, dtype=float) / 500.0
                canvas.set_data(x, lead_raw,
                                beat_annotations=beat_annotations,
                                start_sec=t_start)
            else:
                synthetic = self._make_thumbnail_waveform(rr_med, qrs_med)
                lead_name = item.get("lead_name", "")
                if lead_name == "aVR":
                    lead_wave = 2048.0 - (synthetic - 2048.0) * 0.8
                elif lead_name in ("III", "aVL"):
                    lead_wave = 2048.0 + (synthetic - 2048.0) * 0.65
                elif lead_name in ("V1", "V2"):
                    lead_wave = 2048.0 + (synthetic - 2048.0) * 0.85
                elif lead_name in ("V3", "V4", "V5"):
                    lead_wave = 2048.0 + (synthetic - 2048.0) * 1.3
                else:
                    lead_wave = synthetic
                x = np.arange(len(lead_wave), dtype=float) / 500.0
                canvas.set_data(x, lead_wave,
                                beat_annotations=beat_annotations,
                                start_sec=t_start)

            item["type"].setText(f"{item['lead_name']}  {label}")



    def _render_cards(self):
        try:
            # Disconnect all signals from old cards before deleting
            for card in self._card_widgets:
                try:
                    card.clicked.disconnect()
                    card.template_id_changed.disconnect()
                    card.class_changed.disconnect()
                    card.viewed_changed.disconnect()
                except Exception:
                    pass
            
            while self._cards_layout.count():
                item = self._cards_layout.takeAt(0)
                widget = item.widget()
                if widget is not None:
                    widget.deleteLater()
            
            self._card_widgets = []
            filtered = self._filtered_rows()
            filtered_keys = [self._row_key(row) for row in filtered]
            selected_visible = [key for key in filtered_keys if key in set(self._selected_template_keys)]
            if filtered and not selected_visible:
                self._set_selected_keys([filtered_keys[0]])
            elif selected_visible:
                self._selected_template_key = selected_visible[0]
            elif not self._selected_template_keys:
                self._selected_template_key = ""

            for idx, row in enumerate(filtered):
                label = str(row.get("label", "N") or "N").strip() or "N"
                # every card the same plain border (was a colour by the label's
                # first letter: V orange, Other yellow, N blue ...); hover and
                # selection still light it blue
                accent = UI_BORDER
                card = TemplateCardWidget(accent=accent)
                rr = row.get("rr", []) or []
                qrs = row.get("qrs", []) or []
                rr_med = float(np.median(rr)) if rr else 0.0
                qrs_med = float(np.median(qrs)) if qrs else 0.0
                waveform = self._resolve_template_waveform(row, rr_med, qrs_med)
                template_key = self._row_key(row)
                card.clicked.connect(self._on_card_clicked)
                card.double_clicked.connect(self._on_card_double_clicked)
                card.template_id_changed.connect(self._on_card_template_id_changed)
                card.class_changed.connect(self._on_card_class_changed)
                card.viewed_changed.connect(self._on_card_viewed_changed)
                card.set_template_data({
                    "template_key": template_key,
                    "index": idx + 1,
                    "template_id": row.get("template_id", f"T{idx+1}"),
                    "label": row.get("label", "N"),
                    "count": row.get("count", 0),
                    "viewed": row.get("viewed", True),
                    "ambiguous": row.get("ambiguous", False),
                    "inserted": row.get("inserted", False),
                    "demix": row.get("demix", False),
                    "auto_update": row.get("auto_update", False),
                    "waveform": waveform,
                })
                card.set_selected(template_key in set(self._selected_template_keys))
                row_idx = idx
                col_idx = 0
                self._cards_layout.addWidget(card, row_idx, col_idx)
                self._card_widgets.append(card)
            
            self._sync_card_selection()
        except Exception as e:
            import traceback
            print(f"Error in _render_cards: {e}")
            traceback.print_exc()

    def _resolve_template_waveform(self, row: dict, rr_ms: float, qrs_ms: float):
        try:
            key = str(row.get("template_key") or row.get("template_id") or row.get("label") or "T")
            cached = self._waveform_cache.get(key)
            if cached is not None:
                return cached
            first_ts = float(row.get("first_timestamp", 0.0) or 0.0)
            waveform = None
            engine = getattr(self, "_replay_engine", None)
            try:
                if engine is not None and hasattr(engine, "_reader") and engine._reader is not None:
                    fs = float(getattr(engine, "fs", 500.0) or 500.0)
                    pre = 0.35
                    post = 0.55
                    data = engine._reader.read_range(max(0.0, first_ts - pre), min(float(engine.duration_sec), first_ts + post))
                    if isinstance(data, np.ndarray) and data.ndim == 2 and data.shape[0] > 1 and data.shape[1] > 8:
                        lead = np.asarray(data[1], dtype=float)
                        baseline = float(np.median(lead))
                        centered = lead - baseline
                        if np.ptp(centered) > 1.0:
                            x_old = np.linspace(0.0, 1.0, centered.size)
                            x_new = np.linspace(0.0, 1.0, 300)
                            centered = np.interp(x_new, x_old, centered)
                            centered = centered - float(np.median(centered))
                            peak = max(float(np.max(np.abs(centered))), 1.0)
                            centered = np.clip(centered / peak * 1400.0, -1800.0, 1800.0)
                            waveform = 2048.0 + centered
            except Exception:
                waveform = None
            if waveform is None:
                waveform = self._make_thumbnail_waveform(rr_ms, qrs_ms)
            self._waveform_cache[key] = waveform
            return waveform
        except Exception as e:
            print(f"Error in _resolve_template_waveform: {e}")
            return self._make_thumbnail_waveform(rr_ms, qrs_ms)

    def _make_thumbnail_waveform(self, rr_ms: float, qrs_ms: float):
        t = np.linspace(0, 1.2, 300)
        rr_scale = np.clip(rr_ms / 900.0, 0.55, 1.8) if rr_ms > 0 else 1.0
        qrs_scale = np.clip(qrs_ms / 80.0, 0.6, 1.8) if qrs_ms > 0 else 1.0
        p = 0.04 * np.exp(-((t - 0.14) / 0.028) ** 2)
        q = -0.14 * np.exp(-((t - 0.275) / 0.010) ** 2)
        r = 1.35 * np.exp(-((t - 0.31) / (0.014 / qrs_scale)) ** 2)
        s = -0.36 * np.exp(-((t - 0.335) / 0.014) ** 2)
        tw = 0.22 * np.exp(-((t - 0.63) / (0.09 * rr_scale)) ** 2)
        st = 0.025 * np.exp(-((t - 0.45) / 0.05) ** 2)
        wave = p + q + r + s + tw + st
        return 2048.0 + wave * 1200.0

    def _on_template_clicked(self, row, _col):
        if 0 <= row < len(self._template_rows):
            self.seek_requested.emit(float(self._template_rows[row].get("first_timestamp", 0.0)))


