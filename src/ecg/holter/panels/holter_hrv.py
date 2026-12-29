"""HRV tab -- HRV Event view, laid out as a clinical 12-lead Holter's:

  left:  one row per period -- D1, D2 ... (each calendar day of the
         recording), Entire, Hour (each hour from the start), and periods the
         doctor inserted -- with Start at, Duration, Mean NN, SDNN, SDANN,
         TRIIDX, pNN50, Status; Insert / Reset / Remove under it; every
         column as wide as its header and text, on a narrow screen the
         table scrolls sideways (_FitColumns, the HRV-FD table's too);
  right: the selected period's NN histogram (0-2.0 s), its figures (NNs,
         Mean NN, TRIIDX, SDNN, SDANN, SDNNIDX, rMSSD, pNN50) and the
         Conclusion box with Save as conclusion (saves the Conclusion for the
         report).

HRV-FD (the side button under HRV-TD): Entire (and inserted periods) with
Mean NN, VLF, LF, HF, LFnu, HFnu, LF/HF, Status ("Data invalid" when no 5 min
segment qualifies); the selected period's power spectrum (0 - 0.5 Hz, 3D:
every 5 min segment's) and its figures -- hrv_frequency.

The figures are time-domain HRV (Task Force of the ESC / NASPE, 1996) from
the PVC / PAC detector's beats (ectopic_beats_detector, the beats every
other tab shows): an NN interval is the RR between two consecutive normal
('N') beats of sinus rhythm -- a PVC / PAC / paced beat ends the NN run on
both sides, a beat with no trusted QRS ('Q': Artifact; inside Unidentified
a beat unlike the dominant beat -- one like it is 'N' there since
2026-12-08 and counts) too,
and so does a beat inside an AF / Atrial Flutter / SVT / VT / VFib /
3rd degree AV block segment (NOT_SINUS_LABELS) -- kept when _NN_MIN_MS <=
NN <= _NN_MAX_MS and it passes the 20% rule (_drop_sudden_changes: the
pause of a blocked beat, a missed beat, an ectopic beat called 'N'). SDANN / SDNNIDX from the 5 min segments of
the period (from its start), TRIIDX from the 1/128 s histogram. Until
2026-12-04 the tab read the live metrics' 10 s chunk averages and SDANN was
SDNN x 0.82.

The doctor's inserted periods, removed rows and Conclusion are kept in the
recording's folder (hrv_events.json) -- a doctor change: Reanalysis moves it
away with the others (recording_analysis._DOCTOR_FILES), so the recording
analysed again shows the default rows. The Conclusion is saved as it is
typed and by Save as conclusion ("Save as template" until 2026-12-09, the
user); the report prints it under the charts of its HRV SUMMARY REPORT page
(load_hrv_conclusion). Until 2026-12-07 the button asked a name and kept the
text as a template for every recording (hrv_conclusion_templates.json in the
app's data folder) and Quote templates put one in; the user took Quote
templates out, so the button saves this recording's Conclusion (that file is
no longer read).
"""

from __future__ import annotations

import json
import os
from datetime import datetime
from typing import Dict, List, Optional

import numpy as np

from PyQt5.QtCore import QDateTime, QEvent, QObject, QRectF, QTimer, Qt
from PyQt5.QtGui import QColor, QFont, QPainter, QPainterPath, QPen
from PyQt5.QtWidgets import (
    QDateTimeEdit, QDialog, QFrame, QGridLayout, QHBoxLayout, QHeaderView, QInputDialog, QLabel,
    QMessageBox, QPlainTextEdit, QPushButton, QSplitter, QStackedWidget, QTableWidget, QTableWidgetItem,
    QVBoxLayout, QWidget, QAbstractItemView,
)

from ..holter_helpers import (
    UI_ACCENT, UI_BG, UI_BORDER, UI_MUTED, UI_PANEL, UI_PANEL_ALT, UI_TEXT,
    _card_style, _card_title_style, _style_btn, _table_style,
)


def _seg_btn_style(active: bool) -> str:
    """One button of a segmented toggle (its group frame draws the outline)."""
    if active:
        return (f"QPushButton{{background:{UI_ACCENT};color:#FFFFFF;border:none;border-radius:6px;"
                "padding:4px 14px;font-size:12px;font-weight:bold;}")
    return (f"QPushButton{{background:transparent;color:{UI_MUTED};border:none;border-radius:6px;"
            "padding:4px 14px;font-size:12px;font-weight:bold;}"
            f"QPushButton:hover{{color:{UI_TEXT};background:#1A2C49;}}")


# ---------------------------------------------------------------------------
# Time-domain HRV
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# NN HRV figures -- the one source of every HRV figure of the software
# (2026-12-04): this tab, the recording summary (replay_engine.get_summary:
# OVERVIEW, REPLAY, the cards, the report's pages) and the report's first
# page all call these functions. An NN interval is the RR between two
# consecutive normal ('N') beats of the PVC / PAC detector in sinus rhythm
# (not inside a NOT_SINUS_LABELS segment -- recording_nn), edited by the 20%
# rule (_drop_sudden_changes) (Task Force of the
# ESC / NASPE, 1996); before, OVERVIEW / REPLAY / the report took every RR of
# the live recording worker (metrics.jsonl), PVCs included and beats missed:
# rMSSD 316 ms where the NNs give 116 (2026-11-06 15:18:05, 20 PVCs). Plain
# numpy / scipy, no Qt -- callers outside this tab import them inside their
# functions.
# ---------------------------------------------------------------------------
_NN_MIN_MS = 200.0             # an NN outside these is no heartbeat interval (missed / double beat)
_NN_MAX_MS = 3000.0
_SEGMENT_SEC = 300.0           # SDANN / SDNNIDX segments: 5 min (Task Force)
_SEGMENT_MIN_NN = 10           # a 5 min segment with fewer NNs is left out of both
_TRI_BIN_MS = 1000.0 / 128.0   # HRV triangular index bin: 1/128 s (Task Force)
HIST_MAX_SEC = 2.0             # the histogram's axis, 0 - 2.0 s

# Rhythms that are not sinus rhythm. An NN interval is the RR between two
# beats the sinus node made (Task Force), so a beat inside an auto segment
# of one of these (the doctor's label changes included, as the Lorenz
# classes and the beat counts take them) is no NN beat, although the PVC /
# PAC detector calls it 'N' (it judges each beat's shape and timing, not
# the rhythm). Seen on "Full test new" (2026-11-28 15:04:51): 1729 of its
# 2665 NNs were SVT (1526, ~300 ms), AF / Flutter (157) and VT (46) beats
# (2026-12-04). 3rd degree AV block: the QRS comes from an escape focus, not
# the sinus node (its steady RR would pass the 20% rule, so its label takes
# it out). 1st degree AV block, bundle branch blocks and 2nd degree AV block
# stay in: their beats are conducted from the sinus node, and a 2nd degree
# block's pause (the blocked beat) goes by the 20% rule -- its label is not
# used: on MIT-BIH / INCART the detector's 2nd degree segments were on 25
# records, the cardiologists' notes show a 2nd degree block on one (mit_231;
# the others bigeminy, trigeminy, SVT, sinus brady, junctional rhythm,
# PVC / PAC records).
NOT_SINUS_LABELS = ('Atrial Fibrillation', 'Atrial Flutter', 'Supraventricular Tachycardia (SVT)',
                    'Ventricular Tachycardia', 'Ventricular Fibrillation', 'Third-degree AV Block')

# The 20% rule of clinical HRV editing (_drop_sudden_changes): an NN more
# than this fraction away from the NN before it is no heart rate variation.
_NN_CHANGE_MAX = 0.20


def _inside_spans(times, spans) -> np.ndarray:
    """For each of `times` (s): is it inside one of `spans` [(start, end) s,
    ends included]."""
    t = np.asarray(times, dtype=float)
    merged = []
    for a, b in sorted((float(a), float(b)) for a, b in (spans or []) if b >= a):
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    if not merged or t.size == 0:
        return np.zeros(t.size, dtype=bool)
    starts = np.array([m[0] for m in merged])
    ends = np.array([m[1] for m in merged])
    k = np.searchsorted(starts, t, side='right') - 1
    return (k >= 0) & (t <= ends[np.clip(k, 0, None)])


def _drop_sudden_changes(t, nn, chain):
    """The 20% rule on the candidate NNs (time order; `chain`: the run of
    normal beats each belongs to): an NN that differs by more than
    _NN_CHANGE_MAX from the last kept NN of its run is dropped -- the pause
    of a blocked beat (Mobitz I: 818 -> 1190 -> 810 ms), a missed beat, an
    ectopic beat the detector called 'N' (its short-long pair: 800, 500,
    1100, 800 keeps 800, 800). An NN close to the last dropped one instead is
    kept as a new steady rate (an abrupt rate step does not lock every NN
    after it out). A drop ends the run: no successive difference (rMSSD,
    pNN50) is taken across it. The first NN of a run is kept. Returns the
    kept (t, nn, run id)."""
    kept_t, kept_nn, kept_run = [], [], []
    run = -1
    last_chain = None
    ref = dropped = None
    for ti, x, c in zip(t, nn, chain):
        if c != last_chain:
            last_chain, ref, dropped = c, None, None
            run += 1
        near_ref = ref is None or abs(x - ref) <= _NN_CHANGE_MAX * ref
        near_dropped = dropped is not None and abs(x - dropped) <= _NN_CHANGE_MAX * dropped
        if not (near_ref or near_dropped):
            dropped = x
            continue
        if dropped is not None:          # an NN was dropped since the last kept one
            run += 1
            dropped = None
        ref = x
        kept_t.append(ti)
        kept_nn.append(x)
        kept_run.append(run)
    return kept_t, kept_nn, kept_run


def nn_intervals(beats: List[dict], not_sinus_spans=None) -> Dict[str, np.ndarray]:
    """NN intervals of the detector's beats: {'t': end time (s), 'nn': ms,
    'chain': id of the unbroken run of normal beats the NN belongs to} --
    successive differences (rMSSD, pNN50) are taken only inside a run. A
    beat inside one of `not_sinus_spans` [(start, end) s: the
    NOT_SINUS_LABELS segments, recording_nn] is not a normal beat, nor is
    the first beat after one: a segment can end a beat early -- "Full test
    new" Atrial Flutter ending 15:22:00 (1029.21 s), its last beat at
    1029.61 s (RR 400 ms, QRS 112 ms like the flutter's) gave a 568 ms "NN"
    to the first sinus beat. (When the end is exact this drops one real NN.)
    Then the 20% rule (_drop_sudden_changes)."""
    pts = sorted((float(b.get('timestamp', 0.0)), str(b.get('label', 'N')),
                  bool(b.get('escape_type'))) for b in (beats or []))
    in_rhythm = _inside_spans([p[0] for p in pts], not_sinus_spans)
    if in_rhythm.size > 1:
        in_rhythm = in_rhythm | np.concatenate(([False], in_rhythm[:-1]))   # + the first beat after a span
    normal = [lab == 'N' and not is_escape and not r
              for (_, lab, is_escape), r in zip(pts, in_rhythm)]
    cand_t, cand_nn, cand_chain = [], [], []
    chain = 0
    for i in range(1, len(pts)):
        t0, t1 = pts[i - 1][0], pts[i][0]
        nn = (t1 - t0) * 1000.0
        if normal[i - 1] and normal[i] and _NN_MIN_MS <= nn <= _NN_MAX_MS:
            cand_t.append(t1)
            cand_nn.append(nn)
            cand_chain.append(chain)
        else:
            chain += 1
    t_out, nn_out, chain_out = _drop_sudden_changes(cand_t, cand_nn, cand_chain)
    return {'t': np.asarray(t_out, dtype=float), 'nn': np.asarray(nn_out, dtype=float),
            'chain': np.asarray(chain_out, dtype=int)}


def hrv_figures(nn: Dict[str, np.ndarray], start: float, end: float) -> dict:
    """Time-domain HRV of the NN intervals ending in [start, end) s."""
    sel = (nn['t'] >= start) & (nn['t'] < end)
    x, t, ch = nn['nn'][sel], nn['t'][sel], nn['chain'][sel]
    out = {'nns': int(x.size), 'mean_nn': None, 'sdnn': None, 'sdann': None, 'sdnnidx': None,
           'rmssd': None, 'pnn50': None, 'triidx': None, 'hist': np.zeros(0)}
    if x.size == 0:
        return out
    out['mean_nn'] = float(np.mean(x))
    if x.size > 1:
        out['sdnn'] = float(np.std(x, ddof=1))
    # successive differences inside unbroken runs of normal beats
    same = ch[1:] == ch[:-1]
    d = np.diff(x)[same]
    if d.size:
        out['rmssd'] = float(np.sqrt(np.mean(d * d)))
        out['pnn50'] = float(100.0 * np.mean(np.abs(d) > 50.0))
    # 5 min segments from the period's start
    seg = np.floor((t - start) / _SEGMENT_SEC).astype(int)
    means, sds = [], []
    for k in np.unique(seg):
        v = x[seg == k]
        if v.size >= _SEGMENT_MIN_NN:
            means.append(float(np.mean(v)))
            sds.append(float(np.std(v, ddof=1)))
    if len(means) >= 2:
        out['sdann'] = float(np.std(means, ddof=1))
    if sds:
        out['sdnnidx'] = float(np.mean(sds))
    # triangular index: NNs / the tallest 1/128 s bin
    counts = np.bincount(np.floor(x / _TRI_BIN_MS).astype(int))
    if counts.size and counts.max() > 0:
        out['triidx'] = float(x.size / counts.max())
    # the histogram drawn: 1/128 s bins over 0 - HIST_MAX_SEC (an NN past
    # the axis is counted in the figures above but not drawn -- piled into
    # the last bin it read as a peak at 2.0 s)
    n_bins = int(round(HIST_MAX_SEC * 1000.0 / _TRI_BIN_MS))
    b = np.floor(x / _TRI_BIN_MS).astype(int)
    out['hist'] = np.bincount(b[b < n_bins], minlength=n_bins)[:n_bins]
    return out


_TREND_STEP_SEC = 300.0        # one point per 5 min segment
_TREND_LONG_SEC = 3600.0       # SDANN / SDNNIDX: the last hour of segments up to the point

# (key, name, unit, y max as the clinical Holter's axes; raised to fit a larger value)
TREND_ROWS = (
    ('sdnn', 'SDNN', 'ms', 400.0),
    ('sdann', 'SDANN', 'ms', 400.0),
    ('sdnnidx', 'SDNNIDX', 'ms', 200.0),
    ('rmssd', 'rMSSD', 'ms', 400.0),
    ('pnn50', 'pNN50', '(%)', 100.0),
    ('triidx', 'TRIIDX', '(1)', 80.0),
)


def hrv_tendency(nn: Dict[str, np.ndarray], duration: float) -> dict:
    """The six HRV trends, one point per 5 min segment from the recording's
    start (at the segment's middle): SDNN, rMSSD, pNN50 and TRIIDX of the
    segment (hrv_figures); SDANN and SDNNIDX of the last hour of segments up
    to it (SDANN needs two segments of >= _SEGMENT_MIN_NN NNs). A segment
    with fewer than _SEGMENT_MIN_NN NNs has no point -- the line breaks
    there. {'t': [s], key: [value or nan]}."""
    out = {'t': []}
    for k, *_ in TREND_ROWS:
        out[k] = []
    n_seg = int(np.ceil(max(0.0, duration) / _TREND_STEP_SEC))
    for i in range(n_seg):
        a, b = i * _TREND_STEP_SEC, min(duration, (i + 1) * _TREND_STEP_SEC)
        f = hrv_figures(nn, a, b)
        long = hrv_figures(nn, max(0.0, b - _TREND_LONG_SEC), b) if f['nns'] >= _SEGMENT_MIN_NN else {}
        out['t'].append((a + b) / 2.0)
        ok = f['nns'] >= _SEGMENT_MIN_NN
        for k in ('sdnn', 'rmssd', 'pnn50', 'triidx'):
            v = f.get(k) if ok else None
            out[k].append(np.nan if v is None else float(v))
        for k in ('sdann', 'sdnnidx'):
            v = long.get(k) if ok else None
            out[k].append(np.nan if v is None else float(v))
    return {k: np.asarray(v, dtype=float) for k, v in out.items()}


_FD_SEG_SEC = 300.0            # 5 min segments (Task Force short-term recordings)
_FD_RESAMPLE_HZ = 4.0          # the NN tachogram resampled evenly at 4 Hz
_FD_MIN_COVER = 0.8            # a segment's NNs must cover >= 80% of it (the rest interpolated)
_FD_BANDS = {'vlf': (0.0033, 0.04), 'lf': (0.04, 0.15), 'hf': (0.15, 0.40)}   # Hz, Task Force
PSD_MAX_HZ = 0.5               # the spectrum's axis


def hrv_frequency(nn: Dict[str, np.ndarray], start: float, end: float) -> dict:
    """Frequency-domain HRV of [start, end) s (Task Force of the ESC /
    NASPE, 1996): the period cut into whole 5 min segments from its start;
    in each segment whose NN intervals cover >= _FD_MIN_COVER of it, the NN
    tachogram (NN value at its beat's time) resampled at 4 Hz by a cubic
    spline -- also across the gaps the PVC / PAC / unreadable beats leave --,
    its linear trend taken out, a Hann window, the periodogram (ms^2/Hz);
    the segments' spectra averaged. Band powers integrated: VLF 0.0033-0.04,
    LF 0.04-0.15, HF 0.15-0.40 Hz; Total Power 0.0033-0.40 Hz (ms^2);
    LFnu / HFnu = LF / HF x 100 / (Total - VLF). 'valid' False when no
    segment qualifies (a period under 5 min, or too few normal beats) --
    the table's "Data invalid"."""
    from scipy.interpolate import CubicSpline
    from scipy.signal import detrend, periodogram
    out = {'valid': False, 'nns': 0, 'mean_nn': None, 'analysed_sec': 0.0, 'freqs': np.zeros(0),
           'psd': np.zeros(0), 'seg_psd': [], 'vlf': None, 'lf': None, 'hf': None, 'tp': None,
           'lfnu': None, 'hfnu': None, 'lf_hf': None}
    if nn is None or end - start < _FD_SEG_SEC:
        return out
    n_seg = int((end - start) // _FD_SEG_SEC)
    n_samp = int(_FD_SEG_SEC * _FD_RESAMPLE_HZ)
    grid_t = np.arange(n_samp) / _FD_RESAMPLE_HZ
    spectra, used_nn = [], []
    freqs = None
    for k in range(n_seg):
        a = start + k * _FD_SEG_SEC
        b = a + _FD_SEG_SEC
        sel = (nn['t'] >= a) & (nn['t'] < b)
        t, x = nn['t'][sel], nn['nn'][sel]
        if x.size < 10 or x.sum() / 1000.0 < _FD_MIN_COVER * _FD_SEG_SEC:
            continue
        # cubic spline through the NN values (straight lines damped HF: a
        # 0.25 Hz sine of 312 ms^2 read 223); held flat before the first /
        # after the last NN of the segment
        tt = np.clip(a + grid_t, t[0], t[-1])
        y = CubicSpline(t, x)(tt) if t.size >= 4 and np.all(np.diff(t) > 0) else np.interp(tt, t, x)
        y = detrend(y, type='linear')
        freqs, p = periodogram(y, fs=_FD_RESAMPLE_HZ, window='hann', detrend=False, scaling='density')
        spectra.append(p)
        used_nn.append(x)
    if not spectra:
        return out
    psd = np.mean(spectra, axis=0)
    df = float(freqs[1] - freqs[0]) if freqs.size > 1 else 0.0

    def band(lo, hi):
        m = (freqs >= lo) & (freqs < hi)
        return float(np.sum(psd[m]) * df)

    vlf, lf, hf = band(*_FD_BANDS['vlf']), band(*_FD_BANDS['lf']), band(*_FD_BANDS['hf'])
    tp = band(_FD_BANDS['vlf'][0], _FD_BANDS['hf'][1])
    allx = np.concatenate(used_nn)
    out.update({'valid': True, 'nns': int(allx.size), 'mean_nn': float(np.mean(allx)),
                'analysed_sec': len(spectra) * _FD_SEG_SEC, 'freqs': freqs, 'psd': psd,
                'seg_psd': spectra, 'vlf': vlf, 'lf': lf, 'hf': hf, 'tp': tp,
                'lfnu': 100.0 * lf / (tp - vlf) if tp - vlf > 0 else None,
                'hfnu': 100.0 * hf / (tp - vlf) if tp - vlf > 0 else None,
                'lf_hf': lf / hf if hf > 0 else None})
    return out


def not_sinus_spans(path: str) -> Optional[list]:
    """[(start, end) s] of the recording's auto segments (with the doctor's
    label changes, auto_segment_edits) whose rhythm is in NOT_SINUS_LABELS;
    None when the segments are not saved for the current file and code."""
    try:
        from ..auto_segment_arrthymia_detection import get_cached_detection
        from ..auto_segment_edits import apply_edits_to_segments
        segments = apply_edits_to_segments(get_cached_detection(path),
                                           os.path.dirname(os.path.abspath(path)))
    except Exception:
        return None
    if segments is None:
        return None
    out = []
    for s in segments:
        if str(s.get('label', '')) in NOT_SINUS_LABELS:
            try:
                out.append((float(s['start_sec']), float(s['end_sec'])))
            except (KeyError, TypeError, ValueError):
                continue
    return out


def recording_nn(path: str) -> Optional[Dict[str, np.ndarray]]:
    """NN intervals of the recording at `path` (its .ecgh) from the saved
    PVC / PAC beats with the doctor's beat labels (beat_label_edits), the
    beats of its AF / Flutter / SVT / VT / VFib / 3rd
    degree AV block segments left out (not_sinus_spans; all beats judged by their label when
    the segments are not saved); None when the beats are not saved for the
    current file and code (the recording not analysed, a live recording).
    Every HRV figure of the software comes from here."""
    try:
        from ..beat_label_edits import edited_cached_beats
        beats = edited_cached_beats(path)
    except Exception:
        return None
    if not beats:
        return None
    return nn_intervals(beats, not_sinus_spans(path))


def nn_summary(path: str, duration_sec: float) -> Optional[dict]:
    """The whole recording's NN HRV under the summary's own keys (sdnn,
    rmssd, pnn50, triidx, vlf_power, lf_power, hf_power, lf_hf_ratio,
    total_power) plus sdann, sdnnidx, mean_nn, nns, lfnu, hfnu,
    'hrv_source': 'nn'; band powers in ms^2. None without saved beats."""
    nn = recording_nn(path)
    if nn is None or nn['nn'].size == 0:
        return None
    td = hrv_figures(nn, 0.0, float(duration_sec) + 1.0)
    fd = hrv_frequency(nn, 0.0, float(duration_sec) + 1.0)

    def r(v, nd):
        return None if v is None else round(float(v), nd)
    return {
        'hrv_source': 'nn', 'nns': td['nns'], 'mean_nn': r(td['mean_nn'], 1),
        'sdnn': r(td['sdnn'], 1) or 0.0, 'rmssd': r(td['rmssd'], 1) or 0.0,
        'pnn50': r(td['pnn50'], 2) or 0.0, 'triidx': r(td['triidx'], 2) or 0.0,
        'sdann': r(td['sdann'], 1), 'sdnnidx': r(td['sdnnidx'], 1),
        'fd_valid': bool(fd['valid']), 'fd_analysed_sec': fd['analysed_sec'],
        'vlf_power': r(fd['vlf'], 1) or 0.0, 'lf_power': r(fd['lf'], 1) or 0.0,
        'hf_power': r(fd['hf'], 1) or 0.0, 'total_power': r(fd['tp'], 1) or 0.0,
        'lf_hf_ratio': r(fd['lf_hf'], 3) or 0.0, 'lfnu': r(fd['lfnu'], 1), 'hfnu': r(fd['hfnu'], 1),
    }


def _fmt_ms(v):
    return '-' if v is None else f"{v:.0f}ms"


def _fmt(v, nd=2, unit=''):
    return '-' if v is None else f"{v:.{nd}f}{unit}"


def _fmt_dur(sec: float) -> str:
    """HH:MM:SS -- the HRV-TD / HRV-FD tables' Duration, as the report's HRV
    tables (report_generator._grid_hms_static; 2026-12-28, the user:
    "Duration me bhi seconds jod do"; was HH:MM, rounded to the minute)."""
    s = int(round(max(0.0, sec)))
    return f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}"


# room kept in each column beyond its header / text size hint (px), so no
# text is cut short by a pixel of rounding
_FIT_SPARE_PX = 8


class _FitColumns(QObject):
    """The columns of the HRV-TD / HRV-FD table (and the REPORT TABLE tab's,
    panels.holter_report_table, and the OVERVIEW Templates table's,
    panels.holter_overview, both 2026-12-29): each at least as wide as its
    header and its widest cell (+ _FIT_SPARE_PX), the room left shared
    equally among them; when the table is narrower than that, the columns
    keep those widths and the table scrolls sideways (its horizontal scroll
    bar, _table_style) -- nothing cut short on any screen (2026-12-28, the
    user: "different types ki screen par bhi sahi chlna chaiye"). Equal
    shares (QHeaderView.Stretch, until 2026-12-28) cut "Start at" to
    "2026-12-..." even on a 1920 px screen, and on a 1366 px one the
    headers too. Fits again when the table's viewport changes size (the
    panel resized or shown, a scroll bar come or gone) and when its rows
    are filled (fit(): _rebuild / _rebuild_fd)."""

    def __init__(self, table: QTableWidget):
        super().__init__(table)
        self._table = table
        self._busy = False
        hdr = table.horizontalHeader()
        hdr.setSectionResizeMode(QHeaderView.Fixed)      # set here, not by dragging
        hdr.setStretchLastSection(False)
        table.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        table.setHorizontalScrollMode(QAbstractItemView.ScrollPerPixel)
        table.viewport().installEventFilter(self)

    def eventFilter(self, obj, event):
        if event.type() == QEvent.Resize:
            self.fit()
        return False

    def fit(self):
        t = self._table
        if self._busy:
            return
        self._busy = True
        try:
            need = []
            for c in range(t.columnCount()):
                t.resizeColumnToContents(c)               # max(header, cells) size hint
                need.append(t.columnWidth(c) + _FIT_SPARE_PX)
            if not need:
                return
            share, rest = divmod(max(0, t.viewport().width() - sum(need)), len(need))
            for c, w in enumerate(need):
                t.setColumnWidth(c, w + share + (1 if c < rest else 0))
        finally:
            self._busy = False


# ---------------------------------------------------------------------------
# NN histogram
# ---------------------------------------------------------------------------
class NNHistogramCanvas(QWidget):
    """Filled NN histogram: x 0 - HIST_MAX_SEC (s), y the count, the period
    in its title."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._hist = np.zeros(0)
        self._title = ''
        self.setMinimumHeight(220)

    def set_data(self, hist, title: str):
        self._hist = np.asarray(hist if hist is not None else [], dtype=float)
        self._title = title
        self.update()

    @staticmethod
    def _nice_max(v: float) -> float:
        if v <= 0:
            return 10.0
        mag = 10 ** np.floor(np.log10(v))
        for m in (1, 2, 2.5, 4, 5, 8, 10):
            if v <= m * mag:
                return float(m * mag)
        return float(10 * mag)

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        p.fillRect(self.rect(), QColor(UI_PANEL))
        f = QFont(p.font())
        f.setPointSize(9)
        p.setFont(f)
        fm = p.fontMetrics()
        left, right, top, bottom = 48, 18, 30, 26
        plot = QRectF(left, top, max(10, self.width() - left - right), max(10, self.height() - top - bottom))
        p.setPen(QColor(UI_TEXT))
        if self._title:
            p.drawText(QRectF(0, 4, self.width(), 20), Qt.AlignHCenter | Qt.AlignVCenter, self._title)
        y_max = self._nice_max(float(self._hist.max()) if self._hist.size else 0.0)
        grid = QPen(QColor('#1A2A44'), 1)
        axis = QPen(QColor(UI_MUTED), 1)
        # y ticks (5)
        for i in range(6):
            v = y_max * i / 5.0
            y = plot.bottom() - plot.height() * i / 5.0
            p.setPen(grid if i else axis)
            p.drawLine(int(plot.left()), int(y), int(plot.right()), int(y))
            p.setPen(QColor(UI_MUTED))
            txt = f"{v:.0f}"
            p.drawText(int(plot.left() - 6 - fm.horizontalAdvance(txt)), int(y + fm.ascent() / 2 - 1), txt)
        # x ticks every 0.4 s, minor every 0.1 s
        for k in range(int(HIST_MAX_SEC * 10) + 1):
            x = plot.left() + plot.width() * k / (HIST_MAX_SEC * 10)
            p.setPen(axis)
            p.drawLine(int(x), int(plot.bottom()), int(x), int(plot.bottom() + (5 if k % 4 == 0 else 3)))
            if k % 4 == 0:
                txt = f"{k / 10:.1f}"
                p.setPen(QColor(UI_MUTED))
                p.drawText(int(x - fm.horizontalAdvance(txt) / 2), int(plot.bottom() + 8 + fm.ascent()), txt)
        p.setPen(axis)
        p.drawLine(int(plot.left()), int(plot.top()), int(plot.left()), int(plot.bottom()))
        # the filled histogram
        if self._hist.size and self._hist.max() > 0:
            n = self._hist.size
            path = QPainterPath()
            path.moveTo(plot.left(), plot.bottom())
            for i, c in enumerate(self._hist):
                x0 = plot.left() + plot.width() * i / n
                x1 = plot.left() + plot.width() * (i + 1) / n
                y = plot.bottom() - plot.height() * min(1.0, c / y_max)
                path.lineTo(x0, y)
                path.lineTo(x1, y)
            path.lineTo(plot.right(), plot.bottom())
            path.closeSubpath()
            p.setPen(QPen(QColor('#C9D2DE'), 1))
            p.setBrush(QColor(150, 160, 175, 200))
            p.drawPath(path)
        else:
            p.setPen(QColor(UI_MUTED))
            p.drawText(plot, Qt.AlignCenter, 'No NN intervals in this period')
        p.end()


# ---------------------------------------------------------------------------
# HRV Tendency
# ---------------------------------------------------------------------------
class HRVTendencyCanvas(QWidget):
    """Six stacked trend charts over a common clock axis (24 h from the
    recording's starting hour, longer for a longer recording; 'D2', 'D3' at
    midnight), as the clinical Holter's HRV Tendency."""

    LINE = QColor('#4DA3FF')

    def __init__(self, parent=None):
        super().__init__(parent)
        self._data = None
        self._t0 = 0.0
        self._dur = 0.0
        self.setMinimumHeight(420)

    def set_data(self, data: Optional[dict], rec_start: float, duration: float):
        self._data, self._t0, self._dur = data, float(rec_start or 0.0), float(duration or 0.0)
        self.update()

    def _axis(self):
        """(axis start, axis length) in s from the recording start: from the
        starting clock hour, 24 h or the recording rounded up to the hour."""
        if self._t0 > 0:
            st = datetime.fromtimestamp(self._t0)
            off = -(st.minute * 60 + st.second + st.microsecond / 1e6)
        else:
            off = 0.0
        need = self._dur - off
        length = max(24 * 3600.0, np.ceil(need / 3600.0) * 3600.0)
        return off, length

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        p.fillRect(self.rect(), QColor(UI_PANEL))
        f = QFont(p.font())
        f.setPointSize(9)
        p.setFont(f)
        fm = p.fontMetrics()
        left, right, top, bottom = 96, 16, 30, 26
        p.setPen(QColor(UI_TEXT))
        p.drawText(QRectF(0, 4, self.width(), 20), Qt.AlignHCenter | Qt.AlignVCenter, 'HRV Tendency')
        plot_w = max(10.0, self.width() - left - right)
        row_h = max(30.0, (self.height() - top - bottom) / len(TREND_ROWS))
        a0, length = self._axis()
        hours = int(round(length / 3600.0))
        step_h = 2 if hours <= 24 else (4 if hours <= 48 else 6)
        grid = QPen(QColor('#1A2A44'), 1, Qt.DashLine)
        frame = QPen(QColor(UI_BORDER), 1)

        def x_of(sec):
            return left + (sec - a0) / length * plot_w

        # the hour lines / labels on clock hours that are multiples of the
        # step, so midnight (D2, D3 ...) always has one
        start_hour = datetime.fromtimestamp(self._t0 + a0).hour if self._t0 > 0 else 0
        tick_hours = [h for h in range(0, hours + 1) if (start_hour + h) % step_h == 0]

        for r, (key, name, unit, y_max) in enumerate(TREND_ROWS):
            y0 = top + r * row_h
            rect = QRectF(left, y0, plot_w, row_h)
            vals = None if self._data is None else self._data.get(key)
            if vals is not None and np.isfinite(vals).any():
                top_v = float(np.nanmax(vals))
                while top_v > y_max:
                    y_max *= 2.0
            # grid: half lines and the hours
            p.setPen(grid)
            p.drawLine(int(rect.left()), int(rect.center().y()), int(rect.right()), int(rect.center().y()))
            for h in tick_hours:
                x = x_of(a0 + h * 3600.0)
                p.drawLine(int(x), int(rect.top()), int(x), int(rect.bottom()))
            p.setPen(frame)
            p.drawRect(rect)
            # labels
            p.setPen(QColor(UI_TEXT))
            p.drawText(QRectF(4, y0, 58, row_h), Qt.AlignCenter, f"{name}\n{unit}")
            p.setPen(QColor(UI_MUTED))
            for frac, val in ((0.0, 0.0), (0.5, y_max / 2.0), (1.0, y_max)):
                txt = f"{val:.0f}"
                yy = rect.bottom() - frac * rect.height()
                p.drawText(int(left - 6 - fm.horizontalAdvance(txt)),
                           int(min(rect.bottom() - 2, max(rect.top() + fm.ascent(), yy + fm.ascent() / 2))), txt)
            # the trend
            if vals is not None and self._data is not None:
                ts = self._data['t']
                p.setPen(QPen(self.LINE, 1.6))
                path, open_ = QPainterPath(), False
                for t, v in zip(ts, vals):
                    if not np.isfinite(v):
                        open_ = False
                        continue
                    pt_x = x_of(t)
                    pt_y = rect.bottom() - min(1.0, max(0.0, v / y_max)) * rect.height()
                    if open_:
                        path.lineTo(pt_x, pt_y)
                    else:
                        path.moveTo(pt_x, pt_y)
                        open_ = True
                p.setBrush(Qt.NoBrush)
                p.drawPath(path)
                # a lone point (its neighbours missing) as a dot
                for i, (t, v) in enumerate(zip(ts, vals)):
                    if np.isfinite(v) and not (i > 0 and np.isfinite(vals[i - 1])) \
                            and not (i + 1 < len(vals) and np.isfinite(vals[i + 1])):
                        p.setBrush(self.LINE)
                        p.drawEllipse(QRectF(x_of(t) - 2, rect.bottom() - min(1.0, v / y_max) * rect.height() - 2, 4, 4))
        # clock axis
        y_axis = top + len(TREND_ROWS) * row_h
        p.setPen(QColor(UI_MUTED))
        for h in tick_hours:
            sec = a0 + h * 3600.0
            if self._t0 > 0:
                when = datetime.fromtimestamp(self._t0 + sec)
                day = (when.date() - datetime.fromtimestamp(self._t0).date()).days
                txt = f"D{day + 1}" if when.hour == 0 and day > 0 else when.strftime('%H:%M')
            else:
                txt = f"{int(sec // 3600):02d}:00"
            x = x_of(sec)
            p.drawText(int(x - fm.horizontalAdvance(txt) / 2), int(y_axis + 6 + fm.ascent()), txt)
        if self._data is None:
            p.setPen(QColor(UI_MUTED))
            p.drawText(QRectF(left, top, plot_w, row_h * len(TREND_ROWS)), Qt.AlignCenter,
                       'No beats for this recording')
        p.end()


# ---------------------------------------------------------------------------
# HRV-FD: frequency domain
# ---------------------------------------------------------------------------
def _fmt_hms(sec: float) -> str:
    s = int(round(max(0.0, sec)))
    return f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}"


class PSDCanvas(QWidget):
    """The power spectrum of the selected period (ms^2/Hz over 0 - 0.5 Hz),
    VLF / LF / HF marked; 3D: every 5 min segment's spectrum one behind the
    other (the first at the back), as the clinical Holter's 3D view."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._fd = None
        self._3d = False
        self.setMinimumHeight(240)

    def set_data(self, fd):
        self._fd = fd
        self.update()

    def set_3d(self, on: bool):
        self._3d = bool(on)
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        p.fillRect(self.rect(), QColor(UI_PANEL))
        f = QFont(p.font())
        f.setPointSize(9)
        p.setFont(f)
        fm = p.fontMetrics()
        fd = self._fd
        ok = fd is not None and fd.get('valid')
        segs = list(fd['seg_psd']) if ok else []
        depth = 0
        if self._3d and len(segs) > 1:
            step = max(1, int(np.ceil(len(segs) / 30.0)))     # at most ~30 spectra drawn
            segs = segs[::step]
            depth = len(segs) - 1
        # the whole depth takes at most a fifth of the width / height
        dx = min(6.0, 0.2 * self.width() / depth) if depth else 0.0
        dy = min(5.0, 0.2 * self.height() / depth) if depth else 0.0
        left, right, top, bottom = 52, 18 + depth * dx, 14 + depth * dy, 44
        plot = QRectF(left, top, max(10, self.width() - left - right), max(10, self.height() - top - bottom))
        freqs = fd['freqs'] if ok else np.zeros(0)
        m = freqs <= PSD_MAX_HZ
        y_src = np.max([s[m].max() for s in segs]) if (self._3d and depth) else (fd['psd'][m].max() if ok else 0.0)
        y_max = NNHistogramCanvas._nice_max(float(y_src) * 1.05 if ok else 10.0)
        grid = QPen(QColor('#1A2A44'), 1)
        axis = QPen(QColor(UI_MUTED), 1)
        for i in range(6):
            v = y_max * i / 5.0
            y = plot.bottom() - plot.height() * i / 5.0
            p.setPen(grid if i else axis)
            p.drawLine(int(plot.left()), int(y), int(plot.right()), int(y))
            p.setPen(QColor(UI_MUTED))
            txt = f"{v:g}" if v < 10 else f"{v:.0f}"
            p.drawText(int(plot.left() - 6 - fm.horizontalAdvance(txt)), int(y + fm.ascent() / 2 - 1), txt)
        for k in range(6):
            x = plot.left() + plot.width() * k / 5.0
            p.setPen(axis)
            p.drawLine(int(x), int(plot.bottom()), int(x), int(plot.bottom() + 5))
            txt = f"{k / 10:.1f}"
            p.setPen(QColor(UI_MUTED))
            p.drawText(int(x - fm.horizontalAdvance(txt) / 2), int(plot.bottom() + 8 + fm.ascent()), txt)
        p.drawText(int(plot.right() - fm.horizontalAdvance('Hz')), int(plot.bottom() + 8 + fm.ascent() + fm.height()), 'Hz')
        p.save()
        p.translate(12, plot.center().y())
        p.rotate(-90)
        lbl = 'ms²/Hz'
        p.drawText(int(-fm.horizontalAdvance(lbl) / 2), 0, lbl)
        p.restore()
        p.setPen(axis)
        p.drawLine(int(plot.left()), int(plot.top()), int(plot.left()), int(plot.bottom()))
        # the band edges
        p.setPen(QPen(QColor('#3A5378'), 1, Qt.DashLine))
        for edge in (0.04, 0.15, 0.40):
            x = plot.left() + plot.width() * edge / PSD_MAX_HZ
            p.drawLine(int(x), int(plot.top()), int(x), int(plot.bottom()))
        p.setPen(QColor(UI_MUTED))
        for name, (lo, hi) in (('VLF', (0.0, 0.04)), ('LF', (0.04, 0.15)), ('HF', (0.15, 0.40))):
            xm = plot.left() + plot.width() * (lo + hi) / 2.0 / PSD_MAX_HZ
            p.drawText(int(xm - fm.horizontalAdvance(name) / 2), int(plot.top() + fm.ascent() + 2), name)
        if not ok:
            # nothing in the plot (the table's Status says "Data invalid";
            # the sentence that stood here was not wanted, 2026-12-04)
            p.end()
            return

        def curve(spec, ox, oy):
            path = QPainterPath()
            path.moveTo(plot.left() + ox, plot.bottom() + oy)
            for fq, v in zip(freqs[m], spec[m]):
                path.lineTo(plot.left() + ox + plot.width() * fq / PSD_MAX_HZ,
                            plot.bottom() + oy - plot.height() * min(1.0, v / y_max))
            path.lineTo(plot.left() + ox + plot.width() * float(freqs[m][-1]) / PSD_MAX_HZ, plot.bottom() + oy)
            path.closeSubpath()
            return path

        if self._3d and depth:
            # the first segment at the back (up-right), the last in front
            for i, spec in enumerate(segs):
                off = depth - i
                path = curve(spec, off * dx, -off * dy)
                p.setBrush(QColor(UI_PANEL))
                p.setPen(QPen(QColor(150, 160, 175, 120 + int(135 * i / max(1, depth))), 1))
                p.drawPath(path)
        else:
            p.setPen(QPen(QColor('#C9D2DE'), 1.2))
            p.setBrush(QColor(150, 160, 175, 170))
            p.drawPath(curve(fd['psd'], 0.0, 0.0))
        p.end()


# ---------------------------------------------------------------------------
# Insert dialog
# ---------------------------------------------------------------------------
class _InsertPeriodDialog(QDialog):
    """Start / end of a period to add to the table, inside the recording."""

    def __init__(self, parent, rec_start: float, rec_end: float, start: float, end: float):
        super().__init__(parent)
        self.setWindowTitle('Insert HRV period')
        self.setStyleSheet(f"QDialog{{background:{UI_PANEL};}} QLabel{{color:{UI_TEXT};font-size:12px;}}"
                           f"QDateTimeEdit{{background:{UI_PANEL_ALT};color:{UI_TEXT};border:1px solid {UI_BORDER};"
                           f"border-radius:6px;padding:4px 8px;font-size:12px;}}")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(18, 16, 18, 16)
        lay.setSpacing(10)
        ttl = QLabel('Insert HRV period')
        ttl.setStyleSheet(_card_title_style())
        lay.addWidget(ttl)
        grid = QGridLayout()
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(8)
        lo, hi = QDateTime.fromSecsSinceEpoch(int(rec_start)), QDateTime.fromSecsSinceEpoch(int(np.ceil(rec_end)))
        self._from = QDateTimeEdit(QDateTime.fromSecsSinceEpoch(int(start)))
        self._to = QDateTimeEdit(QDateTime.fromSecsSinceEpoch(int(end)))
        for w in (self._from, self._to):
            w.setDisplayFormat('yyyy-MM-dd HH:mm:ss')
            w.setDateTimeRange(lo, hi)
        grid.addWidget(QLabel('From'), 0, 0)
        grid.addWidget(self._from, 0, 1)
        grid.addWidget(QLabel('To'), 1, 0)
        grid.addWidget(self._to, 1, 1)
        lay.addLayout(grid)
        row = QHBoxLayout()
        row.addStretch(1)
        ok, cancel = QPushButton('Insert'), QPushButton('Cancel')
        for b in (ok, cancel):
            b.setStyleSheet(_style_btn())
            b.setCursor(Qt.PointingHandCursor)
            row.addWidget(b)
        ok.clicked.connect(self.accept)
        cancel.clicked.connect(self.reject)
        lay.addLayout(row)

    def period(self):
        a = float(self._from.dateTime().toSecsSinceEpoch())
        b = float(self._to.dateTime().toSecsSinceEpoch())
        return (a, b) if b > a else (b, a)


# ---------------------------------------------------------------------------
# The panel
# ---------------------------------------------------------------------------
_EVENTS_FILE = 'hrv_events.json'          # in the recording's folder


def load_hrv_conclusion(session_dir: Optional[str]) -> str:
    """The Conclusion the doctor wrote in the HRV tab for the recording in
    `session_dir` (its hrv_events.json); '' when there is none. The report's
    HRV SUMMARY REPORT page prints it."""
    if not session_dir:
        return ''
    try:
        with open(os.path.join(session_dir, _EVENTS_FILE), 'r', encoding='utf-8') as f:
            data = json.load(f)
        return str(data.get('conclusion', '') or '').strip() if isinstance(data, dict) else ''
    except (OSError, ValueError, TypeError):
        return ''


def _dialog_style() -> str:
    """The app theme for this tab's message / input boxes. Without it they
    took the panel's dark background (its unqualified stylesheet) and kept
    black text -- the text could not be read."""
    return (f"QMessageBox, QInputDialog {{ background:{UI_PANEL}; }}"
            f"QLabel {{ color:{UI_TEXT}; font-size:12px; background:transparent; }}"
            f"QLineEdit {{ background:{UI_PANEL_ALT}; color:{UI_TEXT}; border:1px solid {UI_BORDER};"
            f" border-radius:6px; padding:4px 8px; font-size:12px; }}"
            + _style_btn().replace("QPushButton {", "QPushButton { min-width:72px;")
            # the boxes' own buttons (QDialogButtonBox) kept the platform text colour
            + f"QMessageBox QPushButton, QInputDialog QPushButton, QDialogButtonBox QPushButton"
              f" {{ color:{UI_TEXT}; background:{UI_PANEL_ALT}; border:1px solid {UI_BORDER}; }}"
            + f"QDialogButtonBox QPushButton:disabled {{ color:#5F708A; }}")


def _box_button_css() -> str:
    """The app's button for a message box: dark panel button, white text,
    accent border on the default one."""
    return (f"QPushButton {{ background:{UI_PANEL_ALT}; color:#FFFFFF; border:1px solid {UI_BORDER};"
            f" border-radius:6px; padding:6px 16px; min-width:64px; font-size:12px; font-weight:bold; }}"
            f"QPushButton:hover {{ background:#1A2C49; border-color:{UI_ACCENT}; }}"
            f"QPushButton:pressed {{ background:{UI_BORDER}; }}"
            f"QPushButton:default {{ border:1px solid {UI_ACCENT}; }}")


def style_box_buttons(box: QMessageBox) -> None:
    """Give a QMessageBox's buttons the app's style on the buttons
    themselves. The box's own 'QMessageBox QPushButton' rules do not reach
    them when its parent has a stylesheet -- every tab sets one: checked on
    Windows 2026-12-04, the OK came out #0B1220 with black text (EDIT EVENT's
    "Annotation saved", ST TENDENCY's "Confirmed"); without a parent, or
    with the style on the button, it is white on #13213A. Call it after the
    buttons are set."""
    for b in box.buttons():
        b.setStyleSheet(_box_button_css())
        b.setCursor(Qt.PointingHandCursor)


def themed_message_box(parent, icon, title: str, text: str, buttons=QMessageBox.Ok,
                       default_button=QMessageBox.NoButton) -> int:
    """A message box in the app's theme with readable buttons
    (style_box_buttons); returns the button pressed, as QMessageBox.exec_()
    and the static QMessageBox.question / information do. The one the tabs
    use (holter_ui._show_message_box, EDIT EVENT, RECORDINGS, TEMPLATE, ST
    TENDENCY, HRV, AF ANALYSIS, Record Settings, REPLAY, Full Disclosure):
    holter_helpers._show_message_box has the same unreadable button but is
    in the Full Disclosure beats' code fingerprint (holter_widgets imports
    it), so it is not changed."""
    box = QMessageBox(icon, title, text, buttons, parent)
    if default_button != QMessageBox.NoButton:
        box.setDefaultButton(default_button)
    box.setStyleSheet(_dialog_style())
    style_box_buttons(box)
    return box.exec_()


def _message(parent, title: str, text: str, icon=QMessageBox.Information):
    themed_message_box(parent, icon, title, text)


def _ask_text(parent, title: str, label: str):
    """One line of text (a template name): the app's own small dialog --
    QInputDialog's platform button box kept its buttons unreadable."""
    from PyQt5.QtWidgets import QLineEdit
    dlg = QDialog(parent)
    dlg.setWindowTitle(title)
    dlg.setStyleSheet(f"QDialog {{ background:{UI_PANEL}; }}" + _dialog_style())
    lay = QVBoxLayout(dlg)
    lay.setContentsMargins(18, 16, 18, 16)
    lay.setSpacing(10)
    lay.addWidget(QLabel(label))
    edit = QLineEdit()
    edit.setMinimumWidth(280)
    lay.addWidget(edit)
    row = QHBoxLayout()
    row.addStretch(1)
    ok_btn, cancel_btn = QPushButton('Save'), QPushButton('Cancel')
    for b in (ok_btn, cancel_btn):
        b.setCursor(Qt.PointingHandCursor)
        row.addWidget(b)
    ok_btn.setDefault(True)
    ok_btn.clicked.connect(dlg.accept)
    cancel_btn.clicked.connect(dlg.reject)
    lay.addLayout(row)
    dlg._edit = edit
    ok = dlg.exec_() == QDialog.Accepted
    return edit.text(), ok


class HolterHRVPanel(QWidget):
    COLS = ["Type", "Start at", "Duration", "Mean NN", "SDNN", "SDANN", "TRIIDX", "pNN50", "Status"]

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setStyleSheet(f"background:{UI_BG};")
        self._session_dir = None
        self._rec_start = 0.0          # epoch s of the recording's first sample
        self._duration = 0.0
        self._nn = None
        self._rows: List[dict] = []    # {'type', 'start' (s from the recording start), 'end', 'key', 'inserted'}
        self._inserted: List[List[float]] = []
        self._removed: List[str] = []
        self._conclusion = ''
        self._fd_inserted: List[List[float]] = []     # HRV-FD's own inserted / removed rows
        self._fd_removed: List[str] = []
        self._fd_rows: List[dict] = []
        self._loading = False
        self._save_timer = QTimer(self)
        self._save_timer.setSingleShot(True)
        self._save_timer.timeout.connect(self._save_events)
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

    # -- layout ------------------------------------------------------------
    def _build_ui(self):
        # Left: the HRV-TD / HRV-FD choice (as the clinical Holter's side
        # buttons); right: the chosen page. HRV-TD (time domain: HRV Event /
        # HRV Tendency) is the default; HRV-FD (frequency domain) is to come.
        root = QHBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(8)
        root.addWidget(self._build_domain_nav())
        self._domain_pages = QStackedWidget()
        td_page = QWidget()
        self._domain_pages.addWidget(td_page)
        self._domain_pages.addWidget(self._build_fd_page())
        root.addWidget(self._domain_pages, 1)

        layout = QVBoxLayout(td_page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)

        tab_row = QHBoxLayout()
        self._hrv_event_btn = QPushButton("HRV Event")
        self._hrv_event_btn.setStyleSheet(_seg_btn_style(True))
        self._hrv_trend_btn = QPushButton("HRV Tendency")
        self._hrv_trend_btn.setStyleSheet(_seg_btn_style(False))
        view_group = QFrame()
        view_group.setObjectName("hrvViewGroup")
        view_group.setStyleSheet(f"QFrame#hrvViewGroup{{background:{UI_PANEL_ALT};border:1px solid {UI_BORDER};"
                                 f"border-radius:8px;}}")
        vg_l = QHBoxLayout(view_group)
        vg_l.setContentsMargins(3, 3, 3, 3)
        vg_l.setSpacing(2)
        for b in (self._hrv_event_btn, self._hrv_trend_btn):
            b.setCursor(Qt.PointingHandCursor)
            b.setFixedHeight(26)
            vg_l.addWidget(b)
        tab_row.addWidget(view_group)
        tab_row.addStretch(1)
        layout.addLayout(tab_row)

        split = QSplitter(Qt.Horizontal)
        split.setChildrenCollapsible(False)
        split.setHandleWidth(6)

        # left: the periods
        left = QFrame()
        left.setObjectName("hrvTableCard")
        left.setStyleSheet(_card_style("QFrame#hrvTableCard"))
        ll = QVBoxLayout(left)
        ll.setContentsMargins(10, 10, 10, 10)
        ll.setSpacing(8)
        ttl = QLabel("HRV Event")
        ttl.setStyleSheet(_card_title_style())
        ll.addWidget(ttl)
        self._table = QTableWidget(0, len(self.COLS))
        self._table.setHorizontalHeaderLabels(self.COLS)
        # every column as wide as its header and text, the room left shared;
        # on a narrow screen the table scrolls sideways (_FitColumns,
        # 2026-12-28; equal shares cut "Start at" to "2026-12-...")
        self._table_fit = _FitColumns(self._table)
        self._table.horizontalHeader().setDefaultAlignment(Qt.AlignCenter)
        self._table.setAlternatingRowColors(True)
        self._table.setShowGrid(False)
        self._table.setStyleSheet(_table_style())
        self._table.verticalHeader().setVisible(False)
        self._table.verticalHeader().setDefaultSectionSize(28)
        self._table.setEditTriggers(QTableWidget.NoEditTriggers)
        self._table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self._table.setSelectionMode(QAbstractItemView.SingleSelection)
        self._table.itemSelectionChanged.connect(self._on_row_selected)
        ll.addWidget(self._table, 1)
        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)
        self._btn_insert, self._btn_reset, self._btn_remove = QPushButton("Insert"), QPushButton("Reset"), QPushButton("Remove")
        for b in (self._btn_insert, self._btn_reset, self._btn_remove):
            b.setStyleSheet(_style_btn())
            b.setCursor(Qt.PointingHandCursor)
            b.setMinimumWidth(96)
        self._btn_insert.setToolTip("Add a period (from / to) to the table")
        self._btn_reset.setToolTip("Back to the default rows: D, Entire, Hour -- removed rows return")
        self._btn_remove.setToolTip("Remove the selected row")
        btn_row.addWidget(self._btn_insert)
        btn_row.addWidget(self._btn_reset)
        btn_row.addStretch(1)
        btn_row.addWidget(self._btn_remove)
        ll.addLayout(btn_row)
        self._btn_insert.clicked.connect(self._on_insert)
        self._btn_reset.clicked.connect(self._on_reset)
        self._btn_remove.clicked.connect(self._on_remove)
        split.addWidget(left)

        # right: histogram, figures, conclusion
        right = QFrame()
        right.setObjectName("hrvDetailCard")
        right.setStyleSheet(_card_style("QFrame#hrvDetailCard"))
        rl = QVBoxLayout(right)
        rl.setContentsMargins(10, 10, 10, 10)
        rl.setSpacing(8)
        self._hist = NNHistogramCanvas()
        rl.addWidget(self._hist, 1)

        stats = QGridLayout()
        stats.setHorizontalSpacing(18)
        stats.setVerticalSpacing(4)
        self._stat_labels: Dict[str, QLabel] = {}
        layout_defs = [  # (caption, key, row, col) -- three columns as the clinical Holter
            ("NNs", "nns", 0, 0), ("Mean NN", "mean_nn", 1, 0), ("TRIIDX", "triidx", 2, 0),
            ("SDNN", "sdnn", 0, 1), ("SDANN", "sdann", 1, 1), ("SDNNIDX", "sdnnidx", 2, 1),
            ("rMSSD", "rmssd", 0, 2), ("pNN50", "pnn50", 1, 2),
        ]
        for caption, key, r, c in layout_defs:
            cap = QLabel(f"{caption}:")
            cap.setStyleSheet(f"color:{UI_MUTED};font-size:12px;font-weight:bold;background:transparent;border:none;")
            val = QLabel("-")
            val.setStyleSheet(f"color:{UI_TEXT};font-size:12px;font-weight:bold;background:transparent;border:none;")
            stats.addWidget(cap, r, 2 * c)
            stats.addWidget(val, r, 2 * c + 1)
            self._stat_labels[key] = val
        for c in range(6):
            stats.setColumnStretch(c, 1 if c % 2 else 0)
        rl.addLayout(stats)

        concl_row = QHBoxLayout()
        concl_row.setSpacing(8)
        concl_box = QFrame()
        concl_box.setObjectName("hrvConclusion")
        concl_box.setStyleSheet(f"QFrame#hrvConclusion{{background:{UI_PANEL_ALT};border:1px solid {UI_BORDER};"
                                f"border-radius:8px;}}")
        cb_l = QVBoxLayout(concl_box)
        cb_l.setContentsMargins(8, 6, 8, 8)
        cb_l.setSpacing(4)
        cap = QLabel("Conclusion")
        cap.setStyleSheet(f"color:{UI_MUTED};font-size:11px;font-weight:bold;background:transparent;border:none;")
        cb_l.addWidget(cap)
        self._conclusion_edit = QPlainTextEdit()
        self._conclusion_edit.setStyleSheet(f"QPlainTextEdit{{background:{UI_PANEL};color:{UI_TEXT};"
                                            f"border:1px solid {UI_BORDER};border-radius:6px;font-size:12px;padding:4px;}}")
        self._conclusion_edit.setFixedHeight(110)
        self._conclusion_edit.textChanged.connect(self._on_conclusion_changed)
        cb_l.addWidget(self._conclusion_edit)
        concl_row.addWidget(concl_box, 1)
        tbtn = QVBoxLayout()
        tbtn.setSpacing(8)
        tbtn.addStretch(1)
        # Save as conclusion: the Conclusion saved for the report's HRV SUMMARY
        # REPORT page ("Quote templates" taken out, 2026-12-07; "Save as
        # template" until 2026-12-09, the user)
        self._btn_save_tpl = QPushButton("Save as conclusion")
        self._btn_save_tpl.setStyleSheet(_style_btn())
        self._btn_save_tpl.setCursor(Qt.PointingHandCursor)
        self._btn_save_tpl.setToolTip("Save the conclusion -- the report prints it on its HRV Summary page")
        tbtn.addWidget(self._btn_save_tpl)
        self._btn_save_tpl.clicked.connect(self._on_save_template)
        concl_row.addLayout(tbtn)
        rl.addLayout(concl_row)
        split.addWidget(right)
        split.setStretchFactor(0, 52)
        split.setStretchFactor(1, 48)

        # HRV Tendency: the six trends over the recording (HRVTendencyCanvas)
        trend_card = QFrame()
        trend_card.setObjectName("hrvTrendCard")
        trend_card.setStyleSheet(_card_style("QFrame#hrvTrendCard"))
        tl = QVBoxLayout(trend_card)
        tl.setContentsMargins(10, 10, 10, 10)
        self._trend = HRVTendencyCanvas()
        tl.addWidget(self._trend, 1)

        self._views = QStackedWidget()
        self._views.addWidget(split)
        self._views.addWidget(trend_card)
        layout.addWidget(self._views, 1)
        self._hrv_event_btn.clicked.connect(lambda: self._show_view(0))
        self._hrv_trend_btn.clicked.connect(lambda: self._show_view(1))

    # -- HRV-TD / HRV-FD side buttons ---------------------------------------
    @staticmethod
    def _domain_icon(kind: str):
        """Line icons in the style of the main tab bar's (holter_ui._make_icon):
        TD a bar chart, FD a spectrum curve."""
        from PyQt5.QtGui import QIcon, QPixmap
        pix = QPixmap(32, 32)
        pix.fill(Qt.transparent)
        p = QPainter(pix)
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(QPen(QColor('#E6EDF7'), 2, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        p.drawRoundedRect(QRectF(3, 3, 26, 26), 4, 4)
        if kind == 'TD':
            for x, h in ((9, 8), (14, 14), (19, 10), (24, 5)):
                p.drawLine(x, 24, x, 24 - h)
        else:
            path = QPainterPath()
            path.moveTo(7, 22)
            path.cubicTo(10, 22, 11, 9, 14, 9)
            path.cubicTo(17, 9, 17, 18, 20, 18)
            path.cubicTo(22, 18, 23, 14, 25, 14)
            p.drawPath(path)
        p.end()
        return QIcon(pix)

    def _build_domain_nav(self) -> QFrame:
        from PyQt5.QtCore import QSize
        from PyQt5.QtWidgets import QButtonGroup, QToolButton
        nav = QFrame()
        nav.setObjectName("hrvDomainNav")
        nav.setFixedWidth(88)
        nav.setStyleSheet(f"QFrame#hrvDomainNav{{background:{UI_PANEL};border:1px solid {UI_BORDER};border-radius:8px;}}")
        v = QVBoxLayout(nav)
        v.setContentsMargins(6, 6, 6, 6)
        v.setSpacing(6)
        style = (f"QToolButton{{background:{UI_PANEL_ALT};color:#C9D6EA;border:1px solid {UI_BORDER};"
                 f"border-radius:8px;font-size:11px;font-weight:700;padding:8px 4px;}}"
                 f"QToolButton:hover:!checked{{background:#1A2C49;border-color:{UI_ACCENT};color:#FFFFFF;}}"
                 f"QToolButton:checked{{background:{UI_ACCENT};border-color:#6EB4FF;color:#FFFFFF;}}")
        self._domain_group = QButtonGroup(self)
        self._domain_group.setExclusive(True)
        self._domain_btns = []
        for i, (text, kind, tip) in enumerate((("HRV-TD", 'TD', "Time domain: HRV Event, HRV Tendency"),
                                                ("HRV-FD", 'FD', "Frequency domain"))):
            b = QToolButton()
            b.setText(text)
            b.setIcon(self._domain_icon(kind))
            b.setIconSize(QSize(30, 30))
            b.setToolButtonStyle(Qt.ToolButtonTextUnderIcon)
            b.setCheckable(True)
            b.setCursor(Qt.PointingHandCursor)
            b.setToolTip(tip)
            b.setFixedSize(74, 74)
            b.setStyleSheet(style)
            self._domain_group.addButton(b, i)
            self._domain_btns.append(b)
            v.addWidget(b, 0, Qt.AlignHCenter)
        v.addStretch(1)
        self._domain_btns[0].setChecked(True)          # HRV-TD by default
        self._domain_group.idClicked.connect(self._show_domain)
        return nav

    def _build_fd_page(self) -> QWidget:
        """HRV-FD, laid out as the clinical Holter's: left the periods (Type,
        Start at, Duration, Mean NN, VLF, LF, HF, LFnu, HFnu, LF/HF, Status)
        with Insert / Remove / Reset and 3D; right the selected period's
        power spectrum (0 - 0.5 Hz) and its figures."""
        from PyQt5.QtWidgets import QCheckBox
        split = QSplitter(Qt.Horizontal)
        split.setChildrenCollapsible(False)
        split.setHandleWidth(6)

        left = QFrame()
        left.setObjectName("hrvFdTableCard")
        left.setStyleSheet(_card_style("QFrame#hrvFdTableCard"))
        ll = QVBoxLayout(left)
        ll.setContentsMargins(10, 10, 10, 10)
        ll.setSpacing(8)
        ttl = QLabel("HRV-FD")
        ttl.setStyleSheet(_card_title_style())
        ll.addWidget(ttl)
        self._fd_table = QTableWidget(0, len(self.FD_COLS))
        self._fd_table.setHorizontalHeaderLabels(self.FD_COLS)
        # columns fitted as the HRV-TD table's (_FitColumns, 2026-12-28)
        self._fd_table_fit = _FitColumns(self._fd_table)
        self._fd_table.horizontalHeader().setDefaultAlignment(Qt.AlignCenter)
        self._fd_table.setAlternatingRowColors(True)
        self._fd_table.setShowGrid(False)
        self._fd_table.setStyleSheet(_table_style())
        self._fd_table.verticalHeader().setVisible(False)
        self._fd_table.verticalHeader().setDefaultSectionSize(28)
        self._fd_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self._fd_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self._fd_table.setSelectionMode(QAbstractItemView.SingleSelection)
        self._fd_table.itemSelectionChanged.connect(self._on_fd_row_selected)
        ll.addWidget(self._fd_table, 1)
        row = QHBoxLayout()
        row.setSpacing(8)
        self._fd_btn_insert, self._fd_btn_remove, self._fd_btn_reset = (QPushButton("Insert"), QPushButton("Remove"),
                                                                         QPushButton("Reset"))
        for b in (self._fd_btn_insert, self._fd_btn_remove, self._fd_btn_reset):
            b.setStyleSheet(_style_btn())
            b.setCursor(Qt.PointingHandCursor)
            b.setMinimumWidth(96)
            row.addWidget(b)
        self._fd_btn_insert.setToolTip("Add a period (from / to) to the table")
        self._fd_btn_remove.setToolTip("Remove the selected row")
        self._fd_btn_reset.setToolTip("Back to the default rows -- removed rows return")
        row.addStretch(1)
        self._fd_3d = QCheckBox("3D")
        self._fd_3d.setToolTip("The spectrum of every 5 min segment of the period, one behind the other")
        self._fd_3d.setStyleSheet(
            f"QCheckBox{{color:{UI_TEXT};font-size:12px;font-weight:bold;background:transparent;spacing:6px;}}"
            f"QCheckBox::indicator{{width:14px;height:14px;border:1px solid {UI_MUTED};border-radius:3px;"
            f"background:{UI_PANEL_ALT};}}"
            f"QCheckBox::indicator:checked{{background:{UI_ACCENT};border-color:#6EB4FF;}}")
        row.addWidget(self._fd_3d)
        ll.addLayout(row)
        self._fd_btn_insert.clicked.connect(self._on_fd_insert)
        self._fd_btn_remove.clicked.connect(self._on_fd_remove)
        self._fd_btn_reset.clicked.connect(self._on_fd_reset)
        self._fd_3d.toggled.connect(lambda on: self._psd.set_3d(on))
        split.addWidget(left)

        right = QFrame()
        right.setObjectName("hrvFdDetailCard")
        right.setStyleSheet(_card_style("QFrame#hrvFdDetailCard"))
        rl = QVBoxLayout(right)
        rl.setContentsMargins(10, 10, 10, 10)
        rl.setSpacing(8)
        self._psd = PSDCanvas()
        rl.addWidget(self._psd, 1)
        stats = QGridLayout()
        stats.setHorizontalSpacing(18)
        stats.setVerticalSpacing(4)
        self._fd_labels: Dict[str, QLabel] = {}
        for caption, key, r, c in (("Analysis Dur", "dur", 0, 0), ("RRs", "nns", 1, 0), ("Mean NN", "mean_nn", 2, 0),
                                   ("Total Power", "tp", 3, 0),
                                   ("VLF", "vlf", 0, 1), ("LF", "lf", 1, 1), ("HF", "hf", 2, 1),
                                   ("LF/HF", "lf_hf", 0, 2), ("LFnu", "lfnu", 1, 2), ("HFnu", "hfnu", 2, 2)):
            cap = QLabel(f"{caption}:")
            cap.setStyleSheet(f"color:{UI_MUTED};font-size:12px;font-weight:bold;background:transparent;border:none;")
            val = QLabel("-")
            val.setStyleSheet(f"color:{UI_TEXT};font-size:12px;font-weight:bold;background:transparent;border:none;")
            stats.addWidget(cap, r, 2 * c)
            stats.addWidget(val, r, 2 * c + 1)
            self._fd_labels[key] = val
        for c in range(6):
            stats.setColumnStretch(c, 1 if c % 2 else 0)
        rl.addLayout(stats)
        split.addWidget(right)
        split.setStretchFactor(0, 52)
        split.setStretchFactor(1, 48)
        return split

    FD_COLS = ["Type", "Start at", "Duration", "Mean NN", "VLF", "LF", "HF", "LFnu", "HFnu", "LF/HF", "Status"]

    def _fd_default_rows(self) -> List[dict]:
        """As the clinical Holter's HRV-FD: the whole recording."""
        return [{'type': 'Entire', 'start': 0.0, 'end': self._duration, 'key': 'Entire'}] if self._duration > 0 else []

    def _rebuild_fd(self, select_key: Optional[str] = None):
        rows = [r for r in self._fd_default_rows() if r['key'] not in self._fd_removed]
        for a, b in self._fd_inserted:
            key = f"Ins{a:.0f}-{b:.0f}"
            if key not in self._fd_removed:
                rows.append({'type': 'Insert', 'start': a, 'end': b, 'key': key, 'inserted': True})
        self._fd_rows = rows
        self._fd_table.blockSignals(True)
        self._fd_table.setRowCount(len(rows))
        for i, r in enumerate(rows):
            fd = hrv_frequency(self._nn, r['start'], r['end']) if self._nn is not None else None
            r['fd'] = fd
            ok = fd is not None and fd['valid']
            # with its seconds, as the report's HRV tables (2026-12-28, the
            # user: "HRV tab me bhi seconds jod do, TD and FD dono me"; was
            # 'YYYY-MM-DD HH:MM')
            start_txt = (datetime.fromtimestamp(self._rec_start + r['start']).strftime('%Y-%m-%d %H:%M:%S')
                         if self._rec_start > 0 else '-')
            vals = [r['type'], start_txt, _fmt_dur(r['end'] - r['start']),
                    _fmt_ms(fd['mean_nn']) if ok else '--',
                    _fmt(fd['vlf'], 1) if ok else '--', _fmt(fd['lf'], 1) if ok else '--',
                    _fmt(fd['hf'], 1) if ok else '--', _fmt(fd['lfnu'], 1) if ok else '--',
                    _fmt(fd['hfnu'], 1) if ok else '--', _fmt(fd['lf_hf'], 2) if ok else '--',
                    '' if ok else 'Data invalid']
            for j, v in enumerate(vals):
                item = QTableWidgetItem(str(v))
                item.setTextAlignment((Qt.AlignLeft if j == 0 else Qt.AlignCenter) | Qt.AlignVCenter)
                item.setForeground(QColor(UI_TEXT))
                if j == 0:
                    f = item.font()
                    f.setBold(True)
                    item.setFont(f)
                self._fd_table.setItem(i, j, item)
        self._fd_table.blockSignals(False)
        self._fd_table_fit.fit()                         # the new texts' widths
        if rows:
            idx = next((i for i, r in enumerate(rows) if r['key'] == select_key), 0)
            self._fd_table.selectRow(idx)
            self._show_fd_row(idx)
        else:
            self._show_fd_row(None)
        self._fd_btn_insert.setEnabled(self._duration > 0)

    def _on_fd_row_selected(self):
        sel = self._fd_table.selectionModel().selectedRows() if self._fd_table.selectionModel() else []
        self._show_fd_row(sel[0].row() if sel else None)

    def _show_fd_row(self, i: Optional[int]):
        r = self._fd_rows[i] if i is not None and 0 <= i < len(self._fd_rows) else None
        fd = r.get('fd') if r else None
        self._psd.set_data(fd)
        ok = fd is not None and fd['valid']
        texts = {
            'dur': (_fmt_hms(fd['analysed_sec']) if fd else '-'),
            'nns': str(fd['nns']) if ok else '-', 'mean_nn': _fmt_ms(fd['mean_nn']) if ok else '-',
            'tp': f"{fd['tp']:.1f}ms²" if ok else '-',
            'vlf': f"{fd['vlf']:.1f}ms²" if ok else '-', 'lf': f"{fd['lf']:.1f}ms²" if ok else '-',
            'hf': f"{fd['hf']:.1f}ms²" if ok else '-', 'lf_hf': _fmt(fd['lf_hf'], 2) if ok else '-',
            'lfnu': _fmt(fd['lfnu'], 1) if ok else '-', 'hfnu': _fmt(fd['hfnu'], 1) if ok else '-',
        }
        for k, v in texts.items():
            self._fd_labels[k].setText(v)

    def _fd_selected_row(self) -> Optional[dict]:
        sel = self._fd_table.selectionModel().selectedRows() if self._fd_table.selectionModel() else []
        return self._fd_rows[sel[0].row()] if sel and sel[0].row() < len(self._fd_rows) else None

    def _on_fd_insert(self):
        if self._duration <= 0:
            return
        cur = self._fd_selected_row()
        a = self._rec_start + (cur['start'] if cur else 0.0)
        b = self._rec_start + (cur['end'] if cur else min(self._duration, 300.0))
        dlg = _InsertPeriodDialog(self, self._rec_start, self._rec_start + self._duration, a, b)
        if dlg.exec_() != QDialog.Accepted:
            return
        a, b = dlg.period()
        a = max(0.0, a - self._rec_start)
        b = min(self._duration, b - self._rec_start)
        if b - a < 1.0:
            return
        self._fd_inserted.append([a, b])
        self._save_events()
        self._rebuild_fd(select_key=f"Ins{a:.0f}-{b:.0f}")

    def _on_fd_remove(self):
        r = self._fd_selected_row()
        if r is None:
            return
        if r.get('inserted'):
            self._fd_inserted = [p for p in self._fd_inserted if f"Ins{p[0]:.0f}-{p[1]:.0f}" != r['key']]
        else:
            self._fd_removed.append(r['key'])
        self._save_events()
        self._rebuild_fd()

    def _on_fd_reset(self):
        """Back to the default row (Entire); the inserted periods go. No question."""
        self._fd_inserted, self._fd_removed = [], []
        self._save_events()
        self._rebuild_fd()

    def _show_domain(self, i: int):
        """HRV-TD (0) / HRV-FD (1)."""
        self._domain_pages.setCurrentIndex(i)
        self._domain_btns[i].setChecked(True)

    def _show_view(self, i: int):
        """HRV Event (0) / HRV Tendency (1)."""
        self._views.setCurrentIndex(i)
        self._hrv_event_btn.setStyleSheet(_seg_btn_style(i == 0))
        self._hrv_trend_btn.setStyleSheet(_seg_btn_style(i == 1))

    # -- data --------------------------------------------------------------
    def update_hrv(self, metrics_list: list, summary: dict, session_dir: str = None):
        """Rebuild the table for the recording in `session_dir` from the
        detector's beats (metrics_list / summary are no longer read: they
        are 10 s live averages, not beats; the signature stays for callers)."""
        self._session_dir = session_dir
        self._nn = None
        self._rec_start, self._duration = 0.0, 0.0
        if session_dir:
            path = os.path.join(session_dir, 'recording.ecgh')
            try:
                from ..file_format import ECGHFileReader
                rd = ECGHFileReader(path)
                try:
                    self._rec_start = float(rd.start_time or 0.0)
                    self._duration = float(rd.duration_sec)
                finally:
                    rd.close()
            except Exception:
                pass
            try:
                # the same NNs as the summary, report and HISTOGRAM (sinus
                # rhythm only: recording_nn)
                self._nn = recording_nn(path)
            except Exception as e:
                print(f"[HRV] Could not read the beats: {e}")
        self._load_events()
        self._rebuild()
        self._trend.set_data(hrv_tendency(self._nn, self._duration) if self._nn is not None else None,
                             self._rec_start, self._duration)
        self._rebuild_fd()

    def _default_rows(self) -> List[dict]:
        rows = []
        if self._duration <= 0:
            return rows
        # D1, D2 ...: each calendar day the recording covers
        t0 = self._rec_start
        if t0 > 0:
            day = datetime.fromtimestamp(t0).replace(hour=0, minute=0, second=0, microsecond=0)
            k = 1
            while day.timestamp() < t0 + self._duration:
                a = max(0.0, day.timestamp() - t0)
                nxt = datetime.fromtimestamp(day.timestamp() + 36 * 3600).replace(hour=0, minute=0, second=0, microsecond=0)
                b = min(self._duration, nxt.timestamp() - t0)
                rows.append({'type': f"D{k}", 'start': a, 'end': b, 'key': f"D{k}"})
                day, k = nxt, k + 1
        rows.append({'type': 'Entire', 'start': 0.0, 'end': self._duration, 'key': 'Entire'})
        h = 0
        while h * 3600.0 < self._duration:
            rows.append({'type': 'Hour', 'start': h * 3600.0, 'end': min(self._duration, (h + 1) * 3600.0),
                         'key': f"Hour{h}"})
            h += 1
        return rows

    def _rebuild(self, select_key: Optional[str] = None):
        rows = [r for r in self._default_rows() if r['key'] not in self._removed]
        for a, b in self._inserted:
            key = f"Ins{a:.0f}-{b:.0f}"
            if key not in self._removed:
                rows.append({'type': 'Insert', 'start': a, 'end': b, 'key': key, 'inserted': True})
        self._rows = rows
        self._table.blockSignals(True)
        self._table.setRowCount(len(rows))
        for i, r in enumerate(rows):
            fig = hrv_figures(self._nn, r['start'], r['end']) if self._nn is not None else {}
            r['fig'] = fig
            # with its seconds, as the report's HRV TIME DOMAIN table
            # (2026-12-28, the user: "HRV tab me bhi seconds jod do, TD and
            # FD dono me"; was 'YYYY-MM-DD HH:MM')
            start_txt = (datetime.fromtimestamp(self._rec_start + r['start']).strftime('%Y-%m-%d %H:%M:%S')
                         if self._rec_start > 0 else '-')
            vals = [r['type'], start_txt, _fmt_dur(r['end'] - r['start']),
                    _fmt_ms(fig.get('mean_nn')), _fmt_ms(fig.get('sdnn')), _fmt_ms(fig.get('sdann')),
                    _fmt(fig.get('triidx')), _fmt(fig.get('pnn50'), 2, '%'),
                    '' if self._nn is not None else 'No beats']
            for j, v in enumerate(vals):
                item = QTableWidgetItem(str(v))
                item.setTextAlignment((Qt.AlignLeft if j == 0 else Qt.AlignCenter) | Qt.AlignVCenter)
                item.setForeground(QColor(UI_TEXT))
                if j == 0:
                    f = item.font()
                    f.setBold(True)
                    item.setFont(f)
                self._table.setItem(i, j, item)
        self._table.blockSignals(False)
        self._table_fit.fit()                            # the new texts' widths
        if rows:
            idx = next((i for i, r in enumerate(rows) if r['key'] == select_key), 0)
            self._table.selectRow(idx)
            self._show_row(idx)
        else:
            self._show_row(None)
        self._loading = True
        self._conclusion_edit.setPlainText(self._conclusion)
        self._loading = False
        self._btn_insert.setEnabled(self._duration > 0)

    def _on_row_selected(self):
        sel = self._table.selectionModel().selectedRows() if self._table.selectionModel() else []
        self._show_row(sel[0].row() if sel else None)

    def _show_row(self, i: Optional[int]):
        if i is None or not (0 <= i < len(self._rows)):
            self._hist.set_data([], '')
            for v in self._stat_labels.values():
                v.setText('-')
            return
        r = self._rows[i]
        fig = r.get('fig') or {}
        if self._rec_start > 0:
            a = datetime.fromtimestamp(self._rec_start + r['start']).strftime('%Y-%m-%d %H:%M:%S')
            b = datetime.fromtimestamp(self._rec_start + r['end']).strftime('%Y-%m-%d %H:%M:%S')
            title = f"{a} ~ {b}"
        else:
            title = ''
        self._hist.set_data(fig.get('hist'), title)
        texts = {
            'nns': str(fig.get('nns', 0)) if fig else '-',
            'mean_nn': _fmt_ms(fig.get('mean_nn')), 'triidx': _fmt(fig.get('triidx')),
            'sdnn': _fmt_ms(fig.get('sdnn')), 'sdann': _fmt_ms(fig.get('sdann')),
            'sdnnidx': _fmt_ms(fig.get('sdnnidx')), 'rmssd': _fmt_ms(fig.get('rmssd')),
            'pnn50': _fmt(fig.get('pnn50'), 2, '%'),
        }
        for k, v in texts.items():
            self._stat_labels[k].setText(v)

    # -- buttons -----------------------------------------------------------
    def _selected_row(self) -> Optional[dict]:
        sel = self._table.selectionModel().selectedRows() if self._table.selectionModel() else []
        return self._rows[sel[0].row()] if sel and sel[0].row() < len(self._rows) else None

    def _on_insert(self):
        if self._duration <= 0:
            return
        cur = self._selected_row()
        a = self._rec_start + (cur['start'] if cur else 0.0)
        b = self._rec_start + (cur['end'] if cur else min(self._duration, 300.0))
        dlg = _InsertPeriodDialog(self, self._rec_start, self._rec_start + self._duration, a, b)
        if dlg.exec_() != QDialog.Accepted:
            return
        a, b = dlg.period()
        a = max(0.0, a - self._rec_start)
        b = min(self._duration, b - self._rec_start)
        if b - a < 1.0:
            return
        self._inserted.append([a, b])
        self._save_events()
        self._rebuild(select_key=f"Ins{a:.0f}-{b:.0f}")

    def _on_remove(self):
        r = self._selected_row()
        if r is None:
            return
        if r.get('inserted'):
            self._inserted = [p for p in self._inserted if f"Ins{p[0]:.0f}-{p[1]:.0f}" != r['key']]
        else:
            self._removed.append(r['key'])
        self._save_events()
        self._rebuild()

    def _on_reset(self):
        """Back to the recording's own rows (D, Entire, Hour): every removed
        row returns, the inserted periods go. The Conclusion stays. No
        question first (the user's choice, 2026-12-04)."""
        self._inserted, self._removed = [], []
        self._save_events()
        self._rebuild()

    def _on_conclusion_changed(self):
        if self._loading:
            return
        self._conclusion = self._conclusion_edit.toPlainText()
        self._save_timer.start(600)

    # -- Conclusion -> the report ---------------------------------------------
    def _on_save_template(self):
        """Save as conclusion: the Conclusion saved now (hrv_events.json, as
        typing saves it after a moment) -- the report prints it on its HRV
        SUMMARY REPORT page (load_hrv_conclusion)."""
        text = self._conclusion_edit.toPlainText()
        if not text.strip():
            _message(self, "Save as conclusion", "Write the conclusion first.")
            return
        if not self._session_dir:
            _message(self, "Save as conclusion", "Open a recording first.")
            return
        self._save_timer.stop()
        self._conclusion = text
        if self._save_events():
            _message(self, "Save as conclusion",
                     "Conclusion saved. The report prints it on the HRV Summary page.")
        else:
            _message(self, "Save as conclusion", f"Could not save the conclusion ({_EVENTS_FILE}).",
                     QMessageBox.Warning)

    # -- the recording's own HRV edits ----------------------------------------
    def _events_path(self) -> Optional[str]:
        return os.path.join(self._session_dir, _EVENTS_FILE) if self._session_dir else None

    def _load_events(self):
        self._inserted, self._removed, self._conclusion = [], [], ''
        self._fd_inserted, self._fd_removed = [], []
        p = self._events_path()
        if not p or not os.path.exists(p):
            return
        try:
            with open(p, 'r', encoding='utf-8') as f:
                data = json.load(f)
            self._inserted = [[float(a), float(b)] for a, b in data.get('inserted', [])]
            self._removed = [str(k) for k in data.get('removed', [])]
            self._conclusion = str(data.get('conclusion', '') or '')
            self._fd_inserted = [[float(a), float(b)] for a, b in data.get('fd_inserted', [])]
            self._fd_removed = [str(k) for k in data.get('fd_removed', [])]
        except (OSError, ValueError, TypeError):
            pass

    def _save_events(self) -> bool:
        """Write the recording's HRV edits (hrv_events.json; removed when
        there are none). True when they are on disk."""
        p = self._events_path()
        if not p:
            return False
        if not (self._inserted or self._removed or self._conclusion.strip()
                or self._fd_inserted or self._fd_removed):
            if os.path.exists(p):
                try:
                    os.remove(p)
                except OSError:
                    pass
            return True
        try:
            tmp = p + '.tmp'
            with open(tmp, 'w', encoding='utf-8') as f:
                json.dump({'inserted': self._inserted, 'removed': self._removed,
                           'conclusion': self._conclusion,
                           'fd_inserted': self._fd_inserted, 'fd_removed': self._fd_removed},
                          f, indent=1, ensure_ascii=False)
            os.replace(tmp, p)
            return True
        except OSError as e:
            print(f"[HRV] Could not save {_EVENTS_FILE}: {e}")
            return False
