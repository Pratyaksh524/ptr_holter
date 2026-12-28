from __future__ import annotations

import gc
import json
import math
import os
import shutil
import sys
import threading
import time
from datetime import datetime, timedelta
from typing import Dict, List, Optional

import numpy as np

from PyQt5.QtCore import QEvent, QPoint, QPointF, QRect, QRectF, QThread, QTimer, Qt, QObject, pyqtSignal
from PyQt5.QtGui import QBrush, QColor, QFont, QPainter, QPainterPath, QPalette, QPen, QPixmap
from PyQt5.QtWidgets import (
    QApplication, QAbstractItemView, QButtonGroup, QCheckBox, QComboBox, QDialog, QDoubleSpinBox, QFileDialog,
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
    _normalize_beat_class, _normalize_patient_info, _recording_start_time, _resolve_recordings_dir, _sec_to_hms,
    _style_active_btn, _style_btn, _table_style, _template_filter_key,
    _card_style, _card_title_style,
)

from .holter_widgets import ECGStripCanvas, HistogramCanvas, LorenzCanvas, MagnifierOverlay, STCanvas, STTMarkerCanvas, HolterRRTrendCanvas, HRTrendCanvas, TendencyCanvas
from .holter_lorenz import RRTrendCanvas

def _show_message_box(parent, icon, title, text, *args, **kw):
    """This tab's message box: holter_hrv.themed_message_box (readable
    buttons). holter_helpers._show_message_box under this panel's
    stylesheet kept the OK of "Confirmed" black on #0B1220 (2026-12-04)."""
    from .holter_hrv import themed_message_box
    return themed_message_box(parent, icon, title, text, *args, **kw)


def _seg_btn_style(active: bool) -> str:
    """One button of a segmented toggle (its group frame draws the outline)."""
    if active:
        return (f"QPushButton{{background:{UI_ACCENT};color:#FFFFFF;border:none;border-radius:6px;"
                "padding:4px 14px;font-size:12px;font-weight:bold;}")
    return (f"QPushButton{{background:transparent;color:{UI_MUTED};border:none;border-radius:6px;"
            "padding:4px 14px;font-size:12px;font-weight:bold;}"
            f"QPushButton:hover{{color:{UI_TEXT};background:#1A2C49;}}")


def _seg_group(object_name: str, buttons) -> QFrame:
    """A rounded frame holding `buttons` side by side (a segmented toggle)."""
    group = QFrame()
    group.setObjectName(object_name)
    group.setStyleSheet(f"QFrame#{object_name}{{background:{UI_PANEL_ALT};border:1px solid {UI_BORDER};"
                        f"border-radius:8px;}}")
    lay = QHBoxLayout(group)
    lay.setContentsMargins(3, 3, 3, 3)
    lay.setSpacing(2)
    for b in buttons:
        b.setCursor(Qt.PointingHandCursor)
        b.setFixedHeight(26)
        lay.addWidget(b)
    return group


def _caption(text: str) -> QLabel:
    c = QLabel(text)
    c.setStyleSheet(f"color:{UI_MUTED};font-size:9px;font-weight:700;letter-spacing:1px;"
                    f"background:transparent;border:none;")
    return c


def _vline() -> QFrame:
    line = QFrame()
    line.setFixedWidth(1)
    line.setStyleSheet(f"background:{UI_BORDER};border:none;")
    return line


_VIEW_HINTS = {
    "ST": "Left: 12 leads at the replay position  \u00b7  Right: ST of every lead, whole recording (click to open)",
    "T": "Left: 12 leads at the replay position  \u00b7  Right: T wave of every lead, whole recording (click to open)",
    "TEND_CHART": "Click the HR graph or a trend to open that moment  \u00b7  drag I / J / K on the strip",
}


# ---------------------------------------------------------------------------
# ST / T trend of every lead (2026-12-04)
# ---------------------------------------------------------------------------
# What the ST TENDENCY tab draws: the ST level and the T wave of every lead in
# every 10 s frame of the recording, measured by ischemia_detection's own
# frame functions (_read_chunk: the Full Disclosure filter; _chunk_st: PR
# baseline 40-10 ms before the QRS onset, ST at J+40 ms (J+30 above 120 bpm),
# the value most beats of the frame have; _chunk_t_wave) -- the frames the
# ST Elevation / ST Depression / T Inversion / Tall T events of OVERVIEW,
# REPLAY and the report are made of, so a trend and its events agree. A frame
# they can't measure (irregular RR, wide QRS, beats of different shapes, too
# few beats; T also above 120 bpm) is a gap. Before, the tab drew the live
# worker's 5 s chunk value (metrics.jsonl 'st_mv': one "best lead" per chunk,
# R+100 ms minus R-150 ms -- -7.4 .. +6.8 mV on a simulator recording) as
# the same line under all 12 lead names.
# ischemia_detection keeps only the events, not the frames, and it is not
# changed here (it is in the analysis code fingerprint): the frames are
# measured again on the tab's first opening, on a worker thread (~0.1 s a
# frame: 30 min ~20 s, 24 h ~15 min; the trends fill in as it goes) and
# kept next to the recording (_TREND_CACHE_FILE), keyed by the file and
# ischemia_detection's code fingerprint.
_TREND_CACHE_FILE = 'st_trend_cache.json'
_TREND_VERSION = 'st-trend-2'          # this module's frame format (2: ST at full precision)
_trend_memory: Dict[str, dict] = {}


def _trend_key(path: str) -> Optional[str]:
    from .. import ischemia_detection as isch
    try:
        st = os.stat(path)
    except OSError:
        return None
    return (f"{os.path.abspath(path)}|{st.st_size}|{st.st_mtime_ns}|"
            f"{isch._code_fingerprint() or 'nocode'}|{_TREND_VERSION}")


def _ijk_suffix(ijk: Optional[dict], adjust_k: bool) -> str:
    """The cache key part of the doctor's I / J / K ('' for the automatic points)."""
    if not ijk:
        return ''
    return f"|ijk={ijk['I']:g},{ijk['J']:g},{ijk['K']:g},{'hr' if adjust_k else 'fixed'}"


def _read_trend_file(path: str) -> dict:
    try:
        with open(os.path.join(os.path.dirname(os.path.abspath(path)), _TREND_CACHE_FILE), 'r',
                  encoding='utf-8') as f:
            saved = json.load(f)
        return saved if isinstance(saved, dict) else {}
    except (OSError, ValueError):
        return {}


def get_cached_st_trend(path: str, ijk: Optional[dict] = None, adjust_k: bool = True) -> Optional[dict]:
    """measure_st_trend's saved result for the recording at `path` (its
    .ecgh) when the file and ischemia_detection's code are the same -- the
    automatic points', or the doctor's I / J / K (ms from the R peak) when
    `ijk` is given; None otherwise."""
    key = _trend_key(path)
    if key is None:
        return None
    key += _ijk_suffix(ijk, adjust_k)
    if key in _trend_memory:
        return _trend_memory[key]
    if key.split('|')[3] == 'nocode':
        return None
    saved = _read_trend_file(path)
    entry = saved.get('manual') if ijk else saved
    if not isinstance(entry, dict) or entry.get('key') != key or not isinstance(entry.get('result'), dict):
        return None
    _trend_memory[key] = entry['result']
    return entry['result']


def _save_st_trend(path: str, key: str, result: dict, manual: bool = False) -> None:
    """Keep the result in memory and in _TREND_CACHE_FILE: the automatic
    points' at the top ('key' / 'result'), the doctor's last I / J / K under
    'manual' -- saving one keeps the other."""
    _trend_memory[key] = result
    if key.split('|')[3] == 'nocode':
        return
    saved = _read_trend_file(path)
    if manual:
        saved['manual'] = {'key': key, 'result': result}
    else:
        saved.update({'key': key, 'result': result})
    cache_path = os.path.join(os.path.dirname(os.path.abspath(path)), _TREND_CACHE_FILE)
    tmp = f"{cache_path}.{os.getpid()}.{threading.get_ident()}.tmp"
    try:
        with open(tmp, 'w', encoding='utf-8') as f:
            json.dump(saved, f)
        os.replace(tmp, cache_path)
    except OSError:
        try:
            os.remove(tmp)
        except OSError:
            pass


# The doctor's changes on the tab, kept in the recording's folder: I / J / K
# set on the beat template and confirmed ('ijk': {'I', 'J', 'K'} ms from the R
# peak, 'adjust_k'), the ST / T events removed ('removed': [{'label',
# 'start_sec', 'end_sec'}]) and the Conclusion ('conclusion'). OVERVIEW,
# REPLAY and the report show the events with them (apply_st_doctor_changes).
# A doctor change: Reanalysis moves it away with the others
# (recording_analysis._DOCTOR_FILES) and the tab is back to the automatic
# measurement.
ST_DOCTOR_FILE = 'st_tendency.json'
# Until 2026-12-09 "Save as template" kept the Conclusion under a name for
# every recording (st_conclusion_templates.json in the app's data folder) and
# "Quote templates" put one in; as on the HRV tab (the user: "ST me bhi same
# ... save as conclusion"), the button now saves this recording's Conclusion
# and that file is no longer read.


def load_st_doctor(session_dir: str) -> dict:
    try:
        with open(os.path.join(session_dir, ST_DOCTOR_FILE), 'r', encoding='utf-8') as f:
            d = json.load(f)
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def save_st_doctor(session_dir: str, data: dict) -> bool:
    """Write the doctor's changes; nothing left (automatic points, no event
    removed, no Conclusion) removes the file. True when they are on disk."""
    path = os.path.join(session_dir, ST_DOCTOR_FILE)
    data = {k: v for k, v in (data or {}).items()
            if not (k in ('removed', 'conclusion') and not (v.strip() if isinstance(v, str) else v))}
    if 'ijk' not in data:
        data.pop('adjust_k', None)
    try:
        if not data:
            if os.path.exists(path):
                os.remove(path)
            return True
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2)
        return True
    except OSError as e:
        print(f"[ST tendency] Could not save {ST_DOCTOR_FILE}: {e}")
        return False


# -- one frame as the ST measurement sees it ---------------------------------
def _frame_template(isch, data, names, fs, ref_idx, pan_tompkins) -> dict:
    """One 10 s frame through ischemia_detection._chunk_st's own steps (beats
    on the reference lead, aligned; median beat for the QRS onset / J point):
    {'names', 'fs', 'hr', 'rr', 'beats' [beat, lead, sample], 'med' [lead,
    sample], 'r' (the R peak's sample), 'onset', 'j', 'reason'}. 'reason' is
    why _chunk_st would not measure the frame (None: it would); the keys
    after the failing step are missing."""
    out = {'names': list(names), 'fs': float(fs), 'reason': None}
    peaks = [int(p) for p in pan_tompkins(np.asarray(data[ref_idx], dtype=float), fs=fs)]
    if len(peaks) < isch._MIN_BEATS:
        out['reason'] = 'too few beats'
        return out
    rr = np.diff(peaks) / float(fs)
    out['rr'] = float(np.median(rr)) if rr.size else 0.0
    out['hr'] = 60.0 / out['rr'] if out['rr'] else 0.0
    irregular = isch._rr_irregular(peaks)
    built = isch._aligned_beats(data, peaks, ref_idx, fs)
    if built is None:
        out['reason'] = 'too few beats'
        return out
    beats, r_idx, corr = built
    med = np.median(beats, axis=0)
    out.update(beats=beats, med=med, r=int(r_idx))
    if irregular:
        out['reason'] = 'irregular RR (AF / frequent ectopics)'
    elif isch._st_rate_too_fast(out['hr']):
        out['reason'] = f"HR above {isch._ST_MAX_HR:.0f} bpm (ST not measured)"
    elif corr < 0.9:
        out['reason'] = 'beats of different shapes'
    bounds = isch._qrs_bounds(med, r_idx, fs)
    if bounds is None:
        out['reason'] = out['reason'] or 'QRS edges not found'
        return out
    onset, j = bounds
    out.update(onset=int(onset), j=int(j))
    if out['reason'] is None and (j - onset) * 1000.0 / fs >= isch._MAX_QRS_MS:
        out['reason'] = 'QRS >= 120 ms (bundle branch block / ventricular / paced)'
    return out


def auto_points(tpl: dict) -> dict:
    """ischemia_detection's own measuring points on a template (samples):
    baseline window 40-10 ms before the QRS onset, J+20 ms, ST at J+40 ms
    (J+30 ms above 120 bpm). 'i' / 'j' / 'k' are the markers (I = the
    baseline window's centre)."""
    fs, onset, j = tpl['fs'], tpl['onset'], tpl['j']
    base = (onset - int(0.04 * fs), onset - int(0.01 * fs))
    st = j + int((0.03 if tpl.get('hr', 0) > 120.0 else 0.04) * fs)
    return {'base': base, 'early': j + int(0.02 * fs), 'st': st,
            'i': (base[0] + base[1]) // 2, 'j': j, 'k': st}


def manual_points(tpl: dict, ijk: dict, adjust_k: bool) -> dict:
    """The doctor's I / J / K (ms from the R peak) on a template: baseline
    window around I as wide as the automatic one (30 ms; I at the same place
    in it, so I / J / K put on the automatic markers measure the same ST),
    J+20 ms, ST at K. With
    adjust_k, K moves with the frame's heart rate: the K-J distance 0.5 ms
    shorter per bpm above 100, longer per bpm below 60 (at least 10 ms)."""
    fs, r = tpl['fs'], tpl['r']
    k_ms = float(ijk['K'])
    hr = float(tpl.get('hr') or 0.0)
    if adjust_k and hr:
        if hr > 100.0:
            k_ms -= 0.5 * (hr - 100.0)
        elif hr < 60.0:
            k_ms += 0.5 * (60.0 - hr)
        k_ms = max(k_ms, float(ijk['J']) + 10.0)
    i = r + int(round(float(ijk['I']) * fs / 1000.0))
    width = int(0.04 * fs) - int(0.01 * fs)          # auto_points' window, I = its centre
    j = r + int(round(float(ijk['J']) * fs / 1000.0))
    k = r + int(round(k_ms * fs / 1000.0))
    return {'base': (i - width // 2, i - width // 2 + width), 'early': j + int(0.02 * fs), 'st': k,
            'i': i, 'j': j, 'k': k}


def st_at_points(isch, tpl: dict, pts: dict) -> Optional[dict]:
    """{'st', 'st_early' {lead: mm}, 'st_noisy' [leads]} of every limb / chest
    lead of a template at `pts`, measured as _chunk_st does (each beat from
    its own baseline; the value most beats have; IQR > 1 mm = noisy); None
    when a point falls outside the beat."""
    beats = tpl.get('beats')
    if beats is None:
        return None
    n = beats.shape[2]
    half = max(1, int(0.005 * tpl['fs']))
    b0, b1 = pts['base']
    if b0 < 0 or b1 <= b0 or pts['st'] + half >= n or min(pts['st'], pts['early']) - half < 0 \
            or pts['early'] + half >= n:
        return None
    out = {'st': {}, 'st_early': {}, 'st_noisy': []}
    for li, name in enumerate(tpl['names']):
        if li >= beats.shape[1] or (name not in isch.LIMB_LEADS and name not in isch.CHEST_LEADS):
            continue
        x = beats[:, li, :]
        baseline = x[:, b0:b1].mean(axis=1)
        early = (x[:, pts['early'] - half:pts['early'] + half].mean(axis=1) - baseline) * isch._ADC_TO_MM
        level = (x[:, pts['st'] - half:pts['st'] + half].mean(axis=1) - baseline) * isch._ADC_TO_MM
        st_level, st_early = isch._modal_st(level, early, isch._ST_MODE_BIN_MM)
        q1, q3 = np.percentile(level, [25, 75])
        out['st'][name] = float(st_level)
        out['st_early'][name] = float(st_early)
        if q3 - q1 > isch._LEAD_SPREAD_MM:
            out['st_noisy'].append(name)
    return out


def frame_template(path: str, t_sec: float) -> Optional[dict]:
    """The template (_frame_template) of the 10 s frame holding `t_sec` of
    the recording at `path`, plus 't0' / 't1' (the frame) and 't_peak' (the T
    wave's peak on the reference lead, for the T marker); None when the frame
    can't be read."""
    from .. import ischemia_detection as isch
    from ..file_format import ECGHFileReader
    try:
        from ecg.pan_tompkins import pan_tompkins
    except ImportError:  # pragma: no cover
        from ...pan_tompkins import pan_tompkins
    reader = ECGHFileReader(path)
    try:
        fs = float(getattr(reader, 'fs', 500) or 500)
        total = float(getattr(reader, 'duration_sec', 0.0) or 0.0)
        leads = list(getattr(reader, 'lead_names', []) or [])
        if total <= 0 or not leads:
            return None
        window = next(((a, b) for a, b in isch._chunks(total) if a <= t_sec < b), None)
        if window is None:
            window = list(isch._chunks(total))[-1] if t_sec >= total - isch._CHUNK_SEC else None
        if window is None:
            return None
        ref_name = next((n for n in ('II', 'V5', 'I', 'V6') if n in leads), leads[0])
        ref_idx = leads.index(ref_name)
        data = isch._read_chunk(reader, window[0], window[1], total, fs)
        if data is None:
            return None
        tpl = _frame_template(isch, data, leads[:data.shape[0]], fs, ref_idx, pan_tompkins)
    finally:
        reader.close()
    tpl.update(t0=float(window[0]), t1=float(window[1]), ref=ref_name)
    if 'j' in tpl and 'med' in tpl:
        # T marker: the T wave's peak on the reference lead (the T search
        # window of ischemia_detection._chunk_t_wave)
        med = tpl['med'][ref_idx]
        lo = tpl['j'] + int(isch._T_START_AFTER_J_SEC * fs)
        hi = min(tpl['r'] + int(min(0.50, 0.55 * (tpl.get('rr') or 1.0)) * fs), med.size - 1)
        if hi > lo:
            base = float(np.mean(med[max(0, tpl['onset'] - int(0.04 * fs)):max(1, tpl['onset'] - int(0.01 * fs))]))
            tpl['t_peak'] = int(lo + np.argmax(np.abs(med[lo:hi] - base)))
    return tpl


def measure_st_trend(path: str, frames_out: Optional[list] = None, progress=None,
                     cancelled=None, ijk: Optional[dict] = None, adjust_k: bool = True) -> Optional[dict]:
    """ST and T of every lead in every 10 s frame of the recording at `path`
    (see the section note): {'duration_sec', 'start_time', 'leads', 'frames':
    [{'t', 'end' (s), 'hr' (bpm or None), 'st' {lead: mm}, 'st_early' {lead:
    mm at J+20 ms}, 'st_noisy' [leads], 'tw' {lead: T mm}, 't_noisy'
    [leads]}]} -- graph-paper mm, 10 mm per mV; a frame it could not
    measure has no 'st' / 'tw'. ST at ischemia_detection's own points
    (_chunk_st), or at the doctor's I / J / K when `ijk` is given ({'I', 'J',
    'K'} ms from the R peak: manual_points, the same frames skipped); the T
    wave always ischemia_detection's. Every frame is appended to
    `frames_out` as it is measured and progress(done, total) called;
    returns None when cancelled() turns True. Saved (get_cached_st_trend)
    when complete."""
    from .. import ischemia_detection as isch
    from ..file_format import ECGHFileReader
    try:
        from ecg.pan_tompkins import pan_tompkins
    except ImportError:  # pragma: no cover
        from ...pan_tompkins import pan_tompkins
    key = _trend_key(path)
    if key is not None:
        key += _ijk_suffix(ijk, adjust_k)
    reader = ECGHFileReader(path)
    try:
        fs = float(getattr(reader, 'fs', 500) or 500)
        total = float(getattr(reader, 'duration_sec', 0.0) or 0.0)
        leads = list(getattr(reader, 'lead_names', []) or [])
        result = {'duration_sec': total, 'start_time': float(getattr(reader, 'start_time', 0.0) or 0.0),
                  'leads': leads, 'frames': frames_out if frames_out is not None else []}
        if total <= 0 or not leads:
            return result
        # the reference lead ischemia_detection takes
        ref_name = next((n for n in ('II', 'V5', 'I', 'V6') if n in leads), leads[0])
        ref_idx = leads.index(ref_name)
        windows = list(isch._chunks(total))
        for i, (t, t_end) in enumerate(windows):
            if cancelled is not None and cancelled():
                return None
            frame = {'t': float(t), 'end': float(t_end), 'hr': None}
            try:
                data = isch._read_chunk(reader, t, t_end, total, fs)
                if data is not None:
                    names = leads[:data.shape[0]]
                    if ijk:
                        tpl = _frame_template(isch, data, names, fs, ref_idx, pan_tompkins)
                        vals = None
                        if tpl['reason'] is None:
                            vals = st_at_points(isch, tpl, manual_points(tpl, ijk, adjust_k))
                        if vals is not None:
                            frame['hr'] = round(float(tpl['hr']), 1)
                            frame.update(vals)
                        st = None
                    else:
                        st = isch._chunk_st(data, names, fs, pan_tompkins, ref_idx, set())
                    if st is not None:
                        groups, hr = st
                        frame['hr'] = round(float(hr), 1)
                        frame['st'], frame['st_early'], frame['st_noisy'] = {}, {}, []
                        for g in ('limb', 'chest'):
                            for name, early, level, noisy in zip(groups[g]['names'], groups[g]['st_early'],
                                                                 groups[g]['st_level'], groups[g]['noisy']):
                                # full precision: events are rebuilt from these
                                # (st_event_dicts_from_frames) by the same thresholds
                                frame['st'][name] = float(level)
                                frame['st_early'][name] = float(early)
                                if noisy:
                                    frame['st_noisy'].append(name)
                    tw = isch._chunk_t_wave(data, names, fs, pan_tompkins, ref_idx)
                    if tw is not None:
                        t_mv, hr_t = tw
                        frame['tw'] = {name: round(float(mv) * isch._MM_PER_MV, 2)
                                       for g in ('limb', 'chest') for name, mv in t_mv[g].items()}
                        frame['t_noisy'] = list(t_mv.get('noisy', []))
                        if frame['hr'] is None:
                            frame['hr'] = round(float(hr_t), 1)
            except Exception as e:
                print(f"[ST trend] Frame {t:.1f}s: {e}")
            result['frames'].append(frame)
            if progress is not None:
                progress(i + 1, len(windows))
    finally:
        reader.close()
    if key is not None:
        result = dict(result, frames=list(result['frames']))
        _save_st_trend(path, key, result, manual=bool(ijk))
    return result


def st_event_dicts_from_frames(frames) -> list:
    """ST Elevation / ST Depression events of trend frames, by
    ischemia_detection.detect_st_episodes' own rules and in its format
    ('start_sec', 'end_sec', 'label', 'color', 'start_time_str' /
    'end_time_str' (from the recording start), 'st_leads', 'st_mv',
    'st_lead_mm', 'st_lead_max_mm', 'st_all_mm', 'st_dep_kind' / 'st_dep_mm'
    / 'st_dep_max_mm', 'st_max_lead' / 'st_max_sec' (isch._st_max_frame)):
    _chunk_label per frame, frames of one label with
    gaps up to one frame joined, kept from 30 s -- for the doctor's I / J / K,
    whose ST the saved events were not made from."""
    from .. import ischemia_detection as isch
    positives = []
    for f in frames:
        if 'st' not in f:
            continue
        groups = {}
        for g, members in (('limb', isch.LIMB_LEADS), ('chest', isch.CHEST_LEADS)):
            names = [n for n in f['st'] if n in members]
            groups[g] = isch._lead_group(names, [f['st_early'][n] for n in names], [f['st'][n] for n in names],
                                         [n in (f.get('st_noisy') or ()) for n in names])
        label, lead_mm, dep_mm = isch._chunk_label(groups)
        if label is not None:
            positives.append((f['t'], f['end'], label, lead_mm, isch._chunk_all_leads_mm(groups), dep_mm))
    events = []
    for s_sec, e_sec, label, lead_mm, all_mm, dep_mm in positives:
        ev = events[-1] if events else None
        if ev is None or ev['label'] != label or s_sec - ev['end_sec'] > isch._ST_EVENT_GAP_SEC + 1e-6:
            ev = {'start_sec': s_sec, 'end_sec': e_sec, 'label': label,
                  'qual_sec': 0.0, 'lead': {}, 'all': {}, 'dep_frames': [], 'frames': []}
            events.append(ev)
        ev['dep_frames'].append(dep_mm)
        ev['frames'].append((s_sec, e_sec, lead_mm))
        ev['end_sec'] = e_sec
        ev['qual_sec'] += e_sec - s_sec
        for lead, v in lead_mm.items():
            ev['lead'].setdefault(lead, []).append(v)
        for lead, v in all_mm.items():
            ev['all'].setdefault(lead, []).append(v)

    def fmt(t):
        return f"{int(t // 3600):02d}:{int((t % 3600) // 60):02d}:{int(t % 60):02d}"
    out = []
    for ev in events:
        if ev['qual_sec'] < isch._ST_MIN_EVENT_SEC - 1e-6:
            continue
        elevation = ev['label'] == isch.ST_ELEVATION
        leads = sorted(ev['lead'], key=isch._lead_order)
        peak = {lead: (max(v) if elevation else min(v)) for lead, v in ev['lead'].items()}
        worst = max(peak.values()) if elevation else min(peak.values())
        dep_kind = isch._depression_kinds(leads, ev['dep_frames']) if elevation else {}
        dep_leads = sorted(dep_kind, key=isch._lead_order)
        dep_deepest = {lead: min(d[lead] for d in ev['dep_frames'] if lead in d) for lead in dep_leads}
        max_lead, max_sec = isch._st_max_frame(ev['frames'], elevation)
        out.append({
            'start_sec': float(ev['start_sec']), 'end_sec': float(ev['end_sec']),
            'label': ev['label'], 'color': isch.ST_COLORS[ev['label']],
            'start_time_str': fmt(ev['start_sec']), 'end_time_str': fmt(ev['end_sec']),
            'detected_rhythm': ev['label'], 'st_leads': leads,
            'st_mv': round(float(worst) / isch._MM_PER_MV, 3),
            'st_lead_mm': {lead: round(float(np.mean(ev['all'][lead])), 1) for lead in leads},
            'st_lead_max_mm': {lead: round(float(peak[lead]), 1) for lead in leads},
            'st_all_mm': {lead: round(float(np.mean(v)), 1) for lead, v in
                          sorted(ev['all'].items(), key=lambda kv: isch._lead_order(kv[0]))},
            'st_dep_kind': {lead: dep_kind[lead] for lead in dep_leads},
            'st_dep_mm': {lead: round(float(np.mean(ev['all'][lead])), 1) for lead in dep_leads},
            'st_dep_max_mm': {lead: round(float(dep_deepest[lead]), 1) for lead in dep_leads},
            'st_max_lead': max_lead,
            'st_max_sec': round(float(max_sec), 3) if max_sec is not None else None,
        })
    return out


def _event_span(ev: dict):
    """(start, end, colour, leads) of an ST / T event dict, for the trends:
    the leads that qualified and an elevation's depressed ones."""
    leads = set(ev.get('st_leads') or []) | set((ev.get('st_dep_kind') or {}).keys())
    return (float(ev['start_sec']), float(ev['end_sec']), ev.get('color') or '#FFFFFF', leads)


def st_events_from_frames(frames) -> list:
    """[(start, end, colour, leads)] of st_event_dicts_from_frames."""
    return [_event_span(e) for e in st_event_dicts_from_frames(frames)]


def _same_event(ev: dict, removed: dict) -> bool:
    try:
        return (str(ev.get('label')) == str(removed.get('label'))
                and abs(float(ev['start_sec']) - float(removed['start_sec'])) <= 0.5
                and abs(float(ev['end_sec']) - float(removed['end_sec'])) <= 0.5)
    except (KeyError, TypeError, ValueError):
        return False


def apply_st_doctor_changes(session_dir: str, result: Optional[dict]) -> Optional[dict]:
    """ischemia_detection's result ({'st', 't', 'tall_t', ...}) with the
    doctor's ST TENDENCY changes (ST_DOCTOR_FILE): the ST events measured
    at the confirmed I / J / K (st_event_dicts_from_frames of its saved
    trend; the automatic ones while that trend is not measured yet), and the
    ST / T events the doctor removed left out. What OVERVIEW, REPLAY
    (holter_ui._refresh_st_episodes), the report (report_generator.
    _load_ischemia) and this tab show. A copy; None stays None."""
    if result is None or not session_dir:
        return result
    doctor = load_st_doctor(session_dir)
    if not doctor:
        return result
    out = dict(result)
    ijk = doctor.get('ijk') if isinstance(doctor.get('ijk'), dict) else None
    if ijk:
        path = os.path.join(session_dir, 'recording.ecgh')
        trend = get_cached_st_trend(path, ijk, bool(doctor.get('adjust_k', True))) if os.path.exists(path) else None
        if trend is not None:
            out['st'] = st_event_dicts_from_frames(trend.get('frames') or [])
    removed = [r for r in (doctor.get('removed') or []) if isinstance(r, dict)]
    if removed:
        for key in ('st', 't', 'tall_t'):
            out[key] = [e for e in (out.get(key) or []) if not any(_same_event(e, r) for r in removed)]
    return out


# Lines of the trends: the criteria ischemia_detection judges a frame by
# (graph-paper mm). aVR is not judged for ST, aVR / V1 not for T inversion.
def _trend_lines(lead: str, mode: str, tend_threshold_mm: Optional[float] = None):
    from .. import ischemia_detection as isch
    limb = lead in isch.LIMB_LEADS
    if mode == 'T':
        lines = []
        if lead not in (isch._T_NOT_JUDGED['limb'] + isch._T_NOT_JUDGED['chest']):
            lines.append((isch._T_INVERSION_MV * isch._MM_PER_MV, isch.ST_COLORS[isch.T_INVERSION]))
        lines.append((isch._TALL_T_MV['limb' if limb else 'chest'] * isch._MM_PER_MV,
                      isch.ST_COLORS[isch.TALL_T]))
        return lines
    if tend_threshold_mm is not None:      # the Tend chart's own ST threshold
        return [(tend_threshold_mm, isch.ST_COLORS[isch.ST_ELEVATION]),
                (-tend_threshold_mm, isch.ST_COLORS[isch.ST_DEPRESSION])]
    if lead == 'aVR':
        return []
    return [(isch._ELEVATION_MM['limb' if limb else 'chest'], isch.ST_COLORS[isch.ST_ELEVATION]),
            (isch._DEPRESSION_MM, isch.ST_COLORS[isch.ST_DEPRESSION])]


class LeadTrendCanvas(QWidget):
    """One lead's ST (or T) trend over the whole recording: one point per
    measured 10 s frame at its clock time, a gap where a frame could not be
    measured, the judging criteria as dashed lines, the ST / T events shaded
    (stronger on the leads that qualified), the replay position as a cursor
    with the lead's value there (top right). A click gives its time
    (clicked(seconds))."""
    clicked = pyqtSignal(float)
    _M_LEFT, _M_RIGHT, _M_TOP, _M_BOTTOM = 30, 6, 4, 14

    def __init__(self, lead: str, parent=None, height: int = 86):
        super().__init__(parent)
        self._lead = lead
        self._frames = []        # [(start s, end s, value mm, noisy)]
        self._duration = 0.0
        self._start_epoch = 0.0
        self._y = (-4.0, 4.0)
        self._lines = []         # [(mm, colour)]
        self._spans = []         # [(start s, end s, colour, strong)]
        self._cursor = None
        self._label = 'ST'
        self._empty = 'Not measured yet'
        # everything but the cursor, drawn once per data / size (a 24 h
        # recording has ~8640 points a lead; the cursor moves with replay)
        self._static = None
        self.setFixedHeight(height)
        self.setCursor(Qt.PointingHandCursor)
        self.setStyleSheet(f"background:{COL_BLACK};border:none;")

    def set_trend(self, frames, duration, start_epoch, y_range, lines, spans, label, empty_text):
        self._frames = list(frames or [])
        self._duration = float(duration or 0.0)
        self._start_epoch = float(start_epoch or 0.0)
        self._y = y_range
        self._lines = list(lines or [])
        self._spans = list(spans or [])
        self._label = label
        self._empty = empty_text
        self._static = None
        self.update()

    def set_cursor(self, t):
        t = None if t is None else float(t)
        if t != self._cursor:
            self._cursor = t
            self.update()

    def resizeEvent(self, event):
        self._static = None
        super().resizeEvent(event)

    def _plot_rect(self):
        return QRect(self._M_LEFT, self._M_TOP, max(1, self.width() - self._M_LEFT - self._M_RIGHT),
                     max(1, self.height() - self._M_TOP - self._M_BOTTOM))

    def _x(self, r, t):
        span = max(self._duration, 1.0)
        return r.left() + (min(max(t, 0.0), span) / span) * r.width()

    def _yv(self, r, v):
        lo, hi = self._y
        v = min(max(v, lo), hi)
        return r.bottom() - (v - lo) / (hi - lo) * r.height()

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton and self._duration > 0:
            r = self._plot_rect()
            frac = (event.pos().x() - r.left()) / float(max(r.width(), 1))
            self.clicked.emit(min(max(frac, 0.0), 1.0) * self._duration)
        super().mousePressEvent(event)

    def paintEvent(self, event):
        dpr = float(self.devicePixelRatioF() or 1.0)
        if self._static is None or self._static.devicePixelRatio() != dpr:
            # at the screen's own pixel density (sharp at 125 / 150 % scaling)
            self._static = QPixmap(int(self.width() * dpr), int(self.height() * dpr))
            self._static.setDevicePixelRatio(dpr)
            sp = QPainter(self._static)
            self._paint_static(sp)
            sp.end()
        p = QPainter(self)
        p.drawPixmap(0, 0, self._static)
        p.setRenderHint(QPainter.Antialiasing, True)
        r = self._plot_rect()
        # cursor and the value there
        if self._frames and self._cursor is not None and self._duration > 0:
            x = self._x(r, self._cursor)
            p.setPen(QPen(QColor(255, 255, 255, 150), 1))
            p.drawLine(int(x), r.top(), int(x), r.bottom())
            here = next((f for f in self._frames if f[0] <= self._cursor < f[1]), None)
            text = (f"{self._label} {here[2]:+.1f} mm" + (" (noisy)" if here[3] else "")) if here \
                else f"{self._label} --"
            p.setFont(QFont("Segoe UI", 8, QFont.Bold))
            p.setPen(QPen(QColor(UI_TEXT)))
            p.drawText(QRect(r.right() - 150, r.top() + 1, 146, 14), Qt.AlignRight | Qt.AlignVCenter, text)
        p.end()

    def _paint_static(self, p):
        """Background, grid, events, lines, time axis and the trend."""
        p.fillRect(self.rect(), QColor(COL_BLACK))
        p.setRenderHint(QPainter.Antialiasing, True)
        r = self._plot_rect()
        small = QFont("Segoe UI", 7)
        p.setFont(small)
        lo, hi = self._y
        # event spans
        for a, b, colour, strong in self._spans:
            x0, x1 = self._x(r, a), self._x(r, b)
            c = QColor(colour)
            c.setAlpha(70 if strong else 22)
            p.fillRect(QRectF(x0, r.top(), max(1.0, x1 - x0), r.height()), c)
        # mm grid: a faint line every 1 mm (every 2 mm on a wide range), 0 brighter
        step = 1.0 if hi - lo <= 10 else 2.0
        v = np.ceil(lo / step) * step
        while v <= hi + 1e-9:
            y = self._yv(r, v)
            p.setPen(QPen(QColor(255, 255, 255, 70 if abs(v) < 1e-9 else 16), 1))
            p.drawLine(r.left(), int(y), r.right(), int(y))
            if abs(v) < 1e-9 or abs(v - lo) < 1e-9 or abs(v - hi) < 1e-9:
                p.setPen(QPen(QColor("#8FA3BF")))
                p.drawText(QRect(0, int(y) - 6, self._M_LEFT - 4, 12), Qt.AlignRight | Qt.AlignVCenter,
                           f"{v:+.0f}" if v else "0")
            v += step
        # criteria lines (dashed)
        for mm, colour in self._lines:
            if lo <= mm <= hi:
                pen = QPen(QColor(colour), 1, Qt.DashLine)
                p.setPen(pen)
                y = self._yv(r, mm)
                p.drawLine(r.left(), int(y), r.right(), int(y))
        # time ticks: clock time, 4-8 ticks
        if self._duration > 0:
            step_t = next((s for s in (60, 300, 600, 900, 1800, 3600, 7200, 10800, 21600)
                           if self._duration / s <= 8), 43200)
            t = 0.0
            if self._start_epoch:
                # the first round local clock time (09:15, 10:00 ...)
                st = datetime.fromtimestamp(self._start_epoch)
                of_day = st.hour * 3600 + st.minute * 60 + st.second + st.microsecond / 1e6
                t = (step_t - of_day % step_t) % step_t
            while t <= self._duration + 1e-6:
                x = self._x(r, t)
                p.setPen(QPen(QColor(255, 255, 255, 14), 1))
                p.drawLine(int(x), r.top(), int(x), r.bottom())
                p.setPen(QPen(QColor("#8FA3BF")))
                if self._start_epoch:
                    lbl = datetime.fromtimestamp(self._start_epoch + t).strftime('%H:%M')
                else:
                    lbl = f"{int(t // 3600):02d}:{int(t % 3600 // 60):02d}"
                p.drawText(QRect(int(x) - 20, r.bottom() + 1, 40, self._M_BOTTOM - 1), Qt.AlignCenter, lbl)
                t += step_t
        p.setPen(QPen(QColor(UI_BORDER), 1))
        p.drawRect(r)
        if not self._frames:
            p.setPen(QPen(QColor(UI_MUTED)))
            p.setFont(QFont("Segoe UI", 8))
            p.drawText(r, Qt.AlignCenter, self._empty)
            return
        # the trend: a line through consecutive frames, broken at a gap
        prev = None
        line_pen = QPen(QColor(COL_GREEN), 1.6)
        for a, b, v, noisy in self._frames:
            x = (self._x(r, a) + self._x(r, b)) / 2.0
            y = self._yv(r, v)
            if prev is not None and a - prev[2] <= 1e-6:
                p.setPen(line_pen)
                p.drawLine(QPointF(prev[0], prev[1]), QPointF(x, y))
            prev = (x, y, b)
        for a, b, v, noisy in self._frames:
            x = (self._x(r, a) + self._x(r, b)) / 2.0
            y = self._yv(r, v)
            out = v < lo or v > hi
            colour = QColor("#7A8699") if noisy else QColor(COL_WAVE_ORANGE if out else COL_GREEN)
            p.setPen(QPen(colour, 1))
            p.setBrush(QBrush(colour))
            p.drawEllipse(QPointF(x, y), 1.6, 1.6)


class BeatTemplateCanvas(QWidget):
    """The Tend chart's beat template, drawn as a clinical Holter draws it:
    the median beat of every lead in the 10 s frame at the replay position
    (frame_template), the 12 leads one under the other on ONE time axis
    (-200 .. +450 ms from the R peak) at one gain, black and green only. The
    measuring points are thin grey lines through every lead -- I (the
    baseline: the centre of the PR window), J, K (the ST point) -- named in
    small blue boxes at the top; the T wave's peak is a short white tick on
    each lead; each lead's ST at K stands in grey at the right (mm, dimmer
    when the lead is noisy or the frame is not measured). Header: the
    frame's clock time (left; why it is not measured, in grey) and
    "J~K: 40 ms" (right). I / J / K are moved with the mouse on any lead
    (every lead follows, it is one beat): markerMoved(name, samples from
    the R peak) while dragging, markerReleased() at the end.
    Was a 3 x 4 grid of cells with an orange baseline band, cyan / pink /
    dashed-green markers and coloured values on every lead (2026-12-04:
    "not medical grade")."""
    markerMoved = pyqtSignal(str, int)
    markerReleased = pyqtSignal()
    LEADS = ('I', 'II', 'III', 'aVR', 'aVL', 'aVF', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6')
    _SHOW_MS = (-200.0, 450.0)       # the part of the beat drawn: the PR baseline to past the T wave
    _HEAD = 18
    _M_LEFT, _M_RIGHT, _M_BOTTOM = 30, 58, 4
    _LINE = "#8FA3BF"                # the I / J / K lines
    _TICK = "#E6EDF7"                # the T tick
    _ROW_MIN = 26                    # px a lead gets at least

    def __init__(self, parent=None):
        super().__init__(parent)
        self._tpl = None
        self._pts = None
        self._vals = None
        self._clock = ''
        self._reason = ''
        self._drag = None
        self.setMinimumHeight(len(self.LEADS) * self._ROW_MIN + self._HEAD + self._M_BOTTOM)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setMouseTracking(True)
        self.setStyleSheet(f"background:{COL_BLACK};border:none;")

    def set_template(self, tpl, pts, vals, clock='', reason=''):
        self._tpl, self._pts, self._vals = tpl, pts, vals
        self._clock, self._reason = clock, reason
        self.update()

    # -- geometry: one time axis for every lead ------------------------------
    def _plot(self):
        return QRectF(self._M_LEFT, self._HEAD, max(1, self.width() - self._M_LEFT - self._M_RIGHT),
                      max(1, self.height() - self._HEAD - self._M_BOTTOM))

    def _span(self):
        fs, r = self._tpl['fs'], self._tpl['r']
        return r + self._SHOW_MS[0] * fs / 1000.0, r + self._SHOW_MS[1] * fs / 1000.0

    def _x(self, s):
        lo, hi = self._span()
        p = self._plot()
        return p.left() + (s - lo) / (hi - lo) * p.width()

    def _sample(self, x):
        lo, hi = self._span()
        p = self._plot()
        return lo + (x - p.left()) / max(p.width(), 1.0) * (hi - lo)

    def _near_marker(self, x):
        if not self._pts or self._tpl is None or 'r' not in self._tpl:
            return None
        best = None
        for name in ('I', 'J', 'K'):
            d = abs(self._x(self._pts[name.lower()]) - x)
            if d <= 7 and (best is None or d < best[1]):
                best = (name, d)
        return best[0] if best else None

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton and self._plot().contains(QPointF(event.pos())):
            name = self._near_marker(event.pos().x())
            if name:
                self._drag = name
                self.setCursor(Qt.SizeHorCursor)
                return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._drag is None:
            near = self._plot().contains(QPointF(event.pos())) and self._near_marker(event.pos().x())
            self.setCursor(Qt.SizeHorCursor if near else Qt.ArrowCursor)
            return
        s = int(round(self._sample(event.pos().x())))
        self.markerMoved.emit(self._drag, s - int(self._tpl['r']))

    def mouseReleaseEvent(self, event):
        if self._drag is not None:
            self._drag = None
            self.setCursor(Qt.ArrowCursor)
            self.markerReleased.emit()

    def paintEvent(self, event):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(COL_BLACK))
        p.setRenderHint(QPainter.Antialiasing, True)
        plot = self._plot()
        # header: clock time (and why the frame is not measured), J~K
        bold = QFont("Segoe UI", 8, QFont.Bold)
        p.setFont(bold)
        p.setPen(QPen(QColor(UI_TEXT)))
        p.drawText(QRect(4, 0, self.width() - 8, self._HEAD), Qt.AlignLeft | Qt.AlignVCenter, self._clock)
        if self._reason:
            x_after = 4 + p.fontMetrics().horizontalAdvance(self._clock) + 12
            p.setFont(QFont("Segoe UI", 8))
            p.setPen(QPen(QColor(UI_MUTED)))
            p.drawText(QRect(x_after, 0, max(10, self.width() - x_after - 90), self._HEAD),
                       Qt.AlignLeft | Qt.AlignVCenter, self._reason)
        tpl = self._tpl
        if tpl is not None and 'r' in tpl and self._pts:
            jk = (self._pts['k'] - self._pts['j']) * 1000.0 / tpl['fs']
            p.setFont(bold)
            p.setPen(QPen(QColor(UI_TEXT)))
            p.drawText(QRect(self.width() - 90, 0, 86, self._HEAD), Qt.AlignRight | Qt.AlignVCenter,
                       f"J~K: {jk:.0f} ms")
        if tpl is None or tpl.get('med') is None:
            p.setPen(QPen(QColor(UI_MUTED)))
            p.setFont(QFont("Segoe UI", 8))
            p.drawText(plot.toRect(), Qt.AlignCenter, "No beats to show in this 10 s frame")
            p.end()
            return
        med, names, fs = tpl['med'], tpl['names'], tpl['fs']
        lo, hi = self._span()
        s0, s1 = max(0, int(lo)), min(med.shape[1], int(np.ceil(hi)) + 1)
        rows = [n for n in self.LEADS if n in names]
        if s1 - s0 < 2 or not rows:
            p.end()
            return
        row_h = plot.height() / len(rows)
        b0, b1 = (self._pts['base'] if self._pts
                  else (max(0, tpl['r'] - int(0.10 * fs)), max(1, tpl['r'] - int(0.07 * fs))))
        bases, devs = {}, []
        for n in rows:
            x = med[names.index(n)]
            base = float(np.mean(x[b0:b1])) if b1 > b0 >= 0 else float(np.median(x[s0:s1]))
            bases[n] = base
            devs.append(float(np.max(np.abs(x[s0:s1] - base))))
        # one gain for every lead (as on paper): the leads' deflections fill
        # the rows, the one or two largest may run a little into the next row
        ref = float(np.percentile(devs, 80)) if devs else 1.0
        scale = 0.72 * row_h / max(ref, 1.0)
        # the I / J / K lines through every lead, under the traces
        marks = []
        if self._pts:
            for name in ('I', 'J', 'K'):
                xm = self._x(self._pts[name.lower()])
                p.setPen(QPen(QColor(self._LINE), 1))
                p.drawLine(QPointF(xm, plot.top()), QPointF(xm, plot.bottom()))
                marks.append((name, xm))
        noisy = set((self._vals or {}).get('st_noisy') or ())
        p.setClipRect(plot)
        for i, n in enumerate(rows):
            x = med[names.index(n)]
            base = bases[n]
            y0 = plot.top() + (i + 0.55) * row_h
            path = QPainterPath()
            for k, s in enumerate(range(s0, s1)):
                pt = QPointF(self._x(s), y0 - (x[s] - base) * scale)
                path.lineTo(pt) if k else path.moveTo(pt)
            p.setPen(QPen(QColor(COL_GREEN), 1.2))
            p.drawPath(path)
            t_peak = tpl.get('t_peak')
            if t_peak is not None and 0 <= t_peak < x.size:
                xt, yt = self._x(t_peak), y0 - (x[t_peak] - base) * scale
                p.setPen(QPen(QColor(self._TICK), 1))
                p.drawLine(QPointF(xt, yt - 7), QPointF(xt, yt + 7))
        p.setClipping(False)
        p.setFont(QFont("Segoe UI", 8, QFont.Bold))
        for i, n in enumerate(rows):
            y0 = plot.top() + (i + 0.55) * row_h
            p.setPen(QPen(QColor(COL_GREEN)))
            p.drawText(QRectF(2, y0 - 8, self._M_LEFT - 4, 16), Qt.AlignLeft | Qt.AlignVCenter, n)
            v = (self._vals or {}).get('st', {}).get(n)
            if v is not None:
                dim = n in noisy or bool(self._reason)
                p.setFont(QFont("Segoe UI", 8))
                p.setPen(QPen(QColor("#5F708A" if dim else UI_MUTED)))
                p.drawText(QRectF(plot.right() + 4, y0 - 8, self._M_RIGHT - 6, 16),
                           Qt.AlignRight | Qt.AlignVCenter, f"{v:+.1f} mm")
                p.setFont(QFont("Segoe UI", 8, QFont.Bold))
        # the marker names in small blue boxes at the top (a box moves down
        # when two lines are close)
        p.setFont(QFont("Segoe UI", 7, QFont.Bold))
        used = []
        for name, xm in marks:
            y = plot.top() + 2
            while any(abs(xm - ux) < 15 and abs(y - uy) < 14 for ux, uy in used):
                y += 15
            box = QRectF(xm - 6.5, y, 13, 13)
            p.setPen(Qt.NoPen)
            p.setBrush(QBrush(QColor(UI_ACCENT)))
            p.drawRoundedRect(box, 2, 2)
            p.setPen(QPen(QColor("#FFFFFF")))
            p.drawText(box, Qt.AlignCenter, name)
            used.append((xm, y))
        p.end()


class _TrendProgressDialog(QDialog):
    """The popup Start / ReScan show while the ST / T of every lead is
    measured, in the app's dark style (as the report's progress popup): what
    is measured and at which I / J / K, a bar with "14 of 181 frames of 10 s
    (7%)" and the seconds gone; Cancel (or Esc) stops the measurement
    (cancelled). When it is done the bar fills, the line says how many
    frames could be measured, and the button reads OK."""
    cancelled = pyqtSignal()

    def __init__(self, parent, what: str):
        super().__init__(parent, Qt.Dialog | Qt.FramelessWindowHint)
        self.setObjectName("stTrendProgress")
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.setWindowModality(Qt.ApplicationModal)
        self.setFixedSize(520, 196)
        self.setStyleSheet(
            f"QDialog#stTrendProgress{{background:{UI_PANEL};border:1px solid {UI_ACCENT};border-radius:12px;}}"
            f"QDialog#stTrendProgress QLabel{{background:transparent;border:none;}}"
            f"QDialog#stTrendProgress QProgressBar{{background:{UI_BG};border:1px solid {UI_BORDER};"
            f"border-radius:5px;}}"
            f"QDialog#stTrendProgress QProgressBar::chunk{{background:{UI_ACCENT};border-radius:5px;}}"
            + _style_btn())
        lay = QVBoxLayout(self)
        lay.setContentsMargins(28, 22, 28, 20)
        lay.setSpacing(10)
        head = QHBoxLayout()
        dot = QLabel("●")
        dot.setStyleSheet(f"color:{UI_ACCENT};font-size:13px;")
        head.addWidget(dot)
        self._title = QLabel("Measuring ST / T of every lead")
        self._title.setStyleSheet(f"color:{UI_TEXT};font-size:14px;font-weight:bold;letter-spacing:1px;")
        head.addWidget(self._title)
        head.addStretch()
        self._elapsed = QLabel("0 s")
        self._elapsed.setStyleSheet(f"color:{UI_ACCENT};font-size:12px;font-weight:bold;")
        head.addWidget(self._elapsed)
        lay.addLayout(head)
        self._what = QLabel(what)
        self._what.setWordWrap(True)
        self._what.setStyleSheet(f"color:{UI_TEXT};font-size:12px;")
        lay.addWidget(self._what)
        self._bar = QProgressBar()
        self._bar.setRange(0, 0)              # busy until the first frame
        self._bar.setTextVisible(False)
        self._bar.setFixedHeight(10)
        lay.addWidget(self._bar)
        row = QHBoxLayout()
        self._note = QLabel("Starting...")
        self._note.setStyleSheet(f"color:{UI_MUTED};font-size:11px;")
        row.addWidget(self._note, 1)
        self._btn = QPushButton("Cancel")
        self._btn.setFixedHeight(28)
        self._btn.setMinimumWidth(90)
        self._btn.setCursor(Qt.PointingHandCursor)
        self._btn.clicked.connect(self._on_button)
        row.addWidget(self._btn)
        lay.addLayout(row)
        self._done = False
        self._t0 = time.monotonic()
        self._timer = QTimer(self)
        self._timer.timeout.connect(lambda: self._elapsed.setText(f"{int(time.monotonic() - self._t0)} s"))
        self._timer.start(500)
        self.finished.connect(self._timer.stop)

    def set_progress(self, done: int, total: int):
        if total:
            self._bar.setRange(0, total)
            self._bar.setValue(done)
        self._note.setText(f"{done} of {total} frames of 10 s  ({int(100 * done / total) if total else 0}%)")

    def finish(self, frames: int, n_st: int):
        self._done = True
        self._timer.stop()
        self._title.setText("Measuring done")
        self._bar.setRange(0, 1)
        self._bar.setValue(1)
        self._note.setText(f"{frames} frames of 10 s, ST measured in {n_st}  ·  "
                           f"Confirm keeps these I / J / K for the recording")
        self._btn.setText("OK")
        self._btn.setDefault(True)

    def _on_button(self):
        if self._done:
            self.accept()
        else:
            self.cancelled.emit()

    def keyPressEvent(self, event):
        if event.key() == Qt.Key_Escape:
            self._on_button()
            return
        super().keyPressEvent(event)


class _TrendScanSignals(QObject):
    progress = pyqtSignal(int, int, int)     # scan id, frames done, frames in all
    finished = pyqtSignal(int, object)       # scan id, result (None: cancelled / failed)


# 13. HOLTER ST TENDENCY PANEL
class HolterSTPanel(QWidget):
    seek_requested = pyqtSignal(float)    # a click on a trend: open that moment (holter_ui)
    # the doctor removed / brought back events or confirmed I / J / K:
    # OVERVIEW / REPLAY read them again (holter_ui._refresh_st_episodes)
    st_events_changed = pyqtSignal()

    def __init__(self, parent=None, replay_engine=None):
        super().__init__(parent)
        self.setStyleSheet(f"background:{UI_BG};")
        self._metrics = []
        self._current_tendency_mode = "ST"
        self._replay_engine = replay_engine
        # the ST / T trend of every lead (measure_st_trend): the recording,
        # its result (filled while a scan runs), the running scan's id
        self._trend_path = getattr(replay_engine, 'ecgh_path', None)
        self._trend = None
        self._trend_scan_id = 0
        self._trend_scanning = False
        self._trend_pending = False
        self._trend_events = {}               # ischemia_detection's events, {'ST' / 'T': [event dicts]}
        self._removed = []                    # events the doctor removed (ST_DOCTOR_FILE 'removed')
        self._conclusion = ''
        self._conclusion_loading = False
        self._conclusion_timer = QTimer(self)
        self._conclusion_timer.setSingleShot(True)
        self._conclusion_timer.timeout.connect(self._save_doctor)
        self._trend_last_draw = 0.0
        self._trend_signals = _TrendScanSignals()
        self._trend_signals.progress.connect(self._on_trend_progress)
        self._trend_signals.finished.connect(self._on_trend_finished)
        self._current_view_mode = "ST"  # can be "ST", "T", or "TEND_CHART"
        
        # Tend chart variables
        self._tend_current_tendency_mode = "ST"
        self._tend_auto_update = False        # redraw the Tend chart's trends while the scan runs
        self._tend_adjust_k_by_hr = True      # the doctor's K moves with the heart rate (manual_points)
        self._tend_st_threshold_mv = 0.1
        # I / J / K (ms from the R peak): the markers as the doctor set them
        # on the beat template (None: ischemia_detection's automatic points),
        # and the ones the shown trend was measured with (Start); the
        # confirmed ones are kept in ST_DOCTOR_FILE. Were fixed offsets from
        # the strip's middle (-120 / +80 / +120 ms), not from a beat.
        self._ijk = None
        self._trend_ijk = None
        self._trend_ijk_adjust = True
        self._tpl_cache = {}                  # frame start -> frame_template (last few)

        self._build_ui()
        
    def set_replay_engine(self, replay_engine):
        if self._conclusion_timer.isActive():
            # a Conclusion still being typed belongs to the recording open until now
            self._conclusion_timer.stop()
            self._save_doctor()
        self._replay_engine = replay_engine
        path = getattr(replay_engine, 'ecgh_path', None)
        if path != self._trend_path:
            # another recording: drop the old trend, stop its scan
            self._close_progress()
            self._trend_path = path
            self._trend = None
            self._trend_scan_id += 1
            self._trend_scanning = False
            self._trend_pending = False
            self._ijk = self._trend_ijk = None
            self._tpl_cache = {}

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
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(8, 8, 8, 8)
        main_layout.setSpacing(8)

        # Mode row (always visible)
        mode_row = QHBoxLayout()
        mode_row.setSpacing(10)
        self._tend_chart_btn = QPushButton("Tend chart")
        self._tend_chart_btn.setStyleSheet(_seg_btn_style(False))
        self._st_btn = QPushButton("ST")
        self._st_btn.setStyleSheet(_seg_btn_style(True))
        self._st_btn.setFixedWidth(50)
        self._t_btn = QPushButton("T")
        self._t_btn.setStyleSheet(_seg_btn_style(False))
        self._t_btn.setFixedWidth(50)

        self._tend_chart_btn.clicked.connect(lambda: self._set_view_mode("TEND_CHART"))
        self._st_btn.clicked.connect(lambda: self._set_view_mode("ST"))
        self._t_btn.clicked.connect(lambda: self._set_view_mode("T"))

        mode_row.addWidget(_seg_group("stModeGroup", [self._tend_chart_btn, self._st_btn, self._t_btn]))
        # what the current view shows (changes with the toggle)
        self._mode_hint = QLabel(_VIEW_HINTS["ST"])
        self._mode_hint.setStyleSheet(f"color:{UI_MUTED};font-size:11px;background:transparent;border:none;")
        mode_row.addWidget(self._mode_hint)
        mode_row.addStretch()
        main_layout.addLayout(mode_row)

        # Main content stacked widget
        self._main_stack = QStackedWidget()
        
        # --- Normal view (ST/T with left ECG strips) ---
        normal_view_widget = QWidget()
        normal_layout = QHBoxLayout(normal_view_widget)
        normal_layout.setContentsMargins(0, 0, 0, 0)
        normal_layout.setSpacing(8)

        scroll_css = (
            f"QScrollArea{{background:{COL_BLACK};border:1px solid {UI_BORDER};border-radius:6px;}}"
            f"QScrollBar:vertical{{background:{UI_PANEL};width:10px;margin:0;border:none;}}"
            f"QScrollBar::handle:vertical{{background:{UI_BORDER};min-height:24px;border-radius:5px;margin:2px;}}"
            f"QScrollBar::handle:vertical:hover{{background:#3A5378;}}"
            f"QScrollBar::add-line,QScrollBar::sub-line{{width:0;height:0;}}")

        def _lead_block(name, widget, object_name):
            """One lead: "Lead X" on a slim header line (green accent), the
            strip / trend under it, a faint rule below."""
            block = QFrame()
            block.setObjectName(object_name)
            block.setStyleSheet(f"QFrame#{object_name}{{background:transparent;border:none;"
                                f"border-bottom:1px solid {UI_BORDER};}}")
            block_l = QVBoxLayout(block)
            block_l.setContentsMargins(0, 0, 0, 4)
            block_l.setSpacing(2)
            lbl = QLabel(f"Lead {name}")
            lbl.setStyleSheet(f"color:{COL_GREEN};font-size:11px;font-weight:bold;background:transparent;"
                              f"border:none;border-left:2px solid {COL_GREEN};padding:0px 6px;")
            block_l.addWidget(lbl)
            block_l.addWidget(widget)
            return block

        # Left: ECG strip + controls
        left = QWidget()
        left.setObjectName("stLeftCard")
        left.setAttribute(Qt.WA_StyledBackground, True)
        left.setStyleSheet(_card_style("QWidget#stLeftCard"))
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(10, 10, 10, 10)
        left_layout.setSpacing(8)

        ecg_ttl = QLabel("12-Lead ECG")
        ecg_ttl.setStyleSheet(_card_title_style())
        left_layout.addWidget(ecg_ttl)

        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll_area.setStyleSheet(scroll_css)

        scroll_content = QWidget()
        scroll_content.setStyleSheet("background:transparent;")
        scroll_layout = QVBoxLayout(scroll_content)
        scroll_layout.setContentsMargins(6, 6, 6, 6)
        scroll_layout.setSpacing(6)

        self._ch_strips = []
        lead_names = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
        for i in range(12):
            # Disable vertical lines for ST Tendency panel
            strip = ECGStripCanvas(height=80, show_vertical_lines=False)
            strip.lead_name = lead_names[i]
            scroll_layout.addWidget(_lead_block(lead_names[i], strip, "stLeadBlock"))
            self._ch_strips.append(strip)

        scroll_area.setWidget(scroll_content)
        left_layout.addWidget(scroll_area, 1)

        # Mini overview (Lead II rhythm strip) in its own box
        rhythm_box = QFrame()
        rhythm_box.setObjectName("stRhythmBox")
        rhythm_box.setStyleSheet(f"QFrame#stRhythmBox{{background:{UI_PANEL_ALT};border:1px solid {UI_BORDER};"
                                 f"border-radius:6px;}}")
        rhythm_l = QVBoxLayout(rhythm_box)
        rhythm_l.setContentsMargins(8, 6, 8, 8)
        rhythm_l.setSpacing(4)
        rhythm_ttl = QLabel("Rhythm Strip  \u00b7  Lead II")
        rhythm_ttl.setStyleSheet(_card_title_style())
        rhythm_l.addWidget(rhythm_ttl)
        self._mini_strip = ECGStripCanvas(height=60, color="#00AA00")
        rhythm_l.addWidget(self._mini_strip)
        left_layout.addWidget(rhythm_box)

        # Actions: rescan | step | remove | reset
        nav_row = QHBoxLayout()
        nav_row.setSpacing(6)
        # ReScan: measure the trends again; Next Event: the next ST / T event
        # after the replay position; Remove: the event at the replay position;
        # Remove All: every event of the view (ST or T); Reset: every removed
        # event back (no question asked, as HRV's Reset)
        actions = {"ReScan": lambda: self._start_trend_scan(force=True, popup=True), "Next Event": self._next_st_event,
                   "Remove": self._remove_event, "Remove All": self._remove_all_events,
                   "Reset": self._reset_removed}
        for g, names in enumerate([["ReScan"], ["Next Event"], ["Remove All", "Remove"], ["Reset"]]):
            if g:
                nav_row.addSpacing(8)
            for lbl in names:
                btn = QPushButton(lbl)
                btn.setStyleSheet(_style_btn())
                btn.setFixedHeight(30)
                btn.setCursor(Qt.PointingHandCursor)
                if lbl in actions:
                    btn.clicked.connect(actions[lbl])
                nav_row.addWidget(btn, 1)
        left_layout.addLayout(nav_row)
        normal_layout.addWidget(left, 3)

        # Right: ST tendency charts + conclusion
        right = QWidget()
        right.setObjectName("stRightCard")
        right.setAttribute(Qt.WA_StyledBackground, True)
        right.setStyleSheet(_card_style("QWidget#stRightCard"))
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(10, 10, 10, 10)
        right_layout.setSpacing(8)

        st_head = QHBoxLayout()
        self._st_title = QLabel("ST tendency (mm)")
        self._st_title.setStyleSheet(_card_title_style())
        st_head.addWidget(self._st_title)
        # what the trends show / the scan's progress (_update_trend_status)
        self._st_hint = st_hint = QLabel("Full recording, per lead")
        st_hint.setStyleSheet(f"color:{UI_MUTED};font-size:11px;background:transparent;border:none;")
        st_hint.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        st_hint.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        st_hint.setMinimumWidth(0)
        st_head.addWidget(st_hint, 1)
        right_layout.addLayout(st_head)

        # one trend per lead (LeadTrendCanvas), was STCanvas: the same live
        # value under every lead name
        self._st_canvases = []
        st_scroll = QScrollArea()
        st_scroll.setWidgetResizable(True)
        st_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        st_scroll.setStyleSheet(scroll_css)
        st_scroll_content = QWidget()
        st_scroll_content.setStyleSheet("background:transparent;")
        st_scroll_layout = QVBoxLayout(st_scroll_content)
        st_scroll_layout.setContentsMargins(6, 6, 6, 6)
        st_scroll_layout.setSpacing(6)
        lead_names = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
        for name in lead_names:
            canvas = LeadTrendCanvas(name, height=86)
            canvas.clicked.connect(self._on_trend_clicked)
            st_scroll_layout.addWidget(_lead_block(name, canvas, "stTrendBlock"))
            self._st_canvases.append(canvas)
        st_scroll.setWidget(st_scroll_content)
        right_layout.addWidget(st_scroll, 1)

        conclusion_frame = QFrame()
        conclusion_frame.setObjectName("stConclusionCard")
        conclusion_frame.setStyleSheet(f"QFrame#stConclusionCard{{background:{UI_PANEL_ALT};border:1px solid {UI_BORDER};border-radius:6px;}}")
        cf_layout = QVBoxLayout(conclusion_frame)
        cf_layout.setContentsMargins(8, 6, 8, 8)
        cf_layout.setSpacing(6)
        cf_lbl = QLabel("Conclusion")
        cf_lbl.setStyleSheet(_card_title_style())
        cf_layout.addWidget(cf_lbl)
        self._conclusion_edit = QTextEdit()
        self._conclusion_edit.setFixedHeight(64)
        self._conclusion_edit.setPlaceholderText("Write the ST / T findings for the report")
        self._conclusion_edit.setStyleSheet(f"QTextEdit{{background:{UI_BG};color:{UI_TEXT};"
                                             f"border:1px solid {UI_BORDER};border-radius:4px;font-size:11px;padding:4px;}}"
                                             f"QTextEdit:focus{{border:1px solid {UI_ACCENT};}}")
        # kept with the recording as it is typed (ST_DOCTOR_FILE), printed on
        # the report's ST ANALYSIS page
        self._conclusion_edit.textChanged.connect(self._on_conclusion_changed)
        cf_layout.addWidget(self._conclusion_edit)
        # Save as conclusion: the Conclusion saved for the report's ST ANALYSIS
        # page, as the HRV tab's button (2026-12-09, the user; were "Save as
        # template" -- a named template for every recording -- and "Quote
        # templates", the two halves of this row)
        save_row = QHBoxLayout()
        save_row.setSpacing(6)
        save_row.addStretch(1)
        self._btn_save_concl = QPushButton("Save as conclusion")
        self._btn_save_concl.setStyleSheet(_style_btn())
        self._btn_save_concl.setFixedHeight(30)
        self._btn_save_concl.setCursor(Qt.PointingHandCursor)
        self._btn_save_concl.setToolTip("Save the conclusion -- the report prints it on its ST Analysis page")
        self._btn_save_concl.clicked.connect(self._on_save_conclusion)
        save_row.addWidget(self._btn_save_concl, 1)
        cf_layout.addLayout(save_row)
        right_layout.addWidget(conclusion_frame)
        normal_layout.addWidget(right, 2)
        
        # --- Tend chart view widget ---
        tend_widget = QWidget()
        tend_layout = QVBoxLayout(tend_widget)
        tend_layout.setContentsMargins(0,0,0,0)
        tend_layout.setSpacing(4)
        
        # Tend chart toolbar: Update automatically | ST THRESHOLD. Start /
        # Default / Confirm and "Auto adjust K by HR" sit under the beat
        # template, as on a clinical Holter (were up here).
        toolbar_card = QFrame()
        toolbar_card.setObjectName("stTendToolbar")
        toolbar_card.setStyleSheet(f"QFrame#stTendToolbar{{background:{UI_PANEL};border:1px solid {UI_BORDER};"
                                   f"border-radius:8px;}}")
        toolbar = QHBoxLayout(toolbar_card)
        toolbar.setContentsMargins(10, 6, 10, 6)
        toolbar.setSpacing(6)
        toolbar.addWidget(_caption("SCAN"))
        self._tend_auto_update_btn = QPushButton("Update automatically")
        self._tend_auto_update_btn.setCheckable(True)
        self._tend_auto_update_btn.setStyleSheet(_style_btn() + f"QPushButton:checked{{background:#1E3A5F;color:{UI_TEXT};border:1px solid {UI_ACCENT};}}")
        self._tend_auto_update_btn.setFixedHeight(32)
        self._tend_auto_update_btn.setCursor(Qt.PointingHandCursor)
        self._tend_auto_update_btn.setToolTip("Redraw the trends while the measurement runs")
        self._tend_auto_update_btn.clicked.connect(self._tend_on_toggle_auto_update)
        toolbar.addWidget(self._tend_auto_update_btn)
        toolbar.addSpacing(6)
        toolbar.addWidget(_vline())
        toolbar.addSpacing(6)
        threshold_lbl = QLabel("ST Threshold (mV):")
        threshold_lbl.setStyleSheet(f"color:{UI_MUTED};font-weight:bold;background:transparent;border:none;")
        toolbar.addWidget(threshold_lbl)
        self._tend_threshold_spin = QDoubleSpinBox()
        self._tend_threshold_spin.setRange(0.01, 1.0)
        self._tend_threshold_spin.setSingleStep(0.01)
        self._tend_threshold_spin.setValue(self._tend_st_threshold_mv)
        self._tend_threshold_spin.valueChanged.connect(self._tend_on_threshold_changed)
        self._tend_threshold_spin.setFixedHeight(32)
        self._tend_threshold_spin.setStyleSheet(f"QDoubleSpinBox{{background:{UI_PANEL_ALT};color:{UI_TEXT};border:1px solid {UI_BORDER};padding:5px;border-radius:6px;}}"
                                                f"QDoubleSpinBox:hover, QDoubleSpinBox:focus{{border:1px solid {UI_ACCENT};}}")
        toolbar.addWidget(self._tend_threshold_spin)
        toolbar.addStretch()
        tend_layout.setSpacing(8)
        tend_layout.addWidget(toolbar_card)

        # Tend chart main content
        main_content = QHBoxLayout()

        # Left: the HR graph (a fixed band) and the beat template (the rest)
        left_panel = QWidget()
        left_panel_layout = QVBoxLayout(left_panel)
        left_panel_layout.setContentsMargins(0, 0, 0, 0)
        left_panel_layout.setSpacing(8)

        # HR graph
        hr_frame = QFrame()
        hr_frame.setObjectName("stHrCard")
        hr_frame.setStyleSheet(_card_style("QFrame#stHrCard"))
        hr_frame.setFixedHeight(190)
        hr_layout = QVBoxLayout(hr_frame)
        hr_layout.setContentsMargins(10, 10, 10, 10)
        hr_layout.setSpacing(6)
        self._tend_hr_title = QLabel("Entire HR Graph")
        self._tend_hr_title.setStyleSheet(_card_title_style())
        self._tend_hr_title.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
        hr_layout.addWidget(self._tend_hr_title)
        # the heart rate of the complete recording in 1 min chunks on a 48 h
        # axis (holter_lorenz.RRTrendCanvas, as LORENZ / OVERVIEW / REPLAY);
        # was HRTrendCanvas: each live chunk's mean HR as a dot (until 2026-12-09)
        self._tend_hr_canvas = RRTrendCanvas(title="Heart Rate (bpm)")
        self._tend_hr_canvas.set_mode("HR")
        self._tend_hr_canvas.clicked.connect(self._tend_on_hr_canvas_clicked)
        hr_layout.addWidget(self._tend_hr_canvas, 1)
        left_panel_layout.addWidget(hr_frame, 0)

        # the beat template with I / J / K (BeatTemplateCanvas); under it the
        # HR rule for K, Start / Default / Confirm and the status line
        ecg_frame = QFrame()
        ecg_frame.setObjectName("stEcgCard")
        ecg_frame.setStyleSheet(_card_style("QFrame#stEcgCard"))
        ecg_layout = QVBoxLayout(ecg_frame)
        ecg_layout.setContentsMargins(10, 10, 10, 10)
        ecg_layout.setSpacing(6)
        self._tend_ecg_title = QLabel("Beat template of the 10 s frame (drag I / J / K)")
        self._tend_ecg_title.setStyleSheet(_card_title_style())
        self._tend_ecg_title.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
        ecg_layout.addWidget(self._tend_ecg_title)
        marker_legend = QLabel("I: baseline (PR)  ·  J: J point  ·  K: ST point  ·  T: T wave peak  ·  "
                               "right: each lead's ST at K (mm)")
        marker_legend.setWordWrap(True)
        marker_legend.setStyleSheet(f"color:{UI_MUTED};font-size:10px;background:transparent;border:none;")
        ecg_layout.addWidget(marker_legend)
        # which I / J / K are in use (_update_ijk_label)
        self._tend_ijk_label = QLabel("")
        self._tend_ijk_label.setWordWrap(True)
        self._tend_ijk_label.setStyleSheet(f"color:{UI_TEXT};font-size:10px;font-weight:bold;"
                                           f"background:transparent;border:none;")
        ecg_layout.addWidget(self._tend_ijk_label)
        self._tend_ecg_strip = BeatTemplateCanvas()
        self._tend_ecg_strip.markerMoved.connect(self._tend_on_marker_moved)
        ecg_layout.addWidget(self._tend_ecg_strip, 1)
        # (the name stayed from the toolbar button it was)
        self._tend_adjust_k_btn = QCheckBox("Auto adjust K by HR")
        self._tend_adjust_k_btn.setChecked(True)
        self._tend_adjust_k_btn.setCursor(Qt.PointingHandCursor)
        self._tend_adjust_k_btn.setToolTip("Your K moves with each frame's heart rate: 0.5 ms closer to J "
                                           "per bpm above 100, farther per bpm below 60")
        self._tend_adjust_k_btn.setStyleSheet(
            f"QCheckBox{{color:{UI_TEXT};font-size:11px;background:transparent;border:none;spacing:6px;}}"
            f"QCheckBox::indicator{{width:13px;height:13px;border:1px solid {UI_BORDER};border-radius:3px;"
            f"background:{UI_PANEL_ALT};}}"
            f"QCheckBox::indicator:checked{{background:{UI_ACCENT};border:1px solid {UI_ACCENT};}}")
        self._tend_adjust_k_btn.clicked.connect(self._tend_on_toggle_adjust_k)
        ecg_layout.addWidget(self._tend_adjust_k_btn)
        btn_row = QHBoxLayout()
        btn_row.setSpacing(6)
        self._tend_start_btn = QPushButton("Start")
        self._tend_start_btn.setToolTip("Measure the ST of every lead over the whole recording at these I / J / K")
        self._tend_start_btn.clicked.connect(self._tend_on_start_scan)
        self._tend_default_btn = QPushButton("Default")
        self._tend_default_btn.setToolTip("I / J / K back to the automatic points")
        self._tend_default_btn.clicked.connect(self._tend_on_reset_defaults)
        self._tend_confirm_btn = QPushButton("Confirm")
        self._tend_confirm_btn.setToolTip("Keep the I / J / K the trends were measured with for this recording")
        self._tend_confirm_btn.clicked.connect(self._tend_on_confirm_scan)
        for b in (self._tend_start_btn, self._tend_default_btn, self._tend_confirm_btn):
            b.setStyleSheet(_style_btn())
            b.setFixedHeight(30)
            b.setCursor(Qt.PointingHandCursor)
            btn_row.addWidget(b, 1)
        ecg_layout.addLayout(btn_row)
        self._tend_status = QLabel("Ready")
        self._tend_status.setStyleSheet(f"color:{UI_MUTED};font-size:10px;background:transparent;border:none;")
        ecg_layout.addWidget(self._tend_status)
        left_panel_layout.addWidget(ecg_frame, 1)

        main_content.addWidget(left_panel, 1)
        
        # Right: Tendency charts
        right_panel = QFrame()
        right_panel.setObjectName("stTrendCard")
        right_panel.setStyleSheet(_card_style("QFrame#stTrendCard"))
        right_panel_layout = QVBoxLayout(right_panel)
        right_panel_layout.setContentsMargins(10, 10, 10, 10)
        right_panel_layout.setSpacing(8)

        mode_row_tend = QHBoxLayout()
        self._tend_tendency_title = QLabel("ST Trends")
        self._tend_tendency_title.setStyleSheet(_card_title_style())
        mode_row_tend.addWidget(self._tend_tendency_title)
        mode_row_tend.addStretch()
        self._tend_st_mode_btn = QPushButton("ST")
        self._tend_st_mode_btn.setStyleSheet(_seg_btn_style(True))
        self._tend_t_mode_btn = QPushButton("T")
        self._tend_t_mode_btn.setStyleSheet(_seg_btn_style(False))
        for btn in [self._tend_st_mode_btn, self._tend_t_mode_btn]:
            btn.setFixedWidth(50)
        mode_row_tend.addWidget(_seg_group("stTendModeGroup", [self._tend_st_mode_btn, self._tend_t_mode_btn]))
        right_panel_layout.addLayout(mode_row_tend)

        self._tend_tendency_scroll = QScrollArea()
        self._tend_tendency_scroll.setWidgetResizable(True)
        self._tend_tendency_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self._tend_tendency_scroll.setStyleSheet(scroll_css)
        
        self._tend_tendency_content = QWidget()
        self._tend_tendency_layout = QVBoxLayout(self._tend_tendency_content)
        self._tend_tendency_content.setStyleSheet("background:transparent;")
        self._tend_tendency_layout.setContentsMargins(4,4,4,4)
        self._tend_tendency_layout.setSpacing(4)
        
        lead_names_tend = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
        self._tend_tendency_canvases = []
        for name in lead_names_tend:
            # the lead's own trend (LeadTrendCanvas) with the ST Threshold as
            # its lines; was TendencyCanvas: the RR chart's 0-3000 scale (every
            # ST value a flat line at 0), no threshold drawn, the same values
            # for every lead
            canvas = LeadTrendCanvas(name, height=86)
            canvas.clicked.connect(self._on_trend_clicked)
            self._tend_tendency_layout.addWidget(_lead_block(name, canvas, "stTendLeadBlock"))
            self._tend_tendency_canvases.append(canvas)
        
        self._tend_tendency_scroll.setWidget(self._tend_tendency_content)
        right_panel_layout.addWidget(self._tend_tendency_scroll, 1)
        
        main_content.addWidget(right_panel, 2)
        tend_layout.addLayout(main_content, 1)
        
        # Connect tend chart mode buttons
        self._tend_st_mode_btn.clicked.connect(lambda: self._tend_set_mode("ST"))
        self._tend_t_mode_btn.clicked.connect(lambda: self._tend_set_mode("T"))
        
        # Add widgets to main stack
        self._main_stack.addWidget(normal_view_widget)
        self._main_stack.addWidget(tend_widget)
        self._main_stack.setCurrentIndex(0)
        
        main_layout.addWidget(self._main_stack, 1)

    def _set_view_mode(self, mode):
        self._current_view_mode = mode
        
        # Update button styles
        self._tend_chart_btn.setStyleSheet(_seg_btn_style(False))
        self._st_btn.setStyleSheet(_seg_btn_style(False))
        self._t_btn.setStyleSheet(_seg_btn_style(False))
        self._mode_hint.setText(_VIEW_HINTS.get(mode, ""))

        if mode == "TEND_CHART":
            self._tend_chart_btn.setStyleSheet(_seg_btn_style(True))
            self._main_stack.setCurrentIndex(1)
            self._tend_update_hr_graph()
            self._tend_update_tendency_graphs()
            if self._replay_engine:
                self._tend_update_ecg_strip()
        elif mode == "ST":
            self._st_btn.setStyleSheet(_seg_btn_style(True))
            self._main_stack.setCurrentIndex(0)
            self._set_tendency_mode("ST")
        elif mode == "T":
            self._t_btn.setStyleSheet(_seg_btn_style(True))
            self._main_stack.setCurrentIndex(0)
            self._set_tendency_mode("T")

    def _set_tendency_mode(self, mode: str):
        self._current_tendency_mode = mode
        # graph-paper mm (10 mm per mV), as the ST / T events of the report
        if mode == "ST":
            self._st_title.setText("ST tendency (mm)")
        else:
            self._st_title.setText("T tendency (mm)")
        self._update_trend_status()
        self._refresh_plot()

    def set_replay_frame(self, data):
        if self._current_view_mode in ["ST", "T"]:
            if data is None or data.shape[0] < 1: return
            N = data.shape[1]
            fs = 500.0
            n_samples = min(N, int(10 * fs))
            x = np.linspace(0, n_samples/fs, n_samples) if n_samples > 0 else []
            if n_samples > 0:
                lead2_idx = 1 if data.shape[0] > 1 else 0
                self._mini_strip.set_data(x, data[lead2_idx, :n_samples].copy())
                for i, ts in enumerate(self._ch_strips):
                    if i < data.shape[0]:
                        ts.set_data(x, data[i, :n_samples].copy())
        elif self._current_view_mode == "TEND_CHART":
            self._tend_update_ecg_strip()

    def update_from_metrics(self, metrics_list):
        """A recording opened (holter_ui): the live chunks (the HR graph's
        R-Rs while the recording's beats are not saved), the HR graph and the
        ST / T trend of every lead (_load_trend)."""
        self._metrics = metrics_list
        self._load_trend()
        self._refresh_plot()
        if self._current_view_mode == "TEND_CHART":
            self._tend_update_hr_graph()
            self._tend_update_tendency_graphs()

    def _refresh_plot(self):
        """The ST (or T) trend of every lead on the right."""
        self._draw_trends(self._st_canvases, self._current_tendency_mode, None)

    # -- ST / T trend of every lead -----------------------------------------
    def _load_trend(self):
        """A recording (re)opened: its ST / T events (ischemia_detection's
        saved result), the I / J / K the doctor confirmed (ST_DOCTOR_FILE;
        none: automatic -- so after Reanalysis, which takes the file away,
        the automatic ones), and the trend measured with them: saved, or a
        scan, started now when the tab is on screen, at its first showing
        otherwise (showEvent)."""
        path = self._trend_path
        self._trend_events = self._load_trend_events(path)
        if not path or not os.path.exists(path):
            self._trend = None
            self._removed, self._conclusion = [], ''
            self._update_trend_status()
            return
        doctor = load_st_doctor(os.path.dirname(os.path.abspath(path)))
        self._removed = [r for r in (doctor.get('removed') or []) if isinstance(r, dict)]
        self._conclusion = str(doctor.get('conclusion') or '')
        self._conclusion_loading = True
        self._conclusion_edit.setPlainText(self._conclusion)
        self._conclusion_loading = False
        ijk = None
        if isinstance(doctor.get('ijk'), dict):
            try:
                ijk = self._clamp_ijk(doctor['ijk'])
            except (KeyError, TypeError, ValueError):
                ijk = None
        adjust = bool(doctor.get('adjust_k', True)) if ijk else True
        same = (self._trend_ijk, self._trend_ijk_adjust if self._trend_ijk else True) == (ijk, adjust)
        self._ijk = dict(ijk) if ijk else None
        self._tend_adjust_k_by_hr = adjust
        self._tend_adjust_k_btn.setChecked(adjust)
        self._tpl_cache = {}
        if not (same and (self._trend_scanning or (self._trend and self._trend.get('complete')))):
            self._trend_scan_id += 1                  # a scan with other points is not wanted
            self._trend_scanning = False
            self._trend = None
            self._trend_ijk, self._trend_ijk_adjust = ijk, adjust
            cached = get_cached_st_trend(path, self._trend_ijk, self._trend_ijk_adjust)
            if cached is not None:
                self._trend = dict(cached, complete=True)
                self._trend_pending = False
            elif self.isVisible():
                self._start_trend_scan()
            else:
                self._trend_pending = True
        self._update_trend_status()

    @staticmethod
    def _load_trend_events(path):
        """{'ST': [event dicts], 'T': [...]}: ischemia_detection's ST Elevation
        / ST Depression and T Inversion / Tall T events of the recording (its
        automatic measurement; the doctor's changes go on in _tab_events);
        empty when not analysed."""
        out = {'ST': [], 'T': []}
        if not path:
            return out
        try:
            from ..ischemia_detection import get_cached_ischemia
            res = get_cached_ischemia(path) or {}
        except Exception:
            return out
        for mode, keys in (('ST', ('st',)), ('T', ('t', 'tall_t'))):
            for k in keys:
                out[mode].extend(ep for ep in (res.get(k) or [])
                                 if isinstance(ep, dict) and 'start_sec' in ep and 'end_sec' in ep)
            out[mode].sort(key=lambda e: float(e['start_sec']))
        return out

    def _tab_events(self, mode: str, with_removed: bool = False) -> list:
        """The ST (or T) event dicts the tab shows -- as apply_st_doctor_changes
        gives OVERVIEW / REPLAY / the report: measured at the I / J / K of
        the shown trend (the saved automatic events, or rebuilt from its
        frames for the doctor's), the ones the doctor removed left out
        (with_removed: those only)."""
        if mode == "ST" and self._trend_ijk:
            events = st_event_dicts_from_frames(list((self._trend or {}).get('frames') or []))
        else:
            events = list((self._trend_events or {}).get(mode, []))
        hit = lambda e: any(_same_event(e, r) for r in self._removed)
        return [e for e in events if hit(e) == with_removed]

    # -- the doctor's changes: removed events, Conclusion ---------------------
    def _session_dir(self):
        return os.path.dirname(os.path.abspath(self._trend_path)) if self._trend_path else None

    def _save_doctor(self) -> bool:
        """Removed events and the Conclusion into ST_DOCTOR_FILE (its I / J / K
        as they are: Confirm sets those). True when they are on disk."""
        sd = self._session_dir()
        if not sd:
            return False
        doctor = load_st_doctor(sd)
        doctor['removed'] = list(self._removed)
        doctor['conclusion'] = self._conclusion
        return save_st_doctor(sd, doctor)

    def _events_changed(self):
        self._save_doctor()
        self._refresh_plot()
        self._tend_update_tendency_graphs()
        self.st_events_changed.emit()

    def _event_at_cursor(self):
        pos = self._replay_position()
        if pos is None:
            return None
        return next((e for e in self._tab_events(self._current_tendency_mode)
                     if float(e['start_sec']) <= pos <= float(e['end_sec'])), None)

    def _remove_event(self):
        """Remove: the ST (or T, in the T view) event at the replay position
        (open one with Next Event or a click on it first)."""
        ev = self._event_at_cursor()
        if ev is None:
            self._st_hint.setText("No event at the replay position -- open one with Next Event "
                                  "or a click on its shading, then Remove")
            return
        self._removed.append({'label': ev.get('label'), 'start_sec': float(ev['start_sec']),
                              'end_sec': float(ev['end_sec'])})
        self._events_changed()
        self._st_hint.setText(f"Removed: {ev.get('label')} {self._clock_of(ev['start_sec'])} - "
                              f"{self._clock_of(ev['end_sec'])}  (Reset brings it back)")

    def _remove_all_events(self):
        """Remove All: every event of the view (ST, or T in the T view)."""
        events = self._tab_events(self._current_tendency_mode)
        if not events:
            self._st_hint.setText("No event to remove in this view")
            return
        self._removed.extend({'label': e.get('label'), 'start_sec': float(e['start_sec']),
                              'end_sec': float(e['end_sec'])} for e in events)
        self._events_changed()
        self._st_hint.setText(f"Removed {len(events)} event(s)  (Reset brings them back)")

    def _reset_removed(self):
        """Reset: every removed event back (ST and T), no question asked."""
        if not self._removed:
            self._update_trend_status()
            return
        n = len(self._removed)
        self._removed = []
        self._events_changed()
        self._update_trend_status()
        self._st_hint.setText(f"{n} removed event(s) back  ·  " + self._st_hint.text())

    def _clock_of(self, t_sec) -> str:
        start = float((self._trend or {}).get('start_time', 0.0) or 0.0)
        if start:
            return datetime.fromtimestamp(start + float(t_sec)).strftime('%H:%M:%S')
        t = float(t_sec)
        return f"{int(t // 3600):02d}:{int(t % 3600 // 60):02d}:{int(t % 60):02d}"

    def _on_conclusion_changed(self):
        if self._conclusion_loading:
            return
        self._conclusion = self._conclusion_edit.toPlainText()
        self._conclusion_timer.start(600)         # saved when typing pauses

    # -- Conclusion -> the report ---------------------------------------------
    def _on_save_conclusion(self):
        """Save as conclusion: the Conclusion saved now (ST_DOCTOR_FILE, as
        typing saves it after a moment) -- the report prints it on its ST
        ANALYSIS page ("ST / T Conclusion:"). The same messages as the HRV
        tab's button (holter_hrv._message)."""
        from .holter_hrv import _message
        text = self._conclusion_edit.toPlainText()
        if not text.strip():
            _message(self, "Save as conclusion", "Write the conclusion first.")
            return
        if not self._session_dir():
            _message(self, "Save as conclusion", "Open a recording first.")
            return
        self._conclusion_timer.stop()
        self._conclusion = text
        if self._save_doctor():
            _message(self, "Save as conclusion",
                     "Conclusion saved. The report prints it on the ST Analysis page.")
        else:
            _message(self, "Save as conclusion", f"Could not save the conclusion ({ST_DOCTOR_FILE}).",
                     QMessageBox.Warning)

    def showEvent(self, event):
        super().showEvent(event)
        if self._trend_pending and not self._trend_scanning:
            self._start_trend_scan()

    def _start_trend_scan(self, force: bool = False, popup: bool = False):
        """Measure the trend on a worker thread (measure_st_trend) at the
        current I / J / K (the doctor's markers, or the automatic points);
        the trends fill in as it goes. force (ReScan / Start): even when
        saved. popup (ReScan / Start): the progress popup
        (_TrendProgressDialog) -- the first measurement of a recording runs
        quietly behind the tab."""
        path = self._trend_path
        if not path or not os.path.exists(path):
            return
        self._close_progress()
        ijk = dict(self._ijk) if self._ijk else None
        adjust = bool(self._tend_adjust_k_by_hr)
        self._trend_ijk, self._trend_ijk_adjust = ijk, adjust
        if not force:
            cached = get_cached_st_trend(path, ijk, adjust)
            if cached is not None:
                self._trend_scan_id += 1          # a scan still running is not wanted any more
                self._trend_scanning = False
                self._trend = dict(cached, complete=True)
                self._trend_pending = False
                self._update_trend_status()
                self._refresh_plot()
                self._tend_update_tendency_graphs()
                return
        duration, start = 0.0, 0.0
        try:
            from ..file_format import ECGHFileReader
            rd = ECGHFileReader(path)
            try:
                duration, start = float(rd.duration_sec), float(rd.start_time or 0.0)
            finally:
                rd.close()
        except Exception:
            pass
        self._trend_scan_id += 1
        scan_id = self._trend_scan_id
        frames: list = []
        self._trend = {'duration_sec': duration, 'start_time': start, 'frames': frames,
                       'complete': False, 'done': 0, 'total': 0}
        self._trend_scanning = True
        self._trend_pending = False
        sig = self._trend_signals

        def emit(signal, *args):
            try:
                signal.emit(*args)
            except RuntimeError:       # the panel is gone
                pass

        def work():
            result = None
            try:
                result = measure_st_trend(
                    path, frames_out=frames,
                    progress=lambda done, total: emit(sig.progress, scan_id, done, total),
                    cancelled=lambda: scan_id != self._trend_scan_id, ijk=ijk, adjust_k=adjust)
            except Exception as e:
                print(f"[ST trend] Scan failed: {e}")
            emit(sig.finished, scan_id, result)

        threading.Thread(target=work, daemon=True, name='st-trend').start()
        self._update_trend_status()
        self._refresh_plot()
        self._tend_update_tendency_graphs()
        if popup:
            what = ("At " + self._ijk_text(ijk, adjust).replace("I / J / K set by you: ", "")
                    if ijk else "At the automatic points: QRS onset - 25 ms, J point, J + 40 ms")
            what += ".  Every 10 s frame of the recording, all 12 leads; the trends fill in as it goes."
            dlg = _TrendProgressDialog(self, what)
            dlg.cancelled.connect(self._cancel_trend_scan)
            dlg.finished.connect(lambda _r=0: setattr(self, '_progress_dlg', None))
            self._progress_dlg = dlg
            dlg.show()

    def _close_progress(self):
        dlg = getattr(self, '_progress_dlg', None)
        if dlg is not None:
            self._progress_dlg = None
            dlg.close()

    def _cancel_trend_scan(self):
        """Cancel in the progress popup: the running measurement stops (the
        worker sees the scan id change), the frames done stay on the trends,
        the status says to press Start."""
        if self._trend_scanning:
            self._trend_scan_id += 1
            self._trend_scanning = False
            if self._trend is not None:
                self._trend['failed'] = True
        self._close_progress()
        self._update_trend_status()
        self._refresh_plot()
        self._tend_update_tendency_graphs()

    def _on_trend_progress(self, scan_id, done, total):
        if scan_id != self._trend_scan_id or self._trend is None:
            return
        self._trend['done'], self._trend['total'] = done, total
        self._update_trend_status()
        dlg = getattr(self, '_progress_dlg', None)
        if dlg is not None:
            dlg.set_progress(done, total)
        now = time.monotonic()
        if now - self._trend_last_draw >= 1.0:     # the trends fill in, redrawn once a second
            self._trend_last_draw = now
            self._refresh_plot()
            if self._current_view_mode == "TEND_CHART" and self._tend_auto_update:
                self._tend_update_tendency_graphs()

    def _on_trend_finished(self, scan_id, result):
        if scan_id != self._trend_scan_id:
            return
        self._trend_scanning = False
        if result is not None:
            self._trend = dict(result, complete=True)
        elif self._trend is not None:
            self._trend['failed'] = True
        self._update_trend_status()
        self._refresh_plot()
        self._tend_update_tendency_graphs()
        dlg = getattr(self, '_progress_dlg', None)
        if dlg is not None:
            if result is not None:
                frames = result.get('frames') or []
                dlg.finish(len(frames), sum(1 for f in frames if 'st' in f))
            else:
                self._close_progress()

    def _update_trend_status(self):
        tr = self._trend
        tend = "Ready"                      # the line under the beat template
        if not self._trend_path:
            text = tend = "No recording"
        elif self._trend_scanning and tr is not None:
            done, total = tr.get('done', 0), tr.get('total', 0)
            pct = int(100 * done / total) if total else 0
            # nothing in the ST / T view's header while it runs (not wanted
            # there, 2026-12-04): the trends fill in, Start / ReScan show the
            # progress popup, the Tend chart its status line
            text = ""
            tend = f"Measuring {pct}%  ({done} of {total} frames)"
        elif self._trend_pending:
            text = tend = "Measured when this tab is opened"
        elif tr is None:
            text = tend = "Recording file not found"
        elif tr.get('failed'):
            text = "Measuring stopped -- press ReScan"
            tend = "Measuring stopped -- press Start"
        else:
            frames = tr.get('frames') or []
            key = 'st' if self._current_tendency_mode == "ST" else 'tw'
            n = sum(1 for f in frames if key in f)
            crit = ("lines: elevation 1 mm limb / 2 mm chest, depression -1 mm"
                    if self._current_tendency_mode == "ST"
                    else "lines: T inversion -1 mm, tall T 5 mm limb / 10 mm chest")
            text = f"{n} of {len(frames)} frames of 10 s measurable  ·  {crit}"
            if self._trend_ijk and self._current_tendency_mode == "ST":
                text += "  ·  " + self._ijk_text(self._trend_ijk, self._trend_ijk_adjust)
        self._st_hint.setText(text)
        if getattr(self, '_tend_status', None) is not None:
            self._tend_status.setText(tend)
        self._update_ijk_label()
        self._st_hint.setToolTip(
            "Each point: one 10 s frame, the value most of its beats have (PR baseline, "
            "ST at J+40 ms / T wave peak), as the ST / T events of OVERVIEW and the report. "
            "A gap: a frame that can't be measured (irregular rhythm, QRS >= 120 ms, beats "
            "of different shapes, too few beats; T also above 120 bpm). Grey: the lead was "
            "noisy in that frame.")

    def _trend_y_range(self, frames, key, mode):
        """One mm range for all 12 leads, so they can be compared: ST
        symmetric, at least +-4 mm, at most +-10 mm; T at least -4 .. +8 mm.
        From the 2nd / 98th percentile of the values, not the extremes: one
        odd frame (9 mm at the end of "Full test new") flattened every trend
        to +-10 mm; a value beyond the range is drawn at its edge (orange)."""
        vals = np.asarray([v for f in frames if key in f for v in f[key].values()], dtype=float)
        if mode == "ST":
            r = float(np.ceil(np.percentile(np.abs(vals), 98))) if vals.size else 0.0
            r = min(max(r, 4.0), 10.0)
            return (-r, r)
        lo = float(np.floor(np.percentile(vals, 2))) if vals.size else 0.0
        hi = float(np.ceil(np.percentile(vals, 98))) if vals.size else 0.0
        return (max(-10.0, min(lo, -4.0)), min(15.0, max(hi, 8.0)))

    def _draw_trends(self, canvases, mode, tend_threshold_mm):
        """Give every LeadTrendCanvas of `canvases` its lead's points, lines
        (_trend_lines; tend_threshold_mm: the Tend chart's ST Threshold),
        events and the replay position."""
        tr = self._trend
        key, noisy_key = ('st', 'st_noisy') if mode == "ST" else ('tw', 't_noisy')
        frames = list(tr.get('frames') or []) if tr else []
        duration = float(tr.get('duration_sec', 0.0) or 0.0) if tr else 0.0
        start = float(tr.get('start_time', 0.0) or 0.0) if tr else 0.0
        y_range = self._trend_y_range(frames, key, mode)
        # the events at the shown trend's I / J / K, the removed ones left out
        events = [_event_span(e) for e in self._tab_events(mode)]
        if self._trend_scanning:
            empty = "Measuring..."
        elif self._trend_pending:
            empty = "Measured when this tab is opened"
        elif tr is None:
            empty = "No recording"
        else:
            empty = "No measurable frame"
        cursor = self._replay_position()
        for canvas in canvases:
            lead = canvas._lead
            pts = [(f['t'], f['end'], f[key][lead], lead in (f.get(noisy_key) or ()))
                   for f in frames if key in f and lead in f[key]]
            spans = [(a, b, colour, lead in leads) for a, b, colour, leads in events]
            canvas.set_trend(pts, duration, start, y_range, _trend_lines(lead, mode, tend_threshold_mm),
                             spans, "ST" if mode == "ST" else "T", empty)
            canvas.set_cursor(cursor)

    def _replay_position(self):
        try:
            return float(self._replay_engine.current_position()) if self._replay_engine else None
        except Exception:
            return None

    def _update_trend_cursor(self):
        """The replay position on every lead's trend and on the HR graph."""
        pos = self._replay_position()
        for canvas in self._st_canvases + self._tend_tendency_canvases + [self._tend_hr_canvas]:
            canvas.set_cursor(pos)

    def _on_trend_clicked(self, t_sec: float):
        """A click on a lead's trend or the HR graph: open that moment
        everywhere (holter_ui seeks and sends every tab the new frame)."""
        self.seek_requested.emit(float(t_sec))
        if self.receivers(self.seek_requested) == 0 and self._replay_engine:
            self._replay_engine.seek(float(t_sec))      # not wired: at least the cursor moves
        self._update_trend_cursor()

    def _next_st_event(self):
        """Open the next ST / T event after the replay position (from the
        first again after the last)."""
        events = sorted([_event_span(e) for m in ('ST', 'T') for e in self._tab_events(m)],
                        key=lambda e: e[0])
        if not events:
            self._st_hint.setText("No ST / T event in this recording")
            return
        pos = self._replay_position() or 0.0
        nxt = next((e for e in events if e[0] > pos + 1.0), events[0])
        self._on_trend_clicked(nxt[0])

    def update_st_ecg_display(self, data):
        """Update ECG display for ST/T normal view mode."""
        if data is None or data.shape[0] < 1: 
            return
        
        N = data.shape[1]
        fs = 500.0
        n_samples = min(N, int(10 * fs))
        x = np.linspace(0, n_samples/fs, n_samples) if n_samples > 0 else []
        
        if n_samples > 0:
            lead2_idx = 1 if data.shape[0] > 1 else 0
            self._mini_strip.set_data(x, data[lead2_idx, :n_samples].copy())
            for i, ts in enumerate(self._ch_strips):
                if i < data.shape[0]:
                    ts.set_data(x, data[i, :n_samples].copy())

    def set_replay_frame(self, data):
        """Main entry point for updating ECG displays based on current view mode."""
        if data is None or data.shape[0] < 1: 
            return
        
        if self._current_view_mode in ["ST", "T"]:
            # Update left-side ECG strips (all 12 leads) for ST/T mode
            self.update_st_ecg_display(data)
        
        elif self._current_view_mode == "TEND_CHART":
            # Update tendency chart ECG strip
            self._tend_update_ecg_strip()
        # the trends' cursor follows the replay position
        self._update_trend_cursor()

    # --- Tend chart methods ---
    def _tend_set_mode(self, mode):
        self._tend_current_tendency_mode = mode
        if mode == "ST":
            self._tend_st_mode_btn.setStyleSheet(_seg_btn_style(True))
            self._tend_t_mode_btn.setStyleSheet(_seg_btn_style(False))
            self._tend_tendency_title.setText("ST Trends")
        else:
            self._tend_t_mode_btn.setStyleSheet(_seg_btn_style(True))
            self._tend_st_mode_btn.setStyleSheet(_seg_btn_style(False))
            self._tend_tendency_title.setText("T Trends")
        self._tend_update_tendency_graphs()
        
    def _tend_update_hr_graph(self):
        """The HR graph, as LORENZ / OVERVIEW / REPLAY draw the trend
        (RRTrendCanvas): every R-R between two read beats of the complete
        recording (lorenz_beats.saved_beat_classes: the detector's beats with
        the doctor's labels), each clock minute's mean heart rate and band, a
        48 h clock axis, the replay position as a line. While the beats are
        not saved, the live chunks' R-Rs spread over each chunk (as
        OVERVIEW). Until 2026-12-09: each live chunk's mean HR as a dot at
        seconds from the start, the clicked chunk red."""
        sd = self._session_dir()
        got = None
        if sd:
            from ..lorenz_beats import saved_beat_classes
            got = saved_beat_classes(sd)
        start_epoch = _recording_start_time(sd) if sd else None
        c = self._tend_hr_canvas
        c.set_mode("HR")
        if got is not None:
            c.set_beats(got[0], got[1], start_epoch)
        else:
            rr_points = []
            for m in self._metrics or []:
                t0 = float(m.get("t", 0.0) or 0.0)
                rr_list = list(m.get("rr_intervals_list", []) or [])
                dur = float(m.get("duration", 0.0) or 0.0)
                step = dur / max(1, len(rr_list)) if dur > 0 else 0.2
                rr_points.extend((t0 + i * step, float(rr)) for i, rr in enumerate(rr_list))
            c.set_points(rr_points, start_epoch)
        c.set_cursor(self._replay_position())

    def refresh_hr_graph(self):
        """The doctor's beat labels changed (holter_ui._on_beat_labels_changed):
        the HR graph read again when the Tend chart is the view (switching to
        it reads it anyway)."""
        if self._current_view_mode == "TEND_CHART":
            self._tend_update_hr_graph()
        
    def _tend_update_tendency_graphs(self):
        """The Tend chart's trends: every lead's own ST (or T) trend, as the
        ST / T view's, with the ST Threshold (mV, shown in mm) as its lines."""
        mode = self._tend_current_tendency_mode
        self._draw_trends(self._tend_tendency_canvases, mode,
                          self._tend_st_threshold_mv * 10.0 if mode == "ST" else None)

    def _current_template(self):
        """frame_template of the 10 s frame at the replay position (the last
        few kept: the frame only changes every 10 s of replay)."""
        path, pos = self._trend_path, self._replay_position()
        if not path or pos is None or not os.path.exists(path):
            return None
        key = int(max(0.0, pos) // 10)
        if key not in self._tpl_cache:
            try:
                tpl = frame_template(path, float(pos))
            except Exception as e:
                print(f"[ST tendency] Beat template at {pos:.1f}s: {e}")
                tpl = None
            if len(self._tpl_cache) >= 6:
                self._tpl_cache.pop(next(iter(self._tpl_cache)))
            self._tpl_cache[key] = tpl
        return self._tpl_cache[key]

    def _template_points(self, tpl):
        """The markers on a template: the doctor's I / J / K, else the automatic points."""
        if tpl is None or 'r' not in tpl:
            return None
        if self._ijk:
            return manual_points(tpl, self._ijk, self._tend_adjust_k_by_hr)
        if 'onset' in tpl:
            return auto_points(tpl)
        return None

    def _tend_update_ecg_strip(self):
        """The beat template of the frame at the replay position with the I /
        J / K in use and each lead's ST there (BeatTemplateCanvas)."""
        from .. import ischemia_detection as isch
        tpl = self._current_template()
        pts = self._template_points(tpl)
        vals = st_at_points(isch, tpl, pts) if (tpl is not None and pts) else None
        clock_text, reason = "", ""
        if tpl is not None:
            start = float((self._trend or {}).get('start_time', 0.0) or 0.0)
            clock = (lambda s: datetime.fromtimestamp(start + s).strftime('%H:%M:%S')) if start else \
                (lambda s: f"{int(s // 3600):02d}:{int(s % 3600 // 60):02d}:{int(s % 60):02d}")
            clock_text = f"{clock(tpl['t0'])} - {clock(tpl['t1'])}"
            if tpl.get('hr'):
                clock_text += f"  ·  HR {tpl['hr']:.0f}"
            if tpl.get('reason'):
                reason = f"not measured: {tpl['reason']}"
        self._tend_ecg_strip.set_template(tpl, pts, vals, clock_text, reason)
        self._update_ijk_label()

    @staticmethod
    def _ijk_text(ijk, adjust_k) -> str:
        return (f"I / J / K set by you: I {ijk['I']:+.0f}, J {ijk['J']:+.0f}, K {ijk['K']:+.0f} ms from R"
                + (" (K with the HR)" if adjust_k else ""))

    def _confirmed_ijk(self):
        if not self._trend_path:
            return None, True
        d = load_st_doctor(os.path.dirname(os.path.abspath(self._trend_path)))
        return (d.get('ijk') if isinstance(d.get('ijk'), dict) else None), bool(d.get('adjust_k', True))

    def _update_ijk_label(self):
        """Under the template: which I / J / K the markers are, which the
        trends were measured with, and whether that is confirmed."""
        lbl = getattr(self, '_tend_ijk_label', None)
        if lbl is None:
            return
        if self._ijk:
            text = self._ijk_text(self._ijk, self._tend_adjust_k_by_hr)
        else:
            text = "I / J / K: automatic (QRS onset - 25 ms, J point, J + 40 ms; J + 30 ms above 120 bpm)"
        markers = (self._ijk, self._tend_adjust_k_by_hr if self._ijk else True)
        measured = (self._trend_ijk, self._trend_ijk_adjust if self._trend_ijk else True)
        if markers != measured:
            text += "  —  press Start to measure the whole recording with them"
        elif self._trend and self._trend.get('complete'):
            conf = self._confirmed_ijk()
            if (conf[0], conf[1] if conf[0] else True) != measured:
                text += "  —  trends measured with them; Confirm keeps them for this recording"
            elif self._trend_ijk:
                text += "  —  confirmed"
        lbl.setText(text)

    def _tend_on_start_scan(self):
        """Start: measure the trend of every lead over the whole recording at
        the I / J / K of the markers (_start_trend_scan). Was a thread over
        the live chunks that measured lead II only at fixed offsets from a
        filtered peak and moved the replay position -- it never ran:
        threading / QMetaObject were not imported (NameError)."""
        self._start_trend_scan(force=True, popup=True)

    def _tend_on_confirm_scan(self):
        """Confirm: keep the I / J / K the shown trends were measured with for
        this recording (ST_DOCTOR_FILE; the automatic points: they go from
        it). OVERVIEW, REPLAY and the report then show the ST events
        measured with them (apply_st_doctor_changes)."""
        tr = self._trend
        if self._trend_scanning or not tr or not tr.get('complete'):
            _show_message_box(self, QMessageBox.Information, "Scan",
                              "The ST / T measurement is still running." if self._trend_scanning
                              else "No ST / T measurement yet.")
            return
        sd = os.path.dirname(os.path.abspath(self._trend_path))
        doctor = load_st_doctor(sd)
        if self._trend_ijk:
            doctor.update(ijk=dict(self._trend_ijk), adjust_k=bool(self._trend_ijk_adjust))
            msg = (f"{self._ijk_text(self._trend_ijk, self._trend_ijk_adjust)}: kept for this recording "
                   f"(Reanalysis takes it back to the automatic points).\n\nThe ST events of this tab, "
                   f"OVERVIEW, REPLAY and the report are now the ones measured with them.")
        else:
            doctor.pop('ijk', None)
            doctor.pop('adjust_k', None)
            msg = "Automatic I / J / K kept for this recording."
        save_st_doctor(sd, doctor)
        frames = tr.get('frames') or []
        n_st = sum(1 for f in frames if 'st' in f)
        self._update_ijk_label()
        self.st_events_changed.emit()
        _show_message_box(self, QMessageBox.Information, "Confirmed",
                          f"{msg}\n\n{len(frames)} frames of 10 s, ST measured in {n_st}.")

    def _tend_on_reset_defaults(self):
        """Default: the markers back to the automatic points, and the trends
        to the automatic measurement (saved: no new scan). Confirm keeps it."""
        self._ijk = None
        self._start_trend_scan(force=False)
        self._tend_update_ecg_strip()

    def _tend_on_toggle_auto_update(self, checked):
        self._tend_auto_update = checked

    def _tend_on_toggle_adjust_k(self, checked):
        """Adjust K by HR: the doctor's K moves with each frame's heart rate
        (manual_points); the automatic K has its own (J+30 above 120 bpm)."""
        self._tend_adjust_k_by_hr = checked
        self._tend_update_ecg_strip()

    def _tend_on_threshold_changed(self, value):
        """The ST Threshold (mV): the Tend chart's ST trends draw it (+-, in mm)."""
        self._tend_st_threshold_mv = value
        self._tend_update_tendency_graphs()

    def _tend_on_hr_canvas_clicked(self, index):
        """A click on the HR graph: the nearest minute with a value opened
        (its middle) everywhere, as a click on a lead's trend
        (_on_trend_clicked). Was: the nearest live chunk, sought on the
        replay engine only (the other tabs kept their frame)."""
        t_sec = self._tend_hr_canvas.time_of(index)
        if t_sec is not None:
            self._on_trend_clicked(t_sec)

    # Where the doctor's I / J / K may be, ms from the R peak: I in the PR
    # segment, J after the R peak, K after J (K's limits are from J).
    _IJK_LIMITS = {'I': (-300, -20), 'J': (10, 200), 'K': (10, 200)}

    @classmethod
    def _clamp_ijk(cls, ijk):
        """`ijk` inside _IJK_LIMITS and in order (a saved one from before the
        limits too)."""
        lim = cls._IJK_LIMITS
        i = int(min(max(int(ijk['I']), lim['I'][0]), lim['I'][1]))
        j = int(min(max(int(ijk['J']), lim['J'][0], i + 10), lim['J'][1]))
        k = int(min(max(int(ijk['K']), j + lim['K'][0]), j + lim['K'][1]))
        return {'I': i, 'J': j, 'K': k}

    def _tend_on_marker_moved(self, marker_name, samples_from_r):
        """A marker dragged on the beat template: the doctor's I / J / K (ms
        from the R peak; starting from the markers shown), kept in order (I
        at least 10 ms before J, K at least 10 ms after J); the template's
        values follow at once, the trends after Start."""
        tpl = self._current_template()
        pts = self._template_points(tpl)
        if tpl is None or pts is None or marker_name not in ('I', 'J', 'K'):
            return
        fs, r = tpl['fs'], tpl['r']
        to_ms = lambda s: round((s - r) * 1000.0 / fs)
        hr = float(tpl.get('hr') or 0.0) if self._tend_adjust_k_by_hr else 0.0

        def k_stored(k_shown):
            # the K kept is before manual_points' heart-rate move, so this
            # frame shows K where it was put
            if hr > 100.0:
                return k_shown + 0.5 * (hr - 100.0)
            if 0.0 < hr < 60.0:
                return k_shown - 0.5 * (60.0 - hr)
            return k_shown
        if self._ijk is None:
            # from the markers as shown (the automatic points of this frame)
            self._ijk = {'I': to_ms(pts['i']), 'J': to_ms(pts['j']), 'K': round(k_stored(to_ms(pts['k'])))}
        ms = round(float(samples_from_r) * 1000.0 / fs)
        ijk = dict(self._ijk)
        # clinical limits (_IJK_LIMITS): I in the PR segment before the QRS,
        # J after the R peak, K after J -- a J dragged before the R peak
        # (seen: J -96 ms) measured the QRS, not the ST segment
        lim = self._IJK_LIMITS
        if marker_name == 'I':
            ijk['I'] = int(min(max(ms, lim['I'][0]), min(lim['I'][1], ijk['J'] - 10)))
        elif marker_name == 'J':
            ijk['J'] = int(min(max(ms, lim['J'][0], ijk['I'] + 10), lim['J'][1], to_ms(pts['k']) - 10))
        else:
            k_shown = min(max(ms, ijk['J'] + lim['K'][0]), ijk['J'] + lim['K'][1])
            ijk['K'] = int(round(k_stored(k_shown)))
        self._ijk = self._clamp_ijk(ijk)
        self._tend_update_ecg_strip()

