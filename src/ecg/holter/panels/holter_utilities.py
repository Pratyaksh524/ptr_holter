"""UTILITIES tab -- the tab right of HRV (2026-12-07, the user).

Laid out as the HRV tab: left the side buttons "QT Dispersion" and "Sleep
Apnea" (the same look as HRV-TD / HRV-FD, holter_hrv._build_domain_nav;
named so by the user, first QTd / SAP, then QT deviation), right the chosen page. QT Dispersion
is the default. The names do not fit one line of the 74 px button at the
same font, so each is on two lines and the buttons are taller (width, font,
colours as HRV's).

QT Dispersion (2026-12-07, the user, after a clinical Holter's screen): the
QT of each of the 12 leads on every 10 s frame's median beats
(ecg.holter.qt_dispersion -- the method and its checks there), shown as
that screen: the QT, QTc, QTd and QTcd histograms, each with the share of
frames over the limits (QT / QTc: ICH E14's 450 / 480 / 500 ms; QTd / QTcd:
50 / 65 / 100 ms) and its mean, max and min with their time (a click shows
that frame); under them the trends of the whole recording (heart rate, QT,
QTc, QTd, QTcd). Chosen at the top: the leads (the mean of the measured
leads, or one lead), the heart rate band of the frames in the histograms and
figures, the QTc formula. Right: the chosen frame's 12 median beats with the
QRS onset and each lead's T end, so the measurement can be checked; the
frame with the largest QTd (else QT) is shown first. Measured on a worker thread when
the page is first shown for a recording, then cached.

Sleep Apnea (2026-12-07, the user, after a clinical Holter's screen): a
screening of the recording for sleep apnea from the ECG alone -- the
recorder has no airflow, effort or SpO2 channel, so this is a screening
(AASM: the diagnosis needs those), never a diagnosis; the page and the
conclusion say so. Laid out as that screen: top the whole recording's heart
rate, under it four 5 min rows of RR bars (the shown ECG window and the
events marked), under them the 12 leads of a 10 s ECG strip with the beat
labels and HR / RR; right the events (Index, At, Duration, Min HR),
Reanalyse / Delete / Clear and the Conclusion with Save as conclusion (laid
out as the HRV tab's, 2026-12-09).

How an event is found (sa_detect_events): the cyclic variation of heart
rate of obstructive apnea (Guilleminault 1984; Hayano 2011 ACAT, 862
patients: the hourly count against polysomnography r 0.84) -- while the
airway is closed the heart slows, and at the arousal that reopens it the
rate surges. On the 1 Hz heart rate of the sinus (N-N) beats (a single RR
over _SA_RR_OUTLIER from the median of its neighbours -- a missed / double
beat -- left out), smoothed 5 s, less its 3 min running median: a surge
peak of >= _SA_SURGE_BPM with, 10 - 90 s before it, a trough >= _SA_DIP_BPM
below the peak is one cycle; the event runs from where the rate fell under
the baseline to the surge -- the fall after the surge before it, even when
the cycle was counted on a deeper trough before that surge (2026-12-08: in a
run, 30 - 50 s a cycle, such a start lay before the event before's surge and
the rows overlapped). A cycle counts only where the rate's variation
is cyclic at apnea's pace: in the 5 min around it, >= _SA_BAND_SHARE of the
power from 0.01 - 0.4 Hz lies in 0.01 - 0.04 Hz (cycles of 25 - 100 s;
sa_band_share), and only a run of >= _SA_MIN_RUN cycles 20 - 150 s apart
(one dip is a sigh or a movement); a cycle with over a fifth of its seconds
not analysable (ectopic / non-sinus / missing beats) is dropped.

Checked on PhysioNet's Apnea-ECG database (2026-12-07; 35 records, 7 - 10 h
each, a minute-by-minute apnea label from the respiration channels, the
database's QRS times as the beats): minutes with an event against the label
sensitivity 0.64 / specificity 0.85; per record, the index (events per
analysed hour) >= 15 on 15 of the 20 apnea records (the 5 missed: 0 - 13
/ h, a blunted rate response) and under 15 on all 10 control records
(max 11.2); Hayano's own figures are 0.83 / 0.88. Looser constants (dip 8,
run 3, no band share) put 5 controls over 15 / h. Against the database's
polysomnography AHI (its additional-information.txt; 2026-12-08): r 0.72,
the index >= 15 on 17 of the 21 records with AHI >= 15 and under 15 on 13
of the 14 under (b01: AHI 0.2, index 16.4); not counting the cycles whose
trough lay before the surge before them matched it worse. The doctor's
Delete (by the event's surge) / Clear and the Conclusion (as typed, or at
once by Save as conclusion) are saved in the
recording's folder (sleep_apnea_events.json); Reanalyse brings the deleted
events back. The report's SLEEP APNEA REPORT page (after the QT REPORT,
2026-12-08) reads the same events, index and Conclusion (sleep_apnea_summary).
"""

from __future__ import annotations

import json
import os
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import numpy as np

from PyQt5.QtCore import QPointF, QRectF, QSize, QTimer, Qt, pyqtSignal
from PyQt5.QtGui import QBrush, QColor, QFont, QIcon, QLinearGradient, QPainter, QPainterPath, QPen, QPixmap
from PyQt5.QtWidgets import (
    QAbstractItemView, QButtonGroup, QComboBox, QFrame, QGridLayout, QHBoxLayout, QHeaderView, QLabel,
    QPlainTextEdit, QPushButton,
    QScrollArea, QSizePolicy, QSplitter, QStackedWidget, QTableWidget, QTableWidgetItem, QToolButton, QVBoxLayout, QWidget,
)

from ..holter_helpers import (
    UI_ACCENT, UI_BG, UI_BORDER, UI_MUTED, UI_PANEL, UI_PANEL_ALT, UI_TEXT, _card_style, _card_title_style,
    _format_system_time, _recording_start_time, _sec_to_hms, _style_active_btn, _style_btn, _table_style,
)
from ..theme import COL_GREEN, COL_YELLOW
from .holter_st import _TrendProgressDialog
from .holter_lorenz import RRTrendCanvas

# (button text, icon kind, page title) -- top to bottom; the text breaks
# where the button shows it (the title is also the button's tooltip)
_TOOLS = (
    ("QT\nDispersion", 'QTD', "QT Dispersion"),
    ("HR\nTrend", 'HR', "Heart Rate Trend"),
    ("HRT", 'HRT', "Heart Rate Turbulence"),
)
_BTN_W, _BTN_H = 74, 88        # HRV's are 74 x 74 (one line of text)


def _tool_icon(kind: str) -> QIcon:
    """Line icons in the style of the HRV tab's side buttons (32 px, #E6EDF7,
    rounded frame): QT Dispersion a heartbeat with "QT", Sleep Apnea a row
    of bars."""
    pix = QPixmap(32, 32)
    pix.fill(Qt.transparent)
    p = QPainter(pix)
    p.setRenderHint(QPainter.Antialiasing)
    p.setRenderHint(QPainter.TextAntialiasing)
    col = QColor('#E6EDF7')
    p.setPen(QPen(col, 2, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
    p.drawRoundedRect(QRectF(3, 3, 26, 26), 4, 4)
    if kind == 'QTD':
        p.setPen(QPen(col, 1.6, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        path = QPainterPath()                      # P, QRS, T of one beat
        path.moveTo(6, 22)
        path.lineTo(8, 22)
        path.cubicTo(8.5, 20, 10.5, 20, 11, 22)
        path.lineTo(12, 23)
        path.lineTo(13.5, 11)
        path.lineTo(15, 25)
        path.lineTo(16, 22)
        path.cubicTo(18, 22, 19, 17, 21.5, 17)
        path.cubicTo(24, 17, 24, 22, 26, 22)
        p.drawPath(path)
        f = QFont('Segoe UI')
        f.setPixelSize(8)
        f.setBold(True)
        p.setFont(f)
        p.drawText(QRectF(16, 5, 12, 9), Qt.AlignCenter, "QT")
    elif kind == 'APNEA':
        p.setPen(QPen(col, 1.6, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        for x, h in ((8, 4), (11, 8), (14, 13), (17, 15), (20, 11), (23, 7), (26, 4)):
            p.drawLine(x, 25, x, 25 - h)
    elif kind == 'HR':
        p.setPen(QPen(col, 1.6, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        path = QPainterPath()
        path.moveTo(6, 19)
        path.lineTo(10, 19)
        path.lineTo(12, 10)
        path.lineTo(15, 23)
        path.lineTo(18, 15)
        path.lineTo(21, 19)
        path.lineTo(26, 19)
        p.drawPath(path)
        f = QFont('Segoe UI')
        f.setPixelSize(8)
        f.setBold(True)
        p.setFont(f)
        p.drawText(QRectF(16, 4, 12, 8), Qt.AlignCenter, "HR")
    else:
        p.setPen(QPen(col, 1.6, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        path = QPainterPath()
        path.moveTo(6, 19); path.lineTo(10, 19); path.lineTo(12, 10)
        path.lineTo(15, 23); path.lineTo(18, 15); path.lineTo(21, 19); path.lineTo(26, 19)
        p.drawPath(path)
        f = QFont('Segoe UI'); f.setPixelSize(8); f.setBold(True); p.setFont(f)
        p.drawText(QRectF(16, 4, 12, 8), Qt.AlignCenter, "HRT")
    p.end()
    return QIcon(pix)


# ---------------------------------------------------------------------------
# Sleep apnea screening from the heart rate (plain numpy / scipy, no Qt)
# ---------------------------------------------------------------------------
_SA_RR_RANGE_SEC = (0.3, 2.0)   # a sinus RR outside this is no heartbeat interval
_SA_RR_OUTLIER = 0.25           # an RR this far from the median of the 11 around it is a missed / double beat
_SA_GAP_MAX_SEC = 5.0           # the rate is interpolated across a gap in the N-N beats up to this
_SA_SMOOTH_SEC = 5              # moving average of the 1 Hz rate
_SA_BASELINE_SEC = 181          # running median the cycles are measured against (odd: centred)
_SA_SURGE_BPM = 5.0             # the arousal surge above the baseline
_SA_DIP_BPM = 12.0              # surge peak minus the trough before it
_SA_TROUGH_BEFORE_SEC = (10, 90)   # the trough lies this long before the surge
_SA_EVENT_SEC = (10.0, 90.0)    # an event (fall under the baseline to the surge) lasts this long
_SA_BAND_SHARE = 0.5            # share of the 0.01 - 0.4 Hz power in 0.01 - 0.04 Hz the cycle's 5 min needs
_SA_BAND_WIN_SEC = 300          # that window
_SA_CYCLE_GAP_SEC = (20.0, 150.0)  # surges of one run are this far apart
_SA_MIN_RUN = 5                 # cycles a run needs
_SA_MAX_MISSING = 0.2           # an event with more of its seconds not analysable is dropped
_SA_MIN_ANALYSED_HOURS = 4.0    # under this the index is not trusted (Lifescreen Apnea's 4 h)

# the index's bands (AHI's: < 5 normal, 5 - 15 mild, 15 - 30 moderate, >= 30 severe)
_SA_BANDS = ((5.0, "normal"), (15.0, "mild"), (30.0, "moderate"), (float('inf'), "severe"))


def sa_hr_series(times, classes, duration_sec: float) -> np.ndarray:
    """The 1 Hz heart rate (bpm) of the sinus beats: `times` (s) and
    `classes` (lorenz_beats.beat_classes: 'N' for a normal beat in sinus
    rhythm) of every beat. The RR between two consecutive 'N' beats inside
    _SA_RR_RANGE_SEC is a rate sample at the second beat; the series is
    interpolated between samples up to _SA_GAP_MAX_SEC apart and NaN
    elsewhere (ectopic, non-sinus, missing beats; an RR _SA_RR_OUTLIER from
    the median of the 11 around it is a missed / double beat, left out)."""
    n = int(max(0.0, float(duration_sec))) + 1
    hr = np.full(n, np.nan)
    t = np.asarray(times, dtype=float)
    if t.size < 3:
        return hr
    from scipy.ndimage import median_filter
    cls = np.asarray([c == 'N' for c in classes], dtype=bool)
    rr = np.diff(t)
    ok = cls[1:] & cls[:-1] & (rr >= _SA_RR_RANGE_SEC[0]) & (rr <= _SA_RR_RANGE_SEC[1])
    med = median_filter(rr, size=11, mode='nearest')
    ok &= np.abs(rr - med) <= _SA_RR_OUTLIER * med
    tv = t[1:][ok]
    hv = 60.0 / rr[ok]
    if tv.size < 3:
        return hr
    grid = np.arange(n, dtype=float)
    hr = np.interp(grid, tv, hv, left=np.nan, right=np.nan)
    # a grid second farther than the gap from the sample before or after it
    k = np.searchsorted(tv, grid)
    before = np.where(k > 0, grid - tv[np.clip(k - 1, 0, tv.size - 1)], np.inf)
    after = np.where(k < tv.size, tv[np.clip(k, 0, tv.size - 1)] - grid, np.inf)
    hr[(before > _SA_GAP_MAX_SEC) | (after > _SA_GAP_MAX_SEC)] = np.nan
    return hr


def _fill_nan(x: np.ndarray) -> np.ndarray:
    """x with its NaNs linearly bridged (edges held), for the filters."""
    y = np.asarray(x, dtype=float).copy()
    bad = np.isnan(y)
    if bad.all():
        return np.zeros_like(y)
    if bad.any():
        idx = np.arange(y.size)
        y[bad] = np.interp(idx[bad], idx[~bad], y[~bad])
    return y


def sa_band_share(res: np.ndarray) -> np.ndarray:
    """Per minute of the baseline-free rate `res` (1 Hz): the share of the
    0.01 - 0.4 Hz power of the _SA_BAND_WIN_SEC around the minute that lies
    in 0.01 - 0.04 Hz (apnea's cycles of 25 - 100 s)."""
    n = res.size
    W = _SA_BAND_WIN_SEC
    freqs = np.fft.rfftfreq(W, 1.0)
    band = (freqs >= 0.01) & (freqs <= 0.04)
    whole = (freqs >= 0.01) & (freqs <= 0.4)
    out = np.zeros(n // 60 + 1)
    for m in range(out.size):
        c = m * 60 + 30
        a = max(0, c - W // 2)
        b = a + W
        if b > n:
            b, a = n, max(0, n - W)
        seg = res[a:b]
        if seg.size < W:
            seg = np.pad(seg, (0, W - seg.size))
        power = np.abs(np.fft.rfft(seg - seg.mean())) ** 2
        out[m] = power[band].sum() / max(1e-9, power[whole].sum())
    return out


def sa_detect_events(hr: np.ndarray) -> List[dict]:
    """The sleep apnea cycles in the 1 Hz heart rate `hr` (sa_hr_series;
    NaN = not analysable): [{'start', 'end' (s), 'min_hr', 'max_hr' (bpm),
    'dip' (bpm)}], sorted. 'end' is the surge; 'start', 'min_hr' and
    'max_hr' are of the dip after the surge before it, 'dip' is the one the
    cycle was counted on (its trough can lie before that surge). See the
    module docstring for the rule."""
    from scipy.ndimage import median_filter, uniform_filter1d
    from scipy.signal import find_peaks
    hr = np.asarray(hr, dtype=float)
    if hr.size < _SA_BASELINE_SEC or np.isnan(hr).all():
        return []
    missing = np.isnan(hr)
    filled = _fill_nan(hr)
    smooth = uniform_filter1d(filled, _SA_SMOOTH_SEC, mode='nearest')
    baseline = median_filter(smooth, size=_SA_BASELINE_SEC, mode='nearest')
    res = smooth - baseline
    share = sa_band_share(res)
    peaks, _ = find_peaks(res, height=_SA_SURGE_BPM, distance=_SA_TROUGH_BEFORE_SEC[0])
    cum_missing = np.concatenate(([0], np.cumsum(missing)))
    cycles = []
    lo_before, hi_before = _SA_TROUGH_BEFORE_SEC
    for i, p in enumerate(peaks):
        a, b = max(0, p - hi_before), p - lo_before
        if b <= a:
            continue
        tt = a + int(np.argmin(res[a:b + 1]))
        dip = float(res[p] - res[tt])
        if dip < _SA_DIP_BPM or res[tt] > 0.0:
            continue
        # the fall under the baseline before the trough (the cycle's length
        # and missing-seconds checks)
        under = np.where(res[a:tt] >= 0.0)[0]
        start = a + int(under[-1]) + 1 if under.size else a
        start = max(start, p - int(_SA_EVENT_SEC[1]))
        dur = p - start
        if dur < _SA_EVENT_SEC[0]:
            continue
        if (cum_missing[p + 1] - cum_missing[start]) > _SA_MAX_MISSING * (dur + 1):
            continue
        if share[min(share.size - 1, p // 60)] < _SA_BAND_SHARE:
            continue
        # What the event shows: the fall under the baseline after the surge
        # before it. In a run the surges come every 30 - 50 s, so the 90 s
        # searched above can reach back past that surge to the cycle
        # before's deeper trough; the cycle still counts (on the Apnea-ECG
        # records, not counting such cycles matched the polysomnography AHI
        # worse; 3 in 4 have a dip of their own that passes too), but that
        # trough no longer sets its start -- the start lay before the event
        # before's surge and the two rows overlapped (2026-12-08). A surge
        # within ~10 s of the one before (the same arousal's second hump)
        # has no dip of its own and shows from just after that one.
        a2 = max(a, int(peaks[i - 1]) + 1) if i else a
        if b > a2:
            tt2 = a2 + int(np.argmin(res[a2:b + 1]))
            under = np.where(res[a2:tt2] >= 0.0)[0]
            shown = a2 + int(under[-1]) + 1 if under.size else a2
        else:
            shown = a2
        shown = max(shown, start)
        seg = hr[shown:p + 1]
        if np.isnan(seg).all():
            seg = hr[start:p + 1]
        cycles.append({'start': float(shown), 'end': float(p), 'peak': int(p),
                       'min_hr': float(np.nanmin(seg)), 'max_hr': float(np.nanmax(seg)), 'dip': dip})
    # runs of cycles 20 - 150 s apart
    out: List[dict] = []
    run: List[dict] = []
    g_lo, g_hi = _SA_CYCLE_GAP_SEC
    for c in cycles:
        if run and g_lo <= c['peak'] - run[-1]['peak'] <= g_hi:
            run.append(c)
        else:
            if len(run) >= _SA_MIN_RUN:
                out.extend(run)
            run = [c]
    if len(run) >= _SA_MIN_RUN:
        out.extend(run)
    for c in out:
        c.pop('peak', None)
    return out


def sa_index(events: List[dict], hr: np.ndarray) -> Tuple[float, float]:
    """(events per analysed hour, analysed hours) -- the hours are the
    seconds of `hr` that are not NaN."""
    hours = float(np.sum(~np.isnan(hr))) / 3600.0
    return (len(events) / hours if hours > 0 else 0.0), hours


def sa_band(index: float) -> str:
    for limit, name in _SA_BANDS:
        if index < limit:
            return name
    return _SA_BANDS[-1][1]


def sleep_apnea_screening(session_dir: str) -> Optional[dict]:
    """The screening of the recording in `session_dir` from its saved beats
    (lorenz_beats.saved_beat_classes): {'events', 'hr' (1 Hz), 'times',
    'classes', 'duration_sec'}; None when the beats are not saved (the
    recording not analysed)."""
    from ..lorenz_beats import saved_beat_classes
    got = saved_beat_classes(session_dir)
    if got is None:
        return None
    beats, classes = got
    times = np.asarray([float(b.get('timestamp', 0.0) or 0.0) for b in beats], dtype=float)
    duration = 0.0
    try:
        from ..file_format import ECGHFileReader
        rd = ECGHFileReader(os.path.join(session_dir, 'recording.ecgh'))
        try:
            duration = float(rd.duration_sec)
        finally:
            rd.close()
    except Exception:
        duration = float(times[-1]) if times.size else 0.0
    hr = sa_hr_series(times, classes, duration)
    return {'events': sa_detect_events(hr), 'hr': hr, 'times': times, 'classes': list(classes),
            'duration_sec': duration}


def sa_conclusion_text(n_events: int, index: float, hours: float) -> str:
    """The conclusion the page proposes (the doctor edits it)."""
    if hours < _SA_MIN_ANALYSED_HOURS:
        note = (f" Only {hours:.1f} h of sinus rhythm could be analysed (under {_SA_MIN_ANALYSED_HOURS:.0f} h), "
                f"so the index is not reliable.")
    else:
        note = f" Index {index:.1f} events per analysed hour ({sa_band(index)} range) over {hours:.1f} h."
    return (f"During the initial screening of sleep apnea, {n_events} suspected sleep apnea event(s) "
            f"was detected.{note} ECG-based screening only; confirm with polysomnography.")


_SA_EVENTS_FILE = 'sleep_apnea_events.json'     # in the recording's folder: the doctor's edits


def sa_events_after_edits(screen: Optional[dict], edits: dict) -> List[dict]:
    """The screening's events less the doctor's deletes (by the surge; an
    older save's by the start), none after Clear -- what the Sleep Apnea page
    lists and the report's SLEEP APNEA REPORT page counts."""
    if screen is None or edits.get('cleared'):
        return []
    deleted = set(round(x, 3) for x in edits.get('deleted', []))
    deleted_surge = set(round(x, 3) for x in edits.get('deleted_surge', []))
    return [e for e in screen['events']
            if round(e['end'], 3) not in deleted_surge and round(e['start'], 3) not in deleted]


def sleep_apnea_summary(session_dir: str) -> Optional[dict]:
    """The Sleep Apnea page's figures as the page shows them, for the
    report's SLEEP APNEA REPORT page (2026-12-08, the user: "utilities me
    hai vha se ye report aana chaiye"): {'screen' (sleep_apnea_screening),
    'events' (after the doctor's Delete / Clear), 'index' (per analysed
    hour), 'hours' (analysed), 'band', 'min_hours' (_SA_MIN_ANALYSED_HOURS),
    'conclusion' (the doctor's saved text, else the proposed one)}; None
    while the recording is not analysed."""
    screen = sleep_apnea_screening(session_dir)
    if screen is None:
        return None
    edits = load_sleep_apnea_edits(session_dir)
    events = sa_events_after_edits(screen, edits)
    index, hours = sa_index(events, screen['hr'])
    return {'screen': screen, 'events': events, 'index': index, 'hours': hours, 'band': sa_band(index),
            'min_hours': _SA_MIN_ANALYSED_HOURS,
            'conclusion': edits.get('conclusion') or sa_conclusion_text(len(events), index, hours)}


def load_sleep_apnea_edits(session_dir: Optional[str]) -> dict:
    """{'deleted': [event start s], 'deleted_surge': [event surge ('end')
    s], 'cleared': bool, 'conclusion': str} of the recording; empty
    defaults when there is no file. A Delete is saved by the event's surge
    (2026-12-08: the start of an event whose trough lay before the surge
    before it moved, the surge never does); 'deleted' are the older saves'
    starts, still honoured."""
    out = {'deleted': [], 'deleted_surge': [], 'cleared': False, 'conclusion': ''}
    if not session_dir:
        return out
    try:
        with open(os.path.join(session_dir, _SA_EVENTS_FILE), 'r', encoding='utf-8') as f:
            d = json.load(f)
        out['deleted'] = [float(x) for x in d.get('deleted', [])]
        out['deleted_surge'] = [float(x) for x in d.get('deleted_surge', [])]
        out['cleared'] = bool(d.get('cleared', False))
        out['conclusion'] = str(d.get('conclusion', '') or '')
    except Exception:
        pass
    return out


def save_sleep_apnea_edits(session_dir: str, edits: dict) -> bool:
    """Write the edits (removed when there are none). True when on disk."""
    p = os.path.join(session_dir, _SA_EVENTS_FILE)
    if not (edits.get('deleted') or edits.get('deleted_surge') or edits.get('cleared')
            or (edits.get('conclusion') or '').strip()):
        if os.path.exists(p):
            try:
                os.remove(p)
            except OSError:
                return False
        return True
    try:
        tmp = p + '.tmp'
        with open(tmp, 'w', encoding='utf-8') as f:
            json.dump({'deleted': list(edits.get('deleted', [])),
                       'deleted_surge': list(edits.get('deleted_surge', [])),
                       'cleared': bool(edits.get('cleared', False)),
                       'conclusion': edits.get('conclusion', '')}, f, indent=1, ensure_ascii=False)
        os.replace(tmp, p)
        return True
    except Exception as e:
        print(f"[Sleep Apnea] Could not save {_SA_EVENTS_FILE}: {e}")
        return False


def _fmt_dur(sec: float) -> str:
    sec = int(round(sec))
    return f"{sec // 60:02d}:{sec % 60:02d}"


# ---------------------------------------------------------------------------
# Sleep Apnea page canvases
# ---------------------------------------------------------------------------
# The look of the UTILITIES charts, both pages (2026-12-09, the user, after
# the clinical Holter's screens: "take only UI and color reference and style
# reference, baaki jo logics hai vo intact"): black charts, dashed / dotted
# grey grid lines, the RR bars of sinus beats a clinical green (the
# module's green a little darker; the user, the same day: the earlier green
# was right, not the clinical Holter's yellow) and of the other beats white,
# the shown ECG window grey with a cyan outline, the ECG strip's head line
# yellow, the QT histograms' bars steel blue, the heart rate's plot framed
# cyan. What is drawn, where, and what a click does are as before.
# Was: the module's #2B2B2B charts (theme.COL_BLACK), #00FF00 RR bars, a
# cyan window, grey histogram bars.
_SA_CANVAS_FONT = ("Segoe UI", 8)
_UT_BG = "#000000"                      # the charts' background
_UT_TEXT = "#FFFFFF"                    # titles, lead and row names
_SA_AXIS_COLOR = "#C3CBD6"              # axis numbers, axis lines and ticks
_UT_GRID = QColor(128, 128, 128, 120)   # dashed / dotted grid lines
_UT_GRID_FAINT = QColor(128, 128, 128, 60)
_UT_FRAME = QColor(88, 88, 88)          # a plot's frame
_UT_CYAN = "#00C8D7"                    # the shown window's outline, the heart rate's frame, the QT cursor
_SA_N_BEAT = "#00CC00"                  # bars of sinus N beats (theme.COL_GREEN #00FF00 a little darker)
_SA_OTHER_BEAT = "#E0E0E0"              # bars of beats that are not sinus N
_SA_EVENT_FILL = QColor(47, 128, 237, 80)     # UI_ACCENT, translucent
_SA_WINDOW_FILL = QColor(255, 255, 255, 40)   # the shown ECG window
_SA_WINDOW_LINE = _UT_CYAN
_SA_ECG_GRID = ("#242424", "#3A3A3A")   # the ECG strip's 1 mm / 5 mm lines


def _time_axis_labels(start_epoch: Optional[float], duration: float):
    """[(sec, 'HH:MM' | 'D2')]: axis labels at round system times (a step
    of 5 min .. 6 h giving 4 - 8 labels), a midnight one replaced by the day
    number (as the clinical Holter); elapsed time without a start time."""
    out = []
    if duration <= 0:
        return out
    step = next((st for st in (300, 600, 900, 1800, 3600, 7200, 10800, 21600) if duration / st <= 8), 43200)
    if not start_epoch:
        t = 0.0
        while t <= duration:
            out.append((t, _sec_to_hms(t)[:5]))
            t += step
        return out
    first = datetime.fromtimestamp(start_epoch)
    since_midnight = first.hour * 3600 + first.minute * 60 + first.second
    t = float((step - since_midnight % step) % step)       # the next round system time
    day = 1
    while t <= duration:
        d = datetime.fromtimestamp(start_epoch + t)
        if d.hour == 0 and d.minute == 0:
            day += 1
            out.append((t, f"D{day}"))
        else:
            out.append((t, d.strftime("%H:%M")))
        t += step
    return out


class _SaHrTrendCanvas(QWidget):
    """The whole recording's 1 Hz heart rate (0 - 200 bpm) with the events
    marked over it and the current position; a click moves the RR rows."""
    clicked = pyqtSignal(float)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._hr = np.zeros(0)
        self._events: List[dict] = []
        self._start_epoch: Optional[float] = None
        self._cursor = 0.0
        self._page = (0.0, 0.0)
        self.setFixedHeight(130)
        self.setCursor(Qt.PointingHandCursor)
        self.setStyleSheet(f"background:{_UT_BG};border:none;")

    def set_data(self, hr: np.ndarray, events: List[dict], start_epoch: Optional[float]):
        self._hr = np.asarray(hr, dtype=float)
        self._events = list(events)
        self._start_epoch = start_epoch
        self.update()

    def set_page(self, start: float, end: float):
        """The span the RR rows show (marked on the trend)."""
        self._page = (float(start), float(end))
        self.update()

    def _plot_rect(self):
        return self.rect().adjusted(44, 16, -12, -22)

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton and self._hr.size > 1:
            r = self._plot_rect()
            frac = (event.pos().x() - r.left()) / max(1, r.width())
            self.clicked.emit(max(0.0, min(1.0, frac)) * (self._hr.size - 1))
        super().mousePressEvent(event)

    def paintEvent(self, event):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(_UT_BG))
        r = self._plot_rect()
        p.setFont(QFont(*_SA_CANVAS_FONT))
        fm = p.fontMetrics()
        n = self._hr.size
        dur = float(max(1, n - 1))

        def px(sec):
            return r.left() + (sec / dur) * r.width()

        def py(bpm):
            return r.bottom() - (bpm / 200.0) * r.height()

        # the bpm axis: dashed lines every 50 bpm, 0 / 100 / 200 ticked, "bpm"
        # under the 200 (as the clinical Holter's)
        p.setPen(QPen(_UT_GRID, 1, Qt.DashLine))
        for bpm in (50, 100, 150, 200):
            y = int(py(bpm))
            p.drawLine(r.left() + 1, y, r.right(), y)
        p.setPen(QPen(QColor(_SA_AXIS_COLOR), 1))
        for bpm in (0, 100, 200):
            y = int(py(bpm))
            p.drawLine(r.left() - 4, y, r.left(), y)
            p.drawText(r.left() - 7 - fm.horizontalAdvance(f"{bpm}"), y + 4, f"{bpm}")
        p.drawText(r.left() - 7 - fm.horizontalAdvance("bpm"), int(py(200)) + 15, "bpm")
        p.drawLine(r.left(), r.bottom(), r.right(), r.bottom())
        p.setPen(QPen(QColor(_UT_CYAN), 1))
        p.drawLine(r.left(), r.top(), r.left(), r.bottom())
        if n < 2:
            p.setPen(QPen(QColor(UI_MUTED)))
            p.drawText(r, Qt.AlignCenter, "No analysed beats")
            p.end()
            return
        for sec, label in _time_axis_labels(self._start_epoch, dur):
            x = int(px(sec))
            p.setPen(QPen(_UT_GRID_FAINT, 1, Qt.DotLine))
            p.drawLine(x, r.top(), x, r.bottom() - 1)
            p.setPen(QPen(QColor(_SA_AXIS_COLOR), 1))
            p.drawLine(x, r.bottom(), x, r.bottom() + 4)
            p.drawText(int(x - fm.horizontalAdvance(label) / 2), r.bottom() + 16, label)
        # the shown page: grey, outlined cyan
        a, b = self._page
        if b > a:
            win = QRectF(px(a), r.top(), max(2.0, px(b) - px(a)), r.height() - 1)
            p.fillRect(win, _SA_WINDOW_FILL)
            p.setPen(QPen(QColor(_SA_WINDOW_LINE), 1))
            p.drawRect(win)             # its line round the fill, the bottom one on the axis
        # the rate: per pixel column its min - max
        cols = max(1, r.width())
        edges = np.linspace(0, n, cols + 1).astype(int)
        p.setPen(QPen(QColor(COL_GREEN), 1))
        for i in range(cols):
            seg = self._hr[edges[i]:max(edges[i] + 1, edges[i + 1])]
            if seg.size == 0 or np.isnan(seg).all():
                continue
            lo, hi = float(np.nanmin(seg)), float(np.nanmax(seg))
            x = r.left() + i
            p.drawLine(x, int(py(min(200.0, hi))), x, int(py(max(0.0, lo))))
        # events: a bar along the top
        for ev in self._events:
            x0, x1 = int(px(ev['start'])), int(px(ev['end']))
            p.fillRect(x0, r.top() + 1, max(2, x1 - x0), 3, QColor(UI_ACCENT))
        p.end()


class _SaRrRowsCanvas(QWidget):
    """Four rows of 5 min of RR bars (0 - 2000 ms): sinus N beats green, the
    other beats white; the events shaded; the shown ECG window grey, outlined
    cyan. A click moves the ECG window; the wheel pages."""
    clicked = pyqtSignal(float)
    paged = pyqtSignal(float)
    ROWS = 4
    ROW_SEC = 300.0

    def __init__(self, parent=None):
        super().__init__(parent)
        self._times = np.zeros(0)
        self._is_n = np.zeros(0, dtype=bool)
        self._events: List[dict] = []
        self._session_dir = ""
        self._page_start = 0.0
        self._duration = 0.0
        self._window = (0.0, 0.0)
        self._selected: Optional[dict] = None
        self.setMinimumHeight(4 * 70)
        self.setCursor(Qt.PointingHandCursor)
        self.setStyleSheet(f"background:{_UT_BG};border:none;")

    def set_data(self, times: np.ndarray, classes: List[str], events: List[dict], session_dir: str,
                 duration: float):
        self._times = np.asarray(times, dtype=float)
        self._is_n = np.asarray([c == 'N' for c in classes], dtype=bool)
        self._events = list(events)
        self._session_dir = session_dir
        self._duration = float(duration)
        self.update()

    def set_events(self, events: List[dict]):
        self._events = list(events)
        self.update()

    def set_page_start(self, sec: float):
        span = self.ROWS * self.ROW_SEC
        top = max(0.0, self._duration - span)
        self._page_start = max(0.0, min(top, float(sec)))
        self.update()

    def page_span(self):
        return self._page_start, self._page_start + self.ROWS * self.ROW_SEC

    def set_window(self, start: float, end: float):
        self._window = (float(start), float(end))
        self.update()

    def set_selected(self, ev: Optional[dict]):
        self._selected = ev
        self.update()

    def _row_rect(self, i: int):
        h = (self.height() - 4) / self.ROWS
        return QRectF(70, 4 + i * h + 12, self.width() - 82, h - 18)

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            for i in range(self.ROWS):
                rr = self._row_rect(i)
                if rr.top() - 12 <= event.pos().y() <= rr.bottom() + 6:
                    frac = (event.pos().x() - rr.left()) / max(1.0, rr.width())
                    sec = self._page_start + i * self.ROW_SEC + max(0.0, min(1.0, frac)) * self.ROW_SEC
                    self.clicked.emit(sec)
                    break
        super().mousePressEvent(event)

    def wheelEvent(self, event):
        step = -self.ROW_SEC if event.angleDelta().y() > 0 else self.ROW_SEC
        self.paged.emit(self._page_start + step)
        event.accept()

    def paintEvent(self, event):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(_UT_BG))
        p.setFont(QFont(*_SA_CANVAS_FONT))
        fm = p.fontMetrics()
        t = self._times
        for i in range(self.ROWS):
            r = self._row_rect(i)
            t0 = self._page_start + i * self.ROW_SEC
            t1 = t0 + self.ROW_SEC

            def px(sec, r=r, t0=t0):
                return r.left() + ((sec - t0) / self.ROW_SEC) * r.width()

            def py(ms, r=r):
                return r.bottom() - (min(2000.0, max(0.0, ms)) / 2000.0) * r.height()

            # the window and the events first (under the bars)
            for ev in self._events:
                if ev['end'] < t0 or ev['start'] > t1:
                    continue
                x0, x1 = px(max(t0, ev['start'])), px(min(t1, ev['end']))
                p.fillRect(QRectF(x0, r.top(), max(2.0, x1 - x0), r.height()), _SA_EVENT_FILL)
                if self._selected is not None and abs(ev['start'] - self._selected['start']) < 1e-6:
                    p.setPen(QPen(QColor(UI_ACCENT), 1))
                    p.drawRect(QRectF(x0, r.top(), max(2.0, x1 - x0), r.height()))
            w0, w1 = self._window
            if w1 > w0 and not (w1 < t0 or w0 > t1):
                x0, x1 = px(max(t0, w0)), px(min(t1, w1))
                p.fillRect(QRectF(x0, r.top(), max(2.0, x1 - x0), r.height()), _SA_WINDOW_FILL)
                p.setPen(QPen(QColor(_SA_WINDOW_LINE), 1))
                p.drawRect(QRectF(x0, r.top(), max(2.0, x1 - x0), r.height()))
            # grid and axis: dashed lines at 500 / 1000 / 1500 ms, a dotted
            # line and a tick under the row each minute
            for ms in (500, 1000, 1500):
                y = int(py(ms))
                p.setPen(QPen(_UT_GRID, 1, Qt.DashLine))
                p.drawLine(int(r.left()), y, int(r.right()), y)
                p.setPen(QPen(QColor(_SA_AXIS_COLOR), 1))
                p.drawLine(int(r.left()) - 4, y, int(r.left()), y)
                p.drawText(int(r.left()) - 7 - fm.horizontalAdvance(f"{ms}"), y + 4, f"{ms}")
            for k in range(1, 5):
                x = int(px(t0 + k * 60.0))
                p.setPen(QPen(_UT_GRID_FAINT, 1, Qt.DotLine))
                p.drawLine(x, int(r.top()), x, int(r.bottom()))
                p.setPen(QPen(QColor(_SA_AXIS_COLOR), 1))
                p.drawLine(x, int(r.bottom()), x, int(r.bottom()) + 3)
            p.setPen(QPen(_UT_FRAME, 1))
            p.drawRect(r)
            p.setPen(QPen(QColor(_UT_TEXT), 1))
            label = _format_system_time(self._session_dir, t0) if self._session_dir else _sec_to_hms(t0)
            p.drawText(2, int(r.top()) - 2, label)
            if t0 >= self._duration:
                continue
            # the bars: every beat of the row, RR to the beat before it
            lo = int(np.searchsorted(t, t0))
            hi = int(np.searchsorted(t, t1))
            if lo < 1:
                lo = 1
            pen_n = QPen(QColor(_SA_N_BEAT), 1)
            pen_o = QPen(QColor(_SA_OTHER_BEAT), 1)
            for k in range(lo, min(hi, t.size)):
                rr_ms = (t[k] - t[k - 1]) * 1000.0
                x = int(px(t[k]))
                p.setPen(pen_n if (self._is_n[k] and self._is_n[k - 1]) else pen_o)
                p.drawLine(x, int(r.bottom()), x, int(py(rr_ms)))
        p.end()


class _SaEcgCanvas(QWidget):
    """A 10 s strip of all 12 leads at 25 mm/s, 10 mm/mV on the strips' grid,
    the beats labelled over the first lead with their class and HR / RR; over
    it in yellow the strip's day, date and system time left and the speed /
    gain right (as the clinical Holter's)."""
    LEAD_H = 56
    HEAD_H = 44          # time / scale line, then the beat label (class, HR, RR)
    STRIP_SEC = 10.0

    def __init__(self, parent=None):
        super().__init__(parent)
        self._data: Optional[np.ndarray] = None       # (12, n) mV, display-filtered
        self._fs = 500.0
        self._start = 0.0
        self._beats: List[Tuple[float, str, Optional[float]]] = []   # (t, class letter, RR ms)
        self._names: List[str] = []
        self._session_dir = ""
        self._when = ""         # 'D1 2026-10-29 16:55:28' of the strip's start
        self.setFixedHeight(self.HEAD_H + 12 * self.LEAD_H + 6)
        self.setStyleSheet(f"background:{_UT_BG};border:none;")

    def set_strip(self, data: Optional[np.ndarray], fs: float, start: float, names: List[str],
                  beats: List[Tuple[float, str, Optional[float]]], session_dir: str):
        self._data, self._fs, self._start, self._names, self._beats = data, float(fs), float(start), list(names), list(beats)
        self._session_dir = session_dir
        self._when = _day_time(session_dir, self._start, with_date=True) if data is not None else ""
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(_UT_BG))
        w = self.width()
        left = 34
        plot_w = max(1, w - left - 6)
        px_per_mm = plot_w / (self.STRIP_SEC * 25.0)
        top = self.HEAD_H
        # the grid: 1 mm minor, 5 mm major
        minor, major = _SA_ECG_GRID
        x = left
        k = 0
        while x <= w - 6:
            p.setPen(QPen(QColor(major if k % 5 == 0 else minor), 1))
            p.drawLine(int(x), top, int(x), self.height() - 6)
            x += px_per_mm
            k += 1
        y = top
        k = 0
        while y <= self.height() - 6:
            p.setPen(QPen(QColor(major if k % 5 == 0 else minor), 1))
            p.drawLine(left, int(y), w - 6, int(y))
            y += px_per_mm
            k += 1
        p.setFont(QFont(*_SA_CANVAS_FONT))
        fm = p.fontMetrics()
        p.setPen(QPen(QColor(COL_YELLOW), 1))
        if self._when:
            p.drawText(left, 11, self._when)
        scale = "25mm/s 10mm/mV"
        p.drawText(w - 6 - fm.horizontalAdvance(scale), 11, scale)
        if self._data is None or self._data.size == 0:
            p.setPen(QPen(QColor(UI_MUTED)))
            p.drawText(self.rect(), Qt.AlignCenter, "Click a point on the RR rows or an event to see its ECG")
            p.end()
            return
        # beat labels over the first lead: class, HR / RR under it
        for t, cls, rr in self._beats:
            x = left + (t - self._start) * 25.0 * px_per_mm
            if x < left or x > w - 6:
                continue
            p.setPen(QPen(QColor(UI_TEXT), 1))
            p.drawText(int(x - fm.horizontalAdvance(cls) / 2), top - 22, cls)
            if rr:
                p.setPen(QPen(QColor(COL_YELLOW), 1))
                hr = f"{60000.0 / rr:.0f}"
                p.drawText(int(x - fm.horizontalAdvance(hr) / 2), top - 11, hr)
                ms = f"{rr:.0f}"
                p.drawText(int(x - fm.horizontalAdvance(ms) / 2), top, ms)
        # the traces
        n = self._data.shape[1]
        xs = left + (np.arange(n) / self._fs) * 25.0 * px_per_mm
        mm_px = px_per_mm * 10.0          # 10 mm per mV
        for i in range(min(12, self._data.shape[0])):
            base = top + i * self.LEAD_H + self.LEAD_H * 0.6
            p.setPen(QPen(QColor(_UT_TEXT), 1))
            p.drawText(2, int(base), self._names[i] if i < len(self._names) else f"L{i + 1}")
            ys = base - self._data[i] * mm_px
            path = QPainterPath()
            path.moveTo(xs[0], float(ys[0]))
            step = max(1, n // (plot_w * 2))
            for k in range(step, n, step):
                path.lineTo(xs[k], float(ys[k]))
            p.setRenderHint(QPainter.Antialiasing, True)        # a smooth trace
            p.setPen(QPen(QColor(COL_GREEN), 1.0))
            p.drawPath(path)
            p.setRenderHint(QPainter.Antialiasing, False)
        p.end()


# ---------------------------------------------------------------------------
# Sleep Apnea page
# ---------------------------------------------------------------------------
class _SleepApneaPage(QWidget):
    COLS = ["Index", "At", "Duration", "Min HR"]

    def __init__(self, parent=None):
        super().__init__(parent)
        self._session_dir = ""
        self._duration = 0.0
        self._screen: Optional[dict] = None
        self._events: List[dict] = []
        self._edits = load_sleep_apnea_edits(None)
        self._auto_conclusion = ""
        self._reader = None
        self._save_timer = QTimer(self)
        self._save_timer.setSingleShot(True)
        self._save_timer.setInterval(600)
        self._save_timer.timeout.connect(self._save_conclusion)
        self._build_ui()

    # -- layout ------------------------------------------------------------
    def _build_ui(self):
        root = QHBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(8)
        split = QSplitter(Qt.Horizontal)
        split.setChildrenCollapsible(False)
        split.setHandleWidth(6)

        left = QFrame()
        left.setObjectName("saLeftCard")
        left.setStyleSheet(_card_style("QFrame#saLeftCard"))
        ll = QVBoxLayout(left)
        ll.setContentsMargins(10, 10, 10, 10)
        ll.setSpacing(6)
        ttl = QLabel("Sleep Apnea")
        ttl.setStyleSheet(_card_title_style())
        ll.addWidget(ttl)
        self._hr_canvas = _SaHrTrendCanvas()
        self._hr_canvas.clicked.connect(self._on_trend_click)
        ll.addWidget(self._hr_canvas)
        self._rr_canvas = _SaRrRowsCanvas()
        self._rr_canvas.clicked.connect(self._show_ecg_at)
        self._rr_canvas.paged.connect(self._set_page)
        vsplit = QSplitter(Qt.Vertical)             # the RR rows over the ECG strip, draggable
        vsplit.setChildrenCollapsible(False)
        vsplit.setHandleWidth(6)
        vsplit.addWidget(self._rr_canvas)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setStyleSheet(f"QScrollArea{{background:{_UT_BG};border:1px solid {UI_BORDER};}}")
        self._ecg_canvas = _SaEcgCanvas()
        scroll.setWidget(self._ecg_canvas)
        scroll.setMinimumHeight(160)
        vsplit.addWidget(scroll)
        vsplit.setStretchFactor(0, 55)
        vsplit.setStretchFactor(1, 45)
        ll.addWidget(vsplit, 1)
        split.addWidget(left)

        right = QFrame()
        right.setObjectName("saRightCard")
        right.setStyleSheet(_card_style("QFrame#saRightCard"))
        rl = QVBoxLayout(right)
        rl.setContentsMargins(10, 10, 10, 10)
        rl.setSpacing(8)
        rt = QLabel("Suspected events")
        rt.setStyleSheet(_card_title_style())
        rl.addWidget(rt)
        self._status = QLabel("")
        self._status.setWordWrap(True)
        self._status.setStyleSheet(f"color:{UI_MUTED};font-size:11px;background:transparent;border:none;")
        rl.addWidget(self._status)
        self._table = QTableWidget(0, len(self.COLS))
        self._table.setHorizontalHeaderLabels(self.COLS)
        self._table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self._table.horizontalHeader().setDefaultAlignment(Qt.AlignCenter)
        self._table.setAlternatingRowColors(True)
        self._table.setShowGrid(False)
        self._table.setStyleSheet(_table_style())
        self._table.verticalHeader().setVisible(False)
        self._table.verticalHeader().setDefaultSectionSize(26)
        self._table.setEditTriggers(QTableWidget.NoEditTriggers)
        self._table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self._table.setSelectionMode(QAbstractItemView.SingleSelection)
        self._table.itemSelectionChanged.connect(self._on_row_selected)
        rl.addWidget(self._table, 1)
        row = QHBoxLayout()
        row.setSpacing(8)
        self._btn_reanalyse, self._btn_delete, self._btn_clear = QPushButton("Reanalyse"), QPushButton("Delete"), QPushButton("Clear")
        for b in (self._btn_reanalyse, self._btn_delete, self._btn_clear):
            b.setStyleSheet(_style_btn())
            b.setCursor(Qt.PointingHandCursor)
            row.addWidget(b)
        self._btn_reanalyse.setToolTip("Screen the recording again -- deleted events come back")
        self._btn_delete.setToolTip("Remove the selected event")
        self._btn_clear.setToolTip("Remove every event")
        self._btn_reanalyse.clicked.connect(self._on_reanalyse)
        self._btn_delete.clicked.connect(self._on_delete)
        self._btn_clear.clicked.connect(self._on_clear)
        rl.addLayout(row)
        # the Conclusion laid out as the HRV tab's (2026-12-09, the user:
        # "sleep apnea ka conclusion bhi yha k jaisa bnao same jaise image 2"):
        # a box with a small "Conclusion" caption over the text, "Save as
        # conclusion" right of it at the bottom; was a card title over a text
        # box that took the card's spare height, saved only as typed
        concl_row = QHBoxLayout()
        concl_row.setSpacing(8)
        concl_box = QFrame()
        concl_box.setObjectName("saConclusion")
        concl_box.setStyleSheet(f"QFrame#saConclusion{{background:{UI_PANEL_ALT};border:1px solid {UI_BORDER};"
                                f"border-radius:8px;}}")
        # its width out of the card's size hint: the splitter shares its
        # width by hint x stretch, and the text box's 256 px hint beside the
        # button widened this card from 791 to 1005 px of 1802 (the RR rows
        # and ECG narrower); it takes the row's width the button leaves
        concl_box.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        cb_l = QVBoxLayout(concl_box)
        cb_l.setContentsMargins(8, 6, 8, 8)
        cb_l.setSpacing(4)
        cap = QLabel("Conclusion")
        cap.setStyleSheet(f"color:{UI_MUTED};font-size:11px;font-weight:bold;background:transparent;border:none;")
        cb_l.addWidget(cap)
        self._conclusion = QPlainTextEdit()
        self._conclusion.setStyleSheet(f"QPlainTextEdit{{background:{UI_PANEL};color:{UI_TEXT};"
                                       f"border:1px solid {UI_BORDER};border-radius:6px;font-size:12px;padding:4px;}}")
        self._conclusion.setFixedHeight(110)
        self._conclusion.textChanged.connect(lambda: self._save_timer.start())
        cb_l.addWidget(self._conclusion)
        concl_row.addWidget(concl_box, 1)
        tbtn = QVBoxLayout()
        tbtn.setSpacing(8)
        tbtn.addStretch(1)
        self._btn_save_concl = QPushButton("Save as conclusion")
        self._btn_save_concl.setStyleSheet(_style_btn())
        self._btn_save_concl.setCursor(Qt.PointingHandCursor)
        self._btn_save_concl.setToolTip("Save the conclusion -- the report prints it on its Sleep Apnea page")
        self._btn_save_concl.clicked.connect(self._on_save_conclusion)
        tbtn.addWidget(self._btn_save_concl)
        concl_row.addLayout(tbtn)
        rl.addLayout(concl_row)
        split.addWidget(right)
        split.setStretchFactor(0, 74)
        split.setStretchFactor(1, 26)
        root.addWidget(split)

    # -- data --------------------------------------------------------------
    def set_session(self, session_dir: str, duration_sec: float):
        """The opened recording: its screening (from the saved beats), the
        doctor's edits and conclusion."""
        self._close_reader()
        self._session_dir = session_dir or ""
        self._duration = float(duration_sec or 0.0)
        self._edits = load_sleep_apnea_edits(self._session_dir)
        try:
            self._screen = sleep_apnea_screening(self._session_dir) if self._session_dir else None
        except Exception as e:
            print(f"[Sleep Apnea] Screening failed: {e}")
            self._screen = None
        if self._screen is not None and self._screen['duration_sec'] > 0:
            self._duration = float(self._screen['duration_sec'])
        start_epoch = _recording_start_time(self._session_dir) if self._session_dir else None
        hr = self._screen['hr'] if self._screen else np.zeros(0)
        self._apply_edits()
        self._hr_canvas.set_data(hr, self._events, start_epoch)
        if self._screen:
            self._rr_canvas.set_data(self._screen['times'], self._screen['classes'], self._events,
                                     self._session_dir, self._duration)
        else:
            self._rr_canvas.set_data(np.zeros(0), [], [], self._session_dir, self._duration)
        self._rr_canvas.set_page_start(0.0)
        self._rr_canvas.set_window(0.0, 0.0)
        self._hr_canvas.set_page(*self._rr_canvas.page_span())
        self._ecg_canvas.set_strip(None, 500.0, 0.0, [], [], self._session_dir)
        self._fill_table()
        self._set_conclusion_text()

    def _apply_edits(self):
        """self._events: the screening's events less the doctor's deletes
        (sa_events_after_edits, the report's too)."""
        self._events = sa_events_after_edits(self._screen, self._edits)

    def _fill_table(self):
        self._table.blockSignals(True)
        self._table.setRowCount(len(self._events))
        for i, ev in enumerate(self._events):
            at = _format_system_time(self._session_dir, ev['start']) if self._session_dir else _sec_to_hms(ev['start'])
            for c, text in enumerate((str(i + 1), at, _fmt_dur(ev['end'] - ev['start']), f"{ev['min_hr']:.0f}")):
                it = QTableWidgetItem(text)
                it.setTextAlignment(Qt.AlignCenter)
                self._table.setItem(i, c, it)
        self._table.blockSignals(False)
        self._rr_canvas.set_events(self._events)
        self._rr_canvas.set_selected(None)
        if self._screen is None:
            self._status.setText("The screening needs the recording's analysed beats (this recording is not analysed yet).")
            return
        index, hours = sa_index(self._events, self._screen['hr'])
        self._status.setText(
            f"{len(self._events)} suspected event(s)  ·  {index:.1f} / h ({sa_band(index)})  ·  "
            f"{hours:.1f} h of sinus rhythm analysed of {self._duration / 3600.0:.1f} h.  "
            f"ECG-based screening from the heart rate's cyclic variation; confirm with polysomnography.")

    def _set_conclusion_text(self):
        """The saved conclusion, else the proposed one."""
        if self._screen is not None:
            index, hours = sa_index(self._events, self._screen['hr'])
            self._auto_conclusion = sa_conclusion_text(len(self._events), index, hours)
        else:
            self._auto_conclusion = ""
        self._save_timer.stop()
        self._conclusion.blockSignals(True)
        self._conclusion.setPlainText(self._edits.get('conclusion') or self._auto_conclusion)
        self._conclusion.blockSignals(False)

    def _save_conclusion(self) -> bool:
        """The doctor's text (the proposed one is not saved as theirs: the
        report prints it anyway). True when on disk."""
        if not self._session_dir:
            return False
        text = self._conclusion.toPlainText().strip()
        self._edits['conclusion'] = '' if text == self._auto_conclusion.strip() else text
        return save_sleep_apnea_edits(self._session_dir, self._edits)

    def _on_save_conclusion(self):
        """Save as conclusion, as the HRV / ST TENDENCY tabs' button
        (2026-12-09, the user): the Conclusion saved now (as typing saves it
        after a moment) -- the report prints it on its SLEEP APNEA REPORT
        page ("Sleep Apnea Conclusion:"); the same messages
        (holter_hrv._message). That page needs the analysed recording
        (sleep_apnea_summary), the message says so before."""
        from PyQt5.QtWidgets import QMessageBox
        from .holter_hrv import _message
        if not self._conclusion.toPlainText().strip():
            _message(self, "Save as conclusion", "Write the conclusion first.")
            return
        if not self._session_dir:
            _message(self, "Save as conclusion", "Open a recording first.")
            return
        self._save_timer.stop()
        if self._save_conclusion():
            _message(self, "Save as conclusion",
                     "Conclusion saved. The report prints it on the Sleep Apnea page." if self._screen is not None
                     else "Conclusion saved. The report prints it on the Sleep Apnea page once the recording "
                          "is analysed.")
        else:
            _message(self, "Save as conclusion", f"Could not save the conclusion ({_SA_EVENTS_FILE}).",
                     QMessageBox.Warning)

    # -- buttons -----------------------------------------------------------
    def _on_reanalyse(self):
        if not self._session_dir:
            return
        self._edits['deleted'], self._edits['deleted_surge'], self._edits['cleared'] = [], [], False
        save_sleep_apnea_edits(self._session_dir, self._edits)
        self.set_session(self._session_dir, self._duration)

    def _on_delete(self):
        row = self._table.currentRow()
        if row < 0 or row >= len(self._events):
            return
        self._edits.setdefault('deleted_surge', []).append(float(self._events[row]['end']))
        save_sleep_apnea_edits(self._session_dir, self._edits)
        self._apply_edits()
        self._fill_table()
        self._hr_canvas.set_data(self._screen['hr'] if self._screen else np.zeros(0), self._events,
                                 _recording_start_time(self._session_dir) if self._session_dir else None)
        self._set_conclusion_text()

    def _on_clear(self):
        if not self._events:
            return
        self._edits['cleared'] = True
        save_sleep_apnea_edits(self._session_dir, self._edits)
        self._apply_edits()
        self._fill_table()
        self._hr_canvas.set_data(self._screen['hr'] if self._screen else np.zeros(0), self._events,
                                 _recording_start_time(self._session_dir) if self._session_dir else None)
        self._set_conclusion_text()

    # -- navigation --------------------------------------------------------
    def _on_row_selected(self):
        row = self._table.currentRow()
        if row < 0 or row >= len(self._events):
            return
        ev = self._events[row]
        self._rr_canvas.set_selected(ev)
        page = self._rr_canvas.ROWS * self._rr_canvas.ROW_SEC
        a, _ = self._rr_canvas.page_span()
        if not (a <= ev['start'] < a + page):
            self._set_page(ev['start'] - (ev['start'] % self._rr_canvas.ROW_SEC))
        self._show_ecg_at(ev['start'] + 5.0)

    def _on_trend_click(self, sec: float):
        self._set_page(sec - (sec % self._rr_canvas.ROW_SEC))

    def _set_page(self, start: float):
        self._rr_canvas.set_page_start(start)
        self._hr_canvas.set_page(*self._rr_canvas.page_span())

    def _close_reader(self):
        if self._reader is not None:
            try:
                self._reader.close()
            except Exception:
                pass
            self._reader = None

    def _show_ecg_at(self, centre: float):
        """The 10 s of the recording around `centre` on the 12 leads."""
        if not self._session_dir:
            return
        half = self._ecg_canvas.STRIP_SEC / 2.0
        start = max(0.0, min(max(0.0, self._duration - 2 * half), centre - half))
        end = start + 2 * half
        try:
            if self._reader is None:
                from ..file_format import ECGHFileReader
                self._reader = ECGHFileReader(os.path.join(self._session_dir, 'recording.ecgh'))
            rd = self._reader
            fs = float(rd.fs or 500)
            pad = 2.0
            a = max(0.0, start - pad)
            raw = rd.read_range(a, end + pad)
            lead_in = int(round((start - a) * fs))
            n = int(round(2 * half * fs))
            from .holter_widgets import _display_filtered
            from ..ischemia_detection import _SCREEN_ADC_PER_MV
            data = np.vstack([_display_filtered(raw[i], fs, lead_in, n) / _SCREEN_ADC_PER_MV
                              for i in range(raw.shape[0])]) if raw.shape[1] > lead_in else None
            names = list(getattr(rd, 'lead_names', []) or [])
        except Exception as e:
            print(f"[Sleep Apnea] Could not read the ECG: {e}")
            data, names, fs = None, [], 500.0
        beats = []
        if self._screen is not None:
            t = self._screen['times']
            cls = self._screen['classes']
            lo, hi = int(np.searchsorted(t, start)), int(np.searchsorted(t, end))
            for k in range(lo, hi):
                rr = (t[k] - t[k - 1]) * 1000.0 if k > 0 else None
                beats.append((float(t[k]), _beat_letter(cls[k]), rr))
        self._ecg_canvas.set_strip(data, fs, start, names, beats, self._session_dir)
        self._rr_canvas.set_window(start, end)


# ---------------------------------------------------------------------------
# QT Dispersion page (2026-12-07, the user, after a clinical Holter's screen;
# the measurement: ecg.holter.qt_dispersion)
# ---------------------------------------------------------------------------
# histogram bins and the figures' limits: ecg.holter.qt_dispersion (QT_HIST /
# QTD_HIST, QT_LIMITS / QTD_NORMAL / QTD_LIMITS, share_rows) -- the report's
# QT REPORT page uses the same
_QT_HR_BANDS = (("All", None, None), ("< 60 bpm", None, 60.0), ("60~100 bpm", 60.0, 100.0), ("> 100 bpm", 100.0, None))
# the look (2026-12-09, the user: the clinical Holter's colours, see _UT_BG):
# steel blue bars, lighter at the top, edged dark blue (were grey, as the
# Histogram tab's); the trend's heart rate plot dark grey framed cyan
_QT_BAR = ("#5F89B6", "#3B5D85")        # the bars' fill, top to bottom
_QT_BAR_EDGE = "#27348F"
_QT_TRACE = COL_YELLOW
_QT_CURSOR = _UT_CYAN
_QT_HR_ROW_BG = "#262626"
_QT_FIG_STYLE = (f"QLabel{{color:{_UT_TEXT};font-size:11px;background:{_UT_BG};"
                 f"border:1px solid #5A6270;border-radius:8px;padding:6px 12px;}}")


def _combo_style() -> str:
    return (f"QComboBox{{background:{UI_PANEL_ALT};color:{UI_TEXT};border:1px solid {UI_BORDER};"
            f"padding:3px 8px;border-radius:6px;font-size:11px;min-width:96px;}}"
            f"QComboBox:hover{{border:1px solid {UI_ACCENT};}}"
            f"QComboBox QAbstractItemView{{background:{UI_PANEL};color:{UI_TEXT};border:1px solid {UI_BORDER};"
            f"selection-background-color:#1E3A5F;selection-color:{UI_TEXT};outline:0;}}")


def _day_time(session_dir: str, sec: float, with_date: bool = False) -> str:
    """'D1 11:44:00': the recording's day number and the system time
    ('D1 2026-09-28 11:44:00' with the date: the Sleep Apnea ECG strip's head
    line, as the clinical Holter's)."""
    start = _recording_start_time(session_dir) if session_dir else None
    if not start:
        return _sec_to_hms(sec)
    d0 = datetime.fromtimestamp(start).date()
    d = datetime.fromtimestamp(start + sec)
    return f"D{(d.date() - d0).days + 1} {d.strftime('%Y-%m-%d %H:%M:%S' if with_date else '%H:%M:%S')}"


class _QtHistCanvas(QWidget):
    """One histogram: the count of frames per bin, the count over each bar,
    the bin edges under it ("lo-" / "hi+" at the ends), dashed count lines,
    the count axis ticked."""

    def __init__(self, title: str, spec: Tuple[float, float, int], parent=None):
        super().__init__(parent)
        self._title = title
        self._spec = spec
        self._counts = [0] * spec[2]
        self.setMinimumHeight(150)
        self.setStyleSheet(f"background:{_UT_BG};border:none;")

    def set_values(self, values):
        from ..qt_dispersion import hist_counts
        self._counts = hist_counts(values, self._spec)
        self.update()

    def set_title(self, title: str):
        self._title = title
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(_UT_BG))
        font = QFont(*_SA_CANVAS_FONT)
        title_font = QFont(font)
        title_font.setBold(True)
        p.setFont(title_font)
        r = self.rect().adjusted(40, 20, -14, -20)
        p.setPen(QPen(QColor(_UT_TEXT), 1))
        p.drawText(self.rect().adjusted(0, 3, 0, 0), Qt.AlignHCenter | Qt.AlignTop, self._title)
        p.setFont(font)
        fm = p.fontMetrics()
        lo, step, n = self._spec
        top = max(self._counts) if self._counts else 0
        # count axis: 4 steps of a round size, ticked
        unit = next((u for u in (1, 2, 5, 10, 20, 25, 50, 100, 200, 250, 500, 1000, 2000, 2500, 5000, 10000)
                     if top <= 4 * u), 25000)
        y_max = 4 * unit
        for k in range(5):
            y = int(r.bottom() - k / 4.0 * r.height())
            if k:
                p.setPen(QPen(_UT_GRID, 1, Qt.DashLine))
                p.drawLine(r.left() + 1, y, r.right(), y)
            p.setPen(QPen(QColor(_SA_AXIS_COLOR), 1))
            p.drawLine(r.left() - 4, y, r.left(), y)
            label = str(k * unit)
            p.drawText(r.left() - 7 - fm.horizontalAdvance(label), y + 4, label)
        p.drawLine(r.left(), r.top(), r.left(), r.bottom())
        bar_w = r.width() / float(n)
        p.setPen(QPen(QColor(_QT_BAR_EDGE), 1))
        for i, c in enumerate(self._counts):
            if c > 0:
                h = c / float(y_max) * r.height()
                bar = QRectF(r.left() + i * bar_w + 1, r.bottom() - h, bar_w - 2, h)
                grad = QLinearGradient(bar.topLeft(), bar.bottomLeft())
                grad.setColorAt(0.0, QColor(_QT_BAR[0]))
                grad.setColorAt(1.0, QColor(_QT_BAR[1]))
                p.setBrush(QBrush(grad))
                p.drawRect(bar)
        p.setBrush(Qt.NoBrush)
        p.setPen(QPen(QColor(_UT_TEXT), 1))
        for i, c in enumerate(self._counts):
            if c > 0:
                h = c / float(y_max) * r.height()
                txt = str(c)
                x0 = r.left() + i * bar_w
                p.drawText(int(x0 + bar_w / 2 - fm.horizontalAdvance(txt) / 2), int(r.bottom() - h - 3), txt)
        p.setPen(QPen(QColor(_SA_AXIS_COLOR), 1))
        p.drawLine(r.left(), r.bottom(), r.right(), r.bottom())
        for k in range(n + 1):
            v = lo + k * step
            label = f"{v:.0f}-" if k == 0 else f"{v:.0f}+" if k == n else f"{v:.0f}"
            x = r.left() + k * bar_w
            p.drawLine(int(x), r.bottom(), int(x), r.bottom() + 3)
            p.drawText(int(x - fm.horizontalAdvance(label) / 2), r.bottom() + 15, label)
        p.end()


class _QtTrendCanvas(QWidget):
    """The whole recording, frame by frame: heart rate, QT, QTc, QTd and QTcd
    rows on one time axis (the heart rate's row dark grey, framed cyan; dotted
    grid lines); the selected frame marked. A click selects the frame
    there."""
    clicked = pyqtSignal(float)
    ROWS = (('HR', 'bpm', 200.0), ('QT', 'ms', 600.0), ('QTc', 'ms', 600.0), ('QTd', 'ms', 200.0),
            ('QTcd', 'ms', 200.0))
    LEFT = 66

    def __init__(self, parent=None):
        super().__init__(parent)
        self._t = np.zeros(0)
        self._series: Dict[str, np.ndarray] = {}
        self._labels: Dict[str, str] = {}
        self._duration = 0.0
        self._start_epoch: Optional[float] = None
        self._cursor: Optional[float] = None
        self.setMinimumHeight(300)
        self.setCursor(Qt.PointingHandCursor)
        self.setStyleSheet(f"background:{_UT_BG};border:none;")

    def set_data(self, t: np.ndarray, series: Dict[str, np.ndarray], labels: Dict[str, str], duration: float,
                 start_epoch: Optional[float]):
        self._t, self._series, self._labels = np.asarray(t, dtype=float), series, labels
        self._duration, self._start_epoch = float(duration), start_epoch
        self.update()

    def set_cursor(self, sec: Optional[float]):
        self._cursor = sec
        self.update()

    def _plot_rect(self):
        return self.rect().adjusted(self.LEFT, 6, -12, -22)

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton and self._duration > 0:
            r = self._plot_rect()
            frac = (event.pos().x() - r.left()) / max(1, r.width())
            self.clicked.emit(max(0.0, min(1.0, frac)) * self._duration)
        super().mousePressEvent(event)

    def paintEvent(self, event):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(_UT_BG))
        p.setFont(QFont(*_SA_CANVAS_FONT))
        fm = p.fontMetrics()
        r = self._plot_rect()
        dur = max(1.0, self._duration)
        row_h = r.height() / float(len(self.ROWS))

        def px(sec):
            return r.left() + sec / dur * r.width()

        axis = _time_axis_labels(self._start_epoch, self._duration) if self._duration > 0 else []
        hr_box = None
        for i, (name, unit, top) in enumerate(self.ROWS):
            y0 = r.top() + i * row_h
            y1 = y0 + row_h

            def py(v, y0=y0, top=top):
                return y0 + row_h - 4 - min(1.0, max(0.0, v / top)) * (row_h - 10)

            box = QRectF(r.left(), y0, r.width(), row_h)
            if name == 'HR':
                hr_box = box
                p.fillRect(box, QColor(_QT_HR_ROW_BG))
            p.setPen(QPen(_UT_FRAME, 1))
            p.drawRect(box)
            for v in (0.0, top / 2.0, top):
                y = py(v)
                p.setPen(QPen(_UT_GRID, 1, Qt.DotLine))
                p.drawLine(QPointF(r.left(), y), QPointF(r.right(), y))
                p.setPen(QPen(QColor(_SA_AXIS_COLOR), 1))
                p.drawLine(QPointF(r.left() - 3, y), QPointF(r.left(), y))
                s = f"{v:.0f}"
                p.drawText(int(r.left() - 5 - fm.horizontalAdvance(s)), int(y + 4), s)
            for sec, _label in axis:
                x = px(sec)
                p.setPen(QPen(_UT_GRID, 1, Qt.DotLine))
                p.drawLine(QPointF(x, y0), QPointF(x, y1))
            p.setPen(QPen(QColor(_UT_TEXT), 1))
            lines = [name, unit] + ([self._labels[name]] if self._labels.get(name) else [])
            ty = y0 + row_h / 2 - (len(lines) - 1) * 6
            for k, text in enumerate(lines):
                p.drawText(4, int(ty + k * 12 + 4), text)
            self._draw_series(p, self._series.get(name), px, py, r, QColor(COL_GREEN if name == 'HR' else _QT_TRACE))
        if hr_box is not None:
            p.setPen(QPen(QColor(_UT_CYAN), 1))
            p.drawRect(hr_box)
        p.setPen(QPen(QColor(_SA_AXIS_COLOR), 1))
        for sec, label in axis:
            x = px(sec)
            p.drawLine(QPointF(x, r.bottom()), QPointF(x, r.bottom() + 4))
            p.drawText(int(x - fm.horizontalAdvance(label) / 2), r.bottom() + 15, label)
        if self._t.size == 0:
            p.setPen(QPen(QColor(UI_MUTED)))
            p.drawText(r, Qt.AlignCenter, "No QT measured")
        if self._cursor is not None and self._duration > 0:
            p.setPen(QPen(QColor(_QT_CURSOR), 1))
            x = int(round(px(self._cursor)))
            p.drawLine(x, r.top(), x, r.bottom())
        p.end()

    def _draw_series(self, p: QPainter, y: Optional[np.ndarray], px, py, r, color: QColor):
        """Frames as points joined where they follow each other; with more
        frames than pixels, each pixel column's min - max."""
        if y is None or self._t.size == 0:
            return
        ok = ~np.isnan(y)
        if not ok.any():
            return
        p.setPen(QPen(color, 1))
        t, v = self._t[ok], y[ok]
        if t.size <= r.width():
            step = float(np.median(np.diff(self._t))) if self._t.size > 1 else 10.0
            prev = None
            for ti, vi in zip(t, v):
                pt = QPointF(px(ti + step / 2.0), py(vi))
                if prev is not None and ti - prev[0] <= step * 1.5:
                    p.drawLine(prev[1], pt)
                else:
                    p.drawPoint(pt)
                prev = (ti, pt)
            return
        cols = np.clip(((t / max(1.0, self._duration)) * r.width()).astype(int), 0, r.width() - 1)
        lo = np.full(r.width(), np.inf)
        hi = np.full(r.width(), -np.inf)
        np.minimum.at(lo, cols, v)
        np.maximum.at(hi, cols, v)
        for c in np.flatnonzero(np.isfinite(lo)):
            x = r.left() + float(c)
            p.drawLine(QPointF(x, py(hi[c])), QPointF(x, py(lo[c]) + 0.5))


class _QtBeatCanvas(QWidget):
    """The selected frame's median beat of each lead (limb leads left, chest
    leads right, one scale for all), the QRS onset and each lead's T end
    marked, the lead's QT beside its name ('--' where it was not measured)."""
    PRE_MS, POST_MS = 200.0, 650.0

    def __init__(self, parent=None):
        super().__init__(parent)
        self._beat: Optional[dict] = None
        self._message = "Click the trend to see a frame's median beats"
        self.setMinimumHeight(420)
        self.setStyleSheet(f"background:{_UT_BG};border:none;")

    def set_beat(self, beat: Optional[dict], message: str = ""):
        self._beat, self._message = beat, message
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(_UT_BG))
        p.setFont(QFont(*_SA_CANVAS_FONT))
        b = self._beat
        if not b or b.get('median') is None:
            p.setPen(QPen(QColor(UI_MUTED)))
            p.drawText(self.rect().adjusted(8, 8, -8, -8), Qt.AlignCenter | Qt.TextWordWrap, self._message)
            p.end()
            return
        fs, r_idx, names = float(b['fs']), int(b['r']), list(b['leads'])
        med = np.asarray(b['median'], dtype=float) / float(b['adc_per_mv'])
        lo = max(0, r_idx - int(self.PRE_MS / 1000.0 * fs))
        hi = min(med.shape[1], r_idx + int(self.POST_MS / 1000.0 * fs))
        onset = int(b['onset'])
        base_lo, base_hi = max(0, onset - int(0.04 * fs)), max(1, onset - int(0.01 * fs))
        seg = med[:, lo:hi] - np.median(med[:, base_lo:base_hi], axis=1)[:, None]
        span = float(np.max(np.abs(seg))) if seg.size else 1.0
        cols, rows = 2, 6
        cw, ch = self.width() / float(cols), self.height() / float(rows)
        for i in range(min(len(names), seg.shape[0], cols * rows)):
            cx, cy = (i // rows) * cw, (i % rows) * ch
            cell = QRectF(cx + 4, cy + 2, cw - 8, ch - 4)
            p.setPen(QPen(_UT_FRAME, 1))
            p.drawRect(cell)
            plot = cell.adjusted(4, 14, -4, -4)
            mid = plot.center().y()
            scale = (plot.height() / 2.0) / max(span, 1e-6)

            def xs(k, plot=plot):
                return plot.left() + (k - lo) / float(max(1, hi - lo)) * plot.width()

            p.setPen(QPen(_UT_GRID, 1, Qt.DotLine))
            p.drawLine(QPointF(plot.left(), mid), QPointF(plot.right(), mid))
            # whole pixels: a line between two pixels showed half its colour (yellow read grey)
            p.setPen(QPen(QColor(UI_ACCENT), 1))
            p.drawLine(int(round(xs(onset))), int(plot.top()), int(round(xs(onset))), int(plot.bottom()))
            te = b['t_end'][i] if i < len(b.get('t_end') or []) else None
            if te is not None:
                p.setPen(QPen(QColor(COL_YELLOW), 1))
                p.drawLine(int(round(xs(te))), int(plot.top()), int(round(xs(te))), int(plot.bottom()))
            path = QPainterPath()
            ys = mid - seg[i] * scale
            path.moveTo(xs(lo), float(ys[0]))
            for k in range(1, seg.shape[1]):
                path.lineTo(xs(lo + k), float(ys[k]))
            p.setRenderHint(QPainter.Antialiasing, True)        # a smooth trace; the lines above stay sharp
            p.setPen(QPen(QColor(COL_GREEN), 1))
            p.drawPath(path)
            p.setRenderHint(QPainter.Antialiasing, False)
            p.setPen(QPen(QColor(_UT_TEXT), 1))
            p.drawText(int(cell.left() + 4), int(cell.top() + 12), names[i])
            qt = b['qt'][i] if i < len(b['qt']) else None
            text = f"QT {qt:.0f}" if qt is not None else "--"
            p.setPen(QPen(QColor(COL_YELLOW if qt is not None else UI_MUTED), 1))
            p.drawText(int(cell.right() - 4 - p.fontMetrics().horizontalAdvance(text)), int(cell.top() + 12), text)
        p.end()


class _QtProgressDialog(_TrendProgressDialog):
    """The popup while a recording's QT is measured the first time
    (2026-12-08, the user): up as soon as UTILITIES opens on the QT Dispersion
    page with no saved measurement, gone by itself when the measuring ends
    -- no OK to click, the page then shows the result. ST TENDENCY's
    progress popup (holter_st._TrendProgressDialog: the app's dark style,
    the bar with "N of M frames of 10 s (x%)", the seconds gone). It only
    informs (the user, 2026-12-08: no "Run in background" button): no
    button, Esc does nothing -- it closes when the measuring ends."""

    def __init__(self, parent):
        super().__init__(parent, "Every 10 s frame of the recording: the median beats of the 12 leads and "
                                 "each lead's QT (T end by the tangent method). Measured once, then kept "
                                 "for the recording.")
        self._title.setText("Measuring the QT of the 12 leads")
        self._btn.hide()

    def keyPressEvent(self, event):
        if event.key() == Qt.Key_Escape:
            return                      # only information: it closes by itself
        super().keyPressEvent(event)


class _QtDispersionPage(QWidget):
    """QT / QTc / QT dispersion of the recording (qt_dispersion): the four
    histograms with their figures, the trends over the recording, a frame's
    12 median beats with the T ends. Leads (the average of the measured
    leads or one lead), heart-rate band and QTc formula are chosen at the
    top; the band picks the frames of the histograms and figures (the
    trends show every frame). A frame in Atrial Flutter has no QT
    (_apply_rhythms), nor one whose signal can't be read (qt_dispersion.
    WHY_UNREADABLE)."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._session_dir = ""
        self._duration = 0.0
        self._result: Optional[dict] = None     # _raw with the Atrial Flutter frames left without QT
        self._raw: Optional[dict] = None        # qt_dispersion's result as measured (cached)
        self._pending = False           # the recording's QT is to be measured when the page is shown
        self._loading_path = ""
        self._progress: Optional[_QtProgressDialog] = None    # up while the QT is measured
        self._progress_total = 0        # its frames of 10 s
        self._selected: Optional[float] = None
        self._build_ui()

    # -- layout ------------------------------------------------------------
    def _build_ui(self):
        root = QHBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(8)
        split = QSplitter(Qt.Horizontal)
        split.setChildrenCollapsible(False)
        split.setHandleWidth(6)

        left = QFrame()
        left.setObjectName("qtdLeftCard")
        left.setStyleSheet(_card_style("QFrame#qtdLeftCard"))
        ll = QVBoxLayout(left)
        ll.setContentsMargins(10, 10, 10, 10)
        ll.setSpacing(6)
        head = QHBoxLayout()
        head.setSpacing(8)
        ttl = QLabel("QT Dispersion")
        ttl.setStyleSheet(_card_title_style())
        head.addWidget(ttl)
        head.addStretch(1)
        self._ch_combo, self._hr_combo, self._formula_combo = QComboBox(), QComboBox(), QComboBox()
        self._ch_combo.addItem("Average")
        for text, _a, _b in _QT_HR_BANDS:
            self._hr_combo.addItem(text)
        from ..qt_dispersion import FORMULAS
        self._formula_combo.addItems(list(FORMULAS))
        for label, combo, tip in (
                ("Analysis leads", self._ch_combo, "Average: the mean QT of the measured leads; or one lead"),
                ("Analysis HR", self._hr_combo, "The frames of the histograms and figures, by their heart rate"),
                ("QTc formula", self._formula_combo, "Bazett QT/RR^0.5, Fridericia QT/RR^(1/3), "
                                                     "Framingham QT+154(1-RR), Hodges QT+1.75(HR-60)")):
            lab = QLabel(label)
            lab.setStyleSheet(f"color:{UI_MUTED};font-size:11px;background:transparent;border:none;")
            combo.setStyleSheet(_combo_style())
            combo.setCursor(Qt.PointingHandCursor)
            combo.setToolTip(tip)
            combo.currentIndexChanged.connect(lambda _i: self._refresh())
            head.addWidget(lab)
            head.addWidget(combo)
        ll.addLayout(head)
        self._status = QLabel("")
        self._status.setWordWrap(True)
        self._status.setStyleSheet(f"color:{UI_MUTED};font-size:11px;background:transparent;border:none;")
        ll.addWidget(self._status)

        grid_w = QWidget()
        grid_w.setStyleSheet("background:transparent;")
        grid = QGridLayout(grid_w)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(6)
        grid.setVerticalSpacing(6)
        from ..qt_dispersion import QT_HIST, QTD_HIST
        self._hists, self._figs = {}, {}
        for row, col, key, spec in ((0, 0, 'qt', QT_HIST), (0, 2, 'qtc', QT_HIST),
                                    (1, 0, 'qtd', QTD_HIST), (1, 2, 'qtcd', QTD_HIST)):
            h = _QtHistCanvas("", spec)
            fig = QLabel("")
            fig.setTextFormat(Qt.RichText)
            fig.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
            fig.setFixedWidth(200)
            fig.setStyleSheet(_QT_FIG_STYLE)
            fig.linkActivated.connect(lambda href: self._select(float(href)))
            self._hists[key], self._figs[key] = h, fig
            grid.addWidget(h, row, col)
            grid.addWidget(fig, row, col + 1)
        grid.setColumnStretch(0, 1)
        grid.setColumnStretch(2, 1)

        self._trend = _QtTrendCanvas()
        self._trend.clicked.connect(self._select)
        vsplit = QSplitter(Qt.Vertical)
        vsplit.setChildrenCollapsible(False)
        vsplit.setHandleWidth(6)
        vsplit.addWidget(grid_w)
        vsplit.addWidget(self._trend)
        vsplit.setStretchFactor(0, 45)
        vsplit.setStretchFactor(1, 55)
        ll.addWidget(vsplit, 1)
        split.addWidget(left)

        right = QFrame()
        right.setObjectName("qtdRightCard")
        right.setStyleSheet(_card_style("QFrame#qtdRightCard"))
        right.setMinimumWidth(380)          # two columns of median beats, a lead's name and QT over each
        rl = QVBoxLayout(right)
        rl.setContentsMargins(10, 10, 10, 10)
        rl.setSpacing(6)
        rt = QLabel("Median beats")
        rt.setStyleSheet(_card_title_style())
        rl.addWidget(rt)
        self._beat_info = QLabel("")
        self._beat_info.setWordWrap(True)
        self._beat_info.setStyleSheet(f"color:{UI_TEXT};font-size:11px;background:transparent;border:none;")
        rl.addWidget(self._beat_info)
        self._beat = _QtBeatCanvas()
        rl.addWidget(self._beat, 1)
        split.addWidget(right)
        split.setStretchFactor(0, 76)
        split.setStretchFactor(1, 24)
        root.addWidget(split)

    # -- data --------------------------------------------------------------
    def set_session(self, session_dir: str, duration_sec: float):
        """The opened recording; its QT is measured (or read from its cache)
        when the page is shown."""
        self._close_progress()
        self._session_dir = session_dir or ""
        self._duration = float(duration_sec or 0.0)
        self._result = None
        self._raw = None
        self._selected = None
        self._beat.set_beat(None, "Click the trend to see a frame's median beats")
        self._beat_info.setText("")
        self._trend.set_cursor(None)
        self._pending = bool(self._session_dir)
        self._refresh()
        if self._pending and self.isVisible():
            self._load()

    def showEvent(self, event):
        super().showEvent(event)
        if self._pending:
            self._load()
        elif self._raw is not None and self._apply_rhythms():
            self._refresh()             # a Flutter segment added / changed / deleted meanwhile

    def _path(self) -> str:
        return os.path.join(self._session_dir, 'recording.ecgh') if self._session_dir else ""

    def _apply_rhythms(self) -> bool:
        """self._result: the measured frames with those in an Atrial Flutter
        segment (auto or manual, the button clicked or not) left without QT
        -- the F waves hide the T end (qt_dispersion.rhythm_frames,
        pqrst_measure.NO_QT_RHYTHMS; 2026-12-08). True when that changed
        the frames shown."""
        from ..qt_dispersion import rhythm_frames
        from ..pqrst_measure import NO_QT_RHYTHMS
        from ..auto_segment_edits import rhythm_spans
        if self._raw is None:
            return False
        frames = rhythm_frames(self._raw.get('frames') or [], rhythm_spans(self._session_dir, NO_QT_RHYTHMS))
        old = (self._result or {}).get('frames')
        self._result = dict(self._raw, frames=frames)
        return old != frames

    def _load(self):
        path = self._path()
        self._pending = False
        if not path or not os.path.exists(path):
            self._status.setText("No recording file.")
            return
        from ..qt_dispersion import get_cached_qt_dispersion, qt_dispersion_async
        self._loading_path = path
        self._status.setText("Measuring the QT of the 12 leads ...")
        if get_cached_qt_dispersion(path) is None:
            self._show_progress()        # not measured yet: the popup until it is
        qt_dispersion_async(path, lambda res, p=path: self._on_done(p, res),
                            lambda frac, p=path: self._on_progress(p, frac))

    def _on_progress(self, path: str, frac: float):
        if path == self._loading_path and self._result is None:
            self._status.setText(f"Measuring the QT of the 12 leads ... {frac * 100:.0f} %")
            if self._progress is not None:
                total = max(1, self._progress_total)
                self._progress.set_progress(min(total, int(round(frac * total))), total)

    def _show_progress(self):
        from ..ischemia_detection import _chunks
        self._close_progress()
        self._progress_total = sum(1 for _ in _chunks(self._duration))     # the frames measured
        dlg = _QtProgressDialog(self)
        dlg.finished.connect(lambda _r=0, d=dlg: setattr(self, '_progress', None) if self._progress is d else None)
        self._progress = dlg
        dlg.show()

    def _close_progress(self):
        dlg, self._progress = self._progress, None
        if dlg is not None:
            dlg.close()

    def _on_done(self, path: str, result: dict):
        if path != self._path():
            return                      # another recording was opened meanwhile
        self._raw = result
        self._apply_rhythms()
        names = list(result.get('leads') or [])
        self._ch_combo.blockSignals(True)
        current = self._ch_combo.currentText()
        self._ch_combo.clear()
        self._ch_combo.addItem("Average")
        self._ch_combo.addItems(names)
        self._ch_combo.setCurrentIndex(max(0, self._ch_combo.findText(current)))
        self._ch_combo.blockSignals(False)
        frames = result.get('frames') or []
        if frames:
            self._duration = max(self._duration, float(frames[-1][1]))
        self._refresh()
        # the frame with the largest QT dispersion is shown first (else the longest QT)
        best = self._extreme('qtd')
        if best is None:
            best = self._extreme('qt')
        if best is not None:
            self._select(best)
        self._close_progress()          # by itself, no OK (the page shows the result now)

    # -- figures -----------------------------------------------------------
    def _values(self, in_band: bool = True):
        """[(frame, its values)] of the measured frames (in the chosen heart
        rate band when in_band)."""
        from ..qt_dispersion import frame_values
        if not self._result:
            return []
        ch = self._ch_combo.currentIndex() - 1
        formula = self._formula_combo.currentText() or 'Bazett'
        _name, lo, hi = _QT_HR_BANDS[max(0, self._hr_combo.currentIndex())]
        out = []
        for f in self._result.get('frames') or []:
            v = frame_values(f, None if ch < 0 else ch, formula)
            if v is None:
                continue
            if in_band and ((lo is not None and v['hr'] < lo) or (hi is not None and v['hr'] >= hi)):
                continue
            out.append((f, v))
        return out

    def _extreme(self, key: str) -> Optional[float]:
        """The start of the frame with the largest `key` in the band."""
        vals = [(v[key], float(f[0])) for f, v in self._values() if v.get(key) is not None]
        return max(vals)[1] if vals else None

    def _fig_text(self, key: str, label: str, vals) -> str:
        """The figures box of one histogram: the share rows
        (qt_dispersion.share_rows), mean, max / min with their time (a link:
        a click shows that frame)."""
        from ..qt_dispersion import share_rows
        if not vals:
            return f"<span style='color:{UI_MUTED}'>No {label} in the chosen frames</span>"
        x = np.array([v for v, _t in vals], dtype=float)
        rows = [f"{text.replace('<', '&lt;').replace('>', '&gt;')}: {pct:.2f}%"
                for text, pct in share_rows(x, key)]
        hi_v, hi_t = max(vals)
        lo_v, lo_t = min(vals)
        link = f"color:{_QT_CURSOR};text-decoration:none"
        rows += [f"Mean {label}: {float(np.mean(x)):.0f} ms",
                 f"Max {label}: {hi_v:.0f} ms <a style='{link}' href='{hi_t}'>@{_day_time(self._session_dir, hi_t)}</a>",
                 f"Min {label}: {lo_v:.0f} ms <a style='{link}' href='{lo_t}'>@{_day_time(self._session_dir, lo_t)}</a>"]
        return "<br><br>".join(rows)

    def _refresh(self):
        formula = self._formula_combo.currentText() or 'Bazett'
        channel = self._ch_combo.currentText() or 'Average'
        for key, title in (('qt', f"QT histogram ({channel})"), ('qtc', f"QTc histogram ({channel}, {formula})"),
                           ('qtd', "QT dispersion histogram (QTd)"),
                           ('qtcd', f"QTc dispersion histogram (QTcd, {formula})")):
            self._hists[key].set_title(title)
        start_epoch = _recording_start_time(self._session_dir) if self._session_dir else None
        if not self._result:
            for h in self._hists.values():
                h.set_values([])
            for f in self._figs.values():
                f.setText("")
            self._trend.set_data(np.zeros(0), {}, {}, self._duration, start_epoch)
            if not self._session_dir:
                self._status.setText("")
            return
        band = self._values()
        for key, label in (('qt', 'QT'), ('qtc', 'QTc'), ('qtd', 'QTd'), ('qtcd', 'QTcd')):
            vals = [(v[key], float(f[0])) for f, v in band if v.get(key) is not None]
            self._hists[key].set_values([v for v, _t in vals])
            self._figs[key].setText(self._fig_text(key, label, vals))
        # trends: every measured frame (the heart rate band does not apply)
        from ..qt_dispersion import frame_values
        frames = self._result.get('frames') or []
        t = np.array([float(f[0]) for f in frames], dtype=float)
        ch = self._ch_combo.currentIndex() - 1
        series = {k: np.full(t.size, np.nan) for k in ('HR', 'QT', 'QTc', 'QTd', 'QTcd')}
        for i, f in enumerate(frames):
            if f[2]:
                series['HR'][i] = float(f[2])
            v = frame_values(f, None if ch < 0 else ch, formula)
            if v is None:
                continue
            series['QT'][i], series['QTc'][i] = v['qt'], v['qtc']
            if v['qtd'] is not None:
                series['QTd'][i], series['QTcd'][i] = v['qtd'], v['qtcd']
        self._trend.set_data(t, series, {'QT': channel, 'QTc': channel, 'QTcd': formula}, self._duration,
                             start_epoch)
        measured = int(np.sum(~np.isnan(series['QTd'])))
        with_qt = int(np.sum(~np.isnan(series['QT'])))
        why: Dict[str, int] = {}
        for f in frames:
            if f[6]:
                why[f[6]] = why.get(f[6], 0) + 1
        skipped = ", ".join(f"{k} {n}" for k, n in sorted(why.items(), key=lambda kv: -kv[1]))
        self._status.setText(
            f"QT ({channel}) in {with_qt} and QT dispersion in {measured} of {len(frames)} frames of 10 s "
            f"({measured * 10.0 / 3600.0:.1f} h of {self._duration / 3600.0:.1f} h); {len(band)} frame(s) in the "
            f"chosen heart rate band." + (f"  No QT dispersion: {skipped}." if skipped else ""))
        if self._selected is not None:
            self._show_info()

    # -- the selected frame ------------------------------------------------
    def _select(self, sec: float):
        """The frame holding `sec`: its median beats with the T ends, its
        figures."""
        frames = (self._result or {}).get('frames') or []
        if not frames:
            return
        starts = np.array([float(f[0]) for f in frames], dtype=float)
        i = int(max(0, min(len(frames) - 1, np.searchsorted(starts, float(sec), side='right') - 1)))
        f = frames[i]
        self._selected = float(f[0])
        self._trend.set_cursor((float(f[0]) + float(f[1])) / 2.0)
        try:
            from ..qt_dispersion import WHY_RHYTHM, WHY_UNREADABLE, frame_beat
            beat = frame_beat(self._path(), float(f[0]), float(f[1]))
            if beat is not None and str(f[6]).startswith((WHY_RHYTHM, WHY_UNREADABLE)):
                # an Atrial Flutter frame (T end on an F wave) or one whose
                # signal can't be read: the beats, no T end / QT
                n = len(beat.get('qt') or [])
                beat['qt'] = [None] * n
                if beat.get('t_end') is not None:
                    beat['t_end'] = [None] * len(beat['t_end'])
        except Exception as e:
            print(f"[QT Dispersion] Could not read the frame: {e}")
            beat = None
        msg = "This frame could not be read" if beat is None else \
            f"No median beat in this frame ({beat.get('why')})" if beat.get('median') is None else ""
        self._beat.set_beat(beat, msg)
        self._show_info()

    def _show_info(self):
        from ..qt_dispersion import frame_values
        frames = (self._result or {}).get('frames') or []
        f = next((x for x in frames if float(x[0]) == self._selected), None)
        if f is None:
            self._beat_info.setText("")
            return
        formula = self._formula_combo.currentText() or 'Bazett'
        lines = [f"<b>{_day_time(self._session_dir, f[0])} - {_format_system_time(self._session_dir, f[1])}</b>"]
        if f[2]:
            lines.append(f"HR {float(f[2]):.0f} bpm &nbsp; RR {float(f[3]):.0f} ms"
                         + (f" &nbsp; QRS {float(f[4]):.0f} ms" if f[4] else ""))
        v = frame_values(f, None, formula)
        n = sum(q is not None for q in f[5])
        if v is not None:
            lines.append(f"QT {v['qt']:.0f} ms (mean of {n} leads) &nbsp; QTc {v['qtc']:.0f} ms ({formula})")
        from ..qt_dispersion import WHY_RHYTHM, WHY_UNREADABLE
        if str(f[6]).startswith(WHY_RHYTHM):
            lines.append(f"<span style='color:{UI_MUTED}'>{f[6]}: the F waves hide the T end</span>")
        elif str(f[6]).startswith(WHY_UNREADABLE):
            lines.append(f"<span style='color:{UI_MUTED}'>QT not measured: {f[6]}</span>")
        elif v is not None and v['qtd'] is not None:
            lines.append(f"QTd {v['qtd']:.0f} ms &nbsp; QTcd {v['qtcd']:.0f} ms")
        else:
            from ..qt_dispersion import MIN_LEADS
            lines.append(f"<span style='color:{UI_MUTED}'>No QT dispersion here: {f[6] or 'too few leads'}"
                         f" ({n} lead(s) measured, {MIN_LEADS} needed)</span>")
        self._beat_info.setText("<br>".join(lines))


def _beat_letter(cls: str) -> str:
    """The letter over a beat: the Lorenz class (N, V, S, P, AF -> F, X, U)."""
    return {'AF': 'F', 'Other': 'Q'}.get(cls, cls or 'N')[:1]


# ---------------------------------------------------------------------------
# Heart Rate Turbulence
# ---------------------------------------------------------------------------
class _HrTrendPage(QWidget):
    """Clinical full-recording heart-rate trend from the 12-lead beat stream."""
    EVENT_COLUMNS = ('Lane', 'Start time', 'End time', 'Detected label')

    def __init__(self, parent=None):
        super().__init__(parent)
        self._session_dir = ''
        self._result = None
        root = QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(8)
        title = QLabel('Heart Rate Trend')
        title.setStyleSheet(_card_title_style())
        root.addWidget(title)
        self._status = QLabel('Minute-wise heart-rate trend from the analysed 12-lead beat stream.')
        self._status.setStyleSheet(f'color:{UI_MUTED};font-size:11px;background:transparent;border:none;')
        root.addWidget(self._status)
        cards = QHBoxLayout()
        self._min = QLabel('Min HR\n--')
        self._max = QLabel('Max HR\n--')
        self._avg = QLabel('Avg HR\n--')
        self._brady = QLabel('Bradycardia\n--')
        self._tachy = QLabel('Tachycardia\n--')
        for card in (self._min, self._max, self._avg, self._brady, self._tachy):
            card.setAlignment(Qt.AlignCenter)
            card.setMinimumHeight(52)
            card.setStyleSheet(f'background:{UI_PANEL};color:{UI_TEXT};border:1px solid {UI_BORDER};border-radius:7px;padding:5px;')
            cards.addWidget(card)
        root.addLayout(cards)
        split = QSplitter(Qt.Horizontal)
        left = QFrame()
        left.setStyleSheet(f'background:{UI_PANEL};border:1px solid {UI_BORDER};border-radius:7px;')
        ll = QVBoxLayout(left)
        self._canvas = RRTrendCanvas(title='Heart Rate Trend (full recording)')
        self._canvas.set_mode('HR')
        ll.addWidget(self._canvas)
        # the events (hr_trend.calculate_hr_trend): the lanes' rhythm
        # segments and page 1's pauses (2026-12-28, E98)
        lane_note = QLabel('Event lanes: AFib / Flutter, Other SVT, AV Block, VT and VFib are derived from the 12-lead rhythm '
                           'segments; Pause lists every RR of 2.0 s or more, as counted on report page 1. Bradycardia / '
                           'Tachycardia: runs of 5 beats or more under 60 / over 100 bpm, as report page 1.')
        lane_note.setWordWrap(True)
        lane_note.setStyleSheet(f'color:{UI_MUTED};font-size:10px;background:transparent;border:none;')
        ll.addWidget(lane_note)
        split.addWidget(left)
        right = QFrame()
        right.setStyleSheet(f'background:{UI_PANEL};border:1px solid {UI_BORDER};border-radius:7px;')
        rl = QVBoxLayout(right)
        rt = QLabel('Rhythm events')
        rt.setStyleSheet(_card_title_style())
        rl.addWidget(rt)
        self._table = QTableWidget(0, len(self.EVENT_COLUMNS))
        self._table.setHorizontalHeaderLabels(self.EVENT_COLUMNS)
        self._table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self._table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self._table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self._table.setStyleSheet(_table_style())
        rl.addWidget(self._table, 1)
        split.addWidget(right)
        split.setStretchFactor(0, 3)
        split.setStretchFactor(1, 2)
        root.addWidget(split, 1)

    def set_session(self, session_dir: str, duration_sec: float):
        if session_dir == self._session_dir and self._result is not None:
            return
        self._session_dir = session_dir or ''
        self._result = None
        self._table.setRowCount(0)
        if not self._session_dir:
            return
        try:
            from ..hr_trend import calculate_hr_trend
            self._result = calculate_hr_trend(self._session_dir)
        except Exception as exc:
            self._status.setText(f'HR Trend unavailable: {exc}')
            return
        r = self._result
        if r is None:
            self._status.setText('HR Trend unavailable: analysed beat annotations are not present.')
            return
        self._canvas.set_mode('HR')
        self._canvas.set_beats(r['beats'], r['classes'], r['start_epoch'])
        fmt = lambda value: '--' if value is None else f'{value:.0f} bpm'
        self._min.setText(f"Min HR\n{fmt(r['min_hr'])}")
        self._max.setText(f"Max HR\n{fmt(r['max_hr'])}")
        self._avg.setText(f"Avg HR\n{fmt(r['avg_hr'])}")
        self._brady.setText(f"Bradycardia\n{r['brady_count']} ({r['brady_percent']:.2f}%)")
        self._tachy.setText(f"Tachycardia\n{r['tachy_count']} ({r['tachy_percent']:.2f}%)")
        self._status.setText('Heart-rate values use readable RR intervals; rhythm events use the analysed 12-lead rhythm classification.')
        # every event with its time; the day too ("D2 12:43:00") on a
        # recording longer than hr_trend.MULTI_DAY_SEC, as the report
        # (2026-12-29, E98)
        from ..hr_trend import clock_text
        clock = lambda sec: clock_text(r['start_epoch'], sec, r.get('multi_day', False))
        for row, event in enumerate(r['events']):
            self._table.insertRow(row)
            values = (event['lane'], clock(event['start']), clock(event['end']), event['label'])
            for col, value in enumerate(values):
                self._table.setItem(row, col, QTableWidgetItem(value))


class _HrtTachogramCanvas(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._mean = np.full(21, np.nan)
        self._minimum = np.full(21, np.nan)
        self._maximum = np.full(21, np.nan)
        self.setMinimumHeight(280)
        self.setStyleSheet(f"background:{UI_BG};")

    def set_values(self, values, minimum=None, maximum=None):
        self._mean = np.asarray(values if values is not None else [], dtype=float)
        self._minimum = np.asarray(minimum if minimum is not None else self._mean, dtype=float)
        self._maximum = np.asarray(maximum if maximum is not None else self._mean, dtype=float)
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), QColor(UI_BG))
        left, right, top, bottom = 54, self.width() - 20, 24, self.height() - 40
        if right <= left or bottom <= top:
            return
        finite = np.isfinite(self._mean)
        if not finite.any():
            p.setPen(QColor(UI_MUTED))
            p.drawText(self.rect(), Qt.AlignCenter, "No eligible isolated PVC sequence")
            return
        vals = np.concatenate((self._minimum[np.isfinite(self._minimum)],
                               self._maximum[np.isfinite(self._maximum)]))
        lo = min(0.0, float(np.min(vals)) - 40.0)
        hi = max(1000.0, float(np.max(vals)) + 40.0)
        def px(i):
            return left + i / max(1, len(self._mean) - 1) * (right - left)
        def py(v):
            return bottom - (float(v) - lo) / max(1.0, hi - lo) * (bottom - top)
        p.setPen(QPen(QColor(UI_BORDER), 1))
        for v in np.linspace(lo, hi, 5):
            y = py(v)
            p.drawLine(left, int(y), right, int(y))
            p.setPen(QColor(UI_MUTED))
            p.drawText(4, int(y) + 4, f"{v:.0f}")
            p.setPen(QPen(QColor(UI_BORDER), 1))
        p.setPen(QColor(UI_MUTED))
        for i in range(len(self._mean)):
            x = px(i)
            p.drawText(int(x) - 8, bottom + 20, str(i - 3))
        def line(values, color, width, dots=False):
            p.setPen(QPen(QColor(color), width, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
            path = QPainterPath()
            started = False
            for i, v in enumerate(values):
                if not np.isfinite(v):
                    started = False
                    continue
                point = QPointF(px(i), py(v))
                if not started:
                    path.moveTo(point)
                    started = True
                else:
                    path.lineTo(point)
            p.drawPath(path)
            if dots:
                p.setBrush(QColor(color))
                p.setPen(Qt.NoPen)
                for i, v in enumerate(values):
                    if np.isfinite(v):
                        p.drawEllipse(QPointF(px(i), py(v)), 2.6, 2.6)
        line(self._minimum, '#6B7280', 1.0)
        line(self._maximum, '#6B7280', 1.0)
        line(self._mean, '#4DA3FF', 2.2, True)
        p.setPen(QColor(UI_TEXT))
        p.drawText(left, 14, "RR Tendency (min / mean / max, ms)")
        p.setPen(QColor('#4DA3FF'))
        p.drawText(right - 175, 14, "Mean")
        p.setPen(QColor('#6B7280'))
        p.drawText(right - 125, 14, "Min / Max")
        p.end()


class _HrtPage(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._session_dir = ""
        self._result = None
        self.setStyleSheet(f"background:{UI_BG};")
        root = QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(8)
        title = QLabel("Heart Rate Turbulence (HRT)")
        title.setStyleSheet(_card_title_style())
        root.addWidget(title)
        self._status = QLabel("HRT uses isolated PVCs and the following sinus RR intervals.")
        self._status.setWordWrap(True)
        self._status.setStyleSheet(f"color:{UI_MUTED};font-size:11px;background:transparent;border:none;")
        root.addWidget(self._status)
        self._chart = _HrtTachogramCanvas()
        chart_row = QHBoxLayout()
        chart_row.addWidget(self._chart, 1)
        result_box = QFrame()
        result_box.setStyleSheet(f"background:{UI_PANEL};border:1px solid {UI_BORDER};border-radius:7px;")
        result_layout = QVBoxLayout(result_box)
        result_title = QLabel("HRT Result")
        result_title.setAlignment(Qt.AlignCenter)
        result_layout.addWidget(result_title)
        self._result_summary = QLabel("TO (%)\n--\n\nTS (ms/RR)\n--\n\nReference\nTO < 0.00%\nTS > 2.50")
        self._result_summary.setStyleSheet(f"color:{UI_TEXT};font-size:11px;background:transparent;border:none;")
        result_layout.addWidget(self._result_summary)
        result_layout.addStretch(1)
        chart_row.addWidget(result_box)
        root.addLayout(chart_row, 1)
        cards = QHBoxLayout()
        self._to = QLabel("TO\n--")
        self._ts = QLabel("TS\n--")
        self._events = QLabel("Eligible PVCs\n--")
        self._classification = QLabel("Status\n--")
        for card in (self._to, self._ts, self._events, self._classification):
            card.setAlignment(Qt.AlignCenter)
            card.setMinimumHeight(54)
            card.setStyleSheet(f"background:{UI_PANEL};color:{UI_TEXT};border:1px solid {UI_BORDER};border-radius:7px; padding:5px;")
            cards.addWidget(card)
        root.addLayout(cards)
        self._table = QTableWidget(0, 6)
        self._table.setHorizontalHeaderLabels(["Index", "PVC time", "TO (%)", "TS (ms/RR)", "Coupling (ms)", "Pause (ms)"])
        self._table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self._table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self._table.horizontalHeader().setStretchLastSection(True)
        self._table.setStyleSheet(_table_style())
        root.addWidget(self._table, 1)
        self._review_btn = QPushButton("Open selected PVC in 12-lead Full Disclosure")
        self._review_btn.setStyleSheet(_style_active_btn())
        self._review_btn.setEnabled(False)
        self._review_btn.clicked.connect(self._open_selected_event)
        self._table.itemSelectionChanged.connect(lambda: self._review_btn.setEnabled(bool(self._table.selectedItems())))
        root.addWidget(self._review_btn)
        note = QLabel("Reference: TO < 0% and TS > 2.5 ms/RR. HRT is not reliable with fewer than 5 eligible PVCs; clinical interpretation requires physician review.")
        note.setWordWrap(True)
        note.setStyleSheet(f"color:{UI_MUTED};font-size:10px;background:transparent;border:none;")
        root.addWidget(note)

    def set_session(self, session_dir: str, duration_sec: float):
        if session_dir == self._session_dir and self._result is not None:
            return
        self._session_dir = session_dir or ""
        self._result = None
        self._table.setRowCount(0)
        if not self._session_dir:
            return
        try:
            from ..hrt_analysis import hrt_from_session
            self._result = hrt_from_session(self._session_dir)
        except Exception as exc:
            self._status.setText(f"HRT unavailable: {exc}")
            return
        r = self._result
        if r is None:
            self._status.setText("HRT unavailable: analysed beat annotations are not present.")
            return
        self._chart.set_values(r['tachogram'], r.get('tachogram_min'), r.get('tachogram_max'))
        self._to.setText(f"TO\n{r['to']:.2f}%" if r['to'] is not None else "TO\n--")
        self._ts.setText(f"TS\n{r['ts']:.2f} ms/RR" if r['ts'] is not None else "TS\n--")
        self._events.setText(f"Eligible PVCs\n{r['eligible_pvcs']} / {r['total_pvcs']}")
        self._classification.setText(f"Status\n{r['classification']}")
        self._result_summary.setText(
            f"TO (%)\n{r['to']:.2f}" if r['to'] is not None else "TO (%)\n--"
        )
        self._result_summary.setText(
            (f"TO (%)\n{r['to']:.2f}\n\nTS (ms/RR)\n{r['ts']:.2f}\n\n"
             "Reference\nTO < 0.00%\nTS > 2.50")
            if r['to'] is not None and r['ts'] is not None else
            "TO (%)\n--\n\nTS (ms/RR)\n--\n\nReference\nTO < 0.00%\nTS > 2.50")
        self._status.setText(f"{r['status']}. HRT is calculated from the existing 12-lead beat classification and doctor-edited labels.")
        for row, event in enumerate(r['events']):
            self._table.insertRow(row)
            values = (str(row + 1), _format_system_time(self._session_dir, event['timestamp']),
                      f"{event['to']:.2f}", f"{event['ts']:.2f}" if event.get('ts') is not None else '--',
                      f"{event['coupling_ms']:.0f}", f"{event['pause_ms']:.0f}")
            for col, value in enumerate(values):
                self._table.setItem(row, col, QTableWidgetItem(value))

    def _open_selected_event(self):
        rows = self._table.selectionModel().selectedRows()
        if not rows or not self._result:
            return
        event = self._result['events'][rows[0].row()]
        window = self
        while window.parentWidget() is not None:
            window = window.parentWidget()
        try:
            engine = getattr(window, '_replay_engine', None)
            if engine is None:
                return
            from ..holter_full_disclosure import HolterFullDisclosureDialog
            dialog = HolterFullDisclosureDialog(engine, window)
            record_settings = getattr(window, '_last_record_settings', None)
            if record_settings:
                dialog.apply_record_settings(record_settings)
            dialog._go_to_time(float(event['timestamp']))
            dialog.exec_()
        except Exception as exc:
            self._status.setText(f"12-lead review unavailable: {exc}")


# ---------------------------------------------------------------------------
# the tab
# ---------------------------------------------------------------------------
class HolterUtilitiesPanel(QWidget):
    formula_changed = pyqtSignal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setStyleSheet(f"background:{UI_BG};")
        root = QHBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(8)
        root.addWidget(self._build_nav())
        self._pages = QStackedWidget()
        self._qtd = _QtDispersionPage()
        self._qtd._formula_combo.currentTextChanged.connect(self.formula_changed.emit)
        self._pages.addWidget(self._qtd)
        self._hr_trend = _HrTrendPage()
        self._pages.addWidget(self._hr_trend)
        self._hrt = _HrtPage()
        self._pages.addWidget(self._hrt)
        root.addWidget(self._pages, 1)

    def set_session(self, session_dir: str, duration_sec: float):
        """The opened recording (HolterMainWindow._refresh_ui)."""
        self._qtd.set_session(session_dir, duration_sec)
        self._hr_trend.set_session(session_dir, duration_sec)
        self._hrt.set_session(session_dir, duration_sec)

    def selected_qtc_formula(self) -> str:
        """Formula selected by the doctor for the QT report."""
        return self._qtd._formula_combo.currentText() or 'Bazett'

    def _build_nav(self) -> QFrame:
        """The QT Dispersion / HR Trend / HRT side buttons, as the HRV tab's
        HRV-TD / HRV-FD."""
        nav = QFrame()
        nav.setObjectName("utilitiesNav")
        nav.setFixedWidth(88)
        nav.setStyleSheet(f"QFrame#utilitiesNav{{background:{UI_PANEL};border:1px solid {UI_BORDER};border-radius:8px;}}")
        v = QVBoxLayout(nav)
        v.setContentsMargins(6, 6, 6, 6)
        v.setSpacing(6)
        style = (f"QToolButton{{background:{UI_PANEL_ALT};color:#C9D6EA;border:1px solid {UI_BORDER};"
                 f"border-radius:8px;font-size:11px;font-weight:700;padding:8px 4px;}}"
                 f"QToolButton:hover:!checked{{background:#1A2C49;border-color:{UI_ACCENT};color:#FFFFFF;}}"
                 f"QToolButton:checked{{background:{UI_ACCENT};border-color:#6EB4FF;color:#FFFFFF;}}")
        self._group = QButtonGroup(self)
        self._group.setExclusive(True)
        self._btns = []
        for i, (text, kind, title) in enumerate(_TOOLS):
            b = QToolButton()
            b.setText(text)
            b.setIcon(_tool_icon(kind))
            b.setIconSize(QSize(30, 30))
            b.setToolButtonStyle(Qt.ToolButtonTextUnderIcon)
            b.setCheckable(True)
            b.setCursor(Qt.PointingHandCursor)
            b.setToolTip(title)
            b.setFixedSize(_BTN_W, _BTN_H)
            b.setStyleSheet(style)
            self._group.addButton(b, i)
            self._btns.append(b)
            v.addWidget(b, 0, Qt.AlignHCenter)
        v.addStretch(1)
        self._btns[0].setChecked(True)                 # QT Dispersion by default
        self._group.idClicked.connect(self._show_tool)
        return nav

    def _show_tool(self, i: int):
        """QT Dispersion / Heart Rate Trend / HRT."""
        self._pages.setCurrentIndex(i)
        self._btns[i].setChecked(True)
