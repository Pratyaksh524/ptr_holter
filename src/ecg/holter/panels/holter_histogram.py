from __future__ import annotations

import gc
import json
import math
import os
import shutil
import sys
import time
from collections import OrderedDict
from datetime import datetime, timedelta
from typing import Dict, List, Optional

import numpy as np

from PyQt5.QtCore import QEvent, QPoint, QPointF, QRect, QThread, QTimer, Qt, QObject, pyqtSignal
from PyQt5.QtGui import QBrush, QColor, QFont, QPainter, QPainterPath, QPalette, QPen, QPixmap, QPolygonF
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
    _normalize_beat_class, _normalize_patient_info, _recording_start_time, _resolve_recordings_dir, _sec_to_hms,
    _style_active_btn, _style_btn, _table_style, _template_filter_key,
    _card_style,
)

from .holter_widgets import ECGStripCanvas, HistogramCanvas, LorenzCanvas, MagnifierOverlay, STCanvas, STTMarkerCanvas

# 11. HOLTER HISTOGRAM PANEL
def _rank_btn_style(active: bool) -> str:
    """One button of the ranking toggle (its group frame draws the outline)."""
    if active:
        return (f"QPushButton{{background:{UI_ACCENT};color:#FFFFFF;border:none;border-radius:6px;"
                "padding:4px 14px;font-size:12px;font-weight:bold;}")
    return (f"QPushButton{{background:transparent;color:{UI_MUTED};border:none;border-radius:6px;"
            "padding:4px 14px;font-size:12px;font-weight:bold;}"
            f"QPushButton:hover{{color:{UI_TEXT};background:#1A2C49;}}")


def _check_style(color: str = UI_ACCENT) -> str:
    """A check box of the histogram (Dual mark, log, the beat filters, the
    Search beats dialog): ticked in `color`."""
    return (f"QCheckBox{{color:{UI_TEXT};font-size:11px;background:transparent;border:none;spacing:5px;}}"
            f"QCheckBox:disabled{{color:#5F708A;}}"
            f"QCheckBox::indicator{{width:13px;height:13px;border:1px solid {UI_BORDER};border-radius:3px;background:{UI_PANEL_ALT};}}"
            f"QCheckBox::indicator:checked{{background:{color};border-color:{color};}}")


# ---------------------------------------------------------------------------
# Clinical Holter RR histogram
# ---------------------------------------------------------------------------
# The histogram on top of the tab (HolterHistogramPanel _build_rr_chart):
# fixed bins, as Holter systems draw it, so two recordings look alike --
# (lo, hi, step, unit, tick step). R-R Interval: 50 ms bins from 200 to
# 3000 ms; everything at or below lo goes in a first "200-" bin, everything
# above hi in a last "3000+" bin. A bin is (a, b] -- shown "a+1~b" for whole
# units, e.g. 651~700 ms. The interval after a Q beat (noise / not
# classifiable) is never counted: no beat starts it; one ending at a Q beat
# only with the Other beat filter (_BEAT_FILTERS).
_RR_HIST_SPEC = (200.0, 3000.0, 50.0, "ms", 400.0)

# The histogram types (the clinical Holter's; 2026-12-08, the user -- was
# R-R only): key -> (name, spec). RRI Ratio = an R-R / the R-R before it
# (a premature beat under 1, the pause after it over 1), 0.05 bins from 0.2
# to 3.0; Heart Rate = 60000 / R-R, 5 bpm bins from 20 to 300. All three
# have 58 bins.
_HIST_TYPES = OrderedDict([
    ("rr", ("R-R Interval", _RR_HIST_SPEC)),
    ("ratio", ("RRI Ratio", (0.2, 3.0, 0.05, "", 0.4))),
    ("hr", ("Heart Rate", (20.0, 300.0, 5.0, "bpm", 40.0))),
])

# The beat filters (the clinical Holter's; 2026-12-08, the user): an
# interval counts as the class of the beat that ends it (a PVC's coupling
# interval is a VE interval) -- key -> (name, tooltip). The class is the
# report's and the Lorenz plots' (lorenz_beats.beat_classes; 2026-12-09, the
# user: "Common" was the detector's N label, so it also had the AF / AFL,
# SVT, VT, Artifact and Unidentified beats the report counts apart -- 845 of
# 2810 were normal beats on 2026-11-28 15:04:51), so a filter's intervals
# are the report's beats of that class. Other = the beats the report's Total
# leaves out: unreadable (Q) and the beats of Artifact, Unidentified and
# Ventricular Fibrillation segments.
_BEAT_FILTERS = OrderedDict([
    ("N", ("Normal (N)", "Normal beats: sinus rhythm, sinus brady / tachy, AV block, bundle branch block, "
                         "atrial tachycardia -- not those of AF / AFL, SVT, VT, Artifact or Unidentified "
                         "segments (the report's N)")),
    ("S", ("SVE", "Supraventricular ectopic beats: PACs (S) and every beat of an SVT run (the report's SVE)")),
    ("V", ("VE", "Ventricular ectopic beats: PVCs (V) and every beat of a VT run (the report's VE)")),
    ("P", ("Paced", "Paced (P) beats")),
    ("AF", ("AF / AFL", "The beats of Atrial Fibrillation / Atrial Flutter segments -- a rhythm, not ectopic beats "
                        "(the report's AF)")),
    ("O", ("Other", "Not in the report's Total: unreadable beats (Q) and the beats of Artifact, "
                    "Unidentified and Ventricular Fibrillation segments")),
])
_BEAT_FILTERS_ON = ("N", "S", "V", "P", "AF")   # ticked at the start (Other off: the report's Total)
# a beat class (lorenz_beats) -> its beat filter; the others (X, U, Other) Other
_FILTER_OF_CLASS = {'N': 'N', 'S': 'S', 'V': 'V', 'P': 'P', 'AF': 'AF'}
# a detector label -> the class it gives a beat outside the segments
_CLASS_OF_LABEL = {'N': 'N', 'S': 'S', 'V': 'V', 'P': 'P', 'Q': 'U'}
# a class a segment gave a beat (not its label's) -> the segment, on the tile
_SEGMENT_OF_CLASS = {'V': 'VT', 'S': 'SVT', 'AF': 'AF / AFL', 'X': 'Artifact', 'U': 'Unidentified',
                     'Other': 'VFib'}
# the files the classes read besides the beats (the auto segments, the
# doctor's segment labels): when they change the classes are read again
_SEGMENT_FILES = ("auto_segments_cache.json", "relabeled_auto_segments.json")


def _files_state(session_dir: str, names) -> Optional[tuple]:
    """(size, mtime) of each of the recording folder's files `names` (None
    for a missing one); None without a folder."""
    if not session_dir:
        return None
    out = []
    for name in names:
        try:
            st = os.stat(os.path.join(session_dir, name))
            out.append((st.st_size, st.st_mtime_ns))
        except OSError:
            out.append(None)
    return tuple(out)


def _hist_bin_edges(lo, hi, step):
    n = int(round((hi - lo) / step))
    return [lo + i * step for i in range(n + 1)]


class RRHistogramCanvas(QWidget):
    """The histogram bars on a fixed axis (a spec of _HIST_TYPES): grey
    bars, the selected bins blue, log (decades 1, 10, 100 ...) or linear
    count axis with dashed lines, the axis labelled every tick step with
    "lo-" / "hi+" at the ends; with Dual mark (set_bpm_row) a second row
    under those labels -- the heart rate of each R-R (_bpm_label), the R-R
    of each heart rate (_ms_label); none for the RRI Ratio. A click emits
    bin_clicked(index) (-1 off the bars); a hover lights the bar's column
    and writes its count on top (as the clinical Holter; 2026-12-08, the
    user), its tooltip the bin's range and count. Drawing only: the panel
    keeps the data."""

    bin_clicked = pyqtSignal(int)

    _BAR = QColor(122, 122, 122)
    _BAR_SEL = QColor(UI_ACCENT)
    _MARGIN = (46, 10, 16, 26)          # left, top, right, bottom
    _BPM_ROW_PX = 13                    # the Dual mark row's height, under the R-R labels

    def __init__(self, parent=None):
        super().__init__(parent)
        self._counts = []               # per bin, first = "lo-", last = "hi+"
        self._spec = _RR_HIST_SPEC
        self._log = True
        self._sel = None                # the blue bins (set_selection)
        self._bpm_row = False           # Dual mark: the other unit under each axis label
        self._hover = -1                # the bin under the mouse (its column lit, its count written)
        self.setMinimumHeight(220)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setStyleSheet(f"background:{COL_BLACK};border:none;")

    def set_data(self, counts, spec, log_scale):
        self._counts = list(counts)
        self._spec = spec
        self._log = bool(log_scale)
        self.update()

    def set_selection(self, sel):
        """The blue bins: (first, last) inclusive, a set of bins (a
        search's beats) or None."""
        self._sel = sel
        self.update()

    def _selected(self, i: int) -> bool:
        if self._sel is None:
            return False
        if isinstance(self._sel, tuple):
            return self._sel[0] <= i <= self._sel[1]
        return i in self._sel

    def set_bpm_row(self, on: bool):
        """Dual mark: the second row under the axis labels on / off -- bpm
        under R-R, ms under heart rate."""
        self._bpm_row = bool(on)
        self.update()

    @staticmethod
    def _bpm_label(ms: float, first: bool, last: bool) -> str:
        """The heart rate under an R-R label: 60000 / R-R, whole bpm cut down
        as the clinical Holter writes it (1400 ms -> 42, 600 -> 100); the
        ends turned round -- "200-" ms is "300+" bpm, "3000+ms" is
        "20-bpm"."""
        bpm = int(60000.0 / ms + 1e-9)
        if first:
            return f"{bpm}+"
        if last:
            return f"{bpm}-bpm"
        return str(bpm)

    @staticmethod
    def _ms_label(bpm: float, first: bool, last: bool) -> str:
        """The R-R under a heart-rate label (Heart Rate type): 60000 / bpm,
        whole ms cut down as _bpm_label (140 bpm -> 428); the ends turned
        round -- "20-" bpm is "3000+" ms, "300+bpm" is "200-ms"."""
        ms = int(60000.0 / bpm + 1e-9)
        if first:
            return f"{ms}+"
        if last:
            return f"{ms}-ms"
        return str(ms)

    def _plot_rect(self):
        l, t, r, b = self._MARGIN
        if self._bpm_row and self._spec[3] in ("ms", "bpm"):
            b += self._BPM_ROW_PX
        return QRect(l, t, max(1, self.width() - l - r), max(1, self.height() - t - b))

    def _bin_at(self, x):
        pr = self._plot_rect()
        n = len(self._counts)
        if n == 0 or x < pr.left() or x > pr.right():
            return -1
        return max(0, min(n - 1, int((x - pr.left()) / (pr.width() / n))))

    def _y_of(self, count, top_value, pr):
        if self._log:
            lo_exp = -0.3                                  # a count of 1 still shows a bar
            hi_exp = math.log10(max(top_value, 10.0))
            v = (math.log10(count) - lo_exp) / (hi_exp - lo_exp) if count > 0 else 0.0
        else:
            v = count / float(max(top_value, 1))
        return pr.bottom() - max(0.0, min(1.0, v)) * pr.height()

    def _top_value(self):
        mx = max(self._counts) if self._counts else 1
        if self._log:
            return 10 ** math.ceil(math.log10(max(mx, 1) * 1.0001)) if mx > 1 else 10
        step = 10 ** max(0, int(math.floor(math.log10(max(mx, 1)))))
        return int(math.ceil(mx / step) * step) or 1

    def paintEvent(self, event):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(COL_BLACK))
        pr = self._plot_rect()
        n = len(self._counts)
        font = p.font()
        font.setPixelSize(10)
        p.setFont(font)
        if n == 0:
            p.setPen(QColor(UI_MUTED))
            p.drawText(self.rect(), Qt.AlignCenter, "No RR data")
            p.end()
            return
        top = self._top_value()
        grid = QPen(QColor(90, 100, 115), 1, Qt.DashLine)
        # count axis: decades (log) or 4 steps (linear), dashed lines
        ticks = []
        if self._log:
            v = 1
            while v <= top:
                ticks.append(v)
                v *= 10
        else:
            ticks = [int(round(top * k / 4.0)) for k in range(1, 5)]
        for v in ticks:
            y = int(self._y_of(v, top, pr))
            p.setPen(grid)
            p.drawLine(pr.left(), y, pr.right(), y)
            p.setPen(QColor(UI_TEXT))
            p.drawText(QRect(0, y - 7, pr.left() - 6, 14), Qt.AlignRight | Qt.AlignVCenter, str(v))
        # bars
        bw = pr.width() / float(n)
        for i, c in enumerate(self._counts):
            if c <= 0:
                continue
            x0 = pr.left() + i * bw
            y = self._y_of(c, top, pr)
            col = self._BAR_SEL if self._selected(i) else self._BAR
            p.fillRect(QRect(int(x0 + 1), int(y), max(1, int(bw) - 2), int(pr.bottom() - y)), col)
        if 0 <= self._hover < n:
            # the bar under the mouse: its column lit, its count on top
            x0 = pr.left() + self._hover * bw
            p.fillRect(QRect(int(x0 + 1), pr.top(), max(1, int(bw) - 2), pr.height()), QColor(255, 255, 255, 30))
            bold = QFont(p.font())
            bold.setBold(True)
            p.setFont(bold)
            p.setPen(QColor("#FFFFFF"))
            p.drawText(QRect(int(x0 - 20), pr.top() + 1, int(bw) + 40, 13), Qt.AlignHCenter | Qt.AlignTop,
                       str(self._counts[self._hover]))
            p.setFont(font)
        # value axis: baseline, minor tick every bin, label every tick step
        # (Dual mark: the other unit under it)
        lo, hi, step, unit, tick = self._spec
        p.setPen(QColor(UI_TEXT))
        p.drawLine(pr.left(), pr.bottom(), pr.right(), pr.bottom())
        edges = _hist_bin_edges(lo, hi, step)
        for i in range(n + 1):
            x = int(pr.left() + i * bw)
            p.drawLine(x, pr.bottom(), x, pr.bottom() + 3)
        for j, e in enumerate(edges):
            if abs((e - lo) / tick - round((e - lo) / tick)) > 1e-6:
                continue
            x = int(pr.left() + (j + 1) * bw)       # edge j sits after the "lo-" bin
            txt = f"{int(round(e))}" if unit in ("ms", "bpm") else f"{e:.1f}"
            if j == 0:
                txt += "-"
            elif j == len(edges) - 1:
                txt += "+" + unit
            p.drawLine(x, pr.bottom(), x, pr.bottom() + 6)
            p.drawText(QRect(x - 30, pr.bottom() + 7, 60, 14), Qt.AlignHCenter | Qt.AlignTop, txt)
            if self._bpm_row and unit in ("ms", "bpm") and e > 0:
                first, last = j == 0, j == len(edges) - 1
                dual = self._bpm_label(e, first, last) if unit == "ms" else self._ms_label(e, first, last)
                p.drawText(QRect(x - 30, pr.bottom() + 7 + self._BPM_ROW_PX, 60, 14),
                           Qt.AlignHCenter | Qt.AlignTop, dual)
        p.end()

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.setFocus()
            self.bin_clicked.emit(self._bin_at(event.pos().x()))

    def mouseMoveEvent(self, event):
        i = self._bin_at(event.pos().x())
        if i != self._hover:
            self._hover = i
            self.update()
        if 0 <= i < len(self._counts):
            from PyQt5.QtWidgets import QToolTip
            QToolTip.showText(event.globalPos(), f"{self.bin_label(i)}: {self._counts[i]}", self)

    def leaveEvent(self, event):
        if self._hover != -1:
            self._hover = -1
            self.update()
        super().leaveEvent(event)

    def bin_label(self, i, j=None):
        """The range of bins i..j as text: "651~700 ms" ((650, 700] in whole
        ms; "56~60 bpm" the same), "0.95~1.00" (a ratio bin, (0.95, 1.00]),
        "200- ms" (the first bin, <= 200), "3000+ ms" (the last, > 3000); a
        range reads "first~last"."""
        lo, hi, step, unit, _ = self._spec
        n = len(self._counts)
        j = i if j is None else j
        whole = unit in ("ms", "bpm")

        def fmt(v):
            return f"{int(round(v))}" if whole else f"{v:.2f}"

        def left(k):            # the low end of bin k
            if k == 0:
                return f"{fmt(lo)}-"
            a = lo + (k - 1) * step
            return fmt(a + 1) if whole else fmt(a)

        def right(k):           # the high end of bin k
            if k == n - 1:
                return f"{fmt(hi)}+"
            return fmt(lo + k * step)
        u = f" {unit}" if unit else ""
        if i == j and (i == 0 or i == n - 1):
            return f"{left(i) if i == 0 else right(i)}{u}"
        return f"{left(i)}~{right(j)}{u}"

    def keyPressEvent(self, event):
        # Left / Right step through the beats of the selection (the panel)
        host = self.parent()
        while host is not None and not hasattr(host, "_rr_step_beat"):
            host = host.parent()
        if host is not None and event.key() in (Qt.Key_Left, Qt.Key_Right):
            host._rr_step_beat(-1 if event.key() == Qt.Key_Left else 1)
            return
        super().keyPressEvent(event)


# ---------------------------------------------------------------------------
# Beat tiles under the R-R histogram (2026-12-08, the user: a clinical
# Holter's histogram screen -- a click on a bar shows its beats as small
# strips, the ranking buttons sort them). Was a second histogram of the live
# 5 s chunks' R-R (1970 values, 14 - 1202 ms on 2026-10-29_16-36-56, next to
# the top one's 2014 detector intervals) with its RR Interval / Heart Rate /
# RRI Ratio box.
# ---------------------------------------------------------------------------
_TILE_COLS = 4
_TILE_H = 92                    # px, one tile
_TILE_GAP = 8                   # px between tiles
_TILE_LEAD = 'II'               # the tiles' lead at the start
# the Lead box (2026-12-08, the user's phase 3): one of the 12, or three one under the other
_TILE_LEAD_CHOICES = ('I', 'II', 'III', 'aVR', 'aVL', 'aVF', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6', 'II + V1 + V5')
_TILE_LEAD_SETS = {'II + V1 + V5': ('II', 'V1', 'V5')}
_TILE_GAINS = (0.5, 1.0, 2.0, 4.0)  # the Gain box: x the tiles' fixed gain
_OVERLAY_WIN = (-0.60, 0.90)    # s around a beat in the overlay (the TEMPLATE tab's beat view)
_OVERLAY_MAX = 300              # beats in the overlay: the first in the ranking's order
_TILE_MV_FRAC = 0.30            # gain: 1 mV = this x the tile's height, the same on every tile
_TILE_HALF_SEC = (1.5, 6.0)     # a tile shows its beat +- the bar's longest R-R + 0.35 s, within these,
                                # so the beat before the one in the middle is on it
_TILE_PAD_SEC = 2.0             # real samples read around a tile for the display filter
_TILE_CACHE = 400               # tiles' waves kept
# the LORENZ / TEMPLATE tabs' class colours; Q (signal not readable) grey;
# AF the AF / AFL filter's (the LORENZ tab's AF gold)
_BEAT_COLORS = {'N': '#00D215', 'S': '#FF3333', 'V': '#FF9900', 'P': '#00E5FF', 'Q': '#888888',
                'AF': '#FFD700'}
_TILE_MARK = '#8C7A1E'          # the beat ticks and the line through the tile's beat (dark yellow)
_PREMATURITY_NN = 8             # normal R-R intervals a beat's prematurity is measured against
_SIM_TEMPLATE_BEATS = 80        # normal beats, spread over the recording, the dominant beat is made of
_SIM_BLOCK_SEC = 60.0           # the similarity pass reads the recording in blocks this long
_SIM_WORKERS = set()            # similarity threads still running (kept here until they finish)


def beat_prematurity(times, labels) -> List[Optional[float]]:
    """Per beat, how early it came in %: (reference - its R-R) / reference
    x 100, the reference the mean of the last _PREMATURITY_NN normal R-R
    intervals (N to N) before it -- + early, - late; None for the first
    beat and before any normal R-R."""
    from collections import deque
    out = [None] * len(times)
    nn = deque(maxlen=_PREMATURITY_NN)
    for i in range(1, len(times)):
        rr = float(times[i]) - float(times[i - 1])
        if nn and rr > 0:
            ref = sum(nn) / len(nn)
            out[i] = (ref - rr) / ref * 100.0
        if labels[i - 1] == 'N' and labels[i] == 'N' and rr > 0:
            nn.append(rr)
    return out


def _stop_similarity_workers():
    """On quit: the similarity threads asked to stop and waited for (a
    QThread destroyed while it runs ends the program)."""
    for w in list(_SIM_WORKERS):
        w.stop()
        w.wait(5000)


class _SimilarityWorker(QThread):
    """How like the recording's dominant (normal) beat each beat is, for the
    Similarity Ranking: the detector's own measure (ectopic_beats_detector
    _corr -- the QRS window -100..+160 ms on its QRS leads, each lead
    centred and scaled to unit length, the mean of the per-lead
    correlations, the best over +-20 ms; NaN with under 3 usable leads) on
    the leads band-passed 1 - 40 Hz; the dominant beat the median shape of
    up to _SIM_TEMPLATE_BEATS normal beats spread over the recording. 1 =
    the same shape. The recording is read block by block (_SIM_BLOCK_SEC)
    in this thread: ~1 s for 31 min (2428 beats)."""

    progress = pyqtSignal(int)
    done = pyqtSignal(object)           # {beat index: similarity}; None when it could not be measured

    def __init__(self, path, times, labels, key):
        super().__init__()
        self.key = key
        self._path = path
        self._times = np.asarray(times, dtype=float)
        self._labels = list(labels)
        self._stop = False
        _SIM_WORKERS.add(self)
        self.finished.connect(lambda: _SIM_WORKERS.discard(self))

    def stop(self):
        self._stop = True

    def run(self):
        try:
            res = self._measure()
        except Exception as e:
            print(f"[Histogram] Shape similarity not measured: {e}")
            res = None
        if not self._stop:
            self.done.emit(res)

    def _measure(self):
        from scipy.signal import butter, sosfiltfilt
        from ..file_format import ECGHFileReader
        from ..ectopic_beats_detector import _corr, _normalised, _shape
        from ..pqrst_measure import QRS_LEADS
        rd = ECGHFileReader(self._path)
        try:
            fs = float(rd.fs)
            total = float(rd.duration_sec)
            idx = [rd.lead_names.index(n) for n in QRS_LEADS if n in rd.lead_names]
            sos = butter(2, [1.0, 40.0], btype='band', fs=fs, output='sos')

            def leads(a, b):
                raw = rd.read_range(a, b)
                if raw.shape[1] < int(0.5 * fs):
                    return None
                return sosfiltfilt(sos, raw[idx].astype(float), axis=1)
            t = self._times
            normal = [i for i, lab in enumerate(self._labels) if lab == 'N']
            shapes = []
            for i in normal[::max(1, len(normal) // _SIM_TEMPLATE_BEATS)][:_SIM_TEMPLATE_BEATS]:
                a = max(0.0, t[i] - 2.0)
                x = leads(a, t[i] + 2.0)
                v = _shape(x, int(round((t[i] - a) * fs)), fs) if x is not None else None
                if v is not None:
                    shapes.append(v)
            if not shapes:
                return None
            template = _normalised(np.median(np.stack(shapes), axis=0))
            out = {}
            start = 0.0
            while start < total and not self._stop:
                a = max(0.0, start - 2.0)
                x = leads(a, min(total, start + _SIM_BLOCK_SEC + 2.0))
                lo, hi = int(np.searchsorted(t, start)), int(np.searchsorted(t, start + _SIM_BLOCK_SEC))
                for j in range(lo, hi):
                    out[j] = _corr(x, int(round((t[j] - a) * fs)), template, fs) if x is not None else float('nan')
                start += _SIM_BLOCK_SEC
                self.progress.emit(int(min(100.0, start / max(total, 1.0) * 100.0)))
            return out
        finally:
            rd.close()


class BeatTilesCanvas(QWidget):
    """The beats of the R-R histogram's chosen bar (or a search) as small
    strips, _TILE_COLS a row, in the panel's ranking order (a clinical
    Holter's histogram screen): each the chosen lead around its beat
    (set_leads: one of the 12, or II + V1 + V5 one under the other on a
    tile twice as tall; the strips' display filter, one fixed gain x
    set_gain) -- a dark yellow line through the beat, a tick at every beat
    on it, the QRS of an S / V / P / Q beat in its class colour --, the
    beat's class top left (a label the doctor changed with "(was Q)", the
    detector's, after it), its R-R and heart rate at the bottom (60000 /
    R-R, whole bpm cut down as Dual mark writes it), the ranking's value top
    right (prematurity / similarity). Only the tiles on screen are read
    (kept, _TILE_CACHE). A click picks a tile (tile_clicked), a double-click
    asks for its 12 leads (tile_double_clicked), a right-click for its
    label menu (tile_menu_requested); the wheel and the scroll
    bar scroll the rows; Left / Right go to the beat before / after, Up /
    Down a row, Page Up / Down a screen (the panel's _rr_step_beat).
    Overlay (set_overlay): the first _OVERLAY_MAX beats one over the other
    instead, aligned on their R peak (_OVERLAY_WIN), the chosen one white on
    top."""

    tile_clicked = pyqtSignal(int)
    tile_double_clicked = pyqtSignal(int)
    tile_menu_requested = pyqtSignal(int, QPoint)     # tile, the click's global position

    def __init__(self, parent=None):
        super().__init__(parent)
        self._items = []                # per tile: {'t', 'rr', 'label', 'value', 'orig'}
        self._half = _TILE_HALF_SEC[0]
        self._cur = -1
        self._hover = -1
        self._first_row = 0
        self._message = "Click a bar of the histogram to see its beats"
        self._path = ""
        self._reader = None
        self._fs = 500.0
        self._lead_idx = {}             # lead name -> its row in the recording (_open_reader)
        self._leads = (_TILE_LEAD,)     # the leads on a tile (set_leads)
        self._gain = 1.0                # x the fixed gain (set_gain)
        self._overlay = False           # the beats one over the other (set_overlay)
        self._overlay_curves = None     # (key, curves) read for the overlay (_overlay_data)
        self._overlay_pix = None        # (key, picture) of the overlay's curves (_paint_overlay)
        self._beat_t = np.zeros(0)
        self._beat_lab = []
        self._waves = OrderedDict()
        self._bar = QScrollBar(Qt.Vertical, self)
        self._bar.valueChanged.connect(self._on_scroll)
        self._bar.hide()
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setMinimumHeight(_TILE_H + 2 * _TILE_GAP)
        self.setStyleSheet(f"background:{COL_BLACK};border:none;")

    # -- data ---------------------------------------------------------------
    def set_recording(self, session_dir: str, beat_times, beat_labels):
        """The open recording (its file read for the tiles) and its beats
        (the ticks and their classes)."""
        self._close_reader()
        self._waves.clear()
        self._overlay_curves = self._overlay_pix = None
        path = os.path.join(session_dir, "recording.ecgh") if session_dir else ""
        self._path = path if path and os.path.exists(path) else ""
        self._beat_t = np.asarray(beat_times if beat_times is not None else [], dtype=float)
        self._beat_lab = list(beat_labels or [])
        self.update()

    def set_labels(self, beat_labels):
        """The beats' classes again (the doctor changed one; the same beats
        and times): the ticks' colours, the overlay drawn again."""
        self._beat_lab = list(beat_labels or [])
        self._overlay_curves = self._overlay_pix = None
        self.update()

    def set_tiles(self, items, half_sec: float, message: str = ""):
        """The tiles in order (`items`: 't', 'rr' ms, 'label', 'value' text,
        'orig': the detector's label of a beat the doctor relabelled, 'seg':
        the segment that gave the beat its class ("VT", "AF / AFL", ...) --
        both absent when not so) and the seconds shown each side of a tile's
        beat; `message` when there are none."""
        self._items = list(items)
        self._half = float(half_sec)
        self._message = message
        self._cur = -1
        self._first_row = 0
        self._update_bar()
        self.update()

    def set_current(self, k: int):
        """The chosen tile (blue frame), scrolled into view."""
        self._cur = k
        if 0 <= k < len(self._items):
            row, rows = k // _TILE_COLS, self._rows_visible()
            if row < self._first_row:
                self._set_first_row(row)
            elif row >= self._first_row + rows:
                self._set_first_row(row - rows + 1)
        self.update()

    def set_leads(self, leads):
        """The leads on a tile: one, or several one under the other (the
        tile twice as tall)."""
        self._leads = tuple(leads) or (_TILE_LEAD,)
        self.setMinimumHeight(self._th() + 2 * _TILE_GAP)
        self._update_bar()
        self.set_current(self._cur)

    def set_gain(self, gain: float):
        """The tiles' (and the overlay's) amplitude: x the fixed gain."""
        self._gain = float(gain)
        self.update()

    def set_overlay(self, on: bool):
        """The beats one over the other (on) or as tiles."""
        self._overlay = bool(on)
        self._hover = -1
        self._update_bar()
        self.update()

    def _close_reader(self):
        if self._reader is not None:
            try:
                self._reader.close()
            except Exception:
                pass
            self._reader = None

    def _open_reader(self):
        """The recording's reader, opened on first use, and its leads'
        rows."""
        if self._reader is None and self._path:
            from ..file_format import ECGHFileReader
            self._reader = ECGHFileReader(self._path)
            self._fs = float(self._reader.fs or 500)
            names = list(getattr(self._reader, 'lead_names', []) or []) or list(_TILE_LEAD_CHOICES[:12])
            self._lead_idx = {n: i for i, n in enumerate(names)}
        return self._reader

    def _read_wave(self, t: float, lead: str, pre: float, post: float):
        """(start s, mV samples) of `lead` from t - pre to t + post, the
        strips' display filter on a padded read; None when it can't be
        read."""
        try:
            rd = self._open_reader()
            li = self._lead_idx.get(lead) if rd is not None else None
            if li is None:
                return None
            fs = self._fs
            w0 = max(0.0, t - pre)
            w1 = min(float(rd.duration_sec), t + post)
            a = max(0.0, w0 - _TILE_PAD_SEC)
            raw = rd.read_range(a, w1 + _TILE_PAD_SEC)
            lead_in = int(round((w0 - a) * fs))
            n = int(round((w1 - w0) * fs))
            if raw.shape[0] > li and raw.shape[1] > lead_in + 2 and n > 2:
                from .holter_widgets import _display_filtered
                from ..ischemia_detection import _SCREEN_ADC_PER_MV
                y = _display_filtered(raw[li], fs, lead_in, n) / _SCREEN_ADC_PER_MV
                return (w0, np.asarray(y, dtype=float))
        except Exception as e:
            print(f"[Histogram] Could not read a beat tile: {e}")
        return None

    def _wave(self, t: float, lead: str, pre: Optional[float] = None, post: Optional[float] = None):
        """_read_wave, kept (_TILE_CACHE); the tile's beat +- its half by
        default."""
        pre = self._half if pre is None else pre
        post = self._half if post is None else post
        key = (round(t, 4), lead, round(pre, 3), round(post, 3))
        if key in self._waves:
            self._waves.move_to_end(key)
            return self._waves[key]
        got = self._read_wave(t, lead, pre, post)
        self._waves[key] = got
        while len(self._waves) > _TILE_CACHE:
            self._waves.popitem(last=False)
        return got

    # -- geometry -----------------------------------------------------------
    def _th(self) -> int:
        """A tile's height: twice as tall with more than one lead."""
        return _TILE_H * (2 if len(self._leads) > 1 else 1)

    def _rows(self) -> int:
        return (len(self._items) + _TILE_COLS - 1) // _TILE_COLS

    def _rows_visible(self) -> int:
        return max(1, (self.height() - _TILE_GAP) // (self._th() + _TILE_GAP))

    def _update_bar(self):
        top = 0 if self._overlay else max(0, self._rows() - self._rows_visible())
        self._bar.blockSignals(True)
        self._bar.setRange(0, top)
        self._bar.setPageStep(self._rows_visible())
        self._bar.setValue(min(self._first_row, top))
        self._bar.blockSignals(False)
        self._first_row = min(self._first_row, top)
        self._bar.setVisible(top > 0)
        w = self._bar.sizeHint().width()
        self._bar.setGeometry(self.width() - w, 0, w, self.height())

    def _set_first_row(self, row: int):
        self._first_row = max(0, min(int(row), max(0, self._rows() - self._rows_visible())))
        self._bar.blockSignals(True)
        self._bar.setValue(self._first_row)
        self._bar.blockSignals(False)
        self.update()

    def _on_scroll(self, v):
        self._first_row = int(v)
        self.update()

    def _tile_rect(self, k: int) -> QRect:
        sb = self._bar.sizeHint().width() if self._bar.isVisible() else 0
        tw = (self.width() - sb - (_TILE_COLS + 1) * _TILE_GAP) / float(_TILE_COLS)
        th = self._th()
        row, col = k // _TILE_COLS - self._first_row, k % _TILE_COLS
        return QRect(int(_TILE_GAP + col * (tw + _TILE_GAP)), int(_TILE_GAP + row * (th + _TILE_GAP)),
                     max(10, int(tw)), th)

    def _tile_at(self, pos) -> int:
        if self._overlay:
            return -1
        first = self._first_row * _TILE_COLS
        last = min(len(self._items), first + self._rows_visible() * _TILE_COLS)
        for k in range(first, last):
            if self._tile_rect(k).contains(pos):
                return k
        return -1

    # -- drawing ------------------------------------------------------------
    def paintEvent(self, event):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(COL_BLACK))
        font = p.font()
        font.setPixelSize(11)
        p.setFont(font)
        if not self._items:
            p.setPen(QColor(UI_MUTED))
            p.drawText(self.rect(), Qt.AlignCenter, self._message)
        elif self._overlay:
            self._paint_overlay(p)
        else:
            first = self._first_row * _TILE_COLS
            last = min(len(self._items), first + (self._rows_visible() + 1) * _TILE_COLS)
            for k in range(first, last):
                r = self._tile_rect(k)
                if r.top() >= self.height():
                    break
                self._draw_tile(p, r, self._items[k], k)
        p.end()

    def _draw_tile(self, p: QPainter, r: QRect, it: dict, k: int):
        p.setClipRect(r)
        p.fillRect(r, QColor("#050A12"))
        t, half = float(it['t']), self._half
        x_of = lambda sec: r.left() + (sec - (t - half)) / (2.0 * half) * r.width()
        px_mv = _TILE_MV_FRAC * _TILE_H * self._gain     # px per mV: the same on every tile and lead
        # the line through the tile's beat
        p.setPen(QPen(QColor(_TILE_MARK), 1))
        xc = int(round(x_of(t)))
        p.drawLine(xc, r.top() + 1, xc, r.bottom() - 1)
        # the beats on it: a tick at the top and the bottom
        lo = int(np.searchsorted(self._beat_t, t - half))
        hi = int(np.searchsorted(self._beat_t, t + half))
        marks = []
        for j in range(lo, hi):
            bt = float(self._beat_t[j])
            lab = self._beat_lab[j] if j < len(self._beat_lab) else 'N'
            x = int(round(x_of(bt)))
            p.setPen(QPen(QColor(_TILE_MARK if lab == 'N' else _BEAT_COLORS.get(lab, _TILE_MARK)), 2))
            p.drawLine(x, r.top() + 1, x, r.top() + 5)
            p.drawLine(x, r.bottom() - 5, x, r.bottom() - 1)
            if lab != 'N':
                marks.append((bt, lab))
        # each lead's wave in its band (S / V / P / Q QRS in its class colour)
        nb = len(self._leads)
        band_h = r.height() / float(nb)
        drawn = False
        for bi, lead in enumerate(self._leads):
            band = QRect(r.left(), int(round(r.top() + bi * band_h)), r.width(), int(round(band_h)))
            got = self._wave(t, lead)
            if got is None or got[1].size < 2:
                continue
            drawn = True
            w0, y = got
            fs = self._fs
            y0 = band.top() + 0.58 * band.height()
            xs = r.left() + ((w0 + np.arange(y.size) / fs) - (t - half)) / (2.0 * half) * r.width()
            ys = np.clip(y0 - y * px_mv, band.top() + 1, band.bottom() - 1)
            p.setRenderHint(QPainter.Antialiasing, True)
            p.setPen(QPen(QColor(_BEAT_COLORS['N']), 1.2))
            p.drawPolyline(self._polyline(xs, ys, r.width()))
            for bt, lab in marks:
                a = max(0, int((bt - 0.08 - w0) * fs))
                b = min(y.size, int((bt + 0.12 - w0) * fs))
                if b - a > 1:
                    p.setPen(QPen(QColor(_BEAT_COLORS.get(lab, '#FFFFFF')), 1.6))
                    p.drawPolyline(self._polyline(xs[a:b], ys[a:b], r.width()))
            p.setRenderHint(QPainter.Antialiasing, False)
            if nb > 1:
                box = QRect(r.left() + 3, band.center().y() - 7, p.fontMetrics().width(lead) + 6, 14)
                p.fillRect(box, QColor(5, 10, 18, 210))
                p.setPen(QColor(UI_MUTED))
                p.drawText(box, Qt.AlignCenter, lead)
        if not drawn:
            p.setPen(QColor(UI_MUTED))
            p.drawText(r, Qt.AlignCenter, "Signal not readable")
        # the texts
        rr = float(it.get('rr') or 0.0)
        lab = str(it.get('label') or '')
        p.setPen(QColor(_BEAT_COLORS.get(lab, UI_TEXT) if lab and lab != 'N' else UI_TEXT))
        p.drawText(QRect(r.left() + 4, r.top() + 3, 40, 14), Qt.AlignLeft | Qt.AlignTop, lab)
        x = r.left() + 6 + p.fontMetrics().width(lab)
        p.setPen(QColor(UI_MUTED))
        if it.get('orig'):              # the doctor's label: the detector's after it
            was = f"(was {it['orig']})"
            p.drawText(QRect(x, r.top() + 3, 70, 14), Qt.AlignLeft | Qt.AlignTop, was)
            x += p.fontMetrics().width(was) + 4
        if it.get('seg'):               # the segment the beat's class is from (its filter's)
            p.drawText(QRect(x, r.top() + 3, 110, 14), Qt.AlignLeft | Qt.AlignTop, f"\u00B7 {it['seg']}")
        p.setPen(QColor(UI_TEXT))
        p.drawText(QRect(r.left() + 4, r.bottom() - 16, 90, 14), Qt.AlignLeft | Qt.AlignBottom,
                   f"{rr:.0f} ms" if rr > 0 else "")
        p.drawText(QRect(r.right() - 94, r.bottom() - 16, 90, 14), Qt.AlignRight | Qt.AlignBottom,
                   f"{int(60000.0 / rr + 1e-9)} bpm" if rr > 0 else "")
        if it.get('value'):
            p.setPen(QColor(UI_MUTED))
            p.drawText(QRect(r.right() - 124, r.top() + 3, 120, 14), Qt.AlignRight | Qt.AlignTop, it['value'])
        # the frame: blue for the chosen tile
        p.setClipping(False)
        if k == self._cur:
            p.setPen(QPen(QColor(UI_ACCENT), 2))
            p.drawRect(r.adjusted(1, 1, -1, -1))
        else:
            p.setPen(QPen(QColor(UI_ACCENT_HOVER if k == self._hover else UI_BORDER), 1))
            p.drawRect(r.adjusted(0, 0, -1, -1))

    @staticmethod
    def _beat_curve(y, xs):
        """A beat's samples with its baseline taken off (their median
        0.15 - 0.05 s before the R peak), for the overlay."""
        base = y[(xs >= -0.15) & (xs <= -0.05)]
        return y - (float(np.median(base)) if base.size else 0.0)

    def _overlay_data(self):
        """The overlay's curves, read once per tiles and leads (not through
        the tiles' cache): [(tile, lead, label, s from the beat, mV)]."""
        items = self._items[:_OVERLAY_MAX]
        key = (tuple(round(float(it['t']), 4) for it in items), self._leads)
        if self._overlay_curves is not None and self._overlay_curves[0] == key:
            return self._overlay_curves[1]
        pre, post = -_OVERLAY_WIN[0], _OVERLAY_WIN[1]
        curves = []
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            for k, it in enumerate(items):
                t = float(it['t'])
                for lead in self._leads:
                    got = self._read_wave(t, lead, pre, post)
                    if got is None or got[1].size < 2:
                        continue
                    xs = got[0] + np.arange(got[1].size) / self._fs - t
                    curves.append((k, lead, str(it.get('label') or ''), xs, self._beat_curve(got[1], xs)))
        finally:
            QApplication.restoreOverrideCursor()
        self._overlay_curves = (key, curves)
        return curves

    def _paint_overlay(self, p: QPainter):
        """The beats one over the other, aligned on the R peak: every 0.2 s
        a dotted line, the R peak a dark yellow one; each lead in its band;
        the normal beats faint green under, the others in their class
        colour, the chosen beat white on top. The curves are drawn once into
        a picture (per tiles, leads, size and gain)."""
        r = self.rect().adjusted(_TILE_GAP, _TILE_GAP, -_TILE_GAP, -_TILE_GAP)
        p.fillRect(r, QColor("#050A12"))
        pre, post = -_OVERLAY_WIN[0], _OVERLAY_WIN[1]
        span = pre + post
        x_of = lambda sec: r.left() + (sec + pre) / span * r.width()
        marks = [round(-pre + 0.2 * i, 1) for i in range(int(round(span / 0.2)) + 1)]
        p.setPen(QPen(QColor(40, 52, 70), 1, Qt.DotLine))
        for sec in marks:
            x = int(round(x_of(sec)))
            p.drawLine(x, r.top() + 18, x, r.bottom() - 16)
        p.setPen(QPen(QColor(_TILE_MARK), 1))
        xc = int(round(x_of(0.0)))
        p.drawLine(xc, r.top() + 18, xc, r.bottom() - 16)
        p.setPen(QColor(UI_MUTED))
        for i, sec in enumerate(marks):             # the end ones inside the frame
            x = int(round(x_of(sec)))
            box, align = QRect(x - 26, r.bottom() - 15, 52, 14), Qt.AlignHCenter
            if i == 0:
                box, align = QRect(x + 3, r.bottom() - 15, 52, 14), Qt.AlignLeft
            elif i == len(marks) - 1:
                box, align = QRect(x - 55, r.bottom() - 15, 52, 14), Qt.AlignRight
            p.drawText(box, align | Qt.AlignBottom, "R" if sec == 0 else f"{sec:+.1f} s")
        plot = QRect(r.left(), r.top() + 18, r.width(), r.height() - 18 - 16)
        nb = len(self._leads)
        band_h = plot.height() / float(nb)
        bands = {lead: QRect(plot.left(), int(round(plot.top() + i * band_h)), plot.width(), int(round(band_h)))
                 for i, lead in enumerate(self._leads)}
        px_mv = _TILE_MV_FRAC * band_h * self._gain

        def draw(painter, xs, y, band, pen):
            ys = np.clip(band.top() + 0.55 * band.height() - y * px_mv, band.top() + 1, band.bottom() - 1)
            painter.setPen(pen)
            painter.drawPolyline(self._polyline(x_of(xs), ys, plot.width()))

        curves = self._overlay_data()
        pix_key = (self._overlay_curves[0], self.width(), self.height(), self._gain)
        if self._overlay_pix is None or self._overlay_pix[0] != pix_key:
            dpr = self.devicePixelRatioF()
            pix = QPixmap(int(self.width() * dpr), int(self.height() * dpr))
            pix.setDevicePixelRatio(dpr)
            pix.fill(Qt.transparent)
            q = QPainter(pix)
            q.setClipRect(plot)
            q.setRenderHint(QPainter.Antialiasing, True)
            for k, lead, lab, xs, y in sorted(curves, key=lambda c: c[2] != 'N'):     # normal ones under
                col = QColor(_BEAT_COLORS.get(lab, '#FFFFFF'))
                col.setAlpha(60 if lab == 'N' else 150)
                draw(q, xs, y, bands[lead], QPen(col, 1))
            q.end()
            self._overlay_pix = (pix_key, pix)
        p.drawPixmap(0, 0, self._overlay_pix[1])
        if 0 <= self._cur < len(self._items):          # the chosen beat: white, on top
            t = float(self._items[self._cur]['t'])
            p.setClipRect(plot)
            p.setRenderHint(QPainter.Antialiasing, True)
            for lead in self._leads:
                got = self._wave(t, lead, pre, post)
                if got is not None and got[1].size > 1:
                    xs = got[0] + np.arange(got[1].size) / self._fs - t
                    draw(p, xs, self._beat_curve(got[1], xs), bands[lead], QPen(QColor('#FFFFFF'), 1.8))
            p.setRenderHint(QPainter.Antialiasing, False)
            p.setClipping(False)
        shown = min(len(self._items), _OVERLAY_MAX)
        more = f" (the first {shown} of {len(self._items)})" if len(self._items) > shown else ""
        p.setPen(QColor(UI_TEXT))
        p.drawText(QRect(r.left() + 6, r.top() + 2, r.width() - 12, 16), Qt.AlignLeft | Qt.AlignVCenter,
                   f"Overlay  \u00B7  {shown} beats{more}  \u00B7  aligned on the R peak  \u00B7  white: the chosen beat")
        p.setPen(QColor(UI_MUTED))
        for lead, band in bands.items():
            p.drawText(QRect(band.right() - 66, band.top() + 2, 60, 14), Qt.AlignRight | Qt.AlignTop, lead)
        p.setPen(QPen(QColor(UI_BORDER), 1))
        p.drawRect(r.adjusted(0, 0, -1, -1))

    @staticmethod
    def _polyline(xs, ys, width: int) -> QPolygonF:
        """The wave as a polyline, cut to each pixel column's lowest and
        highest point when it has more samples than 2 per pixel."""
        if xs.size > 2 * max(1, width):
            col = np.floor(xs - xs[0]).astype(int)
            starts = np.r_[0, np.flatnonzero(np.diff(col)) + 1]
            lo, hi = np.minimum.reduceat(ys, starts), np.maximum.reduceat(ys, starts)
            xc = xs[starts]
            xs = np.repeat(xc, 2)
            ys = np.column_stack((lo, hi)).ravel()
        return QPolygonF([QPointF(float(x), float(y)) for x, y in zip(xs, ys)])

    # -- input --------------------------------------------------------------
    def resizeEvent(self, event):
        self._update_bar()
        super().resizeEvent(event)

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.setFocus()
            k = self._tile_at(event.pos())
            if k >= 0:
                self.tile_clicked.emit(k)

    def mouseDoubleClickEvent(self, event):
        # a tile (the overlay: the chosen beat) on the 12 leads
        if event.button() == Qt.LeftButton:
            k = self._cur if self._overlay else self._tile_at(event.pos())
            if k >= 0:
                self.tile_double_clicked.emit(k)

    def contextMenuEvent(self, event):
        # a right-click on a tile (the overlay: the chosen beat): its label menu
        k = self._cur if self._overlay else self._tile_at(event.pos())
        if k >= 0:
            self.setFocus()
            self.tile_menu_requested.emit(k, event.globalPos())
        event.accept()

    def mouseMoveEvent(self, event):
        k = self._tile_at(event.pos())
        if k != self._hover:
            self._hover = k
            self.update()

    def leaveEvent(self, event):
        if self._hover != -1:
            self._hover = -1
            self.update()
        super().leaveEvent(event)

    def wheelEvent(self, event):
        steps = event.angleDelta().y() / 120.0
        if steps and not self._overlay:
            self._set_first_row(self._first_row - int(round(steps)))
        event.accept()

    def keyPressEvent(self, event):
        host = self.parent()
        while host is not None and not hasattr(host, "_rr_step_beat"):
            host = host.parent()
        page = _TILE_COLS * self._rows_visible()
        step = {Qt.Key_Left: -1, Qt.Key_Right: 1, Qt.Key_Up: -_TILE_COLS, Qt.Key_Down: _TILE_COLS,
                Qt.Key_PageUp: -page, Qt.Key_PageDown: page}.get(event.key())
        if host is not None and step:
            host._rr_step_beat(step)
            return
        super().keyPressEvent(event)


def _tile_combo(items, current: str, tip: str) -> QComboBox:
    """A small drop-down of the tiles' toolbar in the app's theme -- the
    open list styled on itself, its rows by a styled delegate (the
    platform's own rows kept dark text; as TEMPLATE's _ask_item)."""
    from PyQt5.QtWidgets import QStyledItemDelegate
    combo = QComboBox()
    combo.addItems(list(items))
    combo.setCurrentText(current)
    combo.setToolTip(tip)
    combo.setCursor(Qt.PointingHandCursor)
    combo.setFixedHeight(26)
    combo.setStyleSheet(
        f"QComboBox {{ background:{UI_PANEL_ALT}; color:{UI_TEXT}; border:1px solid {UI_BORDER};"
        f" border-radius:6px; padding:2px 8px; font-size:12px; font-weight:bold; }}"
        f"QComboBox:hover, QComboBox:focus, QComboBox:on {{ border-color:{UI_ACCENT}; }}")
    combo.setItemDelegate(QStyledItemDelegate(combo))
    combo.view().setStyleSheet(
        f"QAbstractItemView {{ background:{UI_PANEL}; color:{UI_TEXT}; border:1px solid {UI_BORDER}; outline:0; }}"
        f"QAbstractItemView::item {{ color:{UI_TEXT}; padding:3px 6px; }}"
        f"QAbstractItemView::item:hover, QAbstractItemView::item:selected {{ background:#1E3A5F; color:#FFFFFF; }}")
    return combo


class _LeadStrip(ECGStripCanvas):
    """The app's strip with the tiles' marks drawn on top: a dark yellow
    line through the chosen beat and each detector beat's class letter (the
    strip's own badges are for the Full Disclosure's manual marks only).
    Placed as the strip places its samples (x = sample x width / (n - 1))."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._marks = None              # (the chosen beat s, [(s, label)]) -- set_marks

    def set_marks(self, t: float, beats):
        self._marks = (float(t), list(beats))
        self.update()

    def paintEvent(self, event):
        super().paintEvent(event)
        n = int(getattr(self, '_raw_data', np.zeros(0)).size)
        if not self._marks or n < 2:
            return
        fs = float(getattr(self, '_fs', 500.0) or 500.0)
        x_of = lambda sec: (sec - float(self._start_sec)) * fs * self.width() / float(n - 1)
        t, beats = self._marks
        p = QPainter(self)
        p.setPen(QPen(QColor(_TILE_MARK), 1))
        x = int(round(x_of(t)))
        p.drawLine(x, 0, x, self.height())
        font = p.font()
        font.setPixelSize(10)
        font.setBold(True)
        p.setFont(font)
        for sec, lab in beats:
            x = int(round(x_of(sec)))
            p.setPen(QColor(_BEAT_COLORS.get(lab, UI_TEXT) if lab != 'N' else UI_MUTED))
            p.drawText(QRect(x - 10, 1, 20, 12), Qt.AlignHCenter | Qt.AlignTop, lab)
        p.end()


class _TwelveLeadDialog(QDialog):
    """A beat of the tiles on all 12 leads (double-click a tile; 2026-12-08,
    the user's phase 3): the TEMPLATE tab's Template View cells -- the app's
    strip per lead (its display filter with the recording around it, one
    gain on every lead), 4 rows of 3 --, the beat in the middle +- the
    tiles' span, a dark yellow line through it and every beat's class on top
    (_LeadStrip). It stays open beside the tab and follows the chosen beat
    (a click on a tile, Prev / Next, Left / Right here or on the tiles)."""

    _LEADS = ("I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6")
    _CONTEXT_SEC = 2.0                  # real samples each side for the strips' filters

    def __init__(self, parent, step):
        super().__init__(parent)
        self._step = step               # the panel's _rr_step_beat
        self._path = ""
        self._reader = None
        self.setWindowTitle("12-lead view")
        self.setWindowFlags(self.windowFlags() & ~Qt.WindowContextHelpButtonHint)
        self.setStyleSheet(f"QDialog{{background:{UI_PANEL};}}")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 10, 12, 12)
        lay.setSpacing(8)
        head = QHBoxLayout()
        title = QLabel("12-lead view")
        title.setStyleSheet(f"QLabel{{color:{UI_TEXT};font-size:13px;font-weight:bold;background:transparent;"
                            f"border:none;border-left:3px solid {UI_ACCENT};padding:4px 10px;}}")
        head.addWidget(title)
        self._info = QLabel("")
        self._info.setStyleSheet(f"color:{UI_TEXT};font-size:12px;font-weight:bold;background:transparent;border:none;padding:0 8px;")
        head.addWidget(self._info, 1)
        for text, d in (("\u25C0  Prev", -1), ("Next  \u25B6", 1)):
            b = QPushButton(text)
            b.setStyleSheet(_rank_btn_style(False) + f"QPushButton{{border:1px solid {UI_BORDER};}}")
            b.setCursor(Qt.PointingHandCursor)
            b.setFixedHeight(26)
            b.setAutoDefault(False)
            b.clicked.connect(lambda _c, d=d: self._step(d))
            head.addWidget(b)
        lay.addLayout(head)
        grid = QGridLayout()
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(8)
        self._canvases = []
        for i, lead in enumerate(self._LEADS):
            frame = QFrame()
            frame.setObjectName("hgLeadFrame")
            frame.setStyleSheet(f"QFrame#hgLeadFrame{{background:qlineargradient(x1:0,y1:0,x2:0,y2:1,"
                                f"stop:0 {UI_PANEL_ALT}, stop:1 {UI_CARD});border:1px solid {UI_BORDER};"
                                f"border-radius:10px;}}")
            fl = QVBoxLayout(frame)
            fl.setContentsMargins(6, 4, 6, 6)
            fl.setSpacing(4)
            tag = QLabel(lead)
            tag.setStyleSheet(f"color:{UI_TEXT};font-size:11px;font-weight:bold;background:transparent;border:none;")
            fl.addWidget(tag)
            c = _LeadStrip(height=60, color=COL_GREEN, pen_width=1.0, lead_name=lead, show_vertical_lines=False,
                           show_annotations=True, show_rr_numbers=False, disable_all_coloring=False)
            c.set_paper_speed(25)
            c.set_gain(1.5)                     # the Template View's
            c.setMinimumHeight(60)
            c.setMaximumHeight(16777215)
            c.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
            fl.addWidget(c, 1)
            grid.addWidget(frame, i // 3, i % 3)
            self._canvases.append(c)
        lay.addLayout(grid, 1)
        self.resize(1280, 860)

    def show_beat(self, path: str, t: float, half: float, beats, info: str):
        """The beat at t (s) on the 12 leads, t +- half; `beats` [(s,
        label)] in that span (their badges); `info` the line on top."""
        self._info.setText(info)
        if path != self._path:
            self._close_reader()
            self._path = path
        try:
            if self._reader is None and self._path and os.path.exists(self._path):
                from ..file_format import ECGHFileReader
                self._reader = ECGHFileReader(self._path)
            rd = self._reader
            if rd is None:
                return
            fs = float(rd.fs or 500)
            a, b = max(0.0, t - half), min(float(rd.duration_sec), t + half)
            ca, cb = max(0.0, a - self._CONTEXT_SEC), min(float(rd.duration_sec), b + self._CONTEXT_SEC)
            raw = rd.read_range(ca, cb)
            names = list(getattr(rd, 'lead_names', []) or []) or list(self._LEADS)
        except Exception as e:
            print(f"[Histogram] 12-lead view not read: {e}")
            return
        i0, i1 = int(round((a - ca) * fs)), int(round((b - ca) * fs))
        ann = [{"timestamp": float(bt), "label": lab, "short_code": lab, "type": "beat"} for bt, lab in beats]
        x = np.arange(max(0, i1 - i0), dtype=float) / fs
        for lead, c in zip(self._LEADS, self._canvases):
            row = names.index(lead) if lead in names else -1
            if 0 <= row < raw.shape[0]:
                y = np.asarray(raw[row], dtype=float)
                c.set_data(x, y[i0:i1], beat_annotations=ann, start_sec=a,
                           context_before=y[:i0], context_after=y[i1:])
            else:
                c.set_data(x, np.zeros(x.size), beat_annotations=[], start_sec=a)
            c.set_marks(t, beats)

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key_Left, Qt.Key_Right):
            self._step(-1 if event.key() == Qt.Key_Left else 1)
            return
        super().keyPressEvent(event)

    def _close_reader(self):
        if self._reader is not None:
            try:
                self._reader.close()
            except Exception:
                pass
            self._reader = None

    def done(self, r):
        self._close_reader()        # opened again by the next show_beat
        super().done(r)


class _SearchBeatsDialog(QDialog):
    """Search beats (the clinical Holter's; 2026-12-08, the user): the
    beats whose R-R lies in a range, of the ticked classes, inside a time
    span (system time) -- the app's own small dialog in its theme, as the
    HRV tab's Insert period box. `last`: the settings it opens with."""

    def __init__(self, parent, start_epoch, duration: float, last: dict, show_classes: bool = True):
        super().__init__(parent)
        from PyQt5.QtCore import QDate, QDateTime, QTime
        from PyQt5.QtWidgets import QCheckBox, QDateTimeEdit
        from .holter_hrv import _dialog_style
        self.setWindowTitle("Search beats")
        self.setStyleSheet(f"QDialog{{background:{UI_PANEL};}}" + _dialog_style()
                           + f"QSpinBox, QDateTimeEdit{{background:{UI_PANEL_ALT};color:{UI_TEXT};"
                             f"border:1px solid {UI_BORDER};border-radius:6px;padding:4px 8px;font-size:12px;}}")
        # times: seconds from the recording's start <-> the edit's date-time
        # (the system time; from 00:00:00 when the start is not known)
        self._t0 = float(start_epoch) if start_epoch else None
        self._base = QDateTime(QDate(2000, 1, 1), QTime(0, 0, 0))
        lay = QVBoxLayout(self)
        lay.setContentsMargins(18, 16, 18, 16)
        lay.setSpacing(10)
        ttl = QLabel("Search beats")
        from ..holter_helpers import _card_title_style
        ttl.setStyleSheet(_card_title_style())
        lay.addWidget(ttl)
        grid = QGridLayout()
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(8)
        row = 0
        self._class_checks = {}
        if show_classes:
            boxes = QHBoxLayout()
            boxes.setSpacing(10)
            for key, (name, tip) in _BEAT_FILTERS.items():
                cb = QCheckBox(name)
                cb.setChecked(key in last['classes'])
                cb.setToolTip(tip)
                cb.setStyleSheet(_check_style(_BEAT_COLORS['Q' if key == 'O' else key]).replace("font-size:11px", "font-size:12px"))
                cb.toggled.connect(self._update_ok)
                self._class_checks[key] = cb
                boxes.addWidget(cb)
            boxes.addStretch(1)
            grid.addWidget(QLabel("Beat type"), row, 0)
            grid.addLayout(boxes, row, 1, 1, 3)
            row += 1
        self._rr_lo, self._rr_hi = QSpinBox(), QSpinBox()
        for w, v in ((self._rr_lo, last['rr'][0]), (self._rr_hi, last['rr'][1])):
            w.setRange(0, 20000)
            w.setSingleStep(10)
            w.setSuffix(" ms")
            w.setValue(int(round(v)))
        grid.addWidget(QLabel("R-R from"), row, 0)
        grid.addWidget(self._rr_lo, row, 1)
        grid.addWidget(QLabel("to"), row, 2)
        grid.addWidget(self._rr_hi, row, 3)
        row += 1
        lo, hi = self._dt(0.0), self._dt(duration, up=True)
        self._from, self._to = QDateTimeEdit(self._dt(last['time'][0])), QDateTimeEdit(self._dt(last['time'][1], up=True))
        for w in (self._from, self._to):
            w.setDisplayFormat('yyyy-MM-dd HH:mm:ss' if self._t0 is not None else 'HH:mm:ss')
            w.setDateTimeRange(lo, hi)
        grid.addWidget(QLabel("From"), row, 0)
        grid.addWidget(self._from, row, 1, 1, 3)
        row += 1
        grid.addWidget(QLabel("To"), row, 0)
        grid.addWidget(self._to, row, 1, 1, 3)
        lay.addLayout(grid)
        btns = QHBoxLayout()
        btns.addStretch(1)
        self._ok, cancel = QPushButton("Search"), QPushButton("Cancel")
        for b in (self._ok, cancel):
            b.setStyleSheet(_style_btn())
            b.setCursor(Qt.PointingHandCursor)
            btns.addWidget(b)
        self._ok.setDefault(True)
        self._ok.clicked.connect(self.accept)
        cancel.clicked.connect(self.reject)
        lay.addLayout(btns)
        self.setMinimumWidth(460)
        self._update_ok()

    def _dt(self, sec: float, up: bool = False):
        """The date-time `sec` seconds into the recording (whole seconds,
        rounded up for an end)."""
        from PyQt5.QtCore import QDateTime
        if self._t0 is not None:
            v = self._t0 + float(sec)
            return QDateTime.fromSecsSinceEpoch(int(math.ceil(v) if up else math.floor(v)))
        return self._base.addSecs(int(math.ceil(sec) if up else math.floor(sec)))

    def _sec(self, dt) -> float:
        """Seconds into the recording of an edit's date-time."""
        if self._t0 is not None:
            return float(dt.toSecsSinceEpoch()) - self._t0
        return float(self._base.secsTo(dt))

    def _update_ok(self, *_):
        """Search needs a class ticked."""
        self._ok.setEnabled(not self._class_checks or any(cb.isChecked() for cb in self._class_checks.values()))

    def search(self) -> dict:
        """{'classes' (the ticked _BEAT_FILTERS keys), 'rr' (lo, hi) ms,
        'time' (start, end) s from the recording's start}; a range given the
        wrong way round turned round."""
        lo, hi = sorted((float(self._rr_lo.value()), float(self._rr_hi.value())))
        a, b = sorted((self._sec(self._from.dateTime()), self._sec(self._to.dateTime())))
        classes = {k for k, cb in self._class_checks.items() if cb.isChecked()} if self._class_checks \
            else set(_BEAT_FILTERS)
        return {'classes': classes, 'rr': (lo, hi), 'time': (a, b)}


class HolterHistogramPanel(QWidget):
    seek_requested = pyqtSignal(float)
    # the doctor gave a beat another label (a tile's right-click menu,
    # beat_label_edits): the main window reads the beats again for the
    # other tabs and the summary numbers
    beat_labels_changed = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setStyleSheet(f"background:{UI_BG};")
        self._metrics = []
        self._rank_mode = ""            # the ranking the tiles are sorted by (_set_rank_mode)
        self._rank_flip = False         # turned round (a second click on the ranking's button)
        self._prem = []                 # per detector beat: its prematurity % (beat_prematurity)
        self._sim = None                # per detector beat: its shape similarity (_SimilarityWorker)
        self._sim_worker = None
        # the R-R histogram on top (_build_rr_chart)
        self._session_dir = ""
        self._rr_beats_key = None
        self._rr_raw_beats = None       # detector beats as saved, sorted, or None
        self._rr_edits_key = None       # the doctor's beat labels' and the segments' files state
        self._rr_beats = None           # detector beats with the doctor's labels, or None
        self._rr_classes = []           # per beat of _rr_beats: its class (lorenz_beats.beat_classes)
        self._rr_intervals = []
        self._rr_bin_of = []
        self._rr_sel = None             # (first, last) bin -- the clicked one
        self._rr_order = []             # interval indices of the selection, in the ranking's order
        self._rr_cur = 0
        self._hist_type = "rr"          # the histogram type (_HIST_TYPES)
        self._filters = set(_BEAT_FILTERS_ON)   # the beat filters ticked (_BEAT_FILTERS)
        self._rr_search = None          # the search shown as tiles (_open_search), or None
        self._search_last = None        # the last search's settings, the dialog opens with them
        self._lead12 = None             # the chosen beat on the 12 leads (_on_tile_double_clicked)
        self._build_ui()
        app = QApplication.instance()
        if app is not None and not getattr(app, '_holter_sim_quit_hooked', False):
            app._holter_sim_quit_hooked = True
            app.aboutToQuit.connect(_stop_similarity_workers)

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
        layout.setSpacing(6)

        self._build_rr_chart(layout)

        # the beats of the chosen bar as tiles (BeatTilesCanvas; 2026-12-08,
        # the user -- was a second histogram of the live chunks' R-R with
        # its RR Interval / Heart Rate / RRI Ratio box and "Selected: ..."
        # line), the ranking buttons sorting them
        title_row = QHBoxLayout()
        self._title_label = QLabel("Beats of the selected bar")
        self._title_label.setStyleSheet(f"QLabel{{color:{UI_TEXT};font-size:14px;font-weight:bold;background:transparent;border:none;border-left:3px solid {UI_ACCENT};padding:2px 10px;}}")
        title_row.addWidget(self._title_label, 1)
        layout.addLayout(title_row)

        btn_row = QHBoxLayout()
        self._rank_buttons = {}
        # one segmented toggle (a rounded frame holding the four buttons)
        rank_group = QFrame()
        rank_group.setObjectName("hgRankGroup")
        rank_group.setStyleSheet(f"QFrame#hgRankGroup{{background:{UI_PANEL_ALT};border:1px solid {UI_BORDER};border-radius:8px;}}")
        rank_lay = QHBoxLayout(rank_group)
        rank_lay.setContentsMargins(3, 3, 3, 3)
        rank_lay.setSpacing(2)
        for mode, (lbl, tip) in self._RANKS.items():
            btn = QPushButton(lbl)
            btn.setCheckable(True)
            btn.setCursor(Qt.PointingHandCursor)
            btn.setFixedHeight(26)
            btn.setStyleSheet(_rank_btn_style(False))
            btn.setToolTip(tip)
            btn.clicked.connect(lambda _, m=mode: self._set_rank_mode(m))
            self._rank_buttons[mode] = btn
            rank_lay.addWidget(btn)
        btn_row.addWidget(rank_group)
        self._rank_status = QLabel("")
        self._rank_status.setStyleSheet(f"color:{UI_MUTED};font-size:11px;font-weight:bold;background:transparent;border:none;padding:0 8px;")
        btn_row.addWidget(self._rank_status)
        btn_row.addStretch()
        # the tiles' lead and gain, the overlay (2026-12-08, the user's
        # phase 3); a double-click on a tile: its 12 leads
        muted = f"color:{UI_MUTED};font-size:11px;font-weight:bold;background:transparent;border:none;padding:0 2px 0 8px;"
        for text, attr, items, current, tip in (
                ("Lead", "_lead_combo", _TILE_LEAD_CHOICES, _TILE_LEAD,
                 "The tiles' lead (II + V1 + V5: three, one under the other); double-click a tile for its 12 leads"),
                ("Gain", "_gain_combo", [f"\u00D7{g:g}" for g in _TILE_GAINS], "\u00D71", "The tiles' amplitude")):
            lbl = QLabel(text)
            lbl.setStyleSheet(muted)
            btn_row.addWidget(lbl)
            combo = _tile_combo(items, current, tip)
            setattr(self, attr, combo)
            btn_row.addWidget(combo)
        self._lead_combo.currentTextChanged.connect(self._on_tile_lead_changed)
        self._gain_combo.currentIndexChanged.connect(self._on_tile_gain_changed)
        btn_row.addSpacing(8)
        self._overlay_btn = QPushButton("Overlay")
        self._overlay_btn.setCheckable(True)
        self._overlay_btn.setCursor(Qt.PointingHandCursor)
        self._overlay_btn.setFixedHeight(26)
        self._overlay_btn.setToolTip(f"The beats one over the other, aligned on the R peak (the first {_OVERLAY_MAX})")
        self._overlay_btn.toggled.connect(self._on_overlay_toggled)
        self._overlay_btn.setStyleSheet(_rank_btn_style(False) + f"QPushButton{{border:1px solid {UI_BORDER};}}")   # the tiles come later
        btn_row.addWidget(self._overlay_btn)
        layout.addLayout(btn_row)

        tiles_frame = QFrame()
        tiles_frame.setObjectName("hgTiles")
        tiles_frame.setStyleSheet(f"QFrame#hgTiles{{background:{COL_BLACK};border:1px solid {UI_BORDER};border-radius:8px;}}")
        tiles_lay = QVBoxLayout(tiles_frame)
        tiles_lay.setContentsMargins(2, 2, 2, 2)
        self._tiles = BeatTilesCanvas()
        self._tiles.tile_clicked.connect(self._on_tile_clicked)
        self._tiles.tile_double_clicked.connect(self._on_tile_double_clicked)
        self._tiles.tile_menu_requested.connect(self._on_tile_menu)
        tiles_lay.addWidget(self._tiles)
        layout.addWidget(tiles_frame, 1)


        stats_frame = QFrame()
        stats_frame.setObjectName("hgStatsCard")
        stats_frame.setStyleSheet(_card_style("QFrame#hgStatsCard"))
        stats_layout = QGridLayout(stats_frame)
        stats_layout.setContentsMargins(10, 8, 10, 8)
        stats_layout.setHorizontalSpacing(8)
        stats_layout.setVerticalSpacing(8)
        self._hist_stats = {}
        for i, (key, lbl) in enumerate([("nns","NNs"),("mean_nn","Mean NN"),
                                         ("sdnn","SDNN"),("sdann","SDANN"),
                                         ("rmssd","rMSSD"),("pnn50","pNN50"),
                                         ("triidx","TRIIDX"),("sdnnidx","SDNNIDX")]):
            col = i % 4
            row = i // 4
            tile = QFrame()
            tile.setObjectName("hgStatTile")
            tile.setStyleSheet(f"QFrame#hgStatTile{{background:{UI_PANEL_ALT};border:1px solid {UI_BORDER};border-radius:8px;}}")
            tile_lay = QVBoxLayout(tile)
            tile_lay.setContentsMargins(12, 6, 12, 6)
            tile_lay.setSpacing(1)
            l = QLabel(lbl)       # HRV names keep their own case (rMSSD, pNN50, NNs)
            l.setStyleSheet(f"color:{UI_MUTED};font-size:10px;font-weight:700;border:none;background:transparent;")
            v = QLabel("?")
            v.setStyleSheet(f"color:{UI_TEXT};font-size:16px;font-weight:bold;border:none;background:transparent;")
            tile_lay.addWidget(l)
            tile_lay.addWidget(v)
            stats_layout.addWidget(tile, row, col)
            self._hist_stats[key] = v
        layout.addWidget(stats_frame)
        # The Lead II strip under the HRV tiles (Replay's window) is taken
        # out (2026-12-09, the user), and with it set_replay_frame: the main
        # window sends Replay's frames only to panels that have it
        # (_broadcast_replay_frame). Replay still goes to a chosen beat.
        self._set_rank_mode("rri")

    # The ranking buttons: what the tiles are sorted by, and its tooltip.
    # Each sorts one way first (_RANK_DESC: the most telling beats on top),
    # a second click on it the other way (the arrow).
    _RANKS = {
        "rri": ("RRI Ranking", "Shortest R-R first (click again: longest first)"),
        "time": ("Time Ranking", "In time order (click again: the latest first)"),
        "prematurity": ("Prematurity Ranking",
                        "Most premature first: how much earlier than the mean of the 8 normal R-R "
                        "intervals before it, in % (click again: the least premature first)"),
        "similarity": ("Similarity Ranking",
                       "Least like the recording's dominant beat first: QRS shape on the QRS leads, "
                       "the detector's measure, 1 = the same (click again: the most alike first)"),
    }
    _RANK_DESC = {"rri": False, "time": False, "prematurity": True, "similarity": False}

    def _set_rank_mode(self, mode: str):
        """A ranking button: the bar's beats sorted by it (_ranked); a click
        on the one already on turns the order round. Similarity is measured
        the first time it is asked for (_start_similarity)."""
        if mode == self._rank_mode:
            self._rank_flip = not self._rank_flip
        else:
            self._rank_mode, self._rank_flip = mode, False
        desc = self._RANK_DESC[mode] != self._rank_flip
        for key, btn in getattr(self, "_rank_buttons", {}).items():
            active = key == mode
            btn.setChecked(active)
            btn.setStyleSheet(_rank_btn_style(active))
            btn.setText(self._RANKS[key][0] + ((" \u25BC" if desc else " \u25B2") if active else ""))
        if mode == "similarity":
            self._start_similarity()
        elif self._sim_worker is None:
            self._rank_status.setText("")
        self._rr_apply_selection(keep_current=True)

    def _rank_value(self, i: int):
        """The ranking's value of interval i (None: not known -- these go
        last)."""
        iv = self._rr_intervals[i]
        if self._rank_mode == "rri":
            return iv['rr']
        if self._rank_mode == "time":
            return iv['t']
        b = iv.get('beat')
        if b is None:
            return None
        if self._rank_mode == "prematurity":
            return self._prem[b] if b < len(self._prem) else None
        if self._rank_mode == "similarity" and self._sim:
            v = self._sim.get(b)
            return None if v is None or np.isnan(v) else float(v)
        return None

    def _ranked(self, sel: list) -> list:
        """The intervals `sel` in the ranking's order (ties and the
        unknown ones in time order, the unknown last)."""
        desc = self._RANK_DESC.get(self._rank_mode, False) != self._rank_flip
        known, unknown = [], []
        for i in sel:
            v = self._rank_value(i)
            (unknown if v is None else known).append((v, i))
        known.sort(key=lambda vi: ((-vi[0] if desc else vi[0]), self._rr_intervals[vi[1]]['t']))
        unknown.sort(key=lambda vi: self._rr_intervals[vi[1]]['t'])
        return [i for _v, i in known] + [i for _v, i in unknown]

    def _value_text(self, i: int) -> str:
        """The ranking's value written on a tile (prematurity / similarity)."""
        if self._rank_mode not in ("prematurity", "similarity"):
            return ""
        v = self._rank_value(i)
        if v is None:
            return ""
        return f"Prem {v:+.0f}%" if self._rank_mode == "prematurity" else f"Sim {v:.2f}"

    def _start_similarity(self):
        """The shape similarity of the recording's beats, measured once per
        saved beats in a thread (_SimilarityWorker); the tiles sorted again
        when it is in."""
        if self._sim is not None or self._sim_worker is not None:
            return
        if not self._rr_beats or not self._session_dir:
            self._rank_status.setText("Similarity needs the analysed beats")
            return
        times = [float(b.get('timestamp', 0.0) or 0.0) for b in self._rr_beats]
        labels = [str(b.get('label', 'N')) for b in self._rr_beats]
        w = _SimilarityWorker(os.path.join(self._session_dir, "recording.ecgh"), times, labels, self._rr_beats_key)
        w.progress.connect(self._on_similarity_progress)
        w.done.connect(self._on_similarity_done)
        self._sim_worker = w
        self._rank_status.setText("Measuring shape similarity ... 0 %")
        w.start()

    def _on_similarity_progress(self, pct: int):
        if self.sender() is self._sim_worker:
            self._rank_status.setText(f"Measuring shape similarity ... {pct} %")

    def _on_similarity_done(self, res):
        w = self.sender()
        if w is not self._sim_worker:
            return                      # another recording's
        self._sim_worker = None
        if w.key != self._rr_beats_key:
            return
        self._sim = res if res is not None else {}
        self._rank_status.setText("" if res is not None else "Shape similarity could not be measured")
        if self._rank_mode == "similarity":
            self._rr_apply_selection(keep_current=False, seek=False)

    def _stop_similarity(self):
        """The recording or its beats changed: a running measurement left to
        end on its own (its result not used), the old one dropped."""
        if self._sim_worker is not None:
            self._sim_worker.stop()
            self._sim_worker = None
        self._sim = None
        if self._rank_mode == "similarity":
            self._rank_status.setText("")

    def update_from_metrics(self, metrics_list: list, session_dir: Optional[str] = None):
        self._metrics = list(metrics_list or [])
        if session_dir is not None:
            self._session_dir = session_dir or ""
        self._fill_stats()
        self._rr_refresh()

    def _build_points(self):
        points = []
        for metric_idx, m in enumerate(self._metrics):
            base_t = float(m.get('t', 0.0) or 0.0)
            label = str((m.get('arrhythmias') or [m.get('label', '')])[0] or '')
            rr_list = [float(v) for v in (m.get('rr_intervals_list') or []) if float(v) > 0]
            if rr_list:
                dur = float(m.get('duration', 0.0) or 0.0)
                step = (dur / max(1, len(rr_list))) if dur > 0 else 0.2
                for sample_idx, rr in enumerate(rr_list):
                    points.append({
                        't': base_t + sample_idx * step,
                        'rr': rr,
                        'metric_idx': metric_idx,
                        'sample_idx': sample_idx,
                        'label': label,
                    })
                continue
            rr_val = float(m.get('rr_ms', 0) or 0)
            if rr_val > 200:
                points.append({
                    't': base_t,
                    'rr': rr_val,
                    'metric_idx': metric_idx,
                    'sample_idx': 0,
                    'label': label,
                })
        return points

    def _fill_stats(self):
        """The HRV tiles: the whole recording's figures from the NN intervals
        of the detector's beats (holter_hrv -- the HRV tab's numbers); the
        live chunks' R-R only when the beats are not saved; "?" without
        either. (Until 2026-12-08 they came with the second histogram's
        drawing and stayed "?" without the live chunks, beats saved or not.)"""
        nn_fig = self._nn_figures()
        if nn_fig is not None:
            fmt = lambda v, nd=0, u=' ms': '-' if v is None else f"{v:.{nd}f}{u}"
            self._hist_stats['nns'].setText(str(nn_fig['nns']))
            self._hist_stats['mean_nn'].setText(fmt(nn_fig['mean_nn']))
            self._hist_stats['sdnn'].setText(fmt(nn_fig['sdnn']))
            self._hist_stats['sdann'].setText(fmt(nn_fig['sdann']))
            self._hist_stats['rmssd'].setText(fmt(nn_fig['rmssd']))
            self._hist_stats['pnn50'].setText(fmt(nn_fig['pnn50'], 2, '%'))
            self._hist_stats['triidx'].setText(fmt(nn_fig['triidx'], 2, ''))
            self._hist_stats['sdnnidx'].setText(fmt(nn_fig['sdnnidx']))
            return
        rr_vals = [p['rr'] for p in self._build_points() if p['rr'] > 200]
        if not rr_vals:
            for key in self._hist_stats:
                self._hist_stats[key].setText('?')
            return
        rr_arr = np.array(rr_vals, dtype=float)
        self._hist_stats['nns'].setText(str(len(rr_arr)))
        self._hist_stats['mean_nn'].setText(f"{rr_arr.mean():.0f} ms")
        self._hist_stats['sdnn'].setText(f"{rr_arr.std():.0f} ms")
        self._hist_stats['sdann'].setText('?')
        d = np.diff(rr_arr)
        rmssd = np.sqrt(np.mean(d ** 2)) if len(d) > 0 else 0.0
        self._hist_stats['rmssd'].setText(f"{rmssd:.0f} ms")
        pnn50 = 100.0 * np.sum(np.abs(d) > 50) / len(d) if len(d) > 0 else 0.0
        self._hist_stats['pnn50'].setText(f"{pnn50:.2f}%")
        self._hist_stats['triidx'].setText('?')
        self._hist_stats['sdnnidx'].setText('?')

    def _nn_figures(self):
        """The whole recording's time-domain HRV from its NN intervals
        (holter_hrv.hrv_figures, recording_nn), worked out again when the
        saved beats, the auto segments or the doctor's segment or beat labels
        change (the NNs leave out the AF / SVT / VT segments' beats); None
        without saved beats."""
        sd = getattr(self, '_session_dir', '') or ''
        if not sd:
            return None
        cached = getattr(self, '_nn_fig_cache', None)
        path = os.path.join(sd, 'recording.ecgh')
        try:
            stamp = (path, os.path.getmtime(os.path.join(sd, 'ectopic_beats_cache.json')))
        except OSError:
            return None
        from ..auto_segment_edits import EDITS_FILENAME
        for name in ('auto_segments_cache.json', EDITS_FILENAME):
            try:
                stamp += (os.path.getmtime(os.path.join(sd, name)),)
            except OSError:
                stamp += (None,)
        from ..beat_label_edits import edits_state
        stamp += (edits_state(sd),)
        if cached and cached[0] == stamp:
            return cached[1]
        fig = None
        try:
            from .holter_hrv import hrv_figures, recording_nn
            nn = recording_nn(path)
            if nn is not None and nn['nn'].size:
                fig = hrv_figures(nn, 0.0, float(nn['t'][-1]) + 1.0)
        except Exception as e:
            print(f"[Histogram] NN HRV not computed: {e}")
        self._nn_fig_cache = (stamp, fig)
        return fig

    # ------------------------------------------------------------------
    # The histogram on top of the tab, as clinical Holter systems draw it:
    # every R-R interval of the recording -- the PVC / PAC detector's beats,
    # the ones Lorenz and the report use (the live 5 s chunks only while it
    # has none) -- as R-R Interval, RRI Ratio or Heart Rate (_HIST_TYPES,
    # the buttons top left) on a fixed axis, log count axis by default;
    # only the ticked beat filters' classes (Normal (N) / SVE / VE / Paced /
    # AF / AFL / Other, bottom right; 2026-12-08, the user) -- the report's
    # beat classes (lorenz_beats.beat_classes; 2026-12-09, the user: it was
    # the detector's label, "Common"). Click a bar: its beats as
    # tiles under it (BeatTilesCanvas) in the ranking's order, "Current:
    # No.k/N", Replay on beat k; Prev / Next (Left / Right)
    # or a click on a tile go through them. Search beats: the beats of an
    # R-R range, classes and time span as the tiles instead (_open_search).
    # Right-click a tile: the doctor gives its beat another label (N / S /
    # V / Q, beat_label_edits; 2026-12-09, the user), saved and read by
    # every tab and the report (_on_tile_menu).
    # Dual mark: the other unit under the axis labels (bpm under R-R, ms
    # under heart rate), as the clinical Holter (2026-12-08, the user; it
    # was two clicks selecting every bin between them).
    # ------------------------------------------------------------------
    def _build_rr_chart(self, layout):
        from PyQt5.QtWidgets import QCheckBox
        chart = QFrame()
        chart.setObjectName("hgRRChart")
        chart.setStyleSheet(f"QFrame#hgRRChart{{background:{COL_BLACK};border:1px solid {UI_BORDER};border-radius:8px;}}")
        chart_lay = QVBoxLayout(chart)
        chart_lay.setContentsMargins(6, 4, 6, 4)
        chart_lay.setSpacing(2)
        head = QHBoxLayout()
        # the histogram types: one segmented toggle, as the ranking's
        type_group = QFrame()
        type_group.setObjectName("hgTypeGroup")
        type_group.setStyleSheet(f"QFrame#hgTypeGroup{{background:{UI_PANEL_ALT};border:1px solid {UI_BORDER};border-radius:7px;}}")
        type_lay = QHBoxLayout(type_group)
        type_lay.setContentsMargins(2, 2, 2, 2)
        type_lay.setSpacing(2)
        self._type_buttons = {}
        for key, (name, _spec) in _HIST_TYPES.items():
            b = QPushButton(name)
            b.setCheckable(True)
            b.setCursor(Qt.PointingHandCursor)
            b.setFixedHeight(22)
            b.clicked.connect(lambda _c, k=key: self._rr_set_type(k))
            self._type_buttons[key] = b
            type_lay.addWidget(b)
        head.addWidget(type_group)
        head.addStretch(1)
        self._rr_head = QLabel("Histogram Type: R-R Interval")
        self._rr_head.setStyleSheet(f"color:{UI_TEXT};font-size:12px;background:transparent;border:none;")
        head.addWidget(self._rr_head)
        head.addStretch(1)
        check_style = _check_style()
        self._rr_dual = QCheckBox("Dual mark")
        self._rr_dual.setStyleSheet(check_style)
        self._rr_dual.toggled.connect(self._rr_on_dual_toggled)
        head.addWidget(self._rr_dual)
        self._rr_log = QCheckBox("log")
        self._rr_log.setChecked(True)
        self._rr_log.setStyleSheet(check_style)
        self._rr_log.toggled.connect(lambda _c: self._rr_draw())
        head.addWidget(self._rr_log)
        chart_lay.addLayout(head)
        self._rr_canvas = RRHistogramCanvas()
        # a slim strip, as clinical Holter systems show it (a little taller
        # than theirs); the chart below takes the rest of the height
        self._rr_canvas.setFixedHeight(130)
        self._rr_canvas.bin_clicked.connect(self._rr_on_bin_clicked)
        chart_lay.addWidget(self._rr_canvas, 1)
        nav = QHBoxLayout()
        nav.setSpacing(6)
        for text, d in (("\u25C0  Prev", -1), ("Next  \u25B6", 1)):
            b = QPushButton(text)
            b.setStyleSheet(_rank_btn_style(False) + f"QPushButton{{border:1px solid {UI_BORDER};}}")
            b.setCursor(Qt.PointingHandCursor)
            b.setFixedHeight(24)
            b.clicked.connect(lambda _c, d=d: self._rr_step_beat(d))
            nav.addWidget(b)
        self._rr_info = QLabel("Click a bar to see its beats")
        self._rr_info.setStyleSheet(f"color:{UI_MUTED};font-size:11px;font-weight:bold;background:transparent;border:none;padding:0 6px;")
        nav.addWidget(self._rr_info)
        nav.addStretch()
        # the beat filters (ticked in the class's colour) and Search beats
        self._filter_checks = {}
        for key, (name, tip) in _BEAT_FILTERS.items():
            cb = QCheckBox(name)
            cb.setChecked(key in self._filters)
            cb.setToolTip(tip)
            cb.setCursor(Qt.PointingHandCursor)
            cb.setStyleSheet(_check_style(_BEAT_COLORS['Q' if key == 'O' else key]))
            cb.toggled.connect(lambda on, k=key: self._rr_on_filter_toggled(k, on))
            self._filter_checks[key] = cb
            nav.addWidget(cb)
        nav.addSpacing(8)
        search = QPushButton("Search beats")
        search.setStyleSheet(_rank_btn_style(False) + f"QPushButton{{border:1px solid {UI_BORDER};}}")
        search.setCursor(Qt.PointingHandCursor)
        search.setFixedHeight(24)
        search.setToolTip("Find the beats of an R-R range, beat types and time span; they show as the tiles")
        search.clicked.connect(self._open_search)
        nav.addWidget(search)
        chart_lay.addLayout(nav)
        layout.addWidget(chart, 0)
        self._rr_style_type_buttons()

    def _rr_refresh(self):
        self._rr_load_beats()
        self._rr_draw()

    def _rr_load_beats(self):
        """The detector's beats of the open recording, read once per saved
        file (ectopic_beats_detector.get_cached_ectopic_beats), with the
        doctor's beat labels (beat_label_edits), and their classes -- the
        report's and the Lorenz plots' (lorenz_beats.beat_classes against
        the auto segments with the doctor's segment labels; the labels'
        alone when the segments are not saved). Both made again when the
        beat labels or the segments change, the beats, a search, the
        similarity and the 12-lead view kept; None when not analysed or
        live."""
        from ..beat_label_edits import apply_beat_edits, edits_state
        sd = self._session_dir
        cache = os.path.join(sd, "ectopic_beats_cache.json") if sd else ""
        try:
            key = (sd, os.path.getmtime(cache)) if cache and os.path.exists(cache) else (sd, None)
        except OSError:
            key = (sd, None)
        new_file = key != self._rr_beats_key
        edits = (edits_state(sd), _files_state(sd, _SEGMENT_FILES))
        if not new_file and edits == self._rr_edits_key:
            return
        if new_file:
            self._rr_beats_key = key
            self._rr_raw_beats = None
            self._stop_similarity()
            self._rr_search = self._search_last = None      # a search's times are its recording's
            if self._lead12 is not None:
                self._lead12.close()
            if key[1] is not None:
                try:
                    from ..ectopic_beats_detector import get_cached_ectopic_beats
                    beats = get_cached_ectopic_beats(os.path.join(sd, "recording.ecgh"))
                    if beats:
                        self._rr_raw_beats = sorted(beats, key=lambda b: float(b.get('timestamp', 0.0) or 0.0))
                except Exception as e:
                    print(f"[Histogram] Could not read the beats: {e}")
        self._rr_edits_key = edits
        self._rr_beats = apply_beat_edits(self._rr_raw_beats, sd) if self._rr_raw_beats else None
        segments = []
        if self._rr_beats:
            try:
                from ..auto_segment_edits import edited_segments_for
                segments = edited_segments_for(os.path.join(sd, "recording.ecgh")) or []
            except Exception as e:
                print(f"[Histogram] Could not read the auto segments: {e}")
        from ..lorenz_beats import beat_classes
        self._rr_classes = beat_classes(self._rr_beats, segments) if self._rr_beats else []
        # the tiles' recording and beats; the beats' prematurity (it reads
        # the labels: the normal R-R before a beat). The similarity is not
        # measured again on a label change: its dominant beat is the median
        # of 80 normal beats, one label more or less hardly moves it.
        times = [float(b.get('timestamp', 0.0) or 0.0) for b in (self._rr_beats or [])]
        labels = [str(b.get('label', 'N')) for b in (self._rr_beats or [])]
        self._prem = beat_prematurity(times, labels)
        if new_file:
            self._tiles.set_recording(sd, times, labels)
            if self._rank_mode == "similarity":
                self._start_similarity()
        else:
            self._tiles.set_labels(labels)

    def _rr_build_intervals(self):
        """{'t' (its ending beat, s), 'rr' ms, 'label', 'cls' (its beat
        filter: the ending beat's class's, _FILTER_OF_CLASS; '' live), 'seg'
        (the segment that gave the beat its class, when not its label: "VT",
        "AF / AFL", "Artifact", ...; else absent), 'beat' (the ending beat's
        index in the detector's beats), 'ratio' (rr / the R-R before it;
        None when that one is not an interval here), 'orig' (the detector's
        label when the doctor changed the ending beat's; else absent)} of
        every interval: consecutive detector beats (with the doctor's
        labels), the first not Q (after a Q beat no beat starts the
        interval); else the live chunks' RR (_build_points; 'beat' None)."""
        out = []
        if self._rr_beats:
            classes = self._rr_classes
            prev = None                 # the interval before: (its ending beat, its R-R)
            for j in range(1, len(self._rr_beats)):
                a, b = self._rr_beats[j - 1], self._rr_beats[j]
                la, lb = str(a.get('label', 'N')), str(b.get('label', 'N'))
                rr = (float(b['timestamp']) - float(a['timestamp'])) * 1000.0
                if la == 'Q' or rr <= 0:
                    continue
                ratio = rr / prev[1] if prev is not None and prev[0] == j - 1 else None
                c = classes[j] if j < len(classes) else _CLASS_OF_LABEL.get(lb, 'Other')
                iv = {'t': float(b['timestamp']), 'rr': rr, 'label': lb, 'cls': _FILTER_OF_CLASS.get(c, 'O'),
                      'beat': j, 'ratio': ratio}
                if c != _CLASS_OF_LABEL.get(lb, 'Other'):
                    iv['seg'] = _SEGMENT_OF_CLASS.get(c, c)
                if b.get('edited'):
                    iv['orig'] = str(b.get('original_label', ''))
                out.append(iv)
                prev = (j, rr)
            return out
        last = None
        for pnt in self._build_points():
            rr = float(pnt['rr'])
            out.append({'t': float(pnt['t']), 'rr': rr, 'label': '', 'cls': '', 'beat': None,
                        'ratio': rr / last if last and rr > 0 else None})
            last = rr if rr > 0 else None
        return out

    def _rr_value(self, iv):
        """An interval on the histogram type's axis; None when it has no
        value there (the RRI Ratio without the R-R before it)."""
        if self._hist_type == "ratio":
            return iv.get('ratio')
        if self._hist_type == "hr":
            return 60000.0 / iv['rr'] if iv['rr'] > 0 else None
        return iv['rr']

    def _rr_draw(self):
        """The histogram of the intervals of the ticked beat filters (the
        live chunks' all) on the type's axis; each interval's bin in
        _rr_bin_of, -1 when not counted."""
        spec = _HIST_TYPES[self._hist_type][1]
        lo, hi, step, _unit, _tick = spec
        n_bins = len(_hist_bin_edges(lo, hi, step)) + 1
        self._rr_intervals = self._rr_build_intervals()
        counts = [0] * n_bins
        self._rr_bin_of = []
        for iv in self._rr_intervals:
            v = self._rr_value(iv)
            if v is None or (iv['cls'] and iv['cls'] not in self._filters):
                self._rr_bin_of.append(-1)
                continue
            # bins (a, b]: <= lo -> 0, (lo, lo+step] -> 1, ..., > hi -> last
            if v <= lo:
                k = 0
            elif v > hi:
                k = n_bins - 1
            else:
                k = min(n_bins - 2, int(math.ceil((v - lo) / step - 1e-9)))
            self._rr_bin_of.append(k)
            counts[k] += 1
        self._rr_canvas.set_data(counts, spec, self._rr_log.isChecked())
        if self._rr_sel is not None or self._rr_search is not None:
            self._rr_apply_selection(keep_current=True)
        else:
            self._rr_order, self._rr_cur = [], 0
            self._rr_update_head()
            self._rr_fill_tiles()

    def _rr_style_type_buttons(self):
        """The type buttons (the chosen one lit); Dual mark only where there
        is a second unit."""
        for key, b in self._type_buttons.items():
            on = key == self._hist_type
            b.setChecked(on)
            b.setStyleSheet(_rank_btn_style(on))
        unit = _HIST_TYPES[self._hist_type][1][3]
        self._rr_dual.setEnabled(unit in ("ms", "bpm"))
        self._rr_dual.setToolTip({"ms": "The heart rate (bpm) under each R-R",
                                  "bpm": "The R-R (ms) under each heart rate"}.get(unit, "A ratio has no second unit"))

    def _rr_set_type(self, key: str):
        """A type button: the histogram on its axis; the chosen bar let go
        (its bins are another axis's), a search kept."""
        if key not in _HIST_TYPES:
            return
        if key != self._hist_type:
            self._hist_type = key
            self._rr_sel = None
            self._rr_canvas.set_selection(None)
        self._rr_style_type_buttons()
        self._rr_draw()

    def _rr_on_filter_toggled(self, key: str, on: bool):
        """A beat filter: its class's intervals counted or not; the chosen
        bar's tiles follow, a search keeps its own classes."""
        if on:
            self._filters.add(key)
        else:
            self._filters.discard(key)
        self._rr_draw()

    def _rr_on_dual_toggled(self, checked):
        """Dual mark: the other unit's row under the axis labels on / off
        (the clinical Holter's; 2026-12-08, the user -- it was two clicks
        selecting every bin between them). The selection, the beat on
        screen and the head stay."""
        self._rr_canvas.set_bpm_row(checked)

    def _open_search(self):
        """Search beats (_SearchBeatsDialog, opening with the last search or
        the ticked filters, any R-R, the whole recording): its beats as the
        tiles in the ranking's order, the bars they are in blue, Replay on
        the first."""
        if not self._rr_intervals:
            from .holter_hrv import themed_message_box
            themed_message_box(self, QMessageBox.Information, "Search beats", "There are no R-R intervals to search.")
            return
        # the span: to the recording's last beat (after the last interval
        # there can be Q beats only)
        end = max([iv['t'] for iv in self._rr_intervals]
                  + [float(b.get('timestamp', 0.0) or 0.0) for b in (self._rr_beats or [])[-1:]])
        start = _recording_start_time(self._session_dir) if self._session_dir else None
        last = self._search_last or {'classes': set(self._filters), 'rr': (0.0, 20000.0), 'time': (0.0, end)}
        dlg = _SearchBeatsDialog(self, start, end, last, show_classes=bool(self._rr_beats))
        if dlg.exec_() != QDialog.Accepted:
            return
        self._rr_search = self._search_last = dlg.search()
        self._rr_sel = None
        self._rr_apply_selection()

    @staticmethod
    def _search_match(iv, s) -> bool:
        """An interval in a search: its class (live: any), R-R and time."""
        if iv['cls'] and iv['cls'] not in s['classes']:
            return False
        return s['rr'][0] <= iv['rr'] <= s['rr'][1] and s['time'][0] <= iv['t'] <= s['time'][1]

    def _search_text(self, s) -> str:
        """A search in a line: "R-R 1500~20000 ms  ·  VE  ·  15:04:51~15:35:10"."""
        def when(t):
            return _format_system_time(self._session_dir, t) if self._session_dir else _sec_to_hms(t)
        parts = [f"R-R {s['rr'][0]:.0f}~{s['rr'][1]:.0f} ms"]
        if self._rr_beats:
            parts.append(", ".join(_BEAT_FILTERS[k][0] for k in _BEAT_FILTERS if k in s['classes']))
        parts.append(f"{when(max(0.0, s['time'][0]))}~{when(max(0.0, s['time'][1]))}")
        return "  \u00B7  ".join(parts)

    def _rr_members(self) -> list:
        """The intervals the tiles show: the search's, or the chosen bar's."""
        if self._rr_search is not None:
            return [i for i, iv in enumerate(self._rr_intervals) if self._search_match(iv, self._rr_search)]
        if self._rr_sel is None:
            return []
        a, b = self._rr_sel
        return [i for i, k in enumerate(self._rr_bin_of) if a <= k <= b]

    def _rr_on_bin_clicked(self, idx: int):
        """A click on a bar: its beats (the bin), a search let go; off the
        bars: none."""
        self._rr_search = None
        if idx < 0:
            self._rr_sel, self._rr_order, self._rr_cur = None, [], 0
            self._rr_canvas.set_selection(None)
            self._rr_update_head()
            self._rr_fill_tiles()
            return
        self._rr_sel = (idx, idx)
        self._rr_apply_selection()

    def _rr_apply_selection(self, keep_current: bool = False, seek: Optional[bool] = None):
        """The chosen bar's (or the search's) beats in the ranking's order
        (No.1 = the first tile); `keep_current` keeps the beat on screen
        chosen, else No.1; Replay goes to it when `seek` (default:
        not keeping)."""
        if self._rr_sel is None and self._rr_search is None:
            return
        cur_t = None
        if keep_current and self._rr_order and self._rr_cur < len(self._rr_order) \
                and self._rr_order[self._rr_cur] < len(self._rr_intervals):
            cur_t = self._rr_intervals[self._rr_order[self._rr_cur]]['t']
        self._rr_order = self._ranked(self._rr_members())
        self._rr_cur = 0
        if cur_t is not None:
            for j, i in enumerate(self._rr_order):
                if abs(self._rr_intervals[i]['t'] - cur_t) < 1e-6:
                    self._rr_cur = j
                    break
        if self._rr_search is not None:
            # the bars the search's beats are in (on this type's axis)
            self._rr_canvas.set_selection({self._rr_bin_of[i] for i in self._rr_order if self._rr_bin_of[i] >= 0})
        else:
            self._rr_canvas.set_selection(self._rr_sel)
        self._rr_fill_tiles()
        self._rr_show_current(seek=(not keep_current) if seek is None else seek)

    def _rr_fill_tiles(self):
        """The tiles of the chosen bar's (or the search's) beats in the
        ranking's order; each shows its beat +- the longest R-R among them +
        0.35 s (_TILE_HALF_SEC), so the beat before it is on the tile."""
        if self._rr_sel is None and self._rr_search is None:
            self._title_label.setText("Beats of the selected bar")
            self._tiles.set_tiles([], _TILE_HALF_SEC[0], "Click a bar of the histogram to see its beats")
            return
        if self._rr_search is not None:
            self._title_label.setText(f"Search results  \u00B7  {self._search_text(self._rr_search)}  \u00B7  {len(self._rr_order)}")
            empty = "No beats match the search"
        else:
            rng = self._rr_canvas.bin_label(self._rr_sel[0], self._rr_sel[1])
            self._title_label.setText(f"Beats of the selected bar  \u00B7  {rng}  \u00B7  {len(self._rr_order)}")
            empty = "No beats in this range"
        items = []
        longest = 0.0
        for i in self._rr_order:
            iv = self._rr_intervals[i]
            longest = max(longest, iv['rr'])
            it = {'t': iv['t'], 'rr': iv['rr'], 'label': iv.get('label', ''), 'value': self._value_text(i)}
            for k in ('orig', 'seg'):
                if iv.get(k):
                    it[k] = iv[k]
            items.append(it)
        half = min(_TILE_HALF_SEC[1], max(_TILE_HALF_SEC[0], longest / 1000.0 + 0.35))
        self._tiles.set_tiles(items, half, empty)

    def _on_tile_clicked(self, k: int):
        """A tile: its beat chosen, Replay on it."""
        if 0 <= k < len(self._rr_order):
            self._rr_cur = k
            self._rr_show_current(seek=True)

    def _on_tile_double_clicked(self, k: int):
        """A tile double-clicked: its beat chosen and on the 12 leads
        (_TwelveLeadDialog -- it stays open and follows the chosen beat)."""
        if not (0 <= k < len(self._rr_order)) or not self._session_dir:
            return
        if self._lead12 is None:
            self._lead12 = _TwelveLeadDialog(self, self._rr_step_beat)
        self._rr_cur = k
        self._rr_show_current(seek=True)
        self._update_twelve_lead()
        self._lead12.show()
        self._lead12.raise_()
        self._lead12.activateWindow()

    def _on_tile_menu(self, k: int, global_pos):
        """A right-click on a tile: its beat chosen (Replay on it) and the
        labels a doctor can give it (beat_label_edits.LABELS: N / S / V / Q;
        2026-12-09, the user), the current one ticked, and "Back to the
        detector's label" when it was changed. None for the live chunks'
        intervals (no detector beat)."""
        if not (0 <= k < len(self._rr_order)) or not self._rr_beats or not self._session_dir:
            return
        j = self._rr_intervals[self._rr_order[k]].get('beat')
        if j is None or not (0 <= j < len(self._rr_beats)):
            return
        self._rr_cur = k
        self._rr_show_current(seek=True)
        from ..beat_label_edits import LABELS
        beat = self._rr_beats[j]
        cur = str(beat.get('label', 'N'))
        orig = str(beat.get('original_label', cur)) if beat.get('edited') else cur
        t = float(beat.get('timestamp', 0.0) or 0.0)
        when = _format_system_time(self._session_dir, t)
        menu = QMenu(self)
        # the app's menu style (TEMPLATE's card menu)
        menu.setStyleSheet(f"QMenu {{ background: {UI_PANEL}; color: {UI_TEXT}; border: 1px solid {UI_BORDER}; padding: 6px; }}"
                           f" QMenu::item {{ padding: 6px 20px 6px 18px; border-radius: 4px; }}"
                           f" QMenu::item:selected {{ background: #1E3A5F; color: {UI_TEXT}; }}"
                           f" QMenu::item:disabled {{ color: {UI_MUTED}; }}"
                           f" QMenu::separator {{ height: 1px; background: {UI_BORDER}; margin: 6px 4px; }}")
        head = menu.addAction(f"Beat {when}  ·  {cur}" + (f" (was {orig})" if orig != cur else ""))
        head.setEnabled(False)
        menu.addSeparator()
        for lab, name in LABELS.items():
            if lab == 'E':
                continue
            if lab in ('S', 'V'):
                group_name = "S    Supraventricular" if lab == 'S' else "V    Ventricular"
                escape_name = "AE    Atrial escape" if lab == 'S' else "VE    Ventricular escape"
                escape_type = 'atrial' if lab == 'S' else 'ventricular'
                group_menu = menu.addMenu(group_name)
                group_menu.setStyleSheet(menu.styleSheet())
                normal_name = 'SVE (PAC)' if lab == 'S' else 'VE (PVC)'
                normal = group_menu.addAction(f"{lab}    {normal_name}")
                normal.triggered.connect(lambda _c=False, new=lab: self._relabel_beat(j, new))
                sub = group_menu.addAction(escape_name)
                sub.triggered.connect(lambda _c=False, typ=escape_type: self._relabel_beat(j, 'E', typ))
                continue
            act = menu.addAction(f"{lab}    {name}" + ("   ✓" if lab == cur else ""))
            act.triggered.connect(lambda _c=False, new=lab: self._relabel_beat(j, new))
        if orig != cur:
            menu.addSeparator()
            back = menu.addAction(f"Back to the detector's label ({orig})")
            back.triggered.connect(lambda _c=False: self._relabel_beat(j, orig))
        menu.exec_(global_pos)

    def _relabel_beat(self, j: int, new_label: str, escape_type: str = None):
        """Give detector beat j the label `new_label` (its own label: the
        change taken back), saved with the recording (beat_label_edits);
        the histogram, the tiles and the HRV tiles drawn again with it (the
        beat on screen kept chosen), then the main window told
        (beat_labels_changed) -- the other tabs and the summary numbers."""
        if not self._rr_beats or not (0 <= j < len(self._rr_beats)):
            return
        beat = self._rr_beats[j]
        cur = str(beat.get('label', 'N'))
        if (new_label == cur and
                (new_label != 'E' or not escape_type or
                 beat.get('escape_type') == escape_type)):
            return
        orig = str(beat.get('original_label', cur)) if beat.get('edited') else cur
        t = float(beat.get('timestamp', 0.0) or 0.0)
        from ..beat_label_edits import set_beat_label
        if not set_beat_label(self._session_dir, t, orig, new_label, escape_type=escape_type):
            from .holter_hrv import themed_message_box
            themed_message_box(self, QMessageBox.Warning, "Beat label",
                               "The new label could not be saved in the recording folder.")
            return
        print(f"[Histogram] Beat {_format_system_time(self._session_dir, t)} ({t:.3f} s) "
              f"relabelled {cur} -> {new_label} (detector: {orig})")
        self._rr_load_beats()
        self._fill_stats()
        self._rr_draw()
        # the other tabs once this one is drawn (they take ~1 s for 37 min
        # of recording, ~4 s for 14 h; the main window shows the wait cursor)
        QTimer.singleShot(0, self.beat_labels_changed.emit)

    def _update_twelve_lead(self):
        """The 12-lead view on the chosen beat: its span the tiles' (the
        beat before on it too), the detector's beats there as badges."""
        dlg = self._lead12
        if dlg is None or not self._rr_order:
            return
        iv = self._rr_intervals[self._rr_order[self._rr_cur]]
        t, half = float(iv['t']), self._tiles._half
        bt, bl = self._tiles._beat_t, self._tiles._beat_lab
        lo, hi = int(np.searchsorted(bt, t - half)), int(np.searchsorted(bt, t + half))
        beats = [(float(bt[j]), bl[j] if j < len(bl) else 'N') for j in range(lo, hi)]
        when = _format_system_time(self._session_dir, t) if self._session_dir else _sec_to_hms(t)
        rr = float(iv['rr'])
        was = f" (was {iv['orig']})" if iv.get('orig') else ""
        if iv.get('seg'):
            was += f" \u00B7 {iv['seg']}"
        info = (f"{when}  \u00B7  {iv.get('label') or '-'}{was}  \u00B7  RR {rr:.0f} ms  \u00B7  "
                f"{int(60000.0 / rr + 1e-9) if rr > 0 else 0} bpm  \u00B7  No.{self._rr_cur + 1}/{len(self._rr_order)}")
        dlg.show_beat(os.path.join(self._session_dir, "recording.ecgh"), t, half, beats, info)

    def _on_tile_lead_changed(self, text: str):
        """The Lead box: the tiles' (and the overlay's) lead(s)."""
        self._tiles.set_leads(_TILE_LEAD_SETS.get(text, (text,)))

    def _on_tile_gain_changed(self, i: int):
        """The Gain box: x the tiles' fixed gain."""
        self._tiles.set_gain(_TILE_GAINS[i] if 0 <= i < len(_TILE_GAINS) else 1.0)

    def _on_overlay_toggled(self, on: bool):
        """Overlay: the tiles' beats one over the other, or as tiles."""
        self._overlay_btn.setStyleSheet(_rank_btn_style(on) if on else
                                        _rank_btn_style(False) + f"QPushButton{{border:1px solid {UI_BORDER};}}")
        self._tiles.set_overlay(on)

    def _rr_step_beat(self, d: int):
        if not self._rr_order:
            return
        self._rr_cur = max(0, min(len(self._rr_order) - 1, self._rr_cur + d))
        self._rr_show_current(seek=True)

    def _rr_show_current(self, seek: bool = True):
        self._rr_update_head()
        if not self._rr_order:
            return
        self._tiles.set_current(self._rr_cur)
        if self._lead12 is not None and self._lead12.isVisible():
            self._update_twelve_lead()
        iv = self._rr_intervals[self._rr_order[self._rr_cur]]
        if seek and iv['t'] > 0:
            self.seek_requested.emit(iv['t'])     # Replay, centred on it

    def _rr_update_head(self):
        parts = [f"Histogram Type: {_HIST_TYPES[self._hist_type][0]}"]
        current = f"Current: No.{self._rr_cur + 1 if self._rr_order else 0}/{len(self._rr_order)}"
        if self._rr_search is not None:
            parts += [f"Search: {len(self._rr_order)} beats", current]
        elif self._rr_sel is not None:
            parts += [f"Range: {self._rr_canvas.bin_label(self._rr_sel[0], self._rr_sel[1])}", current]
        self._rr_head.setText("     ".join(parts))
        if self._rr_sel is None and self._rr_search is None:
            self._rr_info.setText("Click a bar to see its beats")
        elif not self._rr_order:
            self._rr_info.setText("No beats match the search" if self._rr_search is not None else "No beats in this range")
        else:
            iv = self._rr_intervals[self._rr_order[self._rr_cur]]
            when = _format_system_time(self._session_dir, iv['t']) if self._session_dir else _sec_to_hms(iv['t'])
            cls = f"  {iv['label']}" if iv.get('label') else ""
            if iv.get('orig'):
                cls += f" (was {iv['orig']})"
            if iv.get('seg'):
                cls += f" \u00B7 {iv['seg']}"
            ratio = f"  |  ratio {iv['ratio']:.2f}" if self._hist_type == "ratio" and iv.get('ratio') else ""
            self._rr_info.setText(f"No.{self._rr_cur + 1}/{len(self._rr_order)}  |  {when}{cls}  |  RR {iv['rr']:.0f} ms{ratio}")
