from __future__ import annotations

import gc
import json
import math
import os
import shutil
import sys
import time
from datetime import datetime, timedelta
from typing import Dict, List, Optional

import numpy as np

from PyQt5.QtCore import QEvent, QPoint, QPointF, QRect, QRectF, QThread, QTimer, Qt, QObject, pyqtSignal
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
    _style_active_btn, _style_btn, _style_filter_btn, _table_style, _template_filter_key,
    _overview_table_style,
)

from .holter_widgets import ECGStripCanvas, HistogramCanvas, LorenzCanvas, MagnifierOverlay, STCanvas, STTMarkerCanvas, HolterRRTrendCanvas, HRTrendCanvas


# What lead_strip_cell adds to its strip's height: 3 px margin + 1 px border,
# top and bottom. The bottom Lead II strips are made this much shorter, so
# their cell takes the height the bare strip had and nothing else moves.
LEAD_CELL_EXTRA_PX = 8


def lead_strip_cell(canvas: QWidget, lead_name: str) -> QFrame:
    """`canvas` (an ECG strip) in one cell of this tab's look: a dark frame
    with rounded corners, the strip filling it, and `lead_name` as a tag
    over the strip's top-left corner (clicks go through it to the strip).
    The 12-lead cells of the LORENZ tab and its bottom Lead II strip are
    built with it (the HISTOGRAM tab's Lead II strip was too, until
    2026-12-09). The cell is LEAD_CELL_EXTRA_PX taller than the strip."""
    frame = QFrame()
    frame.setObjectName("lzLeadFrame")
    frame.setStyleSheet(f"QFrame#lzLeadFrame{{background:{COL_BLACK};border:1px solid {UI_BORDER};"
                        f"border-radius:6px;}}")
    frame_layout = QVBoxLayout(frame)
    frame_layout.setContentsMargins(3, 3, 3, 3)
    frame_layout.setSpacing(0)
    frame_layout.addWidget(canvas)
    tag = QLabel(lead_name, canvas)
    tag.setAttribute(Qt.WA_TransparentForMouseEvents, True)
    tag.setStyleSheet(f"color:{COL_GREEN};font-weight:800;font-size:11px;"
                      f"background:rgba(11,18,32,200);border:1px solid {COL_GREEN_DRK};"
                      f"border-radius:4px;padding:1px 7px;")
    tag.adjustSize()
    tag.move(6, 5)
    tag.raise_()
    return frame


class RRTrendCanvas(HolterRRTrendCanvas):
    """The RR / heart rate trend of the full recording on the LORENZ,
    OVERVIEW and REPLAY tabs and the ST TENDENCY tab's HR graph (Tend
    chart), as a clinical Holter draws it (2026-12-09, the user: from the
    complete recording, 1 minute chunks, a 48 h axis, the module's green
    look; the old canvas, holter_widgets, drew a 2 px line plus a 4 px dot
    on every beat -- a dotted band, 0.7 s a paint on 14 h).

    The R-Rs: every R-R of the recording between two beats whose QRS was
    read -- the PVC / PAC detector's beats with the doctor's labels
    (set_beats), neither a 'Q' (not read) nor inside a Ventricular
    Fibrillation segment (waves, not beats), at most _MAX_RR_SEC (longer:
    no beats found there). Beats of Artifact and Unidentified segments
    count when read -- the report leaves them out of its counts
    (CLINICAL_LOGIC 3.3), but their R-R is real: on 2026-11-28 15:04:51
    the Artifact of 15:24:51 - 15:31:35 is mains noise over a clear 200 bpm
    SVT (a QRS every 300 ms on Lead II). While recording (no beats saved):
    the live chunks' R-Rs (set_points).

    The minutes: R-Rs go to the clock minute they end in; a minute's value
    is the mean R-R (the line; HR mode: 60000 / it, the minute's mean heart
    rate) and its shortest - longest R-R (the band behind it: PVCs and
    pauses). A minute counts when its R-Rs cover at least _MIN_COVER of its
    part inside the recording; the others are gaps -- the line and band
    stop there and start again after (clinical: no value where the signal
    is not readable; the old canvas drew straight across).

    The axis: 48 h from the recording's starting clock hour, whatever its
    length (the user's choice: a 30 min recording takes ~1% of the width);
    a longer recording up to its last hour. Clock labels every 4 h, D2 / D3
    at midnight; hours from the start without a start time. The parent's
    plot area; _nearest_index / clicked give the nearest minute, time_of
    its time; time_clicked the clicked time itself (OVERVIEW and REPLAY,
    2026-12-29). set_cursor: the replay position as a line (the ST tab,
    OVERVIEW and REPLAY; the other tabs set none). set_hover_readout: the
    minute under the mouse -- a line there and, at the top right, its clock
    time and mean heart rate / R-R with the shortest - longest (OVERVIEW and
    REPLAY). Below _COMPACT_H px high (REPLAY and LORENZ on short screens)
    the title row and the hour labels take less height, so the plot keeps
    more of it. set_zoomable (OVERVIEW and REPLAY, 2026-12-30): a drag
    across the plot or the mouse wheel zooms the time axis, a "Reset zoom"
    chip goes back to the whole axis; the other trends stay as they were."""

    # a left click inside the recording's part of the axis: that time, s
    # from the start (no minute snapping; outside the recording: nothing)
    time_clicked = pyqtSignal(float)

    LINE = QColor(COL_GREEN)
    _BAND_ALPHA = 70
    _MAX_RR_SEC = 10.0                  # an R-R longer: no beats found there, not an R-R
    _MIN_RR_MS = 200.0                  # live chunks: shorter is not a heartbeat (300 bpm)
    _MIN_COVER = 0.5                    # of a minute (inside the recording) its R-Rs must cover
    _AXIS_HOURS = 48
    _COMPACT_H = 90                     # below this height: a thinner title row and hour-label row
    _ZOOM_MIN_SEC = 300.0               # the narrowest zoom: 5 min (5 of the 1 min values)
    _DRAG_PX = 6                        # a press moved this far: a zoom drag, not a click
    _WHEEL_STEP = 0.8                   # a wheel notch in: the shown span x 0.8 (out: / 0.8)
    # the zoomed axis's label steps, s: the smallest that leaves each label room
    _TICK_STEPS = (60, 120, 300, 600, 900, 1800, 3600, 7200, 10800, 14400, 21600)

    def __init__(self, parent=None, title: str = ""):
        super().__init__(parent, title=title)
        self._t0 = None                 # the recording's start, s since the epoch (clock axis)
        self._t_end = 0.0               # the last beat's time, s from the start
        self._minutes = None            # numpy arrays 't', 'mean', 'lo', 'hi', 'run' of the minutes that count
        self._cursor = None             # the replay position, s from the start (set_cursor)
        self._hover_on = False          # set_hover_readout
        self._hover = None              # the time under the mouse, s from the start
        self._zoomable = False          # set_zoomable
        self._view = None               # the zoomed span (a, b), s from the start; None: the whole axis
        self._press_x = None            # a left press in the plot (zoomable): a click or a drag, on release
        self._drag_x = None             # the drag's moving end, px, once it is a drag
        self._reset_rect = None         # the "Reset zoom" chip while zoomed (paintEvent), for its click

    # -- data ---------------------------------------------------------------
    def set_beats(self, beats, classes, start_epoch=None):
        """`beats` (the detector's, with the doctor's labels, in time order)
        and their classes -- lorenz_beats.saved_beat_classes; the R-Rs
        between read beats (class docstring), in minutes."""
        rr = []
        prev = None                     # the beat before: (its time, read)
        for b, cls in zip(beats or [], classes or []):
            t = float(b.get('timestamp', 0.0) or 0.0)
            read = str(b.get('label', 'N')) != 'Q' and cls != 'Other'
            if read and prev is not None and prev[1] and 0.0 < t - prev[0] <= self._MAX_RR_SEC:
                rr.append((t, (t - prev[0]) * 1000.0))
            prev = (t, read)
        self._set_rr(rr, start_epoch, prev[0] if prev is not None else 0.0)

    def set_points(self, points, start_epoch=None):
        """The parent's (t s, R-R ms) points -- the live chunks' R-Rs while
        recording -- in minutes; R-Rs under _MIN_RR_MS or over _MAX_RR_SEC
        left out."""
        super().set_points(points, start_epoch)
        raw = list(self._points)
        rr = [(t, v) for t, v in raw if self._MIN_RR_MS <= v <= self._MAX_RR_SEC * 1000.0]
        self._set_rr(rr, start_epoch, max((t for t, _ in raw), default=0.0))

    def _set_rr(self, rr, start_epoch, t_end: float):
        """The minutes of the R-Rs `rr` [(t of the beat ending it, ms)]. A
        zoom (set_zoomable) stays for the same recording, not another."""
        old_t0 = self._t0
        try:
            t0 = float(start_epoch)
            self._t0 = t0 if t0 > 1e9 else None
        except (TypeError, ValueError):
            self._t0 = None
        self._t_end = float(t_end)
        if self._view is not None:
            self._set_view(self._view if self._t0 == old_t0 else None)
        self._minutes = None
        self._points, self._values = [], []
        if rr:
            t = np.array([q[0] for q in rr], dtype=float)
            v = np.array([q[1] for q in rr], dtype=float)
            base = self._t0 or 0.0      # clock minutes (a time zone is whole minutes)
            key = np.floor((base + t) / 60.0).astype(np.int64)
            minute, inv = np.unique(key, return_inverse=True)
            total = np.bincount(inv, weights=v)
            mean = total / np.bincount(inv)
            lo = np.full(minute.size, np.inf)
            hi = np.full(minute.size, -np.inf)
            np.minimum.at(lo, inv, v)
            np.maximum.at(hi, inv, v)
            a = np.maximum(minute * 60.0 - base, 0.0)               # the minute inside the recording
            b = np.minimum(minute * 60.0 - base + 60.0, max(self._t_end, float(t[-1])))
            ok = total / 1000.0 >= self._MIN_COVER * np.maximum(b - a, 1.0)
            if ok.any():
                m = minute[ok]
                run = np.cumsum(np.r_[1, np.diff(m) != 1])          # consecutive minutes: one line
                self._minutes = {'t': ((a + b) / 2.0)[ok], 'mean': mean[ok], 'lo': lo[ok], 'hi': hi[ok],
                                 'run': run}
                self._points = list(zip(self._minutes['t'].tolist(), self._minutes['mean'].tolist()))
                self._values = [q[1] for q in self._points]
        self.update()

    # -- axis ---------------------------------------------------------------
    def _axis(self):
        """(axis start, axis length) in s from the recording start: the
        zoomed span (set_zoomable), else the whole axis (_full_axis)."""
        if self._view is not None:
            return self._view[0], self._view[1] - self._view[0]
        return self._full_axis()

    def _full_axis(self):
        """(axis start, axis length) in s from the recording start: from the
        starting clock hour, _AXIS_HOURS -- longer only for a longer
        recording (to its last hour)."""
        off = 0.0
        if self._t0 is not None:
            st = datetime.fromtimestamp(self._t0)
            off = -(st.minute * 60 + st.second + st.microsecond / 1e6)
        length = max(self._AXIS_HOURS * 3600.0, math.ceil((self._t_end - off) / 3600.0) * 3600.0)
        return off, length

    def _plot_rect(self) -> QRectF:
        """The parent's plot area; on a canvas under _COMPACT_H px 6 px less
        above (title row) and 4 less below (hour labels): at 72 px the plot
        is 40 px high, not 30."""
        if self.height() < self._COMPACT_H:
            return QRectF(self.rect().adjusted(46, 16, -14, -16))
        return QRectF(self.rect().adjusted(46, 22, -14, -20))

    def _nearest_index(self, x_pos: int):
        """The minute nearest to `x_pos` (the parent's mousePressEvent / clicked)."""
        if not self._points:
            return None
        rect = self._plot_rect()
        if rect.width() <= 0:
            return 0
        a0, length = self._axis()
        t = a0 + (x_pos - rect.left()) / rect.width() * length
        return int(np.argmin(np.abs(self._minutes['t'] - t)))

    def mousePressEvent(self, event):
        """time_clicked with the clicked time when it is inside the plot and
        the recording (0 .. the last beat), then the parent's (clicked).
        Zoomable (set_zoomable): the "Reset zoom" chip shows the whole axis;
        a press in the plot waits for its release -- a click gives
        time_clicked then, a drag zooms (mouseReleaseEvent)."""
        if event.button() == Qt.LeftButton:
            rect = self._plot_rect()
            x = float(event.pos().x())
            if self._zoomable:
                if self._reset_rect is not None and self._reset_rect.contains(QPointF(event.pos())):
                    self._press_x = self._drag_x = None
                    self._set_view(None)
                    event.accept()
                    return
                if rect.width() > 0 and rect.left() <= x <= rect.right():
                    self._press_x = x
            elif rect.width() > 0 and rect.left() <= x <= rect.right():
                a0, length = self._axis()
                t = a0 + (x - rect.left()) / rect.width() * length
                if 0.0 <= t <= self._t_end:
                    self.time_clicked.emit(float(t))
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event):
        """Zoomable: the press was a click -- time_clicked with the pressed
        time (inside the recording) -- or a drag: the dragged span shown (at
        least _ZOOM_MIN_SEC); dragged back to under _DRAG_PX: neither."""
        if event.button() == Qt.LeftButton and self._press_x is not None:
            x0, x1 = self._press_x, self._drag_x
            self._press_x = self._drag_x = None
            rect = self._plot_rect()
            if rect.width() > 0:
                a0, length = self._axis()
                t_of = lambda x: a0 + (x - rect.left()) / rect.width() * length
                if x1 is None:
                    t = t_of(x0)
                    if 0.0 <= t <= self._t_end:
                        self.time_clicked.emit(float(t))
                elif abs(x1 - x0) >= self._DRAG_PX:
                    self._set_view((t_of(x0), t_of(x1)))
            self.update()
        super().mouseReleaseEvent(event)

    def wheelEvent(self, event):
        """Zoomable: a notch in shows _WHEEL_STEP of the span around the
        mouse's time (down to _ZOOM_MIN_SEC), a notch out the span /
        _WHEEL_STEP, up to the whole axis -- as the LORENZ plot's wheel, which
        stops at the view it opens with (E83). Not zoomed, the wheel out
        goes on to the page (REPLAY's scroll area on a small window)."""
        if not self._zoomable:
            super().wheelEvent(event)
            return
        steps = event.angleDelta().y() / 120.0
        rect = self._plot_rect()
        if steps == 0 or (steps < 0 and self._view is None) or rect.width() <= 0:
            event.ignore()
            return
        try:
            mx = float(event.position().x())
        except AttributeError:
            mx = float(event.pos().x())
        a0, length = self._axis()
        frac = (min(max(mx, rect.left()), rect.right()) - rect.left()) / rect.width()
        t = a0 + frac * length
        span = max(self._ZOOM_MIN_SEC, length * self._WHEEL_STEP ** steps)
        self._set_view((t - frac * span, t + (1.0 - frac) * span))
        event.accept()

    def time_of(self, index: int):
        """The time (s from the start) of minute `index` of clicked: the
        middle of its part inside the recording; None when there is none."""
        m = self._minutes
        if m is None or not 0 <= int(index) < m['t'].size:
            return None
        return float(m['t'][int(index)])

    def set_cursor(self, t):
        """The replay position (s from the start) as a line; None: none.
        Repainted only when the line moves a pixel (REPLAY sets it on every
        frame while playing, 25 a second)."""
        t = None if t is None else float(t)
        if t == self._cursor:
            return
        old, self._cursor = self._cursor, t
        if old is None or t is None:
            self.update()
            return
        rect = self._plot_rect()
        a0, length = self._axis()
        px = lambda s: int((s - a0) / length * rect.width())
        if px(old) != px(t):
            self.update()

    # -- zoom on the time axis (set_zoomable) --------------------------------
    def set_zoomable(self, on=True):
        """Zoom on the time axis (OVERVIEW, REPLAY; 2026-12-30, E99 (12): a
        28 min recording is ~1% of the 48 h axis, a click there only good to
        ~1.5 min): a drag across the plot shows the dragged span, the mouse
        wheel zooms in / out around the mouse, a "Reset zoom" chip at the
        top shows the whole axis again. A click still gives time_clicked, on
        its release (a press may become a drag). The LORENZ, ST and HR Trend
        utility trends do not call it: they stay as they were."""
        self._zoomable = bool(on)
        if not self._zoomable:
            self._press_x = self._drag_x = None
            self._set_view(None)

    def _set_view(self, view):
        """Show the span `view` (a, b) s from the start: at least
        _ZOOM_MIN_SEC, slid inside the whole axis; None, or a span as long
        as the whole axis: the whole axis (not zoomed)."""
        if view is not None:
            f0, flen = self._full_axis()
            a, b = sorted(float(v) for v in view)
            if b - a >= flen - 1e-6:
                view = None
            else:
                if b - a < self._ZOOM_MIN_SEC:
                    mid = (a + b) / 2.0
                    a, b = mid - self._ZOOM_MIN_SEC / 2.0, mid + self._ZOOM_MIN_SEC / 2.0
                shift = max(0.0, f0 - a) - max(0.0, b - (f0 + flen))
                view = (a + shift, b + shift)
        if view != self._view:
            self._view = view
            self.update()

    def _zoom_ticks(self, a0, length, width, fm):
        """The zoomed axis's label times, s from the start: on the clock
        (12:30, 12:45 ...) every _TICK_STEPS step that leaves each label
        room."""
        most = max(2, int(width // (fm.horizontalAdvance("00:00") + 24)))
        step = next((s for s in self._TICK_STEPS if length / s <= most), self._TICK_STEPS[-1])
        base = 0.0
        if self._t0 is not None:        # the start, s past its local midnight
            st = datetime.fromtimestamp(self._t0)
            base = st.hour * 3600 + st.minute * 60 + st.second + st.microsecond / 1e6
        k0 = math.ceil((a0 + base) / step)
        k1 = math.floor((a0 + length + base) / step)
        return [k * step - base for k in range(k0, k1 + 1)]

    def _drag_text(self):
        """The readout while a zoom is dragged: the span's clock times and length."""
        rect = self._plot_rect()
        a0, length = self._axis()
        ta, tb = sorted(a0 + (x - rect.left()) / rect.width() * length for x in (self._press_x, self._drag_x))
        mins = int(round(max(tb - ta, self._ZOOM_MIN_SEC) / 60.0))
        dur = f"{mins // 60}h {mins % 60:02d}m" if mins >= 60 else f"{mins} min"
        return f"Zoom  {self._clock_text(ta)} \u2013 {self._clock_text(tb)}  \u00B7  {dur}"

    # -- the minute under the mouse (set_hover_readout) ----------------------
    def set_hover_readout(self, on=True):
        """While the mouse is over the plot: a dashed line there and, at the
        top right in place of the "1 min mean" note, the nearest minute's
        clock time and mean heart rate (HR mode) or R-R, its shortest -
        longest in brackets -- a Holter trend's cursor readout (OVERVIEW,
        REPLAY; 2026-12-29)."""
        self._hover_on = bool(on)
        self.setMouseTracking(True)
        if not self._hover_on:
            self._set_hover(None)

    def _set_hover(self, t):
        if t != self._hover:
            self._hover = t
            self.update()

    def mouseMoveEvent(self, event):
        if self._press_x is not None and event.buttons() & Qt.LeftButton:     # a zoom drag (set_zoomable)
            rect = self._plot_rect()
            x = min(max(float(event.pos().x()), rect.left()), rect.right())
            if self._drag_x is not None or abs(x - self._press_x) >= self._DRAG_PX:
                self._drag_x = x
                self.update()
        if self._hover_on:
            rect = self._plot_rect()
            x = float(event.pos().x())
            t = None
            if rect.width() > 0 and rect.left() <= x <= rect.right():
                a0, length = self._axis()
                t = a0 + (x - rect.left()) / rect.width() * length
                if not 0.0 <= t <= self._t_end:
                    t = None
            self._set_hover(t)
        super().mouseMoveEvent(event)

    def leaveEvent(self, event):
        self._set_hover(None)
        super().leaveEvent(event)

    def _hover_minute(self):
        """The index of the minute nearest the mouse, when it is within 3 px
        (at least 1 min) of it; else None."""
        m = self._minutes
        if m is None or self._hover is None:
            return None
        a0, length = self._axis()
        tol = max(60.0, 3.0 * length / max(1.0, self._plot_rect().width()))
        i = int(np.argmin(np.abs(m['t'] - self._hover)))
        return i if abs(float(m['t'][i]) - self._hover) <= tol else None

    def _clock_text(self, t):
        """`t` s from the start as the clock HH:MM ("D2 08:15" past the first
        day); "+1h 05m" when the start time is not known."""
        if self._t0 is None:
            return f"+{int(t // 3600)}h {int(t % 3600 // 60):02d}m"
        when = datetime.fromtimestamp(self._t0 + t)
        day = (when.date() - datetime.fromtimestamp(self._t0).date()).days
        return (f"D{day + 1} " if day > 0 else "") + when.strftime('%H:%M')

    def _hover_text(self, hr):
        """The readout for the minute under the mouse ('' when none)."""
        if self._hover is None:
            return ""
        i = self._hover_minute()
        if i is None:
            return f"{self._clock_text(self._hover)}  \u00B7  no data"
        m = self._minutes
        mean, lo, hi = float(m['mean'][i]), float(m['lo'][i]), float(m['hi'][i])
        when = self._clock_text(float(m['t'][i]))
        if hr:
            return f"{when}  \u00B7  {60000.0 / mean:.0f} bpm  ({60000.0 / hi:.0f}\u2013{60000.0 / lo:.0f})"
        return f"{when}  \u00B7  {mean:.0f} ms  ({lo:.0f}\u2013{hi:.0f})"

    # -- painting -----------------------------------------------------------
    def paintEvent(self, event):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(COL_BLACK))
        p.setRenderHint(QPainter.Antialiasing, True)
        rect = self._plot_rect()
        hr = str(getattr(self, "_mode", "") or "").upper() == "HR"
        title = self._title
        if not hr and "Heart Rate" in title:
            title = title.replace("Heart Rate", "RR Interval")
        elif hr and "RR Interval" in title:
            title = title.replace("RR Interval", "Heart Rate")
        compact = self.height() < self._COMPACT_H
        top_y = 11 if compact else 13           # the title row's baseline
        p.setPen(QColor("#FFFFFF"))
        p.setFont(QFont("Segoe UI", 8 if compact else 9, QFont.Bold))
        p.drawText(12, top_y, title)
        p.setFont(QFont("Segoe UI", 8))
        fm = p.fontMetrics()
        label = QColor("#B0BEC5")
        grid = QPen(QColor(255, 255, 255, 18), 1)
        # the minute under the mouse in place of the note (set_hover_readout)
        readout = self._hover_text(hr) if self._hover_on else ""
        if self._drag_x is not None:    # a zoom drag: the span it will show
            readout = self._drag_text()
        note = readout or "1 min mean  \u00B7  band: min \u2013 max"
        self._reset_rect = None
        if self._view is not None:      # zoomed: the chip back to the whole axis, right of the title
            p.setFont(QFont("Segoe UI", 8 if compact else 9, QFont.Bold))
            cx = 12 + p.fontMetrics().horizontalAdvance(title) + 10
            p.setFont(QFont("Segoe UI", 8))
            self._reset_rect = QRectF(cx, 1, fm.horizontalAdvance("Reset zoom") + 14,
                                      min(fm.height() + 2, rect.top() - 3))
            p.setPen(QPen(QColor(0, 255, 0, 170), 1))
            p.setBrush(QColor(0, 255, 0, 34))
            p.drawRoundedRect(self._reset_rect, 3, 3)
            p.setBrush(Qt.NoBrush)
            p.setPen(QColor("#FFFFFF"))
            p.drawText(self._reset_rect, Qt.AlignCenter, "Reset zoom")
            note = fm.elidedText(note, Qt.ElideLeft, max(0, int(rect.right() - self._reset_rect.right() - 10)))
        p.setPen(QColor("#FFFFFF") if readout else label)
        p.drawText(int(rect.right() - fm.horizontalAdvance(note)), top_y, note)
        p.setPen(QPen(QColor("#243242"), 1))
        p.drawRect(rect)
        # y: R-R 0 - 3000 ms (a line every 1000) or heart rate 0 - 300 bpm (every
        # 75); on a short canvas three lines (0 / 1500 / 3000, 0 / 150 / 300):
        # four or five labels in a 32-40 px plot ran into each other
        y_max = 300.0 if hr else 3000.0
        if compact:
            y_vals = (0.0, 150.0, 300.0) if hr else (0.0, 1500.0, 3000.0)
        else:
            y_vals = (0.0, 75.0, 150.0, 225.0, 300.0) if hr else (0.0, 1000.0, 2000.0, 3000.0)
        for val in y_vals:
            y = rect.bottom() - val / y_max * rect.height()
            p.setPen(grid)
            p.drawLine(QPointF(rect.left(), y), QPointF(rect.right(), y))
            p.setPen(label)
            p.drawLine(QPointF(rect.left() - 4, y), QPointF(rect.left(), y))
            txt = f"{int(val)}"
            p.drawText(int(rect.left() - 6 - fm.horizontalAdvance(txt)), int(y + fm.ascent() / 2 - 1), txt)
        # x: the clock hours, every 4 (6 past 48 h), "D2" at midnight
        a0, length = self._axis()
        hours = int(round(length / 3600.0))
        step_h = 4 if hours <= 48 else 6
        start_hour = datetime.fromtimestamp(self._t0 + a0).hour if self._t0 is not None else 0
        x_of = lambda sec: rect.left() + (sec - a0) / length * rect.width()
        for h in range(hours + 1) if self._view is None else ():
            if (start_hour + h) % step_h:
                continue
            sec = a0 + h * 3600.0
            x = x_of(sec)
            p.setPen(grid)
            p.drawLine(QPointF(x, rect.top()), QPointF(x, rect.bottom()))
            p.setPen(label)
            p.drawLine(QPointF(x, rect.bottom()), QPointF(x, rect.bottom() + 4))
            if self._t0 is not None:
                when = datetime.fromtimestamp(self._t0 + sec)
                day = (when.date() - datetime.fromtimestamp(self._t0).date()).days
                txt = f"D{day + 1}" if when.hour == 0 and day > 0 else when.strftime('%H:%M')
            else:
                txt = f"{h}h"
            p.drawText(int(x - fm.horizontalAdvance(txt) / 2), int(rect.bottom() + 4 + fm.ascent()), txt)
        # zoomed (set_zoomable): clock times every _zoom_ticks step, "D2" at midnight
        for sec in self._zoom_ticks(a0, length, rect.width(), fm) if self._view is not None else ():
            x = x_of(sec)
            p.setPen(grid)
            p.drawLine(QPointF(x, rect.top()), QPointF(x, rect.bottom()))
            p.setPen(label)
            p.drawLine(QPointF(x, rect.bottom()), QPointF(x, rect.bottom() + 4))
            if self._t0 is not None:
                when = datetime.fromtimestamp(self._t0 + sec)
                day = (when.date() - datetime.fromtimestamp(self._t0).date()).days
                txt = f"D{day + 1}" if when.hour == 0 and when.minute == 0 and day > 0 else when.strftime('%H:%M')
            else:
                txt = f"{int(sec // 3600)}h{int(sec % 3600 // 60):02d}"
            p.drawText(int(x - fm.horizontalAdvance(txt) / 2), int(rect.bottom() + 4 + fm.ascent()), txt)
        m = self._minutes
        if m is None:
            p.setPen(QColor(UI_MUTED))
            p.drawText(rect, Qt.AlignCenter, "No trend data")
            p.end()
            return
        # the minutes: the band (shortest - longest) under the mean line
        if hr:
            mean, top, bottom = 60000.0 / m['mean'], 60000.0 / m['lo'], 60000.0 / m['hi']
        else:
            mean, top, bottom = m['mean'], m['hi'], m['lo']
        xs = rect.left() + (m['t'] - a0) / length * rect.width()
        y_of = lambda v: rect.bottom() - np.clip(v / y_max, 0.0, 1.0) * rect.height()
        ym, yt, yb = y_of(mean), y_of(top), y_of(bottom)
        p.setClipRect(rect.adjusted(0, -1, 0, 1))
        band = QColor(self.LINE)
        band.setAlpha(self._BAND_ALPHA)
        pen = QPen(self.LINE, 1.4)
        pen.setJoinStyle(Qt.RoundJoin)
        for r in np.unique(m['run']):
            i = np.flatnonzero(m['run'] == r)
            if i.size == 1:             # a lone minute: its band as a stroke, the mean as a dot
                x = float(xs[i[0]])
                p.setPen(QPen(band, 2))
                p.drawLine(QPointF(x, float(yt[i[0]])), QPointF(x, float(yb[i[0]])))
                p.setPen(Qt.NoPen)
                p.setBrush(self.LINE)
                p.drawEllipse(QPointF(x, float(ym[i[0]])), 1.5, 1.5)
                continue
            edge = [QPointF(float(xs[k]), float(yt[k])) for k in i] + \
                   [QPointF(float(xs[k]), float(yb[k])) for k in i[::-1]]
            p.setPen(Qt.NoPen)
            p.setBrush(band)
            p.drawPolygon(QPolygonF(edge))
            p.setBrush(Qt.NoBrush)
            p.setPen(pen)
            p.drawPolyline(QPolygonF([QPointF(float(xs[k]), float(ym[k])) for k in i]))
        if self._cursor is not None:    # the replay position, as on the ST tab's lead trends
            x = rect.left() + (self._cursor - a0) / length * rect.width()
            p.setPen(QPen(QColor(255, 255, 255, 150), 1))
            p.drawLine(QPointF(x, rect.top()), QPointF(x, rect.bottom()))
        if self._hover_on and self._hover is not None:      # the mouse: a dashed line, a ring on its minute
            x = rect.left() + (self._hover - a0) / length * rect.width()
            p.setPen(QPen(QColor(255, 255, 255, 110), 1, Qt.DashLine))
            p.drawLine(QPointF(x, rect.top()), QPointF(x, rect.bottom()))
            i = self._hover_minute()
            if i is not None:
                p.setPen(QPen(QColor("#FFFFFF"), 1.2))
                p.setBrush(Qt.NoBrush)
                p.drawEllipse(QPointF(float(xs[i]), float(ym[i])), 3.0, 3.0)
        if self._drag_x is not None:    # a zoom drag: the span it will show
            xa, xb = sorted((self._press_x, self._drag_x))
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(255, 255, 255, 40))
            p.drawRect(QRectF(xa, rect.top(), xb - xa, rect.height()))
        p.end()


def beats_at_times(session_dir: str, times) -> list:
    """The detector's beats (ectopic_beats_detector, with the doctor's
    labels: beat_label_edits.edited_cached_beats) at `times` (s) -- the
    times of Lorenz dots (lorenz_beats.lorenz_points: a dot's time is its
    beat's own timestamp, so within 1 ms). A time with no beat is left out;
    [] when the beats are not saved."""
    if not session_dir:
        return []
    import bisect
    from ..beat_label_edits import edited_cached_beats
    try:
        beats = edited_cached_beats(os.path.join(session_dir, 'recording.ecgh'))
    except Exception as e:
        print(f"[Lorenz] Could not read the saved beats: {e}")
        return []
    if not beats:
        return []
    order = sorted((float(b.get('timestamp', 0.0) or 0.0), k) for k, b in enumerate(beats))
    bt = [t for t, _k in order]
    out = []
    for t in sorted(set(float(t) for t in times)):
        j = bisect.bisect_left(bt, t - 1e-3)
        if j < len(bt) and bt[j] <= t + 1e-3:
            out.append(beats[order[j][1]])
    return out


def relabel_beats(session_dir: str, beats, new_label: Optional[str], escape_type: Optional[str] = None):
    """Give every beat of `beats` (beats_at_times) the label `new_label`
    -- None: back to the detector's own label -- and save it with the
    recording: beat_label_edits.json, the file the HISTOGRAM tile menu
    writes, so the report, the summary numbers and every tab read the new
    labels (2026-12-30, the user: "lorenz right click ko histogram wale save
    path se jod do"). The rules are beat_label_edits.set_beat_label's (a
    change is kept by the beat's time and the detector's label; the label
    the detector gave takes the change away; 'E' keeps its `escape_type`);
    the file is read and written once for the whole selection -- a call per
    beat rewrote it for each of ~1000 dots.
    Returns (beats changed, saved): (0, True) when every beat already has
    the label; saved False when the file could not be written."""
    import bisect
    from ..beat_label_edits import LABELS, _SAME_SEC, load_edits, save_edits
    if new_label is not None and new_label not in LABELS:
        raise ValueError(f"not a beat label: {new_label!r}")
    if escape_type not in (None, 'atrial', 'junctional', 'ventricular'):
        raise ValueError(f"not an escape subtype: {escape_type!r}")
    targets = []        # (t, the detector's label, the new label)
    for b in beats or []:
        cur = str(b.get('label', 'N'))
        orig = str(b.get('original_label', cur)) if b.get('edited') else cur
        new = orig if new_label is None else new_label
        if new == cur and (new_label is None or new != 'E' or not escape_type
                           or b.get('escape_type') == escape_type):
            continue
        targets.append((float(b.get('timestamp', 0.0) or 0.0), orig, new))
    if not targets:
        return 0, True
    targets.sort()
    tt = [t for t, _o, _n in targets]

    def replaced(e) -> bool:
        j = bisect.bisect_left(tt, e['t'] - _SAME_SEC)
        while j < len(tt) and tt[j] <= e['t'] + _SAME_SEC:
            if targets[j][1] == e['original_label']:
                return True
            j += 1
        return False

    edits = [e for e in load_edits(session_dir) if not replaced(e)]
    for t, orig, new in targets:
        if new_label is not None and (new != orig or new == 'E'):
            edit = {'t': t, 'original_label': orig, 'label': new}
            if new == 'E' and escape_type:
                edit['escape_type'] = escape_type
            edits.append(edit)
    return len(targets), bool(save_edits(session_dir, edits))


class FreehandLorenzCanvas(LorenzCanvas):
    """LorenzCanvas whose left-drag selection is a free-hand lasso: the line
    follows the mouse, and on release it closes into that shape -- filled,
    cyan outline -- and stays on the plot; the dots inside it are selected
    (beats_selected, as before). When the line being drawn crosses itself or
    comes within _CLOSE_PX of a point drawn before (the start too), the
    shape closes right there, without waiting for the release: the loop from
    that point on is the shape (the tail before it is dropped), no line is
    drawn over the old one, and moving on until the release draws nothing.
    No dashed closing line is shown while drawing. A click with no real line
    selects the dots within _CLICK_RADIUS_PX of it, as the old ellipse's
    smallest one did.
    Was: an ellipse spanning the drag rectangle, gone on release
    (LorenzCanvas._finalize_lasso_selection).
    Dot i is beat i of the data (_get_plot_xy), and on the LORENZ and REPLAY
    scatters the right-click "Beat Attribute" saves the selected beats'
    labels with the recording (set_relabel_session_dir, contextMenuEvent;
    2026-12-30).
    Used by the LORENZ, OVERVIEW and REPLAY scatters. It lives here and not
    in holter_widgets.py: that file is part of the Full Disclosure beats
    cache's code fingerprint, and any change there marks every recording
    "Not analyzed" (PENDING_WORK item 3).
    Only in the "complete" view: the time-sharing view draws 16 small plots
    the selection has no map for, and keeps LorenzCanvas's ellipse.
    Axis (2026-12-18, E83): the scatter opens zoomed out, 0 .. 2000 ms,
    not on a close-up of the main cluster (_get_axis_range)."""

    _LASSO_LINE = QColor(0, 220, 255)            # the old ellipse's outline colour
    _LASSO_FILL = QColor(110, 110, 110, 90)      # grey, light enough to see the dots under it
    _CLICK_RADIUS_PX = 5
    _CLOSE_PX = 3          # the line this near an earlier point of itself closes the shape
    _CLOSE_SKIP = 8        # ... not counting its last points (they are always that near)
    _MIN_LOOP_PX = 6       # a closed loop smaller than this (jitter) does not count
    _HIDDEN_MS = -1.0e6    # where a dot outside the RR Display Range is put: far off the widget (_get_plot_xy)

    # the selected beats got another label, saved with the recording (how many)
    beat_labels_saved = pyqtSignal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._lasso = []              # QPointF, widget pixels
        self._lasso_drawing = False
        self._relabel_dir = None      # set_relabel_session_dir: the tab's recording folder
        self._jp_times = set()        # the times of the JP dots shown (set_data)

    def set_relabel_session_dir(self, getter):
        """Turn the saved beat labels on for this scatter (LORENZ, REPLAY):
        `getter()` gives the recording folder of the dots shown. The
        right-click menu then offers the HISTOGRAM tile menu's labels for
        the selected dots and saves them (contextMenuEvent). Not called
        (OVERVIEW; the user, 2026-12-30: "not in overview"): the menu has
        the view entries only."""
        self._relabel_dir = getter

    def _get_plot_xy(self):
        """(xs, ys) of the dots, dot i = beat i of the data given (set_data):
        a dot is drawn where both its RRs are inside the RR Display Range;
        one that is not is put at _HIDDEN_MS, far off the widget, and keeps
        its place in the lists.
        Was (LorenzCanvas): the x values inside the range and the y values
        inside the range, each list filtered on its own, then paired by
        position -- one RR outside the range (a pause above 2000 ms) is the
        x of one dot and the y of the dot before, so from there on dot j was
        not beat j: its colour (_beat_classes[j]), its selection and the
        time the tab jumps to (_all_rr_points[j]) were another beat's, and
        x and y of different beats were paired. 2026-12-10_10-54-52: 33 RRs
        outside, 1648 of 5733 dots paired wrongly, 1671 in another beat's
        colour; 2026-12-23_12-22-57: 11 outside, 1993 dots numbered up to
        11 beats off. A saved label (contextMenuEvent) needs dot i = beat i.
        DeltaRR view: LorenzCanvas's, unchanged."""
        if self._view_mode == "delta_rr":
            return super()._get_plot_xy()
        lo, hi = self._rr_range
        xs, ys = [], []
        for xv, yv in zip(self._x, self._y):
            if lo <= xv <= hi and lo <= yv <= hi:
                xs.append(xv)
                ys.append(yv)
            else:
                xs.append(self._HIDDEN_MS)
                ys.append(self._HIDDEN_MS)
        return xs, ys

    def _selected_beat_times(self) -> list:
        """The times (s) of the selected dots that are on the plot (inside
        the RR Display Range): the tab's rr_points, one per dot (set_data).
        [] when the scatter was given no time per dot (live chunks, the
        OVERVIEW scatter)."""
        pts = self._all_rr_points
        if not pts or len(pts) != len(self._x):
            return []
        lo, hi = self._rr_range
        return [float(pts[i][0]) for i in sorted(self._selected_indices)
                if 0 <= i < len(pts) and i < len(self._y)
                and lo <= self._x[i] <= hi and lo <= self._y[i] <= hi]

    def contextMenuEvent(self, event):
        """LorenzCanvas's View / Display / Zoom / Pixel Size / RR Display
        Range entries (_add_view_menus); with the saved beat labels on
        (set_relabel_session_dir; LORENZ, REPLAY) then "Beat Attribute" with
        the HISTOGRAM tile menu's labels for the selected dots, saved with
        the recording (_relabel_selected). Without it (OVERVIEW) the menu
        ends after the view entries.
        Was (LorenzCanvas's "Beat Attribute" N / S / V / P / AF / Other / X /
        U and "Delete Selected", on all three scatters): the dots recoloured
        or taken off this plot only -- nothing saved, no count changed, gone
        at the next reload. Taken off OVERVIEW's menu too (2026-12-30, the
        user: "haan overview ke menu se bhi hta do"), so LorenzCanvas's own
        menu, _reclassify and _delete_selected are not reached from here.
        "Delete Selected" is not offered: there is no saved "deleted beat";
        "Q  Unreadable" takes a beat out of the counts."""
        sd = self._relabel_dir() if callable(self._relabel_dir) else None
        menu = QMenu(self)
        menu.setStyleSheet(f"""
            QMenu {{ background: {COL_DARK}; color: white; border: 1px solid {COL_GREEN_DRK}; }}
            QMenu::item:selected {{ background: {COL_GREEN_DRK}; }}
            QMenu::item:disabled {{ color: #8A94A6; }}
            QMenu::separator {{ height: 1px; background: {COL_GREEN_DRK}; }}
        """)
        self._add_view_menus(menu)
        if sd:
            menu.addSeparator()
            self._add_beat_label_menu(menu, sd)
        menu.exec_(event.globalPos())

    def _add_view_menus(self, menu):
        """LorenzCanvas.contextMenuEvent's entries above "Beat Attribute",
        the same names and actions. Written again here: that menu is built
        and shown in one method of holter_widgets.py, which is in the Full
        Disclosure beats cache's code fingerprint (class docstring)."""
        view_menu = menu.addMenu("   View")
        act_lorenz = view_menu.addAction("RR Interval Scatter (Lorenz)")
        act_delta_rr = view_menu.addAction("DeltaRR Difference Scatter")
        act_lorenz.setCheckable(True)
        act_lorenz.setChecked(self._view_mode == "lorenz")
        act_delta_rr.setCheckable(True)
        act_delta_rr.setChecked(self._view_mode == "delta_rr")
        act_lorenz.triggered.connect(lambda: self._set_view("lorenz"))
        act_delta_rr.triggered.connect(lambda: self._set_view("delta_rr"))

        disp_menu = menu.addMenu("   Display")
        act_complete = disp_menu.addAction("Complete Scatter")
        act_timeshare = disp_menu.addAction("Time-sharing Scatter (16 panels)")
        act_complete.setCheckable(True)
        act_complete.setChecked(self._display_mode == "complete")
        act_timeshare.setCheckable(True)
        act_timeshare.setChecked(self._display_mode == "timesharing")
        act_complete.triggered.connect(lambda: self._set_display("complete"))
        act_timeshare.triggered.connect(lambda: self._set_display("timesharing"))

        menu.addSeparator()

        zoom_menu = menu.addMenu("   Zoom")
        zoom_menu.addAction("Zoom In  (+)").triggered.connect(lambda: self._do_zoom(True))
        zoom_menu.addAction("Zoom Out (-)").triggered.connect(lambda: self._do_zoom(False))
        zoom_menu.addAction("Reset Zoom").triggered.connect(lambda: self._reset_zoom())

        pix_menu = menu.addMenu("   Pixel Size")
        pix_menu.addAction("Small  (2 px)").triggered.connect(lambda: self._set_pixel(2))
        pix_menu.addAction("Medium (3 px)").triggered.connect(lambda: self._set_pixel(3))
        pix_menu.addAction("Large  (5 px)").triggered.connect(lambda: self._set_pixel(5))

        rng_menu = menu.addMenu("   RR Display Range")
        rng_menu.addAction("Auto (200--2000 ms)").triggered.connect(lambda: self._set_rr_range(200, 2000))
        rng_menu.addAction("Normal (400--1200 ms)").triggered.connect(lambda: self._set_rr_range(400, 1200))
        rng_menu.addAction("Wide (100--3000 ms)").triggered.connect(lambda: self._set_rr_range(100, 3000))
        rng_menu.addAction("Custom...").triggered.connect(self._custom_rr_range_dialog)

    def _add_beat_label_menu(self, menu, sd: str):
        """A line saying which beats are selected (how many, their system
        time span, their labels now) and "Beat Attribute": the labels of the
        HISTOGRAM tile menu (holter_histogram._on_tile_menu) -- N, S (SVE /
        atrial escape), V (VE / ventricular escape), Q -- and "Back to the
        detector's label" when a selected beat was changed. Only in the
        complete RR scatter: the DeltaRR and the time-sharing views have no
        dot-to-beat map."""
        from ..beat_label_edits import LABELS
        plain =  self._view_mode == "lorenz" and self._display_mode == "complete"
        beats = beats_at_times(sd, self._selected_beat_times()) if plain and self._selected_indices else []
        if not plain:
            text = "Beat labels: in the complete RR scatter only"
        elif not beats:
            text = "No beat selected  (draw around the dots first)"
        else:
            from collections import Counter
            ts = [float(b.get('timestamp', 0.0) or 0.0) for b in beats]
            when = _format_system_time(sd, min(ts))
            if len(beats) > 1:
                when += f" - {_format_system_time(sd, max(ts))}"
            now = Counter(self._beat_letter(b) for b in beats)
            text = (f"{len(beats)} beat{'s' if len(beats) != 1 else ''}  \u00B7  {when}  \u00B7  "
                    + ", ".join(f"{lab} {n}" for lab, n in sorted(now.items())))
        head = menu.addAction("   " + text)
        head.setEnabled(False)
        attr_menu = menu.addMenu("   Beat Attribute")
        attr_menu.setStyleSheet(menu.styleSheet())
        attr_menu.setEnabled(bool(beats))
        if not beats:
            return
        for lab, name in LABELS.items():
            if lab == 'E':
                continue
            if lab in ('S', 'V'):
                group = attr_menu.addMenu("S    Supraventricular" if lab == 'S' else "V    Ventricular")
                group.setStyleSheet(menu.styleSheet())
                group.addAction(f"{lab}    {'SVE (PAC)' if lab == 'S' else 'VE (PVC)'}").triggered.connect(
                    lambda _c=False, new=lab: self._relabel_selected(sd, beats, new))
                group.addAction("AE    Atrial escape" if lab == 'S' else "VE    Ventricular escape").triggered.connect(
                    lambda _c=False, typ=('atrial' if lab == 'S' else 'ventricular'):
                    self._relabel_selected(sd, beats, 'E', typ))
                continue
            attr_menu.addAction(f"{lab}    {name}").triggered.connect(
                lambda _c=False, new=lab: self._relabel_selected(sd, beats, new))
        changed = [b for b in beats if b.get('edited')]
        if changed:
            attr_menu.addSeparator()
            attr_menu.addAction(
                f"Back to the detector's label ({len(changed)} changed beat{'s' if len(changed) != 1 else ''})"
            ).triggered.connect(lambda _c=False: self._relabel_selected(sd, changed, None))

    def _beat_letter(self, beat) -> str:
        """A selected beat's letter in the right-click line: JP for a dot of
        the plot's JP class (one of an SVT run has the label N), VE / AE / JE
        for an escape beat, else its label."""
        if float(beat.get('timestamp', 0.0) or 0.0) in self._jp_times:
            return 'JP'
        if str(beat.get('label', 'N')) == 'E' or beat.get('escape_type'):
            return {'ventricular': 'VE', 'atrial': 'AE', 'junctional': 'JE'}.get(beat.get('escape_type'), 'VE')
        return str(beat.get('label', 'N'))

    def _relabel_selected(self, sd: str, beats, new_label: Optional[str], escape_type: Optional[str] = None):
        """Save `new_label` (None: the detector's own) for `beats`
        (relabel_beats), asking first when it is more than one beat -- one
        click can change a whole cloud. Then the selection is dropped and
        beat_labels_saved tells the tab, which tells the main window
        (holter_ui._on_lorenz_beat_labels_changed): every tab and number
        that reads the beats reads them again."""
        from ..beat_label_edits import LABELS
        from .holter_hrv import themed_message_box
        if new_label is None:
            what = "back to the detector's label"
        elif new_label == 'E':
            what = "to " + {'atrial': 'AE (atrial escape)', 'junctional': 'JE (junctional escape)'}.get(
                escape_type, 'VE (ventricular escape)')
        else:
            what = f"to {new_label} ({LABELS[new_label]})"
        if len(beats) > 1:
            ts = [float(b.get('timestamp', 0.0) or 0.0) for b in beats]
            ask = themed_message_box(
                self, QMessageBox.Question, "Beat label",
                f"Change {len(beats)} beats ({_format_system_time(sd, min(ts))} - "
                f"{_format_system_time(sd, max(ts))}) {what}?\n\n"
                "The labels are saved with the recording: the report and every count follow them.",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
            if ask != QMessageBox.Yes:
                return
        n, saved = relabel_beats(sd, beats, new_label, escape_type)
        if not saved:
            themed_message_box(self, QMessageBox.Warning, "Beat label",
                               "The new labels could not be saved in the recording folder.")
            return
        if not n:
            return
        print(f"[Lorenz] {n} beat(s) relabelled {what} ({os.path.basename(sd)})")
        self._selected_indices.clear()
        self._clear_lasso()
        self.update()
        self.beat_labels_saved.emit(n)

    def _clear_lasso(self):
        self._lasso = []
        self._lasso_drawing = False

    # the axis (2026-12-18, E83): every scatter opens zoomed out
    def _get_axis_range(self):
        """(x_min, x_max, y_min, y_max), in ms. Lorenz view: at zoom 1 --
        how the LORENZ, OVERVIEW and REPLAY scatters open, and after Reset
        Zoom or an RR Display Range pick -- the whole range, 0 .. the top of
        the RR Display Range (2000 ms on Auto). Was (LorenzCanvas): the
        5th..95th percentile of the dots +-50 ms, a close-up of the main
        cluster (e.g. 650..1150 ms) the user had to wheel out of.
        Zooming in (wheel, Zoom menu; down to LorenzCanvas's 0.2, a 400 ms
        window on Auto) narrows the window around the middle of the dots
        (_dots_centre), slid back inside 0 .. top where it would cross an
        end; zooming out stops at 1 (wheelEvent, _do_zoom), the opening
        view; were the level above 1 the window would widen from 0. The
        zoom level is not
        reset by set_data (LorenzCanvas), so a filter button keeps it.
        DeltaRR view: LorenzCanvas's, unchanged."""
        if self._view_mode == "delta_rr":
            return super()._get_axis_range()
        top = float(self._rr_range[1])
        width = top * self._zoom_level
        if width >= top:
            return 0.0, width, 0.0, width
        lo = min(max(0.0, self._dots_centre() - width / 2.0), top - width)
        return lo, lo + width, lo, lo + width

    def _dots_centre(self):
        """The middle of the dots, in ms, that zooming in closes on: the
        middle of the x_range the tab passed (LORENZ, REPLAY: lorenz_beats.
        plot_range, the shown RRs' 5th..95th percentile +-50 ms); with none
        (OVERVIEW, REPLAY's live-signal scatter) the same worked out here
        from the dots within the RR Display Range, their median when the
        5th..95th are under 250 ms apart."""
        if self._x_range is not None:
            return (self._x_range[0] + self._x_range[1]) / 2.0
        rr_lo, rr_hi = self._rr_range
        vals = [v for v in self._x + self._y if rr_lo <= v <= rr_hi]
        if not vals:
            return (rr_lo + rr_hi) / 2.0
        lo, hi = float(np.percentile(vals, 5)), float(np.percentile(vals, 95))
        if hi - lo < 250:
            return float(np.median(vals))
        return (max(0.0, lo - 50.0) + hi + 50.0) / 2.0

    # the shape is in pixels: anything that moves or replaces the dots drops it
    def set_data(self, *args, **kwargs):
        """LorenzCanvas.set_data; a junctional premature dot ('JP') is given
        to it as 'JE', so both junctional classes have the one colour of
        LorenzCanvas's colour map, which has no JP (white, "Other", without
        this; not added there: holter_widgets.py is in the saved beats' cache
        key, an edit re-analyses every recording). Colour only: the filter
        buttons, counts and saved labels read lorenz_beats' own classes, and
        the right-click line names those dots JP (_jp_times: their times)."""
        self._clear_lasso()
        if kwargs.get('beat_classes'):
            kwargs['beat_classes'] = ['JE' if c == 'JP' else c for c in kwargs['beat_classes']]
        self._jp_times = {float(p[0]) for p in kwargs.get('rr_points') or [] if p[2] == 'JP'}
        if self._jp_times:
            kwargs['rr_points'] = [(p[0], p[1], 'JE') if p[2] == 'JP' else p for p in kwargs['rr_points']]
        super().set_data(*args, **kwargs)

    def wheelEvent(self, event):
        self._clear_lasso()
        super().wheelEvent(event)
        self._zoom_level = min(1.0, self._zoom_level)

    # 2026-12-18 (E83, user: "first time ... zoom out nhi kr skta / sirf zoom
    # in krna chaiye / jab zoomed in ho toh zoom out hona chaiye back to
    # default tak"): wheel down / Zoom Out stop at zoom 1, the view the plot
    # opens with (0 .. 2000 ms); LorenzCanvas let them go on to 5x. Both
    # views (Lorenz, DeltaRR).
    def _do_zoom(self, zoom_in):
        super()._do_zoom(zoom_in)
        self._zoom_level = min(1.0, self._zoom_level)

    def resizeEvent(self, event):
        self._clear_lasso()
        super().resizeEvent(event)

    def mouseDoubleClickEvent(self, event):
        self._clear_lasso()
        super().mouseDoubleClickEvent(event)

    def mousePressEvent(self, event):
        if self._display_mode != "complete" or event.button() != Qt.LeftButton:
            super().mousePressEvent(event)
            return
        self._lasso = [QPointF(event.pos())]
        self._lasso_drawing = True
        self._selected_indices.clear()
        self.update()

    def mouseMoveEvent(self, event):
        if not self._lasso_drawing:
            super().mouseMoveEvent(event)
            return
        p, last = QPointF(event.pos()), self._lasso[-1]
        if abs(p.x() - last.x()) + abs(p.y() - last.y()) < 2:
            return
        loop = self._loop_closed_by(p)
        if loop is not None:
            # the line met itself: that loop is the shape, at once
            self._lasso = loop
            self._lasso_drawing = False
            self._select_in_lasso()
        else:
            self._lasso.append(p)
        self.update()

    def _loop_closed_by(self, p):
        """The closed loop when the new piece (last point -> p) crosses an
        earlier piece of the line, or p comes within _CLOSE_PX of an earlier
        point (the newest _CLOSE_SKIP not counted): the points from there to
        p, as a list; None when it does not, or the loop is smaller than
        _MIN_LOOP_PX across."""
        pts = self._lasso
        a = pts[-1]

        def cross(o, u, v):
            return (u.x() - o.x()) * (v.y() - o.y()) - (u.y() - o.y()) * (v.x() - o.x())

        loop = None
        # pieces k -> k+1 that do not touch the new one (the last one shares a)
        for k in range(len(pts) - 2):
            c, d = pts[k], pts[k + 1]
            d1, d2 = cross(c, d, a), cross(c, d, p)
            d3, d4 = cross(a, p, c), cross(a, p, d)
            if ((d1 > 0) != (d2 > 0)) and ((d3 > 0) != (d4 > 0)) and d1 != d2 and d3 != d4:
                t = d3 / (d3 - d4)          # where on c -> d
                x = QPointF(c.x() + t * (d.x() - c.x()), c.y() + t * (d.y() - c.y()))
                loop = [x] + pts[k + 1:] + [x]
                break
        if loop is None:
            r2 = self._CLOSE_PX ** 2
            for k in range(max(0, len(pts) - self._CLOSE_SKIP)):
                q = pts[k]
                if (q.x() - p.x()) ** 2 + (q.y() - p.y()) ** 2 <= r2:
                    loop = pts[k:] + [p]
                    break
        if loop is None or len(loop) < 4:
            return None
        xs_ = [q.x() for q in loop]
        ys_ = [q.y() for q in loop]
        if max(xs_) - min(xs_) < self._MIN_LOOP_PX and max(ys_) - min(ys_) < self._MIN_LOOP_PX:
            return None
        return loop

    def mouseReleaseEvent(self, event):
        if not self._lasso_drawing or event.button() != Qt.LeftButton:
            super().mouseReleaseEvent(event)
            return
        self._lasso_drawing = False
        self._select_in_lasso()
        self.update()

    def _dot_positions(self):
        """(px, py) of every dot where _paint_complete draws it (left margin
        44 px). LorenzCanvas._compute_plot_coords, which its ellipse used,
        takes 40 px, so its hit test sat 4 px left of the dots."""
        w, h = self.width(), self.height()
        left, top, right, bottom = 44, 16, 16, 28
        plot_w = max(1, w - left - right)
        plot_h = max(1, h - top - bottom)
        x_min, x_max, y_min, y_max = self._get_axis_range()
        rng_x = max(x_max - x_min, 1.0)
        rng_y = max(y_max - y_min, 1.0)
        xs, ys = self._get_plot_xy()
        return [(int(left + (xv - x_min) / rng_x * plot_w), int(top + plot_h - (yv - y_min) / rng_y * plot_h))
                for xv, yv in zip(xs, ys)]

    def _select_in_lasso(self):
        pts = self._lasso
        dots = self._dot_positions()
        xs_ = [p.x() for p in pts]
        ys_ = [p.y() for p in pts]
        if len(pts) < 3 or (max(xs_) - min(xs_) < 4 and max(ys_) - min(ys_) < 4):
            # a click: the dots right under it
            c, r2 = pts[0], self._CLICK_RADIUS_PX ** 2
            sel = {i for i, (px, py) in enumerate(dots) if (px - c.x()) ** 2 + (py - c.y()) ** 2 <= r2}
            self._lasso = []
        else:
            path = QPainterPath(pts[0])
            for p in pts[1:]:
                path.lineTo(p)
            path.closeSubpath()
            path.setFillRule(Qt.WindingFill)      # a loop drawn over itself still holds its inside
            sel = {i for i, (px, py) in enumerate(dots) if path.contains(QPointF(px, py))}
        self._selected_indices = sel
        self.beats_selected.emit(list(sel))

    def paintEvent(self, event):
        super().paintEvent(event)
        if len(self._lasso) < 2 or self._display_mode != "complete":
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        path = QPainterPath(self._lasso[0])
        for p in self._lasso[1:]:
            path.lineTo(p)
        if self._lasso_drawing:
            # the line so far (no dashed line back to the start)
            painter.setPen(QPen(self._LASSO_LINE, 1.5))
            painter.setBrush(Qt.NoBrush)
            painter.drawPath(path)
        else:
            path.closeSubpath()
            painter.setPen(QPen(self._LASSO_LINE, 1.5))
            painter.setBrush(QBrush(self._LASSO_FILL))
            painter.drawPath(path)
        painter.end()


# 11b. HOLTER LORENZ PANEL
class HolterLorenzPanel(QWidget):
    seek_requested = pyqtSignal(float)
    # beats got another label from the scatter's right-click menu, saved
    # (FreehandLorenzCanvas.beat_labels_saved) -- the main window reads the
    # beats again for every tab (holter_ui._on_lorenz_beat_labels_changed)
    beat_labels_changed = pyqtSignal()

    def __init__(self, parent=None, duration_sec: float = 86400, replay_engine=None):
        super().__init__(parent)
        self.duration_sec = duration_sec
        self.replay_engine = replay_engine
        self.setStyleSheet(f"background:{UI_BG};")
        self._metrics_list = []
        self._all_beat_data = []  # Store (time, rr, beat_class, metric_ref) for beat selection
        self._current_replay_data = None  # Store current 12-lead frame for beat selection display
        self._current_replay_start_sec = 0.0
        self._current_replay_beat_annotations = None
        self._build_ui()

    def _build_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(4)

        # Top Section: the RR trend of the full recording (RRTrendCanvas)
        self.rr_trend_canvas = RRTrendCanvas(self, title="RR Trend (Full Recording)")
        self.rr_trend_canvas.setFixedHeight(120)
        
        layout.addWidget(self.rr_trend_canvas)

        # Middle Section Splitter
        mid_splitter = QSplitter(Qt.Horizontal)
        
        # Left side of mid splitter: Lorenz Plot + Buttons
        lorenz_container = QFrame()
        lorenz_container.setObjectName("lzLorenzCard")
        lorenz_container.setStyleSheet(f"QFrame#lzLorenzCard{{background:{UI_PANEL};border:1px solid {UI_BORDER};"
                                       f"border-radius:8px;}}")
        l_layout = QVBoxLayout(lorenz_container)
        l_layout.setContentsMargins(8, 8, 8, 8)
        l_layout.setSpacing(6)
        lz_title = QLabel("RR SCATTER (LORENZ)")
        lz_title.setStyleSheet(f"color:{UI_TEXT};font-size:12px;font-weight:800;letter-spacing:1px;"
                               f"background:transparent;border:none;border-left:3px solid {COL_GREEN};"
                               f"padding:2px 8px;")
        l_layout.addWidget(lz_title)
        
        self.lorenz_canvas = FreehandLorenzCanvas()     # free-hand lasso selection
        self.lorenz_canvas.beats_selected.connect(self._on_beats_selected)
        # right-click "Beat Attribute": saved with the recording (2026-12-30)
        self.lorenz_canvas.set_relabel_session_dir(lambda: getattr(self, '_lorenz_session_dir', None))
        self.lorenz_canvas.beat_labels_saved.connect(
            lambda _n: QTimer.singleShot(0, self.beat_labels_changed.emit))
        # Square-ish plot at the top of the column: up to as tall as the
        # column is wide (see _fit_to_height), shrinking on short screens so
        # the filter buttons below never overlap it.
        self.lorenz_canvas.setMinimumSize(200, 160)
        self.lorenz_canvas.setMaximumHeight(350)
        self.lorenz_canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        l_layout.addWidget(self.lorenz_canvas, 1)

        # Filter buttons, two rows: All N P AF X / Unidentified (two columns
        # wide) S J V. S, J and V hold two classes each (lorenz_beats.
        # BUTTON_CLASSES): a click shows the first, the menu has both.
        btn_row = QGridLayout()
        btn_row.setHorizontalSpacing(4)
        btn_row.setVerticalSpacing(4)
        btn_row.setContentsMargins(0, 2, 0, 2)
        self._filter_btns = {}
        self._current_filter = "all"
        for key, lbl in [
            ("all", "All"),
            ("N", "N"),
            ("P", "P"),
            ("AF", "AF"),
            ("X", "X"),
            ("U", "Unidentified"),
        ]:
            btn = QPushButton(lbl)
            btn.setCheckable(True)
            btn.setChecked(key == "all")
            btn.setToolTip(f"Filter by {lbl}")
            btn.setFixedHeight(28)
            btn.setStyleSheet(_style_filter_btn(active=(key == "all")))
            btn.setCursor(Qt.PointingHandCursor)
            btn.clicked.connect(lambda checked=False, k=key: self._set_lorenz_filter(k))
            self._filter_btns[key] = btn
            if key == "U":
                btn_row.addWidget(btn, 1, 0, 1, 2)
            else:
                btn_row.addWidget(btn, 0, len(self._filter_btns) - 1)
        for _c in range(5):
            btn_row.setColumnStretch(_c, 1)

        # S is a compact dropdown: SVE/PAC or atrial escape.
        s_btn = QToolButton()
        s_btn.setText("S")
        s_btn.setToolButtonStyle(Qt.ToolButtonTextOnly)
        s_btn.setPopupMode(QToolButton.MenuButtonPopup)
        s_btn.setCheckable(True)
        s_btn.setFixedHeight(28)
        s_btn.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        s_btn.setCursor(Qt.PointingHandCursor)
        s_btn.setToolTip("Supraventricular beats: SVE/PAC or atrial escape")
        s_menu = QMenu(s_btn)
        s_menu.setStyleSheet(f"QMenu{{background:{UI_PANEL};color:{UI_TEXT};border:1px solid {UI_BORDER};}}"
                             f"QMenu::item{{padding:5px 18px;}}QMenu::item:selected{{background:#1E3A5F;}}")
        s_act = s_menu.addAction("S    SVE (PAC)")
        se_act = s_menu.addAction("AE   Atrial escape")
        s_act.triggered.connect(lambda _=False: self._set_lorenz_filter("S"))
        se_act.triggered.connect(lambda _=False: self._set_lorenz_filter("AE"))
        s_btn.setMenu(s_menu)
        s_btn.clicked.connect(lambda _=False: self._set_lorenz_filter("S"))
        s_btn.setStyleSheet(_style_filter_btn(active=False).replace("QPushButton", "QToolButton"))
        self._filter_btns["S"] = s_btn
        btn_row.addWidget(s_btn, 1, 2)

        # J holds the junctional beats: premature (JP, its default) or
        # junctional escape (JE).
        j_btn = QToolButton()
        j_btn.setText("J")
        j_btn.setToolButtonStyle(Qt.ToolButtonTextOnly)
        j_btn.setPopupMode(QToolButton.MenuButtonPopup)
        j_btn.setCheckable(True)
        j_btn.setFixedHeight(28)
        j_btn.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        j_btn.setCursor(Qt.PointingHandCursor)
        j_btn.setToolTip("Junctional beats: premature (JP) or junctional escape (JE)")
        j_menu = QMenu(j_btn)
        j_menu.setStyleSheet(s_menu.styleSheet())
        j_menu.addAction("JP   Junctional premature").triggered.connect(
            lambda _=False: self._set_lorenz_filter("JP"))
        j_menu.addAction("JE   Junctional escape").triggered.connect(
            lambda _=False: self._set_lorenz_filter("JE"))
        j_btn.setMenu(j_menu)
        j_btn.clicked.connect(lambda _=False: self._set_lorenz_filter("JP"))
        j_btn.setStyleSheet(_style_filter_btn(active=False).replace("QPushButton", "QToolButton"))
        self._filter_btns["J"] = j_btn
        btn_row.addWidget(j_btn, 1, 3)

        # V is a compact clinical dropdown: ordinary ventricular ectopy (V)
        # or ventricular escape (VE).
        v_btn = QToolButton()
        v_btn.setText("V")
        v_btn.setToolButtonStyle(Qt.ToolButtonTextOnly)
        v_btn.setPopupMode(QToolButton.MenuButtonPopup)
        v_btn.setCheckable(True)
        v_btn.setChecked(False)
        v_btn.setFixedHeight(28)
        v_btn.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        v_btn.setCursor(Qt.PointingHandCursor)
        v_btn.setToolTip("Ventricular beats: VE/PVC or Escape")
        v_menu = QMenu(v_btn)
        v_menu.setStyleSheet(f"QMenu{{background:{UI_PANEL};color:{UI_TEXT};border:1px solid {UI_BORDER};}}"
                             f"QMenu::item{{padding:5px 18px;}}QMenu::item:selected{{background:#1E3A5F;}}")
        v_act = v_menu.addAction("V    VE (PVC)")
        e_act = v_menu.addAction("VE   Ventricular escape")
        v_act.triggered.connect(lambda _=False: self._set_lorenz_filter("V"))
        e_act.triggered.connect(lambda _=False: self._set_lorenz_filter("VE"))
        v_btn.setMenu(v_menu)
        v_btn.clicked.connect(lambda _=False: self._set_lorenz_filter("V"))
        v_btn.setStyleSheet(_style_filter_btn(active=False).replace("QPushButton", "QToolButton"))
        self._filter_btns["V"] = v_btn
        btn_row.addWidget(v_btn, 1, 4)
        l_layout.addLayout(btn_row)

        # beats per class (plain text: the space under the buttons was empty)
        cls_title = QLabel("BEAT CLASSES")
        cls_title.setStyleSheet(f"color:{UI_MUTED};font-size:9px;font-weight:700;letter-spacing:1px;"
                                f"background:transparent;border:none;padding:6px 2px 0 2px;")
        l_layout.addWidget(cls_title)
        self._class_table = QTableWidget(0, 3)
        self._class_table.setHorizontalHeaderLabels(["Class", "Beats", "%"])
        self._class_table.verticalHeader().setVisible(False)
        self._class_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self._class_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        self._class_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeToContents)
        self._class_table.horizontalHeader().setFixedHeight(26)
        self._class_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self._class_table.setSelectionMode(QAbstractItemView.NoSelection)
        self._class_table.setFocusPolicy(Qt.NoFocus)
        self._class_table.setShowGrid(False)
        self._class_table.setStyleSheet(_overview_table_style())
        l_layout.addWidget(self._class_table, 1)
        hint = QLabel("Drag on the plot to select beats \u00b7 right-click for options")
        hint.setStyleSheet(f"color:{UI_MUTED};font-size:10px;background:transparent;border:none;")
        hint.setWordWrap(True)
        l_layout.addWidget(hint)
        self._lorenz_container = lorenz_container
        lorenz_container.installEventFilter(self)  # splitter drags resize it alone

        # Internal state for view/display toggle helpers (used by right-click context menu)
        self._pixel_cycle = [2, 3, 5]
        self._pixel_idx   = 1

        mid_splitter.addWidget(lorenz_container)
        
        # Right side of mid splitter: 12-Lead ECG Grid (3 columns x 4 rows)
        leads_container = QFrame()
        leads_container.setObjectName("lzLeadsCard")
        leads_container.setStyleSheet(f"QFrame#lzLeadsCard{{background:{UI_PANEL};border:1px solid {UI_BORDER};"
                                      f"border-radius:8px;}}")
        leads_layout = QVBoxLayout(leads_container)
        leads_layout.setContentsMargins(10, 8, 10, 10)
        leads_layout.setSpacing(8)

        # Header: title on an accent bar, and how the grid gets filled.
        head = QHBoxLayout()
        head.setSpacing(10)
        head_title = QLabel("12-LEAD ECG")
        head_title.setStyleSheet(f"color:{UI_TEXT};font-size:12px;font-weight:800;letter-spacing:1px;"
                                 f"background:transparent;border:none;border-left:3px solid {COL_GREEN};"
                                 f"padding:2px 8px;")
        head_hint = QLabel("Select points on the Lorenz plot to show those beats on all 12 leads")
        head_hint.setStyleSheet(f"color:{UI_MUTED};font-size:11px;background:transparent;border:none;")
        head_hint.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        # May shrink (cut at the left edge) instead of widening the grid.
        head_hint.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        head_hint.setMinimumWidth(0)
        head.addWidget(head_title)
        head.addWidget(head_hint, 1)
        leads_layout.addLayout(head)

        # Create 12-lead grid: 4 rows x 3 columns
        grid_layout = QGridLayout()
        grid_layout.setHorizontalSpacing(8)
        grid_layout.setVerticalSpacing(8)
        grid_layout.setContentsMargins(0, 0, 0, 0)

        self._lead_names = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
        self._lead_strips = {}  # Dictionary to store ECG strip canvases by lead name

        for idx, lead_name in enumerate(self._lead_names):
            row = idx // 3  # 0-3 (4 rows)
            col = idx % 3   # 0-2 (3 columns)

            # One cell per lead: the strip fills the whole cell (its trace
            # height scales with the canvas height), lead name as a tag on it
            # (lead_strip_cell).
            # ECG strip canvas for this lead - with show_annotations=False to hide N labels and numbers
            strip = ECGStripCanvas(height=60, color=COL_GREEN, pen_width=0.8, lead_name=lead_name, show_vertical_lines=False, show_annotations=False)
            strip.set_gain(1.0)
            strip.setMinimumHeight(44)
            strip.setMaximumHeight(16777215)
            strip.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
            self._lead_strips[lead_name] = strip
            lead_frame = lead_strip_cell(strip, lead_name)

            grid_layout.addWidget(lead_frame, row, col)

        for r in range(4):
            grid_layout.setRowStretch(r, 1)
        for c in range(3):
            grid_layout.setColumnStretch(c, 1)
        leads_layout.addLayout(grid_layout, 1)
        mid_splitter.addWidget(leads_container)

        lorenz_container.setMinimumWidth(300)
        lorenz_container.setMaximumWidth(450)
        mid_splitter.setSizes([400, 1200])
        mid_splitter.setStretchFactor(0, 0)
        mid_splitter.setStretchFactor(1, 1)
        
        layout.addWidget(mid_splitter, stretch=2)

        # Bottom Section: the Lead II strip (set_replay_frame) in a cell like
        # the 12-lead cells above, its lead named on it; the cell has the
        # height the bare strip had (_fit_to_height)
        self.ecg_canvas = ECGStripCanvas()
        self.ecg_canvas.setFixedHeight(90 - LEAD_CELL_EXTRA_PX)
        self._strip_frame = lead_strip_cell(self.ecg_canvas, "Lead II")
        layout.addWidget(self._strip_frame)

    # Full heights of the top RR trend and the bottom strip's cell (strip +
    # frame) on a tall screen, and how far they may shrink on a short one.
    _RR_TREND_H = (70, 120)
    _BOTTOM_STRIP_H = (56, 90)

    def _fit_to_height(self):
        """Share the height so nothing overlaps on short screens: the top
        RR trend and the bottom strip give up height first (down to their
        minimum), and the Lorenz plot is kept about square."""
        h = self.height()
        spare = max(0.0, min(1.0, (h - 560) / 240.0))   # 0 at <= 560 px, 1 at >= 800 px
        lo, hi = self._RR_TREND_H
        self.rr_trend_canvas.setFixedHeight(int(round(lo + (hi - lo) * spare)))
        lo, hi = self._BOTTOM_STRIP_H
        self.ecg_canvas.setFixedHeight(int(round(lo + (hi - lo) * spare)) - LEAD_CELL_EXTRA_PX)
        cont = getattr(self, '_lorenz_container', None)
        if cont is not None:
            self.lorenz_canvas.setMaximumHeight(max(160, min(450, cont.width() - 20)))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._fit_to_height()

    def eventFilter(self, obj, event):
        if obj is getattr(self, '_lorenz_container', None) and event.type() == QEvent.Resize:
            self._fit_to_height()
        return super().eventFilter(obj, event)

    def update_from_metrics(self, metrics_list, duration_sec=None, session_dir=None):
        """Points and classes from the recording's saved PVC / PAC beats and
        auto segments (lorenz_beats, as the REPLAY Lorenz); the live chunks'
        RRs below only when those results are not saved."""
        self._metrics_list = list(metrics_list or [])
        if duration_sec:
            self.duration_sec = duration_sec
        if session_dir is not None:
            self._lorenz_session_dir = session_dir
        from ..lorenz_beats import lorenz_points, saved_beat_classes, CLASS_NAMES
        self._beat_points = lorenz_points(getattr(self, '_lorenz_session_dir', None))
        self._update_class_counts(CLASS_NAMES)
            
        pts = []
        rr_all = []
        rr_classes = []
        
        for m in self._metrics_list:
            t0 = float(m.get('t', 0.0) or 0.0)
            beat_labels = list(m.get('all_beats') or [])
            if 'rr_intervals_list' in m:
                rr_list = [float(v) for v in (m.get('rr_intervals_list') or []) if float(v) > 0]
                if rr_list:
                    dur = float(m.get('duration', 0.0) or 0.0)
                    step = (dur / max(1, len(rr_list))) if dur > 0 else 0.2
                    for i, rr in enumerate(rr_list):
                        beat_info = beat_labels[i] if i < len(beat_labels) and isinstance(beat_labels[i], dict) else {}
                        beat_class = _normalize_beat_class(
                            beat_info.get("label")
                            or beat_info.get("template_label")
                            or beat_info.get("auto_label")
                            or m.get("label")
                            or m.get("template_label")
                            or m.get("arrhythmia")
                            or (m.get("arrhythmias") or [None])[0]
                        )
                        t = t0 + i * step
                        pts.append((t, rr))
                        rr_all.append(rr)
                        rr_classes.append(beat_class)
                    continue
            rr_val = float(m.get('rr_ms', 0) or 0)
            if rr_val > 200:
                beat_class = _normalize_beat_class(
                    m.get("label")
                    or m.get("template_label")
                    or m.get("arrhythmia")
                    or (m.get("arrhythmias") or [None])[0]
                )
                pts.append((t0, rr_val))
                rr_all.append(rr_val)
                rr_classes.append(beat_class)
                
        # the clock axis's start: the recording's start time (its index), else
        # the first chunk's timestamp (RRTrendCanvas takes it only when it is one)
        sd = getattr(self, '_lorenz_session_dir', None)
        start_epoch = _recording_start_time(sd) if sd else None
        if start_epoch is None and self._metrics_list:
            start_epoch = self._metrics_list[0].get('timestamp')

        got = saved_beat_classes(sd) if self._beat_points is not None else None
        if got is not None:
            # the trend: every R-R of the recording between two beats whose
            # QRS was read, in 1 min chunks on a 48 h axis (RRTrendCanvas)
            pts = [(p[0], p[1]) for p in self._beat_points]
            self.rr_trend_canvas.set_beats(got[0], got[1], start_epoch)
        else:
            self.rr_trend_canvas.set_points(pts, start_epoch)
        self._pts = pts
        self._rr_all = rr_all
        self._rr_classes = rr_classes
        self._apply_lorenz_filter()

    def _update_class_counts(self, class_names):
        """Each filter button shows its beat count; the table lists them with
        their share (the points the plot shows; plain labels when there are
        none saved)."""
        from ..lorenz_beats import BUTTON_NAMES as names, button_class, class_counts
        points = getattr(self, "_beat_points", None)
        table = getattr(self, "_class_table", None)
        if points is None:
            for k, b in self._filter_btns.items():
                b.setText(names.get(k, k))
            if table is not None:
                table.setRowCount(0)
            return
        # (a junctional premature beat of a VT run is in JP and in V: the rows
        # can add up to more than Total by those)
        counts = class_counts(points)
        total = len(points)
        for k, b in self._filter_btns.items():
            shown_key = button_class(k, self._current_filter)
            n = total if shown_key == "all" else counts.get(shown_key, 0)
            b.setText(f"{names.get(shown_key, shown_key)}  {n:,}")
        if table is None:
            return
        order = [k for k in ("N", "S", "V", "VE", "AE", "JP", "JE", "P", "AF", "X", "U") if counts.get(k)]
        table.setRowCount(len(order) + 1)
        full = {"N": "Normal (sinus)", "S": "Supraventricular", "V": "Ventricular",
                "VE": "Ventricular escape", "AE": "Atrial escape", "JP": "Junctional premature",
                "JE": "Junctional escape", "P": "Paced",
                "AF": "AF / Atrial flutter", "X": "Artifact", "U": "Unidentified"}
        rows = [(full.get(k, class_names.get(k, k)) + f" ({k})", counts[k]) for k in order] + [("Total", total)]
        for r, (name, n) in enumerate(rows):
            pct = f"{100.0 * n / total:.1f}" if total else "0.0"
            for c, text in enumerate((name, f"{n:,}", pct)):
                item = QTableWidgetItem(text)
                item.setForeground(QColor(UI_TEXT if c else UI_MUTED))
                if r == len(rows) - 1:
                    f = item.font(); f.setBold(True); item.setFont(f)
                table.setItem(r, c, item)
            table.setRowHeight(r, 24)

    def _set_lorenz_filter(self, key: str):
        from ..lorenz_beats import CLASS_NAMES, button_class
        self._current_filter = key
        for k, btn in self._filter_btns.items():
            is_active = button_class(k, key) == key
            btn.setChecked(is_active)
            style = _style_filter_btn(active=is_active)
            if isinstance(btn, QToolButton):
                style = style.replace("QPushButton", "QToolButton")
            btn.setStyleSheet(style)
        # S / J / V name and count the class picked in their menu
        self._update_class_counts(CLASS_NAMES)
        self._apply_lorenz_filter()

    def _apply_lorenz_filter(self):
        pts = getattr(self, "_pts", [])
        rr_all = getattr(self, "_rr_all", [])
        rr_classes = getattr(self, "_rr_classes", [])
        filt = getattr(self, "_current_filter", "all")

        beat_points = getattr(self, "_beat_points", None)
        if beat_points is not None:
            from ..lorenz_beats import plot_data
            xs, ys, classes, points, rng, empty_text = plot_data(beat_points, filt)
            if xs:
                self.lorenz_canvas.set_data(xs, ys, x_range=rng, y_range=rng,
                                            beat_classes=classes, rr_points=points)
            else:
                self.lorenz_canvas.set_data([], [], rr_points=[], empty_text=empty_text)
            return

        if not rr_all:
            self.lorenz_canvas.set_data([], [])
            return

        if filt == "all":
            rr_n = [r for r, c in zip(rr_all, rr_classes) if r > 200]
            rr_n_classes = [c for r, c in zip(rr_all, rr_classes) if r > 200]
            rr_pts_full = [(t, r, c) for (t, r), c in zip(pts, rr_classes) if r > 200]
        else:
            filtered_indices = [i for i, (r, c) in enumerate(zip(rr_all, rr_classes)) if r > 200 and _class_matches_filter(c, filt)]
            rr_n = [rr_all[i] for i in filtered_indices]
            rr_n_classes = [rr_classes[i] for i in filtered_indices]
            rr_pts_full = [(pts[i][0], pts[i][1], rr_classes[i]) for i in filtered_indices if i < len(pts)]

        if len(rr_n) >= 2:
            rr_x = rr_n[:-1]
            rr_y = rr_n[1:]
            plot_beat_classes = rr_n_classes[:-1]

            lo = float(np.percentile(rr_n, 5))
            hi = float(np.percentile(rr_n, 95))
            if hi - lo < 250:
                center = float(np.median(rr_n))
                lo = center - 500.0
                hi = center + 500.0
            lo = max(0.0, lo - 50.0)
            hi = hi + 50.0
            self.lorenz_canvas.set_data(rr_x, rr_y, x_range=(lo, hi), y_range=(lo, hi),
                                        beat_classes=plot_beat_classes, rr_points=rr_pts_full)
        elif len(rr_n) == 1:
            self.lorenz_canvas.set_data([rr_n[0]], [rr_n[0]], x_range=(200, 1500), y_range=(200, 1500),
                                        beat_classes=rr_n_classes, rr_points=rr_pts_full)
        else:
            self.lorenz_canvas.set_data([], [])

    def set_replay_frame(self, data, beat_annotations=None, start_sec=0.0):
        """Store the current 12-lead frame data and display if beats are selected."""
        if data is None or data.shape[0] < 1:
            return
        
        # Store the current 12-lead data and timing info
        self._current_replay_data = data.copy() if hasattr(data, 'copy') else data
        self._current_replay_start_sec = start_sec
        self._current_replay_beat_annotations = beat_annotations
        
        # If beats were just selected, update the 12-lead strips with this data
        if getattr(self, '_beats_selected_for_display', False):
            self._beats_selected_for_display = False
            
            selected_beat_class = getattr(self, '_selected_beat_class', 'N')
            
            # Color mapping for arrhythmia types
            color_map = {
                "N":     "#00d215",  # Green
                "S":     "#ff3333",  # Red
                "V":     "#ff9900",  # Orange
                "P":     "#00e5ff",  # Cyan
                "AF":    "#ffd700",  # Gold
                "X":     "#888888",  # Gray
                "Other": "#00d215",  # Green
            }
            qrs_color = color_map.get(selected_beat_class, color_map["N"])
            
            print(f"DEBUG: Displaying 12-lead data for beat class: {selected_beat_class}, QRS color: {qrs_color}")
            
            if data.shape[0] >= 12:
                # Create time axis (assuming 500 Hz sampling rate)
                fs = 500  # Hz
                n_samples = data.shape[1]
                time_axis = np.linspace(0, n_samples / fs, n_samples)
                
                # Detect R-peaks in lead II and create beat annotations for highlighting
                r_peaks_ts = self._detect_qrs_peaks(data, fs=fs, start_sec=start_sec)
                
                # Create beat annotations for each detected R-peak with the anomaly color
                peak_annotations = []
                for peak_ts in r_peaks_ts:
                    peak_annotations.append({
                        'timestamp': peak_ts,
                        'label': selected_beat_class,
                        'color': qrs_color
                    })
                
                print(f"DEBUG: set_replay_frame - Found {len(peak_annotations)} R-peaks, Loading {len(self._lead_names)} leads")
                
                # Display data in each lead strip
                for idx, lead_name in enumerate(self._lead_names):
                    if idx < data.shape[0]:
                        strip = self._lead_strips[lead_name]
                        lead_signal = data[idx]
                        
                        # Set the data with beat annotations for QRS coloring
                        strip.set_data(time_axis, lead_signal, beat_annotations=peak_annotations, start_sec=start_sec)
                        
                        # Keep normal green color for the base waveform (QRS peaks will be colored by annotations)
                        strip.color = "#00d215"
                        strip.pen_width = 0.8
                        strip.update()
                
                print(f"DEBUG: set_replay_frame - Successfully updated all {len(self._lead_names)} lead strips with QRS highlighting")
            else:
                print(f"DEBUG: set_replay_frame - data.shape[0]={data.shape[0]} is less than 12 leads")
        
        # Always update the bottom ECG strip (lead II)
        N = data.shape[1]
        x = np.linspace(0, N / 500.0, N) if N > 0 else []
        if N > 0:
            ch_idx = 1 if data.shape[0] > 1 else 0
            self.ecg_canvas.set_data(x, data[ch_idx].copy())
    
    def _detect_qrs_peaks(self, data, fs=500, start_sec=0.0):
        """Detect QRS/R-peaks in the ECG data using lead II and return timestamps."""
        try:
            from scipy.signal import find_peaks
            
            # Use lead II (index 1) for peak detection - it typically has the most prominent R-peak
            lead_idx = 1 if data.shape[0] > 1 else 0
            signal = np.asarray(data[lead_idx], dtype=float)
            
            # Normalize signal for better peak detection
            sig_mean = np.mean(signal)
            sig_std = np.std(signal)
            if sig_std > 0:
                normalized = (signal - sig_mean) / sig_std
            else:
                normalized = signal - sig_mean
            
            # Find peaks with:
            # - Minimum distance of 300ms (150 samples at 500Hz) between R-peaks
            # - Height threshold above 0.5 standard deviations
            # - Prominence to avoid false positives
            min_distance = int(0.3 * fs)  # 300ms minimum between R-peaks
            peaks, properties = find_peaks(
                normalized,
                distance=min_distance,
                height=0.5,
                prominence=0.3
            )
            
            # Convert peak indices to timestamps
            peak_times = []
            for peak_idx in peaks:
                ts = start_sec + (peak_idx / fs)
                peak_times.append(ts)
            
            print(f"DEBUG: _detect_qrs_peaks - Found {len(peak_times)} peaks in lead {lead_idx}")
            return peak_times
            
        except Exception as e:
            print(f"DEBUG: Error detecting QRS peaks: {e}")
            import traceback
            traceback.print_exc()
            return []

    #     View / display toggle helpers                                         

    def _set_display_mode(self, mode):
        self.lorenz_canvas._set_display(mode)
        self._btn_complete.setChecked(mode == "complete")
        self._btn_timeshare.setChecked(mode == "timesharing")
        # Update button visual state
        active = _style_active_btn() if hasattr(__builtins__, '__name__') else _style_btn()
        try:
            self._btn_complete.setStyleSheet(
                _style_active_btn() if mode == "complete" else _style_btn())
            self._btn_timeshare.setStyleSheet(
                _style_active_btn() if mode == "timesharing" else _style_btn())
        except Exception:
            pass

    def _set_view_mode(self, mode):
        self.lorenz_canvas._set_view(mode)
        self._btn_lorenz.setChecked(mode == "lorenz")
        self._btn_delta.setChecked(mode == "delta_rr")
        try:
            self._btn_lorenz.setStyleSheet(
                _style_active_btn() if mode == "lorenz" else _style_btn())
            self._btn_delta.setStyleSheet(
                _style_active_btn() if mode == "delta_rr" else _style_btn())
        except Exception:
            pass

    def _cycle_pixel_size(self):
        self._pixel_idx = (self._pixel_idx + 1) % len(self._pixel_cycle)
        sz = self._pixel_cycle[self._pixel_idx]
        self.lorenz_canvas._set_pixel(sz)

    #     Signal handlers from LorenzCanvas                                     

    def _on_beats_selected(self, indices):
        """Display 12-lead ECG for selected beats or clear if no beats selected."""
        # If no beats are selected (empty click), clear the waveforms
        if not indices:
            print("DEBUG: Empty space clicked - clearing waveforms")
            self._clear_12lead_displays()
            return
        
        if not self.lorenz_canvas._all_rr_points:
            return
        
        pts = self.lorenz_canvas._all_rr_points
        times = [pts[i][0] for i in indices if i < len(pts)]
        beat_classes = [pts[i][2] for i in indices if i < len(pts)]
        
        if not times:
            return
        
        # Store which beat class is selected for use when data arrives
        self._selected_beat_class = beat_classes[0] if beat_classes else "N"
        self._beats_selected_for_display = True
        
        # Use median time to display ECG window
        target_t = float(np.median(times))
        
        print(f"DEBUG: Beats selected at time {target_t}, beat class: {self._selected_beat_class}")
        
        # Emit seek signal to trigger data broadcast
        self.seek_requested.emit(target_t)
    
    def _clear_12lead_displays(self):
        """Clear all 12-lead waveform displays by showing flatlines instead of disappearing."""
        fs = 500  # Hz
        # Create a short flatline signal (5 seconds at baseline)
        window_sec = 5.0
        n_samples = int(fs * window_sec)
        time_axis = np.linspace(0, window_sec, n_samples)
        
        # Create flatline signal (constant baseline value)
        flatline = np.full(n_samples, 2048.0)  # Baseline value for most leads
        
        for lead_name in self._lead_names:
            strip = self._lead_strips[lead_name]
            
            # Special case for aVR which has different baseline
            if lead_name == "aVR":
                signal = np.full(n_samples, -2048.0)  # Baseline for aVR
            else:
                signal = flatline.copy()
            
            # Set the flatline data
            strip.set_data(time_axis, signal)
            
            # Keep normal green color
            strip.color = "#00d215"
            strip.pen_width = 0.8
            strip.update()



