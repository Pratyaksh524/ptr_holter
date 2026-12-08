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

from PyQt5.QtCore import QEvent, QPoint, QPointF, QRect, QThread, QTimer, Qt, QObject, pyqtSignal
from PyQt5.QtGui import QBrush, QColor, QFont, QPainter, QPainterPath, QPalette, QPen, QPixmap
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
    _style_active_btn, _style_btn, _table_style, _template_filter_key,
    _card_style,
)

from .holter_widgets import ECGStripCanvas, HistogramCanvas, LorenzCanvas, MagnifierOverlay, STCanvas, STTMarkerCanvas
from .holter_lorenz import LEAD_CELL_EXTRA_PX, lead_strip_cell

# 11. HOLTER HISTOGRAM PANEL
def _rank_btn_style(active: bool) -> str:
    """One button of the ranking toggle (its group frame draws the outline)."""
    if active:
        return (f"QPushButton{{background:{UI_ACCENT};color:#FFFFFF;border:none;border-radius:6px;"
                "padding:4px 14px;font-size:12px;font-weight:bold;}")
    return (f"QPushButton{{background:transparent;color:{UI_MUTED};border:none;border-radius:6px;"
            "padding:4px 14px;font-size:12px;font-weight:bold;}"
            f"QPushButton:hover{{color:{UI_TEXT};background:#1A2C49;}}")


# ---------------------------------------------------------------------------
# Clinical Holter RR histogram
# ---------------------------------------------------------------------------
# The R-R histogram above the tab's own chart (HolterHistogramPanel
# _build_rr_chart): fixed bins, as Holter systems draw it, so two recordings
# look alike -- (lo, hi, step, unit, tick step): 50 ms bins from 200 to
# 3000 ms; everything at or below lo goes in a first "200-" bin, everything
# above hi in a last "3000+" bin. A bin is (a, b] -- shown "a+1~b" for whole
# milliseconds, e.g. 651~700 ms. Q beats (noise / not classifiable) and the
# interval after one are not counted: an artifact is no R-R interval.
_RR_HIST_SPEC = (200.0, 3000.0, 50.0, "ms", 400.0)


def _hist_bin_edges(lo, hi, step):
    n = int(round((hi - lo) / step))
    return [lo + i * step for i in range(n + 1)]


class RRHistogramCanvas(QWidget):
    """The histogram bars on a fixed axis (_RR_HIST_SPEC): grey bars, the
    selected bin(s) blue, log (decades 1, 10, 100 ...) or linear count axis
    with dashed lines, the axis labelled every tick step with "lo-" / "hi+"
    at the ends. A click emits bin_clicked(index) (-1 off the bars); a hover
    shows the bin's range and count. Drawing only: the panel keeps the data."""

    bin_clicked = pyqtSignal(int)

    _BAR = QColor(122, 122, 122)
    _BAR_SEL = QColor(UI_ACCENT)
    _MARGIN = (46, 10, 16, 26)          # left, top, right, bottom

    def __init__(self, parent=None):
        super().__init__(parent)
        self._counts = []               # per bin, first = "lo-", last = "hi+"
        self._spec = _RR_HIST_SPEC
        self._log = True
        self._sel = None                # (first, last) bin index, inclusive
        self._mark = None               # Dual mark: the first mark while waiting for the second
        self.setMinimumHeight(220)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setStyleSheet(f"background:{COL_BLACK};border:none;")

    def set_data(self, counts, spec, log_scale):
        self._counts = list(counts)
        self._spec = spec
        self._log = bool(log_scale)
        self.update()

    def set_selection(self, sel, mark=None):
        self._sel = sel
        self._mark = mark
        self.update()

    def _plot_rect(self):
        l, t, r, b = self._MARGIN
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
            sel = self._sel is not None and self._sel[0] <= i <= self._sel[1]
            col = self._BAR_SEL if sel else self._BAR
            p.fillRect(QRect(int(x0 + 1), int(y), max(1, int(bw) - 2), int(pr.bottom() - y)), col)
        if self._mark is not None and 0 <= self._mark < n:
            # Dual mark: the first mark, waiting for the second
            x0 = pr.left() + self._mark * bw
            p.setPen(QPen(QColor(UI_ACCENT_HOVER), 2))
            p.drawLine(int(x0 + bw / 2), pr.top(), int(x0 + bw / 2), pr.bottom())
        # value axis: baseline, minor tick every bin, label every tick step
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
            txt = (f"{e:g}" if unit != "ms" else f"{int(e)}")
            if j == 0:
                txt += "-"
            elif j == len(edges) - 1:
                txt += "+" + unit
            p.drawLine(x, pr.bottom(), x, pr.bottom() + 6)
            p.drawText(QRect(x - 30, pr.bottom() + 7, 60, 14), Qt.AlignHCenter | Qt.AlignTop, txt)
        p.end()

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.setFocus()
            self.bin_clicked.emit(self._bin_at(event.pos().x()))

    def mouseMoveEvent(self, event):
        i = self._bin_at(event.pos().x())
        if 0 <= i < len(self._counts):
            from PyQt5.QtWidgets import QToolTip
            QToolTip.showText(event.globalPos(), f"{self.bin_label(i)}: {self._counts[i]}", self)

    def bin_label(self, i, j=None):
        """The range of bins i..j as text: "651~700 ms" ((650, 700] in whole
        ms), "200- ms" (the first bin, <= 200), "3000+ ms" (the last, > 3000);
        a range reads "first~last"."""
        lo, hi, step, unit, _ = self._spec
        n = len(self._counts)
        j = i if j is None else j
        whole = unit == "ms"

        def fmt(v):
            return f"{int(round(v))}" if whole else f"{v:g}"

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


class HolterHistogramPanel(QWidget):
    seek_requested = pyqtSignal(float)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setStyleSheet(f"background:{UI_BG};")
        self._metrics = []
        self._rank_mode = "rri"
        self._selected_point = None
        # the R-R histogram on top (_build_rr_chart)
        self._session_dir = ""
        self._rr_beats_key = None
        self._rr_beats = None           # detector beats, or None
        self._rr_intervals = []
        self._rr_bin_of = []
        self._rr_sel = None             # (first, last) bin
        self._rr_mark = None            # Dual mark: the first mark
        self._rr_order = []             # interval indices of the selection, in time order
        self._rr_cur = 0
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
        layout.setSpacing(6)

        self._build_rr_chart(layout)

        title_row = QHBoxLayout()
        self._title_label = QLabel("Histogram - RR Interval Distribution")
        self._title_label.setStyleSheet(f"QLabel{{color:{UI_TEXT};font-size:14px;font-weight:bold;background:transparent;border:none;border-left:3px solid {UI_ACCENT};padding:2px 10px;}}")
        title_row.addWidget(self._title_label, 1)
        self._type_combo = QComboBox()
        self._type_combo.addItems(["RR Interval", "Heart Rate", "RRI Ratio"])
        self._type_combo.setStyleSheet(f"""
            QComboBox {{
                background:{UI_PANEL_ALT}; color:{UI_TEXT};
                border:1px solid {UI_BORDER}; padding:4px 8px; border-radius:6px;
            }}
            QComboBox:hover {{ border:1px solid {UI_ACCENT}; }}
            QComboBox QAbstractItemView {{
                background:{UI_PANEL}; color:{UI_TEXT}; border:1px solid {UI_BORDER};
                selection-background-color:#1E3A5F; selection-color:{UI_TEXT}; outline:0;
            }}
        """)
        self._type_combo.currentTextChanged.connect(self._on_type_changed)
        title_row.addWidget(self._type_combo)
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
        for lbl, mode in [("RRI Ranking", "rri"), ("Time Ranking", "time"),
                          ("Prematurity Ranking", "prematurity"), ("Similarity Ranking", "similarity")]:
            btn = QPushButton(lbl)
            btn.setCheckable(True)
            btn.setCursor(Qt.PointingHandCursor)
            btn.setFixedHeight(26)
            btn.setStyleSheet(_rank_btn_style(False))
            btn.clicked.connect(lambda _, m=mode: self._set_rank_mode(m))
            self._rank_buttons[mode] = btn
            rank_lay.addWidget(btn)
        btn_row.addWidget(rank_group)
        btn_row.addStretch()
        layout.addLayout(btn_row)

        self._hist_canvas = HistogramCanvas()
        self._hist_canvas.bar_clicked.connect(self._on_bar_clicked)
        layout.addWidget(self._hist_canvas, 1)
        self._selected_info = QLabel("Selected: none")
        self._selected_info.setStyleSheet(
            f"color:{UI_MUTED};font-size:11px;font-weight:bold;background:{UI_PANEL_ALT};"
            f"border:1px solid {UI_BORDER};border-radius:6px;padding:4px 10px;"
        )
        self._selected_info.setSizePolicy(QSizePolicy.Maximum, QSizePolicy.Fixed)
        layout.addWidget(self._selected_info, 0, Qt.AlignLeft)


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

        # the Lead II strip (set_replay_frame), in a cell like the LORENZ
        # tab's lead cells with its lead named on it; the cell keeps the
        # 60 px the bare strip had
        self._strip = ECGStripCanvas(height=60 - LEAD_CELL_EXTRA_PX)
        self._strip_frame = lead_strip_cell(self._strip, "Lead II")
        layout.addWidget(self._strip_frame)
        self._set_rank_mode("rri")

    def _set_rank_mode(self, mode: str):
        self._rank_mode = mode
        for key, btn in getattr(self, "_rank_buttons", {}).items():
            active = key == mode
            btn.setChecked(active)
            btn.setStyleSheet(_rank_btn_style(active))
        self._draw()
    
    def _on_type_changed(self, text):
        """Update title label when histogram type changes."""
        if text == "RR Interval":
            self._title_label.setText("Histogram - RR Interval Distribution")
        elif text == "Heart Rate":
            self._title_label.setText("Histogram - Heart Rate Distribution")
        elif text == "RRI Ratio":
            self._title_label.setText("Histogram - RRI Ratio Distribution")
        self._draw()

    def update_from_metrics(self, metrics_list: list, session_dir: Optional[str] = None):
        self._metrics = list(metrics_list or [])
        if session_dir is not None:
            self._session_dir = session_dir or ""
        self._draw()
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

    def _draw(self):
        points = self._build_points()
        rr_vals = [p['rr'] for p in points if p['rr'] > 200]
        if not rr_vals:
            self._hist_canvas.set_histogram_data([], mode=self._rank_mode)
            for key in self._hist_stats:
                self._hist_stats[key].setText('?')
            return

        rr_arr = np.array(rr_vals, dtype=float)
        median_rr = float(np.median(rr_arr)) if rr_arr.size else 0.0
        mean_rr = float(np.mean(rr_arr)) if rr_arr.size else 0.0
        
        # Get selected histogram type from dropdown
        hist_type = self._type_combo.currentText()
        
        # Build the value that is actually plotted.  Ranking must change the
        # histogram variable itself; sorting the points alone has no effect
        # on np.histogram().
        axis_label = hist_type
        if hist_type == "Heart Rate":
            # Convert RR intervals (ms) to Heart Rate (bpm): HR = 60000 / RR_ms
            for p in points:
                if p['rr'] > 0:
                    p['hr'] = 60000.0 / p['rr']
                else:
                    p['hr'] = 0.0
            for p in points:
                p['hist_value'] = p['hr']
            ranked = points
        elif hist_type == "RRI Ratio":
            # RRI Ratio = current RR / previous RR
            for i, p in enumerate(points):
                if i > 0:
                    prev_rr = points[i-1]['rr']
                    if prev_rr > 0:
                        p['rri_ratio'] = p['rr'] / prev_rr
                    else:
                        p['rri_ratio'] = 1.0
                else:
                    p['rri_ratio'] = 1.0
            for p in points:
                p['hist_value'] = p['rri_ratio']
            ranked = points
        else:
            # Default: RR Interval
            for p in points:
                p['hist_value'] = p['rr']
            ranked = points

        if self._rank_mode == 'time':
            axis_label = 'Time (s)'
            for p in ranked:
                p['hist_value'] = max(0.0, float(p['t']))
        elif self._rank_mode == 'prematurity':
            # Holter prematurity ratio: current RR / running reference RR.
            # Values below 1.0 are premature; 1.0 is the reference beat.
            axis_label = 'Prematurity Ratio'
            reference = mean_rr if mean_rr > 0 else 1.0
            for p in ranked:
                p['hist_value'] = p['rr'] / reference
        elif self._rank_mode == 'similarity':
            # No waveform template is carried by the histogram metrics, so
            # use interval similarity to the median NN interval as the stable
            # available proxy: 1.0 = identical, approaching 0 = dissimilar.
            axis_label = 'Similarity (%)'
            reference = max(median_rr, 1.0)
            for p in ranked:
                distance = abs(p['rr'] - reference) / reference
                p['hist_value'] = 100.0 / (1.0 + distance)

        self._hist_canvas.set_histogram_data(ranked, mode=self._rank_mode, data_type=axis_label)

        # The HRV figures from the NN intervals of the detector's beats
        # (holter_hrv -- the HRV tab's numbers), for the analysed recording;
        # the live chunks' RRs below only when the beats are not saved.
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
        saved beats, the auto segments or the doctor's segment labels change
        (the NNs leave out the AF / SVT / VT segments' beats); None without
        saved beats."""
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

    def _on_bar_clicked(self, payload: dict):
        if not payload:
            self._selected_point = None
            self._selected_info.setText("Selected: none")
            return
        count = int(payload.get('count', 0) or 0)
        lo, hi = payload.get('range', (0.0, 0.0))
        rr_center = float(payload.get('center_rr', 0.0) or 0.0)
        times = [float(t) for t in (payload.get('times', []) or []) if float(t) >= 0]
        if times:
            target = float(np.median(times))
        else:
            target = float(payload.get('center_t', 0.0) or 0.0)
        self._selected_point = payload
        self._selected_info.setText(
            f"Selected: {count} beats in {lo:.0f}-{hi:.0f} ms range | center {rr_center:.0f} ms"
        )
        if target > 0:
            self.seek_requested.emit(target)

    def set_replay_frame(self, data):
        if data is None or data.shape[0] < 1:
            return
        N = data.shape[1]
        x = np.linspace(0, N / 500.0, N) if N > 0 else []
        if N > 0:
            # lead II (the rows are in LEAD_NAMES order: I, II, ...), as on
            # the LORENZ tab's bottom strip (until 2026-12-04 this strip
            # showed row 0, lead I, without saying so)
            ch_idx = 1 if data.shape[0] > 1 else 0
            self._strip.set_data(x, data[ch_idx].copy())

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self._hist_canvas._selected_index = -1
            self._hist_canvas.update()
            self._on_bar_clicked({})  # Pass empty dict instead of None
        super().mousePressEvent(event)

    # ------------------------------------------------------------------
    # The R-R histogram above the tab's own chart, as clinical Holter
    # systems draw it: every R-R interval of the recording -- the PVC / PAC
    # detector's beats, the ones Lorenz and the report use (the live 5 s
    # chunks only while it has none) -- on the fixed axis _RR_HIST_SPEC, log
    # count axis by default. Click a bar: its beats in time order,
    # "Current: No.k/N", the strip and Replay on beat k; Prev / Next (or
    # Left / Right) go through them. Dual mark: two clicks select every bin
    # between them. Independent of the chart below and its buttons.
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
        head.addStretch(1)
        self._rr_head = QLabel("Histogram Type: R-R Interval")
        self._rr_head.setStyleSheet(f"color:{UI_TEXT};font-size:12px;background:transparent;border:none;")
        head.addWidget(self._rr_head)
        head.addStretch(1)
        check_style = (f"QCheckBox{{color:{UI_TEXT};font-size:11px;background:transparent;border:none;spacing:5px;}}"
                       f"QCheckBox::indicator{{width:13px;height:13px;border:1px solid {UI_BORDER};border-radius:3px;background:{UI_PANEL_ALT};}}"
                       f"QCheckBox::indicator:checked{{background:{UI_ACCENT};border-color:{UI_ACCENT};}}")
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
        chart_lay.addLayout(nav)
        layout.addWidget(chart, 0)

    def _rr_refresh(self):
        self._rr_load_beats()
        self._rr_draw()

    def _rr_load_beats(self):
        """The detector's beats of the open recording, read once per saved
        file (ectopic_beats_detector.get_cached_ectopic_beats); None when
        not analysed or live."""
        sd = self._session_dir
        cache = os.path.join(sd, "ectopic_beats_cache.json") if sd else ""
        try:
            key = (sd, os.path.getmtime(cache)) if cache and os.path.exists(cache) else (sd, None)
        except OSError:
            key = (sd, None)
        if key == self._rr_beats_key:
            return
        self._rr_beats_key = key
        self._rr_beats = None
        if key[1] is None:
            return
        try:
            from ..ectopic_beats_detector import get_cached_ectopic_beats
            beats = get_cached_ectopic_beats(os.path.join(sd, "recording.ecgh"))
            if beats:
                self._rr_beats = sorted(beats, key=lambda b: float(b.get('timestamp', 0.0) or 0.0))
        except Exception as e:
            print(f"[Histogram] Could not read the beats: {e}")

    def _rr_build_intervals(self):
        """{'t' (its ending beat, s), 'rr' ms, 'label'} of every interval:
        consecutive detector beats, neither of them Q; else the live
        chunks' RR (_build_points)."""
        out = []
        if self._rr_beats:
            for a, b in zip(self._rr_beats[:-1], self._rr_beats[1:]):
                la, lb = str(a.get('label', 'N')), str(b.get('label', 'N'))
                rr = (float(b['timestamp']) - float(a['timestamp'])) * 1000.0
                if la == 'Q' or lb == 'Q' or rr <= 0:
                    continue
                out.append({'t': float(b['timestamp']), 'rr': rr, 'label': lb})
            return out
        for pnt in self._build_points():
            out.append({'t': float(pnt['t']), 'rr': float(pnt['rr']), 'label': ''})
        return out

    def _rr_draw(self):
        lo, hi, step, _unit, _tick = _RR_HIST_SPEC
        n_bins = len(_hist_bin_edges(lo, hi, step)) + 1
        self._rr_intervals = self._rr_build_intervals()
        counts = [0] * n_bins
        self._rr_bin_of = []
        for iv in self._rr_intervals:
            v = iv['rr']
            # bins (a, b]: <= lo -> 0, (lo, lo+step] -> 1, ..., > hi -> last
            if v <= lo:
                k = 0
            elif v > hi:
                k = n_bins - 1
            else:
                k = min(n_bins - 2, int(math.ceil((v - lo) / step - 1e-9)))
            self._rr_bin_of.append(k)
            counts[k] += 1
        self._rr_canvas.set_data(counts, _RR_HIST_SPEC, self._rr_log.isChecked())
        if self._rr_sel is not None:
            self._rr_apply_selection(keep_current=True)
        else:
            self._rr_update_head()

    def _rr_on_dual_toggled(self, _checked):
        self._rr_mark = None
        self._rr_canvas.set_selection(self._rr_sel, None)

    def _rr_on_bin_clicked(self, idx: int):
        if idx < 0:
            self._rr_sel, self._rr_mark, self._rr_order, self._rr_cur = None, None, [], 0
            self._rr_canvas.set_selection(None)
            self._rr_update_head()
            return
        if self._rr_dual.isChecked():
            if self._rr_mark is None:
                # first mark: the old selection goes, wait for the second
                self._rr_mark = idx
                self._rr_sel, self._rr_order, self._rr_cur = None, [], 0
                self._rr_canvas.set_selection(None, self._rr_mark)
                self._rr_update_head(waiting=True)
                return
            self._rr_sel = (min(self._rr_mark, idx), max(self._rr_mark, idx))
            self._rr_mark = None
        else:
            self._rr_sel = (idx, idx)
        self._rr_apply_selection()

    def _rr_apply_selection(self, keep_current: bool = False):
        if self._rr_sel is None:
            return
        a, b = self._rr_sel
        cur_t = None
        if keep_current and self._rr_order and self._rr_cur < len(self._rr_order) \
                and self._rr_order[self._rr_cur] < len(self._rr_intervals):
            cur_t = self._rr_intervals[self._rr_order[self._rr_cur]]['t']
        # the beats of the selection in time order: No.1 = the first one
        self._rr_order = sorted((i for i, k in enumerate(self._rr_bin_of) if a <= k <= b),
                                key=lambda i: self._rr_intervals[i]['t'])
        self._rr_cur = 0
        if cur_t is not None:
            for j, i in enumerate(self._rr_order):
                if abs(self._rr_intervals[i]['t'] - cur_t) < 1e-6:
                    self._rr_cur = j
                    break
        self._rr_canvas.set_selection(self._rr_sel, self._rr_mark)
        self._rr_show_current(seek=not keep_current)

    def _rr_step_beat(self, d: int):
        if not self._rr_order:
            return
        self._rr_cur = max(0, min(len(self._rr_order) - 1, self._rr_cur + d))
        self._rr_show_current(seek=True)

    def _rr_show_current(self, seek: bool = True):
        self._rr_update_head()
        if not self._rr_order:
            return
        iv = self._rr_intervals[self._rr_order[self._rr_cur]]
        if seek and iv['t'] > 0:
            self.seek_requested.emit(iv['t'])     # Replay and the strip, centred on it

    def _rr_update_head(self, waiting: bool = False):
        parts = ["Histogram Type: R-R Interval"]
        if self._rr_sel is not None:
            parts.append(f"Range: {self._rr_canvas.bin_label(self._rr_sel[0], self._rr_sel[1])}")
            parts.append(f"Current: No.{self._rr_cur + 1 if self._rr_order else 0}/{len(self._rr_order)}")
        elif waiting:
            parts.append(f"Range: {self._rr_canvas.bin_label(self._rr_mark)} ~ (click the second mark)")
        self._rr_head.setText("     ".join(parts))
        if self._rr_sel is None:
            self._rr_info.setText("Click a bar to see its beats" if not waiting else "Dual mark: click the second bar")
        elif not self._rr_order:
            self._rr_info.setText("No beats in this range")
        else:
            iv = self._rr_intervals[self._rr_order[self._rr_cur]]
            when = _format_system_time(self._session_dir, iv['t']) if self._session_dir else _sec_to_hms(iv['t'])
            cls = f"  {iv['label']}" if iv.get('label') else ""
            self._rr_info.setText(f"No.{self._rr_cur + 1}/{len(self._rr_order)}  |  {when}{cls}  |  RR {iv['rr']:.0f} ms")
