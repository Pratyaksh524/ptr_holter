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
    _normalize_beat_class, _normalize_patient_info, _recording_start_time, _resolve_recordings_dir, _sec_to_hms,
    _style_active_btn, _style_btn, _table_style, _template_filter_key,
    _card_style, _card_title_style, _overview_table_style,
)

from .holter_widgets import ECGStripCanvas, HistogramCanvas, LorenzCanvas, MagnifierOverlay, STCanvas, STTMarkerCanvas, HolterRRTrendCanvas, HRTrendCanvas
from .holter_lorenz import FreehandLorenzCanvas, RRTrendCanvas

# 4. HOLTER OVERVIEW PANEL
from ..ischemia_detection import (ST_DEPRESSION, ST_ELEVATION, T_INVERSION, TALL_T, format_st_summary,
                                  format_t_wave_summary)
from ..axis_detection import format_axis_events, format_axis_summary

# rows whose value is several lines, sized to their wrapped text
_MULTILINE_ROWS = ('T wave', 'ST Elevation', 'ST Depression', 'QRS Axis', 'Axis Deviation')
# the 12-lead header's text when no row / trend click is being shown
_HEAD_HINT = "Current replay frame  \u00b7  rhythm strip: Lead II"
# a stretch (episode, run) clicked: this much of its start in the middle of
# the 12 leads -- the whole of it when shorter (_span_middle)
_SPAN_VIEW_SEC = 5.0

class HolterOverviewPanel(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setStyleSheet(f"background:{UI_BG};")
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
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(8)

        title = QLabel("Overview")
        title.setStyleSheet(
            f"color:{UI_TEXT};font-size:14px;font-weight:700;background:{UI_PANEL_ALT};"
            f"padding:8px;border-radius:6px;border:1px solid {UI_BORDER};"
        )
        layout.addWidget(title)

        self._table = QTableWidget(0, 2)
        self._table.setHorizontalHeaderLabels(["Name", "Value"])
        self._table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self._table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        self._table.setStyleSheet(_table_style())
        self._table.setAlternatingRowColors(True)
        self._table.verticalHeader().setVisible(False)
        self._table.setEditTriggers(QTableWidget.NoEditTriggers)
        layout.addWidget(self._table, 1)

    def update_summary(self, s: dict):
        rows = [
            ("Total Beats",          f"{s.get('total_beats', 0):,}"),
            ("AVG Heart Rate",       f"{s.get('avg_hr', 0):.0f} bpm"),
            ("Max HR",               f"{s.get('max_hr', 0):.0f} bpm"),
            ("Min HR",               f"{s.get('min_hr', 0):.0f} bpm"),
            ("Sinus Max HR",         f"{s.get('max_hr', 0):.0f} bpm"),
            ("Sinus Min HR",         f"{s.get('min_hr', 0):.0f} bpm"),
            ("Longest RR Interval",  f"{s.get('longest_rr_ms', 0)/1000:.2f}s"),
            ("RRI (>=2.0s)",          str(pauses)),
            ("Tachycardia Beats",    str(s.get('tachy_beats', 0))),
            ("Bradycardia Beats",    str(s.get('brady_beats', 0))),
            ("Ventricular Beats",    str(s.get('ve_beats', 0))),
            ("Supraventricular Beats", str(s.get('sve_beats', 0))),
            ("Template Clusters",    str(s.get('template_count', 0))),
            ("X Total",              str(s.get('pauses', 0))),
            ("SDNN (HRV)",           f"{s.get('sdnn', 0):.1f} ms"),
            ("rMSSD (HRV)",          f"{s.get('rmssd', 0):.1f} ms"),
            ("pNN50 (HRV)",          f"{s.get('pnn50', 0):.2f}%"),
            ("ST Elevation",         "-"),
            ("ST Depression",        "-"),
            ("Signal Quality",       f"{s.get('avg_quality', 1.0)*100:.1f}%"),
            ("Chunks Analyzed",      str(s.get('chunks_analyzed', 0))),
        ]
        self._table.setRowCount(len(rows))
        for i, (name, value) in enumerate(rows):
            ni = QTableWidgetItem(name)
            ni.setForeground(QColor(UI_MUTED))
            ni.setBackground(QColor(UI_PANEL if i % 2 == 0 else UI_PANEL_ALT))
            vi = QTableWidgetItem(value)
            vi.setForeground(QColor(UI_TEXT))
            vi.setBackground(QColor(UI_PANEL if i % 2 == 0 else UI_PANEL_ALT))
            vi.setFont(QFont("Arial", 12, QFont.Bold))
            self._table.setItem(i, 0, ni)
            self._table.setItem(i, 1, vi)
        self._table.resizeRowsToContents()


# 4b. HOLTER EXPERT REVIEW PANEL
class HolterExpertReviewPanel(QWidget):
    """HolterExpert-inspired review layout: trend + Lorenz + strips + overview."""
    seek_requested = pyqtSignal(float)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._metrics = []
        self._summary = {}
        self._template_rows = []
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

        trend_card = QFrame()
        trend_card.setObjectName("ovTrendCard")
        trend_card.setStyleSheet(_card_style("QFrame#ovTrendCard"))
        trend_l = QVBoxLayout(trend_card)
        trend_l.setContentsMargins(6, 6, 6, 6)
        # the full recording's R-R in 1 min chunks on a 48 h axis (holter_lorenz.RRTrendCanvas);
        # a click takes the replay to that time (_on_trend_time_clicked), the
        # line on it is where the 12 leads are (set_replay_frame)
        self._rr_trend_full = RRTrendCanvas(title="RR Interval Trend (Full Recording)")
        self._rr_trend_full.time_clicked.connect(self._on_trend_time_clicked)
        self._rr_trend_full.setCursor(Qt.PointingHandCursor)
        self._rr_trend_full.setToolTip("Click: show that time in the 12 leads")
        trend_l.addWidget(self._rr_trend_full)
        layout.addWidget(trend_card)

        body = QSplitter(Qt.Horizontal)
        body.setChildrenCollapsible(False)
        body.setHandleWidth(6)
        body.setStyleSheet(f"QSplitter{{background:{UI_BG};}} QSplitter::handle{{background:{UI_BG};}}")

        left = QFrame()
        left.setObjectName("ovLeftCard")
        left.setStyleSheet(_card_style("QFrame#ovLeftCard"))
        left_l = QVBoxLayout(left)
        left_l.setContentsMargins(8, 8, 8, 8)
        left_l.setSpacing(8)
        lorenz_ttl = QLabel("RR Scatter (Lorenz)")
        lorenz_ttl.setStyleSheet(_card_title_style())
        left_l.addWidget(lorenz_ttl)
        self._lorenz = FreehandLorenzCanvas()     # free-hand lasso selection (holter_lorenz)
        self._lorenz.setMinimumHeight(280)
        left_l.addWidget(self._lorenz, 2)
        tmpl_ttl = QLabel("Templates")
        tmpl_ttl.setStyleSheet(_card_title_style())
        left_l.addWidget(tmpl_ttl)
        # the TEMPLATE tab's cards, one row each (set_template_rows)
        self._template_table = QTableWidget(0, 3)
        self._template_table.setHorizontalHeaderLabels(["Template", "Class", "Beats"])
        self._template_table.horizontalHeader().setDefaultAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        self._template_table.verticalHeader().setVisible(False)
        self._template_table.verticalHeader().setDefaultSectionSize(28)
        self._template_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self._template_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self._template_table.setAlternatingRowColors(True)
        self._template_table.setShowGrid(False)
        self._template_table.setStyleSheet(_table_style())
        self._template_table.cellClicked.connect(self._on_template_clicked)
        # each column at least its header / widest cell ("Unidentified" was
        # cut on a 1024 px screen with equal shares), sideways scroll when narrow
        from .holter_hrv import _FitColumns
        self._template_fit = _FitColumns(self._template_table)
        left_l.addWidget(self._template_table, 1)
        body.addWidget(left)

        #  "  "  Center: scrollable 12-lead ECG grid  "  "
        center = QFrame()
        center.setObjectName("ovCenterCard")
        center.setStyleSheet(_card_style("QFrame#ovCenterCard"))
        center_l = QVBoxLayout(center)
        center_l.setContentsMargins(10, 8, 10, 10)
        center_l.setSpacing(8)

        # 12-lead header: title on the accent bar, what the strips show on the right.
        head = QHBoxLayout()
        head.setSpacing(10)
        hdr = QLabel("Overview")
        hdr.setStyleSheet(_card_title_style())
        # what a row / trend click is showing, else _HEAD_HINT (_go_to)
        head_hint = self._head_hint = QLabel(_HEAD_HINT)
        head_hint.setStyleSheet(f"color:{UI_MUTED};font-size:11px;background:transparent;border:none;")
        head_hint.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        # May shrink (cut at the left edge) instead of widening the card.
        head_hint.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        head_hint.setMinimumWidth(0)
        head.addWidget(hdr)
        head.addWidget(head_hint, 1)
        center_l.addLayout(head)

        # The 12 leads, one row each, sharing the card's height; below their
        # minimum height the list scrolls instead of squeezing.
        leads_scroll = QScrollArea()
        leads_scroll.setWidgetResizable(True)
        leads_scroll.setFrameShape(QFrame.NoFrame)
        leads_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        leads_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        leads_scroll.setStyleSheet(
            f"QScrollArea{{background:transparent;border:none;}}"
            f"QScrollArea > QWidget > QWidget{{background:transparent;}}"
            f"QScrollBar:vertical{{background:{UI_PANEL};width:10px;margin:0;border:none;}}"
            f"QScrollBar::handle:vertical{{background:{UI_BORDER};min-height:24px;border-radius:5px;margin:2px;}}"
            f"QScrollBar::handle:vertical:hover{{background:#3A5378;}}"
            f"QScrollBar::add-line,QScrollBar::sub-line{{width:0;height:0;}}")
        leads_container = QWidget()
        leads_container.setStyleSheet("background:transparent;")
        leads_vbox = QVBoxLayout(leads_container)
        leads_vbox.setContentsMargins(0, 0, 4, 0)
        leads_vbox.setSpacing(4)

        def _lead_row(name, strip, object_name):
            """One framed row: lead tag in a fixed gutter, strip filling the rest."""
            row = QFrame()
            row.setObjectName(object_name)
            row.setStyleSheet(f"QFrame#{object_name}{{background:{COL_BLACK};border:1px solid {UI_BORDER};"
                              f"border-radius:6px;}}")
            row_l = QHBoxLayout(row)
            row_l.setContentsMargins(4, 2, 4, 2)
            row_l.setSpacing(6)
            tag = QLabel(name)
            tag.setFixedWidth(40)
            tag.setAlignment(Qt.AlignCenter)
            tag.setStyleSheet(f"color:{COL_GREEN};font-weight:800;font-size:11px;"
                              f"background:rgba(11,18,32,200);border:1px solid {COL_GREEN_DRK};"
                              f"border-radius:4px;padding:1px 0px;")
            row_l.addWidget(tag, 0, Qt.AlignVCenter)
            strip.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
            row_l.addWidget(strip, 1)
            return row

        self._lead_names_12 = ["I","II","III","aVR","aVL","aVF","V1","V2","V3","V4","V5","V6"]
        self._expert_lead_strips = {}  # lead_name -> ECGStripCanvas
        for lead in self._lead_names_12:
            # Expert/Overview mode: disable ALL coloring (disable_all_coloring=True) - no arrhythmia colors, just green
            strip = ECGStripCanvas(height=60, color="#00FF00", pen_width=0.9, lead_name=lead, show_vertical_lines=False, show_annotations=False, disable_all_coloring=True)
            strip.set_gain(1.0)
            strip.setMinimumHeight(36)
            strip.setMaximumHeight(16777215)
            self._expert_lead_strips[lead] = strip
            leads_vbox.addWidget(_lead_row(lead, strip, "ovLeadRow"), 1)

        leads_scroll.setWidget(leads_container)
        center_l.addWidget(leads_scroll, 1)

        # Rhythm strip at bottom (Lead II) - also disable vertical lines and ALL coloring
        rhythm_ttl = QLabel("Rhythm Strip")
        rhythm_ttl.setStyleSheet(_card_title_style())
        center_l.addWidget(rhythm_ttl)
        self._mini = ECGStripCanvas(height=40, color="#00AA00", pen_width=0.9, show_vertical_lines=False, show_annotations=False, disable_all_coloring=True)
        self._mini.setMinimumHeight(44)
        self._mini.setMaximumHeight(64)
        center_l.addWidget(_lead_row("II", self._mini, "ovRhythmRow"))

        body.addWidget(center)

        right = QFrame()
        right.setObjectName("ovRightCard")
        right.setStyleSheet(_card_style("QFrame#ovRightCard"))
        right_l = QVBoxLayout(right)
        right_l.setContentsMargins(8, 8, 8, 8)
        right_l.setSpacing(8)
        ttl = QLabel("Overview")
        ttl.setStyleSheet(_card_title_style())
        right_l.addWidget(ttl)

        # Overview Table matching reference workstation layout
        self._overview = QTableWidget(0, 2)
        self._overview.setHorizontalHeaderLabels(["Name", "Value"])
        # No horizontal scrolling: the Name column takes what it needs, Value
        # takes the rest and its text (ST episodes) goes down, line by line.
        self._overview.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        self._overview.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        self._overview.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self._overview.setWordWrap(True)
        # refit one event later: the new column width is only in place after the resize is done
        self._overview.horizontalHeader().sectionResized.connect(lambda *_: QTimer.singleShot(0, self._fit_st_rows))
        self._overview.verticalHeader().setVisible(False)
        self._overview.setEditTriggers(QTableWidget.NoEditTriggers)
        self._overview.setSelectionMode(QAbstractItemView.NoSelection)
        self._overview.setFocusPolicy(Qt.NoFocus)
        # rows with a moment: a click shows it in the 12 leads (_on_overview_clicked,
        # _build_targets); the hand cursor over them
        self._overview.cellClicked.connect(self._on_overview_clicked)
        self._overview.setMouseTracking(True)
        self._overview.cellEntered.connect(self._on_overview_hover)
        self._targets, self._target_pos, self._row_names = {}, {}, []
        self._jump_center = None        # the frame's middle after the last click (set_replay_frame)
        self._frame_center = None       # the middle of the frame shown now, s
        self._overview.setShowGrid(False)
        self._overview.horizontalHeader().setDefaultAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        self._overview.horizontalHeader().setFixedHeight(28)
        self._overview.setStyleSheet(_overview_table_style())

        right_l.addWidget(self._overview, 1)
        body.addWidget(right)
        body.setSizes([360, 760, 310])
        layout.addWidget(body, 1)

    def update_from_metrics(self, metrics_list: list, summary: dict, session_dir: Optional[str] = None):
        """The tab from the live chunks' metrics and the summary; the RR
        trend from the recording's saved beats (`session_dir`, kept from the
        last call) -- the live chunks' R-Rs only while none are saved. The
        Templates table is not filled here: it shows the TEMPLATE tab's
        cards (set_template_rows)."""
        self._metrics = list(metrics_list or [])
        self._summary = dict(summary or {})
        if session_dir is not None:
            self._session_dir = session_dir
        rr_points = []
        for m in self._metrics:
            t0 = float(m.get("t", 0.0) or 0.0)
            rr_list = list(m.get("rr_intervals_list", []) or [])
            dur = float(m.get("duration", 0.0) or 0.0)
            n = max(1, len(rr_list))
            step = (dur / n) if dur > 0 else 0.2
            for i, rr in enumerate(rr_list):
                rr_points.append((t0 + i * step, float(rr)))



        # the trend: every R-R between two read beats of the complete
        # recording (lorenz_beats.saved_beat_classes, the beats of the report
        # and Lorenz); before 2026-12-09 the live chunks' R-Rs, spread evenly
        # over each chunk, and no start time ("start_time_epoch" is not set)
        sd = getattr(self, '_session_dir', None)
        start_epoch = (_recording_start_time(sd) if sd else None) or summary.get("start_time_epoch", None)
        got = None
        if sd:
            from ..lorenz_beats import saved_beat_classes
            got = saved_beat_classes(sd)
        if got is not None:
            self._rr_trend_full.set_beats(got[0], got[1], start_epoch)

            # Use the same saved beat/class source as Replay for the Lorenz
            # scatter.  Previously Overview supplied only RR x/y values, so
            # LorenzCanvas correctly fell back to treating every point as N
            # (green).  Passing the classes keeps the Overview colors in sync
            # with Replay without changing the underlying beat classification.
            try:
                from ..lorenz_beats import lorenz_points, plot_data
                beat_points = lorenz_points(sd)
                if beat_points is not None:
                    xs, ys, classes, pts, rng, empty_text = plot_data(beat_points, "all")
                    self._lorenz.set_data(
                        xs, ys, x_range=rng, y_range=rng,
                        beat_classes=classes, rr_points=pts,
                        empty_text=empty_text,
                    )
                else:
                    self._lorenz.set_data([], [], empty_text="No RR data")
            except Exception:
                # Keep Overview usable if a legacy/incomplete session has no
                # Lorenz beat cache; the trend above still uses saved beats.
                x = [p[1] for p in rr_points[:-1]] if len(rr_points) > 1 else []
                y = [p[1] for p in rr_points[1:]] if len(rr_points) > 1 else []
                self._lorenz.set_data(x, y)
        else:
            self._rr_trend_full.set_points(rr_points, start_epoch)

            # Live/legacy fallback: no saved beat classes are available yet,
            # so preserve the existing RR-only scatter behavior.
            x = [p[1] for p in rr_points[:-1]] if len(rr_points) > 1 else []
            y = [p[1] for p in rr_points[1:]] if len(rr_points) > 1 else []
            self._lorenz.set_data(x, y)

        # Compute tachy/brady durations from summary
        _dur_sec = float(summary.get('duration_sec', 0) or 0)
        _total_beats = int(summary.get('total_beats', 0) or 1)
        # Use pre-computed sec values if available (set by _build_summary_from_metrics)
        if 'tachy_sec' in summary:
            _tachy_sec = float(summary['tachy_sec'] or 0)
            _brady_sec = float(summary['brady_sec'] or 0)
            _tachy_pct = float(summary.get('tachy_pct', 0) or 0)
            _brady_pct = float(summary.get('brady_pct', 0) or 0)
        else:
            _tachy_beats = int(summary.get('tachy_beats', 0) or 0)
            _brady_beats = int(summary.get('brady_beats', 0) or 0)
            _avg_rr_sec = (_dur_sec / _total_beats) if _total_beats > 0 and _dur_sec > 0 else 0.0
            _tachy_sec = _tachy_beats * _avg_rr_sec
            _brady_sec = _brady_beats * _avg_rr_sec
            _tachy_pct = (_tachy_beats / _total_beats * 100) if _total_beats > 0 else 0.0
            _brady_pct = (_brady_beats / _total_beats * 100) if _total_beats > 0 else 0.0
        def _fmt_dur(sec):
            s = int(sec); h = s // 3600; m = (s % 3600) // 60; ss = s % 60
            return f"{h:02d}:{m:02d}:{ss:02d}"
        _tachy_str = f"{_fmt_dur(_tachy_sec)} {_tachy_pct:.2f}%"
        _brady_str = f"{_fmt_dur(_brady_sec)} {_brady_pct:.2f}%"

        # Sinus HR from summary (falls back to max_hr/min_hr)
        _sinus_max = summary.get('sinus_max_hr', summary.get('max_hr', 0))
        _sinus_min = summary.get('sinus_min_hr', summary.get('min_hr', 0))
        _sinus_max_t = summary.get('sinus_max_hr_time', '')
        _sinus_min_t = summary.get('sinus_min_hr_time', '')
        _max_hr_t = summary.get('max_hr_time', '')
        _min_hr_t = summary.get('min_hr_time', '')

        # AF duration from arrhythmia_counts
        _af_count = int((summary.get('arrhythmia_counts') or {}).get('AF', 0))
        _af_chunk_dur = 4.0  # each metric chunk ~4s
        _af_sec = _af_count * _af_chunk_dur
        _af_pct = (_af_sec / _dur_sec * 100) if _dur_sec > 0 else 0.0
        _af_str = f"{_fmt_dur(_af_sec)} {_af_pct:.2f}%" if _af_count > 0 else "-"

        def _hr_with_time(hr, t):
            hr_str = f"{int(round(float(hr or 0)))}bpm"
            return f"{hr_str} {t}" if t else hr_str

        # The report's own numbers (report_generator.recording_stats, from the saved
        # analyses) where the recording has been analysed: total beats,
        # Avg / Max / Min and Sinus HR, VE / SVE, AF / Flutter, paced, Longest
        # RR -- so this table says what the report says. The live 5 s chunks'
        # values above only until then.
        _total_str = f"{summary.get('total_beats', 0)}"
        _avg_str = f"{summary.get('avg_hr', 0):.0f} bpm"
        _max_str = _hr_with_time(summary.get('max_hr', 0), _max_hr_t)
        _min_str = _hr_with_time(summary.get('min_hr', 0), _min_hr_t)
        _sinus_max_str = _hr_with_time(_sinus_max, _sinus_max_t)
        _sinus_min_str = _hr_with_time(_sinus_min, _sinus_min_t)
        _ve_str, _sve_str = f"{summary.get('ve_beats', 0)}", f"{summary.get('sve_beats', 0)}"
        _paced_str, _pacing_avg, _pacing_max, _pacing_min = "0", "-", "-", "-"
        _longest_str = f"{summary.get('longest_rr_ms', 0)/1000:.2f}s"
        _x_str = f"{summary.get('pauses', 0)}"
        _pause_str = f"{summary.get('pauses', 0)}"
        _af_hr_str = "-"
        _stats = summary.get('report_stats')
        if _stats:
            from ..report_generator import stats_clock as _clock
            _hr = _stats.get('hr')
            _total_str = f"{_stats['total_beats']}"
            _avg_str = f"{_hr['avg']:.0f} bpm" if _hr else "-"
            _max_str = _hr_with_time(_hr['max'], _clock(_stats, _hr['max_t'])) if _hr else "-"
            _min_str = _hr_with_time(_hr['min'], _clock(_stats, _hr['min_t'])) if _hr else "-"
            _smax, _smin = _stats.get('sinus_max'), _stats.get('sinus_min')
            _sinus_max_str = _hr_with_time(_smax[0], _clock(_stats, _smax[1])) if _smax else "-"
            _sinus_min_str = _hr_with_time(_smin[0], _clock(_stats, _smin[1])) if _smin else "-"
            _ve_str, _sve_str = f"{_stats['ve_total']}", f"{_stats['sve_total']}"
            _af = _stats.get('af') or {}
            _af_str = (f"{_fmt_dur(_af['total_sec'])} {_af['pct']:.2f}%" if _af.get('episodes') else "-")
            _pc = _stats.get('paced') or {}
            if _pc.get('total'):
                _paced_str = f"{_pc['total']} (A {_pc['by_kind']['A']} / V {_pc['by_kind']['V']} / AV {_pc['by_kind']['AV']})"
                if _pc.get('avg') is not None:
                    _pacing_avg = f"{_pc['avg']:.0f} bpm"
                    _pacing_max = f"{_pc['max']:.0f} bpm"
                    _pacing_min = f"{_pc['min']:.0f} bpm"
            if _stats.get('longest_rr_ms'):
                _longest_str = f"{_stats['longest_rr_ms']/1000:.2f}s {_clock(_stats, _stats['longest_rr_t'])}".strip()
            # Tachy / Brady: the HR beat pairs (the detector's), runs of >= 5 beats
            _tachy_str = f"{_fmt_dur(_stats['tachy']['sec'])} {_stats['tachy']['pct']:.2f}%"
            _brady_str = f"{_fmt_dur(_stats['brady']['sec'])} {_stats['brady']['pct']:.2f}%"
            # X: artifact beats (the Lorenz X class); was the pause count
            _x_str = "-" if _stats.get('x_total') is None else f"{_stats['x_total']}"
            # pauses >= 2.0 s from the detector's beats, with the longest
            _pz = _stats.get('pauses') or []
            _pause_str = (f"{len(_pz)} (longest {max(p[1] for p in _pz):.2f}s "
                          f"{_clock(_stats, max(_pz, key=lambda p: p[1])[0])})" if _pz else "0")
            if _af.get('avg_hr') is not None:
                _af_hr_str = f"{_af['avg_hr']:.0f} bpm"

        rows = [
            ("Total", _total_str),
            ("X Total", _x_str),
            ("AVG HR", _avg_str),
            ("Max HR", _max_str),
            ("Min HR", _min_str),
            ("Sinus Max HR", _sinus_max_str),
            ("Sinus Min HR", _sinus_min_str),
            ("During of Tachy.", _tachy_str),
            ("During of Brady.", _brady_str),
            ("V Total", _ve_str),
            # R-on-T PVCs (ectopic_beats_detector.mark_r_on_t): count, first one's system time
            ("R-on-T PVC", summary.get('r_on_t') or "-"),
            ("S Total", _sve_str),
            ("AVG HR of Af/AF", _af_hr_str),
            ("Duration of Af/AF", _af_str),
            ("Paced Beats", _paced_str),
            ("Pacing AVG HR", _pacing_avg),
            ("Pacing Max HR", _pacing_max),
            ("Pacing Min HR", _pacing_min),
            ("Longest RR", _longest_str),
            ("RRI (\u22652.0s)", _pause_str),
            # T wave: T Inversion and Tall T Wave episodes, system time, leads in mm
            ("T wave", format_t_wave_summary(summary.get('t_episodes'), multiline=True,
                                             info=summary.get('st_info'))),
            # ST: event list, Full Disclosure screen mm (average/max per lead)
            ("ST Elevation", format_st_summary(summary.get('st_episodes'), ST_ELEVATION, multiline=True,
                                               info=summary.get('st_info'))),
            ("ST Depression", format_st_summary(summary.get('st_episodes'), ST_DEPRESSION, multiline=True,
                                                info=summary.get('st_info'))),
            # QRS axis: dominant / range / time outside Normal, and the deviation events
            ("QRS Axis", format_axis_summary(summary.get('qrs_axis'), multiline=True)),
            ("Axis Deviation", format_axis_events(summary.get('qrs_axis'), multiline=True)),
        ]
        # The rows in groups, a plain section header over each (same rows,
        # same values, same order as before; no new colours)
        sections = (
            ("BEATS", ("Total", "X Total")),
            ("HEART RATE", ("AVG HR", "Max HR", "Min HR", "Sinus Max HR", "Sinus Min HR",
                            "During of Tachy.", "During of Brady.")),
            ("ECTOPY", ("V Total", "R-on-T PVC", "S Total")),
            ("AF / AFL", ("AVG HR of Af/AF", "Duration of Af/AF")),
            ("PACING", ("Paced Beats", "Pacing AVG HR", "Pacing Max HR", "Pacing Min HR")),
            ("RR / PAUSE", ("Longest RR", "RRI (\u22652.0s)")),
            ("ST / T", ("T wave", "ST Elevation", "ST Depression")),
            ("QRS AXIS", ("QRS Axis", "Axis Deviation")),
        )
        section_before = {names[0]: title for title, names in sections}
        table_rows = []
        for k, v in rows:
            if k in section_before:
                table_rows.append((None, section_before[k]))
            table_rows.append((k, v))
        # where a click on each row goes; a row whose list changed starts again at its first
        targets = self._build_targets(summary, _stats, got, start_epoch)
        self._target_pos = {k: p for k, p in self._target_pos.items()
                            if targets.get(k) == self._targets.get(k)}
        self._targets = targets
        self._row_names = [k for k, _v in table_rows]
        self._overview.clearSpans()
        self._overview.setRowCount(len(table_rows))
        from PyQt5.QtGui import QFont as _QFont
        value_font = _QFont()
        value_font.setBold(True)
        head_font = _QFont()
        head_font.setBold(True)
        head_font.setPointSizeF(7.5)
        head_font.setLetterSpacing(_QFont.AbsoluteSpacing, 1.0)
        stripe = 0
        for i, (k, v) in enumerate(table_rows):
            if k is None:                       # a section header row
                hi = QTableWidgetItem(v)
                hi.setFont(head_font)
                hi.setForeground(QColor(UI_MUTED))
                hi.setBackground(QColor(UI_BG))
                self._overview.setItem(i, 0, hi)
                self._overview.setItem(i, 1, None)
                self._overview.setSpan(i, 0, 1, 2)
                self._overview.setRowHeight(i, 22)
                stripe = 0
                continue
            self._overview.setRowHeight(i, max(26, 18 * (str(v).count("\n") + 1) + 8))
            ki = QTableWidgetItem(k)
            vi = QTableWidgetItem(v)
            n_targets = len(targets.get(k) or ())
            click = ("" if not n_targets else
                     "\n\nClick: show it in the 12 leads" if n_targets == 1 else
                     f"\n\nClick: show the first of {n_targets} in the 12 leads; click again for the next")
            vi.setToolTip(v + click)
            if click:
                ki.setToolTip(click.strip())
            vi.setFont(value_font)
            bg_col = QColor(UI_PANEL) if stripe % 2 == 0 else QColor(UI_PANEL_ALT)
            stripe += 1
            ki.setBackground(bg_col)
            vi.setBackground(bg_col)
            ki.setForeground(QColor(UI_MUTED))
            vi.setForeground(QColor(UI_TEXT))
            self._overview.setItem(i, 0, ki)
            self._overview.setItem(i, 1, vi)
            if k in _MULTILINE_ROWS and "\n" in str(v):
                # limb leads on one line, chest leads below; wrapped to the column
                self._overview.resizeRowToContents(i)
                self._overview.setRowHeight(i, max(self._overview.rowHeight(i), 24))

    def set_template_rows(self, rows: list):
        """The Templates table: the TEMPLATE tab's cards as they are there
        (holter_template.HolterBeatTemplatePanel.templates_changed) -- the
        same template id, class and beat count, in the same order, with the
        doctor's renames / class changes / merges / deletes. Those cards take
        V / S from ectopic_beats_detector, AF / AFL / Unidentified from the
        auto segments and N / Other / the rate cards from the recorded beats
        (holter_template._build_template_rows). Until 2026-12-29 the table
        added up the live 5 s chunks' own templates (template_summary): a
        part of the beats only (2026-12-23_12-22-57: 387 of ~2261) and
        their labels (all N there, with the detector's 85 V / 5 S / 6 P)."""
        self._template_rows = list(rows or [])
        self._template_table.setRowCount(len(self._template_rows))
        for i, row in enumerate(self._template_rows):
            vals = [str(row.get("template_id", "T?")), str(row.get("label", "N")),
                    str(int(row.get("count", 0) or 0))]
            for j, v in enumerate(vals):
                item = QTableWidgetItem(v)
                item.setForeground(QColor(UI_TEXT))
                self._template_table.setItem(i, j, item)
        self._template_fit.fit()

    def _fit_st_rows(self, *_args):
        """Size the ST Elevation / ST Depression rows to their wrapped text.
        Called after the rows are filled and whenever a column is resized
        (the Value column's width is only final once the table is laid out)."""
        table = self._overview
        for r in range(table.rowCount()):
            name_item, value_item = table.item(r, 0), table.item(r, 1)
            if name_item is None or value_item is None:
                continue
            if name_item.text() in _MULTILINE_ROWS and "\n" in value_item.text():
                table.resizeRowToContents(r)
                table.setRowHeight(r, max(table.rowHeight(r), 24))

    def set_replay_frame(self, data, beat_annotations=None, start_sec=None):
        """The 12 leads and the rhythm strip from the replay frame `data`
        starting `start_sec` s into the recording; the RR trend's line at its
        middle. `start_sec` None (the frame shown when a recording opens):
        drawn from 0, the trend line left as it is. A frame elsewhere than
        the one a row / trend click went to puts the header's text back."""
        if data is None or not isinstance(data, np.ndarray) or data.ndim != 2 or data.shape[1] == 0:
            return
        n = data.shape[1]
        x = np.arange(n, dtype=float) / 500.0
        if start_sec is not None:
            self._frame_center = float(start_sec) + n / 500.0 / 2.0
            self._rr_trend_full.set_cursor(self._frame_center)
            if self._jump_center is not None and abs(self._frame_center - self._jump_center) > 0.5:
                self._jump_center = None
                self._head_hint.setText(_HEAD_HINT)
        start_sec = float(start_sec or 0.0)
        # Feed all 12 leads to the new lead-strip dict
        for i, lead in enumerate(self._lead_names_12):
            if i < data.shape[0]:
                strip = self._expert_lead_strips.get(lead)
                if strip:
                    strip.set_data(x, data[i].copy(), beat_annotations=beat_annotations, start_sec=start_sec)
        # Rhythm strip: Lead II (index 1)
        if data.shape[0] > 1:
            self._mini.set_data(x, data[1].copy(), beat_annotations=beat_annotations, start_sec=start_sec)
        elif data.shape[0] > 0:
            self._mini.set_data(x, data[0].copy(), beat_annotations=beat_annotations, start_sec=start_sec)

    # -- the rows and the trend as a way into the ECG (2026-12-29, the user:
    # "RR trend aur table rows clickable kr do", E99 items 4 / 6) -----------------
    @staticmethod
    def _clock(sec, start_epoch):
        """System time HH:MM:SS of `sec` s into the recording; from the
        start when the start time is not known."""
        sec = float(sec)
        try:
            if start_epoch and float(start_epoch) > 1e9:
                return datetime.fromtimestamp(float(start_epoch) + sec).strftime('%H:%M:%S')
        except (TypeError, ValueError, OSError):
            pass
        s = int(max(sec, 0.0))
        return f"{s // 3600:02d}:{(s % 3600) // 60:02d}:{s % 60:02d}"

    @staticmethod
    def _span_middle(a, b):
        """Where a stretch from `a` to `b` s goes: its first _SPAN_VIEW_SEC s
        in the middle of the 12 leads (all of it when shorter)."""
        return float(a) + min(_SPAN_VIEW_SEC, max(0.0, float(b) - float(a)) / 2.0)

    def _build_targets(self, summary, stats, got, start_epoch):
        """{row name: [(time s, what it is)]}: where a click on the row takes
        the replay -- the time goes to the middle of the 12 leads -- read
        from the same data as the row's value:
          - one moment (the row's own time): Max / Min HR and Sinus Max / Min
            HR -- the middle of their HR_AVG_BEATS-beat stretch (the time in
            the row is its first beat); Longest RR -- the middle of the R-R,
            both beats in view;
          - events (the row counts them), one per click in time order, after
            the last the first again: the pauses (RRI >= 2.0 s, the middle of
            each), the AF / AFL episodes (recording_stats), the paced beats
            (lorenz_beats.saved_beat_classes -- the class Paced Beats counts;
            paced beats next to each other are one event), the R-on-T PVCs,
            the T wave / ST Elevation / ST Depression episodes and the axis
            deviation events; a stretch shows its start (_span_middle).
        Rows with no moment have none: Total, AVG HR, AVG HR of Af/AF, the
        pacing rates, QRS Axis; nor have X Total, During of Tachy. / Brady.,
        V Total and S Total (the user, 2026-12-29: "inko non clickable bna
        do"); nor has any row while the recording is not analysed (no report
        numbers), except the ST / T / axis rows."""
        out = {}
        clock = lambda t: self._clock(t, start_epoch)
        span = self._span_middle
        dur = lambda sec: f"{int(sec) // 3600:02d}:{(int(sec) % 3600) // 60:02d}:{int(sec) % 60:02d}"
        if stats:
            from ..report_generator import HR_AVG_BEATS
            half = (HR_AVG_BEATS - 1) / 2.0           # RRs from a stretch's first beat to its middle
            hr = stats.get('hr')
            if hr:
                out['Max HR'] = [(hr['max_t'] + half * 60.0 / hr['max'],
                                  f"Max HR {hr['max']:.0f} bpm \u00b7 {clock(hr['max_t'])}")]
                out['Min HR'] = [(hr['min_t'] + half * 60.0 / hr['min'],
                                  f"Min HR {hr['min']:.0f} bpm \u00b7 {clock(hr['min_t'])}")]
            for name, point in (('Sinus Max HR', stats.get('sinus_max')), ('Sinus Min HR', stats.get('sinus_min'))):
                if point:
                    out[name] = [(point[1] + half * 60.0 / point[0],
                                  f"{name} {point[0]:.0f} bpm \u00b7 {clock(point[1])}")]
            if stats.get('longest_rr_ms'):
                rr = float(stats['longest_rr_ms']) / 1000.0
                out['Longest RR'] = [(float(stats['longest_rr_t']) + rr / 2.0,
                                      f"Longest RR {rr:.2f} s \u00b7 {clock(stats['longest_rr_t'])}")]
            out['RRI (\u22652.0s)'] = [(float(s) + float(rr) / 2.0, f"Pause {float(rr):.2f} s \u00b7 {clock(s)}")
                                        for s, rr in (stats.get('pauses') or [])]
            out['Duration of Af/AF'] = [(span(a, b), f"{lbl or 'AF / AFL'} {dur(b - a)} \u00b7 {clock(a)}")
                                        for a, b, lbl in ((stats.get('af') or {}).get('spans') or [])]
            if got is not None:
                beats, classes = got
                times = [float(b.get('timestamp', 0.0) or 0.0) for b in beats]
                events, run = [], []
                for t, c in zip(times, classes):
                    if c == 'P':
                        run.append(t)
                    elif run:
                        events.append(run)
                        run = []
                if run:
                    events.append(run)
                out['Paced Beats'] = [(r[0], f"Paced beat \u00b7 {clock(r[0])}") if len(r) == 1 else
                                      (span(r[0], r[-1]), f"Paced beat \u00d7 {len(r)} in a row \u00b7 {clock(r[0])}")
                                      for r in events]
                out['R-on-T PVC'] = [(t, f"R-on-T PVC \u00b7 {clock(t)}")
                                     for t, b in zip(times, beats) if b.get('r_on_t')]
        episodes = summary.get('t_episodes') or []
        out['T wave'] = [(span(e['start_sec'], e['end_sec']),
                          f"{e.get('label')} {dur(float(e['end_sec']) - float(e['start_sec']))} \u00b7 {clock(e['start_sec'])}")
                         for e in sorted(episodes, key=lambda e: float(e['start_sec']))
                         if e.get('label') in (T_INVERSION, TALL_T)]
        for name in (ST_ELEVATION, ST_DEPRESSION):
            out[name] = [(span(e['start_sec'], e['end_sec']),
                          f"{name} {dur(float(e['end_sec']) - float(e['start_sec']))} \u00b7 {clock(e['start_sec'])}")
                         for e in sorted(summary.get('st_episodes') or [], key=lambda e: float(e['start_sec']))
                         if e.get('label') == name]
        axis = summary.get('qrs_axis') or {}
        out['Axis Deviation'] = [(span(e['start_sec'], e['end_sec']),
                                  f"{e.get('label', 'Axis deviation')} {dur(float(e['end_sec']) - float(e['start_sec']))} "
                                  f"\u00b7 {clock(e['start_sec'])}")
                                 for e in sorted(axis.get('events') or [], key=lambda e: float(e['start_sec']))]
        return {k: v for k, v in out.items() if v}

    def _go_to(self, t, text):
        """The replay to `t` s (the middle of the 12 leads), the RR trend's
        line there, `text` in the 12-lead header until the frame moves."""
        self._jump_center = None
        self.seek_requested.emit(float(t))
        # the frame the seek just drew (set_replay_frame) -- near the start /
        # end of the recording the replay may put it off `t`
        self._jump_center = self._frame_center if self._frame_center is not None else float(t)
        self._rr_trend_full.set_cursor(self._jump_center)
        self._head_hint.setText(text)

    def _on_overview_clicked(self, row, _col):
        """A row clicked: its moment, or its next event (_build_targets)."""
        name = self._row_names[row] if 0 <= row < len(self._row_names) else None
        targets = self._targets.get(name) if name else None
        if not targets:
            return
        k = (self._target_pos.get(name, -1) + 1) % len(targets)
        self._target_pos[name] = k
        t, text = targets[k]
        self._go_to(t, text if len(targets) == 1 else f"{text}  ({k + 1} / {len(targets)})")

    def _on_overview_hover(self, row, _col):
        """The hand cursor over a row a click does something on."""
        name = self._row_names[row] if 0 <= row < len(self._row_names) else None
        self._overview.viewport().setCursor(Qt.PointingHandCursor if name and self._targets.get(name)
                                            else Qt.ArrowCursor)

    def _on_trend_time_clicked(self, t):
        """The RR trend clicked at `t` s (holter_lorenz.RRTrendCanvas.time_clicked)."""
        start = _recording_start_time(getattr(self, '_session_dir', None)) if getattr(self, '_session_dir', None) else None
        self._go_to(t, f"RR trend \u00b7 {self._clock(t, start)}")

    def _on_template_clicked(self, row, _col):
        """A row clicked: the replay goes to its card's beat (the beat the
        TEMPLATE tab shows on its 12 leads), in the middle of the frame."""
        if 0 <= row < len(self._template_rows):
            self.seek_requested.emit(float(self._template_rows[row].get("first_timestamp", 0.0) or 0.0))

