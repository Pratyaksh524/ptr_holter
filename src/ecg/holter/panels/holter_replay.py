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

from PyQt5.QtCore import QEvent, QPoint, QPointF, QRect, QRegularExpression, QThread, QTimer, Qt, QObject, pyqtSignal
from PyQt5.QtGui import QBrush, QColor, QFont, QPainter, QPainterPath, QPalette, QPen, QPixmap, QRegularExpressionValidator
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
from ..session_store import read_session_metadata
from ..holter_helpers import (
    UI_ACCENT, UI_ACCENT_HOVER, UI_BG, UI_BORDER, UI_CARD, UI_MUTED, UI_PANEL, UI_PANEL_ALT,
    UI_SUCCESS, UI_TEXT, UI_WARNING, _class_matches_filter, _find_latest_completed_session,
    _format_system_time, _get_recording_start_end_times, _metrics_duration_sec,
    _normalize_beat_class, _normalize_patient_info, _recording_start_time, _resolve_recordings_dir, _sec_to_hms,
    _style_active_btn, _style_btn, _style_filter_btn, _table_style, _template_filter_key,
    _card_style, _card_title_style, _overview_table_style,
)

from ..tool_engine import ECGToolEngine
from .holter_widgets import ECGStripCanvas, HistogramCanvas, LorenzCanvas, MagnifierOverlay, STCanvas, STTMarkerCanvas, HolterRRTrendCanvas, HRTrendCanvas
from .holter_lorenz import FreehandLorenzCanvas, RRTrendCanvas

# 6. HOLTER REPLAY PANEL
from ..ischemia_detection import ST_DEPRESSION, ST_ELEVATION, format_st_summary, format_t_wave_summary
from ..axis_detection import format_axis_events, format_axis_summary

# Overview rows whose value is several lines, sized to their wrapped text
# (as OVERVIEW's _MULTILINE_ROWS)
_MULTILINE_ROWS = ('T wave', 'ST Elevation', 'ST Depression', 'QRS Axis', 'Axis Deviation')

# -- REPLAY look: KPI tiles, segmented toggles, class-coloured filters --------
# Colours of the Lorenz classes, as LorenzCanvas draws the dots.
_CLASS_COLORS = {"all": "#2F80ED", "N": "#00D215", "S": "#FF3333", "V": "#FF9900", "VE": "#FF66CC", "AE": "#FF66CC", "JE": "#FF66CC", "E": "#FF66CC", "P": "#00E5FF",
                 "AF": "#FFD700", "X": "#888888", "U": "#C878FF"}
# Accent of each summary tile: heart rate green, VE orange, SVE red, pauses
# amber, HRV blue, the rest neutral.
_KPI_ACCENTS = {"duration": "#8B9BB4", "total_beats": "#8B9BB4", "avg_hr": "#16C172", "max_hr": "#16C172",
                "min_hr": "#16C172", "pauses": "#F59E0B", "ve": "#FF9900", "sve": "#FF3333",
                "sdnn": "#4DA3FF", "rmssd": "#4DA3FF"}


def _seg_style(active: bool) -> str:
    """One button of a segmented toggle (the group frame draws the outline)."""
    if active:
        return ("QPushButton{background:#2F80ED;color:#FFFFFF;border:none;border-radius:6px;"
                "padding:4px 14px;font-size:12px;font-weight:bold;}")
    return ("QPushButton{background:transparent;color:#9AAECB;border:none;border-radius:6px;"
            "padding:4px 14px;font-size:12px;font-weight:bold;}"
            "QPushButton:hover{color:#E6EDF7;background:#1A2C49;}")


def _seg_group(buttons):
    """A rounded frame holding `buttons` side by side as one segmented toggle."""
    frame = QFrame()
    frame.setObjectName("rpSeg")
    frame.setStyleSheet("QFrame#rpSeg{background:#13213A;border:1px solid #243552;border-radius:8px;}")
    lay = QHBoxLayout(frame)
    lay.setContentsMargins(3, 3, 3, 3)
    lay.setSpacing(2)
    for b in buttons:
        b.setCursor(Qt.PointingHandCursor)
        lay.addWidget(b)
    return frame


def _class_filter_style(active: bool, color: str) -> str:
    """A Lorenz class button: tinted with its class colour when on."""
    c = QColor(color)
    if active:
        return (f"QPushButton{{background:rgba({c.red()},{c.green()},{c.blue()},60);color:#FFFFFF;"
                f"border:1px solid {color};border-radius:7px;padding:3px 9px;font-size:11px;font-weight:bold;}}")
    return ("QPushButton{background:#13213A;color:#C9D4E5;border:1px solid #243552;border-radius:7px;"
            "padding:3px 9px;font-size:11px;font-weight:bold;}"
            f"QPushButton:hover{{border:1px solid {color};color:#FFFFFF;}}")


def _dot_icon(color: str):
    from PyQt5.QtGui import QIcon, QPixmap, QPainter as _QP
    pm = QPixmap(10, 10)
    pm.fill(QColor(0, 0, 0, 0))
    painter = _QP(pm)
    painter.setRenderHint(_QP.Antialiasing)
    painter.setPen(Qt.NoPen)
    painter.setBrush(QColor(color))
    painter.drawEllipse(1, 1, 8, 8)
    painter.end()
    return QIcon(pm)


class HolterReplayPanel(QWidget):
    playback_state_changed = pyqtSignal(bool)
    seek_requested = pyqtSignal(float)
    lead_changed   = pyqtSignal(int)
    section_requested = pyqtSignal(str)
    frame_received = pyqtSignal(object)

    def __init__(self, parent=None, duration_sec: float = 86400):
        super().__init__(parent)
        self.duration_sec = max(1, duration_sec)
        self._strip_length_sec = 10.0
        self.setObjectName("replayPanel")
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.setStyleSheet(f"QWidget#replayPanel{{background:{UI_BG};}}")
        self._replay_engine = None
        self._tool_engine = ECGToolEngine()
        self._current_replay_frame = None
        self._selected_lead_idx = 1
        self._slider_units_per_sec = 100
        self._last_slider_seek_raw = None
        self._class_filter = "all"
        self._last_metrics_list = []
        self._build_ui()
        self._magnifier_overlay = MagnifierOverlay(self)
        self._magnifier_overlay.setGeometry(self.rect())
        self._magnifier_overlay.hide()
        self._install_magnifier_dismiss_filters()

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

        self._ribbon_buttons = {}

        self._rr_mode = "RR"
        self._time_scope = "whole"

        #  "  "  48-hour session summary bar (replaces the two RR trend canvases)  "  " 
        summary_frame = QFrame()
        summary_frame.setObjectName("rpSummaryCard")
        summary_frame.setStyleSheet(_card_style("QFrame#rpSummaryCard"))
        summary_frame.setMinimumHeight(76)
        summary_layout = QHBoxLayout(summary_frame)
        summary_layout.setContentsMargins(10, 8, 10, 8)
        summary_layout.setSpacing(8)
        self._summary_labels = {}
        # one tile per figure, its accent by kind (_KPI_ACCENTS)
        for key, title in [("duration","Duration"),("total_beats","Total Beats"),("avg_hr","Avg HR"),("max_hr","Max HR"),("min_hr","Min HR"),("pauses","Pauses"),("ve","VE Beats"),("sve","SVE Beats"),("sdnn","SDNN"),("rmssd","rMSSD")]:
            tile = QFrame()
            tile.setObjectName("rpKpi")
            tile.setStyleSheet(f"QFrame#rpKpi{{background:{UI_PANEL_ALT};border:1px solid {UI_BORDER};"
                               f"border-left:3px solid {_KPI_ACCENTS.get(key, UI_MUTED)};border-radius:8px;}}")
            col = QVBoxLayout(tile)
            col.setContentsMargins(12, 6, 10, 6)
            col.setSpacing(1)
            t = QLabel(title.upper())
            t.setStyleSheet(f"color:{UI_MUTED};font-size:9px;font-weight:700;letter-spacing:1px;border:none;background:transparent;")
            v = QLabel("-")
            v.setStyleSheet(f"color:{UI_TEXT};font-size:16px;font-weight:700;border:none;background:transparent;")
            col.addWidget(t)
            col.addWidget(v)
            self._summary_labels[key] = v
            summary_layout.addWidget(tile, 1)
        layout.addWidget(summary_frame)

        # the full recording's heart rate (RR / HR buttons) in 1 min chunks
        # on a 48 h axis (holter_lorenz.RRTrendCanvas)
        self._hr_trend_canvas = RRTrendCanvas(title="Heart Rate Trend (full recording)")
        self._hr_trend_canvas.setFixedHeight(126)
        layout.addWidget(self._hr_trend_canvas)
        # Keep these as dummy attrs so update_lorenz doesn't crash
        self._rr_trend_full = self._hr_trend_canvas
        self._rr_trend_zoom = self._hr_trend_canvas

        time_row = QHBoxLayout()
        self._btn_time_whole = QPushButton("Time-whole")
        self._btn_time_share = QPushButton("Time-share")
        self._btn_goto_time = QPushButton("Goto Time")
        self._btn_rr = QPushButton("RR")
        self._btn_hr = QPushButton("HR")
        for b in [self._btn_time_whole, self._btn_time_share, self._btn_rr, self._btn_hr]:
            b.setFixedHeight(26)
            b.setStyleSheet(_seg_style(False))
        time_row.addWidget(_seg_group([self._btn_time_whole, self._btn_time_share]))
        self._btn_goto_time.setFixedHeight(32)
        self._btn_goto_time.setCursor(Qt.PointingHandCursor)
        self._btn_goto_time.setStyleSheet(_style_btn(UI_PANEL_ALT, UI_TEXT, "#1A2C49"))
        time_row.addWidget(self._btn_goto_time)
        time_row.addStretch()
        trend_lbl = QLabel("TREND")
        trend_lbl.setStyleSheet(f"color:{UI_MUTED};font-size:9px;font-weight:700;letter-spacing:1px;border:none;background:transparent;")
        time_row.addWidget(trend_lbl)
        time_row.addWidget(_seg_group([self._btn_rr, self._btn_hr]))
        layout.addLayout(time_row)
        self._btn_time_whole.clicked.connect(lambda: self._set_time_scope("whole"))
        self._btn_time_share.clicked.connect(lambda: self._set_time_scope("share"))
        self._btn_goto_time.clicked.connect(self._goto_time)
        self._btn_rr.clicked.connect(lambda: self._set_rr_mode("RR"))
        self._btn_hr.clicked.connect(lambda: self._set_rr_mode("HR"))
        self._set_time_scope("whole")
        self._set_rr_mode("RR")

        # Top: left (lorenz + templates) + right (focused CH strips)
        top_splitter = QSplitter(Qt.Horizontal)
        top_splitter.setChildrenCollapsible(False)
        top_splitter.setHandleWidth(1)
        top_splitter.setStyleSheet(f"QSplitter{{background:{UI_BG};}} QSplitter::handle{{background:{UI_BORDER};}}")

        left_wrap = QFrame()
        left_wrap.setObjectName("rpLeftCard")
        left_wrap.setStyleSheet(_card_style("QFrame#rpLeftCard"))
        lw_l = QVBoxLayout(left_wrap)
        lw_l.setContentsMargins(8, 8, 8, 8)
        lw_l.setSpacing(6)
        lorenz_ttl = QLabel("RR Scatter (Lorenz)")
        lorenz_ttl.setStyleSheet(_card_title_style())
        lw_l.addWidget(lorenz_ttl)
        self._lorenz_canvas = FreehandLorenzCanvas(parent=left_wrap)     # free-hand lasso selection (holter_lorenz)
        lw_l.addWidget(self._lorenz_canvas, 3)
        lorenz_filter_row = QHBoxLayout()
        lorenz_filter_row.setSpacing(4)
        lorenz_filter_row.setContentsMargins(0, 4, 0, 4)
        self._lorenz_class_btns = {}
        for key, lbl in [("all", "All"), ("N", "N"), ("P", "P"), ("AF", "AF"), ("X", "X"), ("U", "Unidentified")]:
            b = QPushButton(lbl)
            b.setCheckable(True)
            b.setToolTip(f"Show {lbl} beats" if key != "all" else "Show all beats")
            b.setFixedHeight(28)
            b.setCursor(Qt.PointingHandCursor)
            if key != "all":
                b.setIcon(_dot_icon(_CLASS_COLORS.get(key, "#FFFFFF")))
            b.setStyleSheet(_class_filter_style(key == "all", _CLASS_COLORS.get(key, "#FFFFFF")))
            b.clicked.connect(lambda checked=False, k=key: self._set_lorenz_class_filter(k))
            self._lorenz_class_btns[key] = b
            lorenz_filter_row.addWidget(b)

        # Keep supraventricular choices together: S = PAC/SVE and E = atrial
        # escape.  The saved E subtype remains available to the report.
        s_btn = QToolButton()
        s_btn.setText("S")
        s_btn.setToolButtonStyle(Qt.ToolButtonTextOnly)
        s_btn.setPopupMode(QToolButton.MenuButtonPopup)
        s_btn.setCheckable(True)
        s_btn.setFixedHeight(28)
        s_btn.setCursor(Qt.PointingHandCursor)
        s_btn.setToolTip("Supraventricular beats: SVE/PAC or atrial escape")
        s_menu = QMenu(s_btn)
        s_menu.setStyleSheet("QMenu{background:#13213A;color:#FFFFFF;border:1px solid #243552;}"
                             "QMenu::item{padding:5px 18px;}QMenu::item:selected{background:#1E3A5F;}")
        s_act = s_menu.addAction("S    SVE (PAC)")
        se_act = s_menu.addAction("AE   Atrial escape")
        s_act.triggered.connect(lambda _=False: self._set_lorenz_class_filter("S"))
        se_act.triggered.connect(lambda _=False: self._set_lorenz_class_filter("AE"))
        s_btn.setMenu(s_menu)
        s_btn.clicked.connect(lambda _=False: self._set_lorenz_class_filter("S"))
        s_btn.setStyleSheet(_class_filter_style(False, _CLASS_COLORS.get("S", "#FFFFFF")).replace("QPushButton", "QToolButton"))
        self._lorenz_class_btns["S"] = s_btn
        lorenz_filter_row.addWidget(s_btn)

        # Keep ventricular choices together: V = PVC/VE and E = escape.
        v_btn = QToolButton()
        v_btn.setText("V")
        v_btn.setToolButtonStyle(Qt.ToolButtonTextOnly)
        v_btn.setPopupMode(QToolButton.MenuButtonPopup)
        v_btn.setCheckable(True)
        v_btn.setFixedHeight(28)
        v_btn.setCursor(Qt.PointingHandCursor)
        v_btn.setToolTip("Ventricular beats: VE/PVC or Escape")
        v_menu = QMenu(v_btn)
        v_menu.setStyleSheet("QMenu{background:#13213A;color:#FFFFFF;border:1px solid #243552;}"
                             "QMenu::item{padding:5px 18px;}QMenu::item:selected{background:#1E3A5F;}")
        v_act = v_menu.addAction("V    VE (PVC)")
        e_act = v_menu.addAction("VE   Ventricular escape")
        v_act.triggered.connect(lambda _=False: self._set_lorenz_class_filter("V"))
        e_act.triggered.connect(lambda _=False: self._set_lorenz_class_filter("VE"))
        v_btn.setMenu(v_menu)
        v_btn.clicked.connect(lambda _=False: self._set_lorenz_class_filter("V"))
        v_btn.setStyleSheet(_class_filter_style(False, _CLASS_COLORS.get("V", "#FFFFFF")).replace("QPushButton", "QToolButton"))
        self._lorenz_class_btns["V"] = v_btn
        lorenz_filter_row.addWidget(v_btn)
        lorenz_filter_row.addStretch()
        lw_l.addLayout(lorenz_filter_row)
        self._set_lorenz_class_filter("all")

        self._template_thumbs = []
        top_splitter.addWidget(left_wrap)

        ecg_right = QFrame()
        ecg_right.setObjectName("rpEcgCard")
        ecg_right.setStyleSheet(_card_style("QFrame#rpEcgCard"))
        ecg_right_layout = QVBoxLayout(ecg_right)
        ecg_right_layout.setContentsMargins(8, 8, 8, 8)
        ecg_right_layout.setSpacing(6)
        ecg_ttl = QLabel("Replay")
        ecg_ttl.setStyleSheet(_card_title_style())
        ecg_right_layout.addWidget(ecg_ttl)

        #  "  "  12-lead grid (1 column, 12 rows) sharing the card's height;
        # below each row's minimum height the list scrolls instead of squeezing.
        leads_scroll = QScrollArea()
        leads_scroll.setWidgetResizable(True)
        leads_scroll.setFrameShape(QFrame.NoFrame)
        leads_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        leads_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        leads_scroll.setStyleSheet(
            f"QScrollArea{{background:{UI_PANEL};border:none;}}"
            f"QScrollBar:vertical{{background:{UI_PANEL};width:10px;margin:0;border:none;}}"
            f"QScrollBar::handle:vertical{{background:{UI_BORDER};min-height:24px;border-radius:5px;margin:2px;}}"
            f"QScrollBar::handle:vertical:hover{{background:#3A5378;}}"
            f"QScrollBar::add-line,QScrollBar::sub-line{{width:0;height:0;}}")
        leads_container = QWidget()
        leads_container.setStyleSheet(f"background:{UI_PANEL};")
        leads_vbox = QVBoxLayout(leads_container)
        leads_vbox.setContentsMargins(0, 0, 4, 0)
        leads_vbox.setSpacing(0)

        def _lead_label(text):
            """Lead name in the left gutter: plain green, centred."""
            lbl = QLabel(text)
            lbl.setAlignment(Qt.AlignCenter)
            lbl.setStyleSheet(f"color:{COL_GREEN};font-weight:bold;font-size:12px;border:none;background:transparent;")
            return lbl

        def _lead_row(lbl, strip, divider_below=True, caption=None):
            """Tinted gutter (lead name, optional caption above it) | strip;
            a faint line under each row. Rows sit edge to edge, so the
            gutters read as one column down the card."""
            row = QWidget()
            row.setStyleSheet("background:transparent;")
            row_l = QHBoxLayout(row)
            row_l.setContentsMargins(0, 0, 0, 0)
            row_l.setSpacing(6)
            gutter = QFrame()
            gutter.setObjectName("rpLeadGutter")
            gutter.setFixedWidth(42)
            gutter.setStyleSheet(f"QFrame#rpLeadGutter{{background:{UI_PANEL_ALT};border:none;"
                                 f"border-right:1px solid {UI_BORDER};}}")
            gutter_l = QVBoxLayout(gutter)
            gutter_l.setContentsMargins(0, 0, 0, 0)
            gutter_l.setSpacing(0)
            gutter_l.addStretch(1)
            if caption:
                cap = QLabel(caption)
                cap.setAlignment(Qt.AlignCenter)
                cap.setStyleSheet(f"color:{UI_MUTED};font-size:8px;font-weight:700;letter-spacing:1px;"
                                  f"border:none;background:transparent;")
                gutter_l.addWidget(cap)
            gutter_l.addWidget(lbl)
            gutter_l.addStretch(1)
            row_l.addWidget(gutter)
            strip.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
            strip_wrap = QWidget()
            strip_wrap.setStyleSheet("background:transparent;")
            sw_l = QVBoxLayout(strip_wrap)
            sw_l.setContentsMargins(0, 2, 0, 2)
            sw_l.setSpacing(0)
            sw_l.addWidget(strip)
            row_l.addWidget(strip_wrap, 1)
            if not divider_below:
                return row
            wrap = QWidget()
            wrap.setStyleSheet("background:transparent;")
            wrap_l = QVBoxLayout(wrap)
            wrap_l.setContentsMargins(0, 0, 0, 0)
            wrap_l.setSpacing(0)
            wrap_l.addWidget(row, 1)
            line = QFrame()
            line.setFixedHeight(1)
            line.setStyleSheet(f"background:{UI_BORDER};border:none;")
            wrap_l.addWidget(line)
            return wrap

        self._lead_names_ordered = ["I","II","III","aVR","aVL","aVF","V1","V2","V3","V4","V5","V6"]
        self._lead_strips = {}   # lead_name -> ECGStripCanvas
        self._ch_strips = []     # backward-compat list for gain/speed handlers
        self._detected_r_peaks = []  # Store R-peak timestamps for vertical line overlay

        for i, lead in enumerate(self._lead_names_ordered):
            # Replay mode: disable ALL coloring (disable_all_coloring=True) - no arrhythmia colors, just green
            strip = ECGStripCanvas(height=60, color="#00FF00", pen_width=0.9, lead_name=lead, show_annotations=False, disable_all_coloring=True)
            strip.set_gain(1.0)
            strip.setMinimumHeight(30)
            strip.setMaximumHeight(16777215)
            self._lead_strips[lead] = strip
            self._ch_strips.append(strip)
            leads_vbox.addWidget(_lead_row(_lead_label(lead), strip,
                                           divider_below=i < len(self._lead_names_ordered) - 1), 1)

        leads_scroll.setWidget(leads_container)
        ecg_right_layout.addWidget(leads_scroll, 1)

        # Full-width rhythm strip (Lead II) at bottom, set off by a rule above it
        rhythm_rule = QFrame()
        rhythm_rule.setFixedHeight(1)
        rhythm_rule.setStyleSheet(f"background:{UI_BORDER};border:none;")
        ecg_right_layout.addWidget(rhythm_rule)
        rhythm_lbl = _lead_label("II")
        self._mini_lead_lbl = rhythm_lbl
        # Replay mode: disable ALL coloring
        self._mini_strip = ECGStripCanvas(height=60, color="#00AA00", pen_width=0.9, show_annotations=False, disable_all_coloring=True)
        self._mini_strip.setMinimumHeight(48)
        self._mini_strip.setMaximumHeight(80)
        ecg_right_layout.addWidget(_lead_row(rhythm_lbl, self._mini_strip, divider_below=False, caption="RHYTHM"))

        top_splitter.addWidget(ecg_right)


        ov_frame = QFrame()
        ov_frame.setObjectName("rpOverviewCard")
        ov_frame.setStyleSheet(_card_style("QFrame#rpOverviewCard"))
        ov_layout = QVBoxLayout(ov_frame)
        ov_layout.setContentsMargins(8, 8, 8, 8)
        ov_layout.setSpacing(8)
        ov_title = QLabel("Overview")
        ov_title.setStyleSheet(_card_title_style())
        ov_layout.addWidget(ov_title)

        self._overview_table = QTableWidget(0, 2)
        self._overview_table.setHorizontalHeaderLabels(["Name", "Value"])
        # No horizontal scrolling: the Name column takes what it needs, Value
        # takes the rest and its text (ST episodes) goes down, line by line.
        self._overview_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        self._overview_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        self._overview_table.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self._overview_table.setWordWrap(True)
        # refit one event later: the new column width is only in place after the resize is done
        self._overview_table.horizontalHeader().sectionResized.connect(lambda *_: QTimer.singleShot(0, self._fit_st_rows))
        self._overview_table.verticalHeader().setVisible(False)
        self._overview_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self._overview_table.setSelectionMode(QAbstractItemView.NoSelection)
        self._overview_table.setFocusPolicy(Qt.NoFocus)
        self._overview_table.setShowGrid(False)
        self._overview_table.horizontalHeader().setDefaultAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        self._overview_table.horizontalHeader().setFixedHeight(28)

        self._overview_table.setStyleSheet(_overview_table_style())
        ov_layout.addWidget(self._overview_table, 1)
        top_splitter.addWidget(ov_frame)
        top_splitter.setSizes([430, 980, 280])
        layout.addWidget(top_splitter, 2)

        # Scrub slider row
        slider_row = QHBoxLayout()
        slider_row.setContentsMargins(2, 0, 2, 0)
        slider_row.setSpacing(8)
        self._time_start_label = QLabel("00:00:00")
        self._time_start_label.setStyleSheet(f"color:{COL_TIMESTAMP};font-family:monospace;font-size:12px;border:none;background:transparent;")
        slider_row.addWidget(self._time_start_label)
        self._slider = QSlider(Qt.Horizontal)
        self._slider.setRange(0, self._slider_sec_to_value(self.duration_sec))
        self._slider.setStyleSheet(f"""
            QSlider{{background:transparent;}}
            QSlider::groove:horizontal{{height:8px;background:{UI_PANEL_ALT};border:1px solid {UI_BORDER};border-radius:4px;}}
            QSlider::handle:horizontal{{background:{UI_ACCENT};border:2px solid {UI_TEXT};border-radius:9px;
                width:14px;height:14px;margin:-6px 0;}}
            QSlider::handle:horizontal:hover{{background:{UI_ACCENT_HOVER};}}
            QSlider::sub-page:horizontal{{background:{UI_ACCENT};border:1px solid {UI_ACCENT};border-radius:4px;}}
        """)
        self._slider.setTracking(True)
        self._slider.valueChanged.connect(self._on_slider)
        self._slider.sliderMoved.connect(self._on_slider)
        slider_row.addWidget(self._slider, 1)
        self._pos_label = QLabel("00:00:00")
        self._pos_label.setStyleSheet(f"color:{COL_TIMESTAMP};font-family:monospace;font-size:14px;font-weight:bold;"
                                      f"background:{UI_PANEL};padding:4px 8px;border:1px solid {UI_BORDER};border-radius:6px;")
        slider_row.addWidget(self._pos_label)
        layout.addLayout(slider_row)

        # Transport + controls row
        ctrl_row = QHBoxLayout()
        ctrl_row.setSpacing(7)

        self._play_btn = QPushButton("Play")
        self._play_btn.setStyleSheet(
            "QPushButton{background:#16A34A;color:#FFFFFF;border:1px solid #22C55E;border-radius:8px;"
            "padding:6px 18px;font-size:13px;font-weight:bold;}"
            "QPushButton:hover{background:#22C55E;}")
        self._play_btn.setFixedHeight(32)
        self._play_btn.setMinimumWidth(110)
        self._play_btn.setCursor(Qt.PointingHandCursor)
        self._play_btn.clicked.connect(self._toggle_playback)
        ctrl_row.addWidget(self._play_btn)

        speed_lbl_w = QLabel("SPEED")
        speed_lbl_w.setStyleSheet(f"color:{UI_MUTED};font-size:9px;font-weight:700;letter-spacing:1px;border:none;background:transparent;")
        ctrl_row.addSpacing(6)
        ctrl_row.addWidget(speed_lbl_w)
        self._speed_btns = {}
        for speed_lbl in ["0.5x", "1x", "2x", "4x"]:
            btn = QPushButton(speed_lbl)
            btn.setStyleSheet(_seg_style(speed_lbl == "1x"))
            btn.setFixedHeight(26)
            btn.setMinimumWidth(48)
            btn.clicked.connect(lambda _, s=speed_lbl: self._set_speed(s))
            self._speed_btns[speed_lbl] = btn
        ctrl_row.addWidget(_seg_group(list(self._speed_btns.values())))
        sep = QLabel("|")
        sep.setStyleSheet(f"color:{UI_BORDER};background:transparent;border:none;")
        ctrl_row.addWidget(sep)

        lbl_lead = QLabel("Lead:")
        lbl_lead.setStyleSheet(f"color:{UI_MUTED};font-weight:bold;border:none;font-size:13px;background:transparent;")
        ctrl_row.addWidget(lbl_lead)
        self._lead_combo = QComboBox()
        self._lead_combo.addItems(["I","II","III","aVR","aVL","aVF","V1","V2","V3","V4","V5","V6"])
        self._lead_combo.setCurrentIndex(1)
        self._lead_combo.setFixedWidth(70)
        self._lead_combo.setStyleSheet(f"""
            QComboBox {{ background:{UI_PANEL_ALT}; color:{UI_TEXT}; border:1px solid {UI_BORDER};
                padding:4px 6px; border-radius:6px; font-weight:bold; }}
            QComboBox:hover {{ border:1px solid {UI_ACCENT}; }}
            QComboBox QAbstractItemView {{ background:{UI_PANEL}; color:{UI_TEXT}; border:1px solid {UI_BORDER};
                selection-background-color:{UI_ACCENT}; selection-color:#FFFFFF; outline:none; }}
        """)
        self._lead_combo.currentIndexChanged.connect(self._on_lead_changed)
        ctrl_row.addWidget(self._lead_combo)

        ctrl_row.addSpacing(22)

        ctrl_row.addStretch()
        layout.addLayout(ctrl_row)

        # Bottom toolbar (like reference image)
        toolbar = QFrame()
        toolbar.setObjectName("rpToolbar")
        toolbar.setStyleSheet(_card_style("QFrame#rpToolbar"))
        toolbar_layout = QHBoxLayout(toolbar)
        toolbar_layout.setContentsMargins(10, 6, 10, 6)
        toolbar_layout.setSpacing(5)
        self._tool_btns = {}
        tool_min_widths = {
            "Patient information": 140,
            "Full Disc.": 90,
            "Goto Template": 114,
            "Measuring Ruler": 120,
            "Parallel Ruler": 112,
            "Magnifying Glass": 126,
            "Gain Settings": 110,
            "Paper speed:25mm/s": 144,
        }
        tool_button_style = f"""
            QPushButton {{
                background: {UI_PANEL_ALT};
                color: {UI_TEXT};
                border: 1px solid {UI_BORDER};
                border-radius: 7px;
                padding: 5px 11px;
                font-size: 11px;
                font-weight: 600;
            }}
            QPushButton:hover {{
                background: #1A2C49;
                color: {UI_TEXT};
                border: 1px solid {UI_ACCENT};
            }}
            QPushButton:pressed, QPushButton:checked {{
                background: {UI_ACCENT};
                color: #FFFFFF;
                border: 1px solid #5EA4FF;
            }}
        """
        # grouped by what they do, a caption over each group
        tool_groups = [
            ("NAVIGATE", ["Patient information", "Full Disc.", "Goto Template"]),
            ("MEASURE", ["Measuring Ruler", "Parallel Ruler", "Magnifying Glass"]),
            # ("Strip Length:10s" and "Adjust strip position" removed
            # 2026-12-18, E84, the user: "ye hata do buttons")
            ("DISPLAY", ["Gain Settings", "Paper speed:25mm/s"]),
            # (EVENTS > "Add Event(space)" moved to the Full Disclosure
            # bottom bar, 2026-12-08, the user)
        ]
        for g_index, (group_name, tools) in enumerate(tool_groups):
            if g_index:
                sep_line = QFrame()
                sep_line.setFixedWidth(1)
                sep_line.setStyleSheet(f"background:{UI_BORDER};border:none;")
                toolbar_layout.addSpacing(4)
                toolbar_layout.addWidget(sep_line)
                toolbar_layout.addSpacing(4)
            group_box = QVBoxLayout()
            group_box.setSpacing(2)
            caption = QLabel(group_name)
            caption.setStyleSheet(f"color:{UI_MUTED};font-size:8px;font-weight:700;letter-spacing:1px;border:none;background:transparent;")
            group_box.addWidget(caption)
            group_row = QHBoxLayout()
            group_row.setSpacing(5)
            for tool in tools:
                tbtn = QPushButton(tool)
                tbtn.setStyleSheet(tool_button_style)
                tbtn.setMinimumHeight(30)
                tbtn.setMinimumWidth(tool_min_widths.get(tool, 110))
                tbtn.setCursor(Qt.PointingHandCursor)
                if tool == "Gain Settings":
                    tbtn.setText("Gain: 10mm/mV")
                tbtn.clicked.connect(lambda _, t=tool, b=tbtn: self._set_tool_mode(t, b))
                group_row.addWidget(tbtn)
                self._tool_btns[tool] = tbtn
            group_box.addLayout(group_row)
            toolbar_layout.addLayout(group_box)
        self._tool_btns["Gain Settings"].setToolTip(
            "Cycle gain (5/10/20/40 mm/mV equivalent) to improve waveform visibility."
        )
        toolbar_layout.addStretch()
        layout.addWidget(toolbar)



    def _install_magnifier_dismiss_filters(self):
        """Dismiss the magnifier on any non-wave click inside the replay panel."""
        self.installEventFilter(self)
        for widget in self.findChildren(QWidget):
            widget.installEventFilter(self)

    def _clear_magnifier_if_needed(self, event) -> bool:
        if event.type() != QEvent.MouseButtonPress or event.button() != Qt.LeftButton:
            return False
        overlay = getattr(self, "_magnifier_overlay", None)
        if overlay is None or not getattr(overlay, "_visible", False):
            return False
        source = self.sender()
        if isinstance(source, ECGStripCanvas):
            return False
        overlay.clear_focus()
        for strip in getattr(self, "_ch_strips", []):
            if hasattr(strip, "_magnify_locked"):
                strip._magnify_locked = False
                strip._magnify_pos = None
                strip.update()
        mini_strip = getattr(self, "_mini_strip", None)
        if mini_strip is not None and hasattr(mini_strip, "_magnify_locked"):
            mini_strip._magnify_locked = False
            mini_strip._magnify_pos = None
            mini_strip.update()
        return False

    def eventFilter(self, obj, event):
        if self._clear_magnifier_if_needed(event):
            return False
        return super().eventFilter(obj, event)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, "_magnifier_overlay") and self._magnifier_overlay is not None:
            self._magnifier_overlay.setGeometry(self.rect())

    def set_magnifier_focus(self, source_widget, payload: dict, focus_pos: QPoint):
        if hasattr(self, "_magnifier_overlay") and self._magnifier_overlay is not None:
            self._magnifier_overlay.setGeometry(self.rect())
            self._magnifier_overlay.set_focus(source_widget, payload, focus_pos)

    def clear_magnifier_focus(self, source_widget=None):
        if hasattr(self, "_magnifier_overlay") and self._magnifier_overlay is not None:
            self._magnifier_overlay.clear_focus(source_widget)

    def clear_strip_tools(self, source_widget=None):
        """Clear transient ruler/caliper overlays and any locked magnifier."""
        self.clear_magnifier_focus(source_widget)
        for strip in getattr(self, "_ch_strips", []):
            if hasattr(strip, "clear_interaction"):
                strip.clear_interaction()
        mini_strip = getattr(self, "_mini_strip", None)
        if mini_strip is not None and hasattr(mini_strip, "clear_interaction"):
            mini_strip.clear_interaction()

    def _set_tool_mode(self, tool_name: str, btn: QPushButton = None):
        """
        Main tool mode dispatcher - delegates to HolterToolHandlers.
        Keeps holter_ui.py clean by moving implementations to holter_full_disclosure.py.
        """
        from ..holter_full_disclosure import HolterToolHandlers
        
        # Patient Information
        if "Patient information" in tool_name:
            HolterToolHandlers.handle_patient_information(self)
            return
        
        # Full Disclosure
        if "Full Disc." in tool_name:
            HolterToolHandlers.handle_full_disclosure(self)
            return
        
        # Goto Template (Info Dialog)
        if "Goto Template" in tool_name:
            HolterToolHandlers.handle_goto_template(self)
            return
        
        # Tool name conversions
        if "Measuring Ruler" in tool_name:
            tool_name = TOOL_RULER
        elif "Parallel Ruler" in tool_name:
            tool_name = TOOL_CALIPER
        elif "Magnifying Glass" in tool_name:
            tool_name = TOOL_MAGNIFY

        # Gain Settings
        if "Gain Settings" in tool_name:
            HolterToolHandlers.handle_gain_settings(self, btn)
            return
        
        # Paper Speed
        elif "Paper speed" in tool_name:
            HolterToolHandlers.handle_paper_speed(self, btn)
            return
        
        # Strip Length (no button since 2026-12-18, E84; kept for any caller)
        elif "Strip Length" in tool_name:
            HolterToolHandlers.handle_strip_length(self, btn)
            return

        # Apply tool mode to strips (Ruler, Caliper, Magnify)
        HolterToolHandlers.apply_tool_mode_to_strips(self, tool_name)

    def _set_time_scope(self, scope: str):
        self._time_scope = scope
        self._btn_time_whole.setStyleSheet(_seg_style(scope == "whole"))
        self._btn_time_share.setStyleSheet(_seg_style(scope == "share"))
        self._strip_length_sec = 10.0 if scope == "whole" else 3.6
        if getattr(self, "_replay_engine", None):
            try:
                self._replay_engine.set_window_length(self._strip_length_sec)
            except Exception:
                pass
        self._refresh_wave_window()

    def _refresh_wave_window(self):
        if getattr(self, '_replay_engine', None):
            try:
                current_pos = float(self._replay_engine.current_position())
                self._replay_engine.seek(current_pos)
                window_sec = float(self._strip_length_sec)
                data = self._replay_engine.get_all_leads_data(window_sec=window_sec)
                beat_annotations = self._replay_engine.get_beat_annotations(window_sec=window_sec)
                start_sec = self._replay_engine.current_position() - window_sec / 2
                self._replay_panel.set_replay_frame(data, beat_annotations=beat_annotations, start_sec=start_sec)
            except Exception:
                pass
        elif getattr(self, '_live_source', None) is not None and hasattr(self, '_replay_panel'):
            try:
                raw = getattr(self._live_source, 'data', None)
                if raw is not None and hasattr(raw, '__len__') and len(raw) > 0:
                    import numpy as _np
                    n_samp = max(len(raw[i]) for i in range(min(12, len(raw))))
                    arr = _np.full((12, n_samp), 2048.0)
                    for i in range(min(12, len(raw))):
                        ch = _np.asarray(raw[i], dtype=float)
                        arr[i, :len(ch)] = ch
                    self._replay_panel.set_replay_frame(arr)
            except Exception:
                pass

    def _set_rr_mode(self, mode: str):
        self._rr_mode = mode
        self._btn_rr.setStyleSheet(_seg_style(mode == "RR"))
        self._btn_hr.setStyleSheet(_seg_style(mode == "HR"))
        if hasattr(self, '_hr_trend_canvas'):
            self._hr_trend_canvas.set_mode(mode)
        if self._last_metrics_list:
            self.update_lorenz(self._last_metrics_list)

    @staticmethod
    def _info_card(caption: str, rows, columns: int = 1) -> QFrame:
        """A card of "label  value" rows (`columns` pairs side by side) for the
        Patient Information dialog. A value that says nothing ("", "-",
        "Select" -- the patient form's empty choice) shows a muted dash."""
        card = QFrame()
        card.setObjectName("piCard")
        card.setStyleSheet(f"QFrame#piCard{{background:{UI_PANEL};border:1px solid {UI_BORDER};"
                           f"border-radius:8px;}}")
        lay = QVBoxLayout(card)
        lay.setContentsMargins(14, 10, 14, 12)
        lay.setSpacing(8)
        cap = QLabel(caption)
        cap.setStyleSheet(f"color:{UI_MUTED};font-size:9px;font-weight:700;letter-spacing:1px;")
        lay.addWidget(cap)
        grid = QGridLayout()
        grid.setHorizontalSpacing(14)
        grid.setVerticalSpacing(8)
        for i, (label, value) in enumerate(rows):
            r, c = divmod(i, columns)
            name = QLabel(str(label))
            name.setStyleSheet(f"color:{UI_MUTED};font-size:11px;")
            text = str(value if value is not None else "").strip()
            empty = text in ("", "-", "Select", "None")
            val = QLabel("\u2014" if empty else text)
            val.setWordWrap(True)
            val.setTextInteractionFlags(Qt.TextSelectableByMouse)
            val.setStyleSheet(f"color:{UI_MUTED if empty else UI_TEXT};font-size:13px;"
                              f"font-weight:{400 if empty else 700};")
            grid.addWidget(name, r, c * 2, Qt.AlignLeft | Qt.AlignTop)
            grid.addWidget(val, r, c * 2 + 1)
            grid.setColumnStretch(c * 2 + 1, 1)
        lay.addLayout(grid)
        return card

    def _show_patient_information(self):
        summary = dict(getattr(self, "_summary", {}) or {})
        engine = getattr(self, "_replay_engine", None)
        session_dir = summary.get("session_dir", "") or ""
        if not session_dir and engine is not None:
            session_dir = os.path.dirname(getattr(engine, "ecgh_path", "") or "")
        metadata = read_session_metadata(session_dir) if session_dir else {}
        if isinstance(metadata, dict):
            meta_summary = metadata.get("summary")
            if isinstance(meta_summary, dict):
                merged = dict(meta_summary)
                merged.update(summary)
                summary = merged
            meta_patient = metadata.get("patient_info")
            if isinstance(meta_patient, dict) and meta_patient:
                summary["patient_info"] = dict(meta_patient)

        patient_info = _normalize_patient_info(
            summary.get("patient_info") or getattr(engine, "patient_info", {}) or {}
        )

        if not summary and not patient_info:
            from .holter_hrv import themed_message_box     # readable OK (the static box took the panel's style)
            themed_message_box(self, QMessageBox.Information, "Patient information", "No recording is loaded.")
            return

        session_name = os.path.basename(session_dir) if session_dir else "Current session"
        record_time = session_name
        parts = session_name.split("_", 3)
        if len(parts) >= 2:
            record_time = "_".join(parts[:2]).replace("_", " ")

        def fmt_num(value, suffix="", digits=1):
            try:
                return f"{float(value):.{digits}f}{suffix}"
            except Exception:
                return "-" if value in (None, "") else f"{value}{suffix}"

        def fmt_duration(seconds):
            try:
                sec = max(0, int(float(seconds)))
            except Exception:
                return "-"
            h = sec // 3600
            m = (sec % 3600) // 60
            s = sec % 60
            if h > 0:
                return f"{h}h {m:02d}m {s:02d}s"
            if m > 0:
                return f"{m}m {s:02d}s"
            return f"{s}s"

        patient_rows = [
            ("Patient Name", patient_info.get("patient_name") or patient_info.get("name") or "-"),
            ("Age", patient_info.get("age", "-")),
            ("Gender", patient_info.get("gender") or patient_info.get("sex") or "-"),
            ("Doctor", patient_info.get("doctor") or "-"),
            ("Email", patient_info.get("email") or "-"),
            ("Phone", patient_info.get("doctor_mobile") or patient_info.get("phone") or "-"),
            ("Organisation", patient_info.get("org") or patient_info.get("Org.") or "-"),
            ("Study Duration", fmt_duration(summary.get("duration_sec", 0))),
        ]

        # The recording's start / end for the STUDY card (as the window header)
        rec_start, rec_end = _get_recording_start_end_times(session_dir, float(summary.get("duration_sec", 0) or 0))
        if rec_start == "Unknown":
            rec_start = rec_end = "-"

        dlg = QDialog(self)
        dlg.setWindowTitle("Patient Information")
        dlg.setMinimumWidth(640)
        dlg.setStyleSheet(f"""
            QDialog {{
                background: {UI_BG};
                color: {UI_TEXT};
            }}
            QLabel {{
                border: none;
                background: transparent;
            }}
            QGroupBox {{
                color: {UI_TEXT};
                font-weight: 700;
                border: 1px solid {UI_BORDER};
                border-radius: 8px;
                margin-top: 12px;
                padding-top: 16px;
                background: {UI_PANEL};
            }}
            QHeaderView::section {{
                background: {UI_PANEL_ALT};
                color: {UI_TEXT};
                border: 1px solid {UI_BORDER};
                padding: 6px;
                font-weight: 700;
            }}
        """)
        outer = QVBoxLayout(dlg)
        outer.setContentsMargins(16, 16, 16, 16)
        outer.setSpacing(12)

        # Header: the patient's initials in a circle, the name, the recording
        fields = dict(patient_rows)
        name = str(fields.get("Patient Name", "") or "").strip()
        words = [w for w in re.split(r"[^A-Za-z0-9]+", name) if w and name != "-"]
        initials = "".join(w[0] for w in words[:2]).upper() or "?"
        head = QHBoxLayout()
        head.setSpacing(12)
        badge = QLabel(initials)
        badge.setFixedSize(48, 48)
        badge.setAlignment(Qt.AlignCenter)
        badge.setStyleSheet(f"color:{UI_TEXT};font-size:16px;font-weight:700;background:{UI_PANEL_ALT};"
                            f"border:1px solid {UI_BORDER};border-radius:24px;")
        head.addWidget(badge)
        head_text = QVBoxLayout()
        head_text.setSpacing(2)
        title = QLabel(name if name and name != "-" else "Patient Information")
        title.setStyleSheet(f"font-size:18px;font-weight:700;color:{UI_TEXT};")
        head_text.addWidget(title)
        subtitle = QLabel(f"Selected recording: {session_name}")
        subtitle.setWordWrap(True)
        subtitle.setStyleSheet(f"color:{UI_MUTED};font-size:12px;")
        head_text.addWidget(subtitle)
        head.addLayout(head_text, 1)
        outer.addLayout(head)

        # The fields as cards (same fields as before; Start / End added to STUDY)
        top = QHBoxLayout()
        top.setSpacing(12)
        top.addWidget(self._info_card("PATIENT", [
            ("Patient Name", fields.get("Patient Name")), ("Age", fields.get("Age")),
            ("Gender", fields.get("Gender"))]), 1)
        top.addWidget(self._info_card("STUDY", [
            ("Start", rec_start), ("End", rec_end), ("Study Duration", fields.get("Study Duration"))]), 1)
        outer.addLayout(top)
        outer.addWidget(self._info_card("REFERRAL & CONTACT", [
            ("Doctor", fields.get("Doctor")), ("Email", fields.get("Email")),
            ("Phone", fields.get("Phone")), ("Organisation", fields.get("Organisation"))], columns=2))

        btn_row = QHBoxLayout()
        btn_row.addStretch()
        close_btn = QPushButton("Close")
        close_btn.setFixedSize(94, 32)
        close_btn.setCursor(Qt.PointingHandCursor)
        close_btn.setStyleSheet(_style_btn())
        close_btn.clicked.connect(dlg.accept)
        btn_row.addWidget(close_btn)
        outer.addLayout(btn_row)

        dlg.exec_()

    def _goto_time(self):
        dlg = QDialog(self)
        dlg.setWindowTitle("Go to Time")
        dlg.setFixedSize(420, 160)
        dlg.setStyleSheet(f"""
            QDialog {{
                background: {UI_BG};
                border: 1px solid {UI_BORDER};
                border-radius: 10px;
            }}
            QLabel {{
                color: {UI_TEXT};
                font-size: 13px;
                font-weight: bold;
                border: none;
                background: transparent;
            }}
            QLineEdit {{
                background: {UI_PANEL};
                color: {UI_TEXT};
                border: 1px solid {UI_BORDER};
                border-radius: 6px;
                padding: 8px 12px;
                font-size: 14px;
                selection-background-color: {UI_ACCENT};
            }}
            QLineEdit:focus {{
                border: 1px solid {UI_ACCENT};
            }}
        """)
        v_layout = QVBoxLayout(dlg)
        v_layout.setContentsMargins(20, 18, 20, 18)
        v_layout.setSpacing(12)

        lbl = QLabel("Enter time (HH:MM:SS or seconds):")
        lbl.setStyleSheet(f"color:{UI_MUTED};font-size:12px;font-weight:normal;border:none;background:transparent;")
        v_layout.addWidget(lbl)

        inp = QLineEdit()
        inp.setPlaceholderText("e.g.  01:23:45  or  83")
        inp.setClearButtonEnabled(True)
        inp.setValidator(QRegularExpressionValidator(
            QRegularExpression(r"(?:[0-9]+|[0-9]{1,2}:[0-5][0-9]:[0-5][0-9])"), inp
        ))
        v_layout.addWidget(inp)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(10)
        btn_row.addStretch()
        ok_btn = QPushButton("Go")
        ok_btn.setFixedSize(90, 34)
        ok_btn.setStyleSheet(_style_active_btn())
        cancel_btn = QPushButton("Cancel")
        cancel_btn.setFixedSize(90, 34)
        cancel_btn.setStyleSheet(_style_btn())
        btn_row.addWidget(ok_btn)
        btn_row.addWidget(cancel_btn)
        v_layout.addLayout(btn_row)

        ok_btn.clicked.connect(dlg.accept)
        cancel_btn.clicked.connect(dlg.reject)
        inp.returnPressed.connect(dlg.accept)

        if dlg.exec_() != QDialog.Accepted:
            return
        t = inp.text().strip()
        if not t:
            return
        sec = 0.0
        try:
            if re.fullmatch(r"[0-9]{1,2}:[0-5][0-9]:[0-5][0-9]", t):
                hours, minutes, seconds = (int(part) for part in t.split(":"))
                sec = hours * 3600 + minutes * 60 + seconds
            elif re.fullmatch(r"[0-9]+", t):
                sec = int(t)
            else:
                raise ValueError("Unsupported time format")
        except Exception:
            warn = QDialog(self)
            warn.setWindowTitle("Invalid Time")
            warn.setFixedSize(340, 120)
            warn.setStyleSheet(f"QDialog{{background:{UI_BG};border:1px solid {UI_BORDER};border-radius:8px;}} QLabel{{color:{UI_TEXT};font-size:12px;border:none;background:transparent;}}")
            wl = QVBoxLayout(warn)
            wl.setContentsMargins(18, 16, 18, 16)
            wl.setSpacing(12)
            wl.addWidget(QLabel("Use HH:MM:SS, MM:SS, or plain seconds."))
            wb = QPushButton("OK")
            wb.setStyleSheet(_style_btn())
            wb.clicked.connect(warn.accept)
            wr = QHBoxLayout()
            wr.addStretch()
            wr.addWidget(wb)
            wl.addLayout(wr)
            warn.exec_()
            return
        sec = max(0.0, min(sec, float(self.duration_sec)))
        self.seek_requested.emit(sec)

    def update_summary(self, summary: dict):
        self._summary = dict(summary or {})
        self._patient_info = _normalize_patient_info(self._summary.get('patient_info') or getattr(self._replay_engine, 'patient_info', {}) or {})
        if hasattr(self, '_summary_labels'):
            def set_lbl(k, v):
                if k in self._summary_labels: self._summary_labels[k].setText(str(v))
            
            dur = summary.get('duration_sec', 0)
            h = int(dur // 3600)
            m = int((dur % 3600) // 60)
            s = int(dur % 60)
            set_lbl("duration", f"{h:02d}h {m:02d}m {s:02d}s")
            # the report's own numbers (report_generator.recording_stats) once the recording
            # is analysed, as OVERVIEW and the report; the live ones until then
            stats = summary.get('report_stats') or {}
            hr = stats.get('hr') if stats else None
            set_lbl("total_beats", stats['total_beats'] if stats else summary.get('total_beats', 0))
            set_lbl("avg_hr", f"{hr['avg']:.0f} bpm" if hr else f"{summary.get('avg_hr', 0)} bpm")
            set_lbl("max_hr", f"{hr['max']:.0f} bpm" if hr else f"{summary.get('max_hr', 0)} bpm")
            set_lbl("min_hr", f"{hr['min']:.0f} bpm" if hr else f"{summary.get('min_hr', 0)} bpm")
            set_lbl("pauses", len(stats.get('pauses') or []) if stats else summary.get('pauses', 0))
            set_lbl("ve", stats['ve_total'] if stats else summary.get('ve_beats', 0))
            set_lbl("sve", stats['sve_total'] if stats else summary.get('sve_beats', 0))
            set_lbl("sdnn", f"{summary.get('sdnn', 0)} ms")
            set_lbl("rmssd", f"{summary.get('rmssd', 0)} ms")
        # ST episodes arrive through the summary; redraw the overview table
        # with the metrics it was last drawn from.
        if getattr(self, '_overview_args', None) is not None:
            self._update_overview_table(*self._overview_args)

    def _slider_sec_to_value(self, seconds: float) -> int:
        units = max(1, int(getattr(self, "_slider_units_per_sec", 100)))
        return int(round(max(0.0, float(seconds)) * units))

    def _slider_value_to_sec(self, value: int) -> float:
        units = max(1, int(getattr(self, "_slider_units_per_sec", 100)))
        return max(0.0, float(value) / float(units))

    def set_replay_engine(self, engine):
        self._replay_engine = engine
        self._slider.setRange(0, self._slider_sec_to_value(engine.duration_sec))
        engine.set_position_callback(self._on_position_update)
        engine.set_window_length(getattr(self, "_strip_length_sec", 10.0))
        
        # Wire up data callback safely for thread-safe playback updates
        try:
            self.frame_received.disconnect()
        except TypeError:
            pass
        self.frame_received.connect(self.set_replay_frame)
        engine.set_data_callback(lambda data: self.frame_received.emit(data))

    def _on_slider(self, value):
        raw = int(value)
        sec = self._slider_value_to_sec(raw)
        self._pos_label.setText(_sec_to_hms(sec))
        if self._last_slider_seek_raw == raw:
            return
        self._last_slider_seek_raw = raw
        self.seek_requested.emit(float(sec))

    def _on_lead_changed(self, idx: int):
        self._selected_lead_idx = max(0, int(idx))
        frame = getattr(self, "_current_replay_frame", None)
        if frame is not None:
            try:
                self.set_replay_frame(frame)
            except Exception:
                pass
        try:
            self.lead_changed.emit(int(idx))
        except Exception:
            pass

    def _on_position_update(self, current_sec, duration_sec):
        self._last_slider_seek_raw = self._slider_sec_to_value(current_sec)
        self._slider.blockSignals(True)
        self._slider.setValue(self._slider_sec_to_value(current_sec))
        self._slider.blockSignals(False)
        self._pos_label.setText(_sec_to_hms(current_sec))

    def _toggle_playback(self):
        if not self._replay_engine: return
        if self._replay_engine.is_playing():
            self._replay_engine.pause()
            self._play_btn.setText("Play")
        else:
            self._replay_engine.play()
            self._play_btn.setText("Pause")

    def _set_speed(self, text: str):
        for _lbl, _btn in getattr(self, "_speed_btns", {}).items():
            _btn.setStyleSheet(_seg_style(_lbl == text))
        if self._replay_engine:
            try:
                self._replay_engine.set_speed(float(text.replace("x", "")))
            except Exception:
                pass

    def _set_lorenz_class_filter(self, key: str):
        key = str(key or "all")
        if key not in self._lorenz_class_btns and key not in {"VE", "AE", "JE", "E"}:
            key = "all"
        self._class_filter = key
        for btn_key, btn in self._lorenz_class_btns.items():
            is_active = (btn_key == key or (btn_key == "V" and key == "VE") or
                         (btn_key == "S" and key == "AE"))
            btn.setChecked(is_active)
            style = _class_filter_style(is_active, _CLASS_COLORS.get(btn_key, "#FFFFFF"))
            if isinstance(btn, QToolButton):
                style = style.replace("QPushButton", "QToolButton")
            btn.setStyleSheet(style)
        if self._last_metrics_list:
            self.update_lorenz(self._last_metrics_list)

    def _jump_event(self, ev_type: str, direction: str):
        if self._replay_engine:
            t = self._replay_engine.seek_to_event(ev_type, direction)
            self.seek_requested.emit(t)

    def update_lorenz(self, metrics_list: list, session_dir: str = None):
        """Update the Lorenz/scatter plot. Points and their classes come from
        the recording's saved PVC / PAC beats and auto segments
        (lorenz_beats: one point per beat, paired with the real next beat,
        classes N / S / V / P / AF / X / U / Other); the live chunks' RRs
        below are kept for the overview table, and for the plot only when
        those results are not saved."""
        self._last_metrics_list = list(metrics_list or [])
        if session_dir is not None:
            self._lorenz_session_dir = session_dir
        rr_all = []
        rr_points = []
        for m in metrics_list:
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
                        rr_all.append(rr)
                        rr_points.append((t0 + i * step, rr, beat_class))
                    continue  # skip fallback if list data available
            # Fallback: use single rr_ms value per chunk
            rr_val = float(m.get('rr_ms', 0) or 0)
            if rr_val > 200:
                rr_all.append(rr_val)
                beat_class = _normalize_beat_class(
                    m.get("label")
                    or m.get("template_label")
                    or m.get("arrhythmia")
                    or (m.get("arrhythmias") or [None])[0]
                )
                rr_points.append((t0, rr_val, beat_class))

        rr_n = [r for r in rr_all if r > 200]
        rr_n_classes = [p[2] for p in rr_points if p[1] > 200]
        filtered_points = [p for p in rr_points if _class_matches_filter(p[2], self._class_filter)]
        filtered_rr = [p[1] for p in filtered_points if p[1] > 200]
        filtered_classes = [p[2] for p in filtered_points if p[1] > 200]
        plot_rr = filtered_rr if len(filtered_rr) >= 2 else rr_n
        plot_classes = filtered_classes if len(filtered_rr) >= 2 else rr_n_classes
        from ..lorenz_beats import lorenz_points, plot_data
        beat_points = lorenz_points(getattr(self, '_lorenz_session_dir', None))
        if beat_points is not None:
            # each class button shows how many beats it holds
            from collections import Counter as _Counter
            _counts = _Counter(p[3] for p in beat_points)
            _names = {"all": "All", "U": "Unidentified", "VE": "VE", "AE": "AE", "JE": "JE"}
            for _k, _b in self._lorenz_class_btns.items():
                _shown_key = _k
                if _k == "S" and self._class_filter == "AE":
                    _shown_key = "AE"
                elif _k == "V" and self._class_filter == "VE":
                    _shown_key = "VE"
                _n = len(beat_points) if _shown_key == "all" else _counts.get(_shown_key, 0)
                _b.setText(f"{_names.get(_shown_key, _shown_key)}  {_n}")
            xs, ys, classes, pts, rng, empty_text = plot_data(beat_points, self._class_filter)
            if xs:
                self._lorenz_canvas.set_data(xs, ys, x_range=rng, y_range=rng, beat_classes=classes,
                                             rr_points=pts)
            else:
                self._lorenz_canvas.set_data([], [], rr_points=[], empty_text=empty_text)
            # the RR / HR trend shows the same beats as the plot
            filtered_points = [(p[0], p[1], p[2]) for p in pts]
            rr_points = filtered_points
            plot_rr = []
        if beat_points is not None:
            pass      # plotted above
        elif len(plot_rr) >= 2:
            rr_x = plot_rr[:-1]
            rr_y = plot_rr[1:]
            plot_beat_classes = plot_classes[:-1]  # use the first beat's class for each point
            lo = float(np.percentile(plot_rr, 5))
            hi = float(np.percentile(plot_rr, 95))
            if hi - lo < 250:
                center = float(np.median(plot_rr))
                lo = center - 500.0
                hi = center + 500.0
            lo = max(0.0, lo - 50.0)
            hi = hi + 50.0
            self._lorenz_canvas.set_data(rr_x, rr_y, x_range=(lo, hi), y_range=(lo, hi), beat_classes=plot_beat_classes)
        else:
            self._lorenz_canvas.set_data([], [])
        if hasattr(self, "_rr_trend_full"):
            # the trend: the full recording's R-R (heart rate in HR mode, the
            # canvas's set_mode) in 1 min chunks on a 48 h axis -- every R-R
            # between two read beats of the saved beats (holter_lorenz.
            # RRTrendCanvas); the live chunks' R-Rs only while none are saved.
            # Not the class filter above: a trend is the whole rhythm (until
            # 2026-12-09 it followed the filter, and in HR mode dropped the
            # heart rates over the chunks' hr_max). _rr_trend_zoom is this
            # same canvas here.
            sd = getattr(self, '_lorenz_session_dir', None)
            got = None
            if sd and beat_points is not None:
                from ..lorenz_beats import saved_beat_classes
                got = saved_beat_classes(sd)
            start_epoch = _recording_start_time(sd) if sd else None
            if got is not None:
                self._rr_trend_full.set_beats(got[0], got[1], start_epoch)
            else:
                self._rr_trend_full.set_points([(t, rr) for t, rr, _cls in rr_points], start_epoch)
        self._update_overview_table(metrics_list, rr_n)
            
    def set_replay_frame(self, data, beat_annotations=None, start_sec=0.0):
        """Update all 12 lead strips and compute Lorenz from data when no RR metrics."""
        if data is None or data.shape[0] < 12:
            return

        self._current_replay_frame = data
        strip_len = int(max(1, getattr(self, "_strip_length_sec", 10.0)) * 500)
        if data.shape[1] > strip_len:
            data = data[:, -strip_len:]

        N = data.shape[1]
        x = np.linspace(0, N / 500.0, N) if N > 0 else []
        if N <= 0:
            return

        lead_names = ["I","II","III","aVR","aVL","aVF","V1","V2","V3","V4","V5","V6"]

        # Ensure data has 12 channels
        if data.shape[0] < 12:
            new_data = np.zeros((12, data.shape[1]), dtype=data.dtype)
            new_data[:data.shape[0], :] = data
            for i in range(data.shape[0], 12):
                new_data[i, :] = 2048.0
            data = new_data

        # --- Force mathematical derivation of augmented limb leads ---
        # Einthoven's Law dictates these leads are perfectly locked to I and II.
        # We unconditionally derive them to overwrite any floating hardware noise.
        I_lead = data[0]
        II_lead = data[1]
        
        data[2] = (II_lead - 2048.0) - (I_lead - 2048.0) + 2048.0  # III = II - I
        # User wants aVR mapped to 0 to -4096. We synthesize it inverted and centered at -2048.
        data[3] = -((I_lead - 2048.0) + (II_lead - 2048.0)) / 2.0 - 2048.0
        data[4] = (I_lead - 2048.0) - (II_lead - 2048.0) / 2.0 + 2048.0  # aVL = I - II/2
        data[5] = (II_lead - 2048.0) - (I_lead - 2048.0) / 2.0 + 2048.0  # aVF = II - I/2

        # --- Feed all 12 lead strips ---
        lead_strips = getattr(self, "_lead_strips", {})
        for idx, lead in enumerate(lead_names):
            if idx < data.shape[0] and lead in lead_strips:
                lead_strips[lead].set_data(x, data[idx].copy(), beat_annotations=beat_annotations, start_sec=start_sec)

        # Mini strip follows the selected lead from the dropdown
        if hasattr(self, "_mini_strip") and data.shape[0] > 0:
            lead_idx = max(0, min(int(getattr(self, "_selected_lead_idx", 1)), data.shape[0] - 1))
            selected_lead = self._lead_combo.currentText() if hasattr(self, "_lead_combo") else lead_names[lead_idx]
            self._mini_strip.set_data(x, data[lead_idx].copy(), beat_annotations=beat_annotations, start_sec=start_sec)
            try:
                self._mini_strip.lead_name = selected_lead
            except Exception:
                pass
            if hasattr(self, "_mini_lead_lbl"):
                self._mini_lead_lbl.setText(selected_lead)

        # Template thumbnails (use first 4 leads: I, II, III, aVR)
        for i, ts in enumerate(getattr(self, "_template_thumbs", [])):
            src = min(i, data.shape[0] - 1)
            center = N // 2
            w = min(220, max(80, N // 6))
            a = max(0, center - w // 2)
            b = min(N, center + w // 2)
            seg = data[src, a:b] if b > a else data[src, :]
            tx = np.linspace(0, len(seg) / 500.0, len(seg)) if len(seg) > 0 else []
            ts.set_data(tx, seg.copy() if len(seg) > 0 else data[src].copy())

        # --- On-the-fly Lorenz from data when Lorenz canvas has no data ---
        lorenz = getattr(self, "_lorenz_canvas", None)
        if lorenz is not None and (not lorenz._x):  # no RR data loaded from metrics
            self._compute_lorenz_from_signal(data, N)

    def _compute_lorenz_from_signal(self, data: np.ndarray, N: int):
        """Detect R-peaks in Lead II and populate the Lorenz scatter from the raw ECG data."""
        try:
            from scipy.signal import butter, filtfilt, find_peaks
            fs = 500.0
            lead_ii = np.asarray(data[1], dtype=float) if data.shape[0] > 1 else np.asarray(data[0], dtype=float)
            # Bandpass 5-20 Hz to isolate QRS
            nyq = fs / 2.0
            b, a = butter(2, [5.0 / nyq, 20.0 / nyq], btype='band')
            filtered = filtfilt(b, a, lead_ii)
            squared = filtered ** 2
            win = max(1, int(0.15 * fs))
            mwa = np.convolve(squared, np.ones(win) / win, mode='same')
            threshold = max(np.mean(mwa) * 0.5, 1e-6)
            min_dist = max(1, int(0.3 * fs))
            peaks, _ = find_peaks(mwa, height=threshold, distance=min_dist)
            if len(peaks) >= 3:
                rr_ms = np.diff(peaks) / fs * 1000.0
                rr_valid = [float(r) for r in rr_ms if 250 < r < 2500]
                if len(rr_valid) >= 2:
                    rr_x = rr_valid[:-1]
                    rr_y = rr_valid[1:]
                    self._lorenz_canvas.set_data(rr_x, rr_y)
                    # Only fill the trend chart from live signal if full-recording metrics haven't already populated it
                    if hasattr(self, "_rr_trend_full") and not getattr(self._rr_trend_full, '_points', []):
                        rr_points = [(i * 0.5, rr) for i, rr in enumerate(rr_valid)]
                        self._rr_trend_full.set_points(rr_points)
                        self._rr_trend_zoom.set_points(rr_points[-400:] if len(rr_points) > 400 else rr_points)
        except Exception:
            pass

    def apply_record_settings(self, settings: dict):
        """Apply lead gains and invert states from Record Settings to all lead strips."""
        # Persist so Full Disclosure dialog can read these settings when it opens
        self._last_record_settings = settings
        lead_gains = settings.get("lead_gains", {})
        lead_inverts = settings.get("lead_inverts", {})
        for lead, strip in self._lead_strips.items():
            if lead in lead_gains:
                # Map gain mm/mV (e.g. 5, 10, 20) to scaling factor (10 mm/mV is 1.0)
                g_val = lead_gains[lead]
                scale = float(g_val) / 10.0
                strip.set_gain(scale)
            if lead in lead_inverts:
                strip.set_invert(lead_inverts[lead])
        if hasattr(self, "_mini_strip"):
            selected_lead = self._lead_combo.currentText() if hasattr(self, "_lead_combo") else "II"
            if selected_lead in lead_gains:
                self._mini_strip.set_gain(float(lead_gains[selected_lead]) / 10.0)
            if selected_lead in lead_inverts:
                self._mini_strip.set_invert(lead_inverts[selected_lead])
        # Update toolbar Gain button text if uniform gain across leads
        if hasattr(self, "_tool_btns") and "Gain Settings" in self._tool_btns:
            g_vals = set(lead_gains.values()) if lead_gains else set()
            if len(g_vals) == 1:
                val = int(list(g_vals)[0])
                self._tool_btns["Gain Settings"].setText(f"Gain: {val}mm/mV")
                try:
                    from ecg.holter.theme import GAINS
                    if val in GAINS:
                        self._curr_gain_idx = GAINS.index(val)
                except Exception:
                    pass
            else:
                self._tool_btns["Gain Settings"].setText("Gain: 10mm/mV")
                self._curr_gain_idx = 1

    def _update_overview_table(self, metrics_list: list, rr_n: list):
        if not hasattr(self, "_overview_table"):
            return
        self._overview_args = (metrics_list, rr_n)
        summary_rows = self._compute_replay_overview(metrics_list, rr_n)
        self._overview_table.setRowCount(len(summary_rows))
        for r, (name, value) in enumerate(summary_rows):
            self._overview_table.setRowHeight(r, max(24, 18 * (str(value).count("\n") + 1) + 8))
            n_item = QTableWidgetItem(name)
            v_item = QTableWidgetItem(value)
            v_item.setToolTip(value)
            bg_col = QColor(UI_PANEL) if r % 2 == 0 else QColor(UI_PANEL_ALT)
            n_item.setBackground(bg_col)
            v_item.setBackground(bg_col)
            n_item.setForeground(QColor(UI_MUTED))
            v_item.setForeground(QColor(UI_TEXT))
            self._overview_table.setItem(r, 0, n_item)
            self._overview_table.setItem(r, 1, v_item)
            if name in _MULTILINE_ROWS and "\n" in str(value):
                # limb leads on one line, chest leads below; wrapped to the column
                self._overview_table.resizeRowToContents(r)
                self._overview_table.setRowHeight(r, max(self._overview_table.rowHeight(r), 24))

    def _fit_st_rows(self, *_args):
        """Size the multi-line rows (T wave, ST, QRS Axis, Axis Deviation;
        _MULTILINE_ROWS) to their wrapped text.
        Called after the rows are filled and whenever a column is resized
        (the Value column's width is only final once the table is laid out)."""
        table = self._overview_table
        for r in range(table.rowCount()):
            name_item, value_item = table.item(r, 0), table.item(r, 1)
            if name_item is None or value_item is None:
                continue
            if name_item.text() in _MULTILINE_ROWS and "\n" in value_item.text():
                table.resizeRowToContents(r)
                table.setRowHeight(r, max(table.rowHeight(r), 24))

    def _compute_replay_overview(self, metrics_list: list, rr_n: list) -> list:
        total_beats = len(rr_n)
        avg_hr = (60000.0 / float(np.mean(rr_n))) if rr_n else 0.0
        max_hr = (60000.0 / float(min(rr_n))) if rr_n else 0.0
        min_hr = (60000.0 / float(max(rr_n))) if rr_n else 0.0
        pauses = int(sum(1 for rr in rr_n if rr >= 2000))
        longest_rr = (max(rr_n) / 1000.0) if rr_n else 0.0
        ve = int(sum(1 for m in metrics_list if any("V" in str(a) for a in (m.get("arrhythmias", []) or []))))
        sve = int(sum(1 for m in metrics_list if any(("PAC" in str(a)) or ("SVE" in str(a)) for a in (m.get("arrhythmias", []) or []))))
        
        # Calculate percentages and durations
        total_chunks = len(metrics_list) if metrics_list else 1
        tachy_chunks = sum(1 for m in metrics_list if m.get('hr_mean', 0) > 100)
        brady_chunks = sum(1 for m in metrics_list if 0 < m.get('hr_mean', 0) < 60)
        af_chunks = sum(1 for m in metrics_list if any("AF" in str(a) for a in (m.get("arrhythmias", []) or [])))
        
        # Each chunk is roughly 4 seconds.
        chunk_dur = 4.0
        tachy_pct = (tachy_chunks / total_chunks) * 100.0
        brady_pct = (brady_chunks / total_chunks) * 100.0
        af_dur_str = f"{(af_chunks * chunk_dur) / 60.0:.1f} m"

        # The report's own numbers (report_generator.recording_stats, from the saved analyses)
        # where the recording has been analysed: total beats, Avg / Max / Min
        # HR, Longest RR, AF / Flutter, VE / SVE -- the same as OVERVIEW and
        # the report. The live 5 s chunks' values above only until then.
        stats = (getattr(self, '_summary', None) or {}).get('report_stats')
        if stats:
            total_beats = int(stats['total_beats'])
            hr = stats.get('hr')
            if hr:
                avg_hr, max_hr, min_hr = float(hr['avg']), float(hr['max']), float(hr['min'])
            if stats.get('longest_rr_ms'):
                longest_rr = float(stats['longest_rr_ms']) / 1000.0
            af = stats.get('af') or {}
            af_dur_str = f"{float(af.get('total_sec', 0.0)) / 60.0:.1f} m" if af.get('episodes') else "0.0 m"
            ve, sve = int(stats['ve_total']), int(stats['sve_total'])
            # pauses >= 2.0 s (detector beats); Tachy / Brady time (Full
            # Disclosure beat pairs, runs of >= 5 beats), as OVERVIEW
            pauses = len(stats.get('pauses') or [])
            tachy_pct = float((stats.get('tachy') or {}).get('pct', 0.0))
            brady_pct = float((stats.get('brady') or {}).get('pct', 0.0))

        # ST Elevation/Depression: the episodes ischemia_detection found on
        # the recording's own 12 leads (limb leads >= 1 mm, chest leads
        # >= 2 mm, any 2 leads of one group, >= 1 min). The old per-chunk
        # 'st_mv' stored in metrics.jsonl (one Lead II reading taken while
        # recording, never recomputed, seen reading up to 9 mV) is no longer
        # shown. "-" until the episodes have been calculated.
        # T wave: T Inversion and Tall T Wave episodes, system time, leads in mm
        t_wave_str = format_t_wave_summary((getattr(self, '_summary', None) or {}).get('t_episodes'), multiline=True,
                                           info=(getattr(self, '_summary', None) or {}).get('st_info'))
        # ST: event list, Full Disclosure screen mm (average/max per lead)
        st_episodes = (getattr(self, '_summary', None) or {}).get('st_episodes')
        st_info = (getattr(self, '_summary', None) or {}).get('st_info')
        st_elevation_str = format_st_summary(st_episodes, ST_ELEVATION, multiline=True, info=st_info)
        st_depression_str = format_st_summary(st_episodes, ST_DEPRESSION, multiline=True, info=st_info)

        return [
            # every beat (as OVERVIEW's "Total"); was "Total NNs", but the
            # count is all beats, not the NN intervals (the HRV tab's NNs)
            ("Total", str(total_beats)),
            ("AVG HR", f"{avg_hr:.0f} bpm"),
            ("Max HR", f"{max_hr:.0f} bpm"),
            ("Min HR", f"{min_hr:.0f} bpm"),
            ("Longest RR Interval", f"{longest_rr:.2f}s"),
            ("RRI (>=2.0s)", str(pauses)),
            ("During Tachy (>100)", f"{tachy_pct:.1f}%"),
            ("During Brady (<60)", f"{brady_pct:.1f}%"),
            ("AF Duration", af_dur_str),
            ("V Total", str(ve)),
            # R-on-T PVCs (ectopic_beats_detector.mark_r_on_t): count, first one's system time
            ("R-on-T PVC", (getattr(self, '_summary', None) or {}).get('r_on_t') or "-"),
            ("S Total", str(sve)),
            ("T wave", t_wave_str),
            ("ST Elevation", st_elevation_str),
            ("ST Depression", st_depression_str),
            # QRS axis (axis_detection, as OVERVIEW): dominant / range / time
            # outside Normal, and the deviation events; "-" until calculated
            ("QRS Axis", format_axis_summary((getattr(self, '_summary', None) or {}).get('qrs_axis'),
                                             multiline=True)),
            ("Axis Deviation", format_axis_events((getattr(self, '_summary', None) or {}).get('qrs_axis'),
                                                  multiline=True)),
        ]


#  "  "  Helper canvas widgets  "  "  "  "  "  "  "  "  "  "  "  "  "  "  "  "  "  "  "  "  "  "  "  "  "  "  "  "  "  "  "  "  "  "  "  "  "  "  "  "  "  "  "  "  "  "  "  "  "  "  "  "  "

