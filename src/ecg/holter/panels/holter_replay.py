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
from PyQt5.QtGui import QBrush, QColor, QFont, QPainter, QPainterPath, QPalette, QPen, QPixmap
from PyQt5.QtWidgets import (
    QApplication, QAbstractItemView, QBoxLayout, QButtonGroup, QComboBox, QDialog, QDoubleSpinBox, QFileDialog,
    QFrame, QGridLayout, QGroupBox, QHBoxLayout, QHeaderView, QLabel, QMenu, QMessageBox,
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
    _style_btn, _style_filter_btn, _table_style, _template_filter_key,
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
_CLASS_COLORS = {"all": "#2F80ED", "N": "#00D215", "S": "#FF3333", "V": "#FF9900", "VE": "#FF66CC", "AE": "#FF66CC", "JE": "#FF66CC", "J": "#FF66CC", "E": "#FF66CC", "P": "#00E5FF",
                 "AF": "#FFD700", "X": "#888888", "U": "#C878FF"}
# Accent of each summary tile: heart rate green, VE orange, SVE red, pauses
# amber, HRV blue, the rest neutral.
_KPI_ACCENTS = {"duration": "#8B9BB4", "total_beats": "#8B9BB4", "avg_hr": "#16C172", "max_hr": "#16C172",
                "min_hr": "#16C172", "pauses": "#F59E0B", "ve": "#FF9900", "sve": "#FF3333",
                "sdnn": "#4DA3FF", "rmssd": "#4DA3FF"}
# Seconds the 12 leads show at 25 mm/s for Time-whole / Time-share; the Paper
# speed button scales them (HolterReplayPanel._frame_seconds).
_TIME_SCOPE_SEC = {"whole": 10.0, "share": 3.6}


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


class _SquarePlotHost(QWidget):
    """Holds the REPLAY Lorenz plot and keeps its plot area square: the
    largest square the space allows, centred in it, so both axes have the
    same ms per pixel and the identity line runs at 45 degrees. LorenzCanvas
    draws the plot inside margins of 44 px left, 16 right, 16 top and 28
    bottom (holter_widgets.LorenzCanvas._paint_complete; the free-hand
    lasso's _dot_positions uses the same), so a square plot needs a canvas
    _EXTRA_W px wider than tall. Was: the canvas filled its card, e.g.
    650 x 312 px on a 1920 x 1080 screen, one RR(n) ms 2 times as wide as
    one RR(n+1) ms is tall. Lives here and not in holter_widgets.py: that
    file is part of the Full Disclosure beats cache's code fingerprint."""

    _EXTRA_W = (44 + 16) - (16 + 28)

    def __init__(self, canvas, parent=None):
        super().__init__(parent)
        self._canvas = canvas
        canvas.setParent(self)
        # LorenzCanvas asks for at least 200 x 180; the host sets its size now
        canvas.setMinimumSize(1, 1)
        canvas.show()
        self.setMinimumSize(60 + self._EXTRA_W, 60)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        w, h = self.width(), self.height()
        ch = max(1, min(h, w - self._EXTRA_W))
        cw = ch + self._EXTRA_W
        self._canvas.setGeometry((w - cw) // 2, (h - ch) // 2, cw, ch)


class _ClickTile(QFrame):
    """A summary tile; while set_clickable(True) a left click on it emits
    `clicked` (the hand cursor over it), otherwise the clicks go on to its
    parent as a plain QFrame's. Its labels let the mouse through (the tile
    gets the clicks and shows its tooltip)."""
    clicked = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._clickable = False

    def set_clickable(self, on: bool):
        self._clickable = bool(on)
        if self._clickable:
            self.setCursor(Qt.PointingHandCursor)
        else:
            self.unsetCursor()

    def mousePressEvent(self, event):
        if self._clickable and event.button() == Qt.LeftButton:
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event):
        if self._clickable and event.button() == Qt.LeftButton and self.rect().contains(event.pos()):
            self.clicked.emit()
            return
        super().mouseReleaseEvent(event)


class HolterReplayPanel(QWidget):
    playback_state_changed = pyqtSignal(bool)
    seek_requested = pyqtSignal(float)
    lead_changed   = pyqtSignal(int)
    section_requested = pyqtSignal(str)
    frame_received = pyqtSignal(object)
    # beats got another label from the Lorenz scatter's right-click menu,
    # saved (FreehandLorenzCanvas.beat_labels_saved; 2026-12-30) -- the main
    # window reads the beats again (holter_ui._on_lorenz_beat_labels_changed)
    beat_labels_changed = pyqtSignal()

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
        # where a click on a table row / tile takes the replay (_refresh_targets,
        # OVERVIEW's rule), each row's next one, the row names in table order
        self._targets, self._target_pos, self._overview_names = {}, {}, []
        self._frame_span = None         # (start, end) of the frame shown now, s
        self._frame_center = None       # its middle, s
        self._jump_center = None        # the frame's middle after the last row / tile click
        self._jump_text = None          # what that click shows (the 12-lead header, _update_frame_hint)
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
        # everything on a page in a scroll area: a scroll bar shows only when
        # the panel is shorter (or narrower) than the page can shrink to --
        # the window's own 900 x 620 minimum gives the panel 431 px, the
        # page needs about 530. Was: laid straight on the panel, the cards
        # drawn over each other there.
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        self._page_scroll = QScrollArea()
        self._page_scroll.setObjectName("rpPageScroll")
        self._page_scroll.setWidgetResizable(True)
        self._page_scroll.setFrameShape(QFrame.NoFrame)
        self._page_scroll.setFocusPolicy(Qt.NoFocus)
        self._page_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self._page_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self._page_scroll.viewport().setAutoFillBackground(False)
        self._page_scroll.verticalScrollBar().setStyleSheet(
            f"QScrollBar:vertical{{background:{UI_BG};width:10px;margin:0;border:none;}}"
            f"QScrollBar::handle:vertical{{background:{UI_BORDER};min-height:24px;border-radius:5px;margin:2px;}}"
            f"QScrollBar::add-line,QScrollBar::sub-line{{width:0;height:0;}}")
        self._page_scroll.horizontalScrollBar().setStyleSheet(
            f"QScrollBar:horizontal{{background:{UI_BG};height:10px;margin:0;border:none;}}"
            f"QScrollBar::handle:horizontal{{background:{UI_BORDER};min-width:24px;border-radius:5px;margin:2px;}}"
            f"QScrollBar::add-line,QScrollBar::sub-line{{width:0;height:0;}}")
        # the scroll bar coming or going changes the width the rows have
        self._page_scroll.verticalScrollBar().rangeChanged.connect(lambda *_: self._schedule_relayout())
        page = QWidget()
        self._page_scroll.setWidget(page)
        # the panel's own background (setWidget turned the page's default
        # light fill on: it showed between the rows); by name, so only the
        # page and none of the widgets on it
        page.setObjectName("replayPage")
        page.setAttribute(Qt.WA_StyledBackground, True)
        page.setStyleSheet(f"QWidget#replayPage{{background:{UI_BG};}}")
        outer.addWidget(self._page_scroll)
        layout = QVBoxLayout(page)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(8)
        self._main_layout = layout      # margins / spacing smaller on a short panel (_relayout)

        self._ribbon_buttons = {}

        self._rr_mode = "RR"
        self._time_scope = "whole"

        #  "  "  48-hour session summary bar (replaces the two RR trend canvases)  "  " 
        summary_frame = QFrame()
        summary_frame.setObjectName("rpSummaryCard")
        summary_frame.setStyleSheet(_card_style("QFrame#rpSummaryCard"))
        summary_frame.setMinimumHeight(76)
        # a grid: the ten tiles on one row, or on two of five when the panel
        # is too narrow for one (_relayout; was one row always, the
        # duration and "TOTAL BEATS" cut on a 1024 px screen)
        summary_layout = QGridLayout(summary_frame)
        summary_layout.setContentsMargins(10, 8, 10, 8)
        summary_layout.setHorizontalSpacing(8)
        summary_layout.setVerticalSpacing(6)
        self._summary_frame = summary_frame
        self._summary_grid = summary_layout
        self._summary_tiles = []        # (tile, its layout, title, value), in order
        self._summary_labels = {}
        self._summary_tile_by_key = {}  # key -> tile (Max HR / Min HR / Pauses clickable, _refresh_targets)
        self._tile_texts = {}           # key -> (value with its system time, without), _set_tile_times
        # one tile per figure, its accent by kind (_KPI_ACCENTS)
        for key, title in [("duration","Duration"),("total_beats","Total Beats"),("avg_hr","Avg HR"),("max_hr","Max HR"),("min_hr","Min HR"),("pauses","Pauses"),("ve","VE Beats"),("sve","SVE Beats"),("sdnn","SDNN"),("rmssd","rMSSD")]:
            tile = _ClickTile()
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
            for lbl in (t, v):
                lbl.setAttribute(Qt.WA_TransparentForMouseEvents, True)
            tile.clicked.connect(lambda k=key: self._on_tile_clicked(k))
            self._summary_labels[key] = v
            self._summary_tiles.append((tile, col, t, v))
            self._summary_tile_by_key[key] = tile
        self._tile_cols = 0
        self._reflow_tiles(len(self._summary_tiles))
        layout.addWidget(summary_frame)

        # the full recording's heart rate (RR / HR buttons) in 1 min chunks
        # on a 48 h axis (holter_lorenz.RRTrendCanvas)
        self._hr_trend_canvas = RRTrendCanvas(title="Heart Rate Trend (full recording)")
        # 126 px on a tall panel, down to 64 on a short one (_relayout)
        self._hr_trend_canvas.setFixedHeight(126)
        # as OVERVIEW's trend (2026-12-29, E99 (19)): a click shows that time
        # in the middle of the 12 leads (_on_trend_time_clicked), the white
        # line is where they are (set_replay_frame), the minute under the
        # mouse -- clock time, heart rate / R-R -- at the top right; a drag
        # or the mouse wheel zooms the time axis, "Reset zoom" shows the
        # whole 48 h again (set_zoomable, as OVERVIEW's; E99 (12))
        self._hr_trend_canvas.time_clicked.connect(self._on_trend_time_clicked)
        self._hr_trend_canvas.setCursor(Qt.PointingHandCursor)
        self._hr_trend_canvas.setToolTip("Click: show that time in the 12 leads\n"
                                         "Drag or mouse wheel: zoom the time axis")
        self._hr_trend_canvas.set_hover_readout(True)
        self._hr_trend_canvas.set_zoomable(True)
        layout.addWidget(self._hr_trend_canvas)
        # Keep these as dummy attrs so update_lorenz doesn't crash
        self._rr_trend_full = self._hr_trend_canvas
        self._rr_trend_zoom = self._hr_trend_canvas

        # Time-whole / Time-share / Goto Time ... TREND RR | HR: a row of its
        # own on a tall panel; on a short one at the right end of the Play
        # row, when they fit there (_relayout, _merge_time_row)
        self._time_row = QWidget()
        time_row = QHBoxLayout(self._time_row)
        time_row.setContentsMargins(0, 0, 0, 0)
        self._time_merged = False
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
        layout.addWidget(self._time_row)
        self._btn_time_whole.setToolTip("The 12 leads show 10 s at 25 mm/s (5 s at 50 mm/s, 20 s at 12.5 mm/s)")
        self._btn_time_share.setToolTip("The 12 leads show 3.6 s at 25 mm/s (1.8 s at 50 mm/s, 7.2 s at 12.5 mm/s)")
        self._btn_goto_time.setToolTip("Go to a clock time of the recording")
        self._btn_time_whole.clicked.connect(lambda: self._set_time_scope("whole"))
        self._btn_time_share.clicked.connect(lambda: self._set_time_scope("share"))
        self._btn_goto_time.clicked.connect(self._goto_time)
        self._btn_rr.clicked.connect(lambda: self._set_rr_mode("RR"))
        self._btn_hr.clicked.connect(lambda: self._set_rr_mode("HR"))
        self._set_time_scope("whole")
        self._set_rr_mode("RR")

        # Middle row: Lorenz card | 12-lead card | summary table card; on a
        # narrow panel Lorenz or table | 12-lead (_fit_top, _set_wide_mode)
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
        # head: the title; on a narrow panel the Lorenz | Summary switch in
        # its place, the two side cards sharing one column (_set_wide_mode)
        self._lorenz_head = QWidget()
        lh = QHBoxLayout(self._lorenz_head)
        lh.setContentsMargins(0, 0, 0, 0)
        lh.setSpacing(6)
        lorenz_ttl = QLabel("RR Scatter (Lorenz)")
        lorenz_ttl.setStyleSheet(_card_title_style())
        lh.addWidget(lorenz_ttl)
        self._lorenz_ttl = lorenz_ttl
        self._side_switch_l, self._side_btns_l = self._side_switch()
        lh.addWidget(self._side_switch_l)
        lh.addStretch()
        lw_l.addWidget(self._lorenz_head)
        self._lorenz_canvas = FreehandLorenzCanvas(parent=left_wrap)     # free-hand lasso selection (holter_lorenz)
        # right-click "Beat Attribute": the selected beats' labels saved with
        # the recording, as the HISTOGRAM tile menu (2026-12-30, the user:
        # "replay vale option me dena ye chiz / not in overview")
        self._lorenz_canvas.set_relabel_session_dir(lambda: getattr(self, '_lorenz_session_dir', None))
        self._lorenz_canvas.beat_labels_saved.connect(
            lambda _n: QTimer.singleShot(0, self.beat_labels_changed.emit))
        # the plot kept square (_SquarePlotHost); the filter buttons under it
        # on two rows, or beside it on four rows when the card is short
        # (_LORENZ_BTN_ROWS, _arrange_lorenz). Was: one row of eight, 604 px,
        # which held the card at 668 px on every screen
        self._lorenz_host = _SquarePlotHost(self._lorenz_canvas)
        self._lorenz_body = QBoxLayout(QBoxLayout.TopToBottom)
        self._lorenz_body.setContentsMargins(0, 0, 0, 0)
        self._lorenz_body.setSpacing(6)
        self._lorenz_body.addWidget(self._lorenz_host, 1)
        self._lorenz_grid_w = QWidget()
        lorenz_filter_grid = QGridLayout(self._lorenz_grid_w)
        lorenz_filter_grid.setSpacing(4)
        lorenz_filter_grid.setContentsMargins(0, 0, 0, 0)
        self._lorenz_grid = lorenz_filter_grid
        self._lorenz_class_btns = {}
        for key, lbl in [("all", "All"), ("N", "N"), ("P", "P"), ("AF", "AF"), ("X", "X"), ("U", "Unidentified")]:
            b = QPushButton(lbl)
            b.setCheckable(True)
            b.setToolTip(f"Show {lbl} beats" if key != "all" else "Show all beats")
            b.setFixedHeight(28)
            # never narrower than its text and count, wider to fill its cell
            b.setSizePolicy(QSizePolicy.Minimum, QSizePolicy.Fixed)
            b.setCursor(Qt.PointingHandCursor)
            if key != "all":
                b.setIcon(_dot_icon(_CLASS_COLORS.get(key, "#FFFFFF")))
            b.setStyleSheet(_class_filter_style(key == "all", _CLASS_COLORS.get(key, "#FFFFFF")))
            b.clicked.connect(lambda checked=False, k=key: self._set_lorenz_class_filter(k))
            self._lorenz_class_btns[key] = b

        # Keep supraventricular choices together: S = PAC/SVE and E = atrial
        # escape.  The saved E subtype remains available to the report.
        s_btn = QToolButton()
        s_btn.setText("S")
        s_btn.setToolButtonStyle(Qt.ToolButtonTextOnly)
        s_btn.setPopupMode(QToolButton.MenuButtonPopup)
        s_btn.setCheckable(True)
        # was setFixedSize(72, 28): a count like "S  1890" and the menu arrow did not fit 72 px
        s_btn.setFixedHeight(28)
        s_btn.setSizePolicy(QSizePolicy.Minimum, QSizePolicy.Fixed)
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
        # a click on the button itself: its first class (lorenz_beats.BUTTON_CLASSES)
        s_btn.clicked.connect(lambda _=False: self._set_lorenz_class_filter("S"))
        s_btn.setStyleSheet(_class_filter_style(False, _CLASS_COLORS.get("S", "#FFFFFF")).replace("QPushButton", "QToolButton"))
        self._lorenz_class_btns["S"] = s_btn

        # The junctional beats: premature (JP, the button's default) or
        # junctional escape (JE).
        j_btn = QToolButton()
        j_btn.setText("J")
        j_btn.setToolButtonStyle(Qt.ToolButtonTextOnly)
        j_btn.setPopupMode(QToolButton.MenuButtonPopup)
        j_btn.setCheckable(True)
        j_btn.setFixedHeight(28)
        j_btn.setSizePolicy(QSizePolicy.Minimum, QSizePolicy.Fixed)
        j_btn.setCursor(Qt.PointingHandCursor)
        j_btn.setToolTip("Junctional beats: premature (JP) or junctional escape (JE)")
        j_menu = QMenu(j_btn)
        j_menu.setStyleSheet(s_menu.styleSheet())
        j_menu.addAction("JP   Junctional premature").triggered.connect(
            lambda _=False: self._set_lorenz_class_filter("JP"))
        j_menu.addAction("JE   Junctional escape").triggered.connect(
            lambda _=False: self._set_lorenz_class_filter("JE"))
        j_btn.setMenu(j_menu)
        j_btn.clicked.connect(lambda _=False: self._set_lorenz_class_filter("JP"))
        j_btn.setStyleSheet(_class_filter_style(False, _CLASS_COLORS["J"]).replace("QPushButton", "QToolButton"))
        self._lorenz_class_btns["J"] = j_btn

        # Keep ventricular choices together: V = PVC/VE and E = escape.
        v_btn = QToolButton()
        v_btn.setText("V")
        v_btn.setToolButtonStyle(Qt.ToolButtonTextOnly)
        v_btn.setPopupMode(QToolButton.MenuButtonPopup)
        v_btn.setCheckable(True)
        v_btn.setFixedHeight(28)
        v_btn.setSizePolicy(QSizePolicy.Minimum, QSizePolicy.Fixed)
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
        self._lorenz_body.addWidget(self._lorenz_grid_w, 0, Qt.AlignVCenter)
        # takes the height a width-bound square leaves (_fit_top caps the host)
        self._lorenz_body.addStretch(0)
        lw_l.addLayout(self._lorenz_body, 1)
        self._lorenz_beside = None
        self._arrange_lorenz(False)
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
        self._ecg_title = ecg_ttl       # less padding on a short panel (_relayout)
        # the frame's system time on the right (_show_frame_time), as
        # OVERVIEW's 12-lead header; may shrink instead of widening the card,
        # and on a narrow card goes on to a second line before its times
        ecg_head = QHBoxLayout()
        ecg_head.setSpacing(10)
        self._frame_hint = QLabel("")
        self._frame_hint.setStyleSheet(f"color:{UI_MUTED};font-size:11px;background:transparent;border:none;")
        self._frame_hint.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self._frame_hint.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self._frame_hint.setMinimumWidth(0)
        self._frame_hint.setWordWrap(True)
        ecg_head.addWidget(ecg_ttl)
        ecg_head.addWidget(self._frame_hint, 1)
        ecg_right_layout.addLayout(ecg_head)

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
        ov_head = QWidget()
        oh = QHBoxLayout(ov_head)
        oh.setContentsMargins(0, 0, 0, 0)
        oh.setSpacing(6)
        ov_title = QLabel("Overview")
        ov_title.setStyleSheet(_card_title_style())
        oh.addWidget(ov_title)
        self._ov_title = ov_title
        self._side_switch_o, self._side_btns_o = self._side_switch()
        oh.addWidget(self._side_switch_o)
        oh.addStretch()
        ov_layout.addWidget(ov_head)

        self._overview_table = QTableWidget(0, 2)
        self._overview_table.setHorizontalHeaderLabels(["Name", "Value"])
        # The Name column its widest name but at most half the table, Value
        # the rest; long text goes down, line by line; when the card is too
        # narrow for even the longest single words the table scrolls
        # sideways instead of cutting them (_fit_overview_rows; the card is
        # at least 240 px since the layout fix, _TABLE_MIN_W).
        self._overview_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Fixed)
        self._overview_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.Fixed)
        self._overview_table.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self._overview_table.setWordWrap(True)
        # refit one event later: the new column width is only in place after the resize is done
        self._overview_table.horizontalHeader().sectionResized.connect(lambda *_: QTimer.singleShot(0, self._fit_overview_rows))
        # both columns fixed: a new table width alone resizes no column, so
        # the viewport's resize refits too (eventFilter)
        self._overview_table.viewport().installEventFilter(self)
        self._overview_table.verticalHeader().setVisible(False)
        self._overview_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self._overview_table.setSelectionMode(QAbstractItemView.NoSelection)
        self._overview_table.setFocusPolicy(Qt.NoFocus)
        # a row with a moment: a click shows it in the 12 leads, the hand
        # cursor over it (_on_overview_row_clicked, _refresh_targets)
        self._overview_table.cellClicked.connect(self._on_overview_row_clicked)
        self._overview_table.setMouseTracking(True)
        self._overview_table.cellEntered.connect(self._on_overview_row_hover)
        self._overview_table.setShowGrid(False)
        self._overview_table.horizontalHeader().setDefaultAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        self._overview_table.horizontalHeader().setFixedHeight(28)

        self._overview_table.setStyleSheet(_overview_table_style())
        ov_layout.addWidget(self._overview_table, 1)
        top_splitter.addWidget(ov_frame)
        # the widths are set from the panel's size (_fit_top): the 12-lead
        # card about two thirds, the side cards what is left. Was
        # setSizes([430, 980, 280]) with the Lorenz card held at 668 px,
        # the 12-lead card 24 % of a 1024 px screen. On a window resize
        # only the 12-lead card follows until _fit_top runs.
        top_splitter.setStretchFactor(0, 0)
        top_splitter.setStretchFactor(1, 1)
        top_splitter.setStretchFactor(2, 0)
        top_splitter.setSizes([340, 1000, 260])
        layout.addWidget(top_splitter, 2)
        self._top_splitter = top_splitter
        self._lorenz_card, self._ecg_card, self._ov_card = left_wrap, ecg_right, ov_frame
        self._wide_mode = None
        self._side_page = "lorenz"
        self._set_side_page("lorenz")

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

        self._ctrl_gap = QWidget()      # 22 px; none on a narrow panel (_relayout)
        self._ctrl_gap.setFixedWidth(22)
        ctrl_row.addWidget(self._ctrl_gap)

        ctrl_row.addStretch()
        layout.addLayout(ctrl_row)
        self._ctrl_row = ctrl_row       # the time row joins its right end on a short panel

        # Bottom toolbar (like reference image)
        toolbar = QFrame()
        toolbar.setObjectName("rpToolbar")
        toolbar.setStyleSheet(_card_style("QFrame#rpToolbar"))
        # a grid: the groups on one row, or the last one (DISPLAY) on a
        # second row when one row does not fit the panel (_wrap_toolbar)
        toolbar_layout = QGridLayout(toolbar)
        toolbar_layout.setContentsMargins(10, 6, 10, 6)
        toolbar_layout.setHorizontalSpacing(9)      # as the 5 + 4 px each side of a separator before
        toolbar_layout.setVerticalSpacing(6)
        self._toolbar_grid = toolbar_layout
        self._tool_groups = []          # (the separator before it or None, the group), in order
        self._tool_btns = {}
        self._tool_captions = []        # NAVIGATE / MEASURE / DISPLAY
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
            sep_line = None
            if g_index:
                sep_line = QFrame()
                sep_line.setFixedWidth(1)
                sep_line.setStyleSheet(f"background:{UI_BORDER};border:none;")
            group_w = QWidget()
            group_box = QVBoxLayout(group_w)
            group_box.setContentsMargins(0, 0, 0, 0)
            group_box.setSpacing(2)
            caption = QLabel(group_name)
            caption.setStyleSheet(f"color:{UI_MUTED};font-size:8px;font-weight:700;letter-spacing:1px;border:none;background:transparent;")
            group_box.addWidget(caption)
            self._tool_captions.append(caption)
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
            self._tool_groups.append((sep_line, group_w))
        self._tool_btns["Gain Settings"].setToolTip(
            "Cycle gain (5/10/20/40 mm/mV equivalent) to improve waveform visibility."
        )
        self._toolbar_filler = QWidget()     # keeps the buttons at their own width, left
        self._toolbar_filler.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        self._toolbar_two_rows = None
        self._wrap_toolbar(False)
        layout.addWidget(toolbar)
        self._tool_min_widths = tool_min_widths
        self._tool_button_style = tool_button_style
        self._fit_tool_buttons(False)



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
        # the stats table refits to its new width (_fit_overview_rows): its
        # columns are fixed, so a resize alone does not resize them
        if event.type() == QEvent.Resize and hasattr(self, '_overview_table') \
                and obj is self._overview_table.viewport():
            QTimer.singleShot(0, self._fit_overview_rows)
        if self._clear_magnifier_if_needed(event):
            return False
        return super().eventFilter(obj, event)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, "_magnifier_overlay") and self._magnifier_overlay is not None:
            self._magnifier_overlay.setGeometry(self.rect())
        self._schedule_relayout()

    def showEvent(self, event):
        super().showEvent(event)
        self._schedule_relayout()

    # -- the layout for the screen size (2026-12-29, E99) --------------------
    # A maximized window gives this panel about 1022 x 501 px on a
    # 1024 x 768 screen, 1364 x 501 on 1366 x 768, 1918 x 813 on
    # 1920 x 1080 and 2558 x 1173 on 2560 x 1440 (below about 560 px, e.g.
    # the window at its 900 x 620 minimum, the page scrolls). On a short panel the
    # summary tiles, the RR trend and the card titles get smaller, so the
    # 12-lead card keeps the height -- nothing is hidden (the user,
    # 2026-12-29: "sab chize jo hai vo rhni chaiye"); on a narrow one the tiles go to two rows
    # and the Lorenz plot and the summary table share one column, picked
    # with "Lorenz | Summary". Was: fixed sizes -- on a 768 px screen the
    # middle row 105 px high (not one lead row whole, the Lorenz card drawn
    # over the time row), on 1920 x 1080 8 of the 12 lead rows in view, on
    # 1024 px the 12-lead card 24 % of the width.
    # the RR trend's height (px) by the panel's height, in between on a line
    # (as LORENZ's _RR_TREND_H): 64 on 768 px screens, 76 on 1080, 126 on 1440
    _RR_TREND_H = ((500, 64), (820, 76), (1100, 126))
    _SHORT_H, _TALL_H = 820, 1100    # panel heights where the shrinking of the rest is full .. none
    _NARROW_W = 1200                 # below this panel width: less padding in the Play row and the toolbar
    _TABLE_MIN_W = 240               # the summary table card's narrowest width
    _ECG_SHARE = 0.62                # the side cards stay side by side only while the 12-lead card keeps this much
    # the Lorenz filter buttons' rows, (button, columns it takes): under the
    # plot, and beside it (True)
    _LORENZ_BTN_ROWS = {
        False: ((("all", 1), ("N", 1), ("P", 1), ("AF", 1), ("X", 1)),
                (("U", 2), ("S", 1), ("J", 1), ("V", 1))),
        True: ((("all", 1), ("N", 1), ("P", 1)),
               (("AF", 1), ("X", 2)),
               (("U", 3),),
               (("S", 1), ("J", 1), ("V", 1))),
    }

    def _schedule_relayout(self):
        """_relayout once, after the events now queued (one call for many resizes)."""
        if not getattr(self, '_relayout_pending', False):
            self._relayout_pending = True
            QTimer.singleShot(0, self._relayout)

    def _relayout(self):
        """Heights, rows and paddings for the panel's size; the side cards'
        widths follow once that is laid out (_fit_top)."""
        self._relayout_pending = False
        W, H = self.width(), self.height()
        if W < 200 or H < 200 or not hasattr(self, '_top_splitter'):
            return
        before = (getattr(self, '_compact', None), getattr(self, '_narrow', None), self._toolbar_two_rows,
                  self._tile_cols, self._time_merged)
        # 0 on a short panel (<= 820 px: 768 and 1080 px screens), 1 on a tall one (>= 1100 px)
        spare = max(0.0, min(1.0, (H - self._SHORT_H) / float(self._TALL_H - self._SHORT_H)))
        compact = spare < 0.5
        narrow = W < self._NARROW_W
        hs, ts = zip(*self._RR_TREND_H)
        self._hr_trend_canvas.setFixedHeight(int(round(float(np.interp(H, hs, ts)))))
        if compact != getattr(self, '_compact', None):
            self._compact = compact
            m = 6 if compact else 8
            self._main_layout.setContentsMargins(m, m, m, m)
            self._main_layout.setSpacing(m)
            self._style_tiles(compact)
            # the card titles: 2 px less padding above and below (were hidden: the
            # "Replay" title, and the toolbar's NAVIGATE / MEASURE / DISPLAY)
            title_style = _card_title_style()
            if compact:
                title_style = title_style.replace("padding:2px 8px;", "padding:0px 8px;")
            for ttl in (self._ecg_title, self._lorenz_ttl, self._ov_title):
                ttl.setStyleSheet(title_style)
        if narrow != getattr(self, '_narrow', None):
            self._narrow = narrow
            self._play_btn.setMinimumWidth(80 if narrow else 110)
            for b in self._speed_btns.values():
                b.setMinimumWidth(40 if narrow else 48)
            self._ctrl_gap.setFixedWidth(0 if narrow else 22)
            self._fit_tool_buttons(narrow)
        # the panel's width less the page's margins and the scroll bar when
        # it shows (not the page's own width: a row wider than the panel
        # widens the page)
        vbar = self._page_scroll.verticalScrollBar()
        room = W - (vbar.width() if vbar.isVisible() else 0) - 2 * self._main_layout.contentsMargins().left()
        # the toolbar: the last group on a second row when one row does not fit
        tg = self._toolbar_grid
        tm = tg.contentsMargins()
        k = len(self._tool_groups)
        need = (sum(self._hint_w(gw) for _s, gw in self._tool_groups) + (k - 1) * (1 + 2 * tg.horizontalSpacing())
                + tm.left() + tm.right())
        self._wrap_toolbar(need > room)
        # the tiles: one row when they all fit at their text's width, else two.
        # Max / Min HR and Pauses carry their system time (update_summary)
        # where the tiles still fit one row with it, or are on two rows anyway;
        # where one row fits only without it, they leave it out (their tooltip
        # and table row keep it) -- the times never take a row of their own
        # (1024 px: 1116 px with them, 943 without, 1010 of room).
        n = len(self._summary_tiles)
        g = self._summary_grid
        m = g.contentsMargins()
        tiles_w = lambda: (sum(self._hint_w(t[0]) for t in self._summary_tiles) + (n - 1) * g.horizontalSpacing()
                           + m.left() + m.right())
        self._set_tile_times(True)
        one_row = tiles_w() <= room
        if not one_row and self._tile_texts:
            self._set_tile_times(False)
            one_row = tiles_w() <= room
            if not one_row:
                self._set_tile_times(True)
        self._reflow_tiles(n if one_row else (n + 1) // 2)
        # the time row: into the Play row on a short panel when it fits there
        row = self._ctrl_row
        for i in range(row.count()):
            if row.itemAt(i).widget() is not None:
                self._hint_w(row.itemAt(i).widget())
        row.invalidate()
        extra = 0 if self._time_merged else self._hint_w(self._time_row) + row.spacing()
        self._merge_time_row(compact and row.sizeHint().width() + extra <= room)
        if (self._compact, self._narrow, self._toolbar_two_rows, self._tile_cols, self._time_merged) != before:
            # once more after the changed rows are laid out: some widths
            # above were measured before the new paddings took effect
            self._schedule_relayout()
        QTimer.singleShot(0, self._fit_top)

    @staticmethod
    def _hint_w(widget):
        """The width `widget` asks for now: its layouts redone first, so a
        padding or minimum just changed counts (the cached size is from
        before it until Qt lays the widget out again)."""
        lay = widget.layout()
        if lay is not None:
            lay.invalidate()
            lay.activate()
        return widget.sizeHint().width()

    def _style_tiles(self, compact):
        """Summary tiles smaller on a short panel: value 14 px (was 16), less padding."""
        self._summary_frame.setMinimumHeight(0 if compact else 76)
        pad = 4 if compact else 8
        self._summary_grid.setContentsMargins(10, pad, 10, pad)
        for tile, col, t, v in self._summary_tiles:
            if compact:
                col.setContentsMargins(10, 3, 8, 3)
            else:
                col.setContentsMargins(12, 6, 10, 6)
            v.setStyleSheet(f"color:{UI_TEXT};font-size:{14 if compact else 16}px;font-weight:700;"
                            f"border:none;background:transparent;")

    def _set_tile_times(self, on: bool):
        """The tiles with a system time (_tile_texts: key -> (with it,
        without it)) show it (`on`) or not."""
        for key, (full, short) in self._tile_texts.items():
            lbl = self._summary_labels.get(key)
            text = full if on else short
            if lbl is not None and lbl.text() != text:
                lbl.setText(text)

    def _reflow_tiles(self, cols):
        """The summary tiles on rows of `cols`, in their order."""
        if cols == self._tile_cols:
            return
        self._tile_cols = cols
        g = self._summary_grid
        for tile, *_ in self._summary_tiles:
            g.removeWidget(tile)
        for i, (tile, *_) in enumerate(self._summary_tiles):
            g.addWidget(tile, i // cols, i % cols)
        for c in range(len(self._summary_tiles)):
            g.setColumnStretch(c, 1 if c < cols else 0)

    def _merge_time_row(self, merge):
        """The time row (Time-whole / Time-share / Goto Time, TREND RR | HR)
        at the right end of the Play row (merge) or on its own row under the
        RR trend."""
        if merge == self._time_merged:
            return
        self._time_merged = merge
        bar = self._time_row
        if merge:
            self._main_layout.removeWidget(bar)
            bar.setSizePolicy(QSizePolicy.Maximum, QSizePolicy.Preferred)    # no wider than its buttons
            self._ctrl_row.addWidget(bar)
        else:
            self._ctrl_row.removeWidget(bar)
            bar.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Preferred)
            self._main_layout.insertWidget(self._main_layout.indexOf(self._hr_trend_canvas) + 1, bar)

    def _fit_tool_buttons(self, narrow):
        """Each toolbar button at least as wide as its text (was a fixed
        minimum: "Gain: 10mm/mV" cut, 110 < 115 px, on a 1024 px screen); on
        a narrow panel less padding and no fixed minimum, so all eight fit."""
        style = self._tool_button_style
        if narrow:
            style = style.replace("padding: 5px 11px;", "padding: 5px 7px;")
        for name, b in self._tool_btns.items():
            b.setStyleSheet(style)
            b.setMinimumWidth(0)
            floor = 0 if narrow else self._tool_min_widths.get(name, 110)
            b.setMinimumWidth(max(floor, b.sizeHint().width()))

    def _wrap_toolbar(self, two_rows):
        """The toolbar's groups on one row, separated by a line, or the last
        (DISPLAY) alone on a second row (`two_rows`)."""
        if two_rows == self._toolbar_two_rows:
            return
        self._toolbar_two_rows = two_rows
        g = self._toolbar_grid
        for sep, gw in self._tool_groups:
            if sep is not None:
                g.removeWidget(sep)
            g.removeWidget(gw)
        g.removeWidget(self._toolbar_filler)
        n = len(self._tool_groups)
        col = 0
        for i, (sep, gw) in enumerate(self._tool_groups):
            if two_rows and i == n - 1:
                if sep is not None:
                    sep.hide()
                g.addWidget(gw, 1, 0, 1, 2 * n - 1, Qt.AlignLeft)
                continue
            if sep is not None:
                sep.show()
                g.addWidget(sep, 0, col)
                col += 1
            g.addWidget(gw, 0, col)
            col += 1
        g.addWidget(self._toolbar_filler, 0, 2 * n - 1)

    def _on_trend_time_clicked(self, t):
        """The RR trend clicked at `t` s (holter_lorenz.RRTrendCanvas.
        time_clicked): the replay there, `t` in the middle of the 12 leads --
        the seek half a frame before it, the replay's window starts at the
        position (as OVERVIEW's _go_to)."""
        self.seek_requested.emit(max(0.0, float(t) - float(self._strip_length_sec) / 2.0))

    def _side_switch(self):
        """A "Lorenz | Summary" switch: on a narrow panel the Lorenz card
        and the summary table share one column and this picks the one shown
        (_set_side_page). One in each card's head, kept alike; hidden while
        the cards are side by side."""
        bl, bs = QPushButton("Lorenz"), QPushButton("Summary")
        for b in (bl, bs):
            b.setFixedHeight(24)
        bl.setToolTip("Show the RR scatter (Lorenz) in this column")
        bs.setToolTip("Show the summary table in this column")
        bl.clicked.connect(lambda _=False: self._set_side_page("lorenz"))
        bs.clicked.connect(lambda _=False: self._set_side_page("summary"))
        frame = _seg_group([bl, bs])
        frame.hide()
        return frame, (bl, bs)

    def _set_side_page(self, page):
        """Which side card the shared column shows on a narrow panel: "lorenz" or "summary"."""
        self._side_page = page
        for bl, bs in (self._side_btns_l, self._side_btns_o):
            bl.setStyleSheet(_seg_style(page == "lorenz"))
            bs.setStyleSheet(_seg_style(page == "summary"))
        if self._wide_mode is False:
            self._lorenz_card.setVisible(page == "lorenz")
            self._ov_card.setVisible(page == "summary")
            QTimer.singleShot(0, self._fit_top)

    def _set_wide_mode(self, wide):
        """Side by side (wide: Lorenz | 12-lead | table) or one shared side
        column (Lorenz or table | 12-lead) with the switch in its head."""
        if wide == self._wide_mode:
            return
        self._wide_mode = wide
        self._top_splitter.insertWidget(2 if wide else 1, self._ov_card)
        self._lorenz_ttl.setVisible(wide)
        self._ov_title.setVisible(wide)
        self._side_switch_l.setVisible(not wide)
        self._side_switch_o.setVisible(not wide)
        if wide:
            self._lorenz_card.show()
            self._ov_card.show()
        else:
            self._set_side_page(self._side_page)

    def _arrange_lorenz(self, beside):
        """The filter buttons under the plot, two rows, or beside it
        (`beside`), four rows (_LORENZ_BTN_ROWS)."""
        if beside == self._lorenz_beside:
            return
        self._lorenz_beside = beside
        self._lorenz_body.setDirection(QBoxLayout.LeftToRight if beside else QBoxLayout.TopToBottom)
        rows = self._LORENZ_BTN_ROWS[bool(beside)]
        g = self._lorenz_grid
        for b in self._lorenz_class_btns.values():
            g.removeWidget(b)
        for r, row in enumerate(rows):
            c = 0
            for key, span in row:
                g.addWidget(self._lorenz_class_btns[key], r, c, 1, span)
                c += span
        cols = sum(span for _key, span in rows[0])
        for c in range(5):
            g.setColumnStretch(c, 1 if c < cols else 0)

    def _lorenz_btns_size(self, beside):
        """(width, height) px the filter buttons need under the plot or
        beside it: each column as wide as its widest one-column button, a
        wider one's missing width shared over its columns."""
        rows = self._LORENZ_BTN_ROWS[bool(beside)]
        g = self._lorenz_grid
        gw, gh = g.horizontalSpacing(), g.verticalSpacing()
        hint = {k: b.sizeHint() for k, b in self._lorenz_class_btns.items()}
        cols = [0] * sum(span for _key, span in rows[0])
        for spanning in (False, True):
            for row in rows:
                c = 0
                for key, span in row:
                    if (span > 1) == spanning:
                        lack = hint[key].width() - sum(cols[c:c + span]) - (span - 1) * gw
                        for k in range(c, c + span):
                            cols[k] += max(0, -(-lack // span))
                    c += span
        bh = max(h.height() for h in hint.values())
        return sum(cols) + (len(cols) - 1) * gw, len(rows) * bh + (len(rows) - 1) * gh

    def _fit_top(self):
        """The middle row's widths. The 12-lead card first: the side cards
        side by side only while it keeps _ECG_SHARE of the width, else one
        shared side column. The Lorenz card just wide enough for its square
        plot at the card's height and its buttons (under the plot, or beside
        it when that gives the bigger plot), within a third of the width
        less the table (side by side) or 36 % (shared column)."""
        sp = self._top_splitter
        self._main_layout.activate()
        W, Hs = sp.width(), sp.height()
        if W < 200 or Hs < 40:
            return
        hw = sp.handleWidth()
        under_w, under_h = self._lorenz_btns_size(False)      # buttons under the plot
        side_w, side_h = self._lorenz_btns_size(True)         # beside it
        lay = self._lorenz_card.layout()
        m = lay.contentsMargins()
        pad_w = m.left() + m.right() + 2          # + the card's 1 px border each side
        min_lorenz = under_w + pad_w
        wide = min_lorenz + self._TABLE_MIN_W + 2 * hw <= (1.0 - self._ECG_SHARE) * W
        self._set_wide_mode(wide)
        if wide:
            table_w = int(max(self._TABLE_MIN_W, min(340, 0.13 * W)))
            budget = max(min_lorenz, int(W / 3.0) - table_w)
        else:
            table_w = 0
            budget = max(min_lorenz, self._TABLE_MIN_W, int(0.36 * W))
        ih = Hs - (m.top() + m.bottom() + 2) - self._lorenz_head.sizeHint().height() - lay.spacing()
        bsp = self._lorenz_body.spacing()
        ex = _SquarePlotHost._EXTRA_W
        # the canvas height each arrangement gives
        below = min(ih - under_h - bsp, budget - pad_w - ex)
        beside = min(ih, budget - pad_w - side_w - bsp - ex) if ih >= side_h else -1
        use_beside = beside > below
        ch = max(1, beside if use_beside else below)
        if use_beside:
            lorenz_w = ch + ex + bsp + side_w + pad_w
        else:
            lorenz_w = max(min_lorenz, ch + ex + pad_w)
        lorenz_w = min(lorenz_w, budget)
        self._arrange_lorenz(use_beside)
        if wide:
            sizes = [lorenz_w, max(1, W - lorenz_w - table_w - 2 * hw), table_w]
        else:
            side = max(lorenz_w, self._TABLE_MIN_W)
            sizes = [side, side, max(1, W - side - hw)]      # one of the first two is hidden
        # buttons under the plot: the plot no taller than the card's width
        # allows, so the buttons sit right under it and any height left over
        # goes to the bottom of the card (was: the plot centred, gaps above
        # and below it on a wide screen)
        host_max = 16777215 if use_beside else max(self._lorenz_host.minimumHeight(), sizes[0] - pad_w - ex)
        self._lorenz_host.setMaximumHeight(host_max)
        sp.setSizes(sizes)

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
        """Time-whole / Time-share: the 12 leads' frame 10 s / 3.6 s at
        25 mm/s, scaled by the paper speed (_frame_seconds)."""
        self._time_scope = scope
        self._btn_time_whole.setStyleSheet(_seg_style(scope == "whole"))
        self._btn_time_share.setStyleSheet(_seg_style(scope == "share"))
        self._apply_frame_length()

    def _paper_speed(self) -> float:
        """The Paper speed button's mm/s (PAPER_SPEEDS, 25 until clicked;
        HolterToolHandlers.handle_paper_speed steps _curr_speed_idx)."""
        idx = int(getattr(self, '_curr_speed_idx', 1))
        return float(PAPER_SPEEDS[idx % len(PAPER_SPEEDS)])

    def _frame_seconds(self) -> float:
        """How many seconds the 12 leads show: Time-whole 10 s / Time-share
        3.6 s at 25 mm/s (_TIME_SCOPE_SEC), half at 50 mm/s, twice at
        12.5 mm/s -- the two buttons together. Until 2026-12-30 each set the
        length on its own: after 50 mm/s (5 s), Time-whole showed 10 s again
        with the button still at 50 mm/s."""
        base = _TIME_SCOPE_SEC.get(getattr(self, '_time_scope', 'whole'), 10.0)
        return base * 25.0 / self._paper_speed()

    def _apply_frame_length(self):
        """The 12 leads' frame to _frame_seconds() and the replay reloaded at
        its position: seek_requested, so holter_ui seeks with this length and
        sends the frame, with its start, to every tab (was the replay
        engine's seek alone: only this tab's strips, with no start).
        Time-whole / Time-share and the Paper speed button call it."""
        self._strip_length_sec = self._frame_seconds()
        eng = getattr(self, '_replay_engine', None)
        if eng is None:
            return
        try:
            eng.set_window_length(self._strip_length_sec)
        except Exception:
            pass
        self.seek_requested.emit(float(eng.current_position()))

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
        """Goto Time: a clock time of the recording (the system time the
        screens show; on a recording of 24 h or more also its day, D1, D2,
        ...), in the dialog Full Disclosure's Go to Time uses
        (holter_full_disclosure.ask_recording_clock_time): it opens on the
        frame now on screen and does not take a time outside the recording.
        The frame then starts at that second, as Full Disclosure's (near the
        end it holds it). Until 2026-12-30 this tab's own box read HH:MM:SS
        as the time from the start: the clock time 12:34:03 sent the
        recording 2026-12-23 12:22:57 to its end, and the "MM:SS" its error
        message offered was refused."""
        from ..holter_full_disclosure import ask_recording_clock_time
        eng = getattr(self, '_replay_engine', None)
        dur = float(getattr(eng, 'duration_sec', 0.0) or self.duration_sec or 0.0)
        now = 0.0
        if eng is not None:
            try:
                now = float(eng.window_start(self._strip_length_sec))
            except Exception:
                now = 0.0
        offset = ask_recording_clock_time(self, self._clock_start(), dur, now)
        if offset is not None:
            self.seek_requested.emit(float(offset))

    def _clock_start(self):
        """The recording's start (epoch s) for the system times, or None: the
        replay file's start time (Full Disclosure's), else
        recording_index.json's (_recording_start_time) -- the same value."""
        eng = getattr(self, '_replay_engine', None)
        try:
            t0 = float(getattr(getattr(eng, '_reader', None), 'start_time', 0.0) or 0.0)
        except (TypeError, ValueError):
            t0 = 0.0
        if t0 > 1e9:
            return t0
        sd = getattr(self, '_lorenz_session_dir', None)
        t0 = _recording_start_time(sd) if sd else None
        try:
            return float(t0) if t0 and float(t0) > 1e9 else None
        except (TypeError, ValueError):
            return None

    def _clock_text(self, sec) -> str:
        """System time HH:MM:SS of `sec` s into the recording, "D2 " before it
        on the recording's second date (D3, ...), as the trend's day labels
        and Go to Time's days; the time from the start when the recording's
        start is not known."""
        t0 = self._clock_start()
        if t0 is None:
            return _sec_to_hms(max(0.0, float(sec)))
        dt = datetime.fromtimestamp(t0 + float(sec))
        day = (dt.date() - datetime.fromtimestamp(t0).date()).days
        return (f"D{day + 1} " if day > 0 else "") + dt.strftime('%H:%M:%S')

    def _show_frame_time(self, start_sec: float, end_sec: float):
        """The frame now on screen, `start_sec`..`end_sec` s, for the 12-lead
        card's title row (_update_frame_hint); a frame elsewhere than the one
        a row / tile click went to drops the click's text, as OVERVIEW's."""
        self._frame_span = (float(start_sec), float(end_sec))
        self._frame_center = (float(start_sec) + float(end_sec)) / 2.0
        if self._jump_center is not None and abs(self._frame_center - self._jump_center) > 0.5:
            self._jump_center = self._jump_text = None
        self._update_frame_hint()

    def _update_frame_hint(self):
        """The 12-lead card's title row: after a row / tile click what it
        shows first ("Max HR 200 bpm \u00b7 12:32:44"), then the frame's system
        time ("12-lead frame 12:34:03 - 12:34:13"), as OVERVIEW's header.
        Each part keeps together (no-break spaces, a word joiner after a
        dash); a narrow card wraps at the " \u00b7 " between them or before the
        frame's times."""
        keep = lambda p: p.replace(" ", "\u00a0").replace("-", "-\u2060").replace("\u2013", "\u2013\u2060")
        parts = []
        if self._jump_text:
            parts.append(keep(self._jump_text))
        if self._frame_span is not None:
            a, b = self._frame_span
            parts.append("12-lead\u00a0frame " + keep(f"{self._clock_text(a)} \u2013 {self._clock_text(b)}"))
        self._frame_hint.setText("  \u00b7  ".join(parts))

    # -- the table rows and the tiles as a way into the ECG (2026-12-30, the
    # user: "make table rows and tiles clickable like overview and system
    # time accordingly", "jitna replay me table me options h naa vahi rhna";
    # E100 (7) + (8)) ---------------------------------------------------------
    @staticmethod
    def _target_key(row_name: str) -> str:
        """The OVERVIEW target a REPLAY row name stands for (the same row
        under another name here)."""
        return {"Longest RR Interval": "Longest RR"}.get(row_name, row_name)

    def _tile_targets(self) -> dict:
        """{tile key: OVERVIEW target}: the tiles a click does something on."""
        from ..report_generator import limit_row_names
        return {"max_hr": "Max HR", "min_hr": "Min HR", "pauses": limit_row_names()[2]}

    @staticmethod
    def _click_hint(n_targets: int, longest: bool = False) -> str:
        """The tooltip's click line, as OVERVIEW's rows."""
        if not n_targets:
            return ""
        if n_targets == 1:
            return "\n\nClick: show it in the 12 leads"
        if longest:
            return (f"\n\nClick: show the longest of {n_targets} in the 12 leads; "
                    "click again for the next longest")
        return f"\n\nClick: show the first of {n_targets} in the 12 leads; click again for the next"

    def _refresh_targets(self):
        """Where a click on each table row / tile takes the replay: OVERVIEW's
        targets (HolterExpertReviewPanel._build_targets, from the same data
        as the values -- report_generator.recording_stats, the saved beats,
        the ST / T / axis episodes). Clickable as there: Max / Min HR, Longest
        RR, the pauses (longest first), the AF / AFL episodes, the R-on-T
        PVCs, the T wave / ST / axis deviation episodes; not Total, AVG HR,
        Tachycardia / Bradycardia time, V Total, S Total (the user had those
        made non-clickable on OVERVIEW, 2026-12-29), QRS Axis, nor Duration,
        Total Beats, Avg HR, VE / SVE Beats, SDNN, rMSSD among the tiles. A
        row whose list changed starts again at its first."""
        from .holter_overview import HolterExpertReviewPanel
        summary = getattr(self, '_summary', None) or {}
        stats = summary.get('report_stats')
        sd = getattr(self, '_lorenz_session_dir', None)
        got = None
        if stats and sd:
            from ..lorenz_beats import saved_beat_classes
            got = saved_beat_classes(sd)
        try:
            targets = HolterExpertReviewPanel._build_targets(summary, stats, got, self._clock_start())
        except Exception as e:
            print(f"[Replay] click targets unavailable: {e}")
            targets = {}
        self._target_pos = {k: p for k, p in self._target_pos.items() if targets.get(k) == self._targets.get(k)}
        self._targets = targets
        pause_key = self._tile_targets()["pauses"]
        for key, name in self._tile_targets().items():
            tile = self._summary_tile_by_key.get(key)
            if tile is None:
                continue
            got_t = targets.get(name) or []
            tile.set_clickable(bool(got_t))
            tile.setToolTip((got_t[0][1] + self._click_hint(len(got_t), longest=name == pause_key)) if got_t else "")

    def _go_to(self, t, text):
        """The replay to `t` s in the middle of the 12 leads (the seek half a
        frame before it: the replay's window starts at the position), `text`
        first in the 12-lead header until the frame moves -- as OVERVIEW's
        _go_to. The RR trend's line goes to the frame's middle
        (set_replay_frame)."""
        self._jump_center = self._jump_text = None
        self.seek_requested.emit(max(0.0, float(t) - float(self._strip_length_sec) / 2.0))
        # the frame the seek just drew -- near the start / end of the recording
        # the replay may put it off `t`
        self._jump_center = self._frame_center if self._frame_center is not None else float(t)
        self._jump_text = text
        self._update_frame_hint()

    def _go_to_target(self, name: str):
        """The target `name`'s moment, or its next event (one per click, after
        the last the first again); a table row and its tile share the turn."""
        targets = self._targets.get(name)
        if not targets:
            return
        k = (self._target_pos.get(name, -1) + 1) % len(targets)
        self._target_pos[name] = k
        t, text = targets[k]
        self._go_to(t, text if len(targets) == 1 else f"{text}  ({k + 1} / {len(targets)})")

    def _on_overview_row_clicked(self, row, _col):
        """A table row clicked: its moment, or its next event."""
        if 0 <= row < len(self._overview_names):
            self._go_to_target(self._target_key(self._overview_names[row]))

    def _on_overview_row_hover(self, row, _col):
        """The hand cursor over a row a click does something on."""
        name = self._overview_names[row] if 0 <= row < len(self._overview_names) else None
        self._overview_table.viewport().setCursor(
            Qt.PointingHandCursor if name and self._targets.get(self._target_key(name)) else Qt.ArrowCursor)

    def _on_tile_clicked(self, key: str):
        """A tile clicked (Max HR / Min HR / Pauses): as its table row."""
        name = self._tile_targets().get(key)
        if name:
            self._go_to_target(name)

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
            # Max / Min HR and Pauses: their system time after the value,
            # smaller and muted (2026-12-30; a click goes there, _refresh_targets)
            from ..report_generator import longest_pause, stats_clock

            def at(text, t):
                return (f"{text} <span style=\"font-size:11px;font-weight:600;color:{UI_MUTED};\">{t}</span>"
                        if t else text)
            pz = list(stats.get('pauses') or []) if stats else []
            lp = longest_pause(pz) if pz else None
            set_lbl("total_beats", stats['total_beats'] if stats else summary.get('total_beats', 0))
            set_lbl("avg_hr", f"{hr['avg']:.0f} bpm" if hr else f"{summary.get('avg_hr', 0)} bpm")
            self._tile_texts = {}           # key -> (with the time, without), _relayout picks

            def set_timed(key, text, t):
                set_lbl(key, at(text, t))
                if t:
                    self._tile_texts[key] = (at(text, t), text)
            if hr:
                set_timed("max_hr", f"{hr['max']:.0f} bpm", stats_clock(stats, hr.get('max_t')))
                set_timed("min_hr", f"{hr['min']:.0f} bpm", stats_clock(stats, hr.get('min_t')))
            else:
                set_lbl("max_hr", f"{summary.get('max_hr', 0)} bpm")
                set_lbl("min_hr", f"{summary.get('min_hr', 0)} bpm")
            if stats:
                lp_t = stats_clock(stats, lp[0]) if lp else ''
                set_timed("pauses", str(len(pz)), f"longest {lp_t}" if lp_t else "")
            else:
                set_lbl("pauses", summary.get('pauses', 0))
            set_lbl("ve", stats['ve_total'] if stats else summary.get('ve_beats', 0))
            set_lbl("sve", stats['sve_total'] if stats else summary.get('sve_beats', 0))
            set_lbl("sdnn", f"{summary.get('sdnn', 0)} ms")
            set_lbl("rmssd", f"{summary.get('rmssd', 0)} ms")
            self._schedule_relayout()       # the tiles may need two rows for the new values
        # ST episodes arrive through the summary; redraw the overview table
        # with the metrics it was last drawn from (the click targets with it).
        if getattr(self, '_overview_args', None) is not None:
            self._update_overview_table(*self._overview_args)
        else:
            self._refresh_targets()

    def _slider_sec_to_value(self, seconds: float) -> int:
        units = max(1, int(getattr(self, "_slider_units_per_sec", 100)))
        return int(round(max(0.0, float(seconds)) * units))

    def _slider_value_to_sec(self, value: int) -> float:
        units = max(1, int(getattr(self, "_slider_units_per_sec", 100)))
        return max(0.0, float(value) / float(units))

    def set_replay_engine(self, engine):
        self._replay_engine = engine
        self._slider.setRange(0, self._slider_sec_to_value(engine.duration_sec))
        # the slider's ends in system time: the recording's start on the left,
        # the replay's position on the right (_on_slider, _on_position_update)
        self._time_start_label.setText(self._clock_text(0.0))
        self._pos_label.setText(self._clock_text(engine.current_position()))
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
        # system time (_clock_text; was the time from the start, "00:11:05")
        self._pos_label.setText(self._clock_text(sec))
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
        self._pos_label.setText(self._clock_text(current_sec))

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
        from ..lorenz_beats import button_class
        if not any(button_class(k, key) == key for k in self._lorenz_class_btns):
            key = "all"
        self._class_filter = key
        for btn_key, btn in self._lorenz_class_btns.items():
            is_active = button_class(btn_key, key) == key
            btn.setChecked(is_active)
            style = _class_filter_style(is_active, _CLASS_COLORS.get(btn_key, "#FFFFFF"))
            if isinstance(btn, QToolButton):
                style = style.replace("QPushButton", "QToolButton")
            btn.setStyleSheet(style)
        if self._last_metrics_list:
            self.update_lorenz(self._last_metrics_list)

    def update_lorenz(self, metrics_list: list, session_dir: str = None):
        """Update the Lorenz/scatter plot. Points and their classes come from
        the recording's saved PVC / PAC beats and auto segments
        (lorenz_beats: one point per beat, paired with the real next beat,
        classes N / S / V / P / AF / X / U, the junctional premature JP and
        the escapes VE / AE / JE); the live chunks' RRs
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
            from ..lorenz_beats import BUTTON_NAMES as _names, button_class, class_counts
            _counts = class_counts(beat_points)
            for _k, _b in self._lorenz_class_btns.items():
                _shown_key = button_class(_k, self._class_filter)
                _n = len(beat_points) if _shown_key == "all" else _counts.get(_shown_key, 0)
                _b.setText(f"{_names.get(_shown_key, _shown_key)}  {_n}")
            self._schedule_relayout()       # the buttons' widths changed with their counts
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
        # the RR trend's line at the frame's middle, where the 12 leads are
        # (as OVERVIEW's), and the frame's system time in the card's title
        # row (_show_frame_time): from the replay engine, the frames that
        # arrive while playing carry no start (here, in the window's thread)
        eng = getattr(self, '_replay_engine', None)
        if eng is not None and hasattr(eng, 'window_start'):
            try:
                frame_start = float(eng.window_start(N / 500.0))
                self._hr_trend_canvas.set_cursor(frame_start + N / 1000.0)
                self._show_frame_time(frame_start, frame_start + N / 500.0)
            except Exception:
                pass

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
        self._refresh_targets()
        summary_rows = self._compute_replay_overview(metrics_list, rr_n)
        self._overview_names = [name for name, _value in summary_rows]
        from ..report_generator import limit_row_names
        pause_row = limit_row_names()[2]
        self._overview_table.setRowCount(len(summary_rows))
        for r, (name, value) in enumerate(summary_rows):
            self._overview_table.setRowHeight(r, max(24, 18 * (str(value).count("\n") + 1) + 8))
            n_item = QTableWidgetItem(name)
            v_item = QTableWidgetItem(value)
            # the click line on a row with a moment (_refresh_targets), as OVERVIEW's
            click = self._click_hint(len(self._targets.get(self._target_key(name)) or ()), longest=name == pause_row)
            v_item.setToolTip(value + click)
            if click:
                n_item.setToolTip(click.strip())
            bg_col = QColor(UI_PANEL) if r % 2 == 0 else QColor(UI_PANEL_ALT)
            n_item.setBackground(bg_col)
            v_item.setBackground(bg_col)
            n_item.setForeground(QColor(UI_MUTED))
            v_item.setForeground(QColor(UI_TEXT))
            self._overview_table.setItem(r, 0, n_item)
            self._overview_table.setItem(r, 1, v_item)
        # column widths and row heights once the table is laid out
        QTimer.singleShot(0, self._fit_overview_rows)

    def _fit_overview_rows(self, *_args):
        """Fit the table to its width, as OVERVIEW's (holter_overview
        _fit_overview_rows; 2026-12-29, E99 (10) -- was _fit_st_rows, the
        multi-line rows only, the Name column as wide as its widest name):
          - the Name column: its widest name, but at most half the table --
            in this narrow card a long name ("Tachycardia time (>100 bpm)")
            goes on two lines and the values keep room; never narrower than
            the longest single word of a name (the longer names took the
            Value column down to 78 px at 1920 px, "8 (first 12:35:02)" was
            cut to "8 (first ...");
          - the Value column the rest of the width, but never narrower than
            its longest single word: in a card narrower than that the table
            scrolls sideways instead of cutting the values (the card was
            squeezed to 100 px at 1024 px, ~150 px at 1366 px; since the
            layout fix it is at least _TABLE_MIN_W, 240 px);
          - every row sized to its wrapped text, measured here: Qt's
            resizeRowToContents leaves out the stylesheet's 8 px cell padding
            (_overview_table_style) and cut the last line of a long value. A
            row that fits keeps 26 px (24 px for T wave / ST / axis).
        Called after the rows are filled and whenever a column is resized
        (the Value column's width is only final once the table is laid out)."""
        table = self._overview_table
        from PyQt5.QtGui import QFontMetrics
        from PyQt5.QtWidgets import QStyle
        # the width a cell's text wraps at: less the stylesheet's padding (8 px
        # each side) and the item view's text margin
        margin = table.style().pixelMetric(QStyle.PM_FocusFrameHMargin, None, table) + 1
        cut = 2 * 8 + 2 * margin
        names = [table.item(r, 0).text() for r in range(table.rowCount()) if table.item(r, 0) is not None]
        values = [table.item(r, 1).text() for r in range(table.rowCount()) if table.item(r, 1) is not None]
        if names:
            fm = table.fontMetrics()
            view = table.viewport().width()
            full = table.sizeHintForColumn(0)          # the widest name, with the cell's padding
            pad = max(0, full - max(fm.horizontalAdvance(n) for n in names))
            word = max(fm.horizontalAdvance(w) for n in names for w in n.split()) + pad
            name_w = min(full, max(word, view // 2))
            value_word = max([fm.horizontalAdvance(w) for v in values for w in v.split()] or [0]) + cut
            value_w = max(view - name_w, value_word)
            for c, width in ((0, name_w), (1, value_w)):
                if width > 0 and table.columnWidth(c) != width:
                    table.setColumnWidth(c, width)     # its sectionResized calls this again
        for r in range(table.rowCount()):
            name_item, value_item = table.item(r, 0), table.item(r, 1)
            if name_item is None or value_item is None:
                continue
            need = 0
            for c, item in ((0, name_item), (1, value_item)):
                font = item.data(Qt.FontRole)       # the table's (stylesheet 11 px) unless set
                box = QRect(0, 0, max(10, table.columnWidth(c) - cut), 100000)
                fm = QFontMetrics(font if font is not None else table.font())
                need = max(need, fm.boundingRect(box, Qt.TextWordWrap, item.text()).height() + 8)
            multiline = name_item.text() in _MULTILINE_ROWS and "\n" in value_item.text()
            table.setRowHeight(r, max(need, 24 if multiline else 26))

    def _compute_replay_overview(self, metrics_list: list, rr_n: list) -> list:
        total_beats = len(rr_n)
        avg_hr = (60000.0 / float(np.mean(rr_n))) if rr_n else 0.0
        max_hr = (60000.0 / float(min(rr_n))) if rr_n else 0.0
        min_hr = (60000.0 / float(max(rr_n))) if rr_n else 0.0
        pauses = int(sum(1 for rr in rr_n if rr >= 2000))
        longest_rr = (max(rr_n) / 1000.0) if rr_n else 0.0
        ve = int(sum(1 for m in metrics_list if any("V" in str(a) for a in (m.get("arrhythmias", []) or []))))
        sve = int(sum(1 for m in metrics_list if any(("PAC" in str(a)) or ("SVE" in str(a)) for a in (m.get("arrhythmias", []) or []))))
        
        # Calculate percentages and durations; the report's limits (the
        # Tachycardia / Bradycardia row names carry them, limit_row_names)
        from ..report_generator import TACHY_BPM, BRADY_BPM, limit_row_names
        total_chunks = len(metrics_list) if metrics_list else 1
        tachy_chunks = sum(1 for m in metrics_list if m.get('hr_mean', 0) > TACHY_BPM)
        brady_chunks = sum(1 for m in metrics_list if 0 < m.get('hr_mean', 0) < BRADY_BPM)
        af_chunks = sum(1 for m in metrics_list if any("AF" in str(a) for a in (m.get("arrhythmias", []) or [])))
        
        # Each chunk is roughly 4 seconds.
        chunk_dur = 4.0
        tachy_pct = (tachy_chunks / total_chunks) * 100.0
        brady_pct = (brady_chunks / total_chunks) * 100.0
        tachy_sec, brady_sec = tachy_chunks * chunk_dur, brady_chunks * chunk_dur
        # AF / AFL burden as OVERVIEW's row: "HH:MM:SS 16.42%", "-" without
        # AF (2026-12-30, E100 (6); was "4.6 m", and "0.0 m" with none)
        af_sec = af_chunks * chunk_dur
        af_dur_str = f"{_sec_to_hms(af_sec)} {100.0 * af_chunks / total_chunks:.2f}%" if af_chunks else "-"

        # The report's own numbers (report_generator.recording_stats, from the saved analyses)
        # where the recording has been analysed: total beats, Avg / Max / Min
        # HR, Longest RR, AF / Flutter, VE / SVE -- the same as OVERVIEW and
        # the report. The live 5 s chunks' values above only until then.
        stats = (getattr(self, '_summary', None) or {}).get('report_stats')
        # the system times after Max / Min HR, Longest RR and the longest
        # pause (2026-12-30, as OVERVIEW's rows; a click goes there,
        # _refresh_targets); none until the recording is analysed
        max_t = min_t = longest_t = ''
        pause_str = None
        if stats:
            from ..report_generator import longest_pause, rr_cs, stats_clock
            total_beats = int(stats['total_beats'])
            hr = stats.get('hr')
            if hr:
                avg_hr, max_hr, min_hr = float(hr['avg']), float(hr['max']), float(hr['min'])
                max_t, min_t = stats_clock(stats, hr.get('max_t')), stats_clock(stats, hr.get('min_t'))
            if stats.get('longest_rr_ms'):
                longest_rr = float(stats['longest_rr_ms']) / 1000.0
                longest_t = stats_clock(stats, stats.get('longest_rr_t'))
            # "16 (longest 2.25s 12:42:45, 3 equal)", OVERVIEW's
            pz = stats.get('pauses') or []
            if pz:
                lp = longest_pause(pz)
                n_eq = sum(1 for p in pz if rr_cs(p[1]) == rr_cs(lp[1]))
                pause_str = (f"{len(pz)} (longest {lp[1]:.2f}s {stats_clock(stats, lp[0])}"
                             + (f", {n_eq} equal" if n_eq > 1 else "") + ")")
            af = stats.get('af') or {}
            af_dur_str = (f"{_sec_to_hms(float(af.get('total_sec', 0.0)))} {float(af.get('pct', 0.0)):.2f}%"
                          if af.get('episodes') else "-")
            ve, sve = int(stats['ve_total']), int(stats['sve_total'])
            # pauses >= 2.0 s (detector beats); Tachy / Brady time (Full
            # Disclosure beat pairs, runs of >= 5 beats), as OVERVIEW
            pauses = len(stats.get('pauses') or [])
            tachy_pct = float((stats.get('tachy') or {}).get('pct', 0.0))
            brady_pct = float((stats.get('brady') or {}).get('pct', 0.0))
            tachy_sec = float((stats.get('tachy') or {}).get('sec', 0.0))
            brady_sec = float((stats.get('brady') or {}).get('sec', 0.0))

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

        # the names OVERVIEW and the report use (2026-12-29, E99 (10); were
        # "RRI (>=2.0s)", "During Tachy (>100)", "During Brady (<60)", "AF Duration")
        tachy_row, brady_row, pause_row = limit_row_names()
        return [
            # every beat (as OVERVIEW's "Total"); was "Total NNs", but the
            # count is all beats, not the NN intervals (the HRV tab's NNs)
            ("Total", str(total_beats)),
            ("AVG HR", f"{avg_hr:.0f} bpm"),
            ("Max HR", f"{max_hr:.0f} bpm {max_t}".strip()),
            ("Min HR", f"{min_hr:.0f} bpm {min_t}".strip()),
            ("Longest RR Interval", f"{longest_rr:.2f}s {longest_t}".strip()),
            (pause_row, pause_str if pause_str is not None else str(pauses)),
            # time + share, as OVERVIEW's rows: "00:03:12 11.52%" (2026-12-30,
            # E100 (10); was the share only, "11.5%")
            (tachy_row, f"{_sec_to_hms(tachy_sec)} {tachy_pct:.2f}%"),
            (brady_row, f"{_sec_to_hms(brady_sec)} {brady_pct:.2f}%"),
            ("AF / AFL burden", af_dur_str),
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

