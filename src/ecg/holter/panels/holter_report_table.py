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
    _card_style, _card_title_style,
)

from .holter_widgets import ECGStripCanvas, HistogramCanvas, LorenzCanvas, MagnifierOverlay, STCanvas, STTMarkerCanvas

# 16. HOLTER REPORT TABLE PANEL
# The REPORT TABLE's VE / SVE columns: the report's hourly statistics sheet's
# (page 2), in its order -- (header, the row key after 've_' / 'sve_'; None:
# Triplets / Quadruplets, Total and % are put together in _cells).
_PATTERN_COLS = (('Single', 'single'), ('Couplets', 'couplet'), ('Triplets /\nQuadruplets', None),
                 ('Runs', 'run'), ('Bigeminy', 'bigeminy'), ('Trigeminy', 'trigeminy'),
                 ('Total', None), ('%', None))


class _ColumnGroupBar(QWidget):
    """The group names over the REPORT TABLE's columns ("HEART RATE (bpm)",
    "VENTRICULAR ECTOPY (VE)", "SUPRAVENTRICULAR ECTOPY (SVE)"), each a box
    over exactly its columns: drawn from the header's section positions, so
    it follows the columns' widths (_FitColumns) and the sideways scroll.
    (2026-12-29, E20: was a row of labels stretched by column count, right
    only while every column had the same width.)"""

    def __init__(self, table, groups, parent=None):
        super().__init__(parent)
        self._table = table
        self._groups = groups                    # [(text, first column, last column)]
        self.setFixedHeight(22)
        table.horizontalHeader().sectionResized.connect(lambda *_a: self.update())
        table.horizontalScrollBar().valueChanged.connect(lambda *_a: self.update())

    def paintEvent(self, event):
        t = self._table
        hdr = t.horizontalHeader()
        vp = t.viewport()
        x0 = vp.mapToGlobal(QPoint(0, 0)).x() - self.mapToGlobal(QPoint(0, 0)).x()
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        p.setClipRect(QRect(int(x0), 0, vp.width(), self.height()))
        font = QFont(self.font())
        font.setPixelSize(9)
        font.setBold(True)
        font.setLetterSpacing(QFont.AbsoluteSpacing, 1)
        p.setFont(font)
        for text, c0, c1 in self._groups:
            a = x0 + hdr.sectionViewportPosition(c0)
            b = x0 + hdr.sectionViewportPosition(c1) + hdr.sectionSize(c1)
            rect = QRectF(a + 1, 0.5, max(0.0, b - a - 2), self.height() - 1)
            p.setPen(QPen(QColor(UI_BORDER), 1))
            p.setBrush(QColor(UI_PANEL_ALT))
            p.drawRoundedRect(rect, 4, 4)
            p.setPen(QColor(UI_MUTED))
            p.drawText(rect, Qt.AlignCenter,
                       p.fontMetrics().elidedText(text, Qt.ElideRight, max(0, int(rect.width()) - 6)))
        p.end()


class HolterReportTablePanel(QWidget):
    """REPORT TABLE: the recording hour by hour, as a clinical Holter's
    hourly summary and with the report's own numbers
    (report_generator.report_table_rows): Beats, HR Min / Avg / Max, VE and
    SVE (Single, Couplets, Triplets / Quadruplets, Runs, Bigeminy,
    Trigeminy, Total, %) and Pauses; the Total row page 1's. The detector's
    saved beats are read when the tab is first shown (a 24 h recording takes
    a few seconds), not while the window is built. (2026-12-29, E20, the
    user: "isko sahi kro standard 12 lead holter or mere software k
    according" -- the VE / SVE columns were "0" in the code, the HR the live
    5 s chunks' (HR Max 30000 on 2026-11-12 13:54:02, 1200 on 2026-10-30
    12:01:08), the Total row HR "-".)"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setStyleSheet(f"background:{UI_BG};")
        self._pending = None                     # (metrics, session_dir, duration) not shown yet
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
        from ..report_generator import PAUSE_SEC
        from .holter_hrv import _FitColumns
        outer = QVBoxLayout(self)
        outer.setContentsMargins(8, 8, 8, 8)
        outer.setSpacing(0)
        card = QFrame()
        card.setObjectName("rtCard")
        card.setStyleSheet(_card_style("QFrame#rtCard"))
        outer.addWidget(card)
        layout = QVBoxLayout(card)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(8)

        # Title; on the right the recording's span and how many hour rows.
        title_row = QHBoxLayout()
        title = QLabel("Hour-by-Hour Report Table")
        title.setStyleSheet(_card_title_style())
        title_row.addWidget(title)
        title_row.addStretch(1)
        self._span_chip = QLabel("")
        self._span_chip.setStyleSheet(f"color:{UI_MUTED};font-size:11px;font-weight:bold;background:{UI_PANEL_ALT};"
                                      f"border:1px solid {UI_BORDER};border-radius:6px;padding:3px 10px;")
        self._span_chip.hide()
        title_row.addWidget(self._span_chip)
        layout.addLayout(title_row)

        pattern = [h for h, _k in _PATTERN_COLS]
        cols = ["Hour", "Beats", "Min", "Avg", "Max"] + pattern + pattern + [f"Pauses\n(\u2265 {PAUSE_SEC:.1f} s)"]
        tips = (["Hour of the recording (from its start; the last, partial hour start \u2013 end)",
                 "Beats in the hour (the report's beats: unreadable complexes left out)",
                 "Slowest heart rate of the hour: the mean of 5 beats in a row, as report page 1",
                 "Average heart rate of the hour", "Fastest heart rate of the hour: the mean of 5 beats in a row"]
                + [f"VE {h.replace(chr(10), ' ')}" for h in pattern] + [f"SVE {h.replace(chr(10), ' ')}" for h in pattern]
                + [f"Pauses: R-R of {PAUSE_SEC:.1f} s or more, as report page 1"])
        self._ncols = len(cols)

        self._table = QTableWidget(0, len(cols))
        for c, (text, tip) in enumerate(zip(cols, tips)):
            item = QTableWidgetItem(text)
            item.setToolTip(tip)
            self._table.setHorizontalHeaderItem(c, item)
        self._table.horizontalHeader().setDefaultAlignment(Qt.AlignCenter)
        self._table.setAlternatingRowColors(True)
        self._table.setShowGrid(False)
        self._table.setStyleSheet(_table_style())
        self._table.verticalHeader().setVisible(False)
        self._table.verticalHeader().setDefaultSectionSize(30)
        self._table.setEditTriggers(QTableWidget.NoEditTriggers)
        # every column as wide as its header and text, the room left shared;
        # narrower than that, the table scrolls sideways (every screen width)
        self._fit = _FitColumns(self._table)

        # Group bar over the columns, drawn over exactly each group's columns.
        n = len(pattern)
        self._group_bar = _ColumnGroupBar(self._table, [("HEART RATE (bpm)", 2, 4),
                                                        ("VENTRICULAR ECTOPY (VE)", 5, 4 + n),
                                                        ("SUPRAVENTRICULAR ECTOPY (SVE)", 5 + n, 4 + 2 * n)])
        layout.addWidget(self._group_bar)
        layout.addWidget(self._table, 1)

        # Empty state, centred over the table.
        self._no_items_lbl = QLabel("No hourly data")
        self._no_items_lbl.setParent(self._table.viewport())
        self._no_items_lbl.setAlignment(Qt.AlignCenter)
        self._no_items_lbl.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        self._no_items_lbl.setStyleSheet(f"color:{UI_MUTED};font-size:12px;font-style:italic;padding:8px;"
                                         f"border:none;background:transparent;")
        self._no_items_lbl.hide()
        self._table.viewport().installEventFilter(self)

    def eventFilter(self, obj, event):
        # Keep the empty-state text centred over the table's viewport.
        lbl = getattr(self, "_no_items_lbl", None)
        if lbl is not None and obj is self._table.viewport() and event.type() == QEvent.Resize:
            lbl.setGeometry(obj.rect())
        return super().eventFilter(obj, event)

    def showEvent(self, event):
        super().showEvent(event)
        if self._pending is not None:
            self._show_message("Reading the analysed beats\u2026")
            QTimer.singleShot(0, self._refresh)

    def _show_message(self, text: str):
        self._table.setRowCount(0)
        self._no_items_lbl.setText(text)
        self._no_items_lbl.setGeometry(self._table.viewport().rect())
        self._no_items_lbl.setVisible(bool(text))

    def update_from_metrics(self, metrics_list: list, session_dir: str = None, duration_sec: float = 0.0):
        """The hour rows of the recording in `session_dir`
        (report_generator.report_table_rows): its saved beats, `metrics_list`
        (the live 5 s chunks) only without them. `duration_sec` is the
        recording's length (the report's end time); the live chunks' span
        when not given. Read now when the tab is showing, else when it is
        shown."""
        duration = float(duration_sec or 0.0)
        if duration <= 0 and metrics_list:
            duration = float(_metrics_duration_sec(metrics_list) or 0.0)
        self._pending = (list(metrics_list or []), session_dir, duration)
        if self.isVisible():
            self._refresh()

    def _refresh(self):
        pending, self._pending = self._pending, None
        if pending is None:
            return
        metrics, session_dir, duration = pending
        result = None
        if session_dir or metrics:
            try:
                from ..report_generator import report_table_rows
                result = report_table_rows(session_dir, metrics, duration)
            except Exception as e:
                print(f"[ReportTable] hourly table unavailable: {e}")
        hours = (result or {}).get('hours') or []
        if result and hours:
            duration = max(duration, float(result['total'].get('end', 0.0) or 0.0))

        def clock(sec):
            return _format_system_time(session_dir, sec) if session_dir else _sec_to_hms(sec)

        def hour_label(row):
            # the start of the hour; the recording's last, partial hour
            # "start - end", as the PDF report's hourly table
            label = clock(row['start'])
            if row['end'] < row['start'] + 3600.0 - 1e-6:
                label += " \u2013 " + clock(row['end'])
            return label

        rows = [self._cells(r, hour_label(r)) for r in hours]
        if hours:
            rows.append(self._cells(result['total'], "Total", always=True))

        self._table.setRowCount(len(rows))
        for i, row in enumerate(rows):
            is_total = (i == len(rows) - 1)
            for j, val in enumerate(row):
                item = QTableWidgetItem(val)
                # numbers centred under their header; the hour on the left
                item.setTextAlignment((Qt.AlignLeft if j == 0 else Qt.AlignCenter) | Qt.AlignVCenter)
                item.setForeground(QColor(UI_TEXT))
                if is_total:
                    # total row: bold on the panel shade (was green on blue)
                    item.setBackground(QColor(UI_PANEL_ALT))
                    f = item.font(); f.setBold(True); item.setFont(f)
                self._table.setItem(i, j, item)
        self._fit.fit()

        has_data = bool(rows)
        self._no_items_lbl.setText("No hourly data")
        self._no_items_lbl.setVisible(not has_data)
        self._no_items_lbl.setGeometry(self._table.viewport().rect())
        if has_data and session_dir and duration > 0:
            n_hours = len(hours)
            text = (f"{_format_system_time(session_dir, 0.0)} \u2192 {_format_system_time(session_dir, duration)}"
                    f"  \u00b7  {n_hours} hour row" + ("" if n_hours == 1 else "s"))
            if not result.get('from_detector'):
                text += "  \u00b7  not analysed: live counts"
            self._span_chip.setText(text)
            self._span_chip.show()
        else:
            self._span_chip.hide()
        self._group_bar.update()

    def _cells(self, row, label: str, always: bool = False) -> List[str]:
        """The table cells of one report_table_rows row; an hour without
        beats blank (as the report's hourly table), a heart rate without a
        beat pair "--"."""
        if not row.get('has_beats') and not always:
            return [label] + [''] * (self._ncols - 1)

        def hr(value):
            return '--' if value is None else f"{float(value):.0f}"

        beats = int(row.get('beats', 0) or 0)
        out = [label, str(beats), hr(row.get('hr_min')), hr(row.get('hr_avg')), hr(row.get('hr_max'))]
        for prefix in ('ve_', 'sve_'):
            total = int(row.get(prefix[:-1], 0) or 0)
            for _header, key in _PATTERN_COLS:
                if key is not None:
                    out.append(str(row.get(prefix + key, 0)))
                elif _header.startswith('Triplets'):
                    out.append(f"{row.get(prefix + 'triplet', 0)} / {row.get(prefix + 'quadruplet', 0)}")
                elif _header == 'Total':
                    out.append(str(total))
                else:                                # % of the hour's beats, as the report
                    out.append(f"{100.0 * total / beats:.1f}%" if beats else "0.0%")
        out.append(str(row.get('pauses', 0)))
        return out
