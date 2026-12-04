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
    _card_style, _card_title_style,
)
# the app's message box with readable buttons (holter_helpers' kept the OK
# black on #0B1220 under this panel's stylesheet)
from .holter_hrv import themed_message_box as _show_message_box
from ..session_store import append_annotation

# Visual-only helpers for this panel (palette colours from holter_helpers).
_EE_INPUT_CSS = (
    f"background:{UI_BG};color:{UI_TEXT};border:1px solid {UI_BORDER};"
    f"padding:5px;border-radius:6px;selection-background-color:#1E3A5F;"
)
_EE_FIELD_LABEL_CSS = f"color:{UI_MUTED};font-weight:bold;border:none;background:transparent;"


def _ee_tool_btn_style() -> str:
    # Same look as _style_btn but without the horizontal padding so the
    # fixed-size (30x30) tool buttons don't clip their text.
    return _style_btn() + "QPushButton{padding:0px 8px;border-radius:6px;}"


def _ee_danger_btn_style() -> str:
    return _style_btn()

from .holter_widgets import ECGStripCanvas, HistogramCanvas, LorenzCanvas, MagnifierOverlay, STCanvas, STTMarkerCanvas

# 14. HOLTER EDIT EVENT PANEL
class HolterEditEventPanel(QWidget):
    seek_requested = pyqtSignal(float)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setStyleSheet(f"background:{UI_BG};")
        self._events = []
        self._session_dir = ""
        self._selected_payload = {}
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
        layout = QHBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(8)

        def _badge():
            b = QLabel("0 events")
            b.setStyleSheet(f"color:{UI_TEXT};font-size:11px;font-weight:700;background:{UI_PANEL_ALT};"
                            f"border:1px solid {UI_BORDER};border-radius:10px;padding:2px 10px;")
            return b

        # Left: event list + stats
        left = QFrame()
        left.setObjectName("eeLeftCard")
        left.setStyleSheet(_card_style("QFrame#eeLeftCard"))
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(10, 10, 10, 10)
        left_layout.setSpacing(8)
        ev_head = QHBoxLayout()
        ev_title = QLabel("Event List")
        ev_title.setStyleSheet(_card_title_style())
        ev_head.addWidget(ev_title)
        ev_head.addStretch(1)
        type_lbl = QLabel("Type")
        type_lbl.setStyleSheet(f"color:{UI_MUTED};font-size:11px;font-weight:bold;background:transparent;border:none;")
        ev_head.addWidget(type_lbl)
        # event-type filter (as in EVENTS): each name with its count
        self._type_filter = QComboBox()
        self._type_filter.setMinimumWidth(180)
        self._type_filter.setCursor(Qt.PointingHandCursor)
        self._type_filter.setStyleSheet(f"""
            QComboBox {{
                background:{UI_PANEL_ALT}; color:{UI_TEXT};
                border:1px solid {UI_BORDER}; padding:4px 8px; border-radius:6px; font-size:11px;
            }}
            QComboBox:hover {{ border:1px solid {UI_ACCENT}; }}
            QComboBox QAbstractItemView {{
                background:{UI_PANEL}; color:{UI_TEXT}; border:1px solid {UI_BORDER};
                selection-background-color:#1E3A5F; selection-color:{UI_TEXT}; outline:0;
            }}
        """)
        self._type_filter.currentIndexChanged.connect(lambda _i: self._apply_type_filter())
        ev_head.addWidget(self._type_filter)
        self._ev_count_badge = _badge()
        ev_head.addWidget(self._ev_count_badge)
        left_layout.addLayout(ev_head)

        cols = ["Event name", "Start Time", "Chan.", "Print Len.", "Source", "Conf."]
        self._ev_table = QTableWidget(0, len(cols))
        self._ev_table.setHorizontalHeaderLabels(cols)
        # Event name takes the spare width; the short columns fit their text.
        hdr = self._ev_table.horizontalHeader()
        hdr.setSectionResizeMode(QHeaderView.ResizeToContents)
        hdr.setSectionResizeMode(0, QHeaderView.Stretch)
        hdr.setDefaultAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        self._ev_table.setStyleSheet(
            _table_style() +
            f"""
            QTableWidget::item:selected {{
                background-color: #1E3A5F;
                color: {UI_TEXT};
                border: none;
            }}
            QTableWidget::item:selected:active {{
                background-color: #22457A;
            }}
            """
        )
        self._ev_table.setAlternatingRowColors(True)
        self._ev_table.setShowGrid(False)
        self._ev_table.verticalHeader().setVisible(False)
        self._ev_table.verticalHeader().setDefaultSectionSize(28)
        self._ev_table.setSelectionBehavior(QTableWidget.SelectRows)
        self._ev_table.setSelectionMode(QAbstractItemView.SingleSelection)
        self._ev_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self._ev_table.setCursor(Qt.PointingHandCursor)
        self._ev_table.cellClicked.connect(self._on_click)
        left_layout.addWidget(self._ev_table, 1)

        # Empty state, centred over the table (kept centred on resize).
        self._no_items_lbl = QLabel("No events")
        self._no_items_lbl.setParent(self._ev_table.viewport())
        self._no_items_lbl.setAlignment(Qt.AlignCenter)
        self._no_items_lbl.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        self._no_items_lbl.setStyleSheet(f"color:{UI_MUTED};font-size:12px;font-style:italic;padding:8px;"
                                         f"border:none;background:transparent;")
        self._ev_table.viewport().installEventFilter(self)

        # Stats: "name ..... value" rows in two columns
        stats_title = QLabel("Summary")
        stats_title.setStyleSheet(_card_title_style())
        left_layout.addWidget(stats_title)
        stats_frame = QFrame()
        stats_frame.setObjectName("eeStatsCard")
        stats_frame.setStyleSheet(f"QFrame#eeStatsCard{{background:{UI_PANEL_ALT};border:1px solid {UI_BORDER};border-radius:6px;}}")
        sf_layout = QGridLayout(stats_frame)
        sf_layout.setContentsMargins(12, 8, 12, 8)
        sf_layout.setHorizontalSpacing(10)
        sf_layout.setVerticalSpacing(6)
        self._stat_labels = {}
        for i, (key, lbl) in enumerate([
            ("atrial_ecto","Atrial Ectopic"),("rr_int","Longest RR Interval"),
            ("hr","HR"),("max_hr","HR Max"),("min_hr","HR Min"),
            ("smax_hr","Sinus Max HR"),("smin_hr","Sinus Min HR"),
            ("brady","Bradycardia"),("user_ev","User Event"),("event","Event"),
        ]):
            r, c = divmod(i, 2)
            l = QLabel(lbl)
            l.setStyleSheet(f"color:{UI_MUTED};font-size:11px;font-weight:bold;border:none;background:transparent;")
            v = QLabel("-")
            v.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            v.setStyleSheet(f"color:{UI_TEXT};font-size:12px;font-weight:bold;border:none;background:transparent;")
            sf_layout.addWidget(l, r, c * 3)
            sf_layout.addWidget(v, r, c * 3 + 1)
            self._stat_labels[key] = v
        # a thin rule between the two columns
        col_rule = QFrame()
        col_rule.setFixedWidth(1)
        col_rule.setStyleSheet(f"background:{UI_BORDER};border:none;")
        sf_layout.addWidget(col_rule, 0, 2, 5, 1)
        sf_layout.setColumnStretch(1, 1)
        sf_layout.setColumnStretch(4, 1)
        left_layout.addWidget(stats_frame)
        layout.addWidget(left, 1)

        # Right: ECG card (tool buttons in its header) + annotation editor
        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(8)

        ecg_card = QFrame()
        ecg_card.setObjectName("eeEcgCard")
        ecg_card.setStyleSheet(_card_style("QFrame#eeEcgCard"))
        ecg_l = QVBoxLayout(ecg_card)
        ecg_l.setContentsMargins(10, 8, 10, 10)
        ecg_l.setSpacing(8)

        # Title with the selected event on the right, then the tool buttons
        # on their own row under it, in groups
        ttl_row = QHBoxLayout()
        ttl_row.setSpacing(8)
        ecg_ttl = QLabel("12-Lead ECG")
        ecg_ttl.setStyleSheet(_card_title_style())
        ttl_row.addWidget(ecg_ttl)
        ttl_row.addStretch(1)
        self._event_chip = QLabel("")
        self._event_chip.setStyleSheet(f"color:{UI_MUTED};font-size:11px;font-weight:bold;background:{UI_PANEL_ALT};"
                                       f"border:1px solid {UI_BORDER};border-radius:6px;padding:3px 10px;")
        self._event_chip.hide()
        ttl_row.addWidget(self._event_chip)
        ecg_l.addLayout(ttl_row)
        tool_row = QHBoxLayout()
        tool_row.setSpacing(4)
        for g, group in enumerate([["Refresh", "Menu"], ["Prev", "Next"], ["<<", ">>"], ["Up", "Down"]]):
            if g:
                sep = QFrame()
                sep.setFixedSize(1, 20)
                sep.setStyleSheet(f"background:{UI_BORDER};border:none;")
                tool_row.addSpacing(4)
                tool_row.addWidget(sep)
                tool_row.addSpacing(4)
            for icon in group:
                btn = QPushButton(icon)
                btn.setStyleSheet(_ee_tool_btn_style())
                btn.setCursor(Qt.PointingHandCursor)
                btn.setFixedHeight(28)
                btn.setMinimumWidth(36)
                tool_row.addWidget(btn)
        tool_row.addStretch(1)
        ecg_l.addLayout(tool_row)

        # 12-lead ECG strips in a vertical scroll area
        leads_scroll = QScrollArea()
        leads_scroll.setWidgetResizable(True)
        leads_scroll.setFrameShape(QFrame.NoFrame)
        leads_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        leads_scroll.setStyleSheet(
            f"QScrollArea{{background:{COL_BLACK};border:1px solid {UI_BORDER};border-radius:8px;}}"
            f"QScrollBar:vertical{{background:{UI_PANEL};width:10px;margin:0;border:none;}}"
            f"QScrollBar::handle:vertical{{background:{UI_BORDER};min-height:24px;border-radius:5px;margin:2px;}}"
            f"QScrollBar::handle:vertical:hover{{background:#3A5378;}}"
            f"QScrollBar::add-line,QScrollBar::sub-line{{width:0;height:0;}}")
        leads_host = QWidget()
        leads_host.setStyleSheet(f"background:{COL_BLACK};")
        leads_layout = QVBoxLayout(leads_host)
        leads_layout.setContentsMargins(6, 6, 6, 6)
        leads_layout.setSpacing(6)
        self._ch_strips = []
        _all_lead_names = ["Lead I", "Lead II", "Lead III", "Lead aVR", "Lead aVL", "Lead aVF",
                           "Lead V1", "Lead V2", "Lead V3", "Lead V4", "Lead V5", "Lead V6"]
        for name in _all_lead_names:
            # One block per lead: name on a slim header line, the strip under it.
            block = QFrame()
            block.setObjectName("eeLeadBlock")
            block.setStyleSheet(f"QFrame#eeLeadBlock{{background:transparent;border:none;"
                                f"border-bottom:1px solid {UI_BORDER};}}")
            block_l = QVBoxLayout(block)
            block_l.setContentsMargins(0, 0, 0, 4)
            block_l.setSpacing(2)
            lbl = QLabel(name)
            lbl.setStyleSheet(f"color:{COL_GREEN};font-size:11px;font-weight:bold;background:transparent;"
                              f"border:none;border-left:2px solid {COL_GREEN};padding:0px 6px;")
            block_l.addWidget(lbl)
            strip = ECGStripCanvas(height=80)
            strip.setFixedHeight(80)
            block_l.addWidget(strip)
            leads_layout.addWidget(block)
            self._ch_strips.append(strip)
        leads_scroll.setWidget(leads_host)
        ecg_l.addWidget(leads_scroll, 1)
        right_layout.addWidget(ecg_card, 1)

        annot_box = QFrame()
        annot_box.setObjectName("eeAnnotCard")
        annot_box.setStyleSheet(_card_style("QFrame#eeAnnotCard"))
        annot_layout = QGridLayout(annot_box)
        annot_layout.setContentsMargins(10, 8, 10, 10)
        annot_layout.setHorizontalSpacing(10)
        annot_layout.setVerticalSpacing(6)
        annot_title = QLabel("Beat Annotation Editor")
        annot_title.setStyleSheet(_card_title_style())
        annot_layout.addWidget(annot_title, 0, 0, 1, 4)
        self._annot_event_id = QLineEdit()
        self._annot_event_id.setPlaceholderText("beat_id / event id")
        self._annot_event_id.setStyleSheet(f"QLineEdit{{{_EE_INPUT_CSS}}} QLineEdit:focus{{border:1px solid {UI_ACCENT};}}")
        self._annot_auto = QLineEdit()
        self._annot_auto.setPlaceholderText("auto label")
        self._annot_auto.setStyleSheet(self._annot_event_id.styleSheet())
        self._annot_clin = QComboBox()
        self._annot_clin.addItems(["", "N", "S", "V", "AF", "Pause", "Tachy", "Brady", "Other"])
        self._annot_clin.setStyleSheet(f"""
            QComboBox {{
                background:{UI_BG}; color:{UI_TEXT}; border:1px solid {UI_BORDER};
                padding:5px; border-radius:6px;
            }}
            QComboBox:hover, QComboBox:focus {{ border:1px solid {UI_ACCENT}; }}
            QComboBox QAbstractItemView {{
                background:{UI_PANEL}; color:{UI_TEXT}; border:1px solid {UI_BORDER};
                selection-background-color:#1E3A5F; selection-color:{UI_TEXT}; outline:none;
            }}
        """)
        self._annot_conf = QDoubleSpinBox()
        self._annot_conf.setRange(0.0, 1.0)
        self._annot_conf.setSingleStep(0.05)
        self._annot_conf.setDecimals(2)
        self._annot_conf.setValue(0.0)
        self._annot_conf.setStyleSheet(f"QDoubleSpinBox{{{_EE_INPUT_CSS}}} QDoubleSpinBox:focus{{border:1px solid {UI_ACCENT};}}")
        self._annot_editor = QTextEdit()
        self._annot_editor.setPlaceholderText("Optional note or reviewer context")
        self._annot_editor.setFixedHeight(64)
        self._annot_editor.setStyleSheet(f"QTextEdit{{{_EE_INPUT_CSS}}} QTextEdit:focus{{border:1px solid {UI_ACCENT};}}")
        self._annot_save_btn = QPushButton("Save Annotation")
        self._annot_save_btn.setStyleSheet(_style_active_btn())
        self._annot_save_btn.setCursor(Qt.PointingHandCursor)
        self._annot_save_btn.setMinimumWidth(160)
        self._annot_save_btn.clicked.connect(self._save_annotation)
        # Fields in two columns: (label, field) pairs side by side.
        for i, (text, field) in enumerate([
            ("Beat ID:", self._annot_event_id), ("Auto label:", self._annot_auto),
            ("Clinician label:", self._annot_clin), ("Confidence:", self._annot_conf),
        ]):
            r, c = divmod(i, 2)
            annot_lbl = QLabel(text)
            annot_lbl.setStyleSheet(_EE_FIELD_LABEL_CSS)
            annot_lbl.setSizePolicy(QSizePolicy.Maximum, QSizePolicy.Preferred)
            annot_layout.addWidget(annot_lbl, 1 + r, c * 2)
            annot_layout.addWidget(field, 1 + r, c * 2 + 1)
        annot_layout.setColumnStretch(1, 1)
        annot_layout.setColumnStretch(3, 1)
        # Fields may narrow on a small screen instead of widening the card.
        for field in (self._annot_event_id, self._annot_auto, self._annot_clin, self._annot_conf):
            field.setMinimumWidth(70)
            field.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self._annot_editor.setMinimumWidth(100)
        self._annot_editor.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        annot_layout.addWidget(self._annot_editor, 3, 0, 1, 4)
        save_row = QHBoxLayout()
        save_row.addStretch(1)
        save_row.addWidget(self._annot_save_btn)
        annot_layout.addLayout(save_row, 4, 0, 1, 4)
        right_layout.addWidget(annot_box)

        # Event navigation | removal
        nav_row = QHBoxLayout()
        nav_row.setSpacing(6)
        for g, names in enumerate([["Prev Event", "Next Event"], ["Remove All", "Remove"]]):
            if g:
                nav_row.addSpacing(10)
            for lbl in names:
                btn = QPushButton(lbl)
                btn.setStyleSheet(_ee_danger_btn_style() if lbl.startswith("Remove") else _style_btn())
                btn.setCursor(Qt.PointingHandCursor)
                if lbl == "Prev Event":
                    btn.clicked.connect(lambda _=False: self._step_event(-1))
                elif lbl == "Next Event":
                    btn.clicked.connect(lambda _=False: self._step_event(1))
                nav_row.addWidget(btn, 1)
        right_layout.addLayout(nav_row)
        layout.addWidget(right, 2)

    def load_events(self, events: list, summary: dict):
        # Filter out hidden event labels from display
        hidden_labels = ["Long QT Syndrome", "Wide QRS (non-specific)", "Frequent PVCs", "Multifocal PVCs"]
        filtered_events = []
        for ev in events:
            label = str(ev.get('label', '')).lower()
            if not any(hl.lower() in label for hl in hidden_labels):
                filtered_events.append(ev)
        
        self._events = filtered_events
        self._ev_table.setRowCount(len(filtered_events))
        self._ev_count_badge.setText(f"{len(filtered_events)} event" + ("" if len(filtered_events) == 1 else "s"))
        for i, ev in enumerate(filtered_events):
            source = str(ev.get("source", "analysis"))
            conf = float(ev.get("confidence", 0.0) or 0.0)
            t_str = _format_system_time(self._session_dir, ev['timestamp'])
            for j, val in enumerate([ev['label'], t_str, "12", "7s", source, f"{conf:.2f}"]):
                item = QTableWidgetItem(val)
                # name and time in full colour; the per-row constants muted
                item.setForeground(QColor(UI_TEXT if j < 2 else UI_MUTED))
                if j == 0:
                    item.setData(Qt.UserRole, {
                        "beat_id": str(ev.get("beat_id", ev.get("template_label", ev.get("label", "")))),
                        "auto_label": str(ev.get("template_label", ev.get("label", ""))),
                        "clinician_label": str(ev.get("label", "")),
                        "confidence": conf,
                        "timestamp": float(ev.get("timestamp", 0.0) or 0.0),
                        "source": source,
                    })
                self._ev_table.setItem(i, j, item)
        self._selected_payload = {}
        self._event_chip.hide()
        self._rebuild_type_filter()
        s = summary
        for key, fmt in [("hr",f"{s.get('avg_hr',0):.0f} bpm"),
                          ("max_hr",f"{s.get('max_hr',0):.0f} bpm"),
                          ("min_hr",f"{s.get('min_hr',0):.0f} bpm"),
                          ("smax_hr",f"{s.get('max_hr',0):.0f} bpm"),
                          ("smin_hr",f"{s.get('min_hr',0):.0f} bpm"),
                          ("brady",str(s.get('brady_beats',0))),
                          ("user_ev","1"),("event","1"),
                          ("rr_int",f"{s.get('longest_rr_ms',0):.0f} ms"),
                          ("atrial_ecto","1")]:
            if key in self._stat_labels:
                self._stat_labels[key].setText(fmt)

    def _on_click(self, row, col):
        if row < len(self._events):
            self._ev_table.selectRow(row)
            self.seek_requested.emit(self._events[row]['timestamp'])
            item = self._ev_table.item(row, 0)
            if item:
                payload = item.data(Qt.UserRole) or {}
                self._selected_payload = dict(payload)
                self._annot_event_id.setText(str(payload.get("beat_id", "")))
                self._annot_auto.setText(str(payload.get("auto_label", "")))
                # a label the list does not have leaves it empty -- setCurrentText
                # kept the previous event's choice (it went into that annotation)
                clin = self._annot_clin.findText(str(payload.get("clinician_label", "")))
                self._annot_clin.setCurrentIndex(clin if clin >= 0 else 0)
                self._annot_conf.setValue(float(payload.get("confidence", 0.0) or 0.0))
                t_sec = float(payload.get('timestamp', 0.0) or 0.0)
                self._annot_editor.setPlainText(
                    f"Source: {payload.get('source', '')}\n"
                    f"Timestamp: {_format_system_time(self._session_dir, t_sec)} ({_sec_to_hms(t_sec)})"
                )
                self._show_event_chip(row)

    def eventFilter(self, obj, event):
        # Keep the empty-state text centred over the table's viewport.
        lbl = getattr(self, "_no_items_lbl", None)
        if lbl is not None and obj is self._ev_table.viewport() and event.type() == QEvent.Resize:
            lbl.setGeometry(obj.rect())
        return super().eventFilter(obj, event)

    def _rebuild_type_filter(self):
        """The Type list: "All events (n)" and each event name with its count
        (arrhythmia names first, then the sinus / normal ones); keeps the
        chosen name while it is still listed."""
        current = self._type_filter.currentData() if self._type_filter.count() else None
        counts: Dict[str, int] = {}
        for ev in self._events:
            name = str(ev.get('label', ''))
            counts[name] = counts.get(name, 0) + 1

        def order(name):
            low = name.lower()
            return (1 if ('sinus' in low or 'normal' in low) else 0, low)
        self._type_filter.blockSignals(True)
        self._type_filter.clear()
        self._type_filter.addItem(f"All events ({len(self._events):,})", None)
        for name in sorted(counts, key=order):
            self._type_filter.addItem(f"{name} ({counts[name]:,})", name)
        idx = self._type_filter.findData(current) if current is not None else 0
        self._type_filter.setCurrentIndex(max(0, idx))
        self._type_filter.blockSignals(False)
        self._apply_type_filter()

    def _apply_type_filter(self):
        """Show only the rows of the chosen event name (all for "All events");
        the badge says how many rows show."""
        name = self._type_filter.currentData()
        shown = 0
        for row, ev in enumerate(self._events):
            hide = name is not None and str(ev.get('label', '')) != name
            self._ev_table.setRowHidden(row, hide)
            shown += 0 if hide else 1
        total = len(self._events)
        if name is None:
            self._ev_count_badge.setText(f"{total:,} event" + ("" if total == 1 else "s"))
        else:
            self._ev_count_badge.setText(f"{shown:,} of {total:,}")
        self._no_items_lbl.setVisible(shown == 0)
        self._no_items_lbl.setText("No events" if total == 0 else "No events of this type")
        self._no_items_lbl.setGeometry(self._ev_table.viewport().rect())
        row = self._selected_row()
        if row >= 0 and self._ev_table.isRowHidden(row):
            self._ev_table.clearSelection()
            self._event_chip.hide()
        elif row >= 0:
            self._show_event_chip(row)

    def _visible_rows(self) -> List[int]:
        return [r for r in range(len(self._events)) if not self._ev_table.isRowHidden(r)]

    def _selected_row(self) -> int:
        selection = self._ev_table.selectionModel()
        if selection:
            rows = selection.selectedRows()
            if rows:
                return int(rows[0].row())
        return -1

    def _step_event(self, step: int):
        """Prev / Next Event: the shown row before / after the selected one
        (the first when none is) -- opened as a click on it does."""
        rows = self._visible_rows()
        if not rows:
            return
        row = self._selected_row()
        if row < 0 or row not in rows:
            new = rows[0]
        else:
            new = rows[max(0, min(len(rows) - 1, rows.index(row) + step))]
        self._ev_table.scrollToItem(self._ev_table.item(new, 0))
        self._on_click(new, 0)

    def _show_event_chip(self, row: int):
        """Over the 12 leads, which event they show: 'Event 3 of 124 .
        Normal Sinus Rhythm . 13:54:12'."""
        if row < 0 or row >= len(self._events):
            self._event_chip.hide()
            return
        ev = self._events[row]
        rows = self._visible_rows()
        pos = rows.index(row) + 1 if row in rows else row + 1
        t = _format_system_time(self._session_dir, float(ev.get('timestamp', 0.0) or 0.0))
        self._event_chip.setText(f"Event {pos:,} of {len(rows):,}  \u00b7  {ev.get('label', '')}  \u00b7  {t}")
        self._event_chip.show()

    def set_session_dir(self, session_dir: str):
        self._session_dir = session_dir or ""

    def _save_annotation(self):
        if not self._session_dir:
            _show_message_box(self, QMessageBox.Information, "Annotation", "No session directory is available for saving.")
            return
        beat_id = self._annot_event_id.text().strip()
        if not beat_id:
            _show_message_box(self, QMessageBox.Information, "Annotation", "Select an event or enter a beat ID first.")
            return
        annotation = {
            "beat_id": beat_id,
            "auto_label": self._annot_auto.text().strip(),
            "clinician_label": self._annot_clin.currentText().strip() or self._annot_auto.text().strip(),
            "confidence": float(self._annot_conf.value()),
            "edited_by": "clinician",
            "timestamp": float(self._selected_payload.get("timestamp", self._events[0].get("timestamp", 0.0) if self._events else 0.0)),
            "note": self._annot_editor.toPlainText().strip(),
        }
        try:
            append_annotation(self._session_dir, annotation)
            _show_message_box(self, QMessageBox.Information, "Annotation", "Annotation saved to session database.")
        except Exception as e:
            _show_message_box(self, QMessageBox.Warning, "Annotation", f"Could not save annotation: {e}")

    def set_replay_frame(self, data):
        if data is None or data.shape[0] < 1: return
        N = data.shape[1]
        x = np.linspace(0, N/500.0, N) if N > 0 else []
        for i, strip in enumerate(self._ch_strips):
            if i < data.shape[0] and N > 0:
                strip.set_data(x, data[i].copy())
            elif N > 0:
                strip.set_data([], [])
