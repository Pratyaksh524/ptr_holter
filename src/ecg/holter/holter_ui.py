"""
ecg/holter/holter_ui.py
========================
Complete Holter Monitor UI - Professional Medical Software
Matches reference images: black/green medical workstation style.

Screens:
  1. HolterStartDialog        - patient info + duration + start
  2. HolterStatusBar          - REC indicator, elapsed, live BPM, arrhythmia ticker
  3. HolterSummaryCards       - KPI cards (Avg HR, Min/Max, Beats, Pauses, Quality, SDNN)
  4. HolterExpertReviewPanel  - OVERVIEW tab: RR trend, Lorenz, templates, 12 leads, summary table
  5. HolterHRVPanel           - HRV table per hour + bottom stats strip
  6. HolterReplayPanel        - RR scatter/Lorenz + scrub slider + ECG strip
  7. HolterEventsPanel        - Arrhythmia events list with strip nav
  8. HolterWaveGridPanel      - 12-lead live/replay grid (3 rows  -- 4 cols)
  9. HolterInsightPanel       - Comprehensive report preview narrative
 10. HolterRecordManagementPanel - searchable session browser
 11. HolterHistogramPanel     - RR-interval histogram
 12. HolterAFPanel            - AF episode browser
 13. HolterSTPanel            - ST tendency per channel
 14. HolterEditEventPanel     - Edit events with strip thumbnails
 15. HolterEditSegmentsPanel  - Edit segments (max HR, min HR, sinus max/min thumbnails)
 16. HolterReportTablePanel   - Hour-by-hour report table
 17. HolterUtilitiesPanel     - UTILITIES tab, right of HRV: QT Dispersion (to come) / Sleep Apnea screening
 18. HolterMainWindow         - Orchestrates all panels in tabbed layout
 19. HolterEditPreviewPanel   - EDIT PREVIEW tab, left of PREVIEW: the report pages to print, export / print
"""

import os
import sys
import json
import time
import math
import shutil
import gc
from datetime import datetime, timedelta
from typing import Optional, List, Dict

import numpy as np

from PyQt5.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QDialog, QLineEdit, QComboBox, QSlider, QGroupBox, QFrame,
    QTabWidget, QTableWidget, QTableWidgetItem, QHeaderView,
    QSizePolicy, QScrollArea, QGridLayout, QSpinBox, QMessageBox,
    QFileDialog, QApplication, QProgressBar, QSplitter, QTextEdit, QInputDialog, QDoubleSpinBox,
    QAbstractItemView, QToolButton, QButtonGroup, QMenu, QScrollBar, QStackedWidget)
from PyQt5.QtCore import Qt, QTimer, pyqtSignal, QThread, QPoint, QPointF, QRect, QObject, QEvent, QSize, QRectF
from PyQt5.QtGui import QFont, QColor, QPalette, QPainter, QPen, QBrush, QPixmap, QPainterPath, QIcon

try:
    import pyqtgraph as pg
    HAS_PG = True
except Exception:
    pg = None
    HAS_PG = False


def _resolve_recordings_dir(session_dir: str = "") -> str:
    """Return the recordings root directory for the current session or project."""
    normalized = os.path.dirname(session_dir) if os.path.isfile(session_dir) else session_dir
    if normalized and os.path.isdir(normalized):
        if os.path.basename(os.path.normpath(normalized)).lower() == "recordings":
            return normalized
        parent_dir = os.path.dirname(normalized)
        if os.path.basename(os.path.normpath(parent_dir)).lower() == "recordings":
            return parent_dir

    src_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    preferred_dir = os.path.join(src_root, "recordings")
    fallback_dir = os.path.join(os.getcwd(), "recordings")
    if os.path.isdir(preferred_dir):
        return preferred_dir
    if os.path.isdir(fallback_dir):
        return fallback_dir
    return preferred_dir


def _find_latest_completed_session(output_dir: str) -> str:
    """Return the newest completed session directory, or empty string --
    by the recording's own start time; see holter_helpers.
    _find_latest_completed_session, which this calls (one rule for both)."""
    from .holter_helpers import _find_latest_completed_session as _latest
    return _latest(output_dir)


def _normalize_patient_info(info: Optional[dict]) -> dict:
    normalized = dict(info or {})
    if not normalized:
        return {}

    display_name = ""
    for key in ("patient_name", "name", "full_name", "patientName"):
        raw_value = normalized.get(key)
        if raw_value is None:
            continue
        value = str(raw_value).strip()
        if value and value.lower() not in {"unknown", "unknown patient"}:
            display_name = value
            break

    if display_name:
        normalized["patient_name"] = display_name
        normalized["name"] = display_name
        normalized["full_name"] = display_name
        normalized["patientName"] = display_name

    return normalized


def _load_patient_info_from_session(session_dir: str, fallback_info: Optional[dict] = None) -> dict:
    merged = _normalize_patient_info(fallback_info)
    if not session_dir:
        return merged

    metadata = read_session_metadata(session_dir) if session_dir else {}
    if isinstance(metadata, dict):
        patient_sources = [metadata.get("patient_info")]
        summary = metadata.get("summary")
        if isinstance(summary, dict):
            patient_sources.append(summary.get("patient_info"))
        for candidate in patient_sources:
            if isinstance(candidate, dict) and candidate:
                merged.update(_normalize_patient_info(candidate))

    patient_json = os.path.join(session_dir, "patient.json")
    if os.path.exists(patient_json):
        try:
            with open(patient_json, "r", encoding="utf-8") as handle:
                patient_data = json.load(handle) or {}
            if isinstance(patient_data, dict) and patient_data:
                merged.update(_normalize_patient_info(patient_data))
        except Exception:
            pass

    return _normalize_patient_info(merged)


# ----------------------------------------------------------------------
# Edit Details (RECORDINGS list, right-click) -> the open recording's window
# ----------------------------------------------------------------------
# 2026-12-14, the user: "if recording is analysed and some one edit the
# details using right click and edit details then in preview report or
# generate report vale me also these details should be updated".
#
# Edit Details (panels/holter_recordings._edit_record_details) writes the
# name, age and gender to the recording's patient.json and session.json. The
# window reads the patient details from those files only when a recording is
# opened (HolterMainWindow._load_session) and hands what it read to PREVIEW
# (_build_report_preview) and Generate Report (_generate_report). So an edit
# of the recording already open -- e.g. the newest analysed one, which
# "Previous Recordings" opens behind the list (main._open_previous) --
# printed the old name / age / gender until the recording was opened again
# (checked on a copy of 2026-12-14_10-58-27: "test2 / 20 / Female" after an
# edit to "Edited Name Test / 20 / Male").
#
# Now, after a saved edit of the open recording (the panel's details_edited
# signal), the window reads the details again from its files, the same way
# as on opening, and passes them on: PREVIEW (its preview key holds the
# details, so the next preview is built again with them), Generate Report,
# and the Patient chip in the session bar. Nothing else of the window
# changes. An edit of another recording changes nothing here: that one reads
# its files when it is opened. An age change still makes the recording "Not
# analyzed" (the age is part of the analysis key: the SVT rate bound is
# 220 - age); the window's tabs keep their results until it is opened again.
# (Was a file of its own, patient_details_sync.py, until 2026-12-15.)
def _is_open_recording(window, session_dir: str) -> bool:
    """True when session_dir is the recording open in the window."""
    open_dir = getattr(window, 'session_dir', '') or ''
    if not open_dir or not session_dir:
        return False
    return (os.path.normcase(os.path.abspath(open_dir))
            == os.path.normcase(os.path.abspath(session_dir)))


def _reload_patient_details(window, session_dir: str) -> bool:
    """After Edit Details saved session_dir's details: when it is the open
    recording, read its patient details again (as HolterMainWindow.
    _load_session does on opening -- session.json, then patient.json on top)
    and show them. True when the window was updated. Never raises: the edit
    is saved by then, and the panel would report a failure to save."""
    try:
        if not _is_open_recording(window, session_dir):
            return False
        window.patient_info = _load_patient_info_from_session(window.session_dir, window.patient_info)
        if isinstance(getattr(window, '_summary', None), dict):
            window._summary['patient_info'] = dict(window.patient_info)
        _pass_patient_details_to_preview(window)
        _show_patient_details_in_session_bar(window)
    except Exception as e:
        print(f"[Edit Details] Could not show the new patient details in the open recording: {e}")
        return False
    print(f"[Edit Details] Open recording's patient details read again: "
          f"{window.patient_info.get('name', '')} / {window.patient_info.get('age', '')} / "
          f"{window.patient_info.get('gender', '')}")
    return True


def _pass_patient_details_to_preview(window) -> None:
    """PREVIEW keeps its own copy of the details (HolterInsightPanel.
    update_text, part of its preview key)."""
    panel = getattr(window, '_insight_panel', None)
    if panel is not None:
        panel.update_text(window.patient_info, getattr(window, '_summary', None) or {})


def _show_patient_details_in_session_bar(window) -> None:
    """The Patient / Doctor chips, the same text as HolterMainWindow.
    _refresh_ui writes."""
    info = window.patient_info or {}
    chip = getattr(window, '_patient_chip', None)
    if chip is not None:
        name = info.get("patient_name") or info.get("name") or "Unknown Patient"
        chip.setText(_chip_html("Patient", name, UI_SUCCESS))
    chip = getattr(window, '_doctor_chip', None)
    if chip is not None:
        chip.setText(_chip_html("Doctor", info.get("doctor") or "No referring doctor"))



def _metrics_duration_sec(metrics_list: list) -> float:
    return float(sum(m.get('duration', 0.0) or 0.0 for m in metrics_list))


def _normalize_beat_class(label) -> str:
    """Map recorded beat labels into the compact class buttons used by the UI."""
    raw = str(label or "").strip().upper()
    if not raw:
        return "Other"
    if raw in {"N", "NORMAL", "SINUS"}:
        return "N"
    if raw.startswith("S") or "SV" in raw or "PAC" in raw:
        return "S"
    if raw.startswith("V") or "PVC" in raw or "VENT" in raw:
        return "V"
    # The auto "Pause" beat label (RR >= 4 s, analysis_worker._label_beat)
    # is not a paced beat, but it starts with "P" and so fell into the
    # Paced button below.  It goes to "Other", like the auto Tachy and
    # Brady labels, so "P" holds paced beats only.
    if raw.startswith("PAUSE"):
        return "Other"
    if raw.startswith("P") or "PACED" in raw:
        return "P"
    if "AF" in raw or "AFL" in raw or raw in {"F", "Q"}:
        return "AF"
    if raw in {"X", "ART", "ARTIFACT", "NOISE"} or "ARTIFACT" in raw or "NOISE" in raw:
        return "X"
    if raw == "OTHER":
        return "Other"
    return "Other"


def _class_matches_filter(beat_class: str, filter_key: str) -> bool:
    if filter_key == "all":
        return True
    if filter_key == "AF":
        return beat_class == "AF"
    if filter_key == "Other":
        return beat_class == "Other"
    return beat_class == filter_key


def _template_filter_key(label: str) -> str:
    """Normalize template labels into the UI filter keys."""
    return _normalize_beat_class(label)

try:
    from .theme import (
        ADC_TO_MV,
        COL_BEAT_S,
        COL_BG,
        COL_BLACK,
        COL_BTN_ACTIVE_BG,
        COL_BTN_ACTIVE_TEXT,
        COL_DARK,
        COL_GRAY,
        COL_GREEN,
        COL_GREEN_DRK,
        COL_GREEN_MID,
        COL_GRID_MAJOR,
        COL_GRID_MINOR,
        COL_RED,
        COL_TEXT,
        COL_TIMESTAMP,
        COL_WAVE_ORANGE,
        COL_WAVE_RED,
        COL_WHITE,
        COL_YELLOW,
        GAINS,
        PAPER_SPEEDS,
        TOOL_CALIPER,
        TOOL_MAGNIFY,
        TOOL_RULER,
        TOOL_SELECT,
    )
    from .tool_engine import (
        ECGToolEngine,
        amplitude_mv_from_pixels,
        caliper_label,
        canonical_tool,
        hint as tool_hint,
        interval_ms_from_pixels,
        ruler_label,
        tool_specs,
        tooltip as tool_tooltip,
    )
    from .session_store import append_annotation, load_annotations, load_events, load_metrics, read_session_metadata
    from .summary_utils import derive_hr_focus_summary
except ImportError:
    from ecg.holter.theme import (
        ADC_TO_MV,
        COL_BEAT_S,
        COL_BG,
        COL_BLACK,
        COL_BTN_ACTIVE_BG,
        COL_BTN_ACTIVE_TEXT,
        COL_DARK,
        COL_GRAY,
        COL_GREEN,
        COL_GREEN_DRK,
        COL_GREEN_MID,
        COL_GRID_MAJOR,
        COL_GRID_MINOR,
        COL_RED,
        COL_TEXT,
        COL_TIMESTAMP,
        COL_WAVE_ORANGE,
        COL_WAVE_RED,
        COL_WHITE,
        COL_YELLOW,
        GAINS,
        PAPER_SPEEDS,
        TOOL_CALIPER,
        TOOL_MAGNIFY,
        TOOL_RULER,
        TOOL_SELECT,
    )
    from ecg.holter.tool_engine import (
        ECGToolEngine,
        amplitude_mv_from_pixels,
        caliper_label,
        canonical_tool,
        hint as tool_hint,
        interval_ms_from_pixels,
        ruler_label,
        tool_specs,
        tooltip as tool_tooltip,
    )
    from ecg.holter.session_store import append_annotation, load_annotations, load_events, load_metrics, read_session_metadata
    from ecg.holter.summary_utils import derive_hr_focus_summary

# Professional UI palette (kept separate from signal colors).
UI_BG = "#0B1220"
UI_PANEL = "#0F1A2E"
UI_PANEL_ALT = "#13213A"
UI_CARD = "#101B2F"
UI_BORDER = "#243552"
UI_TEXT = "#E6EDF7"
UI_MUTED = "#9AAECB"
UI_ACCENT = "#2F80ED"
UI_ACCENT_HOVER = "#4B96FA"
UI_SUCCESS = "#16C172"
UI_WARNING = "#F59E0B"


def _style_btn(bg=UI_PANEL_ALT, fg=UI_TEXT, hover="#1A2C49"):
    return f"""
        QPushButton {{
            background: {bg};
            color: {fg};
            border: 1px solid {UI_BORDER};
            border-radius: 8px;
            padding: 7px 14px;
            font-size: 12px;
            font-weight: bold;
        }}
        QPushButton:hover {{
            background: {hover};
            color: {UI_TEXT};
        }}
        QPushButton:pressed {{ background: {bg}; border: 1px solid {UI_ACCENT_HOVER}; }}
        QPushButton:disabled {{ background: #1A2233; color: #5F708A; border: 1px solid #2A3953; }}
    """


def _chip_html(caption: str, value, value_color: str = UI_TEXT) -> str:
    """Header chip text: small muted caption, then the value in bold."""
    from html import escape
    return (f"<span style='color:{UI_MUTED};font-size:9px;font-weight:700;letter-spacing:1px;'>{escape(caption.upper())}</span>"
            f"&nbsp;&nbsp;<span style='color:{value_color};font-size:11px;font-weight:700;'>{escape(str(value))}</span>")


def _chip_style(accent: str = UI_BORDER) -> str:
    return (f"QLabel{{background:{UI_PANEL};border:1px solid {UI_BORDER};border-left:3px solid {accent};"
            f"border-radius:6px;padding:5px 12px;}}")


def _style_bar_btn() -> str:
    return f"""
        QPushButton {{
            background: {UI_PANEL_ALT}; color: {UI_TEXT};
            border: 1px solid {UI_BORDER}; border-radius: 6px;
            padding: 4px 14px; font-size: 11px; font-weight: 700;
        }}
        QPushButton:hover {{ background: #1A2C49; border-color: {UI_ACCENT}; }}
        QPushButton:pressed {{ background: {UI_PANEL}; border-color: {UI_ACCENT_HOVER}; }}
        QPushButton:checked {{ background: {UI_ACCENT}; border-color: #5EA4FF; color: {UI_TEXT}; }}
        QPushButton:disabled {{ background: #1A2233; color: #5F708A; border-color: #2A3953; }}
    """


def _style_active_btn():
    return f"""
        QPushButton {{
            background: {UI_ACCENT};
            color: {UI_TEXT};
            border: 1px solid #5EA4FF;
            border-radius: 8px;
            padding: 7px 14px;
            font-size: 12px;
            font-weight: bold;
        }}
        QPushButton:hover {{ background: {UI_ACCENT_HOVER}; }}
    """


def _table_style():
    return f"""
        QTableWidget {{
            background: {UI_PANEL};
            alternate-background-color: {UI_PANEL_ALT};
            color: {UI_TEXT};
            gridline-color: {UI_BORDER};
            font-size: 12px;
            border: 1px solid {UI_BORDER};
            selection-background-color: #1E3A5F;
            selection-color: {UI_TEXT};
        }}
        QHeaderView::section {{
            background: {UI_PANEL_ALT};
            color: {UI_MUTED};
            font-size: 11px;
            font-weight: bold;
            padding: 6px;
            border: 1px solid {UI_BORDER};
        }}
        QTableWidget::item {{ padding: 5px; border: none; }}
        QScrollBar:vertical {{
            border: none;
            background: {UI_PANEL_ALT};
            width: 10px;
            margin: 0px;
        }}
        QScrollBar::handle:vertical {{
            background: {UI_BORDER};
            min-height: 20px;
            border-radius: 5px;
        }}
        QScrollBar::handle:vertical:hover {{
            background: {UI_MUTED};
        }}
        QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
            height: 0px;
        }}
        QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{
            background: none;
        }}
        QScrollBar:horizontal {{
            border: none;
            background: {UI_PANEL_ALT};
            height: 10px;
            margin: 0px;
        }}
        QScrollBar::handle:horizontal {{
            background: {UI_BORDER};
            min-width: 20px;
            border-radius: 5px;
        }}
        QScrollBar::handle:horizontal:hover {{
            background: {UI_MUTED};
        }}
        QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{
            width: 0px;
        }}
        QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal {{
            background: none;
        }}
    """


def _show_message_box(parent, icon, title, text, buttons=QMessageBox.Ok, default_button=QMessageBox.NoButton):
    """The app's message box (panels.holter_hrv.themed_message_box): its own
    'QMessageBox QPushButton' style did not reach the buttons under a
    styled parent -- the OK read black on #0B1220 (2026-12-04)."""
    from .panels.holter_hrv import themed_message_box
    return themed_message_box(parent, icon, title, text, buttons, default_button)


# EDIT SEGMENTS' segment strip length, seconds (the user's default, 2026-12-07)
_SEGMENT_STRIP_SEC = 7.0


def _sec_to_hms(s: float) -> str:
    h = int(s // 3600); m = int((s % 3600) // 60); sec = int(s % 60)
    return f"{h:02d}:{m:02d}:{sec:02d}"


def _format_system_time(session_dir: str, chunk_timestamp: float) -> str:
    """Convert relative timestamp to actual system wall-clock time."""
    if not session_dir:
        return _sec_to_hms(chunk_timestamp)
    try:
        index_path = os.path.join(session_dir, 'recording_index.json')
        if os.path.exists(index_path):
            with open(index_path, 'r') as f:
                index_data = json.load(f)
            start_time = index_data.get('start_time')
            if start_time:
                system_time = datetime.fromtimestamp(start_time + chunk_timestamp)
                return system_time.strftime('%H:%M:%S')
    except Exception as e:
        print(f"[HolterUI] Error reading system time: {e}")
    return _sec_to_hms(chunk_timestamp)


def _get_recording_start_end_times(session_dir: str, duration_sec: float) -> tuple:
    """Return recording start and end date-time strings."""
    if not session_dir:
        return "Unknown", "Unknown"
    try:
        index_path = os.path.join(session_dir, 'recording_index.json')
        if os.path.exists(index_path):
            with open(index_path, 'r') as f:
                index_data = json.load(f)
            start_time = index_data.get('start_time')
            if start_time:
                start_dt = datetime.fromtimestamp(start_time)
                end_dt = datetime.fromtimestamp(start_time + duration_sec)
                return start_dt.strftime('%Y-%m-%d %H:%M:%S'), end_dt.strftime('%Y-%m-%d %H:%M:%S')
    except Exception as e:
        print(f"[HolterUI] Error reading recording start/end times: {e}")
    return "Unknown", "Unknown"



# -----------------------------------------------------------------------------
# 1. HOLTER START DIALOG
# -----------------------------------------------------------------------------

class _EcgSetupHeader(QFrame):
    """Header of HolterStartDialog: the title over a strip of ECG paper with
    a green P-QRS-T trace running across it. Painted, no image files."""

    def __init__(self, title: str, tagline: str, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(118)
        self.setAttribute(Qt.WA_StyledBackground, False)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(24, 16, 24, 14)
        lay.setSpacing(2)
        t = QLabel(title)
        t.setStyleSheet(f"background:transparent;border:none;color:{COL_GREEN};"
                        f"font-size:21px;font-weight:800;letter-spacing:0.5px;")
        s = QLabel(tagline)
        s.setStyleSheet("background:transparent;border:none;color:#7FD9A0;"
                        "font-size:10px;font-weight:700;letter-spacing:2px;")
        lay.addWidget(t)
        lay.addWidget(s)
        lay.addStretch(1)

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        r = self.rect().adjusted(1, 1, -1, -1)
        path = QPainterPath()
        path.addRoundedRect(QRectF(r), 10, 10)
        p.fillPath(path, QColor(COL_GRAY))
        p.setClipPath(path)

        # ECG paper grid: 1 mm minor lines, every 5th line major.
        step = 8
        for i, x in enumerate(range(r.left(), r.right(), step)):
            p.setPen(QPen(QColor(0, 255, 0, 34 if i % 5 == 0 else 14), 1))
            p.drawLine(x, r.top(), x, r.bottom())
        for i, y in enumerate(range(r.top(), r.bottom(), step)):
            p.setPen(QPen(QColor(0, 255, 0, 34 if i % 5 == 0 else 14), 1))
            p.drawLine(r.left(), y, r.right(), y)

        # P-QRS-T beats along the lower part of the header.
        base = r.bottom() - 26
        beat = [(0, 0), (10, 0), (16, -5), (22, 0), (30, 0), (33, 4), (37, -30),
                (41, 10), (45, 0), (56, 0), (66, -9), (76, 0), (96, 0)]
        # Whole beats across the full width, the leftover split evenly at
        # both ends so the trace sits centred in the header.
        beat_w = beat[-1][0]
        n_beats = max(1, int(r.width() // beat_w))
        x0 = r.left() + (r.width() - n_beats * beat_w) / 2.0
        trace = QPainterPath()
        trace.moveTo(r.left(), base)
        trace.lineTo(x0, base)
        for _ in range(n_beats):
            for dx, dy in beat:
                trace.lineTo(x0 + dx, base + dy)
            x0 += beat_w
        trace.lineTo(r.right(), base)
        glow = QPen(QColor(0, 255, 0, 45), 6)
        glow.setJoinStyle(Qt.RoundJoin)
        p.setPen(glow)
        p.drawPath(trace)
        line = QPen(QColor(COL_GREEN), 1.6)
        line.setJoinStyle(Qt.RoundJoin)
        p.setPen(line)
        p.drawPath(trace)

        p.setClipping(False)
        p.setPen(QPen(QColor(COL_GREEN), 2))
        p.drawPath(path)
        p.end()


class HolterStartDialog(QDialog):
    # Colours of this dialog only (the green / dark / orange theme as before).
    _CARD_BG = "#1A2230"
    _FIELD_BG = COL_DARK
    _FIELD_BORDER = "#4A5568"
    _LABEL = "#8FE3AE"

    def __init__(self, parent=None, patient_info: dict = None, output_dir: str = "recordings"):
        super().__init__(parent)
        self.setWindowTitle("Comprehensive ECG Analysis - Setup")
        self.setMinimumWidth(640)
        self.setStyleSheet(f"""
            QDialog {{ background: #0F1724; color: {COL_WHITE}; }}
            QLabel {{ background: transparent; border: none; }}
            QToolTip {{ background: {COL_DARK}; color: {COL_WHITE}; border: 1px solid {COL_GREEN}; }}
        """)
        self.output_dir = output_dir
        self._result_info = None
        self._result_duration = 24
        self._result_dir = output_dir
        self._build_ui(patient_info or {})

    # -- small builders -------------------------------------------------------
    def _field_style(self, widget: str) -> str:
        return f"""
            {widget} {{
                border: 1px solid {self._FIELD_BORDER}; border-radius: 6px;
                padding: 8px 10px; font-size: 13px;
                background: {self._FIELD_BG}; color: {COL_GREEN};
                selection-background-color: #1F7A45; selection-color: {COL_WHITE};
            }}
            {widget}:hover {{ border-color: #6B7A90; }}
            {widget}:focus {{ border: 1px solid {COL_GREEN}; background: #383838; }}
        """ + (f"QLineEdit:read-only {{ color: #B7F5CB; background: #2C2C2C; }}" if widget == "QLineEdit" else "")

    @staticmethod
    def _arrow_png() -> str:
        """Path of a small green down-arrow PNG for the combo boxes (Qt
        style sheets take an image file for it), drawn once per run."""
        import tempfile
        path = os.path.join(tempfile.gettempdir(), "holter_setup_combo_arrow.png")
        if not os.path.exists(path):
            pm = QPixmap(24, 16)
            pm.fill(Qt.transparent)
            p = QPainter(pm)
            p.setRenderHint(QPainter.Antialiasing)
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(COL_GREEN))
            p.drawPolygon(QPointF(2, 3), QPointF(22, 3), QPointF(12, 14))
            p.end()
            pm.save(path, "PNG")
        return path.replace("\\", "/")

    def _combo_style(self) -> str:
        return self._field_style("QComboBox") + f"""
            QComboBox::drop-down {{
                subcontrol-origin: padding; subcontrol-position: center right;
                width: 30px; border-left: 1px solid {self._FIELD_BORDER};
                border-top-right-radius: 6px; border-bottom-right-radius: 6px;
                background: #2A2A2A;
            }}
            QComboBox::down-arrow {{ image: url("{self._arrow_png()}"); width: 12px; height: 8px; }}
            QComboBox QAbstractItemView {{
                background: {COL_DARK}; color: {COL_WHITE}; outline: 0;
                border: 1px solid {COL_GREEN}; padding: 4px;
                selection-background-color: #1F7A45; selection-color: {COL_WHITE};
            }}
        """

    def _green_combo(self, items) -> QComboBox:
        combo = QComboBox()
        combo.addItems(items)
        combo.setMinimumHeight(38)
        combo.setStyleSheet(self._combo_style())
        pal = combo.palette()
        for role in (QPalette.Text, QPalette.ButtonText, QPalette.WindowText):
            pal.setColor(role, QColor(COL_GREEN))
        combo.setPalette(pal)
        return combo

    def _field_label(self, text: str, required: bool = False) -> QLabel:
        star = f" <span style='color:{COL_TIMESTAMP};'>*</span>" if required else ""
        lbl = QLabel(f"{text}{star}")
        lbl.setTextFormat(Qt.RichText)
        lbl.setMinimumWidth(150)
        lbl.setStyleSheet(f"font-weight:700;font-size:13px;color:{self._LABEL};")
        return lbl

    def _section(self, title: str, icon: str):
        """A card with a header strip (green bar, icon, title, divider)."""
        card = QFrame()
        card.setObjectName("setupCard")
        card.setStyleSheet(f"QFrame#setupCard{{background:{self._CARD_BG};border:1px solid #2E3B4E;"
                           f"border-radius:10px;}}")
        outer = QVBoxLayout(card)
        outer.setContentsMargins(18, 14, 18, 16)
        outer.setSpacing(12)
        head = QHBoxLayout()
        head.setSpacing(10)
        bar = QFrame()
        bar.setFixedSize(4, 18)
        bar.setStyleSheet(f"background:{COL_GREEN};border-radius:2px;")
        ic = QLabel(icon)
        ic.setStyleSheet(f"font-size:15px;color:{COL_GREEN};")
        tl = QLabel(title.upper())
        tl.setStyleSheet(f"font-size:12px;font-weight:800;letter-spacing:2px;color:{COL_GREEN};")
        line = QFrame()
        line.setFixedHeight(1)
        line.setStyleSheet("background:#2E3B4E;")
        head.addWidget(bar)
        head.addWidget(ic)
        head.addWidget(tl)
        head.addWidget(line, 1)
        outer.addLayout(head)
        grid = QGridLayout()
        grid.setHorizontalSpacing(14)
        grid.setVerticalSpacing(10)
        grid.setColumnStretch(1, 1)
        outer.addLayout(grid)
        return card, grid

    # -- UI ---------------------------------------------------------------------
    def _build_ui(self, info: dict):
        layout = QVBoxLayout(self)
        layout.setSpacing(14)
        layout.setContentsMargins(22, 22, 22, 22)

        layout.addWidget(_EcgSetupHeader("Comprehensive ECG Analysis - Professional Setup",
                                         "12-LEAD HOLTER  •  PATIENT & STUDY CONFIGURATION"))

        subtitle = QLabel("Enter patient details, choose study duration, and launch the 12-lead ECG workspace.")
        subtitle.setWordWrap(True)
        subtitle.setStyleSheet("color:#C9D3DF;font-size:13px;padding:0 4px;")
        layout.addWidget(subtitle)

        # Patient info card
        pg, pg_layout = self._section("Patient Information", "♥")

        fields = [
            ("Patient Name", "patient_name", info.get("patient_name", ""), "Full name", True),
            ("Age", "age", str(info.get("age", "")), "Years", False),
            ("Email", "email", info.get("email", ""), "name@example.com", False),
            ("Doctor", "doctor", info.get("doctor", ""), "Referring physician", False),
            ("Organisation", "org", info.get("Org.", info.get("org", "")), "Hospital / clinic", False),
            ("Phone", "phone", info.get("doctor_mobile", info.get("phone", "")), "Contact number", False),
        ]
        placeholder_pal = QPalette()
        placeholder_pal.setColor(QPalette.PlaceholderText, QColor("#7A8699"))
        self._fields = {}
        for row, (label, key, default, hint, required) in enumerate(fields):
            edit = QLineEdit(default)
            edit.setPlaceholderText(hint)
            edit.setPalette(placeholder_pal)
            edit.setMinimumHeight(38)
            edit.setStyleSheet(self._field_style("QLineEdit"))
            pg_layout.addWidget(self._field_label(label, required), row, 0)
            pg_layout.addWidget(edit, row, 1)
            self._fields[key] = edit

        self._gender = self._green_combo(["Select", "Male", "Female", "Other"])
        idx = self._gender.findText(info.get("gender", info.get("sex", "Select")))
        if idx >= 0: self._gender.setCurrentIndex(idx)
        pg_layout.addWidget(self._field_label("Gender"), len(fields), 0)
        pg_layout.addWidget(self._gender, len(fields), 1)
        layout.addWidget(pg)

        # Recording settings card
        rg, rg_layout = self._section("Recording Settings", "⏱")

        self._duration = self._green_combo(["24 hours", "48 hours", "Custom"])
        self._duration.currentTextChanged.connect(lambda t: self._custom_hours.setVisible(t == "Custom"))
        rg_layout.addWidget(self._field_label("Duration"), 0, 0)
        rg_layout.addWidget(self._duration, 0, 1)

        self._custom_hours = QSpinBox()
        self._custom_hours.setRange(1, 72)
        self._custom_hours.setValue(24)
        self._custom_hours.setSuffix(" hours")
        self._custom_hours.setVisible(False)
        self._custom_hours.setMinimumHeight(38)
        self._custom_hours.setStyleSheet(self._field_style("QSpinBox"))
        rg_layout.addWidget(self._custom_hours, 1, 1)

        rg_layout.addWidget(self._field_label("Output Directory"), 2, 0)
        dir_row = QHBoxLayout()
        dir_row.setSpacing(8)
        # Read-only field: same text() / setText() as the old label, but a
        # long path scrolls inside the box instead of stretching the dialog.
        self._dir_label = QLineEdit(self.output_dir)
        self._dir_label.setReadOnly(True)
        self._dir_label.setToolTip(self.output_dir)
        self._dir_label.setMinimumHeight(38)
        self._dir_label.setCursorPosition(0)
        self._dir_label.setStyleSheet(self._field_style("QLineEdit") + "QLineEdit{font-size:12px;}")
        self._dir_label.textChanged.connect(self._dir_label.setToolTip)
        dir_row.addWidget(self._dir_label, 1)
        browse_btn = QPushButton("\U0001F4C1  Browse")
        browse_btn.setCursor(Qt.PointingHandCursor)
        browse_btn.setMinimumHeight(38)
        browse_btn.setStyleSheet(f"""
            QPushButton {{
                background: #24324A; color: {COL_WHITE};
                border: 1px solid #3B4F70; border-radius: 6px;
                padding: 0 16px; font-size: 12px; font-weight: 700;
            }}
            QPushButton:hover {{ background: #2D3F5C; border-color: {COL_GREEN}; color: {COL_GREEN}; }}
            QPushButton:pressed {{ background: #1C2840; }}
        """)
        browse_btn.clicked.connect(self._browse_dir)
        dir_row.addWidget(browse_btn)
        rg_layout.addLayout(dir_row, 2, 1)

        rg_layout.addWidget(self._field_label("Recorded Sessions"), 3, 0)
        self._rec_count_label = QLabel("")
        self._rec_count_label.setStyleSheet(
            f"QLabel{{font-size:12px;color:{COL_GREEN};font-weight:800;background:#123222;"
            f"border:1px solid #1F7A45;border-radius:12px;padding:4px 14px;}}")
        count_row = QHBoxLayout()
        count_row.addWidget(self._rec_count_label)
        count_row.addStretch(1)
        rg_layout.addLayout(count_row, 3, 1)
        self._refresh_rec_count()
        layout.addWidget(rg)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(12)
        cancel_btn = QPushButton("Cancel")
        cancel_btn.setCursor(Qt.PointingHandCursor)
        cancel_btn.setMinimumSize(120, 50)
        cancel_btn.setStyleSheet(f"""
            QPushButton {{
                background: {COL_GRAY}; color: {COL_WHITE};
                border: 1px solid #555555; border-radius: 8px;
                padding: 0 22px; font-size: 13px; font-weight: 700;
            }}
            QPushButton:hover {{ background: #454545; border-color: #888888; }}
            QPushButton:pressed {{ background: #2F2F2F; }}
        """)
        cancel_btn.clicked.connect(self.reject)
        start_btn = QPushButton("Save Recording")
        start_btn.setCursor(Qt.PointingHandCursor)
        start_btn.setStyleSheet(f"""
            QPushButton {{
                background: qlineargradient(x1:0,y1:0,x2:1,y2:0,
                    stop:0 #ff6600, stop:1 #e65c00);
                color: white;
                border: 1px solid #ff8533;
                border-radius: 8px;
                padding: 14px 24px;
                font-size: 15px;
                font-weight: 800;
                letter-spacing: 0.5px;
            }}
            QPushButton:hover {{ background: qlineargradient(x1:0,y1:0,x2:1,y2:0,
                    stop:0 #ff7a26, stop:1 #ff6a14); border-color: #ffb07a; }}
            QPushButton:pressed {{ background: #cc5200; }}
        """)
        start_btn.setMinimumHeight(50)
        start_btn.setDefault(True)
        start_btn.clicked.connect(self._on_start)
        btn_row.addWidget(cancel_btn)
        btn_row.addWidget(start_btn, 1)
        layout.addLayout(btn_row)

        hint = QLabel(f"<span style='color:{COL_TIMESTAMP};'>*</span> Required field")
        hint.setStyleSheet("color:#7A8699;font-size:11px;padding:0 4px;")
        layout.addWidget(hint)

    def _browse_dir(self):
        d = QFileDialog.getExistingDirectory(self, "Select Output Directory", self.output_dir)
        if d:
            self._result_dir = d
            self._dir_label.setText(d)
            self._refresh_rec_count()

    def _refresh_rec_count(self):
        root = getattr(self, '_result_dir', self.output_dir)
        count = 0
        try:
            if os.path.isdir(root):
                for name in os.listdir(root):
                    if os.path.exists(os.path.join(root, name, "recording.ecgh")):
                        count += 1
        except Exception:
            pass
        self._rec_count_label.setText(f"{count} completed recording(s)")

    def _on_start(self):
        info = {key: field.text().strip() for key, field in self._fields.items()}
        info['gender'] = self._gender.currentText()
        info['sex'] = info['gender']
        info['name'] = info.get('patient_name', 'Unknown')
        info['Org.'] = info.get('org', '')
        if not info.get('patient_name'):
            _show_message_box(self, QMessageBox.Warning, "Missing Name", "Please enter the patient name.")
            return
        dur_text = self._duration.currentText()
        if dur_text == "24 hours": self._result_duration = 24
        elif dur_text == "48 hours": self._result_duration = 48
        else: self._result_duration = self._custom_hours.value()
        self._result_info = info
        self._result_dir = self._dir_label.text()
        self.accept()

    def get_result(self):
        if self._result_info:
            return self._result_info, self._result_duration, self._result_dir
        return None


def _discard_session_dir(session_dir: str) -> bool:
    """Delete one finished recording's folder. Only a folder directly under
    a 'recordings' directory that holds a recording (recording.ecgh or
    session.json) is ever removed -- anything else is left alone and
    reported as not discarded. True when the folder is gone."""
    try:
        path = os.path.abspath(session_dir or "")
        if not path or not os.path.isdir(path):
            return False
        if os.path.basename(os.path.dirname(path)).lower() != "recordings":
            return False
        if not (os.path.exists(os.path.join(path, "recording.ecgh"))
                or os.path.exists(os.path.join(path, "session.json"))):
            return False
        for attempt in range(3):
            try:
                shutil.rmtree(path)
                return True
            except Exception:
                # Windows: a file handle released a moment ago can still
                # block the delete briefly.
                gc.collect()
                time.sleep(0.3)
        return not os.path.exists(path)
    except Exception as e:
        print(f"[Comprehensive] could not discard {session_dir}: {e}")
        return False


def ask_recording_details_or_discard(parent, session_dir: str, patient_info: dict = None):
    """After a recording stops: ask for its patient details. Closing the
    details dialog (X or Cancel) does NOT save the recording -- after a
    Yes/No confirmation (deleting it cannot be undone) the recording folder
    is deleted; No reopens the details dialog. Returns the entered patient
    info, or None when the recording was discarded."""
    info = dict(patient_info or {})
    while True:
        dialog = HolterStartDialog(parent, patient_info=info, output_dir=session_dir)
        dialog.setWindowTitle("Save Comprehensive ECG Analysis Recording Details")
        if dialog.exec_() == QDialog.Accepted and dialog.get_result():
            return dialog.get_result()[0]
        answer = _show_message_box(
            parent, QMessageBox.Warning, "Discard Recording?",
            "The recording details were not saved.\n\n"
            "Discard this recording? It will be deleted and cannot be recovered.",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if answer == QMessageBox.Yes:
            if not _discard_session_dir(session_dir):
                _show_message_box(
                    parent, QMessageBox.Warning, "Discard Recording",
                    f"The recording could not be deleted:\n{session_dir}")
            return None


# -----------------------------------------------------------------------------
# 2. HOLTER STATUS BAR  (Live recording indicator)
# -----------------------------------------------------------------------------

class HolterStatusBar(QFrame):
    stop_requested = pyqtSignal()

    def __init__(self, parent=None, target_hours: int = 24):
        super().__init__(parent)
        self.target_hours = target_hours
        self._start_time = time.time()
        self._blink_state = True
        self.setFixedHeight(52)
        self.setStyleSheet(f"QFrame{{background:{COL_BLACK};border-bottom:2px solid {COL_GREEN};}}")
        self._build_ui()
        self._blink_timer = QTimer(self)
        self._blink_timer.timeout.connect(self._blink)
        self._blink_timer.start(800)
        self._elapsed_timer = QTimer(self)
        self._elapsed_timer.timeout.connect(self._update_elapsed)
        self._elapsed_timer.start(1000)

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
        layout.setContentsMargins(15, 4, 15, 4)
        layout.setSpacing(18)

        self._rec_label = QLabel("REC")
        self._rec_label.setStyleSheet(f"color:{COL_GREEN};font-size:15px;font-weight:bold;")
        layout.addWidget(self._rec_label)

        self._time_label = QLabel("00:00:00")
        self._time_label.setStyleSheet(f"color:{COL_GREEN};font-size:18px;font-weight:bold;font-family:monospace;")
        layout.addWidget(self._time_label)

        tgt = QLabel(f"/ {self.target_hours:02d}:00:00")
        tgt.setStyleSheet(f"color:{COL_GREEN_DRK};font-size:12px;")
        layout.addWidget(tgt)

        sep = QLabel("|")
        sep.setStyleSheet(f"color:{COL_GREEN_DRK};")
        layout.addWidget(sep)

        bpm_lbl = QLabel("BPM:")
        bpm_lbl.setStyleSheet(f"color:{COL_GREEN};font-size:12px;")
        layout.addWidget(bpm_lbl)
        self._bpm_label = QLabel("-")
        self._bpm_label.setStyleSheet(f"color:{COL_GREEN};font-size:18px;font-weight:bold;")
        layout.addWidget(self._bpm_label)

        sep2 = QLabel("|")
        sep2.setStyleSheet(f"color:{COL_GREEN_DRK};")
        layout.addWidget(sep2)

        ev_lbl = QLabel("Events:")
        ev_lbl.setStyleSheet(f"color:{COL_GREEN};font-size:12px;")
        layout.addWidget(ev_lbl)
        self._arrhy_label = QLabel("None detected")
        self._arrhy_label.setStyleSheet(f"color:{COL_GREEN};font-size:12px;font-weight:bold;")
        self._arrhy_label.setMaximumWidth(380)
        layout.addWidget(self._arrhy_label, 1)

        self._progress = QProgressBar()
        self._progress.setRange(0, self.target_hours * 3600)
        self._progress.setValue(0)
        self._progress.setFixedWidth(140)
        self._progress.setFixedHeight(12)
        self._progress.setStyleSheet(f"""
            QProgressBar{{background:{COL_DARK};border-radius:6px;border:1px solid {COL_GREEN_DRK};}}
            QProgressBar::chunk{{background:{COL_GREEN};border-radius:5px;}}
        """)
        self._progress.setTextVisible(False)
        layout.addWidget(self._progress)

        stop_btn = QPushButton("Stop")
        stop_btn.setStyleSheet(_style_btn(COL_GREEN_DRK, COL_WHITE, COL_GREEN))
        stop_btn.setFixedHeight(34)
        stop_btn.clicked.connect(self.stop_requested)
        layout.addWidget(stop_btn)

    def _blink(self):
        self._blink_state = not self._blink_state
        color = COL_GREEN if self._blink_state else COL_GREEN_DRK
        self._rec_label.setStyleSheet(f"color:{color};font-size:15px;font-weight:bold;")

    def _update_elapsed(self):
        elapsed = int(time.time() - self._start_time)
        h = elapsed // 3600; m = (elapsed % 3600) // 60; s = elapsed % 60
        self._time_label.setText(f"{h:02d}:{m:02d}:{s:02d}")
        self._progress.setValue(min(elapsed, self.target_hours * 3600))

    def update_stats(self, bpm: float, arrhythmias: List[str]):
        if bpm > 0:
            self._bpm_label.setText(f"{bpm:.0f}")
        if arrhythmias:
            self._arrhy_label.setText("  |  ".join(arrhythmias[:3]))

    def cleanup(self):
        self._blink_timer.stop()
        self._elapsed_timer.stop()


# -----------------------------------------------------------------------------
# 3. HOLTER SUMMARY CARDS
# -----------------------------------------------------------------------------

class HolterSummaryCards(QFrame):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._value_labels = {}
        self._card_frames = []
        self._grid = None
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
        self._grid = QGridLayout(self)
        self._grid.setContentsMargins(12, 10, 12, 10)
        self._grid.setHorizontalSpacing(10)
        self._grid.setVerticalSpacing(10)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Minimum)

        cards = [
            ("Average HR", "avg_hr", "bpm"),
            ("Min / Max HR", "range_hr", "bpm"),
            ("Total Beats", "beats", ""),
            ("Pauses", "pauses", "events"),
            ("Signal Quality", "quality", "%"),
            ("HRV SDNN", "sdnn", "ms"),
            ("rMSSD", "rmssd", "ms"),
            ("Longest RR", "longest_rr", "s"),
        ]
        for idx, (title, key, unit) in enumerate(cards):
            frame = QFrame()
            frame.setStyleSheet(
                f"QFrame{{background:{UI_CARD};border:1px solid {UI_BORDER};border-radius:10px;}}"
            )
            frame.setMinimumHeight(74)
            box = QVBoxLayout(frame)
            box.setContentsMargins(12, 10, 12, 10)
            box.setSpacing(3)
            lbl = QLabel(title)
            lbl.setStyleSheet(f"color:{UI_MUTED};font-size:11px;font-weight:600;border:none;")
            val = QLabel("-")
            val.setStyleSheet(f"color:{UI_TEXT};font-size:21px;font-weight:700;border:none;")
            unit_lbl = QLabel(unit)
            unit_lbl.setStyleSheet(f"color:{UI_SUCCESS};font-size:10px;font-weight:700;border:none;")
            box.addWidget(lbl)
            box.addWidget(val)
            box.addWidget(unit_lbl)
            self._value_labels[key] = val
            self._card_frames.append(frame)
        self._relayout_cards()

    def _relayout_cards(self):
        if self._grid is None:
            return
        while self._grid.count():
            item = self._grid.takeAt(0)
            w = item.widget()
            if w is not None:
                w.setParent(self)

        width = max(1, self.width())
        if width >= 1400:
            cols = 4
        elif width >= 1050:
            cols = 3
        elif width >= 700:
            cols = 2
        else:
            cols = 1

        for idx, frame in enumerate(self._card_frames):
            self._grid.addWidget(frame, idx // cols, idx % cols)

        rows = int(math.ceil(len(self._card_frames) / float(cols)))
        self.setMinimumHeight(rows * 84 + 24)

    def update_summary(self, s: dict):
        self._value_labels["avg_hr"].setText(f"{s.get('avg_hr', 0):.0f}")
        self._value_labels["range_hr"].setText(f"{s.get('min_hr', 0):.0f} / {s.get('max_hr', 0):.0f}")
        self._value_labels["beats"].setText(f"{s.get('total_beats', 0):,}")
        self._value_labels["pauses"].setText(str(s.get("pauses", 0)))
        self._value_labels["quality"].setText(f"{s.get('avg_quality', 0) * 100:.1f}")
        self._value_labels["sdnn"].setText(f"{s.get('sdnn', 0):.1f}")
        self._value_labels["rmssd"].setText(f"{s.get('rmssd', 0):.1f}")
        self._value_labels["longest_rr"].setText(f"{s.get('longest_rr_ms', 0) / 1000:.2f}")
    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._relayout_cards()

from .panels.holter_widgets import ECGStripCanvas, HistogramCanvas, LorenzCanvas, MagnifierOverlay, STCanvas, STTMarkerCanvas, HolterRRTrendCanvas, HRTrendCanvas
from .panels.holter_overview import HolterExpertReviewPanel
from .panels.holter_replay import HolterReplayPanel
from .panels.holter_template import HolterBeatTemplatePanel, TemplateCardWidget, _TemplateMetricCard
from .panels.holter_histogram import HolterHistogramPanel
from .panels.holter_lorenz import HolterLorenzPanel
from .panels.holter_af import HolterAFPanel
from .panels.holter_events import HolterEventsPanel
from .panels.holter_st import HolterSTPanel
from .panels.holter_edit_event import HolterEditEventPanel
from .panels.holter_edit_segments import HolterEditSegmentsPanel
from .panels.holter_report_table import HolterReportTablePanel
from .panels.holter_recordings import HolterRecordManagementPanel
from .panels.holter_preview import HolterInsightPanel
from .panels.holter_edit_preview import HolterEditPreviewPanel
from .panels.holter_hrv import HolterHRVPanel
from .panels.holter_utilities import HolterUtilitiesPanel
from .panels.holter_record_settings import HolterRecordSettingsPanel

# -----------------------------------------------------------------------------
# 17. HOLTER MAIN WINDOW  - Orchestrates everything
# -----------------------------------------------------------------------------

class HolterMainWindow(QDialog):
    def __init__(self, parent=None, session_dir: str = "",
                 patient_info: dict = None,
                 writer=None,
                 live_source=None,
                 duration_hours: int = 24):
        super().__init__(parent)
        self.setWindowTitle("Comprehensive ECG Analysis Monitor & Analysis")
        self.setMinimumSize(900, 620)

        screen = QApplication.primaryScreen()
        if screen:
            g = screen.availableGeometry()
            self.resize(max(1100, int(g.width() * 0.92)), max(750, int(g.height() * 0.92)))
        else:
            self.resize(1400, 900)

        self.setWindowFlags(Qt.Window | Qt.CustomizeWindowHint | Qt.WindowTitleHint | Qt.WindowCloseButtonHint)
        from .holter_helpers import _global_style
        self.setStyleSheet(f"QDialog{{background:{UI_BG};}}" + _global_style())
        self.showMaximized()

        self.session_dir = session_dir
        self.patient_info = _normalize_patient_info(patient_info or (writer.patient_info if writer else {}))
        self._writer = writer
        self._live_source = live_source
        self._duration_hours = duration_hours
        self._replay_engine = None
        self._metrics_list = []
        self._summary = {}
        self._last_live_seq = -1
        self._tab_name_map = {}

        if not self.session_dir and writer:
            self.session_dir = getattr(writer, 'session_dir', '')

        self._load_session()
        self._build_ui()

        if self._writer:
            self._live_timer = QTimer(self)
            self._live_timer.timeout.connect(self._update_live_ui)
            self._live_timer.start(1000)

    # ---- Session loading -----------------------------------------------------------------------------

    def _load_session(self):
        self._metrics_list = []
        metadata = read_session_metadata(self.session_dir) if self.session_dir else {}
        self.patient_info = _load_patient_info_from_session(self.session_dir, self.patient_info)
        layered_metrics = load_metrics(self.session_dir) if self.session_dir else []
        if layered_metrics:
            self._metrics_list = layered_metrics
        jsonl_path = os.path.join(self.session_dir, 'metrics.jsonl') if self.session_dir else ''
        if not self._metrics_list and os.path.exists(jsonl_path):
            try:
                with open(jsonl_path) as f:
                    for line in f:
                        line = line.strip()
                        if line:
                            self._metrics_list.append(json.loads(line))
            except Exception as e:
                print(f"[HolterUI] Could not load metrics: {e}")

        ecgh_path = os.path.join(self.session_dir, 'recording.ecgh') if self.session_dir else ''
        if os.path.exists(ecgh_path):
            try:
                from .file_format import ECGHFileReader
                from .replay_engine import HolterReplayEngine
                self._replay_engine = HolterReplayEngine(ecgh_path)
                self._summary = self._replay_engine.get_summary()
            except Exception as e:
                print(f"[HolterUI] Replay engine error: {e}")
                self._summary = self._build_summary_from_metrics()
        else:
            self._summary = self._build_summary_from_metrics()
        if metadata and isinstance(metadata.get("summary"), dict):
            meta_sum = dict(metadata.get("summary"))
            if self._summary:
                meta_sum.update(self._summary)
            self._summary = meta_sum
        if self._summary is not None:
            self._summary["patient_info"] = dict(self.patient_info or {})

    def _build_summary_from_metrics(self) -> dict:
        if not self._metrics_list:
            return {}
        ml = self._metrics_list
        hr_vals = [m['hr_mean'] for m in ml if m.get('hr_mean', 0) > 0]
        beat_counts = [m.get('beat_count', 0) for m in ml]
        rr_stds = [m['rr_std'] for m in ml if m.get('rr_std', 0) > 0]
        rmssds = [m['rmssd'] for m in ml if m.get('rmssd', 0) > 0]
        pnn50s = [m['pnn50'] for m in ml if m.get('pnn50', 0) >= 0]
        qualities = [m['quality'] for m in ml if m.get('quality', 0) > 0]
        arrhy_counts: Dict[str, int] = {}
        beat_class_totals: Dict[str, int] = {}
        template_counts = []
        tachy_sec = 0.0
        brady_sec = 0.0
        for m in ml:
            for a in m.get('arrhythmias', []):
                arrhy_counts[a] = arrhy_counts.get(a, 0) + 1
            for cls, count in (m.get('beat_class_counts', {}) or {}).items():
                beat_class_totals[cls] = beat_class_totals.get(cls, 0) + int(count or 0)
            template_counts.append(int(m.get('template_count', 0) or 0))
            chunk_dur = float(m.get('duration', 4.0) or 4.0)
            hr_m = float(m.get('hr_mean', 0) or 0)
            if hr_m > 100:
                tachy_sec += chunk_dur
            elif 0 < hr_m < 60:
                brady_sec += chunk_dur
        all_rr = [m.get('longest_rr', 0) for m in ml]
        # Find max/min HR chunks for timestamps
        max_hr_chunk = max((m for m in ml if m.get('hr_mean', 0) > 0), key=lambda m: m.get('hr_mean', 0), default={})
        min_hr_chunk = min((m for m in ml if m.get('hr_mean', 0) > 0), key=lambda m: m.get('hr_mean', 0), default={})
        max_hr_t = float(max_hr_chunk.get('t', 0.0) or 0.0)
        min_hr_t = float(min_hr_chunk.get('t', 0.0) or 0.0)
        focus = derive_hr_focus_summary(ml)
        total_dur = _metrics_duration_sec(ml)
        tachy_pct = (tachy_sec / total_dur * 100) if total_dur > 0 else 0.0
        brady_pct = (brady_sec / total_dur * 100) if total_dur > 0 else 0.0
        return {
            'duration_sec': total_dur,
            'total_beats': sum(beat_counts),
            'avg_hr': float(np.mean(hr_vals)) if hr_vals else 0.0,
            'max_hr': float(np.max(hr_vals)) if hr_vals else 0.0,
            'min_hr': float(np.min(hr_vals)) if hr_vals else 0.0,
            'max_hr_time': _sec_to_hms(max_hr_t),
            'max_hr_timestamp': max_hr_t,
            'min_hr_time': _sec_to_hms(min_hr_t),
            'min_hr_timestamp': min_hr_t,
            'sinus_max_hr': focus.get('sinus_max_hr', float(np.max(hr_vals)) if hr_vals else 0.0),
            'sinus_min_hr': focus.get('sinus_min_hr', float(np.min(hr_vals)) if hr_vals else 0.0),
            'sinus_max_hr_time': focus.get('sinus_max_hr_time', _sec_to_hms(max_hr_t)),
            'sinus_max_hr_timestamp': focus.get('sinus_max_hr_timestamp', max_hr_t),
            'sinus_min_hr_time': focus.get('sinus_min_hr_time', _sec_to_hms(min_hr_t)),
            'sinus_min_hr_timestamp': focus.get('sinus_min_hr_timestamp', min_hr_t),
            'sdnn': float(np.mean(rr_stds)) if rr_stds else 0.0,
            'rmssd': float(np.mean(rmssds)) if rmssds else 0.0,
            'pnn50': float(np.mean(pnn50s)) if pnn50s else 0.0,
            'avg_quality': float(np.mean(qualities)) if qualities else 1.0,
            'arrhythmia_counts': arrhy_counts,
            'longest_rr_ms': max(all_rr) if all_rr else 0,
            'tachy_beats': sum(m.get('tachy_beats', 0) for m in ml),
            'brady_beats': sum(m.get('brady_beats', 0) for m in ml),
            'tachy_sec': tachy_sec,
            'brady_sec': brady_sec,
            'tachy_pct': tachy_pct,
            'brady_pct': brady_pct,
            'pauses': sum(m.get('pauses', 0) for m in ml),
            'avg_st_mv': float(np.mean([m.get('st_mv', 0) for m in ml])),
            'patient_info': self.patient_info,
            'chunks_analyzed': len(ml),
            'beat_class_totals': beat_class_totals,
            've_beats': int(beat_class_totals.get('VE', 0)),
            'sve_beats': int(beat_class_totals.get('SVE', 0)),
            'template_count': max(template_counts) if template_counts else 0,
        }

    def _tab_index_for(self, name: str) -> int:
        if not hasattr(self, '_tabs'):
            return -1
        target = (name or '').strip().lower()
        aliases = {
            'overview': 'overview',
            'view': 'preview',
            'report': 'preview',
            'preview': 'preview',
            'lorenz': 'lorenz',
            'histogram': 'histogram',
            'template': 'template',
            'af analysis': 'af analysis',
            'st tendency': 'st tendency',
            'edit event': 'edit event',
            'edit segments': 'edit segments',
            'report table': 'report table',
            'hrv': 'hrv',
            'recordings': 'recordings',
            'record settings': 'record settings',
            'replay': 'replay',
            'lorenz': 'replay',
        }
        target = aliases.get(target, target)
        for idx in range(self._tabs.count()):
            if self._tabs.tabText(idx).strip().lower() == target:
                return idx
        return -1

    def _focus_tab(self, name: str):
        idx = self._tab_index_for(name)
        if idx >= 0:
            self._tabs.setCurrentIndex(idx)

    def _recordings_panel(self):
        return getattr(self, '_record_mgmt_panel', None)

    def _sync_filter_buttons(self, label=None):
        """Highlight the top-bar date filter that the record browser is using."""
        panel = self._recordings_panel()
        combo = getattr(panel, '_filter', None) if panel is not None else None
        if combo is not None:
            label = combo.currentText()
        for name, btn in getattr(self, '_filter_buttons', {}).items():
            btn.setChecked(name == (label or "All"))

    def _open_recordings_folder(self):
        if self._is_replay_active():
            return
        self._focus_tab('RECORDINGS')

    def _search_recordings(self):
        if self._is_replay_active():
            return
        self._focus_tab('RECORDINGS')
        panel = self._recordings_panel()
        if panel and hasattr(panel, '_search'):
            panel._search.setFocus()
            panel._search.selectAll()

    def _apply_recordings_filter(self, label: str):
        if self._is_replay_active():
            return
        self._focus_tab('RECORDINGS')
        panel = self._recordings_panel()
        if panel and hasattr(panel, '_filter'):
            idx = panel._filter.findText(label)
            if idx >= 0:
                panel._filter.setCurrentIndex(idx)

    def _import_recording(self):
        if self._is_replay_active():
            return
        panel = self._recordings_panel()
        if panel and hasattr(panel, '_import_session'):
            panel._import_session()

    def _backup_recordings(self):
        if self._is_replay_active():
            return
        panel = self._recordings_panel()
        if panel and hasattr(panel, '_backup_root'):
            panel._backup_root()

    def _delete_recording(self):
        if self._is_replay_active():
            return
        panel = self._recordings_panel()
        if panel and hasattr(panel, '_delete_session'):
            panel._delete_session()

    def _view_selected_recording(self):
        """Open the currently highlighted row in the RECORDINGS table and jump to its overview."""
        if self._is_replay_active():
            return
        panel = self._recordings_panel()
        session_path = ""
        if panel and hasattr(panel, '_selected_path'):
            session_path = panel._selected_path()
        if session_path and os.path.isdir(session_path):
            if os.path.normpath(session_path) != os.path.normpath(self.session_dir or ""):
                try:
                    self._open_recording(session_path)
                except Exception:
                    import traceback
                    traceback.print_exc()
        # Always land on the OVERVIEW tab for the highlighted recording, even if a
        # panel refresh above raised (so the user is never stuck on RECORDINGS).
        self._focus_tab('OVERVIEW')

    def _is_replay_active(self) -> bool:
        panel = getattr(self, "_replay_panel", None)
        engine = getattr(self, "_replay_engine", None)
        return bool(panel and engine and engine.is_playing())

    def _set_record_browser_enabled(self, enabled: bool):
        panel = self._recordings_panel()
        if panel is not None:
            for name in ("Browse", "Import", "Export", "Backup", "Delete"):
                btn = getattr(panel, "_action_buttons", {}).get(name)
                if btn is not None:
                    btn.setEnabled(bool(enabled))
            table = getattr(panel, "_table", None)
            if table is not None:
                table.setEnabled(bool(enabled))
        top_browse = getattr(self, "_action_buttons", {}).get("Browse")
        if top_browse is not None:
            top_browse.setEnabled(bool(enabled))

    def _generate_from_current(self):
        self._focus_tab('PREVIEW')
        self._generate_report()

    def _refresh_current_session(self):
        self._load_session()
        self._refresh_ui()

    def _confirm_reanalysis(self):
        """REANALYSIS (the tab, Record Settings' button): every change the
        doctor saved on the open recording is discarded and it goes back to
        the recordings list, selected, "Not analyzed"; opened again it shows
        the software's own analysis, as when first opened. The changed files
        are moved to discarded_changes/<date_time>/ in the recording's
        folder, not deleted, and the analysis results are kept, so the
        analysis on reopening reads them back at once
        (recording_analysis.discard_doctor_changes).
        The question and the loader after it are in the theme of the
        "Recording not analyzed" dialog (recording_analysis.ask_to_reanalyse,
        run_reanalysis_steps); the loader shows each real step.
        Was: a plain message box, and Yes only reloaded the session behind a
        progress bar driven by a timer -- nothing was discarded and nothing
        analysed again."""
        session_dir = getattr(self, 'session_dir', '') or ''
        if self._writer:
            _show_message_box(self, QMessageBox.Information, "Reanalyse Data",
                              "Stop the recording before reanalysing it.")
            return
        if not session_dir or not os.path.isdir(session_dir):
            _show_message_box(self, QMessageBox.Information, "Reanalyse Data", "No recording is open.")
            return
        from .recording_analysis import (ask_to_reanalyse, discard_doctor_changes, doctor_changes,
                                         run_reanalysis_steps)
        try:
            ch = doctor_changes(session_dir)
        except Exception as e:
            print(f"[Reanalysis] Could not read the changes: {e}")
            ch = {}
        # The question says only whether there are changes to discard, not
        # which ones (asked 2026-12-01: no list of counts in it).
        has_changes = any(bool(v) for v in ch.values())
        name = str((self.patient_info or {}).get('name') or '').strip()
        if not name or name.lower() == 'unknown':
            name = os.path.basename(os.path.normpath(session_dir))
        if not ask_to_reanalyse(self, name, session_dir, has_changes):
            return

        if getattr(self, "_replay_engine", None) and self._replay_engine.is_playing():
            self._replay_engine.pause()

        def discard():
            kept = discard_doctor_changes(session_dir)
            print(f"[Reanalysis] {os.path.basename(os.path.normpath(session_dir))}: changes "
                  + (f"moved to {kept}" if kept else "none") + "; now not analysed")
            # its next Analyse shows the "Analysing recording... N%" popup
            # (_open_recording)
            if not hasattr(self, '_reanalysed_sessions'):
                self._reanalysed_sessions = set()
            self._reanalysed_sessions.add(os.path.normcase(os.path.normpath(session_dir)))

        def failed(e):
            _show_message_box(self, QMessageBox.Warning, "Reanalyse Data",
                              f"The recording could not be reanalysed:\n{e}")

        # Close the recording (its replay engine holds the manual events in
        # memory) and show it in the list, selected, "Not analyzed".
        run_reanalysis_steps(self, [
            ("Discarding the changes...", discard),
            ("Closing the recording...", lambda: self.close_current_session_if_needed(session_dir)),
            ("Updating the recordings list...", lambda: self._show_new_recording_in_list(session_dir)),
        ], on_error=failed)

    def _on_workspace_section_requested(self, section: str):
        key = (section or '').strip().lower()
        if key == 'quit':
            self.close()
        elif key in {'reanalysis', 'replay'}:
            self._confirm_reanalysis()
        elif key in {'overview'}:
            self._focus_tab('OVERVIEW')
        elif key in {'preview', 'view', 'report', 'edit report'}:
            self._focus_tab('PREVIEW')
        elif key == 'template':
            self._focus_tab('TEMPLATE')
        elif key == 'histogram':
            self._focus_tab('HISTOGRAM')
        elif key == 'lorenz':
            self._focus_tab('REPLAY')
        elif key == 'af analysis':
            self._focus_tab('AF ANALYSIS')
        elif key in {'tend. chart', 'st tendency'}:
            self._focus_tab('ST TENDENCY')
        elif key in {'edit event', 'pace spike', 'add event'}:
            self._focus_tab('EDIT PAC/PVC EVENTS')
        elif key == 'edit segments':
            self._focus_tab('EDIT SEGMENTS')
        elif key == 'report table':
            self._focus_tab('REPORT TABLE')
        elif key == 'hrv':
            self._focus_tab('HRV')
        elif key == 'record settings':
            self._focus_tab('RECORD SETTINGS')
        elif key == 'advance tools':
            self._focus_tab('RECORDINGS')
        elif key == 'print':
            self._generate_report()
        else:
            self._focus_tab('REPLAY')

    # ----- Build UI -----------------------------------------------------------------------------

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
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        #  "  "  Top title bar  "  " 
        title_bar = QFrame()
        title_bar.setStyleSheet("""
            QFrame {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                    stop:0 #07111F, stop:0.55 #102A4A, stop:1 #07111F);
                border-bottom: 1px solid #315783;
            }
        """)
        title_bar.setFixedHeight(52)
        tb_layout = QHBoxLayout(title_bar)
        tb_layout.setContentsMargins(16, 0, 16, 0)
        tb_layout.setSpacing(14)
        self._mode_badge = QLabel("●  LIVE" if self._writer else "●  REVIEW")
        self._mode_badge.setStyleSheet(
            f"background:{'#3A1520' if self._writer else '#0E3326'};"
            f"color:{'#FF6B6B' if self._writer else UI_SUCCESS};"
            f"border:1px solid {'#7A2633' if self._writer else '#206B51'};border-radius:12px;"
            f"padding:0px 12px;font-size:11px;font-weight:700;letter-spacing:1px;"
        )
        self._mode_badge.setFixedHeight(26)
        tb_layout.addWidget(self._mode_badge, 0, Qt.AlignVCenter)
        app_title = QLabel("Comprehensive ECG Analysis")
        app_title.setStyleSheet(f"color:{UI_TEXT};font-size:18px;font-weight:700;border:none;background:transparent;")
        tb_layout.addWidget(app_title)
        dur_text = self._summary.get('duration_sec', 0)
        dur_h = int(dur_text // 3600)
        dur_m = int((dur_text % 3600) // 60)
        dur_s = int(dur_text % 60)
        self._dur_label = QLabel(_chip_html("Duration", f"{dur_h:02d}h {dur_m:02d}m {dur_s:02d}s"))
        self._dur_label.setTextFormat(Qt.RichText)
        self._dur_label.setStyleSheet(_chip_style(UI_ACCENT))
        self._dur_label.setFixedHeight(30)
        tb_layout.addWidget(self._dur_label, 0, Qt.AlignVCenter)
        tb_layout.addStretch()
        self.gen_report_btn = QPushButton("Generate Report")
        self.gen_report_btn.setStyleSheet(
            f"QPushButton{{background:{UI_ACCENT};color:{UI_TEXT};border:1px solid #61a8ff;border-radius:8px;padding:8px 14px;font-size:12px;font-weight:700;}}"
            f"QPushButton:hover{{background:{UI_ACCENT_HOVER};}}"
        )
        self.gen_report_btn.setFixedHeight(34)
        self.gen_report_btn.clicked.connect(self._generate_report)
        tb_layout.addWidget(self.gen_report_btn)
        self.close_btn = QPushButton("Close")
        self.close_btn.setStyleSheet(
            f"QPushButton{{background:{UI_PANEL_ALT};color:{UI_TEXT};border:1px solid {UI_BORDER};border-radius:8px;padding:8px 14px;font-size:12px;font-weight:600;}}"
            "QPushButton:hover{background:#2A3D61;}"
        )
        self.close_btn.setFixedHeight(34)
        self.close_btn.clicked.connect(self.close)
        tb_layout.addWidget(self.close_btn)
        main_layout.addWidget(title_bar)

        session_bar = QFrame()
        session_bar.setStyleSheet("""
            QFrame {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                    stop:0 #111B2B, stop:0.5 #1B3558, stop:1 #111B2B);
                border-bottom: 1px solid #294B72;
            }
        """)
        sb_layout = QHBoxLayout(session_bar)
        sb_layout.setContentsMargins(14, 8, 14, 8)
        sb_layout.setSpacing(10)
        patient_name = self.patient_info.get("patient_name") or self.patient_info.get("name") or "Unknown Patient"
        doctor_name = self.patient_info.get("doctor") or "No referring doctor"
        session_name = os.path.basename(self.session_dir) if self.session_dir else "Active Session"
        self._patient_chip = QLabel(_chip_html("Patient", patient_name, UI_SUCCESS))
        self._patient_chip.setStyleSheet(_chip_style(UI_SUCCESS))
        sb_layout.addWidget(self._patient_chip)
        self._doctor_chip = QLabel(_chip_html("Doctor", doctor_name))
        self._doctor_chip.setStyleSheet(_chip_style())
        sb_layout.addWidget(self._doctor_chip)
        self._session_chip = QLabel(_chip_html("Session", session_name))
        self._session_chip.setStyleSheet(_chip_style())
        sb_layout.addWidget(self._session_chip)
        self._rec_time_chip = QLabel(_chip_html("Recording", "--"))
        self._rec_time_chip.setStyleSheet(_chip_style())
        sb_layout.addWidget(self._rec_time_chip)
        for chip in (self._patient_chip, self._doctor_chip, self._session_chip, self._rec_time_chip):
            chip.setTextFormat(Qt.RichText)
            chip.setFixedHeight(30)
        sb_layout.addStretch()
        self._analysis_state = QLabel("Clinical review mode")
        self._analysis_state.setStyleSheet(f"color:{UI_MUTED};font-size:11px;font-weight:600;border:none;background:transparent;")
        sb_layout.addWidget(self._analysis_state)
        main_layout.addWidget(session_bar)

        action_bar = QFrame()
        action_bar.setObjectName("holterActionBar")
        action_bar.setStyleSheet(f"""
            QFrame#holterActionBar {{
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                    stop:0 {UI_PANEL}, stop:1 {UI_BG});
                border-bottom: 1px solid {UI_BORDER};
            }}
        """)
        ab_layout = QHBoxLayout(action_bar)
        ab_layout.setContentsMargins(12, 6, 12, 6)
        ab_layout.setSpacing(6)
        self._action_buttons = {}
        for label in ["Browse", "Search", "Analyse", "View", "Import", "Backup"]:
            btn = QPushButton(label)
            btn.setFixedHeight(28)
            btn.setCursor(Qt.PointingHandCursor)
            btn.setStyleSheet(_style_bar_btn())
            self._action_buttons[label] = btn
            ab_layout.addWidget(btn)
        ab_layout.addStretch()
        show_lbl = QLabel("SHOW")
        show_lbl.setStyleSheet(f"color:{UI_MUTED};font-size:9px;font-weight:700;letter-spacing:1px;border:none;background:transparent;padding-right:4px;")
        ab_layout.addWidget(show_lbl)
        self._filter_buttons = {}
        for label in ["All", "Today", "Yesterday", "This Week", "This Month", "This Year"]:
            btn = QPushButton(label)
            btn.setFixedHeight(28)
            btn.setCheckable(True)
            btn.setChecked(label == "All")
            btn.setCursor(Qt.PointingHandCursor)
            btn.setStyleSheet(_style_bar_btn())
            self._filter_buttons[label] = btn
            ab_layout.addWidget(btn)
        main_layout.addWidget(action_bar)

        # ----- Status bar (if recording) ------------------------------------------------------------
        if self._writer:
            self._status_bar = HolterStatusBar(self, target_hours=self._duration_hours)
            self._status_bar.stop_requested.connect(self._stop_recording)
            main_layout.addWidget(self._status_bar)

        # ----- Summary KPI cards ----------------------------------------------------------------------------

        # ----- Body: tabs fill full width (12-lead grid is inside HolterReplayPanel) -----------------------------------------
        right_frame = QFrame()
        right_frame.setStyleSheet(f"QFrame{{background:{UI_BG};}}")
        right_layout = QVBoxLayout(right_frame)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(0)

        self._tabs = QTabWidget()
        self._tabs.setDocumentMode(True)
        self._tabs.setUsesScrollButtons(True)

        # Make the tab bar scrollable with the mouse wheel instead of changing tabs
        class TabBarScroller(QObject):
            def eventFilter(self, obj, event):
                if event.type() == QEvent.Wheel:
                    # In QTabBar, there is a private QScrollArea, but sending the wheel event 
                    # as horizontal scroll to the tabbar doesn't always work cleanly.
                    # Alternatively, if we just want to suppress changing tabs, we can return True,
                    # but to scroll, we need to find the scroll buttons or adjust the scroll offset.
                    # A simple way to trigger the internal scroll is to post a wheel event to the 
                    # tab widget's internal scroll widget, but PyQt doesn't expose it easily.
                    # Wait, if usesScrollButtons is True, QTabBar has two QToolButtons as children.
                    # We can simulate clicks on them based on wheel direction.
                    delta = event.angleDelta().y()
                    if delta == 0:
                        delta = event.angleDelta().x()
                    if delta != 0:
                        buttons = obj.findChildren(QToolButton)
                        if len(buttons) >= 2:
                            # Usually button 0 is left, 1 is right
                            if delta > 0:
                                buttons[0].click()
                                buttons[0].click()
                            else:
                                buttons[1].click()
                                buttons[1].click()
                    return True # Consume event to prevent changing the selected tab
                return super().eventFilter(obj, event)

        self._tab_scroller = TabBarScroller(self)
        self._tabs.tabBar().installEventFilter(self._tab_scroller)
        self._tabs.setIconSize(QSize(18, 18))

        self._tabs.setStyleSheet(f"""
            QTabWidget::pane {{
                background:{UI_BG};
                border:1px solid {UI_BORDER};
                border-top:none;
            }}
            QTabBar {{
                background:{UI_PANEL};
            }}
            QTabBar::tab {{
                background:{UI_PANEL_ALT};
                color:#C9D6EA;
                border:1px solid {UI_BORDER};
                border-radius:8px;
                padding:8px 10px;
                font-size:11px;
                font-weight:700;
                margin:6px 6px 8px 0;
                min-width:115px;
                text-align:center;
            }}
            QTabBar::tab:selected {{
                color:#FFFFFF;
                background:{UI_ACCENT};
                border-color:#6EB4FF;
            }}
            QTabBar::tab:hover:!selected {{
                background:#1A2C49;
                border-color:{UI_ACCENT};
                color:#FFFFFF;
            }}
            QTabBar QToolButton {{
                background:{UI_PANEL_ALT};
                border:1px solid {UI_BORDER};
                border-radius:6px;
            }}
            QGroupBox {{
                border: none;
                border-top: 1px solid {UI_BORDER};
                margin-top: 20px;
                font-weight: bold;
                font-size: 14px;
                color: {UI_TEXT};
            }}
            QGroupBox::title {{
                subcontrol-origin: margin;
                subcontrol-position: top left;
                padding: 0 5px;
            }}
        """)

        def _make_icon(tab_type: str) -> QIcon:
            pix = QPixmap(24, 24)
            pix.fill(Qt.transparent)
            painter = QPainter(pix)
            painter.setRenderHint(QPainter.Antialiasing)
            pen = QPen(QColor('#4DB6AC'), 2, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)
            painter.setPen(pen)

            if tab_type == "OVERVIEW":
                # Monitor screen / grid icon
                painter.drawRect(3, 4, 18, 13)
                painter.drawLine(8, 20, 16, 20)
                painter.drawLine(12, 17, 12, 20)
                path = QPainterPath()
                path.moveTo(5, 11)
                path.lineTo(8, 11)
                path.lineTo(10, 7)
                path.lineTo(13, 15)
                path.lineTo(15, 11)
                path.lineTo(19, 11)
                painter.setPen(QPen(QColor('#00E676'), 1.8))
                painter.drawPath(path)

            elif tab_type == "REPLAY":
                # Play / replay curve icon
                path = QPainterPath()
                path.moveTo(6, 12)
                path.lineTo(9, 12)
                path.lineTo(11, 7)
                path.lineTo(13, 17)
                path.lineTo(15, 12)
                path.lineTo(19, 12)
                painter.setPen(QPen(QColor('#FFCA28'), 1.8))
                painter.drawPath(path)
                painter.drawEllipse(16, 15, 5, 5)

            elif tab_type == "TEMPLATE":
                # Beat template pulse
                path = QPainterPath()
                path.moveTo(3, 14)
                path.lineTo(7, 14)
                path.lineTo(9, 18)
                path.lineTo(12, 4)
                path.lineTo(15, 19)
                path.lineTo(17, 14)
                path.lineTo(21, 14)
                painter.setPen(QPen(QColor('#29B6F6'), 2))
                painter.drawPath(path)

            elif tab_type == "HISTOGRAM":
                # Bar chart histogram
                painter.setPen(QPen(QColor('#AB47BC'), 1.8))
                painter.drawRect(4, 13, 3, 7)
                painter.drawRect(9, 7, 3, 13)
                painter.drawRect(14, 10, 3, 10)
                painter.drawRect(19, 15, 3, 5)

            elif tab_type == "LORENZ":
                # Scatter plot
                painter.setPen(QPen(QColor('#26A69A'), 1.8))
                painter.drawLine(4, 20, 20, 20)
                painter.drawLine(4, 4, 4, 20)
                painter.setPen(QPen(QColor('#26C6DA'), 3))
                painter.drawPoint(8, 16)
                painter.drawPoint(11, 12)
                painter.drawPoint(13, 10)
                painter.drawPoint(16, 7)
                painter.drawPoint(17, 14)

            elif tab_type == "AF ANALYSIS":
                # Irregular AF rhythm wave
                path = QPainterPath()
                path.moveTo(3, 12)
                path.lineTo(6, 9)
                path.lineTo(8, 15)
                path.lineTo(11, 5)
                path.lineTo(14, 18)
                path.lineTo(17, 10)
                path.lineTo(21, 12)
                painter.setPen(QPen(QColor('#EF5350'), 1.8))
                painter.drawPath(path)

            elif tab_type == "EVENTS":
                # List / warning event icon
                painter.setPen(QPen(QColor('#FFA726'), 1.8))
                painter.drawLine(4, 7, 7, 7)
                painter.drawLine(10, 7, 20, 7)
                painter.drawLine(4, 12, 7, 12)
                painter.drawLine(10, 12, 20, 12)
                painter.drawLine(4, 17, 7, 17)
                painter.drawLine(10, 17, 20, 17)

            elif tab_type == "ST TENDENCY":
                # ST elevation trend line
                painter.setPen(QPen(QColor('#66BB6A'), 1.8))
                painter.drawLine(3, 17, 8, 17)
                painter.drawLine(8, 17, 13, 8)
                painter.drawLine(13, 8, 21, 8)

            elif tab_type == "EDIT EVENT":
                # Pencil / edit icon
                painter.setPen(QPen(QColor('#FF7043'), 1.8))
                painter.drawLine(5, 19, 19, 5)
                painter.drawLine(15, 5, 19, 9)
                painter.drawLine(3, 21, 7, 20)

            elif tab_type == "EDIT SEGMENTS":
                # Strip scissors / edit
                painter.setPen(QPen(QColor('#8D6E63'), 1.8))
                painter.drawRect(4, 6, 16, 12)
                painter.drawLine(8, 6, 8, 18)
                painter.drawLine(16, 6, 16, 18)

            elif tab_type == "REPORT TABLE":
                # Grid table icon
                painter.setPen(QPen(QColor('#7E57C2'), 1.8))
                painter.drawRect(4, 4, 16, 16)
                painter.drawLine(4, 10, 20, 10)
                painter.drawLine(4, 15, 20, 15)
                painter.drawLine(12, 4, 12, 20)

            elif tab_type == "HRV":
                # Heart + pulse icon
                painter.setPen(QPen(QColor('#EC407A'), 1.8))
                path = QPainterPath()
                path.moveTo(12, 19)
                path.cubicTo(6, 14, 3, 10, 6, 6)
                path.cubicTo(8, 4, 11, 5, 12, 8)
                path.cubicTo(13, 5, 16, 4, 18, 6)
                path.cubicTo(21, 10, 18, 14, 12, 19)
                painter.drawPath(path)

            elif tab_type == "UTILITIES":
                # Toolbox icon
                painter.setPen(QPen(QColor('#5C6BC0'), 1.8))
                painter.drawRect(4, 9, 16, 11)
                painter.drawRect(9, 5, 6, 4)
                painter.drawLine(4, 13, 20, 13)

            elif tab_type == "RECORD SETTINGS":
                # Gear icon
                painter.setPen(QPen(QColor('#78909C'), 1.8))
                painter.drawEllipse(7, 7, 10, 10)
                painter.drawLine(12, 3, 12, 7)
                painter.drawLine(12, 17, 12, 21)
                painter.drawLine(3, 12, 7, 12)
                painter.drawLine(17, 12, 21, 12)

            elif tab_type == "RECORDINGS":
                # Folder / archive icon
                painter.setPen(QPen(QColor('#FFA726'), 1.8))
                painter.drawRect(4, 8, 16, 12)
                path = QPainterPath()
                path.moveTo(4, 8)
                path.lineTo(8, 4)
                path.lineTo(13, 4)
                path.lineTo(15, 8)
                painter.drawPath(path)

            elif tab_type == "EDIT PREVIEW":
                # Document with a pencil: PREVIEW's page, an edit stroke over it
                painter.setPen(QPen(QColor('#42A5F5'), 1.8))
                painter.drawRect(4, 4, 11, 16)
                painter.drawLine(7, 8, 12, 8)
                painter.drawLine(7, 12, 10, 12)
                painter.setPen(QPen(QColor('#FF7043'), 1.8))
                painter.drawLine(12, 20, 20, 9)
                painter.drawLine(18, 7, 21, 10)

            elif tab_type == "PREVIEW":
                # Eye / document preview
                painter.setPen(QPen(QColor('#42A5F5'), 1.8))
                painter.drawRect(6, 4, 12, 16)
                painter.drawLine(9, 8, 15, 8)
                painter.drawLine(9, 12, 15, 12)
                painter.drawLine(9, 16, 13, 16)

            elif tab_type == "PRINT":
                # Printer icon
                painter.setPen(QPen(QColor('#9E9E9E'), 1.8))
                painter.drawRect(6, 9, 12, 8)
                painter.drawRect(8, 4, 8, 5)
                painter.drawRect(8, 14, 8, 6)

            elif tab_type == "REANALYSIS":
                # Refresh / sync icon
                painter.setPen(QPen(QColor('#26A69A'), 1.8))
                painter.drawArc(4, 4, 16, 16, 30 * 16, 280 * 16)
                painter.drawLine(18, 6, 20, 10)
                painter.drawLine(18, 6, 14, 9)

            elif tab_type == "QUIT":
                # Power / exit icon
                painter.setPen(QPen(QColor('#E53935'), 1.8))
                painter.drawArc(5, 5, 14, 14, -40 * 16, 260 * 16)
                painter.drawLine(12, 3, 12, 11)

            else:
                painter.setPen(QPen(QColor('#00E676'), 1.8))
                painter.drawEllipse(6, 6, 12, 12)

            painter.end()
            return QIcon(pix)

        #  "  "  OVERVIEW tab (12-lead scrollable expert view)  "  " 
        self._expert_panel = HolterExpertReviewPanel()
        self._expert_panel.update_from_metrics(self._metrics_list, self._summary, session_dir=self.session_dir)
        self._expert_panel.seek_requested.connect(self._on_seek_requested)
        self._tabs.addTab(self._expert_panel, _make_icon("OVERVIEW"), "OVERVIEW")

        # Replay
        duration = self._summary.get('duration_sec', self._duration_hours * 3600)
        self._replay_panel = HolterReplayPanel(duration_sec=duration)
        if self._replay_engine:
            self._replay_panel.set_replay_engine(self._replay_engine)
            self._replay_panel.seek_requested.connect(self._on_seek_requested)
        self._replay_panel.section_requested.connect(self._on_workspace_section_requested)
        self._replay_panel.playback_state_changed.connect(self._set_record_browser_enabled)
        self._replay_panel.beat_labels_changed.connect(self._on_lorenz_beat_labels_changed)
        self._replay_panel.update_lorenz(self._metrics_list, session_dir=self.session_dir)
        self._replay_panel.update_summary(self._summary)
        self._tabs.addTab(self._replay_panel, _make_icon("REPLAY"), "REPLAY")
        self._lorenz_panel = self._replay_panel

        # Beat Templates
        self._template_panel = HolterBeatTemplatePanel()
        # the OVERVIEW Templates table shows these cards (connected before
        # the first build below, so it gets that one too)
        self._template_panel.templates_changed.connect(self._expert_panel.set_template_rows)
        # a card edit saves beat labels (2026-12-31): everything reads them again
        self._template_panel.beat_labels_changed.connect(self._on_lorenz_beat_labels_changed)
        if self._replay_engine:
            try:
                self._template_panel.set_replay_engine(self._replay_engine)
            except Exception:
                pass
        self._template_panel.update_from_metrics(self._metrics_list, self._summary)
        self._template_panel.seek_requested.connect(self._on_seek_requested)
        self._tabs.addTab(self._template_panel, _make_icon("TEMPLATE"), "TEMPLATE")

        # Histogram
        self._hist_panel = HolterHistogramPanel()
        self._hist_panel.update_from_metrics(self._metrics_list, session_dir=self.session_dir)   # detector beats (holter_histogram)
        self._hist_panel.seek_requested.connect(self._on_seek_requested)
        self._hist_panel.beat_labels_changed.connect(self._on_beat_labels_changed)
        self._tabs.addTab(self._hist_panel, _make_icon("HISTOGRAM"), "HISTOGRAM")

        # Lorenz
        self._lorenz_tab_panel = HolterLorenzPanel(replay_engine=self._replay_engine)
        self._lorenz_tab_panel.update_from_metrics(self._metrics_list, session_dir=self.session_dir)
        self._lorenz_tab_panel.seek_requested.connect(self._on_seek_requested)
        self._lorenz_tab_panel.beat_labels_changed.connect(self._on_lorenz_beat_labels_changed)
        self._tabs.addTab(self._lorenz_tab_panel, _make_icon("LORENZ"), "LORENZ")


        # AF Analysis
        self._af_panel = HolterAFPanel(session_dir=self.session_dir)
        if self._replay_engine:
            try:
                self._af_panel.set_replay_engine(self._replay_engine)
            except Exception:
                pass
        self._af_panel.update_from_metrics(self._metrics_list, duration)
        self._af_panel.episodes_changed.connect(self._on_af_episodes_changed)
        self._tabs.addTab(self._af_panel, _make_icon("AF ANALYSIS"), "AF ANALYSIS")

        events = self._build_linked_events()

        # Event timeline
        self._events_panel = HolterEventsPanel()
        self._events_panel.set_session_dir(self.session_dir)
        self._events_panel.load_events(events, self._summary)
        self._events_panel.seek_requested.connect(self._on_seek_requested)
        self._tabs.addTab(self._events_panel, _make_icon("EVENTS"), "PAC/PVC EVENTS")       # tab text renamed 2026-12-07 (user); the icon / focus key stays EVENTS

        # ST Tendency
        self._st_panel = HolterSTPanel(replay_engine=self._replay_engine)
        self._st_panel.update_from_metrics(self._metrics_list)
        # a click on a lead's ST / T trend opens that moment in every tab
        self._st_panel.seek_requested.connect(self._on_seek_requested)
        # events removed / brought back, I / J / K confirmed: OVERVIEW / REPLAY again
        self._st_panel.st_events_changed.connect(self._refresh_st_episodes)
        self._tabs.addTab(self._st_panel, _make_icon("ST TENDENCY"), "ST TENDENCY")

        # Edit Event
        self._edit_event_panel = HolterEditEventPanel()
        self._edit_event_panel.set_session_dir(self.session_dir)
        self._edit_event_panel.load_events(events, self._summary)
        self._edit_event_panel.seek_requested.connect(self._on_seek_requested)
        self._tabs.addTab(self._edit_event_panel, _make_icon("EDIT EVENT"), "EDIT PAC/PVC EVENTS")       # tab text renamed 2026-12-07 (user); the icon / focus key stays EDIT EVENT

        # Edit Segments
        self._edit_segments_panel = HolterEditSegmentsPanel()
        self._edit_segments_panel.set_session_dir(self.session_dir)
        self._edit_segments_panel.seek_requested.connect(self._on_seek_requested)
        self._edit_segments_panel.load_events(self._build_segment_events(), self._summary, self._metrics_list)
        self._tabs.addTab(self._edit_segments_panel, _make_icon("EDIT SEGMENTS"), "EDIT SEGMENTS")       # tab text renamed 2026-12-07, the icon key / panel names 2026-12-08 (user)

        # Report Table
        self._report_table_panel = HolterReportTablePanel()
        self._report_table_panel.update_from_metrics(
            self._metrics_list, session_dir=self.session_dir,
            duration_sec=(self._summary or {}).get('duration_sec', 0))
        self._tabs.addTab(self._report_table_panel, _make_icon("REPORT TABLE"), "REPORT TABLE")

        # Expert Review (OVERVIEW tab) already added as first tab above
        # kept here as comment for clarity   " see OVERVIEW tab creation at top of tabs section

        # HRV Analysis
        self._hrv_panel = HolterHRVPanel()
        self._hrv_panel.update_hrv(self._metrics_list, self._summary, session_dir=self.session_dir)
        self._tabs.addTab(self._hrv_panel, _make_icon("HRV"), "HRV")

        # Utilities (right of HRV): QT Dispersion (page to come) / Sleep Apnea side buttons
        self._utilities_panel = HolterUtilitiesPanel()
        self._utilities_panel.set_session(self.session_dir, (self._summary or {}).get('duration_sec', 0))
        self._utilities_panel.formula_changed.connect(self._qtc_formula_changed)
        self._tabs.addTab(self._utilities_panel, _make_icon("UTILITIES"), "UTILITIES")

        # Record settings
        session_name = os.path.basename(os.path.normpath(self.session_dir)) if self.session_dir else 'Current session'
        self._record_settings_panel = HolterRecordSettingsPanel(
            duration_hours=self._duration_hours,
            session_name=session_name
        )
        self._record_settings_panel.settings_changed.connect(self._on_record_settings_changed)
        # its Reanalysis button: the same flow as the REANALYSIS tab
        if hasattr(self._record_settings_panel, "_btn_reanalysis"):
            self._record_settings_panel._btn_reanalysis.clicked.connect(self._confirm_reanalysis)
        self._record_settings_panel.set_recording_info(
            self.session_dir, (self._summary or {}).get('duration_sec', 0))
        self._tabs.addTab(self._record_settings_panel, _make_icon("RECORD SETTINGS"), "RECORD SETTINGS")

        # Record browser
        self._record_mgmt_panel = HolterRecordManagementPanel(
            output_dir=_resolve_recordings_dir(self.session_dir)
        )
        # double-click and Import open through the analysis popup
        self._record_mgmt_panel.session_selected.connect(self._open_recording)
        # right-click Edit Details on the open recording: its new name / age /
        # gender to PREVIEW, Generate Report and the Patient chip at once
        self._record_mgmt_panel.details_edited.connect(lambda sd: _reload_patient_details(self, sd))
        if self.session_dir:
            self._record_mgmt_panel.set_active_session(self.session_dir)
        _recordings_tab_idx = self._tabs.addTab(self._record_mgmt_panel, _make_icon("RECORDINGS"), "RECORDINGS")
        # No visible "RECORDINGS" button in the tab bar -- the tab itself
        # still exists and stays reachable programmatically (View Previous
        # Recording lands on it via _show_holter_ui(show_record_mgmt=True)
        # in twelve_lead_test.py, which scans tabText()/setCurrentIndex()),
        # it's just not offered as something the user clicks into from here.
        self._tabs.tabBar().setTabVisible(_recordings_tab_idx, False)

        # Edit Preview: the tab left of PREVIEW (2026-12-15, the user): which
        # report pages to print, with export / print buttons and the
        # PREVIEW tab's pages (panels/holter_edit_preview.py; wired to the
        # PREVIEW panel below)
        self._edit_preview_panel = HolterEditPreviewPanel()
        self._edit_preview_panel.set_session_dir(self.session_dir)
        self._tabs.addTab(self._edit_preview_panel, _make_icon("EDIT PREVIEW"), "EDIT PREVIEW")

        # Report Preview
        scroll_insight = QScrollArea()
        scroll_insight.setWidgetResizable(True)
        scroll_insight.setFrameShape(QFrame.NoFrame)
        scroll_insight.setStyleSheet(f"QScrollArea{{background:{COL_BLACK};border:none;}}")
        self._insight_panel = HolterInsightPanel()
        self._insight_panel.update_text(self.patient_info, self._summary)
        self._insight_panel.preview_requested.connect(self._build_report_preview)
        # EDIT PREVIEW shows this panel's PDF and asks it for a new one
        self._insight_panel.pdf_shown.connect(self._edit_preview_panel.set_pdf)
        self._insight_panel.preview_requested.connect(self._edit_preview_panel.preview_building)
        self._insight_panel.preview_error.connect(self._edit_preview_panel.preview_failed)
        self._edit_preview_panel.preview_needed.connect(self._edit_preview_wants_pdf)
        self._insight_panel.set_session_dir(self.session_dir)
        scroll_insight.setWidget(self._insight_panel)
        self._tabs.addTab(scroll_insight, _make_icon("PREVIEW"), "PREVIEW")

        self._tabs.addTab(QWidget(), _make_icon("PRINT"), "PRINT")
        self._tabs.addTab(QWidget(), _make_icon("REANALYSIS"), "REANALYSIS")
        self._tabs.addTab(QWidget(), _make_icon("QUIT"), "QUIT")

        # Track the last active content tab
        self._last_active_tab_name = "OVERVIEW"
        def _on_tab_changed(index):
            tab_name = self._tabs.tabText(index)
            if tab_name in {"PRINT", "REANALYSIS", "QUIT"}:
                if hasattr(self, "_last_active_tab_name"):
                    self._focus_tab(self._last_active_tab_name)
                if tab_name == "PRINT":
                    QTimer.singleShot(0, self._generate_report)
                elif tab_name == "REANALYSIS":
                    QTimer.singleShot(0, self._confirm_reanalysis)
                elif tab_name == "QUIT":
                    QTimer.singleShot(0, self.close)
            else:
                self._last_active_tab_name = tab_name
                if tab_name in ("OVERVIEW", "REPLAY"):
                    QTimer.singleShot(0, self._refresh_st_episodes)
                if tab_name == "PREVIEW" and hasattr(self, "_insight_panel"):
                    # Rebuild the preview if the recording's data changed.
                    self._insight_panel.refresh()
                is_recordings = (tab_name == "RECORDINGS")
                self._tabs.tabBar().setVisible(not is_recordings)
                # The record browser (reached via "View Previous Recording",
                # not by clicking a tab -- that button is hidden, see
                # setTabVisible above) isn't itself a recording under
                # review, so it gets neither the "Focused view: ..." label
                # nor the Generate Report/Close actions that apply to one.
                if hasattr(self, "_analysis_state"):
                    self._analysis_state.setVisible(not is_recordings)
                if hasattr(self, "gen_report_btn"):
                    self.gen_report_btn.setVisible(not is_recordings)
                if hasattr(self, "close_btn"):
                    self.close_btn.setVisible(not is_recordings)
        self._tabs.currentChanged.connect(_on_tab_changed)
        # Ensure initial state is correct
        _on_tab_changed(self._tabs.currentIndex())

        right_layout.addWidget(self._tabs)
        self._tabs.currentChanged.connect(
            lambda idx: hasattr(self, '_analysis_state') and self._analysis_state.setText(
                f"Focused view: {self._tabs.tabText(idx)}"
            )
        )

        action_handlers = {
            "Browse": self._open_recordings_folder,
            "Search": self._search_recordings,
            "Analyse": lambda: self._focus_tab("REPLAY"),
            "View": self._view_selected_recording,
            "Import": self._import_recording,
            "Backup": self._backup_recordings,
            "Delete": self._delete_recording,
        }
        for name, handler in action_handlers.items():
            btn = self._action_buttons.get(name)
            if btn is not None:
                btn.clicked.connect(handler)
        for label, btn in self._filter_buttons.items():
            btn.clicked.connect(lambda _, t=label: self._apply_recordings_filter(t))
            btn.clicked.connect(lambda _: self._sync_filter_buttons())
        _rec_panel = self._recordings_panel()
        if _rec_panel is not None and hasattr(_rec_panel, '_filter'):
            _rec_panel._filter.currentTextChanged.connect(self._sync_filter_buttons)

        main_layout.addWidget(right_frame, 1)
        if hasattr(self, '_analysis_state'):
            self._analysis_state.setText(f"Focused view: {self._tabs.tabText(self._tabs.currentIndex())}")

    def _on_record_settings_changed(self, settings: dict):
        """Handler called when user applies/ok settings in Record Settings panel."""
        if hasattr(self, "_replay_panel") and self._replay_panel is not None:
            if hasattr(self._replay_panel, "apply_record_settings"):
                self._replay_panel.apply_record_settings(settings)


    # ----- Callbacks ----------------------------------------------------------------------------

    def _current_replay_window_sec(self) -> float:
        panel = getattr(self, '_replay_panel', None)
        if panel is not None:
            try:
                return float(getattr(panel, '_strip_length_sec', 10.0) or 10.0)
            except Exception:
                pass
        return float(getattr(self, '_strip_length_sec', 10.0) or 10.0)

    def _sync_replay_window_length(self):
        if getattr(self, '_replay_engine', None) and hasattr(self._replay_engine, 'set_window_length'):
            try:
                self._replay_engine.set_window_length(self._current_replay_window_sec())
            except Exception:
                pass

    def _on_seek_requested(self, target_sec: float):
        if self._replay_engine:
            self._sync_replay_window_length()
            self._replay_engine.seek(target_sec)
            try:
                # Use the replay panel's current strip length (changes with paper speed)
                window_sec = self._current_replay_window_sec()
                data = self._replay_engine.get_all_leads_data(window_sec=float(window_sec))
                beat_annotations = self._replay_engine.get_beat_annotations(window_sec=float(window_sec))
                # where the frame really starts: the replay's window begins at
                # the position, it is not centred on it (window_start). Was
                # position - window / 2: every tab was told a start 5 s too
                # early (E99 (16), 2026-12-29).
                start_sec = self._replay_engine.window_start(window_sec)
                if hasattr(self, '_wave_panel'):
                    self._wave_panel.set_replay_frame(data, beat_annotations=beat_annotations, start_sec=start_sec)
                self._broadcast_replay_frame(data, beat_annotations=beat_annotations, start_sec=start_sec)
            except Exception:
                pass


    def _broadcast_replay_frame(self, data, beat_annotations=None, start_sec=0.0):
        for panel in [getattr(self, p, None) for p in [
            '_replay_panel', '_lorenz_panel', '_hist_panel', '_af_panel',
            '_st_panel', '_edit_event_panel', '_edit_segments_panel', '_events_panel',
            '_expert_panel', '_template_panel', '_hrv_panel',
            '_lorenz_tab_panel'
        ]]:
            if panel and hasattr(panel, 'set_replay_frame'):
                try:
                    panel.set_replay_frame(data, beat_annotations=beat_annotations, start_sec=start_sec)
                except TypeError:
                    # Fallback for panels that don't accept beat_annotations
                    try:
                        panel.set_replay_frame(data)
                    except Exception:
                        pass
                except Exception:
                    pass

    def _ectopic_pattern_beats(self):
        """ectopic_beats_detector's beats for this recording (pattern_beats;
        the doctor's beat labels applied, beat_label_edits), or None while
        not computed yet -- then it is started in the background and the
        event lists are rebuilt when it is done."""
        path = getattr(getattr(self._replay_engine, '_reader', None), 'path', None) if self._replay_engine else None
        if not path:
            return None
        try:
            from .ectopic_beats_detector import detect_ectopic_beats_async, pattern_beats
            from .beat_label_edits import edited_cached_beats
        except Exception as e:
            print(f"[Holter] ectopic beats unavailable: {e}")
            return None
        beats = edited_cached_beats(path)
        if beats is not None:
            self._set_report_stats(path)
            self._set_r_on_t_summary(beats)
            out = pattern_beats(beats, self._metrics_list)
            # a beat the doctor relabelled is no junctional premature event
            # (lorenz_beats.is_junctional_premature; pattern_beats keeps the
            # detector's mark but not 'edited')
            for g, b in zip(out, beats):
                if b.get('edited'):
                    g.pop('junctional_premature', None)
            return out
        # not computed for this recording yet: no R-on-T value ("-") and no
        # report numbers, not those of the recording opened before
        self._r_on_t_text = None
        self._report_stats, self._report_stats_path = None, None
        if isinstance(getattr(self, '_summary', None), dict):
            self._summary['r_on_t'] = None
            self._summary['report_stats'] = None
        if getattr(self, '_ectopic_pending_path', None) != path:
            self._ectopic_pending_path = path

            def _done(_beats, p=path):
                self._ectopic_pending_path = None
                if getattr(getattr(self._replay_engine, '_reader', None), 'path', None) == p:
                    self._reload_event_lists()

            detect_ectopic_beats_async(path, _done)
        return None

    def _set_report_stats(self, path):
        """The report's own summary numbers for OVERVIEW / REPLAY
        (report_generator.recording_stats: total beats, VE / SVE, Avg / Max /
        Min and Sinus HR, Longest RR, AF / Flutter, paced) into the summary
        as 'report_stats', once per recording; kept in self._report_stats
        (the summary is rebuilt elsewhere; _refresh_ui and
        _push_ischemia_to_panels put it back). The two tables are redrawn
        when it is new. Was: the live 5 s chunks' numbers, which differ from
        the report (VE 0, SVE 0, Max HR 200, AF Duration 0.0 m)."""
        if getattr(self, '_report_stats_path', None) == path:
            return
        try:
            from .report_generator import recording_stats
            stats = recording_stats(os.path.dirname(path))
        except Exception as e:
            print(f"[Holter] report numbers unavailable: {e}")
            stats = None
        self._report_stats, self._report_stats_path = stats, path
        if not isinstance(getattr(self, '_summary', None), dict):
            return
        self._summary['report_stats'] = stats
        if hasattr(self, '_expert_panel'):
            self._expert_panel.update_from_metrics(self._metrics_list, self._summary, session_dir=self.session_dir)
        if hasattr(self, '_replay_panel'):
            self._replay_panel.update_summary(self._summary)

    def _on_af_episodes_changed(self):
        """AF ANALYSIS removed or brought back AF / AFL episodes: the report
        numbers (AF duration, AF avg HR) are read again for OVERVIEW /
        REPLAY -- _set_report_stats reads them once per recording."""
        path = getattr(self, '_report_stats_path', None)
        if path:
            self._report_stats_path = None
            self._set_report_stats(path)

    def _on_lorenz_beat_labels_changed(self):
        """The doctor gave the selected beats another label from the LORENZ
        or REPLAY scatter's right-click menu (FreehandLorenzCanvas, saved in
        beat_label_edits; 2026-12-30, the user), or a TEMPLATE card's beats
        another class (holter_template._relabel_cards, 2026-12-31): the HISTOGRAM tab reads the
        beats again (it does that itself for its own changes), then
        everything _on_beat_labels_changed reads again."""
        if hasattr(self, '_hist_panel'):
            self._hist_panel.update_from_metrics(self._metrics_list, session_dir=self.session_dir)
        self._on_beat_labels_changed()

    def _on_beat_labels_changed(self):
        """The doctor gave a beat another label on the HISTOGRAM tab
        (beat_label_edits; 2026-12-09, the user): what is read from the
        detector's beats is read again -- the summary's NN HRV and the report
        numbers (OVERVIEW / REPLAY), the event lists and R-on-T, both Lorenz
        plots, the RR trends (OVERVIEW / REPLAY / LORENZ, the ST tab's HR
        graph), the HRV tab, the TEMPLATE cards (since 2026-12-31, when their
        own edits became saved beat labels: built again now if that tab is
        on screen, else when it is next shown). The wait
        cursor meanwhile (~1 s for 37 min of recording, ~4 s for 14 h)."""
        path = getattr(getattr(self._replay_engine, '_reader', None), 'path', None) if self._replay_engine else None
        if not path:
            return
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            # the summary's NN HRV (replay_engine._nn_hrv), only where it has one
            if isinstance(getattr(self, '_summary', None), dict) and self._summary.get('hrv_source') == 'nn':
                try:
                    from .panels.holter_hrv import nn_summary
                    self._summary.update(nn_summary(path, float(self._replay_engine.duration_sec)) or {})
                except Exception as e:
                    print(f"[Holter] NN HRV not read again: {e}")
            self._report_stats_path = None
            self._set_report_stats(path)
            self._reload_event_lists()
            if hasattr(self, '_lorenz_tab_panel'):
                self._lorenz_tab_panel.update_from_metrics(self._metrics_list, session_dir=self.session_dir)
            if hasattr(self, '_replay_panel'):
                self._replay_panel.update_lorenz(self._metrics_list, session_dir=self.session_dir)
            if hasattr(self, '_expert_panel'):        # its RR trend reads the beats
                self._expert_panel.update_from_metrics(self._metrics_list, self._summary, session_dir=self.session_dir)
            if hasattr(self, '_st_panel'):            # the Tend chart's HR graph reads the beats
                self._st_panel.refresh_hr_graph()
            if hasattr(self, '_hrv_panel'):
                self._hrv_panel.update_hrv(self._metrics_list, self._summary, session_dir=self.session_dir)
            if hasattr(self, '_template_panel'):
                self._template_panel.refresh_after_beat_labels()
        finally:
            QApplication.restoreOverrideCursor()

    def _set_r_on_t_summary(self, beats):
        """The OVERVIEW / REPLAY "R-on-T PVC" value from the PVC / PAC
        detector's beats (ectopic_beats_detector.mark_r_on_t): "0", or the
        count and the first one's system time, "3 (first 12:50:11)". Kept in
        self._r_on_t_text (the summary is rebuilt elsewhere; _refresh_ui and
        _push_ischemia_to_panels put it back); the two tables are redrawn
        when it changes."""
        hits = sorted(float(b.get('timestamp', 0.0) or 0.0) for b in beats or [] if b.get('r_on_t'))
        text = "0"
        if hits:
            start = getattr(getattr(self._replay_engine, '_reader', None), 'start_time', None) \
                if self._replay_engine else None
            first = (datetime.fromtimestamp(float(start) + hits[0]).strftime('%H:%M:%S') if start
                     else f"{int(hits[0] // 3600):02d}:{int((hits[0] % 3600) // 60):02d}:{int(hits[0] % 60):02d}")
            text = f"{len(hits)} (first {first})"
        self._r_on_t_text = text
        if not isinstance(getattr(self, '_summary', None), dict) or self._summary.get('r_on_t') == text:
            return
        self._summary['r_on_t'] = text
        if hasattr(self, '_expert_panel'):
            self._expert_panel.update_from_metrics(self._metrics_list, self._summary, session_dir=self.session_dir)
        if hasattr(self, '_replay_panel'):
            self._replay_panel.update_summary(self._summary)

    def _reload_event_lists(self):
        """Rebuild the linked events and reload the panels that list them."""
        events = self._build_linked_events()
        if hasattr(self, '_events_panel'):
            self._events_panel.load_events(events, self._summary)
        if hasattr(self, '_edit_event_panel'):
            self._edit_event_panel.load_events(events, self._summary)
        if hasattr(self, '_edit_segments_panel'):
            self._edit_segments_panel.load_events(self._build_segment_events(), self._summary, self._metrics_list)

    def _build_segment_events(self) -> list:
        """EDIT SEGMENTS' list (2026-12-07, the user: segments, not the PVC /
        PAC events): the auto and manual segment rows of the report's Event
        Timeline (report_generator._build_timeline_events) -- auto segments
        (the doctor's label changes applied, deleted ones left out; read
        whether or not "Auto Arrhythmia Detection" was pressed since
        2026-12-30, as the report -- was: only after the click, as Full
        Disclosure's marks), Asystole and manual segments. Its
        Normal Sinus Rhythm rows and manual beat rows are left out (the
        user, 2026-12-07: only auto and manual marked segments). A start
        row and its end row become one row. Each row: 'timestamp' /
        'start_sec', 'end_sec' (the segment's end), 'length_sec' (the
        segment strip length, _SEGMENT_STRIP_SEC = 7 s by default, the
        user's choice), 'label', 'source' 'Auto' | 'Manual'; sorted by
        start."""
        sd = self.session_dir
        if not sd:
            return []
        try:
            from .report_generator import _build_timeline_events
            timeline = _build_timeline_events(sd, metrics=self._metrics_list or None)
        except Exception as e:
            print(f"[HolterUI] Could not build the segment list: {e}")
            return []
        kinds = (("Auto segment marked (", "Auto segment marked end (", 'Auto'),
                 ("Segment manual marked (", "Segment manual marked end (", 'Manual'))
        rows, ends = [], []
        for ev in timeline:
            lbl = str(ev.get('label', ''))
            t = float(ev.get('timestamp', 0.0) or 0.0)
            for start_pfx, end_pfx, source in kinds:
                if lbl.startswith(end_pfx):
                    ends.append((t, lbl[len(end_pfx):-1], source))
                    break
                if lbl.startswith(start_pfx):
                    rows.append({'timestamp': t, 'start_sec': t, 'end_sec': t,
                                 'label': lbl[len(start_pfx):-1], 'source': source})
                    break
        # each start takes the first unused end row of its label and source after it
        used = set()
        for r in rows:
            for k, (t, name, source) in enumerate(ends):
                if k not in used and name == r['label'] and source == r['source'] and t >= r['start_sec']:
                    used.add(k)
                    r['end_sec'] = t
                    break
        for r in rows:
            r['length_sec'] = _SEGMENT_STRIP_SEC
        return sorted(rows, key=lambda r: (r['start_sec'], r['source']))

    def _build_linked_events(self) -> list:
        events = []
        # 1. Manual marks and user-saved events from replay engine
        if self._replay_engine:
            try:
                for ev in (self._replay_engine.get_events_list() or []):
                    if ev.get('is_manual', False) or ev.get('source') == 'Manual':
                        events.append(dict(ev))
            except Exception:
                pass

        # 2. Collect all beats from metrics
        all_beats = []
        for metric in self._metrics_list or []:
            for b in metric.get('all_beats', []) or []:
                if isinstance(b, dict):
                    all_beats.append(b)

            # Only "Normal Sinus Rhythm" / "Sinus Rhythm" from the live 5 s
            # chunks. Was every label with "sinus" / "normal" in it: also
            # Sinus Bradycardia / Tachycardia / Arrhythmia and "Tachycardia
            # (non-sinus)" -- the live classifier's, not the detector's (at
            # 15:14:21 of 2026-11-28_15-04-51 "Sinus Bradycardia" inside a
            # Third-degree AV Block)
            base_t = float(metric.get('t', 0.0) or 0.0)
            for label in metric.get('arrhythmias', []) or []:
                lbl = str(label).strip()
                if lbl.lower() in ('normal sinus rhythm', 'sinus rhythm'):
                    events.append({
                        'timestamp': base_t,
                        'label': lbl,
                        'source': 'analysis',
                        'confidence': 1.0,
                        'time_str': _sec_to_hms(base_t),
                    })

        # 3. Generate auto-detection badge events (PVC / PAC single, couplet ... run, bigeminy, etc.)
        try:
            from .holter_summary_calc import get_template_beats_for_badges
            # Beats from ectopic_beats_detector when it has run for this
            # recording (else started in the background; the event lists
            # reload when it is done) -- the live labels until then.
            ectopic = self._ectopic_pattern_beats()
            badges = get_template_beats_for_badges(ectopic if ectopic is not None else all_beats, [])
            junctional_premature_times = {
                round(float(b.get('timestamp', 0.0) or 0.0), 3)
                for b in (ectopic or []) if b.get('junctional_premature')
            }
            for b in badges:
                badge_name = b.get('name', '').strip()
                if not badge_name:
                    continue
                # Only the PVC / PAC events (single, couplet, run, bigeminy ...)
                # and paced beats -- no other beat badge
                if (b.get('code') in ('V', 'S', 'P') and not
                        (b.get('code') == 'S' and
                         round(float(b.get('timestamp', 0.0) or 0.0), 3) in junctional_premature_times)):
                    events.append({
                        'timestamp': float(b.get('timestamp', 0.0) or 0.0),
                        'label': badge_name,
                        'source': 'analysis',
                        'confidence': 1.0,
                        'time_str': _sec_to_hms(float(b.get('timestamp', 0.0) or 0.0)),
                    })

            # Escape beats are deliberately separate from PVC/PAC badges.
            # They retain the detector beat time and are added only to the
            # PAC/PVC event lists so a doctor can review them there without
            # changing the existing Overview/Replay/Template classifications.
            for beat in ectopic or []:
                escape_type = str(beat.get('escape_type', '')).lower()
                if escape_type not in ('atrial', 'ventricular', 'junctional') and not beat.get('junctional_premature'):
                    continue
                t = float(beat.get('timestamp', 0.0) or 0.0)
                if beat.get('junctional_premature'):
                    # 'JP', Full Disclosure's lead I letter for it (2026-12-28,
                    # the user: "holter_ui event list me bhi JP kar do"); was
                    # 'JE', a junctional escape's code. The beat_id
                    # ('JP_<sec>') is EDIT EVENT's Event ID; a saved annotation
                    # keeps its own id and is never matched back by it.
                    name, event_code = 'Junctional Premature', 'JP'
                else:
                    name = {'atrial': 'Atrial Escape', 'ventricular': 'Ventricular Escape',
                            'junctional': 'Junctional Escape'}[escape_type]
                    event_code = {'atrial': 'AE', 'ventricular': 'VE', 'junctional': 'JE'}[escape_type]
                events.append({
                    'timestamp': t,
                    'label': name,
                    'source': 'analysis',
                    'confidence': 1.0,
                    'beat_id': f'{event_code}_{t:.3f}',
                    'event_code': event_code,
                    'template_label': name,
                    'time_str': _sec_to_hms(t),
                })
        except Exception as e:
            print(f"[HolterUI] Error generating badge events: {e}")

        events.sort(key=lambda e: float(e.get('timestamp', 0.0) or 0.0))
        dedup = []
        seen = set()
        for ev in events:
            key = (round(float(ev.get('timestamp', 0.0) or 0.0), 3), str(ev.get('label', '')))
            if key in seen:
                continue
            seen.add(key)
            dedup.append(ev)
        return dedup

    def _update_live_ui(self):
        if not self._writer or not self._writer.is_running:
            if hasattr(self, '_live_timer'):
                self._live_timer.stop()
            self._load_session()
            self._refresh_ui()
            return
        stats = self._writer.get_live_stats()
        if hasattr(self, '_status_bar'):
            self._status_bar.update_stats(stats['bpm'], stats['arrhythmias'])
        snapshot = None
        if hasattr(self._writer, 'get_live_analysis_snapshot'):
            snapshot = self._writer.get_live_analysis_snapshot(getattr(self, '_last_live_seq', -1))
        if snapshot:
            self._last_live_seq = snapshot.get('seq', self._last_live_seq)
            self._metrics_list = snapshot.get('metrics', [])
            self._summary = snapshot.get('summary', {})
            self._refresh_ui()
        if hasattr(self, '_wave_panel'):
            self._wave_panel.refresh_waveforms()
        # Also refresh _replay_panel lead strips from live data on every tick
        if hasattr(self, '_replay_panel') and not self._replay_engine and self._live_source is not None:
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
        if snapshot is None and stats['elapsed'] % 15 < 2:
            self._load_session()
            self._refresh_ui()

    def _refresh_st_episodes(self):
        """Put the ST Elevation / ST Depression and T wave (T Inversion and
        Tall T Wave together) episodes of this recording into the summary
        ('st_episodes', 't_episodes') and
        redraw the OVERVIEW and REPLAY tables. They are values, not auto
        arrhythmia marks: ischemia_detection reads the recording itself and
        has nothing to do with the auto arrhythmia detection or its button.
        Uses the cached result; if there is none yet, the calculation runs in
        the background and the rows ("-" meanwhile) fill in when it is done.
        With the doctor's ST TENDENCY changes (events removed, ST at the
        confirmed I / J / K); that tab calls this again when they change."""
        session_dir = getattr(self, 'session_dir', '') or ''
        ecgh_path = os.path.join(session_dir, 'recording.ecgh') if session_dir else ''
        st_eps, t_eps = None, None
        try:
            from .ischemia_detection import get_cached_ischemia, ischemia_async
            # with the doctor's ST TENDENCY changes: events removed there,
            # ST at the confirmed I / J / K (holter_st.apply_st_doctor_changes)
            from .panels.holter_st import apply_st_doctor_changes
            if ecgh_path and os.path.exists(ecgh_path):
                cached = apply_st_doctor_changes(session_dir, get_cached_ischemia(ecgh_path))
                if cached is not None:
                    st_eps = cached.get('st', [])
                    t_eps = cached.get('t', []) + cached.get('tall_t', [])
                    self._st_info = cached.get('st_info')
                    self._qrs_axis = cached.get('axis')
                elif not getattr(self, '_ischemia_pending', False):
                    self._ischemia_pending = True

                    def _done(result, path=ecgh_path):
                        self._ischemia_pending = False
                        if getattr(self, 'session_dir', '') and                                 os.path.join(self.session_dir, 'recording.ecgh') == path:
                            result = apply_st_doctor_changes(self.session_dir, result) or {}
                            self._st_episodes = result.get('st', [])
                            self._t_episodes = result.get('t', []) + result.get('tall_t', [])
                            self._st_info = result.get('st_info')
                            self._qrs_axis = result.get('axis')
                            self._push_ischemia_to_panels()
                    ischemia_async(ecgh_path, _done)
        except Exception as e:
            print(f"[Holter UI] ST / T Inversion unavailable: {e}")
        self._st_episodes = st_eps
        self._t_episodes = t_eps
        if st_eps is None:
            self._st_info = None
            self._qrs_axis = None
        self._push_ischemia_to_panels()

    def _push_ischemia_to_panels(self):
        """Put the ST and T Inversion episodes into the summary and redraw the
        OVERVIEW and REPLAY tables."""
        if isinstance(getattr(self, '_summary', None), dict):
            self._summary['st_episodes'] = getattr(self, '_st_episodes', None)
            self._summary['t_episodes'] = getattr(self, '_t_episodes', None)
            self._summary['st_info'] = getattr(self, '_st_info', None)
            self._summary['qrs_axis'] = getattr(self, '_qrs_axis', None)
            self._summary['r_on_t'] = getattr(self, '_r_on_t_text', None)
            self._summary['report_stats'] = getattr(self, '_report_stats', None)
            if hasattr(self, '_expert_panel'):
                self._expert_panel.update_from_metrics(self._metrics_list, self._summary, session_dir=self.session_dir)
            if hasattr(self, '_replay_panel'):
                self._replay_panel.update_summary(self._summary)

    def _refresh_ui(self):
        if isinstance(getattr(self, '_summary', None), dict) and hasattr(self, '_st_episodes'):
            self._summary['st_episodes'] = self._st_episodes
            self._summary['t_episodes'] = getattr(self, '_t_episodes', None)
            self._summary['st_info'] = getattr(self, '_st_info', None)
            self._summary['qrs_axis'] = getattr(self, '_qrs_axis', None)
        if isinstance(getattr(self, '_summary', None), dict):
            self._summary['r_on_t'] = getattr(self, '_r_on_t_text', None)
            self._summary['report_stats'] = getattr(self, '_report_stats', None)
        if hasattr(self, '_summary_cards'):
            self._summary_cards.update_summary(self._summary)
        if hasattr(self, '_insight_panel'):
            self._insight_panel.update_text(self.patient_info, self._summary)
            self._insight_panel.set_session_dir(self.session_dir)
        if hasattr(self, '_edit_preview_panel'):
            self._edit_preview_panel.set_session_dir(self.session_dir)
        if hasattr(self, '_overview_panel'):
            self._overview_panel.update_summary(self._summary)
        if hasattr(self, '_expert_panel'):
            self._expert_panel.update_from_metrics(self._metrics_list, self._summary, session_dir=self.session_dir)
        if hasattr(self, '_hrv_panel'):
            self._hrv_panel.update_hrv(self._metrics_list, self._summary, session_dir=self.session_dir)
        if hasattr(self, '_replay_panel'):
            self._replay_panel.update_lorenz(self._metrics_list, session_dir=self.session_dir)
            self._replay_panel.update_summary(self._summary)
            # During live recording (no replay engine), push current live ECG frame
            if not self._replay_engine and self._live_source is not None:
                try:
                    raw = getattr(self._live_source, 'data', None)
                    if raw is not None and hasattr(raw, '__len__') and len(raw) > 0:
                        import numpy as _np
                        # Build a 12-channel array from live_source.data
                        n_samp = max(len(raw[i]) for i in range(min(12, len(raw))))
                        arr = _np.full((12, n_samp), 2048.0)
                        for i in range(min(12, len(raw))):
                            ch = _np.asarray(raw[i], dtype=float)
                            arr[i, :len(ch)] = ch
                        self._replay_panel.set_replay_frame(arr)
                except Exception:
                    pass
        if hasattr(self, '_hist_panel'):
            self._hist_panel.update_from_metrics(self._metrics_list, session_dir=self.session_dir)
        if hasattr(self, '_lorenz_tab_panel'):
            self._lorenz_tab_panel.update_from_metrics(self._metrics_list, session_dir=self.session_dir)
        if hasattr(self, '_af_panel'):
            if self._replay_engine:
                try:
                    self._af_panel.set_replay_engine(self._replay_engine)
                except Exception:
                    pass
            self._af_panel.update_from_metrics(self._metrics_list, self._summary.get('duration_sec', 0))
        if hasattr(self, '_st_panel'):
            # the opened recording's engine: the panel kept the one the window
            # was built with (another recording's, or none)
            self._st_panel.set_replay_engine(self._replay_engine)
            self._st_panel.update_from_metrics(self._metrics_list)
        if hasattr(self, '_report_table_panel'):
            self._report_table_panel.update_from_metrics(
                self._metrics_list, session_dir=self.session_dir,
                duration_sec=(self._summary or {}).get('duration_sec', 0))
        if hasattr(self, '_record_settings_panel'):
            self._record_settings_panel.set_recording_info(
                self.session_dir, (self._summary or {}).get('duration_sec', 0))
        if hasattr(self, '_utilities_panel'):
            self._utilities_panel.set_session(self.session_dir, (self._summary or {}).get('duration_sec', 0))
        events = self._build_linked_events()
        if hasattr(self, '_events_panel'):
            self._events_panel.set_session_dir(self.session_dir)
            self._events_panel.load_events(events, self._summary)
        if hasattr(self, '_template_panel'):
            if self._replay_engine:
                try:
                    self._template_panel.set_replay_engine(self._replay_engine)
                except Exception:
                    pass
            self._template_panel.update_from_metrics(self._metrics_list, self._summary)
        if hasattr(self, '_edit_event_panel'):
            self._edit_event_panel.set_session_dir(self.session_dir)
            self._edit_event_panel.load_events(events, self._summary)
        if hasattr(self, '_edit_segments_panel'):
            self._edit_segments_panel.set_session_dir(self.session_dir)
            self._edit_segments_panel.load_events(self._build_segment_events(), self._summary, self._metrics_list)
        if hasattr(self, '_wave_panel'):
            self._wave_panel.set_live_source(self._live_source)
        if hasattr(self, '_record_mgmt_panel'):
            self._record_mgmt_panel.output_dir = _resolve_recordings_dir(self.session_dir)
            self._record_mgmt_panel.refresh_records()
        if hasattr(self, '_wave_panel') and self._replay_engine:
            try:
                self._wave_panel.set_replay_engine(self._replay_engine)
            except Exception:
                pass
            self._wave_panel.refresh_waveforms()
        if hasattr(self, '_expert_panel') and self._replay_engine:
            try:
                self._expert_panel.set_replay_frame(self._replay_engine.get_all_leads_data(window_sec=self._current_replay_window_sec()))
            except Exception:
                pass
        if self._replay_engine:
            try:
                self._broadcast_replay_frame(self._replay_engine.get_all_leads_data(window_sec=self._current_replay_window_sec()))
            except Exception:
                pass

        # Update duration label
        dur = self._summary.get('duration_sec', 0)
        dur_h = int(dur // 3600)
        dur_m = int((dur % 3600) // 60)
        dur_s = int(dur % 60)
        if hasattr(self, '_dur_label'):
            self._dur_label.setText(_chip_html("Duration", f"{dur_h:02d}h {dur_m:02d}m {dur_s:02d}s"))
        if hasattr(self, '_patient_chip'):
            patient_name = self.patient_info.get("patient_name") or self.patient_info.get("name") or "Unknown Patient"
            self._patient_chip.setText(_chip_html("Patient", patient_name, UI_SUCCESS))
        if hasattr(self, '_doctor_chip'):
            doctor_name = self.patient_info.get("doctor") or "No referring doctor"
            self._doctor_chip.setText(_chip_html("Doctor", doctor_name))
        if hasattr(self, '_session_chip'):
            session_name = os.path.basename(self.session_dir) if self.session_dir else "Active Session"
            self._session_chip.setText(_chip_html("Session", session_name))
        if hasattr(self, '_rec_time_chip'):
            st_str, end_str = _get_recording_start_end_times(self.session_dir, dur)
            if st_str != "Unknown":
                self._rec_time_chip.setText(_chip_html("Recording", f"{st_str}  →  {end_str}"))
                self._rec_time_chip.show()
            else:
                self._rec_time_chip.hide()
        if hasattr(self, '_analysis_state') and hasattr(self, '_tabs'):
            self._analysis_state.setText(f"Focused view: {self._tabs.tabText(self._tabs.currentIndex())}")

    def _finalize_live_writer(self) -> dict:
        summary = {}
        if not self._writer:
            return summary
        try:
            stop_fn = getattr(self._writer, "stop", None)
            if callable(stop_fn):
                summary = stop_fn() or {}
            else:
                close_fn = getattr(self._writer, "close", None)
                if callable(close_fn):
                    summary = close_fn() or {}
        finally:
            self._writer = None
        return summary

    def _stop_recording(self):
        if self._writer:
            summary = self._finalize_live_writer()
            if hasattr(self, '_status_bar') and self._status_bar is not None:
                self._status_bar.setVisible(False)
                if hasattr(self._status_bar, 'cleanup'):
                    self._status_bar.cleanup()
            
            # Show dialog to collect patient info AFTER recording. Closing it
            # (X / Cancel) discards the recording instead of saving it.
            session_dir = summary.get('session_dir', '') or self.session_dir
            patient_info = ask_recording_details_or_discard(self, session_dir, self.patient_info)
            if patient_info is None:
                self.session_dir = ""
                self.close()
                return
            summary['patient_info'] = patient_info
            self.patient_info = patient_info
            import json
            try:
                with open(os.path.join(summary.get('session_dir', ''), "patient.json"), 'w') as f:
                    json.dump(patient_info, f, indent=4)
            except Exception as e:
                print(f"Failed to save patient.json: {e}")

            _show_message_box(self, QMessageBox.Information, "Recording Complete",
                              f"Comprehensive ECG Analysis recording saved to:\n{summary.get('session_dir', '')}")
            # not opened: it waits in the recordings list, "Not analyzed"
            self._show_new_recording_in_list(summary.get('session_dir', ''))

    def _open_recording(self, session_dir: str, patient_info: dict = None):
        """Open a recording the user picked (recordings list double-click,
        View). Analysed (recording_analysis.is_analysed) -> it opens. Not
        analysed -> "This recording is not analyzed. Would you like to
        analyse it?": Analyse runs every analysis ("Analysing recording... N%"
        popup) and then opens it; Not now leaves the user on the recordings list.
        Was load_completed_session straight away: the analyses then started
        on background threads, and a report preview opened meanwhile ran them
        all a second time."""
        from .recording_analysis import is_analysed, open_when_analysed
        if not session_dir:
            return

        def open_it():
            self.load_completed_session(session_dir, patient_info)
            panel = self._recordings_panel()
            if panel is not None:
                panel.refresh_records()          # its Analysis column now reads "Analyzed"

        if is_analysed(session_dir):
            open_it()
            return
        from .recording_analysis import ask_to_analyse
        name = os.path.basename(os.path.normpath(session_dir))
        try:
            import json
            with open(os.path.join(session_dir, "patient.json"), "r", encoding="utf-8") as f:
                pdata = json.load(f)
            saved = str(pdata.get('name') or pdata.get('patient_name') or '').strip()
            if saved and saved.lower() != 'unknown':
                name = saved
        except Exception:
            pass
        if not ask_to_analyse(self, name, session_dir):
            self._focus_tab("RECORDINGS")
            return
        # A recording Reanalysis has just sent back to "Not analyzed"
        # (_confirm_reanalysis) has every result saved: its analysis ends at
        # once, so the "Analysing recording... N%" popup is shown anyway
        # (show_always) -- only for it, and only this once.
        reanalysed = getattr(self, '_reanalysed_sessions', set())
        key = os.path.normcase(os.path.normpath(session_dir))
        show_always = key in reanalysed
        reanalysed.discard(key)
        open_when_analysed(self, session_dir, open_it, show_always=show_always)

    def _show_new_recording_in_list(self, session_dir: str):
        """A recording that has just been saved (live recording stopped), or
        whose changes Reanalysis has just discarded (_confirm_reanalysis), is
        shown in the recordings list, selected and "Not analyzed" -- not
        opened: the user opens it by double-click and decides there whether
        to analyse it (_open_recording)."""
        panel = self._recordings_panel()
        if panel is None:
            return
        panel.output_dir = _resolve_recordings_dir(session_dir)
        panel.refresh_records()
        if hasattr(panel, '_select_session_row'):
            panel._select_session_row(session_dir)
        self._focus_tab("RECORDINGS")

    def _build_report_preview(self):
        """PREVIEW tab asked for a preview: build the same PDF as Generate
        Report, but into the temp folder (nothing saved with the recording),
        on a worker thread, and hand it to the panel."""
        from PyQt5.QtCore import QThread, pyqtSignal

        class PreviewWorker(QThread):
            done = pyqtSignal(str)
            error = pyqtSignal(str)

            def __init__(self, session_dir, patient_info, summary, qtc_formula):
                super().__init__()
                self.session_dir = session_dir
                self.patient_info = patient_info
                self.summary = summary
                self.qtc_formula = qtc_formula

            def run(self):
                try:
                    from .report_generator import generate_holter_report_preview
                    self.done.emit(generate_holter_report_preview(
                        session_dir=self.session_dir,
                        patient_info=self.patient_info,
                        summary=self.summary,
                        qtc_formula=self.qtc_formula,
                    ))
                except Exception as e:
                    import traceback
                    traceback.print_exc()
                    self.error.emit(str(e))

        panel = getattr(self, '_insight_panel', None)
        if panel is None or not self.session_dir:
            if panel is not None:
                panel.preview_failed("No recording is open.")
            return
        qtc_formula = self._utilities_panel.selected_qtc_formula() if hasattr(self, '_utilities_panel') else 'Bazett'
        worker = PreviewWorker(self.session_dir, self.patient_info, self._summary, qtc_formula)
        worker.done.connect(panel.show_preview)
        worker.error.connect(panel.preview_failed)
        worker.finished.connect(worker.deleteLater)
        self._preview_worker = worker
        worker.start()

    def _qtc_formula_changed(self, _formula: str):
        """Rebuild the currently shown report when QTc formula changes."""
        panel = getattr(self, '_insight_panel', None)
        if panel is not None and self.session_dir:
            # Formula is a report input, even when recording data and report
            # section selections have not changed.
            panel.refresh(force=True)

    def _edit_preview_wants_pdf(self, force: bool = False):
        """EDIT PREVIEW shows the PREVIEW tab's PDF: PREVIEW builds it again
        when it is out of date (force: the ticks just changed), else the one
        it shows is handed over."""
        panel = getattr(self, '_insight_panel', None)
        edit = getattr(self, '_edit_preview_panel', None)
        if panel is None or edit is None or not self.session_dir:
            return
        panel.refresh(force=force)
        if panel.is_building():
            edit.preview_building()
        elif panel.current_pdf():
            edit.set_pdf(panel.current_pdf())

    def _generate_report(self):
        from PyQt5.QtCore import QThread, pyqtSignal

        # Progress dialog in the app's dark style (#0D1117 panel, green border):
        # the plain QProgressDialog drew in the light Windows style -- its
        # stylesheet background did not apply -- so the white text sat on a
        # light grey box and could not be read.
        progress = QDialog(self, Qt.Dialog | Qt.FramelessWindowHint)
        progress.setObjectName("reportProgress")
        progress.setAttribute(Qt.WA_StyledBackground, True)
        progress.setFixedSize(500, 172)
        progress.setWindowModality(Qt.WindowModal)
        progress.setStyleSheet("""
            QDialog#reportProgress {
                background: #0D1117;
                border: 1px solid #00CC66;
                border-radius: 12px;
            }
            QDialog#reportProgress QLabel { background: transparent; border: none; }
            QDialog#reportProgress QProgressBar {
                background: #161B22;
                border: 1px solid #444444;
                border-radius: 5px;
            }
            QDialog#reportProgress QProgressBar::chunk {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                    stop:0 #00CC66, stop:0.6 #00FF00, stop:1 #66FFB3);
                border-radius: 5px;
            }
        """)
        p_layout = QVBoxLayout(progress)
        p_layout.setContentsMargins(28, 22, 28, 22)
        p_layout.setSpacing(10)

        p_header = QHBoxLayout()
        p_dot = QLabel("●")
        p_dot.setStyleSheet("color:#00FF00; font-size:13px;")
        p_header.addWidget(p_dot)
        p_title = QLabel("Generating Report")
        p_title.setStyleSheet("color:#FFFFFF; font-size:14px; font-weight:bold; letter-spacing:1px;")
        p_header.addWidget(p_title)
        p_header.addStretch()
        p_elapsed = QLabel("0 s")
        p_elapsed.setStyleSheet("color:#00CC66; font-size:12px; font-weight:bold;")
        p_header.addWidget(p_elapsed)
        p_layout.addLayout(p_header)

        p_message = QLabel("Generating Comprehensive ECG Analysis Report. Please wait...")
        p_message.setStyleSheet("color:#FFFFFF; font-size:12px;")
        p_layout.addWidget(p_message)

        p_bar = QProgressBar()
        p_bar.setRange(0, 0)            # busy: the report has no steps to count
        p_bar.setTextVisible(False)
        p_bar.setFixedHeight(10)
        p_layout.addWidget(p_bar)

        p_note = QLabel("This may take a few moments depending on recording length.")
        p_note.setStyleSheet("color:#E6EDF3; font-size:10px;")
        p_layout.addWidget(p_note)

        # seconds since start, so the wait visibly moves on
        p_started = time.monotonic()
        p_timer = QTimer(progress)
        p_timer.timeout.connect(lambda: p_elapsed.setText(f"{int(time.monotonic() - p_started)} s"))
        p_timer.start(500)
        progress.finished.connect(p_timer.stop)
        progress.show()

        class ReportWorker(QThread):
            finished = pyqtSignal(str)
            error = pyqtSignal(str)
            
            def __init__(self, session_dir, patient_info, summary, qtc_formula):
                super().__init__()
                self.session_dir = session_dir
                self.patient_info = patient_info
                self.summary = summary
                self.qtc_formula = qtc_formula
                
            def run(self):
                try:
                    from .report_generator import generate_holter_report
                    path = generate_holter_report(
                        session_dir=self.session_dir,
                        patient_info=self.patient_info,
                        summary=self.summary,
                        qtc_formula=self.qtc_formula,
                    )
                    self.finished.emit(path)
                except Exception as e:
                    import traceback
                    traceback.print_exc()
                    self.error.emit(str(e))
                    
        qtc_formula = self._utilities_panel.selected_qtc_formula() if hasattr(self, '_utilities_panel') else 'Bazett'
        self._report_worker = ReportWorker(self.session_dir, self.patient_info, self._summary, qtc_formula)
        
        def on_finished(path):
            progress.close()
            if hasattr(self, '_insight_panel'):
                self._insight_panel.load_pdf(path)
            _show_message_box(self, QMessageBox.Information, "Report Generated",
                              f"Comprehensive ECG Analysis report saved:\n{path}")

        def on_error(err_str):
            progress.close()
            _show_message_box(self, QMessageBox.Warning, "Report Error",
                              f"Could not generate report:\n{err_str}")
            
        self._report_worker.finished.connect(on_finished)
        self._report_worker.error.connect(on_error)
        self._report_worker.start()

    def attach_writer(self, writer, session_dir: str = "", patient_info: dict = None):
        self._writer = writer
        self._last_live_seq = -1
        if session_dir:
            self.session_dir = session_dir
        if patient_info is not None:
            self.patient_info = _normalize_patient_info(patient_info)
        if hasattr(self, '_edit_event_panel'):
            self._edit_event_panel.set_session_dir(self.session_dir)
        if hasattr(self, '_events_panel'):
            self._events_panel.set_session_dir(self.session_dir)
        if hasattr(self, '_edit_segments_panel'):
            self._edit_segments_panel.set_session_dir(self.session_dir)
        if writer and not hasattr(self, '_status_bar'):
            self._status_bar = HolterStatusBar(self, target_hours=self._duration_hours)
            self._status_bar.stop_requested.connect(self._stop_recording)
            self.layout().insertWidget(1, self._status_bar)
        if writer and not hasattr(self, '_live_timer'):
            self._live_timer = QTimer(self)
            self._live_timer.timeout.connect(self._update_live_ui)
        if writer and hasattr(self, '_live_timer') and not self._live_timer.isActive():
            self._live_timer.start(1000)
        self._refresh_ui()

    def load_completed_session(self, session_dir: str, patient_info: dict = None):
        self.session_dir = session_dir
        self._last_live_seq = -1
        self.patient_info = _normalize_patient_info(patient_info or {})
        if hasattr(self, '_edit_event_panel'):
            self._edit_event_panel.set_session_dir(self.session_dir)
        if hasattr(self, '_events_panel'):
            self._events_panel.set_session_dir(self.session_dir)
        if hasattr(self, '_edit_segments_panel'):
            self._edit_segments_panel.set_session_dir(self.session_dir)
        if getattr(self, "_replay_engine", None) and self._replay_engine.is_playing():
            self._replay_engine.pause()
        if hasattr(self, "_replay_panel"):
            try:
                self._replay_panel._slider.blockSignals(True)
                self._replay_panel._slider.setValue(self._replay_panel._slider_sec_to_value(0))
                self._replay_panel._slider.blockSignals(False)
                self._replay_panel._pos_label.setText(_sec_to_hms(0))
                self._replay_panel._play_btn.setText("Play")
            except Exception:
                pass
            self._set_record_browser_enabled(True)
        self._writer = None
        self._load_session()
        if hasattr(self, '_record_mgmt_panel'):
            self._record_mgmt_panel.output_dir = _resolve_recordings_dir(session_dir)
            self._record_mgmt_panel.set_active_session(self.session_dir)
        if hasattr(self, '_replay_panel') and getattr(self, '_replay_engine', None):
            self._replay_panel.set_replay_engine(self._replay_engine)
            try:
                self._replay_panel.seek_requested.disconnect(self._on_seek_requested)
            except Exception:
                pass
            self._replay_panel.seek_requested.connect(self._on_seek_requested)
        if hasattr(self, '_template_panel') and getattr(self, '_replay_engine', None):
            try:
                self._template_panel.set_replay_engine(self._replay_engine)
            except Exception:
                pass
        self._refresh_ui()
        if hasattr(self, '_tabs'):
            self._tabs.setCurrentIndex(0)

    def close_current_session_if_needed(self, session_to_delete: str) -> bool:
        """
        Closes the current session if it matches the session being deleted.
        Returns True if the session was closed.
        """
        if not hasattr(self, 'session_dir') or not self.session_dir:
            return False
        if not os.path.normpath(self.session_dir) == os.path.normpath(session_to_delete):
            return False
        if hasattr(self, "_replay_engine") and self._replay_engine:
            try:
                self._replay_engine.close()
            except Exception:
                pass
            self._replay_engine = None
        self.session_dir = None
        return True

    def changeEvent(self, event):
        """Handle window state changes to preserve maximized state."""
        super().changeEvent(event)
        if event.type() == QEvent.WindowStateChange:
            # When window state changes, re-apply maximized state
            if self.isVisible():
                QTimer.singleShot(100, self.showMaximized)

    def showEvent(self, event):
        """Ensure window maintains maximized state when shown."""
        super().showEvent(event)
        # Restore maximized state when window is shown
        QTimer.singleShot(50, self.showMaximized)

    def closeEvent(self, event):
        if self._writer:
            try:
                self._finalize_live_writer()
            except Exception:
                pass
        if hasattr(self, '_template_panel'):
            try:
                self._template_panel.stop_background()      # its shape reader of a long recording
            except Exception:
                pass
        if self._replay_engine:
            try:
                self._replay_engine.close()
            except Exception:
                pass
        super().closeEvent(event)
