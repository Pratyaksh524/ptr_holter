"""Analyse a recording completely before it is opened.

A new recording (live recording stopped, or imported) waits in the recordings
list, its "Analysis" column "Not analyzed" (is_analysed). The user opens it
by double-click (or View): analysed, it opens at once; not analysed,
holter_ui._open_recording asks "This recording is not analyzed. Would you
like to analyse it?" -- Not now stays on the list, Analyse calls open_when_analysed():
the "Analysing recording... N%" popup runs every signal-only analysis, in
one fixed order, and the recording opens at 100%. analysis_done.json then
marks it analysed for its file, code, patient age and configuration.

Why: the analyses used to start in the background when a recording opened,
each on its own thread, and the report preview called the same functions
directly -- it did not wait for a running background job but started the
same computation again, both on the same CPU. On 87 min of recording the
first preview took 416 s; with every result saved it takes 3 s
(2026-10-30_12-01-08, 2026-11-19). Run once here, every panel and the report
read the saved results.

The analyses (all from the signal alone; the "Auto Arrhythmia Detection"
button only shows or hides the auto segments, it does not compute them):
  1. auto segments            auto_segment_arrthymia_detection.detect_arrhythmias
  2. Asystole                 auto_segment_arrthymia_detection.detect_asystole_segments
  3. lead-off spans           lead_off_detection.detect_lead_off_spans
  4. PVC / PAC beats          ectopic_beats_detector.detect_ectopic_beats (needs 1)
  5. ST / T episodes, QRS axis  ischemia_detection.compute_ischemia
  6. PQRST intervals          pqrst_measure.recording_frames
  7. Full Disclosure beats    report_generator._full_disclosure_beat_times
Each is the module's own cached function: what it computes and saves is
unchanged, this only decides when it runs. Manual markings, events and edited
strips are not analyses and are not touched.

Reanalysis (holter_ui._confirm_reanalysis) goes the other way:
discard_doctor_changes() moves every change the doctor saved on the recording
(_DOCTOR_FILES, EDIT EVENT's labels) to discarded_changes/<date_time>/ in its
folder and removes analysis_done.json, so the list shows "Not analyzed".
The results above are kept: they hold the detector's output only, no edit
writes them, so analysing again reads them back at once and the recording
opens as the software's own analysis left it (checked 2026-12-01 on
2026-11-16_09-48-46 and 2026-11-28_12-14-57: every result and every view
the same as a clean copy's).
"""

import os
import threading
import time
from typing import Callable, Optional

# (name, seconds of work per second of recording) -- the weight of each step
# in the percentage. Measured with this module, cold (no saved result), on
# 2026-10-30_12-01-08 (5210 s) on the development PC: 102.0, 0.1, 2.4, 29.4,
# 67.9, 17.4, 6.7 s -- 226 s in all (~1 h for 24 h of recording). Only the
# ratios matter: the run scales them by the speed it sees on the steps done.
_STEPS = (
    ('segments', 0.01960),
    ('asystole', 0.00002),
    ('lead_off', 0.00046),
    ('ectopic', 0.00564),
    ('ischemia', 0.01300),
    ('pqrst', 0.00334),
    ('fd_beats', 0.00129),
)

_POPUP_DELAY_MS = 300      # a recording analysed before opens without a popup flash
_busy = False              # one analysis at a time (the popup is modal)


def _ecgh(session_dir: str) -> str:
    return os.path.join(session_dir, 'recording.ecgh')


# Written by run_analysis when every step has its result saved: the key each
# result was saved under. is_analysed compares it with the keys the modules
# would use now -- the file (size / time), the code, the patient's age, the
# clinical configuration -- without reading the results themselves (the
# recordings list asks for every row: reading a 24 h recording's beats and
# frames took seconds, and the first check in a process ~2 s even for 1 min).
_DONE_FILENAME = 'analysis_done.json'
_RESULT_FILES = ('auto_segments_cache.json', 'asystole_segments_cache.json', 'lead_off_cache.json',
                 'ectopic_beats_cache.json', 'ischemia_cache.json', 'pqrst_cache.json',
                 'full_disclosure_beats_cache.json')


def _current_keys(session_dir: str) -> Optional[dict]:
    """The key of every saved result as the modules build it now; None when
    one cannot be built (no file, or code that cannot be read: no disk cache
    then, so nothing can be "analysed" either)."""
    import json
    path = _ecgh(session_dir)
    try:
        from .auto_segment_arrthymia_detection import _cache_key as segments_key, _code_fingerprint
        if not _code_fingerprint():
            return None
        from .ectopic_beats_detector import _cache_key as ectopic_key
        from .ischemia_detection import _cache_key as ischemia_key
        from .lead_off_detection import _cache_key as lead_off_key
        from .pqrst_measure import _frames_cache_key
        from .report_generator import _fd_beats_key
        pqrst = _frames_cache_key(path)
        keys = {
            'segments': segments_key(path),       # also the Asystole result's key
            'lead_off': lead_off_key(path),
            'ectopic': ectopic_key(path),
            'ischemia': ischemia_key(path),
            'pqrst': json.dumps(pqrst) if pqrst[3] else None,
            'fd_beats': _fd_beats_key(session_dir),
        }
    except Exception as e:
        print(f"[Analysis] Could not build the result keys: {e}")
        return None
    if not all(keys.values()) or 'nocode' in str(keys['ischemia']):
        return None
    return keys


def is_analysed(session_dir: str) -> bool:
    """Every analysis of the recording is saved for the current file, code,
    patient age and configuration: analysis_done.json holds the keys the
    modules would use now and every result file is there. Computes nothing
    and reads no result (a few ms). A recording analysed before this file
    existed shows as not analysed; analysing it then only reads its saved
    results and writes the file."""
    import json
    if not os.path.exists(_ecgh(session_dir)):
        return False
    try:
        with open(os.path.join(session_dir, _DONE_FILENAME), 'r', encoding='utf-8') as f:
            done = json.load(f)
    except (OSError, ValueError):
        return False
    if not all(os.path.exists(os.path.join(session_dir, name)) for name in _RESULT_FILES):
        return False
    keys = _current_keys(session_dir)
    return keys is not None and isinstance(done, dict) and done.get('keys') == keys


def _write_done(session_dir: str) -> None:
    """analysis_done.json, after every step of run_analysis has its result."""
    import json
    keys = _current_keys(session_dir)
    if keys is None:
        return
    target = os.path.join(session_dir, _DONE_FILENAME)
    tmp = f"{target}.{os.getpid()}.{threading.get_ident()}.tmp"
    try:
        with open(tmp, 'w', encoding='utf-8') as f:
            json.dump({'keys': keys, 'analysed_at': time.strftime('%Y-%m-%d %H:%M:%S')}, f, indent=1)
        os.replace(tmp, target)
    except OSError as e:
        print(f"[Analysis] Could not save {_DONE_FILENAME}: {e}")
        try:
            os.remove(tmp)
        except OSError:
            pass


# ---------------------------------------------------------------------------
# Reanalysis: the doctor's changes back off the recording
# ---------------------------------------------------------------------------
# Every change a doctor saves on a recording, each in its own file next to
# the analysis results (which no edit writes):
_DOCTOR_FILES = (
    'manual_beats.json',                     # Full Disclosure: beats labelled by hand
    'manual_segments.json',                  # Full Disclosure: segments marked by hand
    'deleted_auto_segments.json',            # auto segments removed (Full Disclosure, AF ANALYSIS)
    'relabeled_auto_segments.json',          # auto segments given another label (auto_segment_edits)
    'auto_arrhythmia_marking_enabled.json',  # "Auto Arrhythmia Detection" pressed
    'af_tab_removed.json',                   # manual AF removed in AF ANALYSIS (its restore copy)
    'hrv_events.json',                       # HRV Event: periods inserted, rows removed, its Conclusion
    'sleep_apnea_events.json',               # UTILITIES Sleep Apnea: events deleted / cleared, its Conclusion
    'st_tendency.json',                      # ST TENDENCY: confirmed I / J / K, ST / T events removed, its Conclusion
    'report_preview.pdf',                    # PREVIEW's last preview, built with the changes
    'report_preview_key.json',
)
DISCARDED_DIR = 'discarded_changes'


def _json_list_len(path: str) -> int:
    import json
    try:
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return len(data) if isinstance(data, list) else 0
    except (OSError, ValueError):
        return 0


def doctor_changes(session_dir: str) -> dict:
    """How many of each change the doctor has saved on the recording:
    manual beats / segments, auto segments relabelled / removed, "Auto
    Arrhythmia Detection" on, EDIT EVENT labels, the HRV Event table's
    edits (rows removed / periods inserted / Conclusion: hrv_events.json),
    the ST TENDENCY tab's changes (confirmed I / J / K, events removed,
    Conclusion: st_tendency.json).
    The Reanalysis popup only asks whether there is any (its wording), it
    does not list them."""
    from .auto_segment_arrthymia_detection import is_auto_marking_enabled
    from .session_store import load_annotation_rows
    j = lambda name: _json_list_len(os.path.join(session_dir, name))
    return {
        'manual_beats': j('manual_beats.json'),
        'manual_segments': j('manual_segments.json'),
        'relabelled': j('relabeled_auto_segments.json'),
        'removed': j('deleted_auto_segments.json'),
        'auto_detection_on': bool(is_auto_marking_enabled(session_dir)),
        'edit_event_labels': len(load_annotation_rows(session_dir)),
        'hrv_events': os.path.exists(os.path.join(session_dir, 'hrv_events.json')),
        'st_tendency': os.path.exists(os.path.join(session_dir, 'st_tendency.json')),
    }


def discard_doctor_changes(session_dir: str) -> str:
    """Take every change the doctor saved off the recording and mark it not
    analysed: the _DOCTOR_FILES there and EDIT EVENT's labels (saved as
    annotations.json) go to discarded_changes/<date_time>/ in its folder --
    moved, not deleted, so a change discarded by mistake can be got back;
    nothing reads that folder -- and analysis_done.json is removed. The
    analysis results stay (see the module docstring). Returns the folder the
    changes went to, '' when there was none."""
    import json
    import shutil
    from .session_store import clear_annotations, load_annotation_rows
    keep = os.path.join(session_dir, DISCARDED_DIR, time.strftime('%Y-%m-%d_%H-%M-%S'))
    moved = False
    for name in _DOCTOR_FILES:
        src = os.path.join(session_dir, name)
        if os.path.exists(src):
            os.makedirs(keep, exist_ok=True)
            shutil.move(src, os.path.join(keep, name))
            moved = True
    rows = load_annotation_rows(session_dir)
    if rows:
        os.makedirs(keep, exist_ok=True)
        with open(os.path.join(keep, 'annotations.json'), 'w', encoding='utf-8') as f:
            json.dump(rows, f, indent=1, default=str)
        clear_annotations(session_dir)          # only after the copy is written
        moved = True
    done = os.path.join(session_dir, _DONE_FILENAME)
    if os.path.exists(done):
        os.remove(done)
    return keep if moved else ''


class _Progress:
    """The run's percentage, read by the popup's timer (main thread) while
    the worker thread moves through the steps."""

    def __init__(self, duration_sec: float):
        self.duration = max(1.0, float(duration_sec))
        self.total = sum(rate for _, rate in _STEPS) * self.duration
        self.done_cost = 0.0          # expected cost of the finished steps
        self.step_cost = 0.0          # expected cost of the running step
        self.step_start = time.time()
        self.speed = 1.0              # actual / expected seconds, from the steps that computed
        self._spent = 0.0
        self._expected = 0.0
        self._shown = 0

    def start_step(self, rate: float):
        self.step_cost = rate * self.duration
        self.step_start = time.time()

    def end_step(self, computed: bool):
        if computed and self.step_cost > 0:
            self._spent += time.time() - self.step_start
            self._expected += self.step_cost
            self.speed = max(0.05, self._spent / self._expected)
        self.done_cost += self.step_cost
        self.step_cost = 0.0

    def percent(self) -> int:
        # the running step: its expected time at the speed seen so far, held
        # below its end until it really ends
        expected = self.step_cost * self.speed
        frac = 0.0 if expected <= 0 else min(0.95, (time.time() - self.step_start) / expected)
        pct = int(100.0 * (self.done_cost + frac * self.step_cost) / self.total)
        self._shown = max(self._shown, min(99, pct))      # never back, 100 only at the end
        return self._shown


def run_analysis(session_dir: str, progress: Optional[_Progress] = None) -> None:
    """Every analysis of the recording, in order; each one saved by its own
    module (a step already saved returns at once)."""
    path = _ecgh(session_dir)
    from .auto_segment_arrthymia_detection import detect_arrhythmias, detect_asystole_segments
    from .ectopic_beats_detector import detect_ectopic_beats
    from .file_format import ECGHFileReader
    from .ischemia_detection import compute_ischemia, get_cached_ischemia
    from .lead_off_detection import detect_lead_off_spans
    from .pqrst_measure import recording_frames
    from .report_generator import _full_disclosure_beat_times

    reader = ECGHFileReader(path)
    try:
        # The percentage of every step is its expected time (no step's own
        # progress callback: detect_arrhythmias reports 100% when its
        # parallel part ends, and its bundle branch block pass -- a third of
        # its time -- then runs at a standing 100%).
        def step(name, run):
            t0 = time.time()
            if progress is not None:
                progress.start_step(dict(_STEPS)[name])
            result = run()
            dt = time.time() - t0
            if progress is not None:
                progress.end_step(computed=dt > 1.0)
            print(f"[Analysis] {os.path.basename(session_dir)}: {name} {dt:.1f} s")
            return result

        segments = step('segments', lambda: detect_arrhythmias(reader))
        step('asystole', lambda: detect_asystole_segments(reader))
        step('lead_off', lambda: detect_lead_off_spans(reader))
        step('ectopic', lambda: detect_ectopic_beats(reader, segments))
        step('ischemia', lambda: get_cached_ischemia(path) or compute_ischemia(path))
        step('pqrst', lambda: recording_frames(path))
        step('fd_beats', lambda: _full_disclosure_beat_times(session_dir))
    finally:
        reader.close()
    _write_done(session_dir)


def _expected_minutes_text(duration_sec: float) -> str:
    """How long the analysis takes, from _STEPS (measured on the development
    PC): "under a minute" / "about N min" / "about N h M min"."""
    sec = sum(rate for _, rate in _STEPS) * max(0.0, float(duration_sec or 0.0))
    if sec < 60:
        return "under a minute"
    minutes = int(round(sec / 60.0))
    if minutes < 60:
        return f"about {minutes} min"
    return f"about {minutes // 60} h {minutes % 60:02d} min"


def _recording_rows(name: str, session_dir: str):
    """The recording card's rows -- ("Patient", name), ("Recorded", start ->
    end), ("Length", ...) read from the file's header -- and its duration
    (s); for the "Recording not analyzed" and "Reanalyse recording"
    dialogs."""
    from datetime import datetime
    rec_start = rec_end = length = ''
    duration = 0.0
    if session_dir and os.path.exists(_ecgh(session_dir)):
        try:
            from .file_format import ECGHFileReader
            rd = ECGHFileReader(_ecgh(session_dir))
            try:
                duration = float(rd.duration_sec)
                t0 = float(rd.start_time or 0.0)
            finally:
                rd.close()
            if t0 > 0:
                a, b = datetime.fromtimestamp(t0), datetime.fromtimestamp(t0 + duration)
                rec_start = a.strftime('%Y-%m-%d %H:%M:%S')
                rec_end = b.strftime('%H:%M:%S' if a.date() == b.date() else '%Y-%m-%d %H:%M:%S')
            sec = int(duration)
            length = (f"{sec // 3600}h {sec % 3600 // 60:02d}m {sec % 60:02d}s" if sec >= 3600
                      else f"{sec // 60}m {sec % 60:02d}s")
        except Exception as e:
            print(f"[Analysis] Could not read the recording header: {e}")
    rows = [("Patient", name)] if name else []
    if rec_start:
        rows.append(("Recorded", f"{rec_start}  →  {rec_end}"))
    if length:
        rows.append(("Length", length))
    return rows, duration


def _recording_card(rows):
    """The rows of _recording_rows in a card (panel-alt background, border),
    or None when there are none."""
    from PyQt5.QtWidgets import QFrame, QGridLayout, QLabel
    from .holter_helpers import UI_BORDER, UI_MUTED, UI_PANEL_ALT, UI_TEXT
    if not rows:
        return None
    card = QFrame()
    card.setObjectName("analyseRec")
    card.setStyleSheet(f"QFrame#analyseRec {{ background:{UI_PANEL_ALT}; border:1px solid {UI_BORDER};"
                       f"border-radius:8px; }}")
    grid = QGridLayout(card)
    grid.setContentsMargins(14, 10, 14, 10)
    grid.setHorizontalSpacing(14)
    grid.setVerticalSpacing(6)
    for r, (label, value) in enumerate(rows):
        k = QLabel(label)
        k.setStyleSheet(f"color:{UI_MUTED}; font-size:11px;")
        v = QLabel(str(value))
        v.setStyleSheet(f"color:{UI_TEXT}; font-size:12px; font-weight:700;")
        grid.addWidget(k, r, 0)
        grid.addWidget(v, r, 1)
    grid.setColumnStretch(1, 1)
    return card


def ask_to_analyse(parent, name: str = '', session_dir: str = '') -> bool:
    """"This recording is not analyzed. Would you like to analyse it?" in the
    app's own theme (navy panel, blue accent -- the colours of the other
    Holter dialogs): the recording (patient `name`, start -> end and length
    read from `session_dir`) in a card, what the analysis does and about how
    long it takes; True for Analyse. Was the plain Windows message box, then
    a GitHub-dark box with a green border and a green Yes."""
    from PyQt5.QtCore import Qt
    from PyQt5.QtWidgets import QDialog, QHBoxLayout, QLabel, QPushButton, QVBoxLayout
    from .holter_helpers import (UI_ACCENT, UI_ACCENT_HOVER, UI_BORDER, UI_MUTED, UI_PANEL,
                                 UI_PANEL_ALT, UI_TEXT, UI_WARNING)

    rows, duration = _recording_rows(name, session_dir)

    dialog = QDialog(parent, Qt.Dialog | Qt.FramelessWindowHint)
    dialog.setObjectName("analyseAsk")
    dialog.setAttribute(Qt.WA_StyledBackground, True)
    dialog.setFixedWidth(470)
    dialog.setWindowModality(Qt.WindowModal)
    dialog.setStyleSheet(f"""
        QDialog#analyseAsk {{
            background: {UI_PANEL};
            border: 1px solid {UI_BORDER};
            border-radius: 12px;
        }}
        QDialog#analyseAsk QLabel {{ background: transparent; border: none; }}
        QDialog#analyseAsk QPushButton {{
            min-width: 104px; padding: 8px 18px; border-radius: 8px;
            font-size: 13px; font-weight: bold;
        }}
        QPushButton#analyseYes {{
            background: {UI_ACCENT}; color: #FFFFFF; border: 1px solid {UI_ACCENT};
        }}
        QPushButton#analyseYes:hover {{ background: {UI_ACCENT_HOVER}; border-color: {UI_ACCENT_HOVER}; }}
        QPushButton#analyseNo {{
            background: transparent; color: {UI_TEXT}; border: 1px solid {UI_BORDER};
        }}
        QPushButton#analyseNo:hover {{ background: {UI_PANEL_ALT}; border-color: #3A5378; }}
    """)
    layout = QVBoxLayout(dialog)
    layout.setContentsMargins(24, 22, 24, 20)
    layout.setSpacing(14)

    # header: an icon, the title and one line under it
    header = QHBoxLayout()
    header.setSpacing(12)
    icon = QLabel("!")
    icon.setFixedSize(36, 36)
    icon.setAlignment(Qt.AlignCenter)
    icon.setStyleSheet(f"color:{UI_WARNING}; font-size:18px; font-weight:800; background:{UI_PANEL_ALT};"
                       f"border:1px solid {UI_BORDER}; border-radius:18px;")
    header.addWidget(icon, 0, Qt.AlignTop)
    head_text = QVBoxLayout()
    head_text.setSpacing(2)
    title = QLabel("Recording not analyzed")
    title.setStyleSheet(f"color:{UI_TEXT}; font-size:16px; font-weight:700;")
    head_text.addWidget(title)
    sub = QLabel("This recording is not analyzed. Would you like to analyse it?")
    sub.setWordWrap(True)
    sub.setStyleSheet(f"color:{UI_MUTED}; font-size:12px;")
    head_text.addWidget(sub)
    header.addLayout(head_text, 1)
    layout.addLayout(header)

    # the recording, so the user sees which one it is
    card = _recording_card(rows)
    if card is not None:
        layout.addWidget(card)

    # what happens, and about how long
    what = QLabel("Arrhythmia segments, PVC / PAC beats, ST / QRS axis and Full Disclosure beats "
                  "are found once and saved; the recording then opens."
                  + (f"  Takes {_expected_minutes_text(duration)}." if duration > 0 else ""))
    what.setWordWrap(True)
    what.setStyleSheet(f"color:{UI_MUTED}; font-size:11px;")
    layout.addWidget(what)

    buttons = QHBoxLayout()
    buttons.setSpacing(10)
    buttons.addStretch()
    no_btn = QPushButton("Not now")
    no_btn.setObjectName("analyseNo")
    no_btn.setCursor(Qt.PointingHandCursor)
    no_btn.clicked.connect(dialog.reject)
    yes_btn = QPushButton("Analyse")
    yes_btn.setObjectName("analyseYes")
    yes_btn.setCursor(Qt.PointingHandCursor)
    yes_btn.setDefault(True)
    yes_btn.clicked.connect(dialog.accept)
    buttons.addWidget(no_btn)
    buttons.addWidget(yes_btn)
    layout.addLayout(buttons)
    return dialog.exec_() == QDialog.Accepted


def _reanalyse_dialog(parent, name: str, session_dir: str, has_changes: bool):
    """The REANALYSIS question, in the "Recording not analyzed" dialog's
    theme: an icon, "Reanalyse recording", whether there are changes to
    discard (not which -- asked 2026-12-01), the recording's card, and
    Cancel / Discard and reanalyse (blue). Cancel is the default button:
    Enter or Esc keeps the doctor's changes. Built here, run by
    ask_to_reanalyse."""
    from PyQt5.QtCore import Qt
    from PyQt5.QtWidgets import QDialog, QHBoxLayout, QLabel, QPushButton, QVBoxLayout
    from .holter_helpers import (UI_ACCENT, UI_ACCENT_HOVER, UI_BORDER, UI_MUTED, UI_PANEL,
                                 UI_PANEL_ALT, UI_TEXT, UI_WARNING)
    rows, _ = _recording_rows(name, session_dir)
    dialog = QDialog(parent, Qt.Dialog | Qt.FramelessWindowHint)
    dialog.setObjectName("reanalyseAsk")
    dialog.setAttribute(Qt.WA_StyledBackground, True)
    dialog.setFixedWidth(470)
    dialog.setWindowModality(Qt.WindowModal)
    dialog.setStyleSheet(f"""
        QDialog#reanalyseAsk {{
            background: {UI_PANEL};
            border: 1px solid {UI_BORDER};
            border-radius: 12px;
        }}
        QDialog#reanalyseAsk QLabel {{ background: transparent; border: none; }}
        QDialog#reanalyseAsk QPushButton {{
            min-width: 104px; padding: 8px 18px; border-radius: 8px;
            font-size: 13px; font-weight: bold;
        }}
        QPushButton#reanalyseYes {{
            background: {UI_ACCENT}; color: #FFFFFF; border: 1px solid {UI_ACCENT};
        }}
        QPushButton#reanalyseYes:hover {{ background: {UI_ACCENT_HOVER}; border-color: {UI_ACCENT_HOVER}; }}
        QPushButton#reanalyseNo {{
            background: transparent; color: {UI_TEXT}; border: 1px solid {UI_BORDER};
        }}
        QPushButton#reanalyseNo:hover, QPushButton#reanalyseNo:focus {{
            background: {UI_PANEL_ALT}; border-color: #3A5378;
        }}
    """)
    layout = QVBoxLayout(dialog)
    layout.setContentsMargins(24, 22, 24, 20)
    layout.setSpacing(14)

    header = QHBoxLayout()
    header.setSpacing(12)
    icon = QLabel("↻")
    icon.setFixedSize(36, 36)
    icon.setAlignment(Qt.AlignCenter)
    icon.setStyleSheet(f"color:{UI_WARNING if has_changes else UI_ACCENT}; font-size:20px; font-weight:800;"
                       f"background:{UI_PANEL_ALT}; border:1px solid {UI_BORDER}; border-radius:18px;")
    header.addWidget(icon, 0, Qt.AlignTop)
    head_text = QVBoxLayout()
    head_text.setSpacing(2)
    title = QLabel("Reanalyse recording")
    title.setStyleSheet(f"color:{UI_TEXT}; font-size:16px; font-weight:700;")
    head_text.addWidget(title)
    sub = QLabel("All changes made to this recording will be discarded." if has_changes
                 else "No changes have been made to this recording.")
    sub.setWordWrap(True)
    sub.setStyleSheet(f"color:{UI_MUTED}; font-size:12px;")
    head_text.addWidget(sub)
    header.addLayout(head_text, 1)
    layout.addLayout(header)

    card = _recording_card(rows)
    if card is not None:
        layout.addWidget(card)

    what = QLabel("It returns to “Not analyzed” in the recordings list. "
                  "Open it again to analyse it.")
    what.setWordWrap(True)
    what.setStyleSheet(f"color:{UI_MUTED}; font-size:11px;")
    layout.addWidget(what)

    buttons = QHBoxLayout()
    buttons.setSpacing(10)
    buttons.addStretch()
    no_btn = QPushButton("Cancel")
    no_btn.setObjectName("reanalyseNo")
    no_btn.setCursor(Qt.PointingHandCursor)
    no_btn.clicked.connect(dialog.reject)
    yes_btn = QPushButton("Discard and reanalyse" if has_changes else "Reanalyse")
    yes_btn.setObjectName("reanalyseYes")
    yes_btn.setCursor(Qt.PointingHandCursor)
    yes_btn.setAutoDefault(False)
    yes_btn.clicked.connect(dialog.accept)
    no_btn.setDefault(True)
    buttons.addWidget(no_btn)
    buttons.addWidget(yes_btn)
    layout.addLayout(buttons)
    no_btn.setFocus()
    return dialog


def ask_to_reanalyse(parent, name: str = '', session_dir: str = '', has_changes: bool = True) -> bool:
    """True when the user chooses to discard the changes and reanalyse
    (_reanalyse_dialog)."""
    from PyQt5.QtWidgets import QDialog
    return _reanalyse_dialog(parent, name, session_dir, has_changes).exec_() == QDialog.Accepted


# Each Reanalysis step stays on the loader at least this long, so its line
# can be read: the steps themselves (moving a few files, closing the
# recording, refreshing the list) take milliseconds.
_REANALYSIS_STEP_MS = 400


def _reanalysis_loader(parent):
    """The Reanalysis loader, in the theme of the dialogs before it: title
    and percent, a blue progress bar, the step running. Returns (dialog,
    set_state(percent, text))."""
    from PyQt5.QtCore import Qt
    from PyQt5.QtWidgets import QDialog, QHBoxLayout, QLabel, QProgressBar, QVBoxLayout
    from .holter_helpers import UI_ACCENT, UI_ACCENT_HOVER, UI_BORDER, UI_MUTED, UI_PANEL, UI_PANEL_ALT, UI_TEXT
    dialog = QDialog(parent, Qt.Dialog | Qt.FramelessWindowHint)
    dialog.setObjectName("reanalysisProgress")
    dialog.setAttribute(Qt.WA_StyledBackground, True)
    dialog.setFixedSize(440, 136)
    dialog.setWindowModality(Qt.WindowModal)
    dialog.setStyleSheet(f"""
        QDialog#reanalysisProgress {{
            background: {UI_PANEL};
            border: 1px solid {UI_BORDER};
            border-radius: 12px;
        }}
        QDialog#reanalysisProgress QLabel {{ background: transparent; border: none; }}
        QDialog#reanalysisProgress QProgressBar {{
            background: {UI_PANEL_ALT}; border: 1px solid {UI_BORDER}; border-radius: 4px;
        }}
        QDialog#reanalysisProgress QProgressBar::chunk {{
            border-radius: 3px;
            background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 {UI_ACCENT}, stop:1 {UI_ACCENT_HOVER});
        }}
    """)
    layout = QVBoxLayout(dialog)
    layout.setContentsMargins(26, 20, 26, 20)
    layout.setSpacing(10)
    head = QHBoxLayout()
    title = QLabel("Reanalysing recording")
    title.setStyleSheet(f"color:{UI_TEXT}; font-size:15px; font-weight:700;")
    pct = QLabel("0%")
    pct.setStyleSheet(f"color:{UI_ACCENT_HOVER}; font-size:13px; font-weight:700;")
    head.addWidget(title)
    head.addStretch()
    head.addWidget(pct)
    layout.addLayout(head)
    bar = QProgressBar()
    bar.setRange(0, 100)
    bar.setTextVisible(False)
    bar.setFixedHeight(8)
    layout.addWidget(bar)
    status = QLabel("")
    status.setStyleSheet(f"color:{UI_MUTED}; font-size:12px;")
    layout.addWidget(status)
    dialog.reject = lambda: None          # no closing it half way

    def set_state(percent: int, text: str):
        bar.setValue(int(percent))
        pct.setText(f"{int(percent)}%")
        status.setText(text)
    return dialog, set_state


def run_reanalysis_steps(parent, steps, on_error: Optional[Callable[[Exception], None]] = None) -> None:
    """Run the Reanalysis `steps` ([(text, fn)], in order, on the Qt main
    thread) behind _reanalysis_loader: each step's text shows, its fn runs
    and the bar moves to its share; "Done" at 100 % and the loader closes.
    A step that raises stops the rest, closes the loader and calls
    on_error(exception). Returns at once; the steps run from the event
    loop."""
    from PyQt5.QtCore import QTimer
    dialog, set_state = _reanalysis_loader(parent)
    n = max(1, len(steps))
    set_state(0, steps[0][0] if steps else "")
    dialog.show()

    def finish():
        dialog.hide()
        dialog.deleteLater()

    def run(i):
        if i >= len(steps):
            set_state(100, "Done")
            QTimer.singleShot(_REANALYSIS_STEP_MS, finish)
            return
        text, fn = steps[i]
        set_state(int(100 * i / n), text)

        def do():
            try:
                fn()
            except Exception as e:
                import traceback
                traceback.print_exc()
                finish()
                if on_error is not None:
                    on_error(e)
                return
            set_state(int(100 * (i + 1) / n), text)
            QTimer.singleShot(_REANALYSIS_STEP_MS // 2, lambda: run(i + 1))
        QTimer.singleShot(_REANALYSIS_STEP_MS, do)
    run(0)


# show_always: the "Analysing recording... N%" popup at once, its percent
# climbing to 100 over at least this long (see open_when_analysed).
_REANALYSED_MIN_SHOW_MS = 1200


def open_when_analysed(parent, session_dir: str, on_ready: Callable[[], None],
                       show_always: bool = False) -> None:
    """Call on_ready() (which opens the recording) once every analysis of the
    recording is saved: at once when it already is, else after the
    "Analysing recording... N%" popup has run them. A failed analysis still
    opens the recording -- each panel then computes what it needs, as before
    this module. Must be called from the Qt main thread.
    show_always (only for a recording Reanalysis has just sent back to "Not
    analyzed", holter_ui._open_recording): its results are all saved, so the
    run ends in milliseconds and the popup -- shown only after
    _POPUP_DELAY_MS -- never appeared, and the doctor could not tell the
    recording had been analysed again. With it the same popup shows at once
    and its percent climbs to 100 over at least _REANALYSED_MIN_SHOW_MS
    before the recording opens. Every other call is unchanged."""
    global _busy
    from PyQt5.QtCore import QThread, QTimer, Qt, pyqtSignal
    from PyQt5.QtWidgets import QDialog, QLabel, QVBoxLayout

    if _busy:
        return
    if not session_dir or not os.path.exists(_ecgh(session_dir)):
        on_ready()
        return
    _busy = True

    try:
        from .file_format import ECGHFileReader
        _rd = ECGHFileReader(_ecgh(session_dir))
        duration = float(_rd.duration_sec)
        _rd.close()
    except Exception:
        duration = 0.0
    progress = _Progress(duration)

    class _Worker(QThread):
        finished_ok = pyqtSignal(bool, str)

        def run(self):
            try:
                if not is_analysed(session_dir):
                    run_analysis(session_dir, progress)
                self.finished_ok.emit(True, '')
            except Exception as e:
                import traceback
                traceback.print_exc()
                self.finished_ok.emit(False, str(e))

    dialog = QDialog(parent, Qt.Dialog | Qt.FramelessWindowHint)
    dialog.setObjectName("analysisProgress")
    dialog.setAttribute(Qt.WA_StyledBackground, True)
    dialog.setFixedSize(420, 110)
    dialog.setWindowModality(Qt.WindowModal)
    from .holter_helpers import UI_BORDER, UI_PANEL, UI_TEXT
    # the colours of the "Recording not analyzed" dialog before it
    dialog.setStyleSheet(f"""
        QDialog#analysisProgress {{
            background: {UI_PANEL};
            border: 1px solid {UI_BORDER};
            border-radius: 12px;
        }}
        QDialog#analysisProgress QLabel {{
            background: transparent; border: none;
            color: {UI_TEXT}; font-size: 16px; font-weight: bold;
        }}
    """)
    layout = QVBoxLayout(dialog)
    layout.setContentsMargins(28, 22, 28, 22)
    label = QLabel("Analysing recording... 0%")
    label.setAlignment(Qt.AlignCenter)
    layout.addWidget(label)
    # no closing it half way: the recording opens when the analysis is done
    dialog.reject = lambda: None

    timer = QTimer(dialog)
    timer.setInterval(200)
    timer.timeout.connect(lambda: label.setText(f"Analysing recording... {progress.percent()}%"))

    worker = _Worker()
    # Whether the run has ended, as a plain Python flag: a run shorter than
    # _POPUP_DELAY_MS (a recording analysed before) has already deleted the
    # worker and the dialog (deleteLater) when show_popup fires, and asking
    # the deleted QThread worker.isRunning() raised "wrapped C/C++ object of
    # type _Worker has been deleted".
    state = {'done': False}

    def show_popup():
        if not state['done']:
            timer.start()
            dialog.show()

    def complete(ok, err):
        global _busy
        if dialog.isVisible():
            label.setText("Analysing recording... 100%")
        dialog.hide()
        dialog.deleteLater()
        _busy = False
        if not ok:
            print(f"[Analysis] {os.path.basename(session_dir)} failed, opening anyway: {err}")
        on_ready()

    def finished(ok, err):
        state['done'] = True
        timer.stop()
        if not show_always:
            complete(ok, err)
            return
        # show_always: the percent climbs from the one on the popup (not
        # progress.percent(), already at 99 when the saved results are read
        # back at once) to 100 over _REANALYSED_MIN_SHOW_MS, then the
        # recording opens
        try:
            start = int(label.text().rsplit(' ', 1)[-1].rstrip('%'))
        except ValueError:
            start = 0
        ticks = max(1, _REANALYSED_MIN_SHOW_MS // 40)
        count = {'i': 0}
        climb = QTimer(dialog)
        climb.setInterval(40)

        def step():
            count['i'] += 1
            label.setText(f"Analysing recording... {int(start + (100 - start) * min(1.0, count['i'] / ticks))}%")
            if count['i'] >= ticks:
                climb.stop()
                complete(ok, err)
        climb.timeout.connect(step)
        climb.start()

    worker.finished_ok.connect(finished)
    worker.finished.connect(worker.deleteLater)
    if parent is not None:
        parent._recording_analysis_worker = worker      # keep it alive while it runs
    if show_always:
        timer.start()
        dialog.show()
    worker.start()
    if not show_always:
        QTimer.singleShot(_POPUP_DELAY_MS, show_popup)
