"""
ecg/holter/holter_full_disclosure.py
=====================================
Full Disclosure ECG viewer - standalone dialog module.

MANUAL MARKING PRIORITY SYSTEM:
==============================
When user manually marks events in full disclosure and then generates a report:
  1. Manual marks (is_manual=True) always appear in the report
  2. Auto-detected marks within 150ms of a manual mark are SUPPRESSED
  3. This prevents duplicate/conflicting marks from confusing the clinician
  4. Manual marks take absolute priority over auto-detection

Implementation:
  - Manual beats are stored in manual_beats.json with is_manual flag
  - Manual segments are stored in manual_segments.json
  - When displaying events or generating reports, use get_events_with_manual_priority()
  - This method filters out overlapping auto marks based on temporal proximity

Classes:
  - FullDisclosureOverlay         : Transparent selection-box overlay drawn over the ECG canvas
  - HolterFullDisclosureDialog    : 12-lead scrollable Full Disclosure ECG viewer dialog
"""

import os
import json
import copy
import math
import numpy as np
from datetime import datetime

from PyQt5.QtWidgets import (
    QWidget, QDialog, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QFrame, QSpinBox, QScrollBar, QSizePolicy, QApplication, QTabBar,
    QScrollArea,
)
from PyQt5.QtCore import Qt, QEvent, QRect, QTimer, QSize, QPointF
from PyQt5.QtGui import QPainter, QPen, QColor, QPixmap, QIcon

try:
    from .theme import (COL_BLACK, COL_DARK, COL_GREEN, COL_GREEN_DRK, COL_WHITE, COL_GRID_MAJOR, COL_GRID_MINOR,
                        TOOL_RULER, TOOL_CALIPER, TOOL_MAGNIFY, TOOL_SELECT)
    from .holter_ui import ECGStripCanvas, MagnifierOverlay
    from .panels.holter_widgets import (apply_artifact_wiggle_from_recording, apply_lead_artifact_marks,
                                        LeadArtifactMarks, StableBeatTimes, display_filter_block,
                                        AUTO_ARTIFACT_COLOR)
    from .auto_segment_edits import (LABEL_GROUPS, LABEL_COLORS, apply_auto_segments_with_edits,
                                     apply_edits_to_segments, edited_segments_for, load_edits,
                                     save_edits, set_label)
except ImportError:
    from ecg.holter.theme import (COL_BLACK, COL_DARK, COL_GREEN, COL_GREEN_DRK, COL_WHITE, COL_GRID_MAJOR, COL_GRID_MINOR,
                                   TOOL_RULER, TOOL_CALIPER, TOOL_MAGNIFY, TOOL_SELECT)
    from ecg.holter.holter_ui import ECGStripCanvas, MagnifierOverlay
    from ecg.holter.panels.holter_widgets import (apply_artifact_wiggle_from_recording, apply_lead_artifact_marks,
                                                  LeadArtifactMarks, StableBeatTimes, display_filter_block,
                                                  AUTO_ARTIFACT_COLOR)
    from ecg.holter.auto_segment_edits import (LABEL_GROUPS, LABEL_COLORS, apply_auto_segments_with_edits,
                                               apply_edits_to_segments, edited_segments_for, load_edits,
                                               save_edits, set_label)

# The artifact colour: grey, the auto Artifact segment's (#A0A0A0,
# auto_segment_arrthymia_detection), for the manual Artifact (X) marking
# (MANUAL_LABEL_COLORS) and the automatic per-lead electrode artifact /
# mains wiggle colouring and its "A" on lead I (2026-12-18, E86, the user:
# "artifact vale color ko grey hi kr do same as auto segment marking ka
# grey color"); was orange #F4A460. holter_widgets.AUTO_ARTIFACT_COLOR
# (read when the strips are painted) is set here and not in holter_widgets:
# that file is part of the Full Disclosure beats cache's code fingerprint,
# and any change there marks every recording "Not analyzed". Only Full
# Disclosure puts artifact marks on the strips (apply_lead_artifact_marks,
# apply_artifact_wiggle_from_recording), so this covers every place they
# are drawn.
ARTIFACT_COLOR = "#A0A0A0"
try:
    from .panels import holter_widgets as _holter_widgets
except ImportError:
    from ecg.holter.panels import holter_widgets as _holter_widgets
_holter_widgets.AUTO_ARTIFACT_COLOR = ARTIFACT_COLOR
AUTO_ARTIFACT_COLOR = ARTIFACT_COLOR

# A junctional premature beat's letter on lead I is "JP" (2026-12-28, the
# user: "junctional premature ka letter JP kar do"); it was "JE", the same
# letter as a junctional escape beat. Same orange as JE. The strip draws
# only the codes holter_widgets.ECTOPIC_MARK_COLORS has, so JP is added to
# it here, not in holter_widgets, for the same reason as
# AUTO_ARTIFACT_COLOR above (Full Disclosure beats cache fingerprint).
for _ectopic_colors in _holter_widgets.ECTOPIC_MARK_COLORS.values():
    _ectopic_colors['JP'] = _ectopic_colors['JE']


def ectopic_mark_code(beat):
    """The letter Full Disclosure writes over `beat` (an ectopic beats
    detector beat, the doctor's labels applied) on lead I, or None for a
    beat it leaves unmarked (N and the rest): 'VE' / 'AE' / 'JE' for an
    escape beat (escape_detection), 'JP' for a junctional premature one the
    doctor has not relabelled (lorenz_beats.is_junctional_premature, which
    every JP count reads),
    else 'V' / 'S' for a PVC / PAC. (OVERVIEW's Lead I and rhythm strip
    wrote the same letters from 2026-12-29, E99 (7), until the user had
    them taken out of OVERVIEW on 2026-12-30.)"""
    escape_type = str(beat.get('escape_type') or '').lower()
    if escape_type in ('ventricular', 'atrial', 'junctional'):
        return {'ventricular': 'VE', 'atrial': 'AE', 'junctional': 'JE'}[escape_type]
    from .lorenz_beats import is_junctional_premature
    if is_junctional_premature(beat):
        return 'JP'
    code = beat.get('label')
    return code if code in ('V', 'S') else None

try:
    from utils.settings_manager import SettingsManager
except ImportError:
    try:
        from ecg.utils.settings_manager import SettingsManager
    except ImportError:
        SettingsManager = None

from PyQt5.QtCore import pyqtSignal, QObject
import threading


class _AutoDetectProgressDialog(QDialog):
    """The popup shown while "Auto Arrhythmia Detection" runs its first
    (uncached) detection of a recording, in the app's dark style (as the ST
    trend's progress popup): a busy bar and the seconds gone. It has no
    Cancel -- the background detection cannot be stopped -- and Esc does not
    close it; finish() closes it once the result has arrived
    (_on_auto_segments_ready). Window-modal on Full Disclosure, so the
    button and the strips cannot be used meanwhile."""

    def __init__(self, parent):
        super().__init__(parent, Qt.Dialog | Qt.FramelessWindowHint)
        try:
            from .holter_helpers import UI_ACCENT, UI_BG, UI_BORDER, UI_MUTED, UI_PANEL, UI_TEXT
        except ImportError:
            from ecg.holter.holter_helpers import UI_ACCENT, UI_BG, UI_BORDER, UI_MUTED, UI_PANEL, UI_TEXT
        import time as _time
        from PyQt5.QtWidgets import QProgressBar
        self._finished = False
        self.setObjectName("autoDetectProgress")
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.setWindowModality(Qt.WindowModal)
        self.setFixedSize(460, 140)
        self.setStyleSheet(
            f"QDialog#autoDetectProgress{{background:{UI_PANEL};border:1px solid {UI_ACCENT};border-radius:12px;}}"
            f"QDialog#autoDetectProgress QLabel{{background:transparent;border:none;}}"
            f"QDialog#autoDetectProgress QProgressBar{{background:{UI_BG};border:1px solid {UI_BORDER};"
            f"border-radius:5px;}}"
            f"QDialog#autoDetectProgress QProgressBar::chunk{{background:{UI_ACCENT};border-radius:5px;}}")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(28, 22, 28, 20)
        lay.setSpacing(10)
        head = QHBoxLayout()
        dot = QLabel("●")
        dot.setStyleSheet(f"color:{UI_ACCENT};font-size:13px;")
        head.addWidget(dot)
        title = QLabel("Detecting...")
        title.setStyleSheet(f"color:{UI_TEXT};font-size:14px;font-weight:bold;letter-spacing:1px;")
        head.addWidget(title)
        head.addStretch()
        self._elapsed = QLabel("0 s")
        self._elapsed.setStyleSheet(f"color:{UI_ACCENT};font-size:12px;font-weight:bold;")
        head.addWidget(self._elapsed)
        lay.addLayout(head)
        what = QLabel("Auto Arrhythmia Detection is analysing this recording. "
                      "This window closes by itself when it is done.")
        what.setWordWrap(True)
        what.setStyleSheet(f"color:{UI_MUTED};font-size:12px;")
        lay.addWidget(what)
        bar = QProgressBar()
        bar.setRange(0, 0)                      # busy: the detector reports no progress
        bar.setTextVisible(False)
        bar.setFixedHeight(10)
        lay.addWidget(bar)
        t0 = _time.monotonic()
        self._timer = QTimer(self)
        self._timer.timeout.connect(lambda: self._elapsed.setText(f"{int(_time.monotonic() - t0)} s"))
        self._timer.start(500)

    def finish(self):
        self._finished = True
        self._timer.stop()
        self.close()

    def reject(self):                           # Esc
        if self._finished:
            super().reject()

    def closeEvent(self, event):
        if self._finished:
            super().closeEvent(event)
        else:
            event.ignore()


class _DisplayFilterCache:
    """The strips' display-filtered signal, kept per fixed 30 s block of the
    recording so a scroll frame only slices it (2026-12-10, scroll
    smoothness).

    Why: every scroll frame read its window and ran the 12 strips' filter
    chain on it (ECGStripCanvas.set_data; 42 ms a 10 s frame, 375 ms a
    2 Min frame on the dev PC, 2026-12-10_10-54-52) although nearly all of
    those samples were on screen in the frame before. Here a block (BLOCK_SEC,
    aligned at multiples of it, read with PAD_SEC of real samples on each
    side exactly as set_data pads a strip) goes through
    holter_widgets.display_filter_block once; a window is the slice of one
    or two blocks, which costs under a millisecond. The strip's own level is
    put back by set_data (prefiltered=...), so the picture is the strip
    filtered on its own to within a tenth of a pixel (see
    display_filter_block). Display only: detection reads the recording.

    The blocks on both sides of the window are filtered ahead on a worker
    thread with its own reader (ECGHFileReader; same file, read only), so
    the user does not feel a block start while dragging. A block the frame
    needs right now and does not have yet is filtered on the spot.

    A block is keyed by the baseline wander mask (the PVC / VT spans the
    strips bridge across, _baseline_mask_spans): when the ectopic detector
    finishes or the doctor relabels a beat, the mask changes and the blocks
    are filtered again, as the strips were. Safety net: the raw samples of
    the slice are compared with the frame's own read of the window; any
    difference (a reader whose seconds do not map to samples as
    int(sec * fs)) hands the frame back to set_data's own filtering.
    """
    BLOCK_SEC = 30.0
    PAD_SEC = 2.0          # ECGStripCanvas._padded_raw: real samples around the strip
    MAX_BLOCKS = 16        # ~1.4 MB each (12 leads x 30 s: raw int16 + 2 float32)

    def __init__(self, reader):
        self._reader = reader
        self._fs = float(getattr(reader, 'fs', 500) or 500)
        self._dur = float(getattr(reader, 'duration_sec', 0.0) or 0.0)
        self._path = getattr(reader, 'path', None)
        self._lock = threading.Lock()
        self._blocks = {}          # (block index, mask key) -> [raw int16, display f32, wiggle f32, last use]
        self._use = 0
        self._worker = None
        self._wanted = []          # (block index, mask key, baseline_on, mask spans) to filter ahead
        self._failed = False       # one raw mismatch: stay off for this reader

    # -- geometry --------------------------------------------------------
    def _block_bounds(self, k):
        b0 = k * self.BLOCK_SEC
        b1 = min(self._dur, (k + 1) * self.BLOCK_SEC)
        return b0, b1

    def _filter_block(self, k, baseline_on, mask_spans, reader):
        """(raw int16, display f32, wiggle f32) for block k, every lead."""
        fs = self._fs
        b0, b1 = self._block_bounds(k)
        if b1 <= b0:
            return None
        r0 = max(0.0, b0 - self.PAD_SEC)
        r1 = min(self._dur, b1 + self.PAD_SEC)
        ctx = reader.read_range(r0, r1)
        lead_in = int(b0 * fs) - int(r0 * fs)
        nb = int(b1 * fs) - int(b0 * fs)
        if ctx is None or ctx.shape[1] < lead_in + nb or nb <= 1:
            return None
        raw = np.ascontiguousarray(ctx[:, lead_in:lead_in + nb])
        # Mirror where the recording itself starts / ends (as _padded_raw).
        want = int(min(nb - 1, self.PAD_SEC * fs))
        extra_l = max(0, want - lead_in)
        extra_r = max(0, want - (ctx.shape[1] - lead_in - nb))
        pad_start_sec = b0 - (lead_in + extra_l) / fs
        disp = np.empty(raw.shape, dtype=np.float32)
        wig = np.empty(raw.shape, dtype=np.float32)
        for i in range(ctx.shape[0]):
            padded = np.asarray(ctx[i], dtype=float)
            if extra_l or extra_r:
                padded = np.pad(padded, (extra_l, extra_r), mode="reflect")
            d, w = display_filter_block(padded, fs, pad_start_sec, baseline_on=baseline_on,
                                        mask_spans_sec=mask_spans)
            s = lead_in + extra_l
            disp[i] = d[s:s + nb]
            wig[i] = w[s:s + nb]
        return np.asarray(np.rint(raw), dtype=np.int16), disp, wig

    # -- lookup ----------------------------------------------------------
    def _get(self, k, mask_key, baseline_on, mask_spans):
        key = (k, mask_key)
        with self._lock:
            ent = self._blocks.get(key)
            if ent is not None:
                self._use += 1
                ent[3] = self._use
                return ent
        got = self._filter_block(k, baseline_on, mask_spans, self._reader)
        if got is None:
            return None
        self._store(key, got)
        return self._blocks.get(key)

    def _store(self, key, got):
        with self._lock:
            self._use += 1
            self._blocks[key] = [got[0], got[1], got[2], self._use]
            while len(self._blocks) > self.MAX_BLOCKS:
                oldest = min(self._blocks, key=lambda kk: self._blocks[kk][3])
                del self._blocks[oldest]

    def window(self, start_sec, raw_window, baseline_on, mask_spans):
        """(display, wiggle), each (leads, n) float32 and WITHOUT the strips'
        level, for the n samples the frame read from start_sec
        (raw_window, as read_range returned them) -- or None when this cache
        cannot vouch for them (the frame then filters as before)."""
        if self._failed or raw_window is None or raw_window.ndim != 2 or raw_window.shape[1] < 2:
            return None
        fs = self._fs
        n = raw_window.shape[1]
        s0 = int(start_sec * fs)
        mask_spans = list(mask_spans or [])
        mask_key = (bool(baseline_on), hash(tuple(mask_spans)))
        k0 = int(start_sec // self.BLOCK_SEC)
        k1 = int(max(start_sec, start_sec + (n - 1) / fs) // self.BLOCK_SEC)
        disp, wig, rawp = [], [], []
        for k in range(k0, k1 + 1):
            ent = self._get(k, mask_key, baseline_on, mask_spans)
            if ent is None:
                return None
            rawp.append(ent[0]); disp.append(ent[1]); wig.append(ent[2])
        off = s0 - int(k0 * self.BLOCK_SEC * fs)
        raw_all = rawp[0] if len(rawp) == 1 else np.concatenate(rawp, axis=1)
        if off < 0 or off + n > raw_all.shape[1]:
            return None
        if not np.array_equal(raw_all[:raw_window.shape[0], off:off + n].astype(np.float32), raw_window):
            self._failed = True
            print("[Full Disclosure] display cache: block samples differ from the window read; cache off")
            return None
        d_all = disp[0] if len(disp) == 1 else np.concatenate(disp, axis=1)
        w_all = wig[0] if len(wig) == 1 else np.concatenate(wig, axis=1)
        self._prefetch((k0 - 1, k1 + 1), mask_key, baseline_on, mask_spans)
        return d_all[:, off:off + n], w_all[:, off:off + n]

    # -- filtering ahead -------------------------------------------------
    def _prefetch(self, ks, mask_key, baseline_on, mask_spans):
        if not self._path:
            return
        with self._lock:
            have = set(self._blocks)
            self._wanted = [(k, mask_key, baseline_on, mask_spans) for k in ks
                            if k >= 0 and k * self.BLOCK_SEC < self._dur and (k, mask_key) not in have]
            if not self._wanted or (self._worker is not None and self._worker.is_alive()):
                return
            self._worker = threading.Thread(target=self._prefetch_run, name="fd-display-filter", daemon=True)
            self._worker.start()

    def _prefetch_run(self):
        try:
            from .file_format import ECGHFileReader
        except ImportError:
            from ecg.holter.file_format import ECGHFileReader
        reader = None
        try:
            reader = ECGHFileReader(self._path)
            while True:
                with self._lock:
                    if not self._wanted:
                        return
                    k, mask_key, baseline_on, mask_spans = self._wanted.pop(0)
                    if (k, mask_key) in self._blocks:
                        continue
                got = self._filter_block(k, baseline_on, mask_spans, reader)
                if got is not None:
                    self._store((k, mask_key), got)
        except Exception as e:
            print(f"[Full Disclosure] display cache prefetch: {e}")
        finally:
            try:
                if reader is not None:
                    reader.close()
            except Exception:
                pass


class _PqrstRecordingBeats:
    """Every beat's PR / QRS / QT of the whole recording, as the analysis
    measured them (pqrst_measure.recording_frames: pqrst_cache.json, or the
    copy in memory), for the Full Disclosure header WHILE the scrollbar is
    dragged (2026-12-11, the user: the header must keep changing with the
    scroll, as it did before the scroll fix).

    A drag frame's header is then summarize() over the beats in the window
    -- under a millisecond, any window size -- instead of the window's own
    measurement (pqrst_measure.measure_beats; 0.2 s for 10 s in the worker
    process, 1.5-3 s for 2 Min). The status (noise / non-ECG / test signal)
    is that of the recording's 10 s frames, weighted by how much of the
    window each covers. Checked against the window's own measurement on
    2026-12-10_10-54-52, 2026-11-12_13-54-02 (VT simulator) and
    2026-11-28_15-04-51 (Atrial Flutter), 30 random 10 s, 12 x 30 s and
    10 x 2 Min windows each: the same header in 29-30 of 30 10 s windows
    (the rest within 4 ms, or one frame on a noise / non-ECG edge), 11-12 of
    12 at 30 s, 10 of 10 at 2 Min. The beats are measured on 60 s chunks,
    the window's own measurement on the window +/- 2 s, hence the odd ms.

    The window's own measurement still follows (worker process) and
    replaces it, and the release of the scrollbar always shows that one.
    Used only when the saved frames belong to this recording, this code and
    this configuration (pqrst_measure._frames_cache_key) -- a recording
    analysed with older code has none until it is analysed again; the
    header then waits for the worker, as before. Loaded on a thread; never
    measures anything itself. Display only."""
    RETRY_SEC = 30.0       # cache not there (or stale) yet: look again after this

    def __init__(self, path):
        self.path = path
        self._lock = threading.Lock()
        self._loading = False
        self._last_try = 0.0
        self._t = None          # beat times, sorted
        self._vals = None       # (n, 4): rr, pr, qrs, qt (nan = not measured)
        self._f_start = None    # the 10 s frames: start, end, status
        self._f_end = None
        self._f_status = None
        self._load_async()

    def _load_async(self):
        import time as _time
        with self._lock:
            if self._loading or self._t is not None:
                return
            if _time.time() - self._last_try < self.RETRY_SEC and self._last_try:
                return
            self._loading = True
            self._last_try = _time.time()
        threading.Thread(target=self._load, name="fd-pqrst-beats", daemon=True).start()

    def _load(self):
        try:
            try:
                from . import pqrst_measure as pm
            except ImportError:
                from ecg.holter import pqrst_measure as pm
            key = pm._frames_cache_key(self.path)
            if not key[3]:
                return              # no code fingerprint: pqrst_measure does not trust its disk cache either
            frames = pm._frames_memory.get(json.dumps(key))
            if frames is None:
                cache_path = os.path.join(os.path.dirname(os.path.abspath(self.path)), pm._CACHE_FILENAME)
                with open(cache_path, 'r', encoding='utf-8') as f:
                    saved = json.load(f)
                if not isinstance(saved, dict) or saved.get('key') != key or not isinstance(saved.get('frames'), list):
                    return
                frames = saved['frames']
            rows = []
            for fr in frames:
                for b in fr.get('beats') or []:
                    rows.append([float(b[0])] + [np.nan if v is None else float(v) for v in b[1:5]])
            arr = np.array(rows, dtype=float).reshape(-1, 5)
            arr = arr[np.argsort(arr[:, 0], kind='stable')]
            fs_ = np.array([float(fr['start']) for fr in frames], dtype=float)
            fe_ = np.array([float(fr['end']) for fr in frames], dtype=float)
            st_ = [str(fr.get('status') or 'ok') for fr in frames]
            order = np.argsort(fs_, kind='stable')
            with self._lock:
                self._vals = arr[:, 1:]
                self._f_start, self._f_end = fs_[order], fe_[order]
                self._f_status = [st_[i] for i in order]
                self._t = arr[:, 0]
        except (OSError, ValueError):
            pass                    # not analysed yet / unreadable: tried again later
        except Exception as e:
            print(f"[Full Disclosure] PR/QRS/QT recording beats: {e}")
        finally:
            with self._lock:
                self._loading = False

    def window(self, start_sec, end_sec):
        """(beats, status) for [start_sec, end_sec) in the shape
        measure_beats / frame_status give them, or None while not loaded."""
        with self._lock:
            t, vals = self._t, self._vals
            f_start, f_end, f_status = self._f_start, self._f_end, self._f_status
        if t is None:
            self._load_async()
            return None
        lo, hi = np.searchsorted(t, [start_sec, end_sec], side='left')
        nan = lambda v: None if v != v else float(v)
        beats = [{'t': float(t[i]), 'rr_ms': nan(vals[i, 0]), 'pr_ms': nan(vals[i, 1]),
                  'qrs_ms': nan(vals[i, 2]), 'qt_ms': nan(vals[i, 3]),
                  'p_present': vals[i, 1] == vals[i, 1]}
                 for i in range(int(lo), int(hi))]
        weight = {}
        k0 = max(0, int(np.searchsorted(f_end, start_sec, side='right')))
        for k in range(k0, len(f_start)):
            if f_start[k] >= end_sec:
                break
            w = min(end_sec, f_end[k]) - max(start_sec, f_start[k])
            if w > 0:
                weight[f_status[k]] = weight.get(f_status[k], 0.0) + w
        status = max(weight, key=weight.get) if weight else 'ok'
        return beats, status


class _PqrstFrameBridge(QObject):
    """Carries a PR / QRS / QT frame measurement from its worker thread to the
    dialog (queued signal, so the slot runs on the GUI thread)."""
    done = pyqtSignal(object)


# TODO: Expanded view / Overlay double click handler - Disabled for now
# def _on_overlay_double_clicked(self, start_sec, duration):
#     """Open expanded view for the selected time range."""
#     # TODO: Expanded view disabled for now
#     # dialog = ExpandedViewDialog(self._engine, self._current_start + start_sec, duration, self)
#     # dialog.exec_()
#     pass

# ============================================================================
# SELECTION BOX OVERLAY - COMMENTED OUT (Not needed for now)
# ============================================================================
# class FullDisclosureOverlay(QWidget):
#     """Transparent overlay to draw a fixed-width square selection box over the channels."""
#     
#     double_clicked = pyqtSignal(float, float)  # Emits start_sec, duration_sec
# 
#     def __init__(self, parent=None):
#         super().__init__(parent)
#         self._mouse_enabled = True
#         self.setAttribute(Qt.WA_TransparentForMouseEvents, False)
#         self._selection_center_x = 0.0
#         self._selection_center_y = 0.0
#         self._strip_length_sec = 3.0
#         self._pixels_per_sec = 25.0
#         self._is_dragging = False
#         self.on_selection_made = None
#         
#     def set_mouse_enabled(self, enabled):
#         self._mouse_enabled = enabled
#         self.setAttribute(Qt.WA_TransparentForMouseEvents, not enabled)
#         self.update()
# 
#     def set_pixels_per_sec(self, pps):
#         self._pixels_per_sec = max(1.0, pps)
#         if self._selection_center_x == 0.0:
#             width = self._strip_length_sec * self._pixels_per_sec
#             self._selection_center_x = 48.0 + width / 2.0
#             self._selection_center_y = width / 2.0
#         self.update()
# 
#     def set_strip_length(self, length_sec):
#         self._strip_length_sec = length_sec
#         self.update()
# 
#     def mousePressEvent(self, event):
#         if event.button() == Qt.LeftButton:
#             self._is_dragging = True
#             self._selection_center_x = event.pos().x()
#             self._selection_center_y = event.pos().y()
#             self.update()
#             self._emit_selection()
# 
#     def mouseMoveEvent(self, event):
#         if self._is_dragging:
#             self._selection_center_x = event.pos().x()
#             self._selection_center_y = event.pos().y()
#             self.update()
# 
#     def mouseReleaseEvent(self, event):
#         if event.button() == Qt.LeftButton:
#             self._is_dragging = False
#             self._emit_selection()
#             
#     def mouseDoubleClickEvent(self, event):
#         if event.button() == Qt.LeftButton:
#             width = self._strip_length_sec * self._pixels_per_sec
#             start = self._selection_center_x - width / 2.0
#             start = max(48, min(start, self.width() - width))
#             start_sec = max(0.0, (start - 48) / self._pixels_per_sec)
#             self.double_clicked.emit(start_sec, self._strip_length_sec)
# 
#     def _emit_selection(self):
#         if self.on_selection_made and self._selection_center_x is not None:
#             width = self._strip_length_sec * self._pixels_per_sec
#             start = self._selection_center_x - width / 2.0
#             start = max(48, min(start, self.width() - width))
#             start_sec = max(0.0, (start - 48) / self._pixels_per_sec)
#             self.on_selection_made(start_sec, self._strip_length_sec)
# 
#     def paintEvent(self, event):
#         painter = QPainter(self)
#         painter.setRenderHint(QPainter.Antialiasing)
#         width = self._strip_length_sec * self._pixels_per_sec
#         height = 186.0
#         start_x = self._selection_center_x - width / 2.0
#         start_y = self._selection_center_y - height / 2.0
#         start_x = max(48, min(start_x, self.width() - width))
#         start_y = max(0, min(start_y, self.height() - height))
#         rect = QRect(int(start_x), int(start_y), int(width), int(height))
#         painter.setBrush(QColor(0, 120, 215, 80))
#         painter.setPen(QPen(QColor(0, 120, 215, 180), 2))
#         painter.drawRect(rect)
# ============================================================================


def _clock_icon(color, size=16):
    """Clock icon for the Go to Time button: a ring with hands at ten past
    ten, drawn (not an emoji) so it looks the same on every PC and stays sharp
    on a high-DPI screen."""
    scale = 2
    pm = QPixmap(size * scale, size * scale)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing)
    p.scale(scale, scale)
    c = size / 2.0
    pen = QPen(QColor(color), 1.6)
    pen.setCapStyle(Qt.RoundCap)
    p.setPen(pen)
    p.drawEllipse(QPointF(c, c), c - 1.2, c - 1.2)
    pen.setWidthF(1.8)
    p.setPen(pen)
    p.drawLine(QPointF(c, c), QPointF(c, c - size * 0.30))       # minute hand
    p.drawLine(QPointF(c, c), QPointF(c + size * 0.22, c + 0.5))  # hour hand
    p.setPen(Qt.NoPen)
    p.setBrush(QColor(color))
    p.drawEllipse(QPointF(c, c), 1.3, 1.3)
    p.end()
    pm.setDevicePixelRatio(scale)
    return QIcon(pm)


class VerticalLineOverlay(QWidget):
    """Transparent overlay to draw vertical lines on user click/drag across all leads."""
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAttribute(Qt.WA_TransparentForMouseEvents, True)  # Let clicks pass through
        self._line_positions = []  # List of X positions for multiple vertical lines
        self.setStyleSheet("background: transparent;")
        
    def set_line_position(self, x: int):
        """Set a single X position for the vertical line (backward compatibility)."""
        self._line_positions = [x] if x is not None else []
        self.update()
    
    def set_line_positions(self, positions: list):
        """Set multiple X positions for vertical lines (for drag selection)."""
        self._line_positions = positions if positions else []
        self.update()
        
    def clear_line(self):
        """Clear all vertical lines."""
        self._line_positions = []
        self.update()
        
    def paintEvent(self, event):
        """Draw vertical yellow lines at all set positions."""
        if not self._line_positions:
            return
            
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        
        # Draw continuous vertical yellow lines starting from y=30 (below label text)
        # This prevents the line from overlapping with the label and time text
        painter.setPen(QPen(QColor("#FFFF00"), 2))
        
        for line_x in self._line_positions:
            if line_x is not None:
                painter.drawLine(line_x, 30, line_x, self.height())

        painter.end()


class PageGridBackground(QWidget):
    """
    Draws the ECG graph-paper grid once across the whole canvas area, sitting
    behind every per-lead canvas. Same minor/major spacing and colors as
    ECGStripCanvas's own grid (see panels/holter_widgets.py), just drawn on
    one widget spanning all 12 leads instead of restarting inside each lead's
    own small container -- so it reads as one continuous sheet of paper
    instead of 12 separate patches with the grid resetting at each row.
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        # TODO: Testing mode toggle: 'dark' (default) or 'graph' (medical ECG paper)
        self._mode = 'dark'

    def set_mode(self, mode: str):
        self._mode = mode
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        w, h = self.width(), self.height()

        if self._mode == 'graph':
            # Medical Standard ECG Graph Paper Mode — 3-level grid matching Image 1:
            #   Level 1 (tiny)  : 8px  = 1mm  → very faint pink lines
            #   Level 2 (small) : 40px = 5mm  → 5 tiny boxes per small box
            #   Level 3 (large) : 200px= 25mm → 5 small boxes per large block
            painter.fillRect(self.rect(), QColor("#FFE8EA"))

            # Level 1: Faint pink tiny grid (8px)
            pen_tiny = QPen(QColor("#FFCDD2"))
            pen_tiny.setWidth(1)

            # Level 2: Slightly more visible small box grid (40px)
            pen_small = QPen(QColor("#F4A0AC"))
            pen_small.setWidth(1)

            dpi_x = max(72.0, float(self.physicalDpiX() or self.logicalDpiX()))
            dpi_y = max(72.0, float(self.physicalDpiY() or self.logicalDpiY()))
            px_per_mm_x = dpi_x / 25.4
            px_per_mm_y = dpi_y / 25.4

            # Level 3: Clearly visible large box boundary (200px)

            step_tiny  = 8    # 1mm → 8px  (tiny box)
            step_small = 40   # 5mm → 40px (5 tiny = 1 small)
            step_large = 200  # 25mm→ 200px (5 small = 1 large)

            # Draw Level 1: tiny grid lines (skip small and large boundaries)
            painter.setPen(pen_tiny)
            for mm in range(0, int(w / px_per_mm_x) + 1):
                gx = round(mm * px_per_mm_x)
                if mm % 5 != 0:
                    painter.drawLine(gx, 0, gx, h)
            for mm in range(0, int(h / px_per_mm_y) + 1):
                gy = round(mm * px_per_mm_y)
                if mm % 5 != 0:
                    painter.drawLine(0, gy, w, gy)

            # Draw Level 2: small box lines (skip large boundaries)
            painter.setPen(pen_small)
            for mm in range(0, int(w / px_per_mm_x) + 1, 5):
                gx = round(mm * px_per_mm_x)
                painter.drawLine(gx, 0, gx, h)
            for mm in range(0, int(h / px_per_mm_y) + 1, 5):
                gy = round(mm * px_per_mm_y)
                painter.drawLine(0, gy, w, gy)

            # Draw Level 3: large block boundaries (always visible)
        else:
            # Default Dark Mode: plain background, no grid lines.
            painter.fillRect(self.rect(), QColor(COL_BLACK))

        painter.end()


class HorizontalOnlyScrollArea(QScrollArea):
    """
    QScrollArea that never scrolls itself vertically from the mouse wheel --
    only a manual left-click-drag on its scrollbar moves between leads.
    Wheel input is always redirected to the dialog's horizontal time
    scrollbar instead, same as ECGStripCanvas.wheelEvent does, so scrolling
    anywhere over the lead list (canvas, label, or the gap between rows)
    scrubs time rather than paging through leads.
    """

    def wheelEvent(self, event):
        delta = event.angleDelta().y()
        if delta != 0:
            parent = self.parentWidget()
            while parent is not None:
                if hasattr(parent, '_consume_wheel_notches'):
                    # Normalize by Qt's standard 120-per-notch convention
                    # instead of treating every wheelEvent() call as exactly
                    # one notch -- see ECGStripCanvas.wheelEvent for why.
                    # Debounced there too, so a trackpad flick that fires
                    # this twice in quick succession still moves one notch.
                    parent._consume_wheel_notches(delta / 120.0)
                    break
                parent = parent.parentWidget()
        event.accept()


class LeadOverviewStrip(QWidget):
    """The strip above the time scrollbar: lead II over a stretch
    OVERVIEW_FACTOR times the strips' window, with a box over the part the
    strips show (as the reference Holter's own overview strip). The stretch
    stays put while the box moves inside it, and moves only when the time
    scrollbar / wheel takes the box past its edge (set_view); it is read
    again only then (debounced). Clicking moves the box there and dragging
    it scrubs, both inside the stretch; the wheel scrolls --
    each through the dialog's own time-scrollbar path (on_press / on_seek /
    on_release / on_wheel), so the strips, labels and overlays update exactly
    as they do from the scrollbar. Reads the recording only; draws nothing
    over the strips and changes no state of its own outside it."""

    OVERVIEW_FACTOR = 4.0       # the stretch shown: 4 x the window -> the box is a quarter
    STRIP_HEIGHT = 72           # px, as the reference software's strip
    _MARGIN_X = 8
    _RELOAD_MS = 120

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedHeight(self.STRIP_HEIGHT)
        self.setMouseTracking(False)
        self.setCursor(Qt.PointingHandCursor)
        self._reader = None
        self._lead = None
        self._lead_name = 'II'
        self._t0 = None             # recording start (epoch s), for the clock time
        self._total = 0.0
        self._view = (0.0, 10.0)    # (start, window) of the strips
        self._span = None           # (start, end) of the stretch drawn
        self._env = None            # (lo, hi) per pixel column, already in px
        self._env_key = None
        self._mode = 'dark'
        self._drag = None           # grab offset (s) inside the box while dragging
        self.on_press = None
        self.on_seek = None
        self.on_release = None
        self.on_wheel = None
        self._reload_timer = QTimer(self)
        self._reload_timer.setSingleShot(True)
        self._reload_timer.timeout.connect(self._reload)

    def set_source(self, reader, start_time=None):
        self._reader = reader
        names = list(getattr(reader, 'lead_names', []) or [])
        self._lead = names.index('II') if 'II' in names else (0 if names else None)
        self._lead_name = names[self._lead] if self._lead is not None else ''
        self._t0 = start_time
        self._env = self._env_key = self._span = None
        self.update()

    def set_theme(self, mode: str):
        self._mode = mode
        self.update()

    def set_view(self, start_sec: float, window_sec: float, total_sec: float):
        """The strips' window moved / changed (from _update_canvases). As a
        clinical Holter's overview strip: the stretch stays where it is and
        only the box moves inside it; the stretch moves only when the box
        would leave it (the time scrollbar, its arrows or the wheel took the
        window past an edge) -- then just far enough that the box sits at
        that edge, so it follows the scroll -- and never on its own (a drag
        released at the end of the strip leaves it in place). A new window
        length (the time tabs) or the first view centres a stretch of the
        new length on the box."""
        self._view = (float(start_sec), max(0.1, float(window_sec)))
        self._total = max(0.0, float(total_sec))
        span_len = min(self._total, self._view[1] * self.OVERVIEW_FACTOR)
        v0, v1 = self._view[0], self._view[0] + self._view[1]
        new = None
        if self._span is None or abs((self._span[1] - self._span[0]) - span_len) > 1e-6:
            new = v0 + self._view[1] / 2.0 - span_len / 2.0
        elif v0 < self._span[0] - 1e-6:
            new = v0                                  # box at the left edge
        elif v1 > self._span[1] + 1e-6:
            new = v1 - span_len                       # box at the right edge
        if new is not None:
            new = max(0.0, min(new, self._total - span_len))
            self._span = (new, new + span_len)
            self._reload_timer.start(self._RELOAD_MS)
        elif self._env_key is not None and self._env_key[-1] != self._source_settings():
            self._reload_timer.start(self._RELOAD_MS)   # the strips' filter settings changed
        self.update()

    def _plot_rect(self):
        return QRect(self._MARGIN_X, 2, max(10, self.width() - 2 * self._MARGIN_X), self.height() - 4)

    def set_filter_source(self, get_canvas):
        """`get_canvas()`: the Full Disclosure strip of the same lead. Its
        display filter is run on the stretch shown here, with that strip's
        own settings (see _filtered), so both show the same wave."""
        self._filter_source = get_canvas

    def _source_settings(self):
        """The lead's Full Disclosure strip settings that shape its wave:
        sampling rate, baseline wander removal on / off and the spans it is
        bridged across, inverted."""
        src = None
        try:
            src = self._filter_source() if getattr(self, '_filter_source', None) else None
        except Exception:
            src = None
        if src is None:
            return None
        spans = tuple((round(float(a), 3), round(float(b), 3))
                      for a, b in (getattr(src, '_baseline_mask_spans_sec', None) or []))
        return (float(getattr(src, '_fs', 500.0) or 500.0), bool(getattr(src, '_baseline_filter_on', False)),
                spans, bool(getattr(src, '_inverted', False)))

    def _filtered(self, x, before, after, start_sec, settings):
        """`x` through the Full Disclosure strip's own display filter --
        ECGStripCanvas.set_data on a hidden canvas with the strip's settings:
        mains (adaptive 50 Hz + 3rd harmonic + notches), the two-stage median
        baseline wander removal (with its spans), 0.5 Hz high-pass, 3-point
        median, 25 Hz Gaussian -- with the real samples around the stretch as
        its padding, as the strip pads with the samples around its page. The
        same function, so a change to the strip's filter shows here too."""
        if settings is None:
            return x
        fs, bw_on, spans, _inv = settings
        if getattr(self, '_filter_canvas', None) is None:
            self._filter_canvas = ECGStripCanvas(None, height=10, show_vertical_lines=False,
                                                 show_annotations=False, show_rr_numbers=False,
                                                 draw_background=False)
        c = self._filter_canvas
        c._fs = fs
        c._baseline_filter_on = bw_on
        c._baseline_mask_spans_sec = list(spans)
        c.set_data(np.arange(x.size), np.asarray(x, dtype=np.float32), start_sec=start_sec,
                   context_before=before, context_after=after)
        out = np.asarray(c._data, dtype=float)
        return out if out.size == x.size else x

    def _reload(self):
        """Lead II of the stretch through the Full Disclosure strip's display
        filter (_filtered) -> per-pixel min / max (the wave drawn)."""
        if self._reader is None or self._lead is None or self._span is None:
            return
        r = self._plot_rect()
        settings = self._source_settings()
        key = (round(self._span[0], 3), round(self._span[1], 3), r.width(), r.height(), settings)
        if key == self._env_key:
            return
        before = after = None
        try:
            ctx0 = max(0.0, self._span[0] - 2.0)
            ctx1 = min(self._total or self._span[1], self._span[1] + 2.0)
            fs_r = float(getattr(self._reader, 'fs', 500) or 500)
            ctx = self._reader.read_range(ctx0, ctx1)
            lead_in = int(self._span[0] * fs_r) - int(ctx0 * fs_r)
            n = int((self._span[1] - self._span[0]) * fs_r)
            row = np.asarray(ctx[self._lead], dtype=float)
            if row.size >= lead_in + n > lead_in:
                x, before, after = row[lead_in:lead_in + n], row[:lead_in], row[lead_in + n:]
            else:
                x = np.asarray(self._reader.read_range(self._span[0], self._span[1])[self._lead], dtype=float)
        except Exception:
            x = np.zeros(0)
        if x.size < 4:
            self._env, self._env_key = None, key
            self.update()
            return
        try:
            x = self._filtered(x, before, after, self._span[0], settings)
        except Exception as e:
            print(f"[Full Disclosure] Overview strip filter: {e}")
        x = x - float(np.median(x))
        if settings is not None and settings[3]:
            x = -x                                  # the strips' Invert
        cols = r.width()
        edges = np.linspace(0, x.size, cols + 1).astype(int)
        edges = np.minimum(edges, x.size - 1)
        lo = np.minimum.reduceat(x, edges[:-1])
        hi = np.maximum.reduceat(x, edges[:-1])
        amp = float(np.percentile(np.abs(x), 99.5)) or 1.0
        half = r.height() * 0.42
        scale = half / max(amp, 300.0)      # >= ~0.26 mV of headroom: a flat stretch stays flat
        mid = r.top() + r.height() / 2.0
        self._env = (np.clip(mid - hi * scale, r.top(), r.bottom()), np.clip(mid - lo * scale, r.top(), r.bottom()))
        self._env_key = key
        self.update()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self._span is not None:
            self._reload_timer.start(self._RELOAD_MS)

    def _sec_to_x(self, sec):
        r = self._plot_rect()
        s0, s1 = self._span
        return r.left() + (sec - s0) / max(1e-9, s1 - s0) * r.width()

    def _x_to_sec(self, x):
        r = self._plot_rect()
        s0, s1 = self._span
        return s0 + (x - r.left()) / max(1, r.width()) * (s1 - s0)

    def paintEvent(self, event):
        p = QPainter(self)
        graph = self._mode == 'graph'
        p.fillRect(self.rect(), QColor('#FFFFFF' if graph else COL_BLACK))
        p.setPen(QPen(QColor('#F3A5AF' if graph else '#2A4268'), 1))
        p.drawRect(self.rect().adjusted(0, 0, -1, -1))
        r = self._plot_rect()
        if self._env is not None and self._span is not None:
            top, bot = self._env
            p.setPen(QPen(QColor('#1A1A1A' if graph else COL_GREEN), 1))
            x0 = r.left()
            for i in range(len(top)):
                p.drawLine(x0 + i, int(top[i]), x0 + i, int(max(bot[i], top[i] + 1)))
        if self._span is not None and self._span[1] > self._span[0]:
            bx0 = self._sec_to_x(self._view[0])
            bx1 = self._sec_to_x(self._view[0] + self._view[1])
            box = QRect(int(round(bx0)), 3, max(4, int(round(bx1 - bx0))), self.height() - 7)
            p.fillRect(box, QColor(230, 74, 94, 40) if graph else QColor(255, 255, 255, 38))
            p.setPen(QPen(QColor('#E64A5E' if graph else '#3B8EF0'), 1.5))
            p.drawRect(box)
        txt = QColor('#990000' if graph else COL_GREEN)
        p.setPen(txt)
        f = p.font()
        f.setPointSize(9)
        f.setBold(True)
        p.setFont(f)
        if self._lead_name:
            p.drawText(r.left() + 4, 16, self._lead_name)
        if self._span is not None:
            if self._t0:
                stamp = datetime.fromtimestamp(self._t0 + self._span[0]).strftime('%H:%M:%S')
            else:
                s = int(self._span[0])
                stamp = f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}"
            p.drawText(r.left() + 4, self.height() - 7, stamp)
        p.end()

    # --- mouse: click / drag the box, wheel -- all through the dialog's scrollbar path
    def _seek_to(self, start_sec):
        """The box to `start_sec`, kept inside the stretch shown (a click or
        drag never moves the stretch itself -- set_view)."""
        if self.on_seek is None:
            return
        lo = self._span[0] if self._span is not None else 0.0
        hi = (self._span[1] if self._span is not None else self._total) - self._view[1]
        start_sec = max(lo, min(start_sec, hi))
        start_sec = max(0.0, min(start_sec, max(0.0, self._total - self._view[1])))
        self.on_seek(start_sec)

    def mousePressEvent(self, event):
        if event.button() != Qt.LeftButton or self._span is None:
            return super().mousePressEvent(event)
        t = self._x_to_sec(event.pos().x())
        if self.on_press:
            self.on_press()
        if self._view[0] <= t <= self._view[0] + self._view[1]:
            self._drag = t - self._view[0]          # grabbed the box where it was clicked
        else:
            self._drag = self._view[1] / 2.0        # the box centres on the click, then follows
            self._seek_to(t - self._drag)
        event.accept()

    def mouseMoveEvent(self, event):
        if self._drag is None or self._span is None:
            return super().mouseMoveEvent(event)
        t = self._x_to_sec(event.pos().x())
        self._seek_to(t - self._drag)
        event.accept()

    def mouseReleaseEvent(self, event):
        if self._drag is None:
            return super().mouseReleaseEvent(event)
        self._drag = None
        if self.on_release:
            self.on_release()       # the stretch stays where it is (set_view)
        event.accept()

    def wheelEvent(self, event):
        delta = event.angleDelta().y()
        if delta and self.on_wheel:
            self.on_wheel(delta / 120.0)
        event.accept()


# The labels a doctor can give a manually marked segment, grouped as the
# right-click menu shows them (_show_segment_context_menu) and as the
# label's own arrow menu lists them (_show_relabel_menu), Artifact (X)
# (MANUAL_ARTIFACT_LABEL) under them. The stored label is "<sub
# label>(<first letter of the group>)", e.g. "2nd Deg AV Block T2(C)";
# the letter picks the colour (MANUAL_LABEL_COLORS).
MANUAL_SEGMENT_LABELS = {
    "Supraventricular": [
        "Atrial Fibrillation 1",
        "Atrial Fibrillation 2",
        "Atrial Flutter",
        "Sinus Arrhythmia",
        "Missed Beat at 80 bpm",
        "Missed Beat at 120 bpm",
        "Atrial Tach",
        "Paroxysmal A Tach",
        "Nodal Rhythm",
        "Supra VTach"
    ],
    "Premature": [
        "Atrial PAC",
        "Nodal PNC",
        "PVC1 left Vent",
        "PVC1 LV Early",
        "PVC1 LV R on T",
        "PVC2 Right Vent",
        "PVC2 RV Early",
        "PVC2 RV R on T",
        "Multi-focal PVCs"
    ],
    "Ventricular": [
        "PVCs",
        "Freq Multi-focal PV",
        "Trigeminy",
        "Bigeminy",
        "R on of PVCs",
        "Mono VTach",
        "Poly VTach",
        "Ventricular Fibrillation",
        "Asystole"
    ],
    "Conduction": [
        "1st Deg AV Block",
        "2nd Deg AV Block T1",
        "2nd Deg AV Block T2",
        "3rd Deg AV Block",
        "Rt Bundle Branch Block",
        "Lt Bundle Branch Block"
    ],
    "TV Paced": [
        "Atrial 80 bpm",
        "Asynchronous 75 bpm",
        "Demand Freq Sinus",
        "Demand Occ Sinus",
        "Atr-Vent Sequential",
        "Non-Capture",
        "Non-Function"
    ],
    "ACLS": [
        "Ventricular Fibrillation",
        "Poly VTach (Unstable)",
        "Asystole",
        "Sinus Bradycardia",
        "Sinus Tachycardia",
        "2nd Deg AV Block T",
        "3rd Deg AV Block",
        "Rt Bundle Branch B",
        "Lt Bundle Branch B1",
        "Narrow QRS Tach",
        "Wide QRS Tach",
        "Atrial Fibrillation 1",
        "Atrial Fibrillation 2",
        "Atrial Flutter",
        "Mono VTach (Unstable)",
        "Torsade de Pointe"
    ]
}
# The colour of a manual marking, by the letter of its group (the "C" of
# "1st Deg AV Block(C)"): a Segment's (the segment menu, the label's arrow
# menu, the manual_segments.json load in __init__) and, with the legacy
# Normal N, a Parallel single / multiple beat marking's
# (PARALLEL_LABEL_COLORS). Conduction is the blue Artifact had before
# 2026-12-17 (the user: "Conduction vale ka color blue vala rakh do ...
# kyuki orange humne ab artifact k liye rakha hai" -- Parallel; the same
# day for Segment: "usme bhi color conduction ka blue vala and artifact ka
# orange"); was orange #FFA500, next to the artifact orange. Artifact (X)
# is grey since 2026-12-18 (E86, ARTIFACT_COLOR).
MANUAL_LABEL_COLORS = {
    "S": "#00FFFF",      # Supraventricular - Cyan
    "P": "#FF00FF",      # Premature - Magenta
    "V": "#FF3333",      # Ventricular - Red
    "C": "#0000FF",      # Conduction - Blue
    "T": "#9932CC",      # TV Paced - Dark Orchid (Purple)
    "A": "#FFFF00",      # ACLS - Yellow
    "X": AUTO_ARTIFACT_COLOR,      # Artifact (X) - grey, the auto Artifact's (ARTIFACT_COLOR, E86)
}

# The Artifact (X) marking, right under ACLS in the Parallel single /
# multiple beat menu (_show_beat_context_menu; 2026-12-17, the user) and in
# the Segment menu (_show_segment_context_menu, and the manual segment
# label's arrow menu, _show_relabel_menu; the same day, the user: "segment
# me bhi daal do ye option"). Its letter X takes the colour of the
# automatic artifact marking (AUTO_ARTIFACT_COLOR, the grey of the "A"
# and of the per-lead marks since 2026-12-18, E86; was orange).
MANUAL_ARTIFACT_LABEL = "Artifact (X)"

# The colour of a Parallel single / multiple beat marking, by its letter:
# the one map for marking, saving, drawing and restoring (_label_beat,
# _save_manual_beats, _update_canvases, the manual_beats.json load in
# __init__) and for the report's Full Disclosure pages
# (report_generator). The Segment colours and the legacy Normal N.
PARALLEL_LABEL_COLORS = dict(MANUAL_LABEL_COLORS,
                             N="#00FF00")      # Normal - Green (legacy)


class SegmentOverlay(QWidget):
    """
    Transparent overlay that draws segment selection rectangles across all leads.
    Used in 'Segment Selection' mode — shows a live drag preview and stores labeled segments.
    Mouse events pass through so canvases beneath still receive them.
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        self.setStyleSheet("background: transparent;")

        self._drag_start_x = None
        self._drag_end_x   = None
        self._segments     = []   # list of {start_x, end_x, start_sec, end_sec, label, color, start_time_str, end_time_str}
        # Where the last paint drew each segment's (auto or manual) label
        # and its menu arrow (overlay = canvas frame coordinates):
        # [{'label_rect', 'arrow_rect', 'seg'}] -- HolterFullDisclosureDialog.eventFilter
        # hit-tests clicks (the arrow opens the relabel menu) and tooltips
        # against them, since this overlay lets the mouse through.
        self._label_hits   = []

    def set_drag(self, start_x, end_x):
        self._drag_start_x = start_x
        self._drag_end_x   = end_x
        self.update()

    def clear_drag(self):
        self._drag_start_x = None
        self._drag_end_x   = None
        self.update()

    def add_segment(self, start_x, end_x, start_sec, end_sec, label, color, start_time_str='', end_time_str='', auto=False, true_mid_x=None, layer=0,
                    edited=False, original_label=''):
        # layer: text row for this segment's label/times. Rhythm segments use
        # row 0; bundle branch blocks (drawn alongside a rhythm over the same
        # time) use row 1, above row 0, so the two sets of text never overlap.
        # edited / original_label: an auto segment whose label a doctor
        # changed (auto_segment_edits) -- dashed border, pencil mark.
        self._segments.append({
            'start_x': start_x, 'end_x': end_x,
            'start_sec': start_sec, 'end_sec': end_sec, 'auto': bool(auto),
            'label': label, 'color': color, 'start_time_str': start_time_str, 'end_time_str': end_time_str,
            'true_mid_x': true_mid_x, 'layer': int(layer),
            'edited': bool(edited), 'original_label': original_label or '',
        })
        self.update()

    def update_segment_pixels(self, compute_x_fn):
        for seg in self._segments:
            seg['start_x'] = compute_x_fn(seg['start_sec'])
            seg['end_x']   = compute_x_fn(seg['end_sec'])
        self.update()

    def clear_segments(self):
        self._segments.clear()
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        h = self.height()

        # 1. Live drag preview — white translucent fill + dashed border
        if self._drag_start_x is not None and self._drag_end_x is not None:
            x1 = min(self._drag_start_x, self._drag_end_x)
            x2 = max(self._drag_start_x, self._drag_end_x)
            if x2 > x1:
                painter.fillRect(x1, 0, x2 - x1, h, QColor(255, 255, 255, 35))
                painter.setPen(QPen(QColor("#FFFFFF"), 1, Qt.DashLine))
                painter.drawRect(x1, 0, x2 - x1, h - 1)

        self._label_hits = []

        # 2. Finalized labeled segments
        # Drawn in left-to-right pixel order (not insertion order) so the
        # collision guard below -- which only ever looks at the PREVIOUS
        # label's right edge -- actually means "the label immediately to
        # the left", however these segments were added.
        last_label_right_edges = {}  # per text row (segment 'layer')
        for seg in sorted(self._segments, key=lambda s: min(s['start_x'], s['end_x'])):
            sx = min(seg['start_x'], seg['end_x'])
            ex = max(seg['start_x'], seg['end_x'])
            if ex <= sx:
                continue
            layer = int(seg.get('layer', 0) or 0)
            # Row 0 (rhythm) at y=20 as always; row 1 (bundle branch block)
            # sits ABOVE it, at the top edge, so it never runs into the
            # HR/RR labels the strip draws just below row 0.
            text_y = 20 if layer == 0 else 15
            last_label_right_edge = last_label_right_edges.get(layer)
            try:
                c = QColor(seg['color'])
            except Exception:
                c = QColor("#FFFF00")
            is_auto = bool(seg.get('auto', False))
            is_edited = is_auto and bool(seg.get('edited', False))
            painter.fillRect(sx, 0, ex - sx, h,
                             QColor(c.red(), c.green(), c.blue(), 38 if is_auto else 55))
            # a doctor's relabel: dashed border (the machine's own: solid)
            painter.setPen(QPen(c, 1, Qt.DashLine if is_edited else Qt.SolidLine))
            painter.drawRect(sx, 0, ex - sx, h - 1)

            # Prefer the segment's true time-midpoint (see
            # _add_auto_arrhythmia_segments) when it was supplied -- manual
            # segments don't pass one, and fall back to the visible-portion
            # midpoint they always used.
            true_mid_x = seg.get('true_mid_x')
            mid_x = true_mid_x if true_mid_x is not None else (sx + ex) // 2
            lbl = seg.get('label', '')
            if is_edited:
                lbl = lbl + " ✎"        # pencil: changed by the doctor
            start_sec = seg.get('start_sec', 0)
            end_sec = seg.get('end_sec', 0)
            start_time_str = seg.get('start_time_str', '')
            end_time_str = seg.get('end_time_str', '')

            lbl_font = painter.font()
            lbl_font.setBold(True)
            lbl_font.setPixelSize(11)
            painter.setFont(lbl_font)
            lbl_w = painter.fontMetrics().horizontalAdvance(lbl)

            t_font = painter.font()
            t_font.setPixelSize(9)
            t_font.setBold(True)
            painter.setFont(t_font)
            
            # Calculate duration in seconds and format as HH:MM:SS
            duration_sec = end_sec - start_sec
            dur_h = int(duration_sec // 3600)
            m = int((duration_sec % 3600) // 60)
            s = int(duration_sec % 60)
            time_str = f"{dur_h:02d}:{m:02d}:{s:02d}"
            
            time_w = painter.fontMetrics().horizontalAdvance(time_str) if time_str else 0

            spacer_w = 4 if time_str else 0
            # every segment's label ends with a small down arrow: the
            # relabel menu (HolterFullDisclosureDialog._show_relabel_menu).
            # Auto and manual alike -- a doctor who marked a segment with
            # the wrong label changes it from here. Only an auto segment
            # shows that it was changed (dashed border, pencil); a manual
            # segment is the doctor's own label either way.
            arrow_w = 12
            total_w = lbl_w + spacer_w + time_w + (4 + arrow_w if arrow_w else 0)

            # The label always draws -- never hidden. It used to be hidden
            # whenever it didn't fit the segment's pixel width or would
            # collide with the previous label, but hiding it made it
            # flicker in and out while scrolling (the fit/collision check
            # flips pass/fail frame to frame as pixel positions shift
            # slightly during a drag).
            #
            # When a true time-midpoint is available (true_mid_x above),
            # the label is centered there and deliberately NOT clamped to
            # this segment's own visible [sx, ex] -- that clamp is what
            # used to freeze a long segment's label at screen-center for
            # as long as you stayed scrolled anywhere inside it. Left
            # unclamped, the label sits at a real fixed point in time: off
            # past the right edge before that point has scrolled into
            # view, sliding left across the screen as the recording
            # scrolls forward through it, then off past the left edge
            # once it's gone by -- the same motion as the waveform itself.
            # A short segment with no clamping applied is unaffected: its
            # true midpoint already sits inside its own [sx, ex].
            #
            # For a manual segment (no true_mid_x), the old behavior is
            # kept as-is: centered on the visible portion, clamped inside
            # its own [sx, ex].
            start_text_x = mid_x - (total_w // 2)
            if true_mid_x is None:
                start_text_x = max(sx, min(start_text_x, ex - total_w)) if ex - sx >= total_w else sx

            # Whichever anchor was used, two labels still must never
            # visually collide -- nudge this one clear of whatever the
            # previous (immediately left) label's own right edge reached.
            # This alone is what actually prevents the garbled
            # overlapping text seen during scroll/drag, when two adjacent
            # segments' pixel rectangles can briefly disagree by a few
            # pixels frame to frame.
            if last_label_right_edge is not None and start_text_x < last_label_right_edge + 4:
                start_text_x = last_label_right_edge + 4

            painter.setFont(lbl_font)
            painter.setPen(QPen(c, 1))
            painter.drawText(start_text_x, text_y, lbl)

            if time_str:
                painter.setFont(t_font)
                painter.setPen(QPen(QColor("#FFFFFF")))
                painter.drawText(start_text_x + lbl_w + spacer_w, text_y, time_str)

            if arrow_w:
                ax = start_text_x + lbl_w + spacer_w + time_w + 4
                arrow_rect = QRect(ax, text_y - 10, arrow_w, 12)
                painter.setPen(QPen(QColor(255, 255, 255, 140), 1))
                painter.setBrush(QColor(0, 0, 0, 120))
                painter.drawRoundedRect(arrow_rect, 2, 2)
                from PyQt5.QtCore import QPointF
                from PyQt5.QtGui import QPolygonF
                cx, cy = arrow_rect.center().x() + 0.5, arrow_rect.center().y() + 1.0
                painter.setPen(Qt.NoPen)
                painter.setBrush(QColor("#FFFFFF"))
                painter.drawPolygon(QPolygonF([QPointF(cx - 3.5, cy - 2), QPointF(cx + 3.5, cy - 2), QPointF(cx, cy + 2.5)]))
                painter.setBrush(Qt.NoBrush)
                self._label_hits.append({
                    'label_rect': QRect(start_text_x, text_y - 12, total_w, 16),
                    'arrow_rect': arrow_rect.adjusted(-3, -3, 3, 3),
                    'seg': seg,
                })

            last_label_right_edges[layer] = start_text_x + total_w

            # Draw start time on left edge of segment (y = text row, in white)
            if start_time_str:
                painter.setFont(t_font)
                painter.setPen(QPen(QColor("#FFFFFF")))
                painter.drawText(sx + 4, text_y, start_time_str)

            # Draw end time on right edge of segment (y = text row, in white)
            if end_time_str:
                end_time_w = painter.fontMetrics().horizontalAdvance(end_time_str)
                painter.setFont(t_font)
                painter.setPen(QPen(QColor("#FFFFFF")))
                painter.drawText(ex - end_time_w - 4, text_y, end_time_str)

        painter.end()



class HolterFullDisclosureDialog(QDialog):

    """Full Disclosure view: 12-lead scrollable ECG viewer."""

    _GAIN_STEPS  = [(0.5, "5mm/mV"), (1.0, "10mm/mV"), (2.0, "20mm/mV")]
    _SPEED_STEPS = [12.5, 25.0, 50.0]
    _BASE_WIN_SEC = 10.0

    def __init__(self, replay_engine, parent=None):
        super().__init__(parent)
        self._engine      = replay_engine
        self._reader      = replay_engine._reader
        self._paper_speed = 25.0
        self._gain        = 1.0
        self._gain_label  = "10mm/mV"
        self._strip_length = 2.0
        self._current_start = 0.0
        self._window_sec  = self._BASE_WIN_SEC
        self._selected_duration = None
        self._active_tool = TOOL_SELECT
        self._active_tool_btn = None

        # Debounce state for mouse-wheel time scrubbing (see
        # _consume_wheel_notches) -- a single trackpad "flick" gesture can
        # arrive as two separate wheelEvent() calls in very quick
        # succession (each individually a normal, correctly-formed one
        # notch), which a standard mouse wheel's physical detents don't
        # normally do. Coalescing calls that land within a short window of
        # each other into a single step keeps one flick = 1 second,
        # regardless of whether the touchpad driver reported it as one
        # event or two.
        self._last_wheel_time = 0.0

        # Drag selection state (parallel mode)
        self._drag_start_x = None
        self._drag_current_x = None
        self._is_dragging = False
        self._drag_start_timestamp = None
        
        # Parallel multi mode: two vertical lines
        self._multi_line1_x = None  # First line (fixed on press)
        self._multi_line2_x = None  # Second line (follows drag, fixed on release)
        
        # Selection mode: 'parallel_single' | 'parallel_multi' | 'segment'
        # CRITICAL FIX: Restore from saved settings instead of always defaulting to 'parallel_single'
        if SettingsManager is not None:
            try:
                settings = SettingsManager()
                self._selection_mode = settings.get_setting('holter_selection_mode', 'parallel_single')
            except Exception as e:
                print(f"[Full Disclosure] Could not restore selection mode from settings: {e}")
                self._selection_mode = 'parallel_single'
        else:
            self._selection_mode = 'parallel_single'
        
        # TODO: Testing display mode toggle: 'dark' (default) or 'graph' (medical ECG paper)
        self._display_theme_mode = 'dark'
        self._lead_labels = []
        
        # Pending manual beats to restore after canvases are created
        self._pending_manual_beats = None
        
        # Segment selection state
        self._seg_start_x   = None   # pixel X where segment drag started
        self._seg_end_x     = None   # pixel X where drag currently ends
        self._seg_dragging  = False
        self._pending_segment = None  # {start_sec, end_sec, start_x, end_x} awaiting label
        self._segment_annotations = []  # all labeled segments (persists across scrolls)
        
        self._detected_r_peaks = []

        # Undo stack: list of state snapshots pushed before each mutating
        # annotation action (beat label/delete, segment label/delete).
        self._undo_stack = []
        self._UNDO_STACK_LIMIT = 50

        self.setWindowTitle("Full Disclosure ECG")
        self.setWindowFlags(Qt.Window | Qt.WindowCloseButtonHint)
        self.setWindowState(Qt.WindowMaximized)

        # Do not paint the fallback canvas layout during construction. The
        # final row height depends on the maximized viewport and is not known
        # until showEvent(); painting early caused a brief squeezed 12-lead
        # layout flash before the proper Full Disclosure layout appeared.
        self._initial_layout_pending = True
        self.setUpdatesEnabled(False)

        screen = QApplication.primaryScreen()
        if screen:
            self.resize(screen.availableGeometry().size())

        self.setStyleSheet(f"QDialog {{ background: {COL_BLACK}; }}")
        self._build_ui()
        
        # Initialize the recording time label (total recording start-end, fixed)
        self._update_recording_time_label()

        # Shared magnifier overlay (covers the whole dialog, used by TOOL_MAGNIFY)
        self._magnifier_overlay = MagnifierOverlay(self)
        self._magnifier_overlay.setGeometry(self.rect())
        self._magnifier_overlay.hide()

        # Throttling state for smooth scrollbar dragging: one frame at a time, paced by the last
        # frame's own cost (_scroll_throttle_interval), between 16 and 60 ms.
        self._scroll_timer = QTimer(self)
        self._scroll_timer.setSingleShot(True)
        self._scroll_timer.timeout.connect(self._on_scroll_timer_timeout)
        self._pending_scroll_val = None
        self._last_scroll_time = 0

        # True while the user is actively holding the scrollbar handle down.
        # While scrubbing we skip the extras that don't need to update every
        # frame (arrhythmia/event label recompute, segment-overlay reposition)
        # and only redraw the waveforms, so each frame stays cheap and the
        # trace tracks the mouse instead of catching up in jumps.
        self._is_scrubbing = False
        self._last_extras_time = 0.0
        self._EXTRAS_MIN_INTERVAL = 0.15  # refresh labels/overlay at most ~6-7x/sec while scrubbing

        # Cached, timestamp-sorted beat/event index for O(log n) windowed lookups.
        # _update_canvases() used to linear-scan the FULL recording's beat list
        # (all_beats across all metrics) on every single redraw while dragging -
        # for long Holter recordings that's tens of thousands of beats scanned
        # up to ~30x/sec, which is what caused the dragging lag on 30 Sec/1 Min/
        # 2 Min views. These caches are rebuilt lazily (only when marked dirty by
        # an actual beat/event add/delete/undo) and sliced with bisect instead.
        self._beat_index_dirty = True
        self._cached_beat_ts = np.array([], dtype=np.float64)
        self._cached_beat_list = []
        self._event_index_dirty = True
        self._cached_event_ts = np.array([], dtype=np.float64)
        self._cached_event_list = []

        # Load manual_beats.json if it exists and merge into engine metrics on startup
        try:
            session_dir = os.path.dirname(self._engine.ecgh_path)
            manual_beats_path = os.path.join(session_dir, 'manual_beats.json')
            if os.path.exists(manual_beats_path):
                import json
                with open(manual_beats_path, 'r') as f:
                    m_beats = json.load(f)
                # A Parallel marking's colour is its letter's
                # (PARALLEL_LABEL_COLORS); the colour saved with it is a
                # copy, so one saved before a colour change takes the new
                # one here -- a Conduction marking saved orange (#FFA500)
                # before 2026-12-17 comes back blue. Both restores below
                # (engine beats, _pending_manual_beats) read these, and the
                # next save writes it to the file.
                import re
                for mb in m_beats:
                    letter = re.search(r'\(([A-Z])\)$', str(mb.get('label', '')))
                    if letter and letter.group(1) in PARALLEL_LABEL_COLORS:
                        mb['color'] = PARALLEL_LABEL_COLORS[letter.group(1)]
                if hasattr(self._engine, '_metrics') and self._engine._metrics:
                    for mb in m_beats:
                        ts = float(mb.get('timestamp', 0.0))
                        lbl = str(mb.get('label', 'N'))
                        is_man = mb.get('is_manual', False)
                        color = mb.get('color', '#FFFF00')
                        batch_id = mb.get('batch_id')
                        marking_mode = mb.get('marking_mode')
                        
                        found = False
                        for m in self._engine._metrics:
                            for eb in m.get('all_beats', []):
                                if abs(float(eb.get('timestamp', 0.0)) - ts) < 0.15:
                                    eb['label'] = lbl
                                    eb['is_manual'] = is_man
                                    eb['color'] = color
                                    if batch_id is not None:
                                        eb['batch_id'] = batch_id
                                    if marking_mode:
                                        eb['marking_mode'] = marking_mode
                                    found = True
                                    break
                            if found:
                                break
                        if not found and self._engine._metrics:
                            beat_dict = {
                                'timestamp': ts,
                                'label': lbl,
                                'is_manual': is_man,
                                'color': color
                            }
                            if batch_id is not None:
                                beat_dict['batch_id'] = batch_id
                            if marking_mode:
                                beat_dict['marking_mode'] = marking_mode
                            self._engine._metrics[0].setdefault('all_beats', []).append(beat_dict)
                    
                    self._beat_index_dirty = True
                print(f"[Full Disclosure] Loaded and merged {len(m_beats)} manual beats on startup.")
                
                # Also restore manual beats to canvas _beat_annotations for UI display
                # This needs to happen after canvases are created, so we'll do it in _update_canvases
                self._pending_manual_beats = m_beats
        except Exception as e:
            print(f"[Full Disclosure] Error merging manual beats on startup: {e}")
            self._pending_manual_beats = []

        # Load manual_segments.json if it exists and restore segment annotations
        try:
            session_dir = os.path.dirname(self._engine.ecgh_path)
            manual_segments_path = os.path.join(session_dir, 'manual_segments.json')
            if os.path.exists(manual_segments_path):
                with open(manual_segments_path, 'r') as f:
                    segments_data = json.load(f)
                # A segment's colour is its letter's (MANUAL_LABEL_COLORS),
                # as a Parallel marking's is above; the colour saved with it
                # is a copy, so one saved before a colour change takes the
                # new one here -- a Conduction segment saved orange
                # (#FFA500) before 2026-12-17 comes back blue. Only this
                # dialog reads a segment's colour; the file keeps the old
                # copy until a save that writes the whole list
                # (_persist_segment_annotations: a label change, Undo).
                import re
                for seg in segments_data:
                    letter = (re.search(r'\(([A-Z])\)$', str(seg.get('label', '')))
                              if isinstance(seg, dict) else None)
                    if letter and letter.group(1) in MANUAL_LABEL_COLORS:
                        seg['color'] = MANUAL_LABEL_COLORS[letter.group(1)]
                self._segment_annotations = segments_data
                print(f"[Full Disclosure] Loaded {len(segments_data)} segment annotations on startup.")
                print(f"[Full Disclosure] Segment data: {segments_data}")
        except Exception as e:
            print(f"[Full Disclosure] Error loading segment annotations on startup: {e}")

        # Automatic rhythm-region detection, merging with whatever the
        # recording's own stored replay data already populated into
        # _structured_events, and rate-vs-morphology suppression all live in
        # auto_segment_arrthymia_detection.py -- this dialog only calls into
        # it and otherwise handles rendering (SegmentOverlay, label-to-color
        # mapping in _add_auto_arrhythmia_segments below). It no longer runs
        # automatically on open: it's triggered on demand by the "Auto
        # Arrhythmia Detection" button (see _run_auto_arrhythmia_detection),
        # so opening a long recording's Full Disclosure doesn't always pay
        # for detection up front.
        self._auto_segments_pending = False

        # Gates ALL auto-sourced rhythm marking (the segment-overlay tint/
        # boxes via _structured_events_for_canvas, and the bottom-right
        # rhythm label in _update_time_and_arrhythmia_labels) off until the
        # "Auto Arrhythmia Detection" button is clicked. Without this, the
        # recording's own stored replay/real-time classification (loaded
        # into self._engine._structured_events by HolterReplayEngine itself,
        # tagged source='arrhythmia'/'analysis') would already paint the
        # strips before the button is ever pressed, making the button look
        # like it does nothing. Manual beat/segment markings are never
        # gated by this -- only non-manual ('auto'/'arrhythmia'/'analysis'/
        # 'classified') sources are affected.
        self._auto_marking_visible = False

        # Asystole (sustained flatline) detection. Deliberately NOT part of
        # the "Auto Arrhythmia Detection" pipeline above: it runs its own
        # independent detector (detect_asystole_segments_async, in
        # auto_segment_arrthymia_detection.py), is never gated by
        # _auto_marking_visible, never merged into
        # self._engine._structured_events, and never touches the segment
        # overlay / apply_auto_segments_to_engine(). It only feeds the
        # bottom-right rhythm label in _update_time_and_arrhythmia_labels
        # (see the Asystole block there), shown with its own system time as
        # soon as the background scan finishes. See the banner comment
        # above detect_asystole_segments_async() for why it is kept
        # separate from the morphological pipeline.
        self._asystole_segments = []
        try:
            reader_path_asys = getattr(getattr(self._engine, '_reader', None), 'path', None)
            if reader_path_asys:
                from .auto_segment_arrthymia_detection import detect_asystole_segments_async
                detect_asystole_segments_async(reader_path_asys, self._on_asystole_segments_ready)
        except Exception as e:
            print(f"[Full Disclosure] Asystole detection unavailable: {e}")

        # Lead-off spans (lead_off_detection.py): which electrodes were off
        # when, for the bottom-bar "Lead off: ..." label. Display only --
        # like Asystole above it never feeds any detector or marking.
        self._lead_off_spans = []
        try:
            reader_path_lo = getattr(getattr(self._engine, '_reader', None), 'path', None)
            if reader_path_lo:
                from .lead_off_detection import detect_lead_off_spans_async
                detect_lead_off_spans_async(reader_path_lo, self._on_lead_off_spans_ready)
        except Exception as e:
            print(f"[Full Disclosure] Lead-off scan unavailable: {e}")

        # VFib stretches, only to hide lead I's RR / HR numbers there (the
        # intervals Pan-Tompkins measures across VFib are noise). Taken from
        # the same background detector the "Auto Arrhythmia Detection"
        # button runs -- its result is cached, so the button is instant after
        # this -- but, like Asystole above, NOT gated by _auto_marking_visible:
        # the numbers are hidden whether or not the button was pressed.
        # Never merged into self._engine._structured_events, never drawn, no
        # segment overlay; the numbers show until the scan finishes.
        self._vfib_label_spans = []
        try:
            reader_path_vfib = getattr(getattr(self._engine, '_reader', None), 'path', None)
            if reader_path_vfib:
                from .auto_segment_arrthymia_detection import detect_arrhythmias_async
                detect_arrhythmias_async(reader_path_vfib, self._on_vfib_label_spans_ready)
        except Exception as e:
            print(f"[Full Disclosure] VFib label scan unavailable: {e}")

        # If the user already clicked "Auto Arrhythmia Detection" earlier in
        # this session (persisted flag, see _persist_auto_marking_enabled),
        # reopening Full Disclosure should show that marking again right
        # away instead of making them click the button every time -- and
        # Undo should be ready to hide it again, same as right after the
        # button click itself.
        self._restore_auto_marking_if_enabled()

        self._update_canvases(0.0)
        
        # CRITICAL FIX: Apply the restored selection mode to update button text and UI state
        # This ensures the button shows the correct mode after reopening the dialog
        if hasattr(self, '_selection_mode'):
            # Call _switch_selection_mode to properly initialize the UI for the restored mode
            # But we need to do this AFTER the button is created, so use a short delay
            QTimer.singleShot(50, lambda: self._switch_selection_mode(self._selection_mode))

    def _run_auto_arrhythmia_detection(self):
        """"Auto Arrhythmia Detection" button: run (or apply the cached
        result of) auto rhythm-region detection and redraw the strips with
        it. Mirrors what used to run automatically on dialog open -- see
        the comment above self._auto_segments_pending in __init__. The first
        (uncached) run shows the "Detecting..." popup; once the result is
        applied the button is greyed out (_set_auto_button_applied) until
        this action is undone."""
        if self._auto_segments_pending:
            return
        # Clear deleted auto segments file so report includes all detected segments again
        try:
            ecgh_p = getattr(self._engine, 'ecgh_path', None)
            if ecgh_p:
                session_dir = os.path.dirname(ecgh_p)
                del_path = os.path.join(session_dir, 'deleted_auto_segments.json')
                if os.path.exists(del_path):
                    os.remove(del_path)
                    print(f"[Full Disclosure] Cleared {del_path} as auto detection was re-run")
        except Exception as e:
            print(f"[Full Disclosure] Error clearing deleted auto segments: {e}")
        try:
            from .auto_segment_arrthymia_detection import (
                apply_auto_segments_to_engine, detect_arrhythmias_async, get_cached_detection,
            )
            reader_path = getattr(getattr(self._engine, '_reader', None), 'path', None)
            cached = get_cached_detection(reader_path) if reader_path else None
            if cached is not None or not reader_path:
                self._snapshot_state("Auto Arrhythmia Detection")
                added = apply_auto_segments_with_edits(self._engine, segments=cached)
                if added is not None:
                    print(f"[Full Disclosure] Added {added} automatic rhythm regions.")
                self._auto_marking_visible = True
                self._persist_auto_marking_enabled()
                self._set_auto_button_applied(True)
                self._event_index_dirty = True
                self._update_canvases(self._current_start)
                self._refresh_segment_overlay()
            else:
                self._auto_segments_pending = True
                if hasattr(self, 'btn_auto_arrhythmia'):
                    self.btn_auto_arrhythmia.setEnabled(False)
                    self.btn_auto_arrhythmia.setText("⏳ Detecting...")
                # First (uncached) run: the "Detecting..." popup until the
                # result arrives (closed in _on_auto_segments_ready). A
                # cached result is applied at once above, without a popup.
                self._show_auto_detect_popup()
                detect_arrhythmias_async(reader_path, self._on_auto_segments_ready)
        except Exception as e:
            print(f"[Full Disclosure] Automatic rhythm detection unavailable: {e}")

    def _on_auto_segments_ready(self, segments):
        """Background auto-segment detection finished (see
        _run_auto_arrhythmia_detection). Closes the "Detecting..." popup;
        the button gets its text back but stays greyed out -- the detection
        has been applied (_set_auto_button_applied); Undo of this action
        makes it clickable again."""
        self._auto_segments_pending = False
        self._close_auto_detect_popup()
        if hasattr(self, 'btn_auto_arrhythmia'):
            self.btn_auto_arrhythmia.setText("⚡ Auto Arrhythmia Detection")
        # Clear deleted auto segments file
        try:
            ecgh_p = getattr(self._engine, 'ecgh_path', None)
            if ecgh_p:
                session_dir = os.path.dirname(ecgh_p)
                del_path = os.path.join(session_dir, 'deleted_auto_segments.json')
                if os.path.exists(del_path):
                    os.remove(del_path)
        except Exception:
            pass
        try:
            from .auto_segment_arrthymia_detection import apply_auto_segments_to_engine
            self._snapshot_state("Auto Arrhythmia Detection")
            added = apply_auto_segments_with_edits(self._engine, segments=segments)
            if added is not None:
                print(f"[Full Disclosure] Added {added} automatic rhythm regions.")
        except Exception as e:
            print(f"[Full Disclosure] Automatic rhythm detection unavailable: {e}")
        self._auto_marking_visible = True
        self._persist_auto_marking_enabled()
        self._set_auto_button_applied(True)
        self._event_index_dirty = True
        self._update_canvases(self._current_start)
        self._refresh_segment_overlay()

    def _show_auto_detect_popup(self):
        """Show the "Detecting..." popup (_AutoDetectProgressDialog) over
        Full Disclosure while the first detection runs."""
        self._close_auto_detect_popup()
        try:
            dlg = _AutoDetectProgressDialog(self)
            dlg.move(self.geometry().center() - dlg.rect().center())
            dlg.show()
            self._auto_detect_popup = dlg
        except Exception as e:
            print(f"[Full Disclosure] Could not show the detecting popup: {e}")

    def _close_auto_detect_popup(self):
        dlg = getattr(self, '_auto_detect_popup', None)
        self._auto_detect_popup = None
        if dlg is not None:
            try:
                dlg.finish()
                dlg.deleteLater()
            except RuntimeError:
                pass                            # already gone with the dialog

    def _set_auto_button_applied(self, applied: bool):
        """Grey out "Auto Arrhythmia Detection" once its result is applied
        (clicking it again would bring back the auto segments the doctor
        deleted -- see _run_auto_arrhythmia_detection), and make it
        clickable again when that action is undone. The text stays the
        same; only the tooltip says why it is greyed."""
        btn = getattr(self, 'btn_auto_arrhythmia', None)
        if btn is None:
            return
        btn.setEnabled(not applied)
        btn.setToolTip(
            "Auto arrhythmia detection is already applied to this recording - Undo it to run it again"
            if applied else
            "Run rule-based arrhythmia detection and draw the rhythm markings for this recording"
        )

    def _on_lead_off_spans_ready(self, spans):
        """Background lead-off scan finished: refresh the "Lead off" label."""
        self._lead_off_spans = spans or []
        try:
            self._update_lead_off_label(self._current_start, self._current_start + self._window_sec)
        except Exception as e:
            print(f"[Full Disclosure] Error refreshing Lead off label: {e}")

    def _update_lead_off_label(self, start_sec: float, end_sec: float):
        """"Lead off: <leads>" for the leads off anywhere in the visible
        window [start_sec, end_sec); empty when none is."""
        lbl = getattr(self, 'lbl_lead_off', None)
        if lbl is None:
            return
        from .lead_off_detection import leads_off_in, lead_off_text
        order = list(getattr(getattr(self._engine, '_reader', None), 'lead_names', None) or [])
        if not order:
            order = sorted({s['lead'] for s in getattr(self, '_lead_off_spans', []) or []})
        leads = leads_off_in(getattr(self, '_lead_off_spans', []), start_sec, end_sec, order)
        lbl.setText(lead_off_text(leads, order))

    def _on_asystole_segments_ready(self, segments):
        """Background Asystole scan finished (see the Asystole block in
        __init__). Entirely separate from auto-marking: only refreshes the
        bottom-right rhythm label, never the segment overlay or
        self._engine._structured_events."""
        self._asystole_segments = segments or []
        # Lead I's RR/HR numbers are hidden inside Asystole spans
        # (ECGStripCanvas.paintEvent) -- hand the spans over and repaint.
        spans = self._asystole_spans()
        for c in getattr(self, '_canvases', []) or []:
            c._asystole_spans = spans
            c.update()
        try:
            self._update_time_and_arrhythmia_labels(self._current_start, self._current_start + self._window_sec)
        except Exception as e:
            print(f"[Full Disclosure] Error refreshing Asystole label: {e}")
        # Auto regions on screen are drawn with Asystole spans cut out
        # (_without_asystole_spans) -- redraw them now that the spans are known.
        if getattr(self, '_auto_marking_visible', False):
            try:
                self._update_canvases(self._current_start)
                self._refresh_segment_overlay()
            except Exception as e:
                print(f"[Full Disclosure] Error redrawing auto regions after Asystole scan: {e}")

    def _on_vfib_label_spans_ready(self, segments):
        """Background detection finished (see the VFib label block in
        __init__): hand the VFib spans to the strips so lead I stops drawing
        RR / HR numbers inside them, and repaint. Display only -- nothing
        here touches auto-marking, the segment overlay or the events."""
        spans = []
        try:   # a doctor's relabel to / from VFib moves where the numbers hide
            segments = apply_edits_to_segments(segments, os.path.dirname(self._engine.ecgh_path))
        except Exception:
            pass
        for seg in segments or []:
            if str(seg.get('label', '')) == 'Ventricular Fibrillation':
                try:
                    spans.append((float(seg['start_sec']), float(seg['end_sec'])))
                except (KeyError, TypeError, ValueError):
                    continue
        self._vfib_label_spans = spans
        for c in getattr(self, '_canvases', []) or []:
            c._vfib_label_spans = spans
            c.update()
        self._apply_lead_artifact_marks()     # no electrode artifact "A" inside VFib

    def _persist_auto_marking_enabled(self):
        """Record on disk that auto arrhythmia marking was enabled for this
        session, so the marks show again when Full Disclosure is opened
        next (_restore_auto_marking_if_enabled). See is_auto_marking_enabled.
        The report no longer depends on it (2026-12-30): it reads the auto
        segments with or without this click."""
        try:
            from .auto_segment_arrthymia_detection import set_auto_marking_enabled
            ecgh_path = getattr(self._engine, 'ecgh_path', None)
            if ecgh_path:
                set_auto_marking_enabled(os.path.dirname(ecgh_path))
        except Exception as e:
            print(f"[Full Disclosure] Could not persist auto-marking flag: {e}")

    def _clear_auto_marking_enabled(self):
        """Undo counterpart to _persist_auto_marking_enabled() -- called
        only when the "Auto Arrhythmia Detection" action itself is undone
        (see _undo_last_action), so the marks stay hidden on the next open
        too (the report is not changed by it since 2026-12-30)."""
        try:
            from .auto_segment_arrthymia_detection import clear_auto_marking_enabled
            ecgh_path = getattr(self._engine, 'ecgh_path', None)
            if ecgh_path:
                clear_auto_marking_enabled(os.path.dirname(ecgh_path))
        except Exception as e:
            print(f"[Full Disclosure] Could not clear auto-marking flag: {e}")

    def _restore_auto_marking_if_enabled(self):
        """Called once from __init__. If the persisted flag says the user
        already ran "Auto Arrhythmia Detection" for this session (possibly
        in an earlier open of this same dialog, or even a prior app run --
        see is_auto_marking_enabled), re-apply the cached detection and
        flip the marking visible immediately, and push an undo snapshot so
        the Undo button is ready to hide it again -- mirrors exactly what
        clicking the button itself does, just without re-running detection.
        A no-op (and cheap) when the flag isn't set."""
        try:
            ecgh_path = getattr(self._engine, 'ecgh_path', None)
            if not ecgh_path:
                return
            from .auto_segment_arrthymia_detection import (
                apply_auto_segments_to_engine, get_cached_detection, is_auto_marking_enabled,
            )
            session_dir = os.path.dirname(ecgh_path)
            if not is_auto_marking_enabled(session_dir):
                return
            self._snapshot_state("Auto Arrhythmia Detection")
            reader_path = getattr(getattr(self._engine, '_reader', None), 'path', None)
            cached = get_cached_detection(reader_path) if reader_path else None
            if cached is not None:
                # Only re-apply from the on-disk cache (cheap). If it's
                # missing (e.g. invalidated by a code change), don't fall
                # back to a fresh detect_arrhythmias() run here -- that's a
                # slow, synchronous scan and this runs on dialog open/__init__,
                # which must not block the UI. Whatever's already merged into
                # self._engine._structured_events from earlier in this same
                # app run (if any) is still shown; otherwise the user can
                # just click the button again to redo detection.
                added = apply_auto_segments_with_edits(self._engine, segments=cached)
                if added is not None:
                    print(f"[Full Disclosure] Restored {added} automatic rhythm regions from a prior session.")
            # If any auto segments were deleted in this session, keep them deleted
            del_path = os.path.join(session_dir, 'deleted_auto_segments.json')
            if os.path.exists(del_path):
                try:
                    with open(del_path, 'r', encoding='utf-8') as df:
                        del_list = json.load(df)
                    if del_list:
                        def _is_deleted_item(ev):
                            if 'manual' in str(ev.get('source', '')).lower():
                                return False
                            ev_start = float(ev.get('timestamp', 0.0) or 0.0)
                            ev_end = float(ev.get('end_timestamp', ev.get('end_ts', ev_start)) or ev_start)
                            ev_lbl = str(ev.get('label', ev.get('type', ''))).strip().lower()
                            for ds in del_list:
                                ds_start = float(ds.get('start_sec', 0.0) or 0.0)
                                ds_end = float(ds.get('end_sec', ds_start) or ds_start)
                                ds_lbl = str(ds.get('label', '')).strip().lower()
                                overlap = max(0.0, min(ev_end, ds_end) - max(ev_start, ds_start))
                                if overlap > 0.5 or (abs(ev_start - ds_start) < 1.0 and abs(ev_end - ds_end) < 1.0):
                                    if ds_lbl in ev_lbl or ev_lbl in ds_lbl:
                                        return True
                            return False
                        self._engine._structured_events = [
                            ev for ev in (getattr(self._engine, '_structured_events', []) or [])
                            if not _is_deleted_item(ev)
                        ]
                except Exception as _de:
                    print(f"[Full Disclosure] Error applying deleted auto segments filter on restore: {_de}")
            self._auto_marking_visible = True
            self._event_index_dirty = True
            # Greyed out as right after the click -- but only when the
            # marking was re-applied from the cache; without it (detector
            # code changed) the button stays clickable to redo detection.
            # Undo (the snapshot above) makes it clickable again either way.
            if cached is not None:
                self._set_auto_button_applied(True)
        except Exception as e:
            print(f"[Full Disclosure] Could not restore auto-marking state: {e}")

    def showEvent(self, event):
        """Override showEvent to refresh segment overlay when dialog is shown."""
        super().showEvent(event)
        if getattr(self, '_initial_layout_pending', False):
            # At this point the maximized viewport has its real geometry.
            # Synchronize before enabling updates so the first visible frame
            # is already the final Full Disclosure layout.
            self._sync_row_height_to_viewport()
            self._update_canvases(self._current_start)
            self._initial_layout_pending = False
            self.setUpdatesEnabled(True)
        # Refresh segment overlay to ensure loaded segments are visible
        # Use longer delay to ensure canvas geometry is fully initialized
        QTimer.singleShot(200, self._refresh_segment_overlay)
        # Also raise overlay to ensure it's on top
        QTimer.singleShot(250, lambda: self._segment_overlay.raise_() if hasattr(self, '_segment_overlay') else None)
        QTimer.singleShot(200, self._sync_leads_scrollbar)
        # Viewport geometry isn't settled until after the dialog has actually
        # been laid out/maximized -- same reasoning as the segment-overlay
        # refresh above.
        QTimer.singleShot(200, self._sync_row_height_to_viewport)

    # Fallback row height (px) used only for the very first layout pass,
    # before the dialog has been shown and _sync_row_height_to_viewport()
    # can measure the real viewport. Overwritten immediately once that runs.
    _FALLBACK_CANVAS_HEIGHT = 92

    # How many lead rows should fill the screen at once. Unlike a fixed pixel
    # height, this count stays constant across every screen size -- row
    # height is whatever that screen's available height divided by this
    # number comes out to (see _sync_row_height_to_viewport), so a bigger
    # monitor gets taller/easier-to-read rows rather than more rows crammed
    # in. The remaining leads (12 - this) are always reached by scrolling.
    _VISIBLE_LEAD_ROWS = 8

    def _sync_row_height_to_viewport(self):
        """Derive the per-lead row height from THIS screen/window's actual
        available height, so _VISIBLE_LEAD_ROWS leads always exactly fill
        it -- not from gain, and not a hardcoded pixel count. Recomputed on
        every resize (see eventFilter's canvas_frame Resize handling) so it
        keeps tracking whatever window size the dialog is currently at."""
        if not hasattr(self, '_leads_scroll'):
            return
        vp_h = self._leads_scroll.viewport().height()
        if vp_h <= 0:
            return
        new_height = max(40, vp_h // self._VISIBLE_LEAD_ROWS)
        if new_height == getattr(self, '_canvas_height', None):
            return
        self._canvas_height = new_height
        for c in getattr(self, '_canvases', []):
            c.setFixedHeight(new_height)
            c.update()
        self._sync_leads_scrollbar()
        if hasattr(self, 'canvas_layout'):
            self.canvas_layout.activate()

    def _sync_leads_scrollbar(self):
        """Step the 12-lead list's scrollbar by one row height, so dragging
        it (or clicking its track) moves through the leads one at a time
        instead of landing mid-lead."""
        if not hasattr(self, '_leads_scroll'):
            return
        vbar = self._leads_scroll.verticalScrollBar()
        vbar.setPageStep(self._canvas_height)
        vbar.setSingleStep(max(1, self._canvas_height // 10))

    _WHEEL_DEBOUNCE_SEC = 0.12

    def _consume_wheel_notches(self, notches: float):
        """Apply a wheel-scroll step to the time scrollbar, coalescing any
        second wheelEvent() that arrives within _WHEEL_DEBOUNCE_SEC of the
        last one into a no-op. Both ECGStripCanvas.wheelEvent and
        HorizontalOnlyScrollArea.wheelEvent call this instead of touching
        time_scrollbar directly, so a single physical scroll (mouse notch
        or trackpad flick) always moves exactly one notch's worth of time,
        even if the input device reported it as two back-to-back events."""
        import time
        now = time.time()
        if now - self._last_wheel_time < self._WHEEL_DEBOUNCE_SEC:
            return
        self._last_wheel_time = now
        step = -notches
        self.time_scrollbar.setValue(self.time_scrollbar.value() + int(step * 100))

    def _recalc_window(self):
        idx = self.time_tabs.currentIndex() if hasattr(self, 'time_tabs') else 0
        text = self.time_tabs.tabText(idx) if hasattr(self, 'time_tabs') else "Full disc"
        speed_scale = 25.0 / max(1.0, float(self._paper_speed))
        
        if "Full disc" in text:
            self._window_sec = self._BASE_WIN_SEC * speed_scale
        elif "30 Sec" in text:
            self._window_sec = 30.0 * speed_scale
        elif "1 Min" in text:
            self._window_sec = 60.0 * speed_scale
        elif "2 Min" in text:
            self._window_sec = 120.0 * speed_scale
        # elif "5 Min" in text: self._window_sec = 300.0
        # elif "10 Min" in text: self._window_sec = 600.0
        # elif "15 Min" in text: self._window_sec = 900.0
        else:
            self._window_sec = self._BASE_WIN_SEC * speed_scale

    def _step_window(self, direction: int):
        """Left / Right arrow: the strip moved by one whole window frame
        (_window_sec, so Full disc / 30 Sec / 1 Min / 2 Min each by its own
        span) back or on. The scrollbar's range stops it at the ends: the
        last step forward lands on the recording's end even when less than a
        frame is left, the first back on its start."""
        sb = self.time_scrollbar
        sb.setValue(sb.value() + direction * int(round(self._window_sec * 100)))

    def _go_to_time_dialog(self):
        """Go to Time (toolbar): the doctor types a clock time of the
        recording -- the local time "Capture Frame Time" shows -- and OK
        moves the strip there (_go_to_time). The dialog and its rules:
        ask_recording_clock_time (shared with REPLAY's Goto Time since
        2026-12-30); it opens on the frame now on screen."""
        reader = getattr(self._engine, '_reader', None)
        t0 = float(getattr(reader, 'start_time', 0.0) or 0.0)
        dur = float(getattr(self._engine, 'duration_sec', 0.0) or 0.0)
        offset = ask_recording_clock_time(self, t0, dur, float(getattr(self, '_current_start', 0.0) or 0.0))
        if offset is not None:
            self._go_to_time(offset)

    def _go_to_time(self, offset_sec: float):
        """The strip's frame to start at `offset_sec` (s from the recording's
        start) through the time scrollbar, as a drag or an arrow key does --
        so the labels, segments and lead overview follow. Rounded UP to the
        scrollbar's 0.01 s so "Capture Frame Time" starts at the very second
        typed (rounding down could show the second before). Near the end the
        scrollbar's range stops it at the last frame, which still holds that
        time."""
        val = int(math.ceil(max(0.0, float(offset_sec)) * 100.0 - 1e-6))
        self.time_scrollbar.setValue(min(val, self.time_scrollbar.maximum()))

    def _update_scrollbar_range(self):
        total = max(0.0, self._engine.duration_sec - self._window_sec)
        self.time_scrollbar.setRange(0, max(0, int(total * 100)))
        self.time_scrollbar.setSingleStep(100)
        self.time_scrollbar.setPageStep(int(self._window_sec * 100))

    def _build_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        top_bar = QFrame()
        top_bar.setStyleSheet(f"background: {COL_DARK}; border-bottom: 1px solid {COL_GREEN_DRK};")
        top_bar.setFixedHeight(44)
        top_layout = QHBoxLayout(top_bar)
        top_layout.setContentsMargins(14, 4, 14, 4)
        top_layout.setSpacing(12)

        self.lbl_time = QLabel("Time:  00:00:00")
        self.lbl_time.setStyleSheet(f"color: {COL_GREEN}; font-weight: bold; font-size: 15px;")
        top_layout.addWidget(self.lbl_time)

        sep1 = QFrame()
        sep1.setFrameShape(QFrame.VLine)
        sep1.setStyleSheet(f"color: {COL_GREEN_DRK};")
        top_layout.addWidget(sep1)

        # TODO: Selection window option disabled for now
        # lbl_sl = QLabel("Selection window (s):")
        # lbl_sl.setStyleSheet("color: #a0c4e8; font-size: 13px;")
        # top_layout.addWidget(lbl_sl)
        # 
        # self.spin_strip = QSpinBox()
        # self.spin_strip.setRange(1, 60)
        # self.spin_strip.setValue(int(self._strip_length))
        # self.spin_strip.setFixedWidth(58)
        # self.spin_strip.setStyleSheet(f"""
        #     QSpinBox {{
        #         background: #0d1b2a; color: {COL_GREEN};
        #         border: 1px solid {COL_GREEN_DRK}; border-radius: 4px;
        #         padding: 3px 6px; font-size: 13px; font-weight: bold;
        #     }}
        #     QSpinBox::up-button, QSpinBox::down-button {{ width: 16px; background: #162a3a; }}
        # """)
        # self.spin_strip.valueChanged.connect(self._on_strip_length_changed)
        # top_layout.addWidget(self.spin_strip)
        # 
        # sep2 = QFrame()
        # sep2.setFrameShape(QFrame.VLine)
        # sep2.setStyleSheet(f"color: {COL_GREEN_DRK};")
        # top_layout.addWidget(sep2)

        self.time_tabs = QTabBar()
        self.time_tabs.addTab("Full disc")
        self.time_tabs.addTab("30 Sec")
        self.time_tabs.addTab("1 Min")
        self.time_tabs.addTab("2 Min")
        # self.time_tabs.addTab("5 Min")
        # self.time_tabs.addTab("10 Min")
        # self.time_tabs.addTab("15 Min")
        self.time_tabs.setStyleSheet(f"""
            QTabBar::tab {{
                background: #0d1b2a; color: #a0c4e8;
                border: 1px solid {COL_GREEN_DRK};
                padding: 4px 10px;
                border-radius: 4px;
                margin-right: 4px;
                font-size: 13px; font-weight: bold;
            }}
            QTabBar::tab:selected {{
                background: {COL_GREEN_DRK}; color: {COL_GREEN};
            }}
            QTabBar::tab:hover:!selected {{
                background: #162a3a;
            }}
        """)
        self.time_tabs.currentChanged.connect(self._on_time_tab_changed)
        top_layout.addWidget(self.time_tabs)

        top_layout.addStretch()

        # Undo button — left of the Real Time display
        self.btn_undo = QPushButton("↶ Undo")
        self.btn_undo.setEnabled(False)
        self.btn_undo.setStyleSheet(f"""
            QPushButton {{
                background: #0d1b2a; color: {COL_GREEN};
                border: 1px solid {COL_GREEN_DRK}; padding: 4px 12px;
                font-size: 13px; font-weight: bold; border-radius: 4px;
            }}
            QPushButton:hover:enabled {{ background: #162a3a; }}
            QPushButton:disabled {{ color: #4a5a68; border: 1px solid #2a3a48; }}
        """)
        self.btn_undo.clicked.connect(self._undo_last_action)
        top_layout.addWidget(self.btn_undo)

        # Pushes the Undo button away from the Frame Time group on the
        # right, so it sits further left instead of flush against it.
        top_layout.addStretch()

        # Go to Time -- left of the PR / QRS / QT readout (2026-12-10, the
        # user): the doctor types a clock time of the recording (the time
        # "Capture Frame Time" shows) and the strip jumps there
        # (_go_to_time_dialog). Raised like Auto Arrhythmia Detection, but in
        # the toolbar's dark grey with a green edge and a drawn clock icon,
        # so it reads as a button without competing with that green action.
        self.btn_goto_time = QPushButton("  Go to Time")
        self.btn_goto_time.setIcon(_clock_icon(COL_GREEN))
        self.btn_goto_time.setIconSize(QSize(16, 16))
        self.btn_goto_time.setCursor(Qt.PointingHandCursor)
        self.btn_goto_time.setToolTip("Jump the strip to a clock time of the recording")
        self.btn_goto_time.setStyleSheet(f"""
            QPushButton {{
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                    stop:0 #4A4F54, stop:0.5 #3A3E42, stop:1 #2A2D30);
                color: #F2FFF6;
                border: 1px solid #2E9E62; border-bottom: 2px solid #141618;
                padding: 6px 14px 6px 10px; font-size: 13px; font-weight: bold;
                border-radius: 5px;
            }}
            QPushButton:hover:enabled {{
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                    stop:0 #565C62, stop:0.5 #45494E, stop:1 #323538);
                border-color: #55E39B;
            }}
            QPushButton:pressed:enabled {{
                background: #2A2D30; border-bottom: 1px solid #141618;
                padding-top: 7px;
            }}
            QPushButton:disabled {{
                background: #2E2E2E; color: #6a6a6a; border: 1px solid #444444;
            }}
        """)
        self.btn_goto_time.clicked.connect(self._go_to_time_dialog)
        top_layout.addWidget(self.btn_goto_time)

        sep_goto = QFrame()
        sep_goto.setFrameShape(QFrame.VLine)
        sep_goto.setStyleSheet(f"color: {COL_GREEN_DRK};")
        top_layout.addWidget(sep_goto)

        # PR / QRS / QT of the visible frame, updated by
        # _update_pr_qrs_label() below (pqrst_measure).
        self.lbl_pr_qrs = QLabel("PR: --   QRS: --   QT: --")
        self.lbl_pr_qrs.setStyleSheet("color: #FFD966; font-weight: bold; font-size: 13px;")
        self.lbl_pr_qrs.setToolTip(
            "PR interval / QRS duration / QT interval of the visible frame, measured\n"
            "beat by beat. '--' where a value can't be read for the frame's rhythm,\n"
            "the beats disagree, or the frame is noisy / not an ECG."
        )
        top_layout.addWidget(self.lbl_pr_qrs)

        sep_pr_qrs = QFrame()
        sep_pr_qrs.setFrameShape(QFrame.VLine)
        sep_pr_qrs.setStyleSheet(f"color: {COL_GREEN_DRK};")
        top_layout.addWidget(sep_pr_qrs)

        # Auto Arrhythmia Detection — left of the speed/gain readout. Styled
        # as a solid, raised accent button (unlike the flat bordered Undo/
        # label chrome around it) so it visibly reads as a clickable action,
        # not just another status readout.
        self.btn_auto_arrhythmia = QPushButton("⚡ Auto Arrhythmia Detection")
        self.btn_auto_arrhythmia.setCursor(Qt.PointingHandCursor)
        self.btn_auto_arrhythmia.setToolTip(
            "Run rule-based arrhythmia detection and draw the rhythm markings for this recording"
        )
        self.btn_auto_arrhythmia.setStyleSheet(f"""
            QPushButton {{
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                    stop:0 #2FA868, stop:0.5 #1B7A4B, stop:1 #0E4A2E);
                color: #FFFFFF;
                border: 1px solid #55E39B; border-bottom: 2px solid #06200F;
                padding: 5px 16px; font-size: 13px; font-weight: bold;
                border-radius: 5px;
            }}
            QPushButton:hover:enabled {{
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                    stop:0 #3FC97F, stop:0.5 #25945C, stop:1 #125B38);
                border-color: #8CFFC2;
            }}
            QPushButton:pressed:enabled {{
                background: #0E4A2E; border-bottom: 1px solid #06200F;
                padding-top: 6px;
            }}
            QPushButton:disabled {{
                background: #1A2420; color: #6a7a72; border: 1px solid #2a3a30;
            }}
        """)
        self.btn_auto_arrhythmia.clicked.connect(self._run_auto_arrhythmia_detection)
        top_layout.addWidget(self.btn_auto_arrhythmia)

        sep_auto = QFrame()
        sep_auto.setFrameShape(QFrame.VLine)
        sep_auto.setStyleSheet(f"color: {COL_GREEN_DRK};")
        top_layout.addWidget(sep_auto)

        # Wave speed / gain readout — mirrors whatever btn_speed/btn_gain
        # currently show, kept in sync by _update_speed_gain_label() from
        # every place that changes paper speed or gain.
        self.lbl_speed_gain = QLabel()
        self.lbl_speed_gain.setStyleSheet("color: #FFA500; font-weight: bold; font-size: 13px;")
        top_layout.addWidget(self.lbl_speed_gain)

        sep_undo = QFrame()
        sep_undo.setFrameShape(QFrame.VLine)
        sep_undo.setStyleSheet(f"color: {COL_GREEN_DRK};")
        top_layout.addWidget(sep_undo)

        # Real-time display right of time tabs (current view window)
        self.lbl_real_time = QLabel("Frame Time: --:--:--")
        self.lbl_real_time.setStyleSheet(f"color: {COL_GREEN}; font-weight: bold; font-size: 13px;")
        top_layout.addWidget(self.lbl_real_time)
        layout.addWidget(top_bar)
        self._update_speed_gain_label()

        canvas_frame = QFrame()
        canvas_frame.setStyleSheet(f"background: {COL_BLACK};")
        # Assigned immediately, before any child canvas is constructed below.
        # Each per-lead canvas gets installEventFilter(self) as soon as it's
        # built, and Qt can deliver it real events (parent/child-added, etc.)
        # synchronously during that same construction -- eventFilter() reads
        # self._canvas_frame on every call regardless of which widget the
        # event is for, so leaving this assignment for later let those early
        # events hit an AttributeError (caught by Qt/PyQt and logged, not
        # fatal, but still noise on every dialog open).
        self._canvas_frame = canvas_frame
        self.canvas_layout = QVBoxLayout(canvas_frame)
        # Tightened from (4,4,4,4) - reclaim the outer gap so it can go toward
        # per-lead row height instead (see _sync_row_height_to_viewport below).
        self.canvas_layout.setContentsMargins(2, 2, 2, 2)
        self.canvas_layout.setSpacing(0)

        # Shared page-wide grid, created first so it naturally stacks behind
        # every lead row added below (siblings paint in creation order unless
        # explicitly raised/lowered). Geometry is kept in sync with
        # canvas_frame in eventFilter()'s Resize handling.
        self._grid_background = PageGridBackground(canvas_frame)
        self._grid_background.setGeometry(canvas_frame.rect())

        self._canvases = []
        all_leads = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
        self._canvas_height = self._FALLBACK_CANVAS_HEIGHT

        def _build_lead_row(lead, row_parent):
            """One label+canvas row. Returns (QHBoxLayout, canvas)."""
            row = QHBoxLayout()
            row.setContentsMargins(0, 0, 0, 0)
            # Tightened from 4 - small reclaim from the label/canvas gap too.
            row.setSpacing(3)

            lbl = QLabel(lead)
            lbl.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            lbl.setStyleSheet(
                f"color: {COL_GREEN}; font-weight: bold; font-size: 14px;"
                f" background: #0a0f18; border-right: 1px solid {COL_GREEN_DRK};"
                f" padding-right: 4px;"
            )
            lbl.setFixedWidth(44)
            self._lead_labels.append(lbl)

            canvas = ECGStripCanvas(row_parent, height=self._canvas_height, color=COL_GREEN, lead_name=lead, show_annotations=(lead == "I"), draw_background=False)
            canvas.set_paper_speed(25)
            canvas.set_gain(self._gain)
            canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

            # Install event filter on each canvas to catch mouse clicks
            canvas.installEventFilter(self)

            row.addWidget(lbl)
            row.addWidget(canvas, 1)
            return row, canvas

        # All 12 leads are one continuous vertical list inside a single
        # scroll area -- not split into a fixed block plus a separate V1-V6
        # box. The box fills the whole available page height (whatever that
        # is on this screen/window size), so however many full rows fit show
        # at once with no blank leftover space, and the vertical scrollbar
        # reveals whichever leads don't fit by scrolling the whole list, one
        # lead at a time, exactly like any normal scrollable list (earlier
        # leads scroll off the top as later ones enter from the bottom).
        self._leads_scroll = HorizontalOnlyScrollArea(canvas_frame)
        self._leads_scroll.setFrameShape(QFrame.NoFrame)
        # True so the content widget's WIDTH always tracks the viewport
        # (matches whatever Lead I's canvas width would otherwise be, which
        # the ruler/segment-overlay pixel<->time math is anchored to).
        self._leads_scroll.setWidgetResizable(True)
        self._leads_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self._leads_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOn)
        self._leads_scroll.setStyleSheet(f"""
            QScrollArea {{ background: transparent; border: none; }}
            QScrollBar:vertical {{
                background: #16233A; width: 16px; border: 1px solid #2A4268; border-radius: 8px; margin: 0;
            }}
            QScrollBar::handle:vertical {{
                background: #3B8EF0; min-height: 40px; border-radius: 6px; margin: 2px;
            }}
            QScrollBar::handle:vertical:hover {{ background: #6AAEFF; }}
            QScrollBar::handle:vertical:pressed {{ background: #9CC7FF; }}
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }}
        """)
        self._leads_scroll.viewport().setStyleSheet("background: transparent;")

        self._leads_content = QWidget()
        self._leads_content.setStyleSheet("background: transparent;")
        leads_content_layout = QVBoxLayout(self._leads_content)
        leads_content_layout.setContentsMargins(0, 0, 0, 0)
        leads_content_layout.setSpacing(0)

        for lead in all_leads:
            row, canvas = _build_lead_row(lead, self._leads_content)
            leads_content_layout.addLayout(row)
            self._canvases.append(canvas)

        self._leads_scroll.setWidget(self._leads_content)
        # Stretch factor 1 -- the box fills all of canvas_frame's available
        # height, so it uses the full page instead of leaving space unused.
        self.canvas_layout.addWidget(self._leads_scroll, 1)
        self._sync_leads_scrollbar()

        # TODO: Selection box overlay disabled for now
        # self.overlay = FullDisclosureOverlay(canvas_frame)
        # self.overlay.set_strip_length(self._strip_length)
        # self.overlay.on_selection_made = self._on_selection
        # self.overlay.double_clicked.connect(self._on_overlay_double_clicked)
        # # Enable mouse on overlay initially
        # self.overlay.set_mouse_enabled(True)
        
        # Add vertical line overlay for click tracking (spans all leads continuously)
        self._vertical_line_overlay = VerticalLineOverlay(canvas_frame)
        self._vertical_line_overlay.setGeometry(canvas_frame.rect())
        self._vertical_line_overlay.raise_()  # Make sure it's on top
        self._vertical_line_overlay.show()
        self._clicked_vertical_line_x = None  # Track clicked X position
        
        # Add segment overlay for segment selection mode (sits above vertical line overlay)
        self._segment_overlay = SegmentOverlay(canvas_frame)
        self._segment_overlay.setGeometry(canvas_frame.rect())
        self._segment_overlay.raise_()
        self._segment_overlay.show()

        # Report strips added with Add Event: dashed boxes over the strips,
        # right-click Edit / Delete, Undo (all in report_strips.py).
        try:
            from .report_strips import ReportStripController
        except ImportError:
            from ecg.holter.report_strips import ReportStripController
        try:
            self._report_strips = ReportStripController(self, canvas_frame)
        except Exception as e:
            print(f"[Full Disclosure] Report strips unavailable: {e}")
            self._report_strips = None
        
        # Install event filter BEFORE adding canvas_frame to layout
        # (self._canvas_frame was already assigned up top, before any child
        # canvas was built)
        canvas_frame.installEventFilter(self)
        layout.addWidget(canvas_frame, 1)


        self.time_scrollbar = QScrollBar(Qt.Horizontal)
        self.time_scrollbar.setFixedHeight(18)
        # QScrollBar::left-arrow/right-arrow don't honor the usual CSS
        # border-triangle trick (confirmed: it renders as a plain filled
        # square, not a triangle, unlike QComboBox::down-arrow elsewhere in
        # this app) -- use real arrow image assets instead, same as
        # analysis_window.py's combo-box dropdown arrow.
        _assets_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..', 'assets'))
        _arrow_left = os.path.join(_assets_dir, 'scrollbar_arrow_left.png').replace('\\', '/')
        _arrow_right = os.path.join(_assets_dir, 'scrollbar_arrow_right.png').replace('\\', '/')
        # The arrow buttons (add-line / sub-line) set their height here as
        # well as their width: the Holter main window, this dialog's parent,
        # styles every scrollbar under it with
        # "QScrollBar::add-line, QScrollBar::sub-line { width: 0; height: 0; }"
        # (holter_helpers._global_style). With only a width here, that
        # inherited height 0 made both buttons 20 x 0 px -- the left / right
        # arrows were gone from the strip's scrollbar.
        self.time_scrollbar.setStyleSheet(f"""
            QScrollBar:horizontal {{
                background: #16233A; height: 18px; border: 1px solid #2A4268; border-radius: 9px; margin: 0 20px;
            }}
            QScrollBar::handle:horizontal {{
                background: #3B8EF0; min-width: 40px; border-radius: 6px; margin: 2px;
            }}
            QScrollBar::handle:horizontal:hover {{ background: #6AAEFF; }}
            QScrollBar::handle:horizontal:pressed {{ background: #9CC7FF; }}
            QScrollBar::add-line:horizontal {{
                background: #E8EEF4; width: 20px; height: 18px; border-radius: 3px;
                subcontrol-position: right; subcontrol-origin: margin;
            }}
            QScrollBar::sub-line:horizontal {{
                background: #E8EEF4; width: 20px; height: 18px; border-radius: 3px;
                subcontrol-position: left; subcontrol-origin: margin;
            }}
            QScrollBar::add-line:horizontal:hover, QScrollBar::sub-line:horizontal:hover {{
                background: #FFFFFF;
            }}
            QScrollBar::left-arrow:horizontal {{
                image: url({_arrow_left}); width: 10px; height: 10px;
            }}
            QScrollBar::right-arrow:horizontal {{
                image: url({_arrow_right}); width: 10px; height: 10px;
            }}
        """)
        self._update_scrollbar_range()
        self.time_scrollbar.valueChanged.connect(self._on_scrollbar_moved)
        self.time_scrollbar.sliderPressed.connect(self._on_scrollbar_pressed)
        self.time_scrollbar.sliderReleased.connect(self._on_scrollbar_released)
        # Left / Right arrow: one whole window frame back / on (the Full disc /
        # 30 Sec / 1 Min / 2 Min window on screen, _window_sec; 2026-12-09,
        # the user). Shortcuts, not keyPressEvent: a clicked button keeps the
        # focus and would take the arrow first. A text box with focus still
        # gets its own arrows (it claims them before a shortcut).
        from PyQt5.QtWidgets import QShortcut
        from PyQt5.QtGui import QKeySequence
        for key, d in ((Qt.Key_Left, -1), (Qt.Key_Right, 1)):
            sc = QShortcut(QKeySequence(key), self)
            sc.setContext(Qt.WindowShortcut)
            sc.activated.connect(lambda d=d: self._step_window(d))

        # Lead II overview strip above the time scrollbar (LeadOverviewStrip):
        # its click / drag / wheel go through the scrollbar's own handlers.
        self._overview_strip = LeadOverviewStrip(self)
        self._overview_strip.set_source(self._reader, getattr(self._reader, 'start_time', None))
        self._overview_strip.on_press = self._on_scrollbar_pressed
        self._overview_strip.on_seek = lambda s: self.time_scrollbar.setValue(int(round(s * 100)))
        self._overview_strip.on_release = self._on_scrollbar_released
        self._overview_strip.on_wheel = self._consume_wheel_notches
        # its wave through the lead II strip's own display filter and settings
        self._overview_strip.set_filter_source(
            lambda: next((c for c in self._canvases if getattr(c, 'lead_name', '') == 'II'), None))
        layout.addWidget(self._overview_strip)
        layout.addWidget(self.time_scrollbar)

        bot_bar = QFrame()
        bot_bar.setStyleSheet("""
            QFrame {
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                    stop:0 #202B38, stop:0.5 #111A25, stop:1 #080D14);
                border-top: 1px solid #315783;
            }
        """)
        bot_bar.setFixedHeight(40)
        bot_layout = QHBoxLayout(bot_bar)
        bot_layout.setContentsMargins(14, 5, 14, 5)
        bot_layout.setSpacing(8)

        def _tool_btn(text):
            b = QPushButton(text)
            b.setStyleSheet(f"""
                QPushButton {{
                    background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                        stop:0 #394B60, stop:0.5 #213044, stop:1 #101A28);
                    color: #FFFFFF; border: 1px solid #59738F;
                    border-bottom: 2px solid #080D14; padding: 5px 14px;
                    font-size: 12px; font-weight: bold; border-radius: 5px;
                }}
                QPushButton:hover {{ background: #45627F; border-color: #8FB7DD; }}
            """)
            return b

        self.btn_gain  = _tool_btn(f"Gain: {self._gain_label}")
        self.btn_speed = _tool_btn(f"Speed: {self._paper_speed}mm/s")
        self.btn_gain.clicked.connect(self._cycle_gain)
        self.btn_speed.clicked.connect(self._cycle_speed)
        bot_layout.addWidget(self.btn_gain)
        bot_layout.addWidget(self.btn_speed)

        sep_tools = QFrame()
        sep_tools.setFrameShape(QFrame.VLine)
        sep_tools.setStyleSheet(f"color: {COL_GREEN_DRK};")
        bot_layout.addWidget(sep_tools)

        def _tool_toggle_btn(text, tool_id):
            b = QPushButton(text)
            b.setCheckable(True)
            b.setStyleSheet(f"""
                QPushButton {{
                    background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                        stop:0 #394B60, stop:0.5 #213044, stop:1 #101A28);
                    color: #FFFFFF; border: 1px solid #59738F;
                    border-bottom: 2px solid #080D14; padding: 5px 14px;
                    font-size: 12px; font-weight: bold; border-radius: 5px;
                }}
                QPushButton:checked {{
                    background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                        stop:0 #1B8A5A, stop:1 #0B4B35);
                    color: #FFFFFF; border: 1px solid #55E39B;
                }}
                QPushButton:hover:!checked {{ background: #45627F; border-color: #8FB7DD; }}
            """)
            b.clicked.connect(lambda checked, t=tool_id, btn=b: self._set_tool_mode(t, btn))
            return b

        self.btn_ruler   = _tool_toggle_btn("Measuring Ruler",  TOOL_RULER)
        self.btn_caliper = _tool_toggle_btn("Parallel Ruler",   TOOL_CALIPER)
        self.btn_magnify = _tool_toggle_btn("Magnifying Glass", TOOL_MAGNIFY)
        bot_layout.addWidget(self.btn_ruler)
        bot_layout.addWidget(self.btn_caliper)
        bot_layout.addWidget(self.btn_magnify)

        # --- Beat Selection mode dropdown (Parallel / Segment) ---
        from PyQt5.QtWidgets import QMenu
        from PyQt5.QtCore import QPoint
        self.btn_sel_mode = QPushButton("▲ Parallel Sel.")
        self.btn_sel_mode.setStyleSheet(f"""
            QPushButton {{
                background: #0d1b2a; color: #a0c4e8;
                border: 1px solid {COL_GREEN_DRK}; padding: 5px 14px;
                font-size: 13px; font-weight: bold; border-radius: 4px;
            }}
            QPushButton:hover {{ background: #162a3a; color: {COL_GREEN}; }}
        """)
        def _show_sel_mode_menu():
            menu = QMenu(self)
            menu.setStyleSheet(f"""
                QMenu {{
                    background-color: {COL_DARK}; color: #a0c4e8;
                    border: 1px solid {COL_GREEN_DRK};
                    font-size: 13px; font-weight: bold;
                }}
                QMenu::item:selected {{ background-color: {COL_GREEN_DRK}; color: {COL_GREEN}; }}
                QMenu::item {{ padding: 6px 20px; }}
            """)
            act_parallel_single = menu.addAction("✔ Parallel single beat selection" if self._selection_mode == 'parallel_single' else "  Parallel single beat selection")
            act_parallel_multi = menu.addAction("✔ Parallel multiple beat selection" if self._selection_mode == 'parallel_multi' else "  Parallel multiple beat selection")
            act_segment  = menu.addAction("✔ Segment Selection"  if self._selection_mode == 'segment'  else "  Segment Selection")
            act_parallel_single.triggered.connect(lambda: self._switch_selection_mode('parallel_single'))
            act_parallel_multi.triggered.connect(lambda: self._switch_selection_mode('parallel_multi'))
            act_segment.triggered.connect(lambda:  self._switch_selection_mode('segment'))
            btn_pos = self.btn_sel_mode.mapToGlobal(QPoint(0, 0))
            menu_h  = menu.sizeHint().height()
            menu.exec_(QPoint(btn_pos.x(), btn_pos.y() - menu_h))
        self.btn_sel_mode.clicked.connect(_show_sel_mode_menu)
        bot_layout.addWidget(self.btn_sel_mode)

        # --- Display mode dropdown (Dark Mode / Graph Mode) ---
        # TODO: Testing display mode toggle button & dropdown (Dark Mode / Graph Mode)
        self.btn_display_mode = QPushButton("▲ Dark Mode")
        self.btn_display_mode.setStyleSheet(f"""
            QPushButton {{
                background: #0d1b2a; color: #a0c4e8;
                border: 1px solid {COL_GREEN_DRK}; padding: 5px 14px;
                font-size: 13px; font-weight: bold; border-radius: 4px;
            }}
            QPushButton:hover {{ background: #162a3a; color: {COL_GREEN}; }}
        """)
        def _show_display_mode_menu():
            menu = QMenu(self)
            menu.setStyleSheet(f"""
                QMenu {{
                    background-color: {COL_DARK}; color: #a0c4e8;
                    border: 1px solid {COL_GREEN_DRK};
                    font-size: 13px; font-weight: bold;
                }}
                QMenu::item:selected {{ background-color: {COL_GREEN_DRK}; color: {COL_GREEN}; }}
                QMenu::item {{ padding: 6px 20px; }}
            """)
            act_dark = menu.addAction("✔ Dark Mode" if self._display_theme_mode == 'dark' else "  Dark Mode")
            act_graph = menu.addAction("✔ Graph Mode" if self._display_theme_mode == 'graph' else "  Graph Mode")
            act_dark.triggered.connect(lambda: self._switch_display_theme('dark'))
            act_graph.triggered.connect(lambda: self._switch_display_theme('graph'))
            btn_pos = self.btn_display_mode.mapToGlobal(QPoint(0, 0))
            menu_h  = menu.sizeHint().height()
            menu.exec_(QPoint(btn_pos.x(), btn_pos.y() - menu_h))
        self.btn_display_mode.clicked.connect(_show_display_mode_menu)
        bot_layout.addWidget(self.btn_display_mode)

        # "Add Event(space)": the REPLAY tab's EVENTS button, moved here
        # (2026-12-08, the user) -- the same Add Event popup
        # (HolterToolHandlers.handle_add_event), its strip start time the
        # strip on screen.
        self.btn_add_event = _tool_btn("Add Event(space)")
        self.btn_add_event.clicked.connect(lambda _=False: HolterToolHandlers.handle_add_event(self))
        bot_layout.addWidget(self.btn_add_event)

        # Lead-off indicator left of the Arrhythmia label: the leads whose
        # electrode was off anywhere in the visible window ("Lead off: V4",
        # "Lead off: All leads"), empty when every lead is connected. Filled
        # by _update_lead_off_label from the background lead-off scan
        # (lead_off_detection.py).
        self.lbl_lead_off = QLabel("")
        self.lbl_lead_off.setStyleSheet("color: #ffb347; font-weight: bold; font-size: 12px; padding-right: 12px;")
        # Arrhythmia indicator left of Recording label
        self.lbl_arrhythmia = QLabel("")
        self.lbl_arrhythmia.setStyleSheet("color: #ff6b6b; font-weight: bold; font-size: 12px;")
        bot_layout.addStretch()
        bot_layout.addWidget(self.lbl_lead_off)
        bot_layout.addWidget(self.lbl_arrhythmia)
        
        # Total Recorded Time (right after arrhythmia label)
        self.lbl_total_recorded_time = QLabel("Recording: --:--:-- - --:--:--")
        self.lbl_total_recorded_time.setStyleSheet(f"color: {COL_GREEN}; font-weight: bold; font-size: 12px;")
        bot_layout.addWidget(self.lbl_total_recorded_time)
        layout.addWidget(bot_bar)

    def _update_recording_time_label(self):
        """Update the total recorded time label (bottom bar, next to arrhythmia)."""
        if hasattr(self._engine, '_reader') and hasattr(self._engine._reader, 'start_time'):
            try:
                start_timestamp = self._engine._reader.start_time
                end_timestamp = start_timestamp + self._engine.duration_sec
                start_real = datetime.fromtimestamp(start_timestamp)
                end_real = datetime.fromtimestamp(end_timestamp)
                self.lbl_total_recorded_time.setText(f"Recording: {start_real.strftime('%H:%M:%S')} - {end_real.strftime('%H:%M:%S')}")
            except Exception as e:
                print(f"[Full Disclosure] Error updating total recorded time label: {e}")

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, "_magnifier_overlay") and self._magnifier_overlay is not None:
            self._magnifier_overlay.setGeometry(self.rect())

    def set_magnifier_focus(self, source_widget, payload: dict, focus_pos):
        """Called by ECGStripCanvas when magnify tool is active."""
        if hasattr(self, "_magnifier_overlay") and self._magnifier_overlay is not None:
            self._magnifier_overlay.setGeometry(self.rect())
            self._magnifier_overlay.set_focus(source_widget, payload, focus_pos)

    def clear_magnifier_focus(self, source_widget=None):
        """Clear the shared magnifier overlay."""
        if hasattr(self, "_magnifier_overlay") and self._magnifier_overlay is not None:
            self._magnifier_overlay.clear_focus(source_widget)

    def eventFilter(self, obj, event):
        # Handle resize events for canvas_frame — keep both overlays in sync
        if obj == self._canvas_frame and event.type() == QEvent.Resize:
            if hasattr(self, '_grid_background'):
                self._grid_background.setGeometry(obj.rect())
                self._grid_background.lower()
            self._sync_row_height_to_viewport()
            if hasattr(self, '_vertical_line_overlay'):
                self._vertical_line_overlay.setGeometry(obj.rect())
            if hasattr(self, '_segment_overlay'):
                self._segment_overlay.setGeometry(obj.rect())
                # IMPORTANT: resizing the overlay only changes its bounding box —
                # each segment's cached pixel start_x/end_x still reflects whatever
                # canvas width was in effect when it was last computed. If the
                # canvas frame was still being laid out (e.g. right after the
                # dialog opens and finishes maximizing), those pixel positions
                # are stale and the segment renders in the wrong place (often
                # off-screen/invisible). Recompute them against the *current*
                # canvas width every time a resize happens so segments always
                # line up, on first open and on every subsequent resize.
                self._refresh_segment_overlay()
            if getattr(self, '_report_strips', None) is not None:
                self._report_strips.sync_overlay()

        # Only process mouse events from canvas_frame and canvases, NOT from other widgets
        is_canvas_event = (obj == self._canvas_frame or obj in self._canvases)
        if not is_canvas_event:
            return super().eventFilter(obj, event)
        
        # ----------------------------------------------------------------
        # SEGMENT LABEL (auto or manual): its small arrow opens the relabel
        # menu; hovering the label shows its times and who set the label
        # (and, for an auto one, whether a doctor changed it). Hit-tested
        # against where the overlay last drew them (the overlay itself lets
        # the mouse through to the strips).
        # ----------------------------------------------------------------
        if event.type() in (QEvent.MouseButtonPress, QEvent.ToolTip) and hasattr(self, '_segment_overlay'):
            pos = obj.mapTo(self._canvas_frame, event.pos()) if obj in self._canvases else event.pos()
            hit = self._auto_label_hit(pos)
            if event.type() == QEvent.MouseButtonPress:
                if hit is not None and event.button() == Qt.LeftButton and hit['arrow_rect'].contains(pos):
                    self._show_relabel_menu(hit['seg'], event.globalPos())
                    return True
            else:
                from PyQt5.QtWidgets import QToolTip
                if hit is not None:
                    QToolTip.showText(event.globalPos(), self._auto_segment_tooltip(hit['seg']), obj)
                    return True
                QToolTip.hideText()

        # ----------------------------------------------------------------
        # RIGHT CLICK
        # ----------------------------------------------------------------
        if event.type() == QEvent.MouseButtonPress and event.button() == Qt.RightButton:
            if obj in self._canvases:
                click_x = obj.mapTo(self._canvas_frame, event.pos()).x()
            else:
                click_x = event.pos().x()
            
            # Convert click_x (global pixel) to seconds to match segments
            click_sec = 0.0
            ref = self._canvases[0] if self._canvases else None
            if ref and hasattr(ref, '_start_sec') and hasattr(ref, '_data') and hasattr(ref, '_fs'):
                from PyQt5.QtCore import QPoint
                w = ref.width()
                data_len = len(ref._data)
                if w > 0 and data_len > 0:
                    ref_end_sec = ref._start_sec + data_len / ref._fs
                    click_x_local = ref.mapFrom(self._canvas_frame, QPoint(int(click_x), 0)).x()
                    click_x_local = max(0, min(w, click_x_local))
                    click_sec = ref._start_sec + (click_x_local / w) * (ref_end_sec - ref._start_sec)

            # Check if clicked inside an existing segment (manual or auto)
            clicked_segment = None
            if hasattr(self, '_segment_annotations'):
                for seg in self._segment_annotations:
                    s_sec = min(seg['start_sec'], seg['end_sec'])
                    e_sec = max(seg['start_sec'], seg['end_sec'])
                    if s_sec <= click_sec <= e_sec:
                        clicked_segment = seg
                        break

            # If no manual segment found, check if clicked inside an auto-detected segment
            if clicked_segment is None and hasattr(self, '_segment_overlay') and getattr(self, '_auto_marking_visible', False):
                for seg in getattr(self._segment_overlay, '_segments', []):
                    if seg.get('auto'):
                        s_sec = min(seg.get('start_sec', 0.0), seg.get('end_sec', 0.0))
                        e_sec = max(seg.get('start_sec', 0.0), seg.get('end_sec', 0.0))
                        if s_sec <= click_sec <= e_sec:
                            clicked_segment = seg
                            break

            # An added report strip under the click (its dashed box):
            # "Edit strip" / "Delete strip" in the menu (report_strips.py).
            clicked_strip = None
            if getattr(self, '_report_strips', None) is not None:
                clicked_strip = self._report_strips.strip_at_sec(click_sec)

            if self._selection_mode == 'segment':
                if clicked_segment is None and clicked_strip is not None and self._pending_segment is None:
                    self._report_strips.show_strip_menu(clicked_strip, event.globalPos(), f"""
                        QMenu {{
                            background-color: {COL_DARK};
                            color: {COL_WHITE};
                            border: 1px solid {COL_GRID_MAJOR};
                            font-size: 13px; font-weight: bold;
                        }}
                        QMenu::item:selected {{ background-color: {COL_GRID_MAJOR}; }}
                        QMenu::item {{ padding: 6px 20px; }}
                    """)
                elif clicked_segment is not None:
                    # Show segment deletion menu
                    from PyQt5.QtWidgets import QMenu, QAction
                    menu = QMenu(self)
                    menu.setStyleSheet(f"""
                        QMenu {{
                            background-color: {COL_DARK};
                            color: {COL_WHITE};
                            border: 1px solid {COL_GRID_MAJOR};
                            font-size: 13px; font-weight: bold;
                        }}
                        QMenu::item:selected {{ background-color: {COL_GRID_MAJOR}; }}
                        QMenu::item {{ padding: 6px 20px; }}
                    """)
                    del_act = QAction("Delete segment", self)
                    del_act.triggered.connect(lambda: self._delete_segment(clicked_segment))
                    menu.addAction(del_act)
                    if clicked_strip is not None:
                        menu.addSeparator()
                        self._report_strips.add_menu_actions(menu, clicked_strip)
                    menu.exec_(event.globalPos())
                else:
                    # In segment mode: show labeling menu for pending segment
                    self._show_segment_context_menu(event.globalPos())
            else:
                # In parallel mode (single or multi): original beat-level context menu with segment option if on a segment
                self._show_beat_context_menu(click_x, event.globalPos(), clicked_segment=clicked_segment,
                                             clicked_strip=clicked_strip)
            return True  # Consume the event


        # Let canvas handle left click/drag if a measurement tool is active
        if self._active_tool != TOOL_SELECT:
            return super().eventFilter(obj, event)


        # ----------------------------------------------------------------
        # SEGMENT SELECTION MODE — left button press / move / release
        # ----------------------------------------------------------------
        if self._selection_mode == 'segment':
            if event.type() == QEvent.MouseButtonPress and event.button() == Qt.LeftButton:
                if obj in self._canvases:
                    raw_x = obj.mapTo(self._canvas_frame, event.pos()).x()
                else:
                    raw_x = event.pos().x()
                self._seg_start_x  = raw_x
                self._seg_end_x    = raw_x
                self._seg_dragging = False
                self._pending_segment = None
                if hasattr(self, '_segment_overlay'):
                    self._segment_overlay.set_drag(raw_x, raw_x)
                return True

            elif event.type() == QEvent.MouseMove:
                if self._seg_start_x is not None:
                    if obj in self._canvases:
                        raw_x = obj.mapTo(self._canvas_frame, event.pos()).x()
                    else:
                        raw_x = event.pos().x()
                    if not self._seg_dragging and abs(raw_x - self._seg_start_x) > 4:
                        self._seg_dragging = True
                    if self._seg_dragging:
                        self._seg_end_x = raw_x
                        if hasattr(self, '_segment_overlay'):
                            self._segment_overlay.set_drag(self._seg_start_x, raw_x)
                return True

            elif event.type() == QEvent.MouseButtonRelease and event.button() == Qt.LeftButton:
                if self._seg_start_x is not None and self._seg_dragging:
                    if obj in self._canvases:
                        raw_x = obj.mapTo(self._canvas_frame, event.pos()).x()
                    else:
                        raw_x = event.pos().x()
                    self._seg_end_x = raw_x
                    
                    # Convert pixel X → seconds using any canvas as reference
                    ref = self._canvases[0] if self._canvases else None
                    start_sec = end_sec = 0.0
                    if ref and hasattr(ref, '_start_sec') and hasattr(ref, '_data') and hasattr(ref, '_fs'):
                        from PyQt5.QtCore import QPoint
                        w = ref.width()
                        data_len = len(ref._data)
                        if w > 0 and data_len > 0:
                            ref_end_sec = ref._start_sec + data_len / ref._fs
                            sx_local = ref.mapFrom(self._canvas_frame, QPoint(int(min(self._seg_start_x, raw_x)), 0)).x()
                            ex_local = ref.mapFrom(self._canvas_frame, QPoint(int(max(self._seg_start_x, raw_x)), 0)).x()
                            sx_local = max(0, min(w, sx_local))
                            ex_local = max(0, min(w, ex_local))
                            span = ref_end_sec - ref._start_sec
                            start_sec = ref._start_sec + (sx_local / w) * span
                            end_sec   = ref._start_sec + (ex_local / w) * span
                    
                    self._pending_segment = {
                        'start_sec': start_sec, 'end_sec': end_sec,
                        'start_x': int(min(self._seg_start_x, raw_x)),
                        'end_x':   int(max(self._seg_start_x, raw_x)),
                    }
                self._seg_start_x  = None
                self._seg_dragging = False
                return True

            return super().eventFilter(obj, event)

        # ----------------------------------------------------------------
        # PARALLEL SELECTION MODE — existing beat-snap yellow-line logic
        # ----------------------------------------------------------------
        elif event.type() == QEvent.MouseButtonPress and event.button() == Qt.LeftButton:
            if obj == self._canvas_frame or obj in self._canvases:
                if obj in self._canvases:
                    click_pos_local = event.pos()
                    click_pos_global = obj.mapTo(self._canvas_frame, click_pos_local)
                    click_x = click_pos_global.x()
                else:
                    click_x = event.pos().x()
                
                # Parallel multi mode: every fresh click resets line1 to click
                # position and clears line2 (line2 will follow on drag).
                if self._selection_mode == 'parallel_multi':
                    self._multi_line1_x = click_x
                    self._multi_line2_x = None
                    self._drag_start_x = click_x
                    self._drag_current_x = click_x
                    self._is_dragging = False
                    if hasattr(self, '_vertical_line_overlay'):
                        self._vertical_line_overlay.set_line_positions([click_x])
                    return True
                
                self._drag_start_x = click_x
                self._drag_current_x = click_x
                self._is_dragging = False
                self._clicked_vertical_line_x = click_x
                
                # Parallel multi mode: two vertical lines
                if self._selection_mode == 'parallel_multi':
                    self._multi_line1_x = click_x
                    self._multi_line2_x = click_x  # Initially same position
                    if hasattr(self, '_vertical_line_overlay'):
                        self._vertical_line_overlay.set_line_positions([click_x])
                else:
                    # Parallel single mode: single line
                    if hasattr(self, '_vertical_line_overlay'):
                        self._vertical_line_overlay.set_line_position(click_x)
                
                lead_i_canvas = None
                for c in self._canvases:
                    if c.lead_name == 'I':
                        lead_i_canvas = c
                        break
                
                clicked_timestamp = None
                clicked_label = None
                if lead_i_canvas:
                    from PyQt5.QtCore import QPoint
                    click_x_local = lead_i_canvas.mapFrom(self._canvas_frame, QPoint(click_x, 0)).x()
                    click_x_local = max(0, min(lead_i_canvas.width(), click_x_local))
                    lead_i_canvas._check_and_store_clicked_beat(click_x_local)
                    clicked_timestamp = lead_i_canvas._clicked_beat_timestamp
                    clicked_label = lead_i_canvas._clicked_beat_label
                
                self._drag_start_timestamp = clicked_timestamp
                
                for canvas in self._canvases:
                    if clicked_timestamp is not None:
                        if lead_i_canvas and hasattr(lead_i_canvas, '_clicked_beat_x_pos'):
                            canvas._clicked_beat_x_pos = lead_i_canvas._clicked_beat_x_pos
                        else:
                            canvas._clicked_beat_x_pos = click_x
                        canvas._clicked_beat_timestamp = clicked_timestamp
                        canvas._clicked_beat_label = clicked_label
                        canvas._selected_beats = [clicked_timestamp] if clicked_timestamp else []
                    else:
                        canvas._clicked_beat_x_pos = None
                        canvas._clicked_beat_timestamp = None
                        canvas._clicked_beat_label = None
                        canvas._selected_beats = []
                    canvas.update()
                
                if hasattr(self, '_vertical_line_overlay'):
                    if self._selection_mode == 'parallel_multi':
                        # For multi mode, show both lines if they're different
                        line_positions = []
                        if self._multi_line1_x is not None:
                            line_positions.append(self._multi_line1_x)
                        if self._multi_line2_x is not None and self._multi_line2_x != self._multi_line1_x:
                            line_positions.append(self._multi_line2_x)
                        self._vertical_line_overlay.set_line_positions(line_positions)
                    else:
                        # Single mode behavior
                        if clicked_timestamp is not None and lead_i_canvas and hasattr(lead_i_canvas, '_clicked_beat_x_pos') and lead_i_canvas._clicked_beat_x_pos is not None:
                            from PyQt5.QtCore import QPoint
                            beat_x_global = lead_i_canvas.mapTo(self._canvas_frame, QPoint(lead_i_canvas._clicked_beat_x_pos, 0)).x()
                            self._vertical_line_overlay.set_line_position(beat_x_global)
                        else:
                            self._vertical_line_overlay.set_line_position(click_x)
                
                return True
        
        elif event.type() == QEvent.MouseMove:
            if hasattr(self, '_drag_start_x') and self._drag_start_x is not None and is_canvas_event:
                # Parallel multi mode: line2 follows mouse during drag
                if self._selection_mode == 'parallel_multi':
                    if self._drag_start_x is not None:
                        if obj in self._canvases:
                            drag_x = obj.mapTo(self._canvas_frame, event.pos()).x()
                        else:
                            drag_x = event.pos().x()
                        self._multi_line2_x = drag_x
                        if hasattr(self, '_vertical_line_overlay'):
                            line_positions = [self._multi_line1_x] if self._multi_line1_x is not None else []
                            if self._multi_line2_x is not None and self._multi_line2_x != self._multi_line1_x:
                                line_positions.append(self._multi_line2_x)
                            self._vertical_line_overlay.set_line_positions(line_positions)
                    return True
                
                # Parallel single mode: disable drag behavior
                if self._selection_mode == 'parallel_single':
                    return True
                
                # Segment mode: allow drag
                if self._selection_mode == 'segment':
                    if obj in self._canvases:
                        drag_pos_global = obj.mapTo(self._canvas_frame, event.pos())
                        drag_x = drag_pos_global.x()
                    else:
                        drag_x = event.pos().x()
                    
                    if not self._is_dragging and abs(drag_x - self._drag_start_x) > 5:
                        self._is_dragging = True
                    
                    if self._is_dragging:
                        self._drag_current_x = drag_x
                        start_x = min(self._drag_start_x, drag_x)
                        end_x   = max(self._drag_start_x, drag_x)
                        
                        self._seg_end_x = end_x
                        if hasattr(self, '_segment_overlay'):
                            self._segment_overlay.update()
                        return True
        
        elif event.type() == QEvent.MouseButtonRelease and event.button() == Qt.LeftButton:
            if hasattr(self, '_drag_start_x') and is_canvas_event:
                # Both parallel_multi and parallel_single: clear drag state.
                # For multi mode the two line positions (_multi_line1_x / _multi_line2_x)
                # are intentionally preserved so they stay visible on screen.
                self._drag_start_x   = None
                self._drag_current_x = None
                self._is_dragging    = False
                return True
                
        return super().eventFilter(obj, event)

    # TODO: Strip length change handler disabled for now
    # def _on_strip_length_changed(self, val):
    #     self._strip_length = float(val)
    #     self.overlay.set_strip_length(self._strip_length)

    def _update_speed_gain_label(self):
        """Keep the top-bar wave speed/gain readout in sync with btn_speed/btn_gain."""
        speed = self._paper_speed
        speed_str = f"{int(speed)}" if float(speed).is_integer() else f"{speed}"
        self.lbl_speed_gain.setText(f"{speed_str}mm/s {self._gain_label}")

    def _cycle_gain(self):
        multipliers = [g[0] for g in self._GAIN_STEPS]
        try:
            idx = multipliers.index(self._gain)
        except ValueError:
            idx = 0
        next_step = self._GAIN_STEPS[(idx + 1) % len(self._GAIN_STEPS)]
        self._gain, self._gain_label = next_step
        self.btn_gain.setText(f"Gain: {self._gain_label}")
        self._update_speed_gain_label()
        # Gain changes only the waveform amplitude; keep the existing row
        # layout unchanged.
        for c in self._canvases:
            c.set_gain(self._gain)
            c.update()  # Force repaint with new gain
        # Restore selection box when gain is changed
        self._deactivate_tools()

    def apply_record_settings(self, settings: dict):
        """Apply lead gains and invert from Record Settings to all Full Disclosure canvases.
        
        Since Full Disclosure shows all 12 leads at a uniform gain, we derive
        the gain from the 'All' uniform value if consistent, otherwise use Lead I.
        """
        lead_gains = settings.get("lead_gains", {})
        # Determine gain: prefer a uniform value across all leads, fallback to Lead I
        gain_val = None
        if lead_gains:
            vals = set(lead_gains.values())
            if len(vals) == 1:
                gain_val = float(vals.pop())
            elif "I" in lead_gains:
                gain_val = float(lead_gains["I"])

        if gain_val is not None:
            scale = gain_val / 10.0  # 10mm/mV = 1.0 scale
            self._gain = scale
            # Map to closest label
            label_map = {0.5: "5mm/mV", 1.0: "10mm/mV", 2.0: "20mm/mV"}
            self._gain_label = label_map.get(scale, f"{int(gain_val)}mm/mV")
            self.btn_gain.setText(f"Gain: {self._gain_label}")
            self._update_speed_gain_label()
            for c in self._canvases:
                c.set_gain(self._gain)
                c.update()
            # Sync the cycling index so first click cycles correctly
            try:
                multipliers = [g[0] for g in self._GAIN_STEPS]
                if scale in multipliers:
                    self._curr_gain_idx = multipliers.index(scale)
            except Exception:
                pass


    def _cycle_speed(self):
        try:
            idx = self._SPEED_STEPS.index(self._paper_speed)
        except ValueError:
            idx = 1
        self._paper_speed = self._SPEED_STEPS[(idx + 1) % len(self._SPEED_STEPS)]
        self.btn_speed.setText(f"Speed: {self._paper_speed}mm/s")
        self._update_speed_gain_label()
        self._recalc_window()
        self._update_scrollbar_range()
        for c in self._canvases:
            c.set_paper_speed(int(self._paper_speed))
        self._update_canvases(self._current_start)
        # Restore selection box when speed is changed
        self._deactivate_tools()

    def _deactivate_tools(self):
        """Deactivate all measurement tools and restore the selection box overlay."""
        self._active_tool = TOOL_SELECT
        self._active_tool_btn = None
        for btn in [self.btn_ruler, self.btn_caliper, self.btn_magnify]:
            btn.setChecked(False)
        for c in self._canvases:
            if hasattr(c, 'set_mode'):
                c.set_mode(TOOL_SELECT)
        self.clear_magnifier_focus()
        # TODO: Overlay show/hide disabled for now
        # self.overlay.show()

    # ------------------------------------------------------------------
    # Selection mode switching
    # ------------------------------------------------------------------
    def _switch_selection_mode(self, mode: str):
        """Switch between 'parallel_single', 'parallel_multi', and 'segment' modes."""
        self._selection_mode = mode
        
        # CRITICAL FIX: Save selection mode to settings so it persists after dialog close/reopen
        if SettingsManager is not None:
            try:
                settings = SettingsManager()
                settings.set_setting('holter_selection_mode', mode)
                print(f"[Full Disclosure] Saved selection mode: {mode}")
            except Exception as e:
                print(f"[Full Disclosure] Could not save selection mode to settings: {e}")
        
        if mode == 'parallel_single':
            self.btn_sel_mode.setText("▲ Parallel Single")
            # Clear any pending segment drag
            self._seg_start_x = None
            self._seg_end_x   = None
            self._seg_dragging = False
            self._pending_segment = None
            if hasattr(self, '_segment_overlay'):
                self._segment_overlay.clear_drag()
            # Clear multi-mode lines and reset beat selection state
            self._multi_line1_x = None
            self._multi_line2_x = None
            self._drag_start_x = None
            self._drag_current_x = None
            self._is_dragging = False
            for c in self._canvases:
                c._selected_beats = []
                c._clicked_beat_timestamp = None
                c.update()
            # Clear vertical line overlay (remove any leftover multi lines)
            if hasattr(self, '_vertical_line_overlay'):
                self._vertical_line_overlay.clear_line()
                self._vertical_line_overlay.show()
            # DO NOT clear structured events - they should persist across mode switches

        elif mode == 'parallel_multi':
            self.btn_sel_mode.setText("▲ Parallel Multi")
            # Clear any pending segment drag
            self._seg_start_x = None
            self._seg_end_x   = None
            self._seg_dragging = False
            self._pending_segment = None
            if hasattr(self, '_segment_overlay'):
                self._segment_overlay.clear_drag()
            # Clear multi-line state and drag state
            self._multi_line1_x = None
            self._multi_line2_x = None
            self._drag_start_x = None
            self._drag_current_x = None
            self._is_dragging = False
            # Clear single-mode beat selection highlights
            for c in self._canvases:
                c._selected_beats = []
                c._clicked_beat_timestamp = None
                c.update()
            # Clear vertical line overlay (remove any leftover single line)
            if hasattr(self, '_vertical_line_overlay'):
                self._vertical_line_overlay.clear_line()
                self._vertical_line_overlay.show()
            # DO NOT clear structured events - they should persist across mode switches

        else:  # segment mode
            self.btn_sel_mode.setText("▲ Segment Sel.")
            # Clear parallel-mode state
            self._drag_start_x = None
            self._drag_current_x = None
            self._is_dragging = False
            if hasattr(self, '_vertical_line_overlay'):
                self._vertical_line_overlay.clear_line()
                self._vertical_line_overlay.hide()  # Hide in segment mode
            for c in self._canvases:
                c._selected_beats = []
                c._clicked_beat_timestamp = None
                c.update()
            # DO NOT clear structured events when switching to segment mode - they should persist
            # Structured events are only cleared when explicitly deleted or when the dialog is closed
            if hasattr(self, '_segment_overlay'):
                self._segment_overlay.show()
                self._refresh_segment_overlay()

    # ------------------------------------------------------------------
    # Display theme mode switching (Testing mode: Dark Mode / Graph Mode)
    # ------------------------------------------------------------------
    def _switch_display_theme(self, mode: str):
        """Switch between 'dark' (default) and 'graph' (medical ECG paper) display mode.
        TODO: Testing display theme mode toggle."""
        self._display_theme_mode = mode
        if hasattr(self, 'btn_display_mode'):
            self.btn_display_mode.setText("▲ Dark Mode" if mode == 'dark' else "▲ Graph Mode")
            if mode == 'graph':
                self.btn_display_mode.setStyleSheet("""
                    QPushButton {
                        background: #FFE4E6; color: #990000;
                        border: 1px solid #E64A5E; padding: 5px 14px;
                        font-size: 13px; font-weight: bold; border-radius: 4px;
                    }
                    QPushButton:hover { background: #FECDD3; color: #880000; }
                """)
            else:
                self.btn_display_mode.setStyleSheet(f"""
                    QPushButton {{
                        background: #0d1b2a; color: #a0c4e8;
                        border: 1px solid {COL_GREEN_DRK}; padding: 5px 14px;
                        font-size: 13px; font-weight: bold; border-radius: 4px;
                    }}
                    QPushButton:hover {{ background: #162a3a; color: {COL_GREEN}; }}
                """)

        if hasattr(self, '_grid_background') and self._grid_background is not None:
            self._grid_background.set_mode(mode)

        for canvas in getattr(self, '_canvases', []):
            if hasattr(canvas, 'set_display_theme_mode'):
                canvas.set_display_theme_mode(mode)

        if hasattr(self, '_canvas_frame') and self._canvas_frame is not None:
            if mode == 'graph':
                self._canvas_frame.setStyleSheet("background: #FFFFFF;")
            else:
                self._canvas_frame.setStyleSheet(f"background: {COL_BLACK};")

        # Update lead labels styling
        if hasattr(self, '_lead_labels'):
            for lbl in self._lead_labels:
                if mode == 'graph':
                    lbl.setStyleSheet(
                        "color: #990000; font-weight: bold; font-size: 14px;"
                        " background: #FFFFFF; border-right: 1px solid #D32F2F;"
                        " padding-right: 4px;"
                    )
                else:
                    lbl.setStyleSheet(
                        f"color: {COL_GREEN}; font-weight: bold; font-size: 14px;"
                        f" background: #0a0f18; border-right: 1px solid {COL_GREEN_DRK};"
                        f" padding-right: 4px;"
                    )

        # Update scrollbar style
        if hasattr(self, '_leads_scroll') and self._leads_scroll is not None:
            if mode == 'graph':
                self._leads_scroll.setStyleSheet("""
                    QScrollArea { background: transparent; border: none; }
                    QScrollBar:vertical {
                        background: #FFE4E6; width: 16px; border: 1px solid #F3A5AF; border-radius: 8px; margin: 0;
                    }
                    QScrollBar::handle:vertical {
                        background: #E64A5E; min-height: 40px; border-radius: 6px; margin: 2px;
                    }
                    QScrollBar::handle:vertical:hover { background: #C8344A; }
                    QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
                """)
            else:
                self._leads_scroll.setStyleSheet(f"""
                    QScrollArea {{ background: transparent; border: none; }}
                    QScrollBar:vertical {{
                        background: #16233A; width: 16px; border: 1px solid #2A4268; border-radius: 8px; margin: 0;
                    }}
                    QScrollBar::handle:vertical {{
                        background: #3B8EF0; min-height: 40px; border-radius: 6px; margin: 2px;
                    }}
                    QScrollBar::handle:vertical:hover {{ background: #6AAEFF; }}
                    QScrollBar::handle:vertical:pressed {{ background: #9CC7FF; }}
                    QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }}
                """)

        # Update waveform strip canvases
        if hasattr(self, '_canvases'):
            for c in self._canvases:
                if hasattr(c, 'set_theme_mode'):
                    c.set_theme_mode(mode)
                else:
                    c.update()

        if hasattr(self, '_vertical_line_overlay') and self._vertical_line_overlay is not None:
            self._vertical_line_overlay.update()
        if hasattr(self, '_segment_overlay') and self._segment_overlay is not None:
            self._segment_overlay.update()
        if getattr(self, '_overview_strip', None) is not None:
            self._overview_strip.set_theme(mode)

    # ------------------------------------------------------------------
    # Segment context menu + labeling
    # ------------------------------------------------------------------
    # ------------------------------------------------------------------
    # Undo support
    # ------------------------------------------------------------------
    def _snapshot_state(self, action_label: str):
        """Push a deep-copy snapshot of all mutable annotation state onto the
        undo stack. Call this BEFORE applying a mutating action (beat label,
        beat delete, segment label, segment delete) so undo can restore the
        exact prior state."""
        beat_annotations_by_lead = {}
        for c in getattr(self, '_canvases', []):
            if hasattr(c, '_beat_annotations') and c._beat_annotations is not None:
                beat_annotations_by_lead[c.lead_name] = copy.deepcopy(c._beat_annotations)

        del_auto_snapshot = []
        try:
            ecgh_p = getattr(self._engine, 'ecgh_path', None)
            if ecgh_p:
                session_dir = os.path.dirname(ecgh_p)
                del_path = os.path.join(session_dir, 'deleted_auto_segments.json')
                if os.path.exists(del_path):
                    with open(del_path, 'r', encoding='utf-8') as f:
                        del_auto_snapshot = json.load(f)
        except Exception:
            del_auto_snapshot = []

        snapshot = {
            'action': action_label,
            'segment_annotations': copy.deepcopy(getattr(self, '_segment_annotations', [])),
            'beat_annotations_by_lead': beat_annotations_by_lead,
            'engine_metrics': copy.deepcopy(getattr(self._engine, '_metrics', None)),
            'structured_events': copy.deepcopy(getattr(self._engine, '_structured_events', None)),
            'deleted_auto_segments': del_auto_snapshot,
            'relabeled_auto_segments': self._saved_relabels(),
            # the report strips (Add Event), so Undo takes back an add / edit / delete
            'report_strips': (self._report_strips.snapshot()
                              if getattr(self, '_report_strips', None) is not None else None),
        }
        self._undo_stack.append(snapshot)
        if len(self._undo_stack) > self._UNDO_STACK_LIMIT:
            self._undo_stack.pop(0)
        if hasattr(self, 'btn_undo'):
            self.btn_undo.setEnabled(True)

    def _saved_relabels(self):
        """The doctor's saved auto segment label changes (for undo)."""
        try:
            return load_edits(os.path.dirname(self._engine.ecgh_path))
        except Exception:
            return []

    def _persist_segment_annotations(self):
        """Overwrite manual_segments.json with the current in-memory list."""
        try:
            session_dir = os.path.dirname(self._engine.ecgh_path)
            segments_path = os.path.join(session_dir, 'manual_segments.json')
            with open(segments_path, 'w') as f:
                json.dump(self._segment_annotations, f, indent=2)
        except Exception as e:
            print(f"[Full Disclosure] Error persisting segment annotations: {e}")

    def _undo_last_action(self):
        """Revert the most recent beat/segment annotation action (or report
        strip add / edit / delete)."""
        if not self._undo_stack:
            return

        snapshot = self._undo_stack.pop()

        self._segment_annotations = snapshot['segment_annotations']

        for c in self._canvases:
            if c.lead_name in snapshot['beat_annotations_by_lead']:
                c._beat_annotations = snapshot['beat_annotations_by_lead'][c.lead_name]

        if snapshot['engine_metrics'] is not None:
            self._engine._metrics = snapshot['engine_metrics']
            self._beat_index_dirty = True
        if snapshot['structured_events'] is not None:
            self._engine._structured_events = snapshot['structured_events']
            self._event_index_dirty = True

        if 'deleted_auto_segments' in snapshot:
            try:
                ecgh_p = getattr(self._engine, 'ecgh_path', None)
                if ecgh_p:
                    session_dir = os.path.dirname(ecgh_p)
                    del_path = os.path.join(session_dir, 'deleted_auto_segments.json')
                    if snapshot['deleted_auto_segments']:
                        with open(del_path, 'w', encoding='utf-8') as df:
                            json.dump(snapshot['deleted_auto_segments'], df, indent=2)
                    elif os.path.exists(del_path):
                        os.remove(del_path)
            except Exception as e:
                print(f"[Full Disclosure] Error restoring deleted_auto_segments on undo: {e}")

        if 'relabeled_auto_segments' in snapshot:
            try:
                save_edits(os.path.dirname(self._engine.ecgh_path), snapshot['relabeled_auto_segments'])
            except Exception as e:
                print(f"[Full Disclosure] Error restoring relabeled_auto_segments on undo: {e}")

        # Report strips as they were (saved again to report_strips.json).
        if snapshot.get('report_strips') is not None and getattr(self, '_report_strips', None) is not None:
            self._report_strips.restore(snapshot['report_strips'])

        # Undoing the "Auto Arrhythmia Detection" click itself additionally
        # hides all non-manual rhythm marking again (plain wave, no tint, no
        # auto rhythm label -- same as before the button was ever clicked)
        # and un-persists the report-visibility flag, and makes the greyed
        # button clickable again. Manual beat/segment undos never touch this.
        if snapshot.get('action') == "Auto Arrhythmia Detection":
            self._auto_marking_visible = False
            self._clear_auto_marking_enabled()
            self._set_auto_button_applied(False)   # clickable again

        # Persist the reverted state to disk so it stays consistent with
        # report generation and future reloads.
        self._save_manual_beats()
        self._persist_segment_annotations()

        self.btn_undo.setEnabled(bool(self._undo_stack))

        # Refresh everything on screen: waveforms, beat markers, segment overlay.
        self._update_canvases(self._current_start)
        print(f"[Full Disclosure] Undid action: {snapshot['action']}")

    def _show_segment_context_menu(self, global_pos):
        """Show arrhythmia right-click context menu for labeling a selected segment with hierarchical dropdown menus."""
        from PyQt5.QtWidgets import QMenu, QAction
        if self._pending_segment is None:
            return

        menu = QMenu(self)
        menu.setStyleSheet(f"""
            QMenu {{
                background-color: {COL_DARK};
                color: {COL_WHITE};
                border: 1px solid {COL_GRID_MAJOR};
                font-size: 13px; font-weight: bold;
            }}
            QMenu::item:selected {{ background-color: {COL_GRID_MAJOR}; }}
            QMenu::item {{ padding: 6px 20px; }}
        """)

        # Labels and colours: MANUAL_SEGMENT_LABELS / MANUAL_LABEL_COLORS
        # (module level; the label's arrow menu uses the same), and
        # Artifact (X) under them.
        arrhythmia_structure = MANUAL_SEGMENT_LABELS
        main_label_colors = MANUAL_LABEL_COLORS

        # Create hierarchical menu structure
        for main_label, sub_labels in arrhythmia_structure.items():
            # Get first letter of main label
            main_first_letter = main_label[0]
            
            # Create submenu for this main label
            submenu = menu.addMenu(main_label)
            
            # Add sub-labels to the submenu
            for sub_label in sub_labels:
                # Format: sub_label(First capital letter of main label)
                formatted_label = f"{sub_label}({main_first_letter})"
                color = main_label_colors.get(main_first_letter, "#FFFF00")
                act = QAction(formatted_label, self)
                act.triggered.connect(lambda checked, full_label=formatted_label, col=color: self._label_segment(full_label, col))
                submenu.addAction(act)

        # Artifact (X), right under ACLS as in the Parallel menu
        # (2026-12-17, the user: "segment me bhi daal do ye option"): a
        # segment like the ones above -- saved to manual_segments.json, a
        # box over the stretch -- in the automatic artifact marking's
        # orange. The report leaves it out of page 1's "Arrhythmias
        # detected" and the ARRHYTHMIA SUMMARY rows, as the Parallel one
        # (report_generator._NOT_ARRHYTHMIA_LABELS); the beats under it
        # keep their own class (Total, HR, HRV).
        artifact_color = main_label_colors["X"]
        artifact_action = QAction(MANUAL_ARTIFACT_LABEL, self)
        artifact_action.triggered.connect(
            lambda checked, col=artifact_color: self._label_segment(MANUAL_ARTIFACT_LABEL, col))
        menu.addAction(artifact_action)

        menu.exec_(global_pos)

    def _label_segment(self, full_label: str, color: str):
        """Assign an arrhythmia label to the pending segment and render it."""
        if self._pending_segment is None:
            return

        self._snapshot_state('label_segment')

        seg = self._pending_segment
        start_sec = seg['start_sec']
        end_sec   = seg['end_sec']
        sx        = seg['start_x']
        ex        = seg['end_x']

        # Compute real-world timestamp strings for both start and end using actual system recorded time
        start_time_str = ''
        end_time_str = ''
        try:
            reader = getattr(self._engine, '_reader', None) or getattr(self, '_reader', None)
            if reader and hasattr(reader, 'start_time') and reader.start_time is not None:
                start_real = datetime.fromtimestamp(reader.start_time + start_sec)
                end_real = datetime.fromtimestamp(reader.start_time + end_sec)
                start_time_str = start_real.strftime('%H:%M:%S')
                end_time_str = end_real.strftime('%H:%M:%S')
            else:
                h = int(start_sec // 3600)
                m = int((start_sec % 3600) // 60)
                s = int(start_sec % 60)
                start_time_str = f"{h:02d}:{m:02d}:{s:02d}"
                
                h = int(end_sec // 3600)
                m = int((end_sec % 3600) // 60)
                s = int(end_sec % 60)
                end_time_str = f"{h:02d}:{m:02d}:{s:02d}"
        except Exception as e:
            print(f"[Full Disclosure] Error formatting segment time: {e}")


        # Store in persistent annotations list
        annotation = {
            'start_sec': start_sec, 'end_sec': end_sec,
            'label': full_label, 'color': color, 'start_time_str': start_time_str, 'end_time_str': end_time_str
        }
        self._segment_annotations.append(annotation)

        # Save segment annotations to JSON file for report generation
        try:
            session_dir = os.path.dirname(self._engine.ecgh_path)
            segments_path = os.path.join(session_dir, 'manual_segments.json')
            segments_data = []
            if os.path.exists(segments_path):
                with open(segments_path, 'r') as f:
                    segments_data = json.load(f)
            segments_data.append(annotation)
            with open(segments_path, 'w') as f:
                json.dump(segments_data, f, indent=2)
            print(f"[Full Disclosure] Saved segment annotation to {segments_path}")
            print(f"[Full Disclosure] Total segments in file: {len(segments_data)}")
        except Exception as e:
            print(f"[Full Disclosure] Error saving segment annotations: {e}")

        # Paint it on the overlay - _update_canvases will handle adding all segments
        if hasattr(self, '_segment_overlay'):
            self._segment_overlay.clear_drag()

        self._pending_segment = None
        
        # Trigger canvas update to refresh segment overlay with new segment
        self._update_canvases(self._current_start)

    def _clear_pending_segment(self):
        """Clear the current drag selection without labeling it."""
        self._pending_segment = None
        self._seg_start_x = None
        self._seg_end_x   = None
        self._seg_dragging = False
        if hasattr(self, '_segment_overlay'):
            self._segment_overlay.clear_drag()

    # ------------------------------------------------------------------
    # Relabel a segment from its label's arrow: an auto segment (the
    # doctor's decision; auto_segment_edits) or a manual one (the doctor's
    # own marking; manual_segments.json)
    # ------------------------------------------------------------------
    def _auto_label_hit(self, pos):
        """The segment label (auto or manual; or its arrow) drawn at `pos`
        (canvas frame coordinates), or None."""
        for hit in reversed(getattr(self._segment_overlay, '_label_hits', []) or []):
            if hit['arrow_rect'].contains(pos) or hit['label_rect'].contains(pos):
                return hit
        return None

    def _auto_segment_tooltip(self, seg) -> str:
        """Label, start - end system time, duration, and who set the label."""
        reader_start = getattr(getattr(self._engine, '_reader', None), 'start_time', None)
        s_sec, e_sec = float(seg.get('start_sec', 0.0)), float(seg.get('end_sec', 0.0))

        def clock(t):
            if reader_start:
                return datetime.fromtimestamp(reader_start + t).strftime('%H:%M:%S')
            return self._engine._sec_to_hms(t)
        dur = max(0.0, e_sec - s_sec)
        dur_str = f"{int(dur // 3600):02d}:{int(dur % 3600 // 60):02d}:{int(dur % 60):02d}"
        if not seg.get('auto'):
            who = "Manual (marked by the doctor)"
        elif seg.get('edited'):
            who = f"Auto \u2192 changed by the doctor (was: {seg.get('original_label') or '?'})"
        else:
            who = "Auto"
        return (f"{seg.get('label', '')}\n{clock(s_sec)} \u2013 {clock(e_sec)}   ({dur_str})\n{who}"
                f"\nClick \u25BE to change the label")

    @staticmethod
    def _color_dot_icon(color: str):
        from PyQt5.QtGui import QIcon, QPixmap
        pm = QPixmap(12, 12)
        pm.fill(QColor(0, 0, 0, 0))
        p = QPainter(pm)
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(color))
        p.drawEllipse(1, 1, 10, 10)
        p.end()
        return QIcon(pm)

    def _show_relabel_menu(self, seg, global_pos):
        """The segment label's arrow. Auto segment: every detector label
        grouped as in clinical reports (LABEL_GROUPS), each with the colour
        it is drawn in, the current one ticked. Manual segment: the same
        groups and labels the right-click marking menu offers
        (MANUAL_SEGMENT_LABELS), as submenus, and Artifact (X) under them,
        the current one ticked.
        "Delete segment" below either."""
        from PyQt5.QtWidgets import QMenu, QWidgetAction
        menu = QMenu(self)
        menu.setStyleSheet(f"""
            QMenu {{
                background-color: #0D1117; color: {COL_WHITE};
                border: 1px solid #00CC66; border-radius: 6px; padding: 4px;
                font-size: 12px;
            }}
            QMenu::item {{ padding: 5px 26px 5px 10px; border-radius: 4px; }}
            QMenu::item:selected {{ background-color: #1F2A37; }}
            QMenu::separator {{ height: 1px; background: #30363D; margin: 4px 6px; }}
        """)
        current = str(seg.get('label', ''))
        if not seg.get('auto'):
            for group, subs in MANUAL_SEGMENT_LABELS.items():
                letter = group[0]
                color = MANUAL_LABEL_COLORS.get(letter, "#FFFF00")
                sub = menu.addMenu(group)
                sub.setStyleSheet(menu.styleSheet())
                for name in subs:
                    label = f"{name}({letter})"
                    text = f"{label}   \u2713" if label == current else label
                    act = sub.addAction(self._color_dot_icon(color), text)
                    act.triggered.connect(lambda _checked=False, new=label, col=color:
                                          self._relabel_manual_segment(seg, new, col))
            art_color = MANUAL_LABEL_COLORS["X"]
            art_text = (f"{MANUAL_ARTIFACT_LABEL}   \u2713" if MANUAL_ARTIFACT_LABEL == current
                        else MANUAL_ARTIFACT_LABEL)
            art_act = menu.addAction(self._color_dot_icon(art_color), art_text)
            art_act.triggered.connect(lambda _checked=False:
                                      self._relabel_manual_segment(seg, MANUAL_ARTIFACT_LABEL, art_color))
            menu.addSeparator()
            del_act = menu.addAction("Delete segment")
            del_act.triggered.connect(lambda: self._delete_manual_segment(seg))
            menu.exec_(global_pos)
            return
        for group, items in LABEL_GROUPS:
            head = QLabel(group)
            head.setStyleSheet("color:#8B949E; font-size:10px; font-weight:bold; "
                               "letter-spacing:1px; padding:6px 10px 2px 10px; background:transparent;")
            head_act = QWidgetAction(menu)
            head_act.setDefaultWidget(head)
            head_act.setEnabled(False)
            menu.addAction(head_act)
            for label, color in items:
                text = f"{label}   \u2713" if label == current else label
                act = menu.addAction(self._color_dot_icon(color), text)
                act.triggered.connect(lambda _checked=False, new=label: self._relabel_auto_segment(seg, new))
        menu.addSeparator()
        del_act = menu.addAction("Delete segment")
        del_act.triggered.connect(lambda: self._delete_segment(seg))
        menu.exec_(global_pos)

    def _stored_manual_segment(self, seg):
        """The entry of self._segment_annotations that the drawn manual
        segment `seg` (the overlay's copy, with its own pixel / auto keys
        added by _refresh_segment_overlay) came from: same start, end and
        label, matched as _delete_segment matches the saved file. None if
        there is none. The overlay is rebuilt from the annotations after
        every relabel, so a changed label is matched under its new name."""
        s_sec, e_sec = float(seg.get('start_sec', 0.0)), float(seg.get('end_sec', 0.0))
        label = str(seg.get('label', ''))
        for ann in self._segment_annotations:
            if (abs(float(ann.get('start_sec', 0.0)) - s_sec) < 0.01 and
                    abs(float(ann.get('end_sec', 0.0)) - e_sec) < 0.01 and
                    str(ann.get('label', '')) == label):
                return ann
        return None

    def _delete_manual_segment(self, seg):
        """"Delete segment" from a manual segment label's arrow: delete the
        stored annotation itself. Was: the overlay's drawn copy went to
        _delete_segment, whose `segment in self._segment_annotations` never
        matched it (7 extra keys), so the segment stayed in memory and on
        screen, left manual_segments.json only until the next save wrote
        it back, and Undo lit up with nothing removed. Right-click Delete
        segment already passes the stored annotation."""
        target = self._stored_manual_segment(seg)
        if target is None:
            print(f"[Full Disclosure] Manual segment {float(seg.get('start_sec', 0.0)):.1f}-"
                  f"{float(seg.get('end_sec', 0.0)):.1f} s '{seg.get('label', '')}' not found; not deleted")
            return
        self._delete_segment(target)

    def _relabel_manual_segment(self, seg, new_label: str, color: str):
        """Give the drawn manual segment `seg` the label `new_label` (and its
        group colour) over its same start and end: the stored annotation
        (self._segment_annotations, manual_segments.json -- the report, AF
        ANALYSIS and EVENTS read it) is changed in place. No mark that it
        was changed: it is the doctor's own marking either way. Undo
        restores the previous label."""
        old = str(seg.get('label', ''))
        if not new_label or new_label == old:
            return
        s_sec, e_sec = float(seg.get('start_sec', 0.0)), float(seg.get('end_sec', 0.0))
        target = self._stored_manual_segment(seg)
        if target is None:
            print(f"[Full Disclosure] Manual segment {s_sec:.1f}-{e_sec:.1f} s '{old}' not found; label not changed")
            return
        self._snapshot_state(f"Change label to {new_label}")
        target['label'] = new_label
        target['color'] = color
        self._persist_segment_annotations()
        print(f"[Full Disclosure] Manual segment {s_sec:.1f}-{e_sec:.1f} s relabelled '{old}' -> '{new_label}'")
        self._update_canvases(self._current_start)
        self._refresh_segment_overlay()
        try:
            self._update_time_and_arrhythmia_labels(self._current_start, self._current_start + self._window_sec)
        except Exception:
            pass

    def _relabel_auto_segment(self, seg, new_label: str):
        """Give the drawn auto segment `seg` the label `new_label` over its
        same start and end: saved with the recording (auto_segment_edits --
        the report, AF ANALYSIS, EVENTS, Template and Lorenz read it) and
        applied to this engine's auto events at once. Undo restores both."""
        old = str(seg.get('label', ''))
        if not new_label or new_label == old:
            return
        s_sec, e_sec = float(seg.get('start_sec', 0.0)), float(seg.get('end_sec', 0.0))
        self._snapshot_state(f"Change label to {new_label}")
        old_l = old.strip().lower()

        def overlaps(a, b):
            return min(e_sec, b) - max(s_sec, a) > 0

        # saved: the detector segments this drawn region is made of
        try:
            reader_path = getattr(getattr(self._engine, '_reader', None), 'path', None)
            session_dir = os.path.dirname(self._engine.ecgh_path)
            parts = [x for x in (edited_segments_for(reader_path) or [])
                     if str(x.get('label', '')).strip().lower() == old_l
                     and overlaps(float(x['start_sec']), float(x['end_sec']))]
            set_label(session_dir, parts, new_label)
        except Exception as e:
            print(f"[Full Disclosure] Could not save the new label: {e}")

        # on screen: this engine's auto events of the region
        for ev in getattr(self._engine, '_structured_events', []) or []:
            if str(ev.get('source', '')) != 'Auto' or ev.get('end_timestamp') is None:
                continue
            if str(ev.get('label', ev.get('type', ''))).strip().lower() != old_l:
                continue
            ev_start = float(ev.get('timestamp', 0.0) or 0.0)
            ev_end = float(ev.get('end_timestamp', ev_start) or ev_start)
            if not overlaps(ev_start, ev_end):
                continue
            original = ev.get('original_label') or ev.get('label', ev.get('type', ''))
            ev['label'] = ev['type'] = new_label
            ev['color'] = LABEL_COLORS.get(new_label, ev.get('color'))
            if new_label.strip().lower() == str(original).strip().lower():
                ev.pop('edited', None)
                ev.pop('original_label', None)
            else:
                ev['edited'] = True
                ev['original_label'] = original
        print(f"[Full Disclosure] Auto segment {s_sec:.1f}-{e_sec:.1f} s relabelled '{old}' -> '{new_label}'")
        self._event_index_dirty = True
        self._update_canvases(self._current_start)
        self._refresh_segment_overlay()
        try:
            self._update_time_and_arrhythmia_labels(self._current_start, self._current_start + self._window_sec)
        except Exception:
            pass

    def _delete_segment(self, segment):
        """Remove a finalized segment (manual or auto-detected) from annotations and the overlay."""
        self._snapshot_state('delete_segment')

        if segment.get('auto'):
            # Auto-detected arrhythmia segment deletion
            start_sec = float(segment.get('start_sec', 0.0))
            end_sec = float(segment.get('end_sec', 0.0))
            target_label = str(segment.get('label', '')).strip().lower()

            targets = {
                'ventricular fibrillation': 'Ventricular Fibrillation',
                'vfib': 'Ventricular Fibrillation',
                'supraventricular tachycardia (svt)': 'Supraventricular Tachycardia (SVT)',
                'ventricular tachycardia': 'Ventricular Tachycardia',
                'vtach': 'Ventricular Tachycardia',
                'atrial fibrillation': 'Atrial Fibrillation',
                'afib': 'Atrial Fibrillation',
                'atrial flutter': 'Atrial Flutter',
                'aflutter': 'Atrial Flutter',
                'atrial tachycardia': 'Atrial Tachycardia',
                'sinus bradycardia': 'Sinus Bradycardia',
                'bradycardia': 'Sinus Bradycardia',
                'sinus tachycardia': 'Sinus Tachycardia',
                'tachycardia': 'Sinus Tachycardia',
                'sinus arrhythmia': 'Sinus Arrhythmia',
                'artifact': 'Artifact',
            }

            def _matches_this_auto_segment(ev):
                if 'manual' in str(ev.get('source', '')).lower():
                    return False
                ev_start = float(ev.get('timestamp', 0.0) or 0.0)
                ev_end = float(ev.get('end_timestamp', ev.get('end_ts', ev_start)) or ev_start)
                
                # Check time bounds: event must fall within or overlap this segment's span
                if ev_end < start_sec - 0.5 or ev_start > end_sec + 0.5:
                    return False
                
                ev_label = str(ev.get('label', ev.get('type', ''))).strip().lower()
                # Plain Bradycardia / Tachycardia sit right next to Sinus
                # Bradycardia / Tachycardia: match the exact label only, so
                # deleting one never deletes its sinus neighbour.
                if target_label in ('bradycardia', 'tachycardia'):
                    return ev_label == target_label
                canonical = next((v for k, v in targets.items() if k in ev_label), None)
                if canonical and canonical.lower() == target_label:
                    return True
                if target_label in ev_label or ev_label in target_label:
                    return True
                return False

            old_events = list(getattr(self._engine, '_structured_events', []) or [])
            self._engine._structured_events = [ev for ev in old_events if not _matches_this_auto_segment(ev)]
            self._event_index_dirty = True
            print(f"[Full Disclosure] Deleted auto segment '{segment.get('label')}' ({start_sec:.1f}s - {end_sec:.1f}s)")

            # Persist deleted auto segment to disk so report generator omits it
            try:
                session_dir = os.path.dirname(self._engine.ecgh_path)
                del_path = os.path.join(session_dir, 'deleted_auto_segments.json')
                del_list = []
                if os.path.exists(del_path):
                    with open(del_path, 'r', encoding='utf-8') as f:
                        del_list = json.load(f)
                del_list.append({
                    'start_sec': start_sec,
                    'end_sec': end_sec,
                    'label': segment.get('label', '')
                })
                with open(del_path, 'w', encoding='utf-8') as f:
                    json.dump(del_list, f, indent=2)
                print(f"[Full Disclosure] Saved deleted auto segment to {del_path}")
            except Exception as e:
                print(f"[Full Disclosure] Error saving deleted auto segment: {e}")
        else:
            # Manual segment deletion (100% unchanged)
            if segment in self._segment_annotations:
                self._segment_annotations.remove(segment)
            
            # Remove from JSON file as well
            try:
                session_dir = os.path.dirname(self._engine.ecgh_path)
                segments_path = os.path.join(session_dir, 'manual_segments.json')
                if os.path.exists(segments_path):
                    with open(segments_path, 'r') as f:
                        segments_data = json.load(f)
                    # Remove the segment by matching start_sec, end_sec, and label
                    segments_data = [s for s in segments_data if not (
                        abs(s.get('start_sec', 0) - segment.get('start_sec', 0)) < 0.01 and
                        abs(s.get('end_sec', 0) - segment.get('end_sec', 0)) < 0.01 and
                        s.get('label') == segment.get('label')
                    )]
                    with open(segments_path, 'w') as f:
                        json.dump(segments_data, f, indent=2)
                    print(f"[Full Disclosure] Removed segment from {segments_path}")
            except Exception as e:
                print(f"[Full Disclosure] Error removing segment from JSON: {e}")
        
        # Clear and rebuild visible segment list in segment overlay
        if hasattr(self, '_segment_overlay'):
            self._segment_overlay.clear_segments()
            ref = self._canvases[0] if self._canvases else None
            if ref and hasattr(ref, '_start_sec') and hasattr(ref, '_data') and hasattr(ref, '_fs'):
                from PyQt5.QtCore import QPoint
                ref_w  = ref.width()
                data_l = len(ref._data)
                if ref_w > 0 and data_l > 0:
                    ref_end = ref._start_sec + data_l / ref._fs
                    span    = ref_end - ref._start_sec
                    
                    for seg in self._segment_annotations:
                        s_sec = seg['start_sec']
                        e_sec = seg['end_sec']
                        # Check overlap with visible range
                        if max(s_sec, ref._start_sec) <= min(e_sec, ref_end):
                            if span > 0:
                                sx_local = int(((s_sec - ref._start_sec) / span) * ref_w)
                                ex_local = int(((e_sec - ref._start_sec) / span) * ref_w)
                                sx_local = max(0, min(ref_w, sx_local))
                                ex_local = max(0, min(ref_w, ex_local))
                                sx_global = ref.mapTo(self._canvas_frame, QPoint(sx_local, 0)).x()
                                ex_global = ref.mapTo(self._canvas_frame, QPoint(ex_local, 0)).x()
                                
                                self._segment_overlay.add_segment(
                                    sx_global, ex_global, s_sec, e_sec,
                                    seg['label'], seg['color'], seg.get('start_time_str', ''), seg.get('end_time_str', '')
                                )
                    # clear_segments() above wipes BOTH manual and
                    # auto-detected regions, but the loop just above only
                    # re-adds manual ones (self._segment_annotations) --
                    # auto regions (VFib/AFib/etc, drawn from
                    # _structured_events, never stored in
                    # _segment_annotations) were silently left out until the
                    # next scroll/drag happened to call _update_canvases and
                    # re-add them. Restore them here too, same as
                    # _refresh_segment_overlay does.
                    self._add_auto_arrhythmia_segments(
                        ref,
                        self._structured_events_for_canvas(ref._start_sec, ref_end),
                        ref_end,
                        span,
                    )
            self._segment_overlay.update()

        # Update canvases to refresh waveform tints and bottom-right arrhythmia label
        if hasattr(self, '_current_start'):
            self._update_canvases(self._current_start)


    def _show_beat_context_menu(self, click_x: int, global_pos, clicked_segment=None, clicked_strip=None):
        """Show right-click context menu for beat labeling with hierarchical dropdown menus.
        clicked_strip: the added report strip under the click, if any --
        its "Edit strip" / "Delete strip" go under "Add/Print Strip(space)"."""
        from PyQt5.QtWidgets import QMenu, QAction
        
        menu = QMenu(self)
        menu.setStyleSheet(f"""
            QMenu {{
                background-color: {COL_DARK};
                color: {COL_WHITE};
                border: 1px solid {COL_GRID_MAJOR};
            }}
            QMenu::item:selected {{
                background-color: {COL_GRID_MAJOR};
            }}
        """)
        
        # Define hierarchical arrhythmia structure with main labels and sub-labels
        # Format: sub_label(First capital letter of main label)
        arrhythmia_structure = {
            "Supraventricular": [
                "Atrial Fibrillation 1",
                "Atrial Fibrillation 2",
                "Atrial Flutter",
                "Sinus Arrhythmia",
                "Missed Beat at 80 bpm",
                "Missed Beat at 120 bpm",
                "Atrial Tach",
                "Paroxysmal A Tach",
                "Nodal Rhythm",
                "Supra VTach"
            ],
            "Premature": [
                "Atrial PAC",
                "Nodal PNC",
                "PVC1 left Vent",
                "PVC1 LV Early",
                "PVC1 LV R on T",
                "PVC2 Right Vent",
                "PVC2 RV Early",
                "PVC2 RV R on T",
                "Multi-focal PVCs"
            ],
            "Ventricular": [
                "PVCs",
                "Freq Multi-focal PV",
                "Trigeminy",
                "Bigeminy",
                "R on of PVCs",
                "Mono VTach",
                "Poly VTach",
                "Ventricular Fibrillation",
                "Asystole"
            ],
            "Conduction": [
                "1st Deg AV Block",
                "2nd Deg AV Block T1",
                "2nd Deg AV Block T2",
                "3rd Deg AV Block",
                "Rt Bundle Branch Block",
                "Lt Bundle Branch Block"
            ],
            "TV Paced": [
                "Atrial 80 bpm",
                "Asynchronous 75 bpm",
                "Demand Freq Sinus",
                "Demand Occ Sinus",
                "Atr-Vent Sequential",
                "Non-Capture",
                "Non-Function"
            ],
            "ACLS": [
                "Ventricular Fibrillation",
                "Poly VTach (Unstable)",
                "Asystole",
                "Sinus Bradycardia",
                "Sinus Tachycardia",
                "2nd Deg AV Block T",
                "3rd Deg AV Block",
                "Rt Bundle Branch B",
                "Lt Bundle Branch B1",
                "Narrow QRS Tach",
                "Wide QRS Tach",
                "Atrial Fibrillation 1",
                "Atrial Fibrillation 2",
                "Atrial Flutter",
                "Mono VTach (Unstable)",
                "Torsade de Pointe"
            ]
        }
        
        # Color mapping for main labels
        main_label_colors = {
            "Supraventricular": "#00FFFF",  # Cyan
            "Premature": "#FF00FF",         # Magenta
            "Ventricular": "#FF3333",       # Red
            "Conduction": "#0000FF",        # Blue (PARALLEL_LABEL_COLORS)
            "TV Paced": "#9932CC",          # Dark Orchid (Purple)
            "ACLS": "#FFFF00"               # Yellow
        }
        
        # Create hierarchical menu structure
        for main_label, sub_labels in arrhythmia_structure.items():
            # Get first letter of main label
            main_first_letter = main_label[0]
            
            # Create submenu for this main label
            submenu = menu.addMenu(main_label)
            
            # Add sub-labels to the submenu
            for sub_label in sub_labels:
                # Format: sub_label(First capital letter of main label)
                formatted_label = f"{sub_label}({main_first_letter})"
                action = QAction(formatted_label, self)
                action.triggered.connect(lambda checked, full_label=formatted_label, x=click_x: self._label_beat(x, full_label))
                submenu.addAction(action)

        # Artifact (X), right under ACLS (2026-12-17, the user: "ACL's k
        # niche Artifact (X) krke manual marking ka option dedo ... color
        # auto marking m jo hoti h vahi rhkna"): marks the clicked /
        # selected beats (Parallel single) or every beat between the two
        # lines (Parallel multiple) through _label_beat, as the labels
        # above do, in the automatic artifact marking's colour. A marking
        # like those: saved to manual_beats.json, the beats' own class
        # (Total, HR, HRV) is not changed.
        artifact_action = QAction(MANUAL_ARTIFACT_LABEL, self)
        artifact_action.triggered.connect(lambda checked, x=click_x: self._label_beat(x, MANUAL_ARTIFACT_LABEL))
        menu.addAction(artifact_action)
        
        menu.addSeparator()
        
        # Additional options
        delete_action = QAction("Delete", self)
        delete_action.triggered.connect(lambda: self._delete_beat_at_position(click_x))
        menu.addAction(delete_action)

        if clicked_segment is not None:
            del_seg_action = QAction("Delete segment", self)
            del_seg_action.triggered.connect(lambda: self._delete_segment(clicked_segment))
            menu.addAction(del_seg_action)
        
        menu.addSeparator()
        
        # Other options
        add_strip_action = QAction("Add/Print Strip(space)", self)
        # the Add Event popup, as Space and the bottom bar's "Add Event(space)"
        # (2026-12-08, the user; was connected to nothing)
        add_strip_action.triggered.connect(lambda _=False: HolterToolHandlers.handle_add_event(self))
        menu.addAction(add_strip_action)
        if clicked_strip is not None and getattr(self, '_report_strips', None) is not None:
            self._report_strips.add_menu_actions(menu, clicked_strip)
        # (Interval reanalysis, Add AFib / AF Evt., Set as starting / ending,
        # equal interval bulkinsert beats: taken out 2026-12-08, the user --
        # none of them did anything)
        
        menu.addSeparator()
        
        # The two rulers do what the bottom bar's "Measuring Ruler" /
        # "Parallel Ruler" buttons do (2026-12-08, the user): the same
        # _set_tool_mode -- the button lights up, picking the active one
        # again turns it off.
        amplitude_action = QAction("Measuring Ruler", self)
        amplitude_action.triggered.connect(lambda _=False: self._set_tool_mode(TOOL_RULER, self.btn_ruler))
        menu.addAction(amplitude_action)
        
        parallel_action = QAction("Parallel Ruler", self)
        parallel_action.triggered.connect(lambda _=False: self._set_tool_mode(TOOL_CALIPER, self.btn_caliper))
        menu.addAction(parallel_action)
        
        menu.addSeparator()
        
        set_max_hr_action = QAction("Set as max HR", self)
        menu.addAction(set_max_hr_action)
        
        set_min_hr_action = QAction("Set as min HR", self)
        menu.addAction(set_min_hr_action)
        
        set_sinus_max_action = QAction("Set as Sinus Max. HR", self)
        menu.addAction(set_sinus_max_action)
        
        set_sinus_min_action = QAction("Set as Sinus Min. HR", self)
        menu.addAction(set_sinus_min_action)
        
        # Show menu at cursor position
        menu.exec_(global_pos)
    
    def _label_beat(self, click_x: int, full_label: str):
        """Label the beat at click_x with the given label."""
        self._snapshot_state('label_beat')
        
        # Extract the short code from full_label (e.g., "Atrial Fibrillation 1(S)" -> "S")
        # The format is: sub_label(First capital letter of main label)
        import re
        match = re.search(r'\(([A-Z])\)$', full_label)
        if match:
            label = match.group(1)  # Extract the letter in parentheses
        else:
            # Fallback: use first letter if no parentheses found
            label = full_label[0] if full_label else "N"
        
        # Colour by the letter of the label's group
        label_colors = PARALLEL_LABEL_COLORS
        
        # Parallel multi mode: label all beats between two vertical lines
        if self._selection_mode == 'parallel_multi' and self._multi_line1_x is not None and self._multi_line2_x is not None:
            # Convert line positions to timestamps
            line1_x = self._multi_line1_x
            line2_x = self._multi_line2_x
            start_x = min(line1_x, line2_x)
            end_x = max(line1_x, line2_x)
            
            # Get reference canvas (Lead I)
            ref_canvas = None
            for canvas in self._canvases:
                if canvas.lead_name == 'I':
                    ref_canvas = canvas
                    break
            
            if ref_canvas:
                from PyQt5.QtCore import QPoint
                w = ref_canvas.width()
                if w > 0:
                    start_x_local = ref_canvas.mapFrom(self._canvas_frame, QPoint(start_x, 0)).x()
                    end_x_local = ref_canvas.mapFrom(self._canvas_frame, QPoint(end_x, 0)).x()
                    start_x_local = max(0, min(w, start_x_local))
                    end_x_local = max(0, min(w, end_x_local))
                    
                    # Convert to timestamps
                    start_sec = ref_canvas._start_sec
                    data_len = len(ref_canvas._data) if hasattr(ref_canvas, '_data') else 0
                    if data_len > 0:
                        end_sec = start_sec + data_len / ref_canvas._fs
                        start_ts = start_sec + (start_x_local / w) * (end_sec - start_sec)
                        end_ts = start_sec + (end_x_local / w) * (end_sec - start_sec)
                        
                        # Label all beats in this range for all leads
                        import time
                        batch_id = int(time.time() * 1000)  # Unique ID for this batch
                        
                        print(f"[Full Disclosure] Parallel multi marking: label='{label}', start_ts={start_ts:.3f}s, end_ts={end_ts:.3f}s")

                        # The beats this marking labels: the detected R peaks
                        # between the two lines (the same list the per-canvas
                        # loop below snaps to). The structured event carries
                        # them ('beat_timestamps') so it is handed to the
                        # strip only while one of them is on screen, never
                        # for the flat drag range alone
                        # (_structured_events_for_canvas). Replaced below by
                        # the times the beats are stored under once the
                        # engine's beats have been labelled.
                        batch_beats = sorted(float(p) for p in (getattr(self, '_detected_r_peaks', None) or [])
                                             if start_ts <= p <= end_ts)
                        structured_event = None

                        # Add structured event for entire waveform coloring (non-NSR labels only)
                        if label != 'N':
                            if not hasattr(self._engine, '_structured_events'):
                                self._engine._structured_events = []

                            structured_event = {
                                'timestamp': start_ts,
                                'end_timestamp': end_ts,
                                'label': label,  # Use short code (S, V, AF, P, C, T, A, X) for waveform coloring
                                'label_full': full_label,  # Store full label for reporting
                                'color': label_colors.get(label, "#FFFF00"),
                                'event_type': label,
                                'source': 'manual_parallel_multi',  # Track source for debugging
                                'batch_id': batch_id,              # the beats' batch (restore matches on it)
                                'beat_timestamps': batch_beats
                            }
                            self._engine._structured_events.append(structured_event)
                            self._event_index_dirty = True
                            
                            print(f"[Full Disclosure] Parallel multi: Added structured event from {start_ts:.3f}s to {end_ts:.3f}s")
                            print(f"[Full Disclosure] Event: code='{label}', label='{full_label}', color='{label_colors.get(label, '#FFFF00')}'")
                            print(f"[Full Disclosure] Total events: {len(self._engine._structured_events)}")
                            
                            # Ensure events are sorted by timestamp for bisect to work correctly
                            self._engine._structured_events.sort(key=lambda x: float(x.get('timestamp', 0.0)))
                            
                            # Refresh UI to apply waveform coloring
                            self._update_canvases(self._current_start)
                        else:
                            print(f"[Full Disclosure] NSR label selected - skipping waveform coloring, only QRS peaks will be colored")
                        
                        # Also label individual beats for report timeline
                        for canvas in self._canvases:
                            if not hasattr(canvas, '_beat_annotations') or canvas._beat_annotations is None:
                                canvas._beat_annotations = []
                            
                            # Find all detected beats in the time range
                            beats_in_range = []
                            if hasattr(self, '_detected_r_peaks') and self._detected_r_peaks:
                                for peak_ts in self._detected_r_peaks:
                                    if start_ts <= peak_ts <= end_ts:
                                        beats_in_range.append(peak_ts)
                            
                            # Label each beat in range
                            snap_tolerance_sec = 0.15
                            for target_ts in beats_in_range:
                                found = False
                                for beat in canvas._beat_annotations:
                                    if abs(beat['timestamp'] - target_ts) < snap_tolerance_sec:
                                        beat['label'] = full_label
                                        beat['color'] = label_colors.get(label, "#FFFF00")
                                        beat['is_manual'] = True
                                        beat['marking_mode'] = 'parallel_multi'
                                        beat['batch_id'] = batch_id
                                        found = True
                                        break
                                
                                if not found:
                                    new_beat = {
                                        'timestamp': target_ts,
                                        'label': full_label,
                                        'color': label_colors.get(label, "#FFFF00"),
                                        'is_manual': True,
                                        'marking_mode': 'parallel_multi',
                                        'batch_id': batch_id
                                    }
                                    canvas._beat_annotations.append(new_beat)
                        
                        # Update engine metrics so manual beats persist across redraws/scrolling
                        if hasattr(self._engine, '_metrics') and self._engine._metrics:
                            for target_ts in beats_in_range:
                                engine_beat_found = False
                                for m in self._engine._metrics:
                                    all_beats = m.get('all_beats', [])
                                    for engine_beat in all_beats:
                                        if abs(float(engine_beat.get('timestamp', 0.0)) - target_ts) < snap_tolerance_sec:
                                            engine_beat['label'] = full_label
                                            engine_beat['color'] = label_colors.get(label, "#FFFF00")
                                            engine_beat['is_manual'] = True
                                            engine_beat['marking_mode'] = 'parallel_multi'
                                            engine_beat['batch_id'] = batch_id
                                            engine_beat_found = True
                                            break
                                    if engine_beat_found:
                                        break
                                
                                if not engine_beat_found and self._engine._metrics:
                                    added = False
                                    for m in self._engine._metrics:
                                        m_start = float(m.get('start_sec', 0.0))
                                        m_dur = float(m.get('duration', 3600.0))
                                        if m_start <= target_ts <= m_start + m_dur:
                                            m.setdefault('all_beats', []).append({
                                                'timestamp': target_ts,
                                                'label': full_label,
                                                'color': label_colors.get(label, "#FFFF00"),
                                                'is_manual': True,
                                                'marking_mode': 'parallel_multi',
                                                'batch_id': batch_id
                                            })
                                            added = True
                                            break
                                    if not added:
                                        self._engine._metrics[0].setdefault('all_beats', []).append({
                                            'timestamp': target_ts,
                                            'label': full_label,
                                            'color': label_colors.get(label, "#FFFF00"),
                                            'is_manual': True,
                                            'marking_mode': 'parallel_multi',
                                            'batch_id': batch_id
                                        })
                            self._beat_index_dirty = True

                        # The event's beats as the engine stores them (a beat
                        # already there keeps its own time, within the 0.15 s
                        # snap): the same times _beats_in_window hands the
                        # strip and manual_beats.json saves, so "on screen"
                        # means the same thing in _structured_events_for_canvas
                        # and in the strip.
                        if structured_event is not None:
                            stored = sorted(float(b.get('timestamp', 0.0))
                                            for m in (getattr(self._engine, '_metrics', None) or [])
                                            for b in m.get('all_beats', []) if b.get('batch_id') == batch_id)
                            if stored:
                                structured_event['beat_timestamps'] = stored

                        print(f"[Full Disclosure] Labeled all beats between {start_ts:.3f}s and {end_ts:.3f}s as '{label}'")
                        
                        # Clear vertical lines
                        self._multi_line1_x = None
                        self._multi_line2_x = None
                        if hasattr(self, '_vertical_line_overlay'):
                            self._vertical_line_overlay.clear_line()
                        
                        # Update all canvases
                        for canvas in self._canvases:
                            canvas.update()
                        
                        # Save manual beats
                        self._save_manual_beats()
                        return
        
        # Original single beat labeling logic
        # Find the beat at this position and update its label
        for canvas in self._canvases:
            if canvas.lead_name == 'I':
                from PyQt5.QtCore import QPoint
                local_x = canvas.mapFrom(self._canvas_frame, QPoint(click_x, 0)).x()
                local_x = max(0, min(canvas.width(), local_x))
                # Get beat timestamp at this position
                w = canvas.width()
                if w > 0:
                    pct = local_x / float(w)
                    start_sec = canvas._start_sec
                    data_len = len(canvas._data) if hasattr(canvas, '_data') else 0
                    if data_len > 0:
                        end_sec = start_sec + data_len / canvas._fs
                        click_ts = start_sec + pct * (end_sec - start_sec)
                        
                        # --- Snap click_ts to nearest detected R-peak ---
                        snapped_ts = click_ts
                        snap_tolerance_sec = 0.15  # 150ms tolerance
                        
                        # Try snapping to parent dialog's detected peaks first
                        if hasattr(self, '_detected_r_peaks') and self._detected_r_peaks:
                            best_dist = snap_tolerance_sec
                            for peak_ts in self._detected_r_peaks:
                                dist = abs(peak_ts - click_ts)
                                if dist < best_dist:
                                    best_dist = dist
                                    snapped_ts = peak_ts
                        
                        # Determine target timestamps: all selected beats, or just the clicked one
                        target_timestamps = []
                        if hasattr(canvas, '_selected_beats') and canvas._selected_beats:
                            target_timestamps = canvas._selected_beats
                        else:
                            target_timestamps = [snapped_ts]

                        # Ensure _beat_annotations list exists
                        if not hasattr(canvas, '_beat_annotations') or canvas._beat_annotations is None:
                            canvas._beat_annotations = []
                        
                        for target_ts in target_timestamps:
                            # Try to find existing annotation within tolerance
                            found = False
                            for beat in canvas._beat_annotations:
                                if abs(beat['timestamp'] - target_ts) < snap_tolerance_sec:
                                    beat['label'] = full_label
                                    beat['color'] = label_colors.get(label, "#FFFF00")
                                    beat['is_manual'] = True
                                    # Set marking_mode based on current selection mode
                                    if self._selection_mode == 'parallel_single':
                                        beat['marking_mode'] = 'parallel_single'
                                    print(f"[Full Disclosure] Updated beat at {target_ts:.3f}s as '{full_label}'")
                                    found = True
                                    break
                            
                            # If no existing annotation found, create one at the target position
                            if not found:
                                new_beat = {
                                    'timestamp': target_ts,
                                    'label': full_label,
                                    'color': label_colors.get(label, "#FFFF00"),
                                    'is_manual': True
                                }
                                # Set marking_mode based on current selection mode
                                if self._selection_mode == 'parallel_single':
                                    new_beat['marking_mode'] = 'parallel_single'
                                canvas._beat_annotations.append(new_beat)
                                print(f"[Full Disclosure] Created new beat annotation at {target_ts:.3f}s as '{full_label}'")
                                
                            # Update engine metrics for persistence across scrolling
                            if hasattr(self._engine, '_metrics'):
                                engine_beat_found = False
                                for m in self._engine._metrics:
                                    all_beats = m.get('all_beats', [])
                                    for engine_beat in all_beats:
                                        if abs(float(engine_beat.get('timestamp', 0.0)) - target_ts) < snap_tolerance_sec:
                                            engine_beat['label'] = full_label
                                            engine_beat['is_manual'] = True
                                            engine_beat_found = True
                                            break
                                    if engine_beat_found:
                                        break
                                
                                if not engine_beat_found and self._engine._metrics:
                                    added = False
                                    for m in self._engine._metrics:
                                        m_start = float(m.get('start_sec', 0.0))
                                        m_dur = float(m.get('duration', 3600.0))
                                        if m_start <= target_ts <= m_start + m_dur:
                                            m.setdefault('all_beats', []).append({
                                                'timestamp': target_ts,
                                                'label': full_label,
                                                'is_manual': True
                                            })
                                            added = True
                                            break
                                    if not added:
                                        self._engine._metrics[0].setdefault('all_beats', []).append({
                                            'timestamp': target_ts,
                                            'label': full_label,
                                            'is_manual': True
                                        })
                                    # A beat was added -> cached windowed index is stale
                                    self._beat_index_dirty = True
                        
                        # Keep sorted by timestamp for consistent rendering
                        canvas._beat_annotations.sort(key=lambda b: b['timestamp'])
                        
                        # Propagate the updated beat_annotations to ALL other canvases
                        # so that QRS peak colors are updated across every lead strip.
                        for c in self._canvases:
                            if c is not canvas:
                                if not hasattr(c, '_beat_annotations') or c._beat_annotations is None:
                                    c._beat_annotations = []
                                
                                for target_ts in target_timestamps:
                                    # Update or insert the annotation for this beat in each canvas
                                    beat_found_in_c = False
                                    for b in c._beat_annotations:
                                        if abs(b['timestamp'] - target_ts) < snap_tolerance_sec:
                                            b['label'] = full_label
                                            b['color'] = label_colors.get(label, "#FFFF00")
                                            b['is_manual'] = True
                                            beat_found_in_c = True
                                            break
                                    if not beat_found_in_c:
                                        c._beat_annotations.append({
                                            'timestamp': target_ts,
                                            'label': full_label,
                                            'color': label_colors.get(label, "#FFFF00"),
                                            'is_manual': True
                                        })

                                c._beat_annotations.sort(key=lambda b: b['timestamp'])
                            c.update()
                break
        
        # Persist all manual beat edits to disk so the report generator can read them
        self._save_manual_beats()
        
        # Update the arrhythmia status label at the bottom to reflect the newly marked beats
        self._update_time_and_arrhythmia_labels(self._current_start, self._current_start + self._window_sec)
    
    def _save_manual_beats(self):
        """Write all manually-edited beat annotations to manual_beats.json in the session dir."""
        import json
        try:
            session_dir = os.path.dirname(self._engine.ecgh_path)
            manual_beats_path = os.path.join(session_dir, 'manual_beats.json')
            
            # Collect all beats from engine._metrics and lead_i_canvas
            all_beats = []
            label_colors_map = PARALLEL_LABEL_COLORS      # by the label's letter
            
            seen = set()
            
            # 1. First add from engine._metrics across whole recording
            if hasattr(self._engine, '_metrics') and self._engine._metrics:
                for m in self._engine._metrics:
                    for b in m.get('all_beats', []):
                        ts = float(b.get('timestamp', 0.0))
                        lbl = str(b.get('label', 'N'))
                        is_man = b.get('is_manual', False) or (b.get('marking_mode') is not None) or (b.get('batch_id') is not None)
                        if is_man:
                            seen.add(ts)
                            label_code = lbl
                            if '(' in lbl and ')' in lbl:
                                label_code = lbl.split('(')[1].split(')')[0]
                            beat_color = b.get('color') or label_colors_map.get(label_code, '#FFFF00')
                            beat_entry = {
                                'timestamp': ts,
                                'label': lbl,
                                'color': beat_color,
                                'is_manual': True
                            }
                            if b.get('batch_id') is not None:
                                beat_entry['batch_id'] = b.get('batch_id')
                            if b.get('marking_mode'):
                                beat_entry['marking_mode'] = b.get('marking_mode')
                            all_beats.append(beat_entry)

            # 2. Also check Lead-I canvas annotations for any beats in active view
            lead_i_canvas = None
            for c in self._canvases:
                if c.lead_name == 'I':
                    lead_i_canvas = c
                    break

            if lead_i_canvas and hasattr(lead_i_canvas, '_beat_annotations'):
                for b in lead_i_canvas._beat_annotations:
                    ts = float(b.get('timestamp', 0.0))
                    if ts not in seen:
                        lbl = str(b.get('label', 'N'))
                        is_man = b.get('is_manual', False) or (b.get('marking_mode') is not None) or (b.get('batch_id') is not None)
                        if is_man:
                            seen.add(ts)
                            saved_color = b.get('color', '')
                            if saved_color:
                                color = str(saved_color)
                            else:
                                label_code = lbl
                                if '(' in lbl and ')' in lbl:
                                    label_code = lbl.split('(')[1].split(')')[0]
                                color = label_colors_map.get(label_code, '#FFFF00')
                            
                            beat_entry = {
                                'timestamp': ts,
                                'label': lbl,
                                'color': color,
                                'is_manual': True
                            }
                            if b.get('batch_id') is not None:
                                beat_entry['batch_id'] = b.get('batch_id')
                            if b.get('marking_mode'):
                                beat_entry['marking_mode'] = b.get('marking_mode')
                            all_beats.append(beat_entry)

            
            all_beats.sort(key=lambda b: b['timestamp'])
            with open(manual_beats_path, 'w') as f:
                json.dump(all_beats, f, indent=2)
            print(f"[Full Disclosure] Saved {len(all_beats)} manual beats to {manual_beats_path}")
        except Exception as e:
            print(f"[Full Disclosure] Could not save manual beats: {e}")
    
    def _delete_beat_at_position(self, click_x: int):
        """Delete the beat at the clicked position (Parallel single), or, in
        Parallel multiple, the marking under the right-click: a Parallel
        multiple marking (_delete_multi_marking_at), else a beat marked on
        its own (_delete_lone_marked_beat_at)."""
        self._snapshot_state('delete_beat')

        # Parallel multiple: only the marking the right-click is on
        # (2026-12-17, the user: "jis marking pe right click ho wahi hate").
        # Was: the stretch between the two yellow lines, wherever the click
        # was -- a left click with the hand moving a pixel leaves two lines
        # there, so the marking under the right-click stayed (E66) -- and
        # with fewer than two lines every Parallel multiple marking starting
        # in the strip on screen.
        # A beat marked on its own in Parallel multiple (one left click or
        # none, then the label: _label_beat marks the one beat as Parallel
        # single does, no batch) is such a marking too (2026-12-17, the
        # user: "only one beat pr mark krega ... right click se delete
        # krega ... delete vo color vala kyu nhi ho rhaa"; E73).
        if self._selection_mode == 'parallel_multi':
            if not (self._delete_multi_marking_at(click_x)
                    or self._delete_lone_marked_beat_at(click_x)):
                # nothing deleted -> nothing for Undo to take back
                self._undo_stack.pop()
                if hasattr(self, 'btn_undo'):
                    self.btn_undo.setEnabled(bool(self._undo_stack))
            return
        
        # Original single beat deletion logic
        for canvas in self._canvases:
            if canvas.lead_name == 'I':
                from PyQt5.QtCore import QPoint
                local_x = canvas.mapFrom(self._canvas_frame, QPoint(click_x, 0)).x()
                local_x = max(0, min(canvas.width(), local_x))
                w = canvas.width()
                if w > 0 and hasattr(canvas, '_beat_annotations'):
                    pct = local_x / float(w)
                    start_sec = canvas._start_sec
                    data_len = len(canvas._data) if hasattr(canvas, '_data') else 0
                    if data_len > 0:
                        end_sec = start_sec + data_len / canvas._fs
                        click_ts = start_sec + pct * (end_sec - start_sec)
                        
                        # --- Snap click_ts to nearest detected R-peak ---
                        snapped_ts = click_ts
                        snap_tolerance_sec = 0.15
                        if hasattr(self, '_detected_r_peaks') and self._detected_r_peaks:
                            best_dist = snap_tolerance_sec
                            for peak_ts in self._detected_r_peaks:
                                dist = abs(peak_ts - click_ts)
                                if dist < best_dist:
                                    best_dist = dist
                                    snapped_ts = peak_ts

                        # Determine target timestamps: all selected beats, or just the clicked one
                        target_timestamps = []
                        if hasattr(canvas, '_selected_beats') and canvas._selected_beats:
                            target_timestamps = canvas._selected_beats
                        else:
                            target_timestamps = [snapped_ts]
                            
                        # Remove the target beats from ALL canvases
                        for c in self._canvases:
                            if hasattr(c, '_beat_annotations') and c._beat_annotations:
                                # Keep beats that DO NOT match any of the target timestamps
                                c._beat_annotations[:] = [
                                    b for b in c._beat_annotations 
                                    if not any(abs(b['timestamp'] - t_ts) < snap_tolerance_sec for t_ts in target_timestamps)
                                ]
                            c.update()
                            
                        # Remove from engine metrics for persistence across scrolling
                        if hasattr(self._engine, '_metrics'):
                            for m in self._engine._metrics:
                                if 'all_beats' in m:
                                    m['all_beats'] = [
                                        eb for eb in m['all_beats']
                                        if not any(abs(float(eb.get('timestamp', 0.0)) - t_ts) < snap_tolerance_sec for t_ts in target_timestamps)
                                    ]
                            # Beats were removed -> cached windowed index is stale
                            self._beat_index_dirty = True
                                    
                        # --- Also allow deleting MANUAL Arrhythmia Regions (Auto-detected badges protected) ---
                        if hasattr(self._engine, '_structured_events') and self._engine._structured_events:
                            # Find if click_ts falls inside an active arrhythmia region
                            events = self._engine._structured_events
                            to_remove = None
                            for i, ev in enumerate(events):
                                ev_ts = float(ev.get('timestamp', 0.0) or 0.0)
                                if ev_ts <= click_ts:
                                    next_ts = float(events[i+1].get('timestamp', 0.0) or 0.0) if i+1 < len(events) else (start_sec + 3600*24)
                                    if click_ts < next_ts:
                                        # Only allow deleting manually created structured events/badges
                                        is_manual_ev = ev.get('is_manual', False) or ev.get('source') in ['manual', 'manual_parallel_multi', 'restored_parallel_multi']
                                        if is_manual_ev:
                                            to_remove = ev
                                        break
                                        
                            if to_remove:
                                events.remove(to_remove)
                                self._event_index_dirty = True
                                print(f"[Full Disclosure] Deleted manual arrhythmia event: {to_remove.get('label')} at {to_remove.get('timestamp')}")
                                
                                # Re-update the canvases so the region coloring is removed immediately
                                self._update_canvases(self._current_start)
                                
        # Persist the deletion to disk
        self._save_manual_beats()

    def _lead_i_click_sec(self, click_x: int):
        """The recording time (s) at canvas-frame x `click_x`, read on Lead
        I's strip; None when it has no data on screen."""
        from PyQt5.QtCore import QPoint
        ref = next((c for c in self._canvases if c.lead_name == 'I'), None)
        data = getattr(ref, '_data', None)
        if ref is None or data is None or len(data) == 0 or ref.width() <= 0:
            return None
        w = ref.width()
        local_x = max(0, min(w, ref.mapFrom(self._canvas_frame, QPoint(int(click_x), 0)).x()))
        return ref._start_sec + (local_x / float(w)) * (len(data) / ref._fs)

    # A right-click this close (s) to a Parallel multiple marking's span is
    # on it: half the width of the QRS a marking colours (+/- 60 ms in
    # ECGStripCanvas), so a marking with its span on one beat is hit too.
    _MARKING_HIT_SEC = 0.06

    def _delete_multi_marking_at(self, click_x: int) -> bool:
        """Delete the one Parallel multiple marking under click_x (Delete in
        the right-click menu, Parallel multiple; E66): its structured event
        and its beats -- the ones carrying its batch_id -- from the strips,
        the engine and manual_beats.json. Where markings overlap, the one
        marked last (largest batch_id): its label is the one the beats
        there carry, and a marking made later inside an older one is
        picked over it.
        Nothing else: no other marking, not the yellow lines; nothing at
        all when no marking is under the click. True when one was
        deleted."""
        click_ts = self._lead_i_click_sec(click_x)
        if click_ts is None:
            return False

        marking_sources = ('manual_parallel_multi', 'restored_parallel_multi')
        events = getattr(self._engine, '_structured_events', None) or []
        hits = []
        for ev in events:
            if ev.get('source') not in marking_sources:
                continue
            s = float(ev.get('timestamp', 0.0) or 0.0)
            e = float(ev.get('end_timestamp', s) or s)
            s, e = min(s, e), max(s, e)
            if s - self._MARKING_HIT_SEC <= click_ts <= e + self._MARKING_HIT_SEC:
                hits.append(ev)
        if not hits:
            print(f"[Full Disclosure] Delete: no Parallel multiple marking at {click_ts:.3f}s -- nothing deleted")
            return False
        # the one marked last; a marking from before batch_ids counts as
        # older than any with one
        target = max(hits, key=lambda ev: ev.get('batch_id') or -1)
        batch_id = target.get('batch_id')
        beat_ts = [float(t) for t in (target.get('beat_timestamps') or [])]

        def in_marking(b):
            # its beats carry its batch_id; a beat marked again later
            # carries the newer marking's and stays
            if batch_id is not None:
                return b.get('batch_id') == batch_id
            return (b.get('is_manual', False) and
                    any(abs(float(b.get('timestamp', 0.0)) - t) < 0.02 for t in beat_ts))

        events[:] = [ev for ev in events
                     if not (ev is target or (batch_id is not None and ev.get('source') in marking_sources
                                              and ev.get('batch_id') == batch_id))]
        for c in self._canvases:
            if getattr(c, '_beat_annotations', None):
                c._beat_annotations[:] = [b for b in c._beat_annotations if not in_marking(b)]
            c.update()
        for m in (getattr(self._engine, '_metrics', None) or []):
            if 'all_beats' in m:
                m['all_beats'][:] = [b for b in m['all_beats'] if not in_marking(b)]
        if getattr(self, '_pending_manual_beats', None):
            self._pending_manual_beats[:] = [mb for mb in self._pending_manual_beats if not in_marking(mb)]
        self._beat_index_dirty = True
        self._event_index_dirty = True
        print(f"[Full Disclosure] Deleted Parallel multiple marking '{target.get('label_full', target.get('label'))}' "
              f"{float(target.get('timestamp', 0.0)):.3f}-{float(target.get('end_timestamp', 0.0)):.3f}s")
        # saved before the redraw, which reads the beats back
        self._save_manual_beats()
        self._update_canvases(self._current_start)
        return True

    # A right-click this close (s) to a beat marked on its own is on it: the
    # 150 ms _label_beat snapped the marking to its beat with (Parallel
    # single's Delete snaps with it too).
    _LONE_MARK_HIT_SEC = 0.15

    def _delete_lone_marked_beat_at(self, click_x: int) -> bool:
        """Delete, in Parallel multiple, the beat marked on its own nearest
        the right-click (within _LONE_MARK_HIT_SEC; E73): a manual beat
        that is not part of a Parallel multiple marking (no batch_id) --
        marked in Parallel multiple with fewer than two lines (one left
        click, or none: _label_beat then marks the one beat as Parallel
        single does) or in Parallel single. Taken out of the strips, the
        engine and manual_beats.json as Parallel single's Delete takes a
        beat out. One beat only; a beat that is not marked is never taken.
        True when one was deleted."""
        click_ts = self._lead_i_click_sec(click_x)
        if click_ts is None:
            return False

        def lone(b):
            return bool(b.get('is_manual', False)) and b.get('batch_id') is None

        def ts(b):
            return float(b.get('timestamp', 0.0) or 0.0)

        engine_lists = [m['all_beats'] for m in (getattr(self._engine, '_metrics', None) or [])
                        if m.get('all_beats')]
        strip_lists = [c._beat_annotations for c in self._canvases if getattr(c, '_beat_annotations', None)]
        near = [ts(b) for beats in engine_lists + strip_lists for b in beats
                if lone(b) and abs(ts(b) - click_ts) <= self._LONE_MARK_HIT_SEC]
        if not near:
            print(f"[Full Disclosure] Delete: no marked beat at {click_ts:.3f}s -- nothing deleted")
            return False
        target = min(near, key=lambda t: abs(t - click_ts))

        def drop_nearest(lists):
            # the one marked beat of this store nearest the target (a store
            # may hold it at a slightly different time, within the snap)
            found = [(beats, i) for beats in lists for i, b in enumerate(beats)
                     if lone(b) and abs(ts(b) - target) <= self._LONE_MARK_HIT_SEC]
            if found:
                beats, i = min(found, key=lambda bi: abs(ts(bi[0][bi[1]]) - target))
                label = beats[i].get('label')
                del beats[i]
                return label
            return None

        label = drop_nearest(engine_lists)
        for c in self._canvases:
            if getattr(c, '_beat_annotations', None):
                label = drop_nearest([c._beat_annotations]) or label
            c.update()
        if getattr(self, '_pending_manual_beats', None):
            drop_nearest([self._pending_manual_beats])
        self._beat_index_dirty = True
        print(f"[Full Disclosure] Deleted the beat marked '{label}' at {target:.3f}s")
        # saved before the redraw, which reads the beats back
        self._save_manual_beats()
        self._update_canvases(self._current_start)
        return True

    def _rebuild_beat_index(self):
        """Merge all_beats across every engine metric into one timestamp-sorted
        list + parallel numpy array, so windowed lookups can use bisect instead
        of a full linear scan. Call is cheap to skip via the dirty flag - only
        actually rebuilds when a beat was added/removed/restored since last time."""
        merged = []
        if hasattr(self._engine, '_metrics') and self._engine._metrics:
            for m in self._engine._metrics:
                merged.extend(m.get('all_beats', []))
        merged.sort(key=lambda b: float(b.get('timestamp', 0.0)))
        self._cached_beat_list = merged
        self._cached_beat_ts = np.array(
            [float(b.get('timestamp', 0.0)) for b in merged], dtype=np.float64
        )
        self._beat_index_dirty = False

    def _beats_in_window(self, start_sec, end_sec):
        """O(log n + k) windowed beat lookup (k = beats actually in range)."""
        if self._beat_index_dirty:
            self._rebuild_beat_index()
        if len(self._cached_beat_ts) == 0:
            return []
        import bisect
        lo = bisect.bisect_left(self._cached_beat_ts, start_sec)
        hi = bisect.bisect_right(self._cached_beat_ts, end_sec)
        return self._cached_beat_list[lo:hi]

    def _rebuild_event_index(self):
        """Same idea as _rebuild_beat_index but for structured (arrhythmia) events."""
        events = list(getattr(self._engine, '_structured_events', []) or [])
        events.sort(key=lambda e: float(e.get('timestamp', 0.0) or 0.0))
        self._cached_event_list = events
        self._cached_event_ts = np.array(
            [float(e.get('timestamp', 0.0) or 0.0) for e in events], dtype=np.float64
        )
        # Regions longer than _EVENT_REGION_PAD_SEC (e.g. a 20+ min Sinus
        # Tachycardia run on a multi-hour Holter) start before the padded
        # lower bound once you scroll past their first 10 minutes, so the
        # bisect slice in _structured_events_for_canvas drops them and the
        # colored overlay vanishes mid-segment. Keep them in a small side
        # list so they can be matched by overlap instead.
        self._cached_long_events = []
        for e in events:
            ev_start = float(e.get('timestamp', 0.0) or 0.0)
            ev_end = float(e.get('end_timestamp', e.get('end_ts', ev_start)) or ev_start)
            if ev_end - ev_start > self._EVENT_REGION_PAD_SEC:
                self._cached_long_events.append((ev_start, ev_end, e))
        self._event_index_dirty = False

    def _events_in_window(self, start_sec, end_sec):
        """O(log n + k) windowed structured-event lookup."""
        if self._event_index_dirty:
            self._rebuild_event_index()
        if len(self._cached_event_ts) == 0:
            return []
        import bisect
        lo = bisect.bisect_left(self._cached_event_ts, start_sec)
        hi = bisect.bisect_right(self._cached_event_ts, end_sec)
        return self._cached_event_list[lo:hi]

    def get_events_with_manual_priority(self, start_sec, end_sec):
        """
        Get all events in the window with MANUAL PRIORITY over AUTO-DETECTION.
        
        This method:
        1. Collects all manually marked beats (is_manual=True) in the time window
        2. Filters out any auto-detected events that overlap with manual marks (150ms tolerance)
        3. Returns combined list with manual marks taking precedence
        
        Returns:
            List[dict]: Combined events with manual marks suppressing overlapping auto marks
        """
        SUPPRESS_TOLERANCE_SEC = 0.15
        
        # 1. Collect manually marked beats
        manual_events = []
        manual_timestamps = set()
        lead_i_canvas = None
        if hasattr(self, '_canvases'):
            for c in self._canvases:
                if c.lead_name == 'I':
                    lead_i_canvas = c
                    break
        
        if lead_i_canvas and hasattr(lead_i_canvas, '_beat_annotations') and lead_i_canvas._beat_annotations:
            for b in lead_i_canvas._beat_annotations:
                ts = float(b.get('timestamp', 0.0))
                lbl = b.get('label', 'N')
                is_manual = b.get('is_manual', False)
                if lbl != 'N' and start_sec <= ts <= end_sec and is_manual:
                    manual_events.append({
                        'timestamp': ts,
                        'label': lbl,
                        'source': 'Manual',
                        'is_manual': True
                    })
                    manual_timestamps.add(round(ts, 2))
        
        # 2. Collect auto-detected events, suppressing those that overlap with manual marks
        auto_events = []
        for ev in self._events_in_window(start_sec, end_sec):
            ts = float(ev.get('timestamp', 0.0) or 0.0)
            
            # Check if this auto event falls within tolerance of any manual mark
            is_suppressed = False
            for manual_ts in manual_timestamps:
                if abs(ts - manual_ts) < SUPPRESS_TOLERANCE_SEC:
                    is_suppressed = True
                    break
            
            if not is_suppressed:
                auto_events.append({
                    'timestamp': ts,
                    'label': ev.get('label', 'Event'),
                    'source': 'Auto',
                    'is_manual': False
                })
        
        # Combine and return sorted by timestamp
        return sorted(manual_events + auto_events, key=lambda x: x['timestamp'])

    # Max plausible duration of a single colored arrhythmia region. Padding the
    # window query backward by this much catches events that *started* just
    # before the visible range but still extend into it, without falling back
    # to scanning the whole recording's event list (which is what previously
    # made ECGStripCanvas.paintEvent's structured-event loop scale with total
    # recording length instead of window size - the actual cause of drag lag
    # on large recordings).
    _EVENT_REGION_PAD_SEC = 600.0

    def _structured_events_for_canvas(self, start_sec, end_sec):
        """Structured events to hand to the canvases for this window only.

        Reuses the same sorted/cached index as _events_in_window but pads the
        lower bound so a long-running event that started slightly earlier
        still gets colored in, while still being bounded (not the full
        recording's event list) for large Holter recordings.
        """
        if self._event_index_dirty:
            self._rebuild_event_index()
        if len(self._cached_event_ts) == 0:
            return []
        import bisect
        padded_start = start_sec - self._EVENT_REGION_PAD_SEC
        lo = bisect.bisect_left(self._cached_event_ts, padded_start)
        hi = bisect.bisect_right(self._cached_event_ts, end_sec)
        window_events = self._cached_event_list[lo:hi]
        # Long regions that began before the padded bound but still overlap
        # the visible window (see _rebuild_event_index).
        long_hits = [e for ev_start, ev_end, e in getattr(self, '_cached_long_events', [])
                     if ev_start < padded_start and ev_end >= start_sec]
        combined = (long_hits + window_events) if long_hits else window_events

        # Hide every non-manual (auto-detected) region until the "Auto
        # Arrhythmia Detection" button has been clicked (see
        # self._auto_marking_visible in __init__). Manual markings always
        # pass through untouched.
        if not self._auto_marking_visible:
            combined = [e for e in combined if 'manual' in str(e.get('source', '')).lower()]
        else:
            combined = self._without_asystole_spans(combined)

        # A Parallel Multi beat marking carries its beats ('beat_timestamps',
        # set in _label_beat when it is made and in _update_canvases when it
        # is restored from manual_beats.json). Its span is the drag range,
        # which can reach the window while every one of its beats is still
        # past the edge. The strip (ECGStripCanvas.paintEvent) only knows
        # the beats on screen, finds none inside the span, and falls back
        # to painting the whole span: the flat line in the marking colour
        # (2026-11-27 18:23:50, scrolled to 18:24:10.85: yellow from the
        # drag start 18:24:18 to the strip end, the marked beat at
        # 18:24:20.9 just off screen). A beat marking with beats colours
        # beats only, so with none of them on screen it is not handed to
        # the strip at all. A marking with no beats at all keeps the
        # whole-span fallback, as before. Done here, not in the strip:
        # holter_widgets.py is in the Full Disclosure beats cache
        # fingerprint, and a change there marks every recording
        # "Not analyzed".
        #
        # A Parallel multiple Artifact (X) marking with beats is not handed
        # to the strip either: the strip colours an 'X' region over its
        # whole span (as Asystole), while its beats -- in every strip's beat
        # annotations with the marking's colour -- are coloured QRS +/- 60
        # ms by the strip's manual beat pass, as every other beat marking
        # (2026-12-17, the user: "artifact vale marking m bhi parallel
        # single or multi marking pe sirf QRS beats hi mark honi chaiye
        # jaise baaki k liye hota hai"). Its event stays in the engine
        # (Delete, restore, Undo use it). One with no beats keeps the
        # whole-span fallback, as every other marking.
        marking_sources = ('manual_parallel_multi', 'restored_parallel_multi')
        kept = []
        for e in combined:
            beats = e.get('beat_timestamps')
            if beats and not any(start_sec <= float(t) <= end_sec for t in beats):
                continue
            if beats and e.get('label') == 'X' and e.get('source') in marking_sources:
                continue
            kept.append(e)
        return kept

    # A piece of an auto region left over next to an Asystole span shorter
    # than this is dropped rather than drawn: no rhythm is established in
    # under a second, it is only the detector's window edge spilling past
    # the flatline.
    _ASYSTOLE_REMNANT_MIN_SEC = 1.0

    def _asystole_spans(self):
        """Sorted (start_sec, end_sec) of every Asystole segment found by
        the independent Asystole detector (self._asystole_segments)."""
        spans = []
        for seg in getattr(self, '_asystole_segments', []) or []:
            try:
                a_s = float(seg.get('start_sec', 0.0) or 0.0)
                a_e = float(seg.get('end_sec', a_s) or a_s)
            except (TypeError, ValueError, AttributeError):
                continue
            if a_e > a_s:
                spans.append((a_s, a_e))
        spans.sort()
        return spans

    def _without_asystole_spans(self, events):
        """Auto (non-manual) events with every Asystole span cut out of them.

        Display-only: Asystole comes from its own detector
        (self._asystole_segments) and is never merged into the auto-marking
        pipeline, so an auto rhythm region can still run straight across a
        flatline -- seen: Atrial Flutter 340.0-420.9 s over Asystole
        410.8-420.2 s, tinting the flatline and labelling it "Atrial Flutter
        | Asystole". With auto marking off the flatline shows only Asystole;
        this makes auto marking show it the same way. Returns copies --
        self._engine._structured_events, the detection cache and the report
        are untouched. Manual markings pass through as they are.
        """
        spans = self._asystole_spans()
        if not spans:
            return events

        result = []
        for ev in events:
            if not isinstance(ev, dict) or 'manual' in str(ev.get('source', '')).lower():
                result.append(ev)
                continue
            try:
                ev_s = float(ev.get('timestamp', 0.0) or 0.0)
                ev_e = float(ev.get('end_timestamp', ev.get('end_ts', ev_s)) or ev_s)
            except (TypeError, ValueError):
                result.append(ev)
                continue
            if not any(a_s < ev_e and a_e > ev_s for a_s, a_e in spans):
                result.append(ev)
                continue
            pieces = []
            cur = ev_s
            for a_s, a_e in spans:
                if a_e <= cur or a_s >= ev_e:
                    continue
                pieces.append((cur, a_s))
                cur = a_e
            pieces.append((cur, ev_e))
            for p_s, p_e in pieces:
                if p_e - p_s < self._ASYSTOLE_REMNANT_MIN_SEC:
                    continue
                piece = dict(ev)
                piece['timestamp'] = p_s
                piece['end_timestamp'] = p_e
                if 'end_ts' in piece:
                    piece['end_ts'] = p_e
                result.append(piece)
        return result

    def _add_auto_arrhythmia_segments(self, ref, visible_events, ref_end, span):
        """Add visual-only auto-arrhythmia regions; manual segments remain separate."""
        if ref is None or span <= 0:
            return
        # Order matters: `next()` below returns the FIRST matching key, and
        # matching is substring-based ('key in label_lower'). 'ventricular
        # tachycardia'/'vtach' must be checked before the bare 'tachycardia'
        # fallback, or a real "Ventricular Tachycardia" event (e.g. from
        # stored replay analysis) silently matches 'tachycardia' first and
        # renders as "Sinus Tachycardia" -- a lethal rhythm shown as a benign
        # rate label. Keep Ventricular Tachycardia visually distinct from
        # Ventricular Fibrillation; this function only maps an existing event
        # to its display label/color and does not classify the waveform.
        targets = {
            'ventricular fibrillation': ('Ventricular Fibrillation', '#FF3333'),
            'vfib': ('Ventricular Fibrillation', '#FF3333'),
            'supraventricular tachycardia (svt)': ('Supraventricular Tachycardia (SVT)', '#FFA500'),
            'ventricular tachycardia': ('Ventricular Tachycardia', '#E67E22'),
            'vtach': ('Ventricular Tachycardia', '#E67E22'),
            'atrial fibrillation': ('Atrial Fibrillation', '#B36BFF'),
            'afib': ('Atrial Fibrillation', '#B36BFF'),
            'atrial flutter': ('Atrial Flutter', '#FF69B4'),
            'aflutter': ('Atrial Flutter', '#FF69B4'),
            # Before the bare 'tachycardia' fallback, which would draw it as
            # Sinus Tachycardia.
            'atrial tachycardia': ('Atrial Tachycardia', '#FF7F50'),
            'sinus bradycardia': ('Sinus Bradycardia', '#00BFFF'),
            'bradycardia': ('Sinus Bradycardia', '#00BFFF'),
            'sinus tachycardia': ('Sinus Tachycardia', '#00FFFF'),
            'tachycardia': ('Sinus Tachycardia', '#00FFFF'),
            'sinus arrhythmia': ('Sinus Arrhythmia', '#F5DEB3'),
            # AV conduction blocks (auto_segment_arrthymia_detection.py's
            # _AV_COLORS). Exact full labels only, so a stored replay entry
            # like a bare "AV Block" isn't drawn as one of these degrees.
            'third-degree av block': ('Third-degree AV Block', '#C0FF00'),
            'second-degree av block (mobitz ii)': ('Second-degree AV Block (Mobitz II)', '#FF00FF'),
            'second-degree av block (2:1)': ('Second-degree AV Block (2:1)', '#DA70D6'),
            'second-degree av block (mobitz i)': ('Second-degree AV Block (Mobitz I)', '#4169E1'),
            'first-degree av block': ('First-degree AV Block', '#FFD700'),
        }
        # Bundle branch blocks (auto_segment_arrthymia_detection.py's
        # _BUNDLE_BRANCH_BLOCK_COLORS) are a QRS-shape layer drawn alongside the rhythm, so
        # they are merged in their own list: one sitting between two pieces
        # of a rhythm must not stop those pieces merging as before.
        # "incomplete ..." keys come first: "complete ..." is a substring.
        bundle_branch_block_targets = {
            'incomplete right bundle branch block': ('Incomplete Right Bundle Branch Block', '#9E9E9E'),
            'incomplete left bundle branch block': ('Incomplete Left Bundle Branch Block', '#76D7C4'),
            'complete right bundle branch block': ('Complete Right Bundle Branch Block', '#E0E0E0'),
            'complete left bundle branch block': ('Complete Left Bundle Branch Block', '#1ABC9C'),
            # Artifact (auto_segment_arrthymia_detection.py's Artifact rule)
            # gets no segment band: ECGStripCanvas colours only its visible
            # wiggle on the waveform instead.
        }
        # The auto detector's plain rate labels (no sinus P/PR/QRS) and its
        # Unidentified frames (no heart signal to read): exact label, 'Auto'
        # source only -- the 'bradycardia' / 'tachycardia' fallbacks above
        # still draw any other source's bare label as Sinus Bradycardia /
        # Tachycardia.
        plain_rate_targets = {
            'bradycardia': ('Bradycardia', '#20B2AA'),
            'tachycardia': ('Tachycardia', '#F08080'),
            # Unidentified gets no band/text here on the strip -- it stays
            # only in the bottom-right "Arrhythmia: ... at HH:MM:SS" readout
            # (see the active_auto label set further below, which still
            # includes 'unidentified' and is unchanged).
        }
        reader_start = getattr(getattr(self._engine, '_reader', None), 'start_time', None)
        regions = []
        bundle_branch_block_regions = []
        for ev in sorted(visible_events or [], key=lambda item: float(item.get('timestamp', 0.0) or 0.0)):
            label_raw = str(ev.get('label', ev.get('type', '')) or '')
            label_lower = label_raw.lower()
            bundle_branch_block_match = next((value for key, value in bundle_branch_block_targets.items() if key in label_lower), None)
            plain_rate_match = (plain_rate_targets.get(label_lower.strip())
                                if str(ev.get('source', '')).lower() == 'auto' else None)
            match = bundle_branch_block_match or plain_rate_match \
                or next((value for key, value in targets.items() if key in label_lower), None)
            if match is None:
                continue
            start_sec = float(ev.get('timestamp', 0.0) or 0.0)
            end_sec = float(ev.get('end_timestamp', ev.get('end_ts', start_sec)) or start_sec)
            if end_sec <= start_sec:
                continue
            group = bundle_branch_block_regions if bundle_branch_block_match else regions
            # a doctor's relabel (auto_segment_edits) marks the drawn region
            info = {'edited': bool(ev.get('edited')), 'original_label': str(ev.get('original_label', '') or '')}
            if group and group[-1][2][0] == match[0] and start_sec <= group[-1][1] + 0.5:
                prev_info = group[-1][3]
                merged_info = {'edited': prev_info['edited'] or info['edited'],
                               'original_label': prev_info['original_label'] or info['original_label']}
                group[-1] = (group[-1][0], max(group[-1][1], end_sec), match, merged_info)
            else:
                group.append((start_sec, end_sec, match, info))

        bundle_branch_block_names = {value[0] for value in bundle_branch_block_targets.values()}
        for start_sec, end_sec, match, info in regions + bundle_branch_block_regions:
            # Clip only for drawing; retain the true event times in the overlay metadata.
            draw_start = max(start_sec, ref._start_sec)
            draw_end = min(end_sec, ref_end)
            if draw_end <= draw_start:
                continue
            sx = int(((draw_start - ref._start_sec) / span) * ref.width())
            ex = int(((draw_end - ref._start_sec) / span) * ref.width())
            from PyQt5.QtCore import QPoint
            sx = ref.mapTo(self._canvas_frame, QPoint(sx, 0)).x()
            ex = ref.mapTo(self._canvas_frame, QPoint(ex, 0)).x()

            # The label is anchored to the segment's own true midpoint in
            # TIME, not to the midpoint of whatever fraction of it happens
            # to be visible right now (sx/ex above are clamped to the
            # current viewport, so a segment longer than one screen would
            # otherwise freeze its label at screen-center for as long as
            # you're scrolled anywhere inside it). Mapping the true
            # midpoint through the same pixel formula WITHOUT that
            # viewport clamp gives it a real, fixed position in time --
            # out past either edge while it's not in view yet, sliding in
            # from the right as the recording scrolls forward through it,
            # crossing the middle, then sliding out past the left, exactly
            # like the waveform itself moves.
            true_mid_sec = (start_sec + end_sec) / 2.0
            true_mid_x = int(((true_mid_sec - ref._start_sec) / span) * ref.width())
            true_mid_x = ref.mapTo(self._canvas_frame, QPoint(true_mid_x, 0)).x()

            start_time = end_time = ''
            if reader_start:
                start_time = datetime.fromtimestamp(reader_start + start_sec).strftime('%H:%M:%S')
                end_time = datetime.fromtimestamp(reader_start + end_sec).strftime('%H:%M:%S')
            self._segment_overlay.add_segment(
                sx, ex, start_sec, end_sec, match[0], match[1],
                start_time, end_time, auto=True, true_mid_x=true_mid_x,
                layer=1 if match[0] in bundle_branch_block_names else 0,
                edited=info['edited'], original_label=info['original_label'],
            )

    def _scroll_throttle_interval(self):
        """Minimum seconds between live redraws while dragging: the last
        frame's own cost plus a tenth, between 16 ms (a 60 Hz screen cannot
        show more) and 60 ms. Was a table by window size (30 / 45 / 60 ms)
        that asked for frames the machine could not deliver -- a 10 s frame
        cost 150-240 ms (2026-12-10), so the handle ran ahead and the trace
        caught up in jumps. Pacing by the measured frame keeps the trace on
        the handle on any machine and window."""
        last = float(getattr(self, '_last_frame_cost', 0.0) or 0.0)
        return min(0.060, max(0.016, 1.1 * last))

    def _on_scrollbar_pressed(self):
        self._is_scrubbing = True

    def _on_scrollbar_released(self):
        self._is_scrubbing = False
        # Do one full-detail, un-throttled pass at the final position so the
        # arrhythmia label / segment overlay are guaranteed accurate once the
        # user lets go, even if a scrub frame was skipped right before release.
        self._pending_scroll_val = self.time_scrollbar.value()
        self._process_scroll_update(force_extras=True)

    def _on_scrollbar_moved(self, val):
        self._pending_scroll_val = val
        if self._scroll_timer.isActive():
            return  # a frame is already queued - it will pick up the latest value
        import time
        now = time.time()
        interval = self._scroll_throttle_interval()
        remaining = interval - (now - self._last_scroll_time)
        # Always hand off to the event loop via singleShot(0, ...) instead of
        # calling _process_scroll_update() directly here. Direct calls run
        # inside QScrollBar's own mouse-move handling, so a slow frame blocks
        # the same call stack that's supposed to move the handle - that's
        # what causes the wave redraw to fall behind the mouse and jump/catch
        # up instead of tracking it smoothly. Deferring by 0ms still runs
        # essentially immediately when we're not throttling, but lets Qt
        # process the pending mouse-move/paint events first.
        delay_ms = 0 if remaining <= 0 else int(remaining * 1000)
        self._scroll_timer.start(max(0, delay_ms))

    def _on_scroll_timer_timeout(self):
        self._process_scroll_update()

    def _process_scroll_update(self, force_extras=False):
        if self._pending_scroll_val is None:
            return
        val = self._pending_scroll_val
        self._pending_scroll_val = None
        import time
        now = time.time()
        self._last_scroll_time = now

        start_sec = float(val) / 100.0

        # Clear any selected beats and vertical lines when scrolling
        self._drag_start_x = None
        self._drag_current_x = None
        self._is_dragging = False
        self._drag_start_timestamp = None

        # Clear vertical lines from overlay
        if hasattr(self, '_vertical_line_overlay'):
            self._vertical_line_overlay.clear_line()

        # Clear beat selection from all canvases
        for canvas in self._canvases:
            canvas._clicked_beat_timestamp = None
            canvas._clicked_beat_label = None
            canvas._clicked_beat_x_pos = None
            canvas._selected_beats = []
            canvas.update()

        # While actively scrubbing, only recompute the arrhythmia/event label
        # and reposition the segment overlay at a reduced cadence - both do
        # extra list building/sorting on top of the waveform redraw, and
        # skipping them on in-between frames keeps each frame cheap so the
        # wave itself stays in sync with the handle. They're always brought
        # up to date on release (see _on_scrollbar_released) and whenever
        # we're not scrubbing (tab change, programmatic seek, etc).
        do_extras = force_extras or (not self._is_scrubbing) or \
            (now - self._last_extras_time >= self._EXTRAS_MIN_INTERVAL)

        self._update_canvases(start_sec, update_extras=do_extras)
        # Paces the next frame (_scroll_throttle_interval). Full frames (the
        # extras, lead I's own beat detection) are not what the in-between
        # frames cost, so they do not set the pace.
        if not do_extras:
            self._last_frame_cost = time.time() - now

        if do_extras:
            self._last_extras_time = now

    def _on_time_tab_changed(self, index):
        text = self.time_tabs.tabText(index)
        speed_scale = 25.0 / max(1.0, float(self._paper_speed))
        if "30 Sec" in text: self._window_sec = 30.0 * speed_scale
        elif "1 Min" in text: self._window_sec = 60.0 * speed_scale
        elif "2 Min" in text: self._window_sec = 120.0 * speed_scale
        # elif "5 Min" in text: self._window_sec = 300.0
        # elif "10 Min" in text: self._window_sec = 600.0
        # elif "15 Min" in text: self._window_sec = 900.0
        else: self._window_sec = self._BASE_WIN_SEC * speed_scale
        
        # Clear any selected beats and vertical lines when tab changes
        self._drag_start_x = None
        self._drag_current_x = None
        self._is_dragging = False
        self._drag_start_timestamp = None
        
        # Clear vertical lines from overlay
        if hasattr(self, '_vertical_line_overlay'):
            self._vertical_line_overlay.clear_line()
        
        # Clear beat selection from all canvases
        for canvas in self._canvases:
            canvas._clicked_beat_timestamp = None
            canvas._clicked_beat_label = None
            canvas._clicked_beat_x_pos = None
            canvas._selected_beats = []
            canvas.update()
        
        # TODO: Overlay mouse enable disabled for now
        # Always enable mouse on overlay for dragging
        # self.overlay.set_mouse_enabled(True)
        
        # Preserve current start position, just ensure it's within bounds
        max_start = max(0.0, self._engine.duration_sec - self._window_sec)
        self._current_start = max(0.0, min(self._current_start, max_start))
        
        self._update_scrollbar_range()
        self.time_scrollbar.setValue(int(self._current_start * 100))
        self._update_canvases(self._current_start)

    def _update_pr_qrs_label(self, start_sec: float, end_sec: float):
        """PR / QRS / QT of the visible frame, beat by beat on the recording
        (pqrst_measure.measure_beats), shown only where they can be read for
        the frame's rhythm (pqrst_measure.summarize): '--' for a value that
        is not measurable -- no P in AFib / Flutter / VFib / VT / SVT /
        Third-degree AV Block, no QRS / QT in VFib, no QT in Atrial Flutter
        (the F waves hide the T end), fewer than 75% of the
        beats measured or their spread too wide, a noisy frame or one with
        no heart signal (the same waveform on every lead; QRS is still
        shown there in a Ventricular Tachycardia segment) -- and the PR
        range in Mobitz I. Rhythms are the auto-marked segments in the frame
        (only once "Auto Arrhythmia Detection" has been clicked), and its
        Atrial Flutter segments, auto or manual, also before the click
        (auto_segment_edits.rhythm_spans; 2026-12-08). PVC beats
        (ectopic_beats_detector 'V') are left out when >= 2 other beats
        remain, so the values are the dominant beats'. Called on every
        scroll frame (while the scrollbar is dragged too) and window
        change. Display only.

        The window's own measurement (pqrst_measure.measure_beats +
        frame_status) runs in a worker process with its own reader of the
        same file (pqrst_frame_worker; 2026-12-10/11): on the GUI thread it
        took 0.5-1.2 s for a 10 s frame and 3+ s for a 2 Min frame
        (2026-12-10_10-54-52) on every scroll frame -- by far the biggest
        cost of a scroll. Until it is in, the header shows the frame from
        the analysis' per-beat measurements of the whole recording
        (_PqrstRecordingBeats: at once, the same header in nearly every
        frame, see there), so it keeps changing with the scroll as it did
        before; without those it keeps its last text. One window is measured
        at a time, always the latest on screen (frames scrolled past are
        skipped), and the release of the scrollbar ends on the window's own
        values. Frames already measured (_pqrst_frame_cache) show at once."""
        if not hasattr(self, 'lbl_pr_qrs'):
            return
        try:
            reader = getattr(getattr(self, '_engine', None), '_reader', None) or getattr(self, '_reader', None)
            if reader is None:
                self.lbl_pr_qrs.setText("PR: --   QRS: --   QT: --")
                return
            key = (round(float(start_sec), 3), round(float(end_sec), 3))
            cache = getattr(self, '_pqrst_frame_cache', None)
            if cache is None:
                cache = self._pqrst_frame_cache = {}
            self._pqrst_wanted = (key, float(start_sec), float(end_sec))
            if key not in cache:
                path = getattr(reader, 'path', None)
                if path:
                    if getattr(getattr(self, '_pqrst_recording_beats', None), 'path', None) != path:
                        self._pqrst_recording_beats = _PqrstRecordingBeats(path)
                    quick = self._pqrst_recording_beats.window(float(start_sec), float(end_sec))
                    if quick is not None:
                        self._render_pr_qrs_label(start_sec, end_sec, reader, *quick)
                self._start_pqrst_measure(reader)
                return
            self._render_pr_qrs_label(start_sec, end_sec, reader, *cache[key])
        except Exception as e:
            print(f"[Full Disclosure] PR/QRS/QT label error: {e}")
            self.lbl_pr_qrs.setText("PR: --   QRS: --   QT: --")

    def _start_pqrst_measure(self, reader):
        """Measure the wanted frame (_pqrst_wanted) off the GUI thread, one
        at a time; _on_pqrst_measured takes the result and starts the next
        wanted one, so while the scrollbar is dragged the latest window on
        screen is measured and the ones scrolled past are skipped. The
        measurement is pure Python -- even on its own thread it held the GIL
        and the scroll frames went 80-650 ms (2026-12-11, real dialog
        offscreen) -- so it runs in a worker PROCESS (pqrst_frame_worker,
        own GIL), and on a thread only where no process can be had."""
        if getattr(self, '_pqrst_running', False):
            return      # _on_pqrst_measured picks up _pqrst_wanted when it is done
        if getattr(self, '_pqrst_bridge', None) is None:
            self._pqrst_bridge = _PqrstFrameBridge(self)
            self._pqrst_bridge.done.connect(self._on_pqrst_measured)
        key, start_sec, end_sec = self._pqrst_wanted
        path = getattr(reader, 'path', None)
        bridge = self._pqrst_bridge
        self._pqrst_running = True

        def deliver(result):
            try:
                bridge.done.emit(result)
            except RuntimeError:
                pass        # the dialog is gone

        try:
            from . import pqrst_frame_worker
        except ImportError:
            from ecg.holter import pqrst_frame_worker
        future = pqrst_frame_worker.submit(path, start_sec, end_sec) if path else None
        if future is not None:
            def on_done(f, key=key):
                try:
                    beats, status = f.result()
                except Exception as e:
                    print(f"[Full Disclosure] PR/QRS/QT measurement (process): {e}")
                    pqrst_frame_worker.reset_after_failure()
                    beats, status = [], 'ok'
                deliver((key, beats, status))
            future.add_done_callback(on_done)
            return

        def run():
            own = None
            try:
                from .pqrst_measure import measure_beats, frame_status
                try:
                    from .file_format import ECGHFileReader
                    own = ECGHFileReader(path) if path else None
                except Exception:
                    own = None
                rd = own if own is not None else reader
                result = (key, measure_beats(rd, start_sec, end_sec), frame_status(rd, start_sec, end_sec))
            except Exception as e:
                print(f"[Full Disclosure] PR/QRS/QT measurement: {e}")
                result = (key, [], 'ok')
            finally:
                try:
                    if own is not None:
                        own.close()
                except Exception:
                    pass
            deliver(result)

        self._pqrst_thread = threading.Thread(target=run, name="fd-pqrst-frame", daemon=True)
        self._pqrst_thread.start()

    def _on_pqrst_measured(self, result):
        """A frame's PR / QRS / QT measurement is in (GUI thread): cache it,
        show it if that frame is still on screen, measure the next wanted.
        A frame the scroll has already moved past is still shown when the
        recording's per-beat measurements are not there to show the frame
        on screen (_PqrstRecordingBeats): while the scrollbar is dragged the
        header then follows the scroll ~0.2 s behind (10 s window) instead
        of holding its old text until the release."""
        self._pqrst_running = False
        try:
            key, beats, status = result
            cache = getattr(self, '_pqrst_frame_cache', None)
            if cache is None:
                cache = self._pqrst_frame_cache = {}
            if len(cache) > 256:
                cache.clear()
            cache[key] = (beats, status)
            wanted = getattr(self, '_pqrst_wanted', None)
            reader = getattr(getattr(self, '_engine', None), '_reader', None) or getattr(self, '_reader', None)
            if wanted is None or reader is None:
                return
            if wanted[0] == key:
                self._render_pr_qrs_label(wanted[1], wanted[2], reader, beats, status)
            elif wanted[0] in cache:
                self._render_pr_qrs_label(wanted[1], wanted[2], reader, *cache[wanted[0]])
            else:
                source = getattr(self, '_pqrst_recording_beats', None)
                if source is None or source.window(wanted[1], wanted[2]) is None:
                    self._render_pr_qrs_label(key[0], key[1], reader, beats, status)
                self._start_pqrst_measure(reader)
        except Exception as e:
            print(f"[Full Disclosure] PR/QRS/QT label error: {e}")

    def _render_pr_qrs_label(self, start_sec: float, end_sec: float, reader, beats, status):
        """The PR / QRS / QT text for a measured frame (see
        _update_pr_qrs_label for the rules)."""
        try:
            from .pqrst_measure import summarize
            beats = list(beats or [])
            # PR / QRS / QT are the dominant (sinus) beats' intervals: a PVC
            # has no PR (it does not start from a P wave -- the search then
            # took the previous T for one, PR 290 ms beside 164), and its
            # own QRS / QT (160 / 370 ms beside 90 / 338) are not the
            # patient's conduction. With PVCs in the frame the beats' spread
            # failed the display check and all three read '--' (ventricular
            # trigeminy / bigeminy, 2026-11-12_09-49-20). The ectopic beats
            # detector's V beats are left out when >= 2 other beats remain;
            # a frame that is (nearly) all V -- a ventricular run -- keeps
            # all its beats, as before.
            v_times = self._ectopic_v_times()
            if v_times is not None and v_times.size and beats:
                def _is_v(t):
                    k = int(np.searchsorted(v_times, t))
                    # 150 ms: the detector times a beat at its QRS centre,
                    # measure_beats at its R-peak (PVCs 70-120 ms apart)
                    return any(0 <= j < v_times.size and abs(v_times[j] - t) <= 0.15 for j in (k - 1, k))
                kept = [b for b in beats if not _is_v(float(b['t']))]
                if len(kept) >= 2 and len(kept) < len(beats):
                    beats = kept

            rhythms = []
            if getattr(self, '_auto_marking_visible', False):
                # Persisted event stores can contain legacy/non-dict entries
                # after reopening a recording; skip them.
                for event in getattr(self._engine, '_structured_events', []) or []:
                    if not isinstance(event, dict):
                        continue
                    try:
                        event_start = float(event.get('timestamp', 0.0) or 0.0)
                        event_end = float(event.get('end_timestamp', event_start) or event_start)
                    except (TypeError, ValueError, AttributeError):
                        continue
                    if event_start <= end_sec and event_end >= start_sec:
                        rhythms.append(str(event.get('label', event.get('type', '')) or ''))
            # Atrial Flutter decides the QT (pqrst_measure.NO_QT_RHYTHMS: the
            # F waves hide the T end -- QT 560 ms read at 15:20:01 of
            # 2026-11-28_15-04-51) and the PR whether or not the button has
            # been clicked: it only shows the marks. Auto (the doctor's
            # changes, less the deleted) and manual segments.
            try:
                from .auto_segment_edits import rhythm_spans
                from .pqrst_measure import NO_QT_RHYTHMS
                ecgh = getattr(self._engine, 'ecgh_path', None) or getattr(reader, 'path', None)
                if ecgh:
                    for s, e, lbl in rhythm_spans(os.path.dirname(os.path.abspath(ecgh)), NO_QT_RHYTHMS):
                        if s <= end_sec and e >= start_sec:
                            rhythms.append(lbl)
            except Exception as e:
                print(f"[Full Disclosure] Flutter segments for PR/QRS/QT: {e}")

            values = summarize(beats, rhythms, status, narrow_qrs_non_ecg=True)

            def ms(v):
                return f"{v:.0f} ms" if v is not None else "--"
            if values['pr_range'] is not None:
                lo, hi = values['pr_range']
                pr_txt = f"{lo:.0f}-{hi:.0f} ms"
            else:
                pr_txt = ms(values['pr_ms'])
            self.lbl_pr_qrs.setText(f"PR: {pr_txt}   QRS: {ms(values['qrs_ms'])}   QT: {ms(values['qt_ms'])} ")
        except Exception as e:
            print(f"[Full Disclosure] PR/QRS/QT label error: {e}")
            self.lbl_pr_qrs.setText("PR: --   QRS: --   QT: --")

    def _ectopic_v_times(self):
        """Sorted times (s) of the ectopic beats detector's V beats for this
        recording (the doctor's beat labels applied, beat_label_edits), or
        None while it has not run (the label is redrawn when
        it is done, see _ectopic_window_badges). Read once per recording."""
        path = getattr(getattr(self._engine, '_reader', None), 'path', None)
        if not path:
            return None
        if getattr(self, '_ectopic_pending_path', None) == path:
            return None      # detector running (_start_ectopic_detection); its cache is not there yet
        if getattr(self, '_ectopic_v_path', None) != path:
            from .beat_label_edits import edited_cached_beats
            beats = edited_cached_beats(path)      # the doctor's beat labels too
            if beats is None:
                return None
            self._ectopic_v_times_arr = np.array(sorted(float(b['timestamp']) for b in beats if b.get('label') == 'V'))
            self._ectopic_v_path = path
        return self._ectopic_v_times_arr

    def _baseline_mask_spans(self):
        """Wide-beat (PVC / VT) spans, sec, the strip's baseline wander
        removal (two_stage_median_baseline_filter) bridges across: the
        ectopic detector's V beats, QRS + T (same spans as the red marks),
        or [] while it has not run."""
        try:
            return [(a, b) for a, b, t, code in (self._ectopic_mark_spans() or [])
                    if code in ('V', 'VE')]
        except Exception:
            return []

    def _start_ectopic_detection(self, path: str):
        """Run ectopic_beats_detector for `path` in the background (once at a
        time); when it is done, the bottom label and the PVC / PAC beat
        marks of the current window are redrawn."""
        if getattr(self, '_ectopic_pending_path', None) == path:
            return
        from .ectopic_beats_detector import detect_ectopic_beats_async
        self._ectopic_pending_path = path

        def _done(_beats, p=path):
            self._ectopic_pending_path = None
            window = getattr(self, '_last_label_window', None)
            if window and getattr(getattr(self._engine, '_reader', None), 'path', None) == p:
                self._update_time_and_arrhythmia_labels(*window)
                self._apply_ectopic_marks()
                self._apply_lead_artifact_marks()

        detect_ectopic_beats_async(path, _done)

    # Coloured part of a PVC / PAC beat (_ectopic_mark_spans): from
    # QRS/2 + ECTOPIC_MARK_PRE_SEC before the detector's beat time (its QRS
    # centre) to QRS/2 + ECTOPIC_MARK_T_SEC after it (the T wave; a PVC's
    # ran ~0.25 s past its QRS on the test recordings), never within
    # ECTOPIC_MARK_GAP_SEC of the next / previous beat.
    ECTOPIC_MARK_PRE_SEC = 0.02
    ECTOPIC_MARK_T_SEC = 0.25
    ECTOPIC_MARK_GAP_SEC = 0.10

    def _ectopic_mark_spans(self):
        """[(start_sec, end_sec, t, code)] for every PVC ('V') / PAC ('S')
        beat ectopic_beats_detector found in this recording, and every
        escape beat ('VE' / 'AE' / 'JE') and junctional premature beat
        ('JP') of its escape step (escape_detection), the doctor's beat
        labels applied (beat_label_edits) -- the same beats as
        the bottom label's PVC / PAC patterns, so independent of the "Auto
        Arrhythmia Detection" button. None while the detector has not run
        for this recording (it is then started). Built once per recording."""
        path = getattr(getattr(self._engine, '_reader', None), 'path', None)
        if not path:
            return None
        if getattr(self, '_ectopic_pending_path', None) == path:
            return None      # detector running (_start_ectopic_detection); its cache is not there yet
        if getattr(self, '_ectopic_marks_path', None) != path:
            from .beat_label_edits import edited_cached_beats
            beats = edited_cached_beats(path)      # the doctor's beat labels too
            if beats is None:
                self._start_ectopic_detection(path)
                return None
            beats = sorted(beats, key=lambda b: float(b.get('timestamp', 0.0)))
            spans = []
            for k, b in enumerate(beats):
                code = ectopic_mark_code(b)
                if code is None:
                    continue
                t = float(b['timestamp'])
                half = (float(b['qrs_ms']) if b.get('qrs_ms') else 100.0) / 2000.0
                start = t - half - self.ECTOPIC_MARK_PRE_SEC
                end = t + half + self.ECTOPIC_MARK_T_SEC
                if k > 0:
                    start = max(start, float(beats[k - 1]['timestamp']) + self.ECTOPIC_MARK_GAP_SEC)
                if k + 1 < len(beats):
                    end = min(end, float(beats[k + 1]['timestamp']) - self.ECTOPIC_MARK_GAP_SEC)
                if end > start:
                    spans.append((start, end, t, code))
            self._ectopic_mark_list = spans
            self._ectopic_marks_path = path
        return self._ectopic_mark_list

    def _apply_ectopic_marks(self):
        """Give every lead strip the PVC / PAC beats in its window
        (ECGStripCanvas._ectopic_marks: coloured on all leads, "V" / "S" on
        lead I) and repaint the strips whose set changed."""
        spans = self._ectopic_mark_spans() or []
        for c in getattr(self, '_canvases', []) or []:
            c0 = float(getattr(c, '_start_sec', 0.0) or 0.0)
            data = getattr(c, '_data', None)
            n = 0 if data is None else len(data)
            c1 = c0 + n / float(getattr(c, '_fs', 500) or 500)
            marks = [m for m in spans if m[1] >= c0 and m[0] <= c1]
            if marks != getattr(c, '_ectopic_marks', None):
                c._ectopic_marks = marks
                c.update()

    def _lead_artifact_source(self):
        """holter_widgets.LeadArtifactMarks of this recording (each lead's
        electrode artifact, judged against the ectopic beats detector's
        beats, the doctor's beat labels applied), or None while the detector
        has not run (_ectopic_mark_spans starts it; its _done applies the
        marks). Built once per recording; works its tiles out on a thread
        (while the strips are not being scrolled) and redraws through
        _apply_lead_artifact_marks."""
        path = getattr(getattr(self._engine, '_reader', None), 'path', None)
        if not path:
            return None
        if getattr(self, '_ectopic_pending_path', None) == path:
            return None      # detector running (_start_ectopic_detection); its cache is not there yet
        if getattr(self, '_lead_artifact_path', None) != path:
            from .beat_label_edits import edited_cached_beats
            beats = edited_cached_beats(path)      # the doctor's beat labels too
            if beats is None:
                return None
            marks = LeadArtifactMarks(path, beats, parent=self)
            marks.tile_ready.connect(lambda: self._apply_lead_artifact_marks(frame=False))
            self._lead_artifact_marks = marks
            self._lead_artifact_path = path
        return self._lead_artifact_marks

    def _apply_lead_artifact_marks(self, frame=True):
        """Colour each lead's electrode artifact on that lead and put one "A"
        per episode on lead I (holter_widgets.apply_lead_artifact_marks);
        none inside Ventricular Fibrillation (_vfib_label_spans). Independent
        of the "Auto Arrhythmia Detection" button, like the PVC / PAC marks.
        `frame` False: a redraw for a tile just worked out, not a new frame.
        While the scrollbar is held (_is_scrubbing) no tile is worked out."""
        try:
            apply_lead_artifact_marks(getattr(self, '_canvases', []) or [], self._lead_artifact_source(),
                                      getattr(self, '_vfib_label_spans', []), frame=frame,
                                      held=bool(getattr(self, '_is_scrubbing', False)))
        except Exception as e:
            print(f"[Full Disclosure] lead artifact marks: {e}")

    def _ectopic_window_badges(self, start_sec: float, end_sec: float):
        """Beat badges (PVC / PAC patterns) inside [start_sec, end_sec], built
        once over the whole recording from ectopic_beats_detector (the
        doctor's beat labels applied, beat_label_edits) -- so a
        trigeminy or a run is not cut at the window edge -- or None while
        that has not been computed for this recording yet. It is then
        started in the background (independent of the Auto Arrhythmia
        Detection button) and this label is redrawn when it is done."""
        path = getattr(getattr(self._engine, '_reader', None), 'path', None)
        if not path:
            return None
        if getattr(self, '_ectopic_pending_path', None) == path:
            return None      # detector running (_start_ectopic_detection); its cache is not there yet
        if getattr(self, '_ectopic_badges_path', None) != path:
            from .ectopic_beats_detector import pattern_beats
            from .beat_label_edits import edited_cached_beats
            beats = edited_cached_beats(path)      # the doctor's beat labels too
            if beats is None:
                self._start_ectopic_detection(path)
                return None
            from .holter_summary_calc import get_template_beats_for_badges
            self._ectopic_badges = get_template_beats_for_badges(
                pattern_beats(beats, getattr(self._engine, '_metrics', None)), [])
            from .lorenz_beats import is_junctional_premature
            junctional_premature_times = {
                round(float(b.get('timestamp', 0.0) or 0.0), 3)
                for b in beats if is_junctional_premature(b)
            }
            self._ectopic_badges = [
                b for b in self._ectopic_badges
                if not (b.get('code') == 'S' and
                        round(float(b.get('timestamp', 0.0) or 0.0), 3) in junctional_premature_times)
            ]
            for beat in beats:
                escape_type = str(beat.get('escape_type') or '').lower()
                premature = is_junctional_premature(beat)
                if escape_type not in ('atrial', 'ventricular', 'junctional') and not premature:
                    continue
                t = float(beat.get('timestamp', 0.0) or 0.0)
                if premature:
                    code, name = 'JP', 'Junctional premature'
                else:
                    code = {'atrial': 'AE', 'ventricular': 'VE', 'junctional': 'JE'}[escape_type]
                    name = {'atrial': 'Atrial escape', 'ventricular': 'Ventricular escape',
                            'junctional': 'Junctional escape'}[escape_type]
                    if escape_type == 'junctional' and beat.get('escape_rhythm'):
                        # a beat of a junctional escape rhythm (escape_detection:
                        # regular, QT and T normal)
                        name = 'Junctional escape rhythm'
                self._ectopic_badges.append({'timestamp': t, 'code': code, 'name': name,
                                             'color': '#FF9100' if code in ('JE', 'JP') else '#FF66CC'})
            self._ectopic_badges.sort(key=lambda b: float(b.get('timestamp', 0.0) or 0.0))
            self._ectopic_badges_path = path
        return [b for b in self._ectopic_badges if start_sec <= float(b.get('timestamp', 0.0)) <= end_sec]

    def _paced_beat_name_at(self, second_start: float, second_end: float):
        """Name of the paced beat (holter_summary_calc.PACED_BEAT_NAMES,
        "Ventricular Paced Beat") when the heart is being paced at the scroll
        second: the recording's last beat (ectopic_beats_detector; the
        doctor's beat labels applied) before
        the second ends is a paced beat, at most PACE_PAIR_SEC before the
        second starts. None otherwise, or while those beats are not computed
        (_ectopic_window_badges starts them)."""
        path = getattr(getattr(self._engine, '_reader', None), 'path', None)
        if not path:
            return None
        if getattr(self, '_ectopic_pending_path', None) == path:
            return None      # detector running (_start_ectopic_detection); its cache is not there yet
        if getattr(self, '_paced_beats_path', None) != path:
            from .beat_label_edits import edited_cached_beats
            beats = edited_cached_beats(path)      # the doctor's beat labels too
            if beats is None:
                return None
            beats = sorted(beats, key=lambda b: float(b.get('timestamp', 0.0)))
            self._beat_times = np.array([float(b.get('timestamp', 0.0)) for b in beats], dtype=float)
            self._beat_paces = [b.get('pace') if b.get('label') == 'P' else None for b in beats]
            self._paced_beats_path = path
        k = int(np.searchsorted(self._beat_times, second_end)) - 1
        if k < 0 or self._beat_paces[k] is None:
            return None
        from .ectopic_beats_detector import PACE_PAIR_SEC
        if self._beat_times[k] < second_start - PACE_PAIR_SEC:
            return None
        from .holter_summary_calc import PACED_BEAT_NAMES
        return PACED_BEAT_NAMES.get(self._beat_paces[k], 'Paced Beat')

    def _update_capture_frame_time(self, start_sec: float, end_sec: float):
        """"Capture Frame Time: HH:MM:SS - HH:MM:SS" of the window on screen
        (system time). The one label every scroll frame updates."""
        if hasattr(self._engine, '_reader') and hasattr(self._engine._reader, 'start_time'):
            start_real = datetime.fromtimestamp(self._engine._reader.start_time + start_sec)
            end_real = datetime.fromtimestamp(self._engine._reader.start_time + end_sec)
            self.lbl_real_time.setText(f"Capture Frame Time: {start_real.strftime('%H:%M:%S')} - {end_real.strftime('%H:%M:%S')}")

    def _update_time_and_arrhythmia_labels(self, start_sec: float, end_sec: float):
        self._last_label_window = (start_sec, end_sec)
        self._update_pr_qrs_label(start_sec, end_sec)
        self._update_capture_frame_time(start_sec, end_sec)
        # Update arrhythmia indicator based on BADGE LABELS detected in the current window
        # Collect beats from current window and generate badges
        lead_i_canvas = None
        if hasattr(self, '_canvases'):
            for c in self._canvases:
                if c.lead_name == 'I':
                    lead_i_canvas = c
                    break
        
        arrhythmia_label = ""
        # End (s) of the auto rhythm segment shown in the label, if any --
        # read by the Asystole block below.
        active_rhythm_end = None

        # Full-disclosure auto regions are the source of truth for the
        # bottom-right rhythm indicator.  Beat badges alone cannot represent
        # a Brady/Tachy segment because those rhythms are window-level events.
        try:
            # Whether a segment is still "current" is judged on the wall-clock
            # SECOND shown on screen, the same truncated HH:MM:SS the segment
            # overlay prints for its end. Recordings start at a fractional
            # second (e.g. 12:21:19.87) and scrolling moves in whole seconds
            # from that start, so comparing raw seconds dropped an AFib ending
            # at 12:40:41.35 one step early: the label went "AFib at 12:40:40"
            # -> "NSR at 12:40:41" while the overlay said AFib ended 12:40:41.
            reader_start = getattr(getattr(self._engine, '_reader', None), 'start_time', None)
            if reader_start:
                def _shown_second(sec):
                    return math.floor(reader_start + sec)
                view_second = _shown_second(start_sec)
            active_auto = []
            # Same gate as _structured_events_for_canvas: no auto-detected
            # rhythm label until "Auto Arrhythmia Detection" has been
            # clicked (self._auto_marking_visible, see __init__).
            # Asystole spans are cut out the same way as for the canvases
            # (_without_asystole_spans).
            events_for_label = self._without_asystole_spans(
                getattr(self._engine, '_structured_events', []) or []
            ) if self._auto_marking_visible else []
            for event in events_for_label:
                source = str(event.get('source', '')).lower()
                if 'manual' in source:
                    continue
                event_start = float(event.get('timestamp', 0.0) or 0.0)
                event_end = float(event.get('end_timestamp', event_start) or event_start)
                if reader_start:
                    still_on = _shown_second(event_end) >= view_second
                else:
                    still_on = event_end >= start_sec
                # Do not activate an event merely because its start falls
                # somewhere in the *future* part of the visible 10-second
                # frame.  NSR is the display fallback (it is not stored as
                # an auto event), so using ``event_start <= end_sec`` made a
                # Brady/Tachy event appear to end the preceding NSR early:
                # the current frame could still be before the event while
                # its right edge touched the event start.  Activate the
                # event only once the scroll position reaches its actual
                # timestamp.  This is display-boundary reconciliation only;
                # no arrhythmia detector or segment boundary is changed.
                if still_on and event_start <= start_sec:
                    label = str(event.get('label', event.get('type', '')) or '')
                    if label.lower() in {
                        'sinus bradycardia', 'bradycardia',
                        'sinus tachycardia', 'tachycardia',
                        'sinus arrhythmia',
                        'ventricular fibrillation', 'ventricular tachycardia',
                        'atrial fibrillation', 'atrial flutter',
                        'supraventricular tachycardia (svt)',
                        'first-degree av block',
                        'second-degree av block (mobitz i)',
                        'second-degree av block (mobitz ii)',
                        'second-degree av block (2:1)',
                        'third-degree av block',
                        'unidentified',
                    }:
                        active_auto.append((event_start, event_end, label))
            if active_auto:
                event_start, event_end, event_label = min(active_auto, key=lambda item: item[0])
                active_rhythm_end = event_end
                if hasattr(self._engine, '_reader') and hasattr(self._engine._reader, 'start_time'):
                    # Same as the Normal Sinus Rhythm label below: the time
                    # follows the scroll position, but stays inside this
                    # segment -- it starts at the segment's own start time and
                    # stops advancing at its end time.
                    shown_sec = min(max(start_sec, event_start), event_end)
                    event_time = datetime.fromtimestamp(
                        self._engine._reader.start_time + shown_sec
                    ).strftime('%H:%M:%S')
                    display_event_label = event_label
                    arrhythmia_label = f"Arrhythmia: {display_event_label} at {event_time}"
                else:
                    display_event_label = event_label
                    arrhythmia_label = f"Arrhythmia: {display_event_label}"
        except Exception as e:
            print(f"[Full Disclosure] Error updating auto rhythm label: {e}")
        
        # No auto rhythm segment at the scroll position: the rhythm is Normal
        # Sinus Rhythm at the scroll second (NSR is the display fallback, not
        # stored as an auto event). PVC / PAC beats do not take its place --
        # they are beats, not a rhythm -- see the PVC / PAC block below.
        if not arrhythmia_label:
            if hasattr(self._engine, '_reader') and hasattr(self._engine._reader, 'start_time'):
                current_time = datetime.fromtimestamp(
                    self._engine._reader.start_time + start_sec
                ).strftime('%H:%M:%S')
                arrhythmia_label = f"Arrhythmia: Normal Sinus Rhythm at {current_time}"
            else:
                arrhythmia_label = "Arrhythmia: Normal Sinus Rhythm"

        # A bundle branch block is a QRS-shape finding alongside the rhythm.
        # Where the rhythm text above is only the Normal Sinus Rhythm
        # fallback, the label shows the bundle branch block alone, with its
        # own time ("Complete Right Bundle Branch Block at 15:10:49"); where
        # an auto rhythm segment is active (e.g. Sinus Bradycardia) it is
        # appended to that rhythm's text. It is active by the same rules as
        # the rhythm segments above: from its own start, through the
        # wall-clock second it ends in.
        try:
            if self._auto_marking_visible and arrhythmia_label:
                bundle_branch_block_labels = {
                    'complete right bundle branch block', 'incomplete right bundle branch block',
                    'complete left bundle branch block', 'incomplete left bundle branch block',
                }
                reader_start_bbb = getattr(getattr(self._engine, '_reader', None), 'start_time', None)
                for event in self._without_asystole_spans(getattr(self._engine, '_structured_events', []) or []):
                    if not isinstance(event, dict) or 'manual' in str(event.get('source', '')).lower():
                        continue
                    label = str(event.get('label', event.get('type', '')) or '')
                    if label.lower() not in bundle_branch_block_labels:
                        continue
                    ev_start = float(event.get('timestamp', 0.0) or 0.0)
                    ev_end = float(event.get('end_timestamp', ev_start) or ev_start)
                    if reader_start_bbb:
                        still_on = math.floor(reader_start_bbb + ev_end) >= math.floor(reader_start_bbb + start_sec)
                    else:
                        still_on = ev_end >= start_sec
                    if not (ev_start <= start_sec and still_on):
                        continue
                    if arrhythmia_label.startswith("Arrhythmia: Normal Sinus Rhythm"):
                        if reader_start_bbb:
                            shown_sec = min(max(start_sec, ev_start), ev_end)
                            bbb_time = datetime.fromtimestamp(reader_start_bbb + shown_sec).strftime('%H:%M:%S')
                            arrhythmia_label = f"Arrhythmia: {label} at {bbb_time}"
                        else:
                            arrhythmia_label = f"Arrhythmia: {label}"
                    else:
                        arrhythmia_label = f"{arrhythmia_label} | {label}"
                    break
        except Exception as e:
            print(f"[Full Disclosure] Error updating Bundle Branch Block label: {e}")

        # PVC / PAC at the scroll second. A PVC / PAC is a beat at one time,
        # and the rhythm under it goes on, so the label names it only when the
        # scroll stops on the wall-clock second it falls in, next to the
        # rhythm: "Normal Sinus Rhythm at 12:50:11 | Single PVC at 12:50:11"
        # (the beat's pattern name: Single PVC, Couplet, Bigeminy, ...; also
        # the AF / paced beat badges). Elsewhere the rhythm alone shows, with
        # the scroll time; the strip marks every PVC / PAC beat on screen
        # itself. Was: any PVC / PAC anywhere in the 10 s on screen took the
        # whole label with that beat's time -- the time ran ahead of the
        # scroll (12:50:06 read "Single PVC at 12:50:11") and, with a PVC
        # every ~3 s, Normal Sinus Rhythm showed on 19 of 653 scroll seconds
        # (2026-11-18_12-49-55, N beats at 80/min between the PVCs).
        # Badges are built over the whole recording (ectopic_beats_detector),
        # or over the beats on screen until that has run, so a pattern is
        # not cut at the second's edge. Independent of the Auto Arrhythmia
        # Detection button, as before.
        try:
            reader_start_pvc = getattr(getattr(self._engine, '_reader', None), 'start_time', None)
            if reader_start_pvc:
                second_start = math.floor(reader_start_pvc + start_sec) - reader_start_pvc
            else:
                second_start = start_sec
            second_end = second_start + 1.0
            badges = self._ectopic_window_badges(second_start, end_sec)
            if badges is None and lead_i_canvas and hasattr(lead_i_canvas, '_beat_annotations'):
                from ecg.holter.holter_summary_calc import get_template_beats_for_badges
                window_beats = [b for b in lead_i_canvas._beat_annotations
                                if second_start <= b.get('timestamp', 0.0) <= end_sec]
                badges = get_template_beats_for_badges(window_beats, [])
            at_second = sorted(
                (b for b in badges or []
                 if b.get('code') in ('V', 'S', 'AF', 'P', 'VE', 'AE', 'JE', 'JP')
                 and second_start <= float(b.get('timestamp', 0.0) or 0.0) < second_end),
                key=lambda b: float(b.get('timestamp', 0.0) or 0.0))
            # Paced beats: where the heart is being paced the label names
            # them in place of the Normal Sinus Rhythm fallback, with the
            # scroll time, every second of the paced stretch -- not only the
            # seconds a paced beat falls in, which would flick to Normal Sinus
            # Rhythm between them. A paced stretch is no auto segment (the
            # segment rules do not judge paced beats); an auto rhythm segment
            # there keeps its text, and a paced beat is added like a PVC.
            paced_name = self._paced_beat_name_at(second_start, second_end)
            if paced_name and arrhythmia_label.startswith("Arrhythmia: Normal Sinus Rhythm"):
                if reader_start_pvc:
                    paced_time = datetime.fromtimestamp(reader_start_pvc + start_sec).strftime('%H:%M:%S')
                    arrhythmia_label = f"Arrhythmia: {paced_name} at {paced_time}"
                else:
                    arrhythmia_label = f"Arrhythmia: {paced_name}"
                at_second = [b for b in at_second if b.get('code') != 'P']
            if at_second and arrhythmia_label:
                badge = at_second[0]
                badge_name = badge.get('name', '')
                if reader_start_pvc:
                    badge_time = datetime.fromtimestamp(
                        reader_start_pvc + float(badge.get('timestamp', 0.0) or 0.0)).strftime('%H:%M:%S')
                    arrhythmia_label = f"{arrhythmia_label} | {badge_name} at {badge_time}"
                else:
                    arrhythmia_label = f"{arrhythmia_label} | {badge_name}"
        except Exception as e:
            print(f"[Full Disclosure] Error updating PVC / PAC label: {e}")

        # Auto-segment detection is still running in the background: don't
        # claim a rhythm (the fallbacks above would say Normal Sinus Rhythm).
        if getattr(self, '_auto_segments_pending', False):
            arrhythmia_label = "Arrhythmia: Analyzing recording..."

        # Asystole: a fully independent flatline detector (see
        # detect_asystole_segments in auto_segment_arrthymia_detection.py).
        # It never participates in the auto-marking pipeline above
        # (self._engine._structured_events, _auto_marking_visible,
        # apply_auto_segments_to_engine) -- layered onto the rhythm label
        # here, with its own system time, the same way Bundle Branch Block
        # is layered on above. Shown regardless of whether "Auto Arrhythmia
        # Detection" has been clicked, and even while that pipeline is
        # still analyzing in the background.
        try:
            reader_start_asys = getattr(getattr(self._engine, '_reader', None), 'start_time', None)
            for seg in getattr(self, '_asystole_segments', []) or []:
                seg_start = float(seg.get('start_sec', 0.0) or 0.0)
                seg_end = float(seg.get('end_sec', seg_start) or seg_start)
                if reader_start_asys:
                    still_on = math.floor(reader_start_asys + seg_end) >= math.floor(reader_start_asys + start_sec)
                else:
                    still_on = seg_end >= start_sec
                if not (seg_start <= start_sec and still_on):
                    continue
                if reader_start_asys:
                    shown_sec = min(max(start_sec, seg_start), seg_end)
                    asys_time = datetime.fromtimestamp(reader_start_asys + shown_sec).strftime('%H:%M:%S')
                    asys_text = f"Asystole at {asys_time}"
                else:
                    asys_text = "Asystole"
                # A rhythm segment that ended where this Asystole starts is
                # only still in the label because its end falls in the same
                # on-screen second (see _shown_second above) -- it is over,
                # Asystole replaces it. Seen: VT ending 128.600 s, Asystole
                # starting 128.600 s, label "VT at 14:39:25 | Asystole at
                # 14:39:25".
                rhythm_already_ended = (active_rhythm_end is not None
                                        and active_rhythm_end <= seg_start + 1e-3)
                if (not arrhythmia_label
                        or rhythm_already_ended
                        or arrhythmia_label.startswith("Arrhythmia: Normal Sinus Rhythm")
                        or arrhythmia_label == "Arrhythmia: Analyzing recording..."):
                    arrhythmia_label = f"Arrhythmia: {asys_text}"
                else:
                    arrhythmia_label = f"{arrhythmia_label} | {asys_text}"
                break
        except Exception as e:
            print(f"[Full Disclosure] Error updating Asystole label: {e}")

        self.lbl_arrhythmia.setText(arrhythmia_label)
        try:
            self._update_lead_off_label(start_sec, end_sec)
        except Exception as e:
            print(f"[Full Disclosure] Error updating Lead off label: {e}")

    def _update_canvases(self, start_sec: float, update_extras: bool = True):
        eff_dur = self._engine.duration_sec
        start_sec = max(0.0, min(start_sec, max(0.0, eff_dur - self._window_sec)))
        self._current_start = start_sec
        end_sec = start_sec + self._window_sec

        # Top-left "Time" shows the TOTAL recording length (not the scroll
        # position -- that is what "Capture Frame Time" already shows), so
        # it no longer changes while scrolling. The arrhythmia/event label
        # rebuild (every event of the recording looked at, the PVC / PAC
        # badges, the PR / QRS / QT measurement) is gated by update_extras
        # (see _process_scroll_update): an in-between scroll frame only moves
        # the Capture Frame Time. Was: run on every frame regardless.
        self.lbl_time.setText(f"Time:  {self._engine._sec_to_hms(eff_dur)}")
        if update_extras:
            self._update_time_and_arrhythmia_labels(start_sec, end_sec)
        else:
            self._update_capture_frame_time(start_sec, end_sec)
        if getattr(self, '_overview_strip', None) is not None:
            self._overview_strip.set_view(start_sec, self._window_sec, eff_dur)

        read_end_sec = min(end_sec, eff_dur)
        
        # Read data efficiently -- plus up to 2 s of real samples on each
        # side, which the strips use to pad their mains notch / high-pass
        # (see ECGStripCanvas.set_data). The window slice is sample-for-sample
        # what read_range(start_sec, read_end_sec) returns: both index frames
        # as int(sec * fs).
        ctx_before = ctx_after = None
        try:
            fs_ctx = float(self._engine.fs)
            ctx_start = max(0.0, start_sec - 2.0)
            ctx = self._reader.read_range(ctx_start, min(eff_dur, read_end_sec + 2.0))
            lead_in = int(start_sec * fs_ctx) - int(ctx_start * fs_ctx)
            n_win = int((min(read_end_sec, self._reader.duration_sec) - start_sec) * fs_ctx)
            if n_win > 0 and ctx.shape[1] >= lead_in + n_win:
                data = ctx[:, lead_in:lead_in + n_win]
                ctx_before = ctx[:, :lead_in]
                ctx_after = ctx[:, lead_in + n_win:]
            else:
                data = self._reader.read_range(start_sec, read_end_sec)
        except Exception:
            data = self._reader.read_range(start_sec, read_end_sec)
        expected_len = int(self._window_sec * self._engine.fs)

        # The strips' display filtering, from the block cache
        # (_DisplayFilterCache) when it can vouch for this window: every
        # strip then gets its samples already filtered (set_data
        # prefiltered=...) and the frame skips the 12-lead filter pass. A
        # window short of the full frame (the recording's end) is padded
        # below, so it filters as before.
        bw_mask = self._baseline_mask_spans()
        prefiltered = None
        try:
            if getattr(self, '_display_cache_reader', None) is not self._reader:
                self._display_cache = _DisplayFilterCache(self._reader)
                self._display_cache_reader = self._reader
            if data is not None and data.ndim == 2 and data.shape[1] == expected_len:
                prefiltered = self._display_cache.window(start_sec, data, True, bw_mask)
        except Exception as e:
            print(f"[Full Disclosure] display cache: {e}")
            prefiltered = None
        
        # Get beat annotations for this window
        beat_annotations = []
        # Define color mapping for beat types
        label_colors = dict(PARALLEL_LABEL_COLORS,
                            AF="#FFA500",      # Atrial Fibrillation - Orange (legacy)
                            Other="#FFFF00")   # Other - Yellow (legacy)
        
        try:
            # Windowed lookup via cached sorted index (bisect) instead of
            # scanning every beat in the whole recording on every redraw.
            for beat in self._beats_in_window(start_sec, end_sec):
                ts = float(beat.get('timestamp', 0.0))
                lbl = str(beat.get('label', 'N'))
                # Extract short code from full label name (e.g., "Normal(N)" -> "N")
                short_code = lbl
                if '(' in lbl and ')' in lbl:
                    short_code = lbl.split('(')[1].split(')')[0]
                color = beat.get('color') or label_colors.get(short_code, "#FFFF00")
                beat_annotations.append({
                    'timestamp': ts,
                    'label': lbl,
                    'color': color,
                    'is_manual': beat.get('is_manual', False),
                    'marking_mode': beat.get('marking_mode'),
                    'batch_id': beat.get('batch_id')
                })
            # Already sorted (index is built sorted, and slicing preserves order)
        except Exception as e:
            print(f"[Full Disclosure] Error loading beat annotations: {e}")
        
        # Restore manual beats to canvas annotations if pending (on first load)
        if hasattr(self, '_pending_manual_beats') and self._pending_manual_beats:
            # Colour by the label's letter (as _label_beat)
            beat_label_colors = PARALLEL_LABEL_COLORS
            
            for c in self._canvases:
                if not hasattr(c, '_beat_annotations') or c._beat_annotations is None:
                    c._beat_annotations = []
                for mb in self._pending_manual_beats:
                    ts = float(mb.get('timestamp', 0.0))
                    lbl = str(mb.get('label', 'N'))
                    # Use saved color if available, otherwise derive from label
                    if mb.get('color'):
                        color = str(mb.get('color'))
                    else:
                        # Fallback: extract color from label code
                        # Label might be full like "Atrial Fibrillation 1(S)" or short like "S"
                        label_code = lbl
                        if '(' in lbl and ')' in lbl:
                            label_code = lbl.split('(')[1].split(')')[0]
                        color = beat_label_colors.get(label_code, '#FFFF00')
                    
                    # Check if beat already exists in canvas annotations
                    found = False
                    for b in c._beat_annotations:
                        if abs(b['timestamp'] - ts) < 0.15:
                            b['label'] = lbl
                            b['color'] = color
                            b['is_manual'] = True
                            if mb.get('marking_mode'):
                                b['marking_mode'] = mb.get('marking_mode')
                            if mb.get('batch_id') is not None:
                                b['batch_id'] = mb.get('batch_id')
                            found = True
                            break
                    if not found:
                        c._beat_annotations.append({
                            'timestamp': ts,
                            'label': lbl,
                            'color': color,
                            'is_manual': True,
                            'marking_mode': mb.get('marking_mode'),
                            'batch_id': mb.get('batch_id')
                        })
                c._beat_annotations.sort(key=lambda b: b['timestamp'])
            
            # Also restore structured events (for waveform coloring)
            # Group beats by batch_id to create structured events for parallel multi markings
            if not hasattr(self._engine, '_structured_events'):
                self._engine._structured_events = []
            
            batch_groups = {}  # batch_id -> list of beats
            for mb in self._pending_manual_beats:
                if mb.get('batch_id'):  # Only check batch_id
                    batch_id = mb.get('batch_id')
                    if batch_id not in batch_groups:
                        batch_groups[batch_id] = []
                    batch_groups[batch_id].append(mb)
            
            # CRITICAL FIX: Clear _pending_manual_beats after restoration
            # Otherwise _update_canvases will re-apply them on every refresh, causing deleted beats to reappear!
            self._pending_manual_beats = []
            
            # Colour by the label's letter (matching canvas rendering)
            beat_label_colors = PARALLEL_LABEL_COLORS
            
            # Create structured events from batch groups
            for batch_id, beats in batch_groups.items():
                if beats:
                    timestamps = [float(b.get('timestamp', 0.0)) for b in beats]
                    start_ts = min(timestamps)
                    end_ts = max(timestamps)
                    lbl = beats[0].get('label', 'N')
                    color = beats[0].get('color', '')
                    
                    # Extract short code for structured event
                    label_code = lbl
                    if '(' in lbl and ')' in lbl:
                        label_code = lbl.split('(')[1].split(')')[0]
                    
                    # Ensure color is derived correctly if missing or default green
                    if not color or color in ('#00FF00', '#FFFF00', ''):
                        color = beat_label_colors.get(label_code, beats[0].get('color') or '#FFFF00')
                    
                    # Create structured event for waveform coloring. It
                    # carries the batch's beats ('beat_timestamps') so it
                    # reaches the strip only while one of them is on screen
                    # (_structured_events_for_canvas; same key as the live
                    # marking in _label_beat).
                    structured_event = {
                        'timestamp': start_ts,
                        'end_timestamp': end_ts,
                        'label': label_code,
                        'label_full': lbl,
                        'color': color,
                        'event_type': label_code,
                        'source': 'restored_parallel_multi',
                        'batch_id': batch_id,
                        'beat_timestamps': sorted(timestamps)
                    }

                    # Update existing event if found, or append new structured
                    # event. The replay engine outlives this dialog, so the
                    # event made at marking time (drag range as its span,
                    # same batch_id) is usually still in it: that one is
                    # matched on batch_id and keeps its span. Was: matched
                    # only when both ends were within 0.5 s of the beats'
                    # span, which the drag range rarely is, so every reopen
                    # added a second event for the same marking.
                    event_exists = False
                    for ev in self._engine._structured_events:
                        if ((ev.get('batch_id') is not None and ev.get('batch_id') == batch_id) or
                            (abs(float(ev.get('timestamp', 0.0)) - start_ts) < 0.5 and
                             abs(float(ev.get('end_timestamp', 0.0)) - end_ts) < 0.5)):
                            ev['label'] = label_code
                            ev['label_full'] = lbl
                            ev['color'] = color
                            ev['event_type'] = label_code
                            ev['source'] = 'restored_parallel_multi'
                            ev['batch_id'] = batch_id
                            ev['beat_timestamps'] = sorted(timestamps)
                            event_exists = True
                            break
                    
                    if not event_exists:
                        self._engine._structured_events.append(structured_event)
            
            # Sort structured events by timestamp and rebuild event index immediately
            self._engine._structured_events.sort(key=lambda x: float(x.get('timestamp', 0.0)))
            self._event_index_dirty = True
            self._rebuild_event_index()
            
            # Restore vertical lines for ALL parallel multi markings (not just the first)
            # Process all batches to restore all parallel multi selections
            for batch_id, first_batch_beats in batch_groups.items():
                if first_batch_beats:
                    timestamps = [float(b.get('timestamp', 0.0)) for b in first_batch_beats]
                    min_ts = min(timestamps)
                    max_ts = max(timestamps)
                    
                    # Convert timestamps back to pixel positions
                    ref_canvas = None
                    for canvas in self._canvases:
                        if canvas.lead_name == 'I':
                            ref_canvas = canvas
                            break
                    
                    if ref_canvas and hasattr(ref_canvas, '_start_sec') and hasattr(ref_canvas, '_data') and hasattr(ref_canvas, '_fs'):
                        w = ref_canvas.width()
                        data_len = len(ref_canvas._data) if hasattr(ref_canvas, '_data') else 0
                        if w > 0 and data_len > 0:
                            end_sec = ref_canvas._start_sec + data_len / ref_canvas._fs
                            span = end_sec - ref_canvas._start_sec
                            
                            if span > 0:
                                from PyQt5.QtCore import QPoint
                                # Convert timestamps to pixel positions in canvas frame
                                min_pct = (min_ts - ref_canvas._start_sec) / span
                                max_pct = (max_ts - ref_canvas._start_sec) / span
                                
                                min_x_local = int(min_pct * w)
                                max_x_local = int(max_pct * w)
                                
                                # Convert to global frame coordinates
                                min_x_global = ref_canvas.mapTo(self._canvas_frame, QPoint(min_x_local, 0)).x()
                                max_x_global = ref_canvas.mapTo(self._canvas_frame, QPoint(max_x_local, 0)).x()
                                
                                # Restore the line positions (use the latest batch, which is typically the most relevant)
                                # For the UI, we'll show the lines of the first/most recent batch found
                                if self._multi_line1_x is None:  # Only set if not already set
                                    self._multi_line1_x = min_x_global
                                    self._multi_line2_x = max_x_global
                                    
                                    # Show the vertical lines
                                    if hasattr(self, '_vertical_line_overlay'):
                                        self._vertical_line_overlay.set_line_positions([min_x_global, max_x_global])
                                    
                                    lbl = first_batch_beats[0].get('label', 'N')
                                    print(f"[Full Disclosure] Restored parallel multi vertical lines for {lbl} at x={min_x_global}, x={max_x_global}")
            
            # CRITICAL FIX #2: Set selection mode to parallel_multi so delete works after reopening
            if batch_groups:
                self._selection_mode = 'parallel_multi'
                print(f"[Full Disclosure] Set _selection_mode to 'parallel_multi' for delete functionality")
                
                # Trigger canvas refresh to show all restored markings
                for canvas in self._canvases:
                    canvas.update()
                if hasattr(self, '_vertical_line_overlay'):
                    self._vertical_line_overlay.update()
            
            print(f"[Full Disclosure] Restored {len(self._pending_manual_beats)} manual beats to canvas annotations")
            print(f"[Full Disclosure] Restored {len(batch_groups)} structured events for parallel multi markings")
            self._pending_manual_beats = None  # Clear after restoration

        
        # Generate time array for ECG strips
        x = np.linspace(0, self._window_sec, expected_len)

        # Was: getattr(self._engine, '_structured_events', []) — the FULL
        # recording's event list handed to every one of the 12 canvases.
        # ECGStripCanvas.paintEvent() loops over every item in this list on
        # every repaint; passing the whole recording made that loop (and the
        # scrub redraw) scale with total recording length instead of the
        # visible window. Windowing it here is the actual fix for the lag
        # on large recordings.
        visible_structured_events = self._structured_events_for_canvas(start_sec, end_sec)
        asystole_spans = self._asystole_spans()

        # RR / HR numbers from beats found on fixed chunks of the recording,
        # not on each scroll position's own slice (which dropped them all
        # when a big artifact reached the slice edge). One per reader. On the
        # signal without pacing spikes (found piece by piece as read), as the
        # report's (report_generator._full_disclosure_beat_times): a spike
        # counted as a beat read 227 bpm (2026-11-27 14:25:38).
        if getattr(self, '_beat_time_source_reader', None) is not self._reader:
            try:
                from .ectopic_beats_detector import without_pacing_spikes
                self._beat_time_source = StableBeatTimes(without_pacing_spikes(self._reader, lazy=True))
            except Exception:
                self._beat_time_source = None
            self._beat_time_source_reader = self._reader

        # Baseline wander removal on every strip (ECGStripCanvas.set_data;
        # two_stage_median_baseline_filter), always on here like the 0.5 Hz
        # high-pass, with the PVC / VT beats bridged across.
        bw_on = True
        # While the scrollbar is held, every frame is a preview for the strips
        # (set_data fast_preview: lead I takes its beats from StableBeatTimes
        # instead of running Pan-Tompkins + measure_beat on the slice), the
        # extras frames too -- a 2 Min slice's own detection is ~280 ms, and
        # with an extras frame every 0.15 s (_EXTRAS_MIN_INTERVAL) the drag
        # stuttered on it (2026-12-11, real dialog). The release frame
        # (_on_scrollbar_released, not scrubbing) judges the slice itself.
        scrub_preview = bool(getattr(self, '_is_scrubbing', False))
        # Optimization: Process data in parallel using numpy vectorization
        for i, c in enumerate(self._canvases):
            c._baseline_filter_on = bw_on
            c._baseline_mask_spans_sec = bw_mask
            c._asystole_spans = asystole_spans
            c._vfib_label_spans = getattr(self, '_vfib_label_spans', [])
            c._beat_time_source = getattr(self, '_beat_time_source', None)
            if i < data.shape[0] and data.shape[1] > 0:
                d_i = data[i]
                before_i = ctx_before[i] if ctx_before is not None else None
                after_i = ctx_after[i] if ctx_after is not None else None
                # Use numpy slicing instead of padding for better performance
                if len(d_i) != expected_len:
                    if len(d_i) > expected_len:
                        if after_i is not None:
                            after_i = np.concatenate((d_i[expected_len:], after_i))
                        d_i = d_i[:expected_len]
                    else:
                        # Create padded array more efficiently
                        padded = np.empty(expected_len, dtype=d_i.dtype)
                        padded[:len(d_i)] = d_i
                        padded[len(d_i):] = d_i[-1] if len(d_i) > 0 else 0
                        d_i = padded
                # Convert to float32 for faster rendering and pass beat annotations
                pre_i = (prefiltered[0][i], prefiltered[1][i]) if prefiltered is not None and i < prefiltered[0].shape[0] else None
                c.set_data(x, np.asarray(d_i, dtype=np.float32), beat_annotations=beat_annotations, start_sec=start_sec, structured_events=visible_structured_events, fast_preview=scrub_preview,
                           context_before=before_i, context_after=after_i, prefiltered=pre_i)
            else:
                c.set_data(x, np.zeros(expected_len, dtype=np.float32), beat_annotations=beat_annotations, start_sec=start_sec, structured_events=visible_structured_events, fast_preview=scrub_preview)
        # The auto Artifact's mains wiggle is coloured only where every lead
        # shows it, judged on a fixed stretch of the recording around each
        # Artifact edge so the mark does not come and go while scrolling.
        apply_artifact_wiggle_from_recording(
            self._canvases, getattr(self._engine, '_reader', None),
            getattr(self._engine, '_structured_events', []))
        # An electrode artifact is coloured on each lead that shows it (one
        # electrode moving spoils only the leads built from it), with one "A"
        # per episode on lead I (holter_widgets.LeadArtifactMarks).
        self._apply_lead_artifact_marks()
        # PVC / PAC beats coloured, "V" / "S" on lead I (ectopic_beats_detector).
        try:
            self._apply_ectopic_marks()
        except Exception as e:
            print(f"[Full Disclosure] PVC / PAC beat marks: {e}")

        # Refresh the measurement header after the current waveform has been
        # installed on every canvas.  The status/header update runs earlier
        # in this method so it can briefly see the previous reader/window
        # state during a horizontal scroll; that left valid PR/QRS values at
        # the initial '--' text even though the waveform and RR labels had
        # already moved.  This is display synchronization only; the same
        # Lead-II measurement path and all arrhythmia rules remain unchanged.
        # On every scroll frame, the in-between ones while the scrollbar is
        # dragged too (2026-12-11, the user: the header changes with the
        # scroll, as before): ~1 ms here -- the window's own measurement runs
        # in the worker process (see _update_pr_qrs_label).
        self._update_pr_qrs_label(start_sec, end_sec)

        # Clear and repopulate segment overlay with only visible segments.
        # CRITICAL FIX: ALWAYS update segment positions on scroll, not just when update_extras=True
        # Otherwise segments appear to move with scrolling instead of staying anchored to timestamps
        if hasattr(self, '_segment_overlay') and hasattr(self, '_segment_annotations'):
            self._segment_overlay.clear_segments()
            ref = self._canvases[0] if self._canvases else None
            if ref and hasattr(ref, '_start_sec') and hasattr(ref, '_data') and hasattr(ref, '_fs'):
                from PyQt5.QtCore import QPoint
                ref_w  = ref.width()
                data_l = len(ref._data)
                if ref_w > 0 and data_l > 0:
                    ref_end = ref._start_sec + data_l / ref._fs
                    span    = ref_end - ref._start_sec

                    for seg in self._segment_annotations:
                        s_sec = seg['start_sec']
                        e_sec = seg['end_sec']
                        # Check overlap with visible range
                        if max(s_sec, ref._start_sec) <= min(e_sec, ref_end):
                            if span > 0:
                                sx_local = int(((s_sec - ref._start_sec) / span) * ref_w)
                                ex_local = int(((e_sec - ref._start_sec) / span) * ref_w)
                                sx_local = max(0, min(ref_w, sx_local))
                                ex_local = max(0, min(ref_w, ex_local))
                                sx_global = ref.mapTo(self._canvas_frame, QPoint(sx_local, 0)).x()
                                ex_global = ref.mapTo(self._canvas_frame, QPoint(ex_local, 0)).x()

                                self._segment_overlay.add_segment(
                                    sx_global, ex_global, s_sec, e_sec,
                                    seg['label'], seg['color'], seg.get('start_time_str', ''), seg.get('end_time_str', '')
                                )
            # Auto-detected fibrillation/flutter regions are visual-only
            # overlays and never enter the manual segment store.
            self._add_auto_arrhythmia_segments(ref, visible_structured_events, ref_end, span)

            # Ensure overlay is updated after segments are added
            self._segment_overlay.update()
            # Raise overlay to ensure it's visible on top of canvases
            self._segment_overlay.raise_()

        # Report strips' dashed boxes follow the strips on every frame.
        if getattr(self, '_report_strips', None) is not None:
            self._report_strips.sync_overlay()

    def _refresh_segment_overlay(self):
        """Force refresh of segment overlay to ensure loaded segments are visible."""
        if hasattr(self, '_segment_overlay') and hasattr(self, '_segment_annotations'):
            print(f"[Full Disclosure] _refresh_segment_overlay called with {len(self._segment_annotations)} segments")
            # Update overlay geometry to match current canvas frame size
            if hasattr(self, '_canvas_frame'):
                self._segment_overlay.setGeometry(self._canvas_frame.rect())
            
            self._segment_overlay.clear_segments()
            ref = self._canvases[0] if self._canvases else None
            if ref and hasattr(ref, '_start_sec') and hasattr(ref, '_data') and hasattr(ref, '_fs'):
                from PyQt5.QtCore import QPoint
                ref_w  = ref.width()
                data_l = len(ref._data)
                print(f"[Full Disclosure] Canvas ref_w={ref_w}, data_l={data_l}, _start_sec={ref._start_sec}")
                if ref_w > 0 and data_l > 0:
                    ref_end = ref._start_sec + data_l / ref._fs
                    span    = ref_end - ref._start_sec
                    print(f"[Full Disclosure] Visible range: {ref._start_sec:.2f} to {ref_end:.2f}, span={span:.2f}")
                    
                    added_count = 0
                    for seg in self._segment_annotations:
                        s_sec = seg['start_sec']
                        e_sec = seg['end_sec']
                        # Check overlap with visible range
                        if max(s_sec, ref._start_sec) <= min(e_sec, ref_end):
                            if span > 0:
                                sx_local = int(((s_sec - ref._start_sec) / span) * ref_w)
                                ex_local = int(((e_sec - ref._start_sec) / span) * ref_w)
                                sx_local = max(0, min(ref_w, sx_local))
                                ex_local = max(0, min(ref_w, ex_local))
                                sx_global = ref.mapTo(self._canvas_frame, QPoint(sx_local, 0)).x()
                                ex_global = ref.mapTo(self._canvas_frame, QPoint(ex_local, 0)).x()
                                
                                self._segment_overlay.add_segment(
                                    sx_global, ex_global, s_sec, e_sec,
                                    seg['label'], seg['color'], seg.get('start_time_str', ''), seg.get('end_time_str', '')
                                )
                                added_count += 1
                    print(f"[Full Disclosure] Added {added_count} segments to overlay")
                else:
                    print(f"[Full Disclosure] Canvas not ready: ref_w={ref_w}, data_l={data_l}")
            else:
                print(f"[Full Disclosure] Canvas ref not available or missing attributes")
            # The first canvas refresh happens before the segment overlay is
            # constructed. Re-add visible automatic regions here so they are
            # visible immediately, without requiring a scroll/drag refresh.
            if ref and hasattr(ref, '_start_sec') and hasattr(ref, '_data') and hasattr(ref, '_fs'):
                ref_end = ref._start_sec + len(ref._data) / ref._fs
                span = ref_end - ref._start_sec
                self._add_auto_arrhythmia_segments(
                    ref,
                    self._structured_events_for_canvas(ref._start_sec, ref_end),
                    ref_end,
                    span,
                )
            self._segment_overlay.update()
        else:
            print(f"[Full Disclosure] _refresh_segment_overlay: overlay or annotations not available")
        if getattr(self, '_report_strips', None) is not None:
            self._report_strips.sync_overlay()



    def _set_tool_mode(self, tool_id: str, btn: "QPushButton"):
        """Activate a tool (ruler/caliper/magnify) on all canvases, or deactivate if already active."""
        tool_btns = [self.btn_ruler, self.btn_caliper, self.btn_magnify]
        if self._active_tool == tool_id:
            # Toggle off -- return to select mode
            self._active_tool = TOOL_SELECT
            self._active_tool_btn = None
            for b in tool_btns:
                b.setChecked(False)
        else:
            self._active_tool = tool_id
            self._active_tool_btn = btn
            for b in tool_btns:
                b.setChecked(b is btn)
        for c in self._canvases:
            if hasattr(c, 'set_mode'):
                c.set_mode(self._active_tool)
            if self._active_tool != TOOL_SELECT:
                # Measurement tools must start cleanly; do not retain the
                # selection-mode beat marker/vertical line after a tool switch.
                c._clicked_beat_timestamp = None
                c._clicked_beat_label = None
                c._clicked_beat_x_pos = None
                c._selected_beats = []
                c.update()
        if self._active_tool != TOOL_SELECT and hasattr(self, '_vertical_line_overlay'):
            self._vertical_line_overlay.set_line_positions([])
            self._clicked_vertical_line_x = None
        # TODO: Show/hide the strip selection overlay based on tool (disabled for now)
        # Show/hide the strip selection overlay based on tool
        # When a measurement tool is active, hide the selection box
        # if self._active_tool == TOOL_SELECT:
        #     self.overlay.show()
        # else:
        #     self.overlay.hide()
        #     self.clear_magnifier_focus()

    def keyPressEvent(self, event):
        if event.key() == Qt.Key_Return or event.key() == Qt.Key_Enter:
            event.ignore()
        elif event.key() == Qt.Key_Z and event.modifiers() & Qt.ControlModifier:
            self._undo_last_action()
        elif event.key() == Qt.Key_Space and not event.modifiers() and not event.isAutoRepeat():
            # Space: the Add Event popup, as the bottom bar's "Add Event(space)"
            # and the right-click "Add/Print Strip(space)" (2026-12-08, the
            # user). A bottom bar button with keyboard focus (the last one
            # clicked) takes Space itself first and is pressed, as before --
            # the user kept that; only a Space nothing else took comes here.
            HolterToolHandlers.handle_add_event(self)
        else:
            super().keyPressEvent(event)

    def _on_selection(self, start_offset, duration):
        sel_abs = self._current_start + start_offset
        print(f"[Full Disclosure] Strip selected: {duration:.1f}s at {sel_abs:.2f}s")
        
    def _on_overlay_double_clicked(self, start_sec, duration):
        """Open expanded view for the selected time range."""
        # TODO: Expanded view disabled for now
        # dialog = ExpandedViewDialog(self._engine, self._current_start + start_sec, duration, self)
        # dialog.exec_()
        pass


# ============================================================================
# EXPANDED VIEW DIALOG - COMMENTED OUT (Not needed for now)
# ============================================================================
# class ExpandedViewDialog(QDialog):
#     """Expanded 12-lead view for selected time range."""
#     
#     def __init__(self, replay_engine, start_sec: float, duration: float, parent=None):
#         super().__init__(parent)
#         self._engine = replay_engine
#         self._reader = replay_engine._reader
#         self._start_sec = start_sec
#         self._duration = duration
#         
#         self.setWindowTitle("Expanded View")
#         self.setWindowFlags(Qt.Window | Qt.WindowCloseButtonHint)
#         self.setWindowState(Qt.WindowMaximized)
#         
#         screen = QApplication.primaryScreen()
#         if screen:
#             self.resize(screen.availableGeometry().size())
#             
#         self.setStyleSheet(f"QDialog {{ background: {COL_BLACK}; }}")
#         
#         self._build_ui()
#         self._update_canvases()
#         
#     def _build_ui(self):
#         layout = QVBoxLayout(self)
#         layout.setContentsMargins(16, 16, 16, 16)
#         layout.setSpacing(8)
#         
#         top_bar = QFrame()
#         top_bar.setStyleSheet(f"background: {COL_DARK}; border-bottom: 1px solid {COL_GREEN_DRK}; border-radius: 4px;")
#         top_bar.setFixedHeight(44)
#         top_layout = QHBoxLayout(top_bar)
#         top_layout.setContentsMargins(14, 4, 14, 4)
#         top_layout.setSpacing(12)
#         
#         start_real = datetime.fromtimestamp(self._engine._reader.start_time + self._start_sec)
#         end_real = datetime.fromtimestamp(self._engine._reader.start_time + self._start_sec + self._duration)
#         self.lbl_time = QLabel(f"Time Range: {start_real.strftime('%H:%M:%S')} - {end_real.strftime('%H:%M:%S')}")
#         self.lbl_time.setStyleSheet(f"color: {COL_GREEN}; font-weight: bold; font-size: 15px;")
#         top_layout.addWidget(self.lbl_time)
#         
#         top_layout.addStretch()
#         
#         btn_close = QPushButton("Close")
#         btn_close.setStyleSheet("""
#             QPushButton {
#                 background: #0d1b2a; color: #a0c4e8;
#                 border: 1px solid #2a5a6d; padding: 5px 14px;
#                 font-size: 13px; font-weight: bold; border-radius: 4px;
#             }
#             QPushButton:hover {
#                 background: #162a3a;
#             }
#         """)
#         btn_close.clicked.connect(self.accept)
#         top_layout.addWidget(btn_close)
#         
#         layout.addWidget(top_bar)
#         
#         canvas_frame = QFrame()
#         canvas_frame.setStyleSheet(f"background: {COL_BLACK}; border: 1px solid {COL_GREEN_DRK}; border-radius: 4px;")
#         self.canvas_layout = QVBoxLayout(canvas_frame)
#         self.canvas_layout.setContentsMargins(8, 12, 8, 12)
#         self.canvas_layout.setSpacing(6)
#         
#         self._canvases = []
#         leads = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
#         for lead in leads:
#             row = QHBoxLayout()
#             row.setContentsMargins(0, 0, 0, 0)
#             row.setSpacing(6)
#             
#             lbl = QLabel(lead)
#             lbl.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
#             lbl.setStyleSheet(
#                 f"color: {COL_GREEN}; font-weight: bold; font-size: 16px;"
#                 f" background: #0a0f18; border-right: 1px solid {COL_GREEN_DRK};"
#                 f" padding-right: 8px; padding-top: 4px; padding-bottom:4px;"
#             )
#             lbl.setFixedWidth(52)
#             
#             canvas = ECGStripCanvas(canvas_frame, height=80, color=COL_GREEN, lead_name=lead)
#             canvas.set_paper_speed(25)
#             canvas.set_gain(2.0)  # Higher gain for expanded view
#             canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
#             
#             row.addWidget(lbl)
#             row.addWidget(canvas, 1)
#             self.canvas_layout.addLayout(row)
#             self._canvases.append(canvas)
#             
#         layout.addWidget(canvas_frame, 1)
#         
#     def _update_canvases(self):
#         end_sec = min(self._start_sec + self._duration, self._engine.duration_sec)
#         data = self._reader.read_range(self._start_sec, end_sec)
#         expected_len = int(self._duration * self._engine.fs)
#         
#         # Get beat annotations for this window
#         beat_annotations = []
#         try:
#             for m in self._engine._metrics:
#                 all_beats = m.get('all_beats', [])
#                 if not all_beats:
#                     continue
#                 for beat in all_beats:
#                     ts = float(beat.get('timestamp', 0.0))
#                     if self._start_sec <= ts <= end_sec:
#                         beat_annotations.append({
#                             'timestamp': ts,
#                             'label': str(beat.get('label', 'N'))
#                         })
#             beat_annotations.sort(key=lambda b: b['timestamp'])
#         except Exception as e:
#             print(f"[Expanded View] Error loading beat annotations: {e}")
#         
#         # Generate time array for ECG strips
#         x = np.linspace(0, self._duration, expected_len)
#         
#         # Optimization: Process data efficiently with numpy vectorization
#         for i, c in enumerate(self._canvases):
#             if i < data.shape[0] and data.shape[1] > 0:
#                 d_i = data[i]
#                 # Use numpy slicing instead of padding for better performance
#                 if len(d_i) != expected_len:
#                     if len(d_i) > expected_len:
#                         d_i = d_i[:expected_len]
#                     else:
#                         # Create padded array more efficiently
#                         padded = np.empty(expected_len, dtype=d_i.dtype)
#                         padded[:len(d_i)] = d_i
#                         padded[len(d_i):] = d_i[-1] if len(d_i) > 0 else 0
#                         d_i = padded
#                 # Convert to float32 for faster rendering and pass beat annotations
#                 c.set_data(x, np.asarray(d_i, dtype=np.float32), beat_annotations=beat_annotations, start_sec=self._start_sec)
#             else:
#                 c.set_data(x, np.zeros(expected_len, dtype=np.float32), beat_annotations=beat_annotations, start_sec=self._start_sec)
# ============================================================================

def ask_recording_clock_time(parent, t0, dur, now_offset=0.0):
    """The Go to Time dialog: the doctor types a clock time of the
    recording (the local time the screens show); returns where it is, s
    from the recording's start, or None (Cancel, or no clock time). `t0`
    the recording's start (epoch s), `dur` its length (s); the box opens on
    `now_offset` s (the frame now on screen). A recording under 24 h needs
    the time only: a time before the start's clock time is the next date
    (a recording over midnight). Longer ones also pick the day (D1, D2, ...
    = the dates the recording covers). A time outside the recording is not
    taken: a message gives the recording's span and the box opens again
    with what was typed.
    Full Disclosure's Go to Time (HolterFullDisclosureDialog.
    _go_to_time_dialog) and REPLAY's Goto Time (HolterReplayPanel.
    _goto_time) both use it; it was Full Disclosure's own until
    2026-12-30, when REPLAY's box -- elapsed time from the start, which
    sent a clock time such as 12:34:03 to the end of the recording -- was
    replaced by it."""
    from datetime import timedelta
    from datetime import time as clock_time
    from PyQt5.QtCore import QTime
    from PyQt5.QtWidgets import QComboBox, QMessageBox, QTimeEdit
    from .panels.holter_hrv import themed_message_box
    t0 = float(t0 or 0.0)
    dur = float(dur or 0.0)
    if t0 <= 0 or dur <= 0:
        themed_message_box(parent, QMessageBox.Information, "Go to Time",
                           "This recording has no clock time to go to.")
        return None
    rec_start = datetime.fromtimestamp(t0)
    rec_end = datetime.fromtimestamp(t0 + dur)
    first_sec = rec_start.replace(microsecond=0)      # the first second the strip shows
    one_day = dur < 24 * 3600.0
    days = []
    d = rec_start.date()
    while d <= rec_end.date():
        days.append(d)
        d += timedelta(days=1)
    fmt = '%H:%M:%S' if len(days) == 1 else '%d-%m-%Y %H:%M:%S'
    span = f"{rec_start.strftime(fmt)}  to  {rec_end.strftime(fmt)}"
    now = datetime.fromtimestamp(t0 + max(0.0, min(float(now_offset or 0.0), dur)))

    # The REPLAY / Add Event popups' navy theme; each button styled on
    # itself (a parent's stylesheet keeps a dialog's own button rules
    # from reaching them -- panels.holter_hrv.style_box_buttons).
    dlg = QDialog(parent)
    dlg.setWindowTitle("Go to Time")
    dlg.setModal(True)
    dlg.setWindowFlags(dlg.windowFlags() & ~Qt.WindowContextHelpButtonHint)
    dlg.setStyleSheet(
        "QDialog { background: #0B1220; }"
        "QLabel { color: #E6EDF7; font-size: 12px; background: transparent; }"
        "QTimeEdit, QComboBox { background: #0B1322; color: #E6EDF7; border: 1px solid #243552;"
        " border-radius: 6px; padding: 6px 8px; font-size: 15px; font-weight: 700;"
        " selection-background-color: #1E3A5F; }"
        "QTimeEdit:focus, QComboBox:focus, QComboBox:on { border-color: #2F80ED; background: #0F1A2E; }"
        "QComboBox QAbstractItemView { background: #0F1A2E; color: #E6EDF7;"
        " selection-background-color: #2F80ED; selection-color: #FFFFFF; border: 1px solid #243552; }")
    lay = QVBoxLayout(dlg)
    lay.setContentsMargins(18, 16, 18, 16)
    lay.setSpacing(10)
    title = QLabel("Go to time (clock time of the recording)")
    title.setStyleSheet("color: #E6EDF7; font-size: 13px; font-weight: 700; background: transparent;")
    lay.addWidget(title)
    rec_lbl = QLabel(f"Recording: {span}")
    rec_lbl.setStyleSheet("color: #9AAECB; font-size: 12px; background: transparent;")
    lay.addWidget(rec_lbl)
    row = QHBoxLayout()
    row.setSpacing(8)
    day_box = None
    if not one_day:
        day_box = QComboBox()
        for i, day in enumerate(days):
            day_box.addItem(f"D{i + 1}  {day.strftime('%d-%m-%Y')}")
        day_box.setCurrentIndex(max(0, min(len(days) - 1, (now.date() - days[0]).days)))
        row.addWidget(day_box)
    time_edit = QTimeEdit()
    time_edit.setDisplayFormat("HH:mm:ss")
    time_edit.setTime(QTime(now.hour, now.minute, now.second))
    time_edit.setMinimumWidth(130)
    row.addWidget(time_edit, 1)
    lay.addLayout(row)
    btns = QHBoxLayout()
    btns.addStretch(1)
    ok_btn, cancel_btn = QPushButton("OK"), QPushButton("Cancel")
    base = ("QPushButton { background: %s; color: #FFFFFF; border: 1px solid %s; border-radius: 6px;"
            " padding: 6px 16px; min-width: 64px; font-size: 12px; font-weight: bold; }"
            "QPushButton:hover { background: %s; border-color: #2F80ED; }")
    ok_btn.setStyleSheet(base % ('#2F80ED', '#5EA4FF', '#4B96FA'))
    cancel_btn.setStyleSheet(base % ('#13213A', '#243552', '#1A2C49'))
    for b in (ok_btn, cancel_btn):
        b.setCursor(Qt.PointingHandCursor)
        btns.addWidget(b)
    ok_btn.setDefault(True)
    ok_btn.clicked.connect(dlg.accept)
    cancel_btn.clicked.connect(dlg.reject)
    lay.addLayout(btns)
    time_edit.setFocus()
    time_edit.selectAll()

    while dlg.exec_() == QDialog.Accepted:
        qt = time_edit.time()
        hms = clock_time(qt.hour(), qt.minute(), qt.second())
        if one_day:
            target = datetime.combine(first_sec.date(), hms)
            if target < first_sec:
                target += timedelta(days=1)          # after midnight
        else:
            target = datetime.combine(days[day_box.currentIndex()], hms)
        offset = target.timestamp() - t0
        # The first second shown starts before the recording's first
        # sample (it starts at a fraction of a second): still in it.
        if -1.0 < offset <= dur:
            return max(0.0, offset)
        shown = target.strftime('%H:%M:%S' if one_day else '%d-%m-%Y %H:%M:%S')
        themed_message_box(dlg, QMessageBox.Warning, "Go to Time",
                           f"{shown} is not in this recording.\n\nRecording: {span}")
    return None


class HolterToolHandlers:
    """
    Centralized button/tool handler implementations for Holter UI.
    Extracted from holter_ui.py to reduce file size and improve maintainability.
    """
    
    @staticmethod
    def handle_patient_information(parent):
        """Show patient information dialog."""
        if hasattr(parent, '_show_patient_information'):
            parent._show_patient_information()
    
    @staticmethod
    def handle_full_disclosure(parent):
        """Open Full Disclosure dialog."""
        if hasattr(parent, "_replay_engine") and parent._replay_engine:
            from .holter_full_disclosure import HolterFullDisclosureDialog
            dialog = HolterFullDisclosureDialog(parent._replay_engine, parent)
            # Apply record settings (gain/invert) from the replay panel if available
            record_settings = getattr(parent, "_last_record_settings", None)
            if record_settings:
                dialog.apply_record_settings(record_settings)
            dialog.exec_()
        else:
            from PyQt5.QtWidgets import QMessageBox
            # the app's message box (panels.holter_hrv.themed_message_box):
            # this box's own 'QMessageBox QPushButton' style did not reach its
            # OK under the styled parent
            from .panels.holter_hrv import themed_message_box
            themed_message_box(parent, QMessageBox.Warning, "No Data",
                               "No valid replay engine found for Full Disclosure.")
    
    @staticmethod
    def handle_goto_template(parent):
        """Navigate to the Template tab."""
        # parent is HolterReplayPanel; _focus_tab lives on the top-level HolterWindow.
        # Walk up the widget tree until we find it.
        target = parent
        while target is not None:
            if hasattr(target, '_focus_tab'):
                target._focus_tab("template")
                return
            target = getattr(target, 'parentWidget', lambda: None)()
    
    @staticmethod
    def handle_gain_settings(parent, btn=None):
        """Cycle through gain settings."""
        try:
            from .theme import GAINS
        except ImportError:
            from ecg.holter.theme import GAINS
        
        gains = [g / 10.0 for g in GAINS]
        curr_g = getattr(parent, '_curr_gain_idx', 1)
        # Check current gain of channel strips if out of sync
        ch_strips = getattr(parent, "_ch_strips", [])
        if ch_strips and hasattr(ch_strips[0], '_gain'):
            try:
                int_g = int(round(ch_strips[0]._gain * 10))
                if int_g in GAINS:
                    curr_g = GAINS.index(int_g)
            except Exception:
                pass

        next_g = (curr_g + 1) % len(gains)
        parent._curr_gain_idx = next_g
        val = gains[next_g]
        
        for s in getattr(parent, "_ch_strips", []):
            s.set_gain(val)
            s.update()  # Force repaint with new gain
        if hasattr(parent, "_mini_strip") and parent._mini_strip:
            parent._mini_strip.set_gain(val)
            parent._mini_strip.update()  # Force repaint
        if btn:
            btn.setText(f"Gain: {int(val*10)}mm/mV")
    
    @staticmethod
    def handle_paper_speed(parent, btn=None):
        """Cycle through paper speed settings."""
        try:
            from .theme import PAPER_SPEEDS
        except ImportError:
            from ecg.holter.theme import PAPER_SPEEDS
        
        speeds = PAPER_SPEEDS
        curr_s = getattr(parent, '_curr_speed_idx', 1)
        next_s = (curr_s + 1) % len(speeds)
        parent._curr_speed_idx = next_s
        val = speeds[next_s]
        
        # 12.5 as it is (was int(): 12 -- the magnifier draws at the strip's mm/s)
        for s in getattr(parent, "_ch_strips", []):
            s.set_paper_speed(val)
        if hasattr(parent, "_mini_strip"):
            parent._mini_strip.set_paper_speed(val)
        if btn:
            btn.setText(f"Paper speed:{val:g}mm/s")     # "50", "12.5" (was "50.0")

        # The REPLAY panel: the frame's length from its Time-whole / Time-share
        # and this speed together (HolterReplayPanel._frame_seconds), the
        # replay reloaded there. Until 2026-12-30 the speed set 10 s x 25 / speed
        # here and Time-whole / Time-share set 10 / 3.6 s on their own -- after
        # 50 mm/s, Time-whole showed 10 s with the button still at 50 mm/s.
        if hasattr(parent, "_apply_frame_length"):
            parent._apply_frame_length()
            return

        # Adjust strip_length_sec so the replay engine delivers the right amount of data.
        parent._strip_length_sec = 10.0 * (25.0 / max(1.0, float(val)))
        if getattr(parent, "_replay_engine", None):
            try:
                parent._replay_engine.set_window_length(parent._strip_length_sec)
            except Exception:
                pass
        
        # Re-seek to force data reload with the new strip length
        try:
            current_pos = parent._slider_value_to_sec(parent._slider.value())
            parent.seek_requested.emit(current_pos)
        except Exception:
            pass
    
    @staticmethod
    def handle_strip_length(parent, btn=None):
        """Cycle through strip length settings."""
        lengths = [3, 7, 10, 15, 30]
        curr_l = getattr(parent, '_curr_length_idx', 1)
        next_l = (curr_l + 1) % len(lengths)
        parent._curr_length_idx = next_l
        val = lengths[next_l]
        parent._strip_length_sec = float(val)
        
        if getattr(parent, "_replay_engine", None):
            try:
                parent._replay_engine.set_window_length(parent._strip_length_sec)
            except Exception:
                pass
        if btn:
            btn.setText(f"Strip Length:{val}s")
    
    @staticmethod
    def apply_tool_mode_to_strips(parent, mode):
        """Apply tool mode to all ECG strips."""
        try:
            from .tool_engine import canonical_tool
        except ImportError:
            from ecg.holter.tool_engine import canonical_tool
        
        canonical_mode = canonical_tool(mode)
        parent._tool_engine.set_tool(canonical_mode)
        
        for strip in getattr(parent, "_ch_strips", []):
            if hasattr(strip, 'set_mode'):
                strip.set_mode(canonical_mode)
        if hasattr(parent._mini_strip, 'set_mode'):
            parent._mini_strip.set_mode(canonical_mode)
        for strip in getattr(parent, "_template_thumbs", []):
            if hasattr(strip, 'set_mode'):
                strip.set_mode(canonical_mode)
    
    @staticmethod
    def handle_add_event(parent):
        """Open Add Event dialog -- from the Full Disclosure bottom bar's
        "Add Event(space)" (the REPLAY tab's EVENTS button until 2026-12-08,
        the user). Its strip start time: the start of the Full Disclosure
        strip on screen (`parent._current_start`), or the replay position
        for a parent with a `_replay_engine`."""
        try:
            from .add_event_dialog import AddEventDialog
        except ImportError:
            from ecg.holter.add_event_dialog import AddEventDialog
        
        from datetime import datetime
        
        # Get current time and position
        start_time = datetime.now()
        current_sec = 0.0
        
        engine = getattr(parent, '_replay_engine', None) or getattr(parent, '_engine', None)
        if engine:
            try:
                if hasattr(parent, '_current_start'):     # Full Disclosure: the strip on screen
                    current_sec = float(parent._current_start)
                else:
                    current_sec = engine.current_position()
                # Get start time from reader if available
                if hasattr(engine, '_reader') and hasattr(engine._reader, 'start_time'):
                    start_time = datetime.fromtimestamp(engine._reader.start_time)
            except Exception:
                pass
        
        # Open dialog (no HR: the popup's HR box went 2026-12-17, E81 -- it
        # was never filled in, `_current_bpm` was set nowhere)
        dialog = AddEventDialog(parent, start_time=start_time, current_sec=current_sec)
        dialog.event_added.connect(lambda data: HolterToolHandlers._on_event_added(parent, data))
        # Its strip as a dashed box on Full Disclosure from the moment it
        # opens, moved by << / >> / a new start time or Print Len., gone
        # when it closes; "Add Event" leaves the saved strip with its label
        # (2026-12-17, the user; report_strips.ReportStripController.
        # set_preview). The screen is not moved when it opens.
        controller = getattr(parent, '_report_strips', None)
        if controller is not None:
            dialog.strip_changed.connect(controller.set_preview)
            controller.set_preview(dialog.strip_data(), follow=False)
        try:
            dialog.exec_()
        finally:
            if controller is not None:
                controller.set_preview(None)
    
    @staticmethod
    def _on_event_added(parent, event_data: dict):
        """Handle event data from Add Event dialog. "Add Event" saves a report
        strip (report_strips.py: report_strips.json in the recording folder,
        dashed box in Full Disclosure, Undo); was kept in memory only.
        "Instant print" / "Export as pdf" add it the same way, then print it /
        write it to a PDF (2026-12-17, E80)."""
        print(f"[Add Event] Event added: {event_data}")

        # Add event to parent's event list
        if hasattr(parent, '_custom_events'):
            parent._custom_events.append(event_data)
        else:
            parent._custom_events = [event_data]

        # Handle different actions
        action = event_data.get('action', 'add_event')

        if action in ('instant_print', 'export_pdf'):
            # the strip added as with "Add Event", then printed / written to a
            # PDF (2026-12-17, E80; were TODO: nothing happened and the strip
            # was not saved) -- report_strips.ReportStripController.output_from_dialog
            controller = getattr(parent, '_report_strips', None)
            if controller is not None:
                controller.output_from_dialog(event_data, action)
        elif action == 'add_event':
            print(f"[Add Event] Event added at timestamp {event_data['timestamp']}")
            controller = getattr(parent, '_report_strips', None)
            if controller is not None:
                controller.add_from_dialog(event_data)
