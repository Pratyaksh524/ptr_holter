from __future__ import annotations

import gc
import json
import math
import os
import shutil
import sys
import threading
import time
from datetime import datetime, timedelta
from typing import Dict, List, Optional

import numpy as np

from PyQt5.QtCore import QEvent, QPoint, QPointF, QRect, QThread, QTimer, Qt, QObject, pyqtSignal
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

from ..tool_engine import (
    amplitude_mv_from_pixels,
    caliper_label,
    canonical_tool,
    interval_ms_from_pixels,
    ruler_label,
)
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
)

try:
    # Shared morphology-preserving display filter.  The Gaussian low-pass in
    # enhanced_filter.py has no overshoot/ringing around QRS edges.
    from ...enhanced_filter import gaussian_lowpass
except ImportError:
    gaussian_lowpass = None

try:
    # Existing morphology-preserving AC cleaner for the visible waveform only.
    from ...ecg_filters import apply_ac_filter_multi, apply_ac_third_harmonic_multi, apply_dft_filter
except ImportError:
    apply_ac_filter_multi = None
    apply_ac_third_harmonic_multi = None
    apply_dft_filter = None

try:
    # Mains (50/60 Hz) notch for the full-disclosure display strip.
    from ...enhanced_filter import make_notch
    from scipy.signal import filtfilt as scipy_filtfilt
except ImportError:
    make_notch = None
    scipy_filtfilt = None


try:
    # Zero-phase 50 / 60 Hz notches for the strip. The filter itself is
    # enhanced_filter.remove_mains (it was defined here): the QRS axis uses it
    # too, and the ischemia / axis cache is keyed on the files it hashes,
    # which a UI module is not part of.
    from ...enhanced_filter import remove_mains as _remove_mains
except ImportError:
    def _remove_mains(x, fs):
        return x


# ---------------------------------------------------------------------------
# The strip's display filters with their coefficients designed once
# (2026-12-10, scroll smoothness). enhanced_filter.remove_mains and
# ecg_filters.apply_dft_filter design their notch / Butterworth and call
# scipy's filtfilt, which works out the filter's steady state (lfilter_zi)
# on every call: for the 12 strips of one scroll frame that was 24 designs
# and 96 steady states, ~40 ms of a ~95 ms filter pass, none of it depending
# on the data. _filtfilt_cached is scipy.signal.filtfilt step for step
# (method 'pad', odd extension of 3 * max(len(a), len(b)) samples, the
# steady state scaled by the first sample, forward, then backward) with the
# design and steady state kept per (filter, fs); its output is bit for bit
# scipy's (np.array_equal on 4 positions x 12 leads of 2026-12-10_10-54-52).
# Those two modules are left as they are: the ischemia / axis caches are
# keyed on their contents, and StableBeatTimes / _display_filtered keep
# calling them. Without scipy both fall back to the originals.
try:
    from scipy.signal import butter as _sp_butter, lfilter as _sp_lfilter, lfilter_zi as _sp_lfilter_zi
    from scipy.signal._arraytools import odd_ext as _sp_odd_ext
    from ...enhanced_filter import make_notch as _make_notch_for_cache
except ImportError:
    _sp_butter = None

_filter_design_cache = {}


def _filtfilt_cached(b, a, zi, x):
    """scipy.signal.filtfilt(b, a, x) with the steady state `zi` given."""
    edge = 3 * max(len(a), len(b))
    ext = _sp_odd_ext(x, edge, axis=-1)
    y, _ = _sp_lfilter(b, a, ext, axis=-1, zi=zi * ext[0])
    y, _ = _sp_lfilter(b, a, y[::-1], axis=-1, zi=zi * y[-1])
    return y[::-1][edge:-edge]


def _notch_cached(x, fs):
    """enhanced_filter.remove_mains (50 and 60 Hz zero-phase notches), same
    output, coefficients and steady state designed once per fs."""
    if _sp_butter is None:
        return _remove_mains(x, fs)
    x = np.asarray(x, dtype=float)
    for mains_hz in (50.0, 60.0):
        if mains_hz < fs / 2.0:
            key = ('notch', mains_hz, fs)
            if key not in _filter_design_cache:
                bq = _make_notch_for_cache(mains_hz, fs)
                b, a = np.asarray(bq.b, dtype=float), np.asarray(bq.a, dtype=float)
                _filter_design_cache[key] = (b, a, _sp_lfilter_zi(b, a))
            b, a, zi = _filter_design_cache[key]
            x = _filtfilt_cached(b, a, zi, x)
    return x


def _highpass_05_cached(x, fs):
    """ecg_filters.apply_dft_filter(x, fs, "0.5") (2nd-order Butterworth
    high-pass, filtfilt twice), same output, designed once per fs."""
    if _sp_butter is None or apply_dft_filter is None:
        return apply_dft_filter(x, fs, "0.5") if apply_dft_filter is not None else x
    normalized_cutoff = 0.5 / (fs / 2.0)
    if normalized_cutoff <= 0 or normalized_cutoff >= 0.5:      # apply_dft_filter's own guard
        return x
    key = ('hp05', fs)
    if key not in _filter_design_cache:
        b, a = _sp_butter(2, normalized_cutoff, btype='high')
        _filter_design_cache[key] = (b, a, _sp_lfilter_zi(b, a))
    b, a, zi = _filter_design_cache[key]
    x = np.asarray(x, dtype=float)
    return _filtfilt_cached(b, a, zi, _filtfilt_cached(b, a, zi, x))


def _display_tail(x, fs):
    """The strip's last display steps: 3-point median (tiny isolated spikes)
    then one zero-phase 25 Hz Gaussian pass (no overshoot / ringing, so no
    false notch at the J point)."""
    x = np.asarray(x, dtype=float)
    if gaussian_lowpass is None:
        return x
    if x.size >= 3:
        p = np.pad(x, (1, 1), mode="edge")
        x = np.median(np.stack((p[:-2], p[1:-1], p[2:]), axis=0), axis=0)
    return gaussian_lowpass(x, 25.0, fs)


def display_filter_block(padded, fs, pad_start_sec, baseline_on=False, mask_spans_sec=None):
    """ECGStripCanvas's display filtering of one lead over `padded` (a strip
    or block of the recording with real samples around it; `pad_start_sec`
    is padded[0]'s recording time). Returns (display, wiggle_input), both the
    length of `padded` and WITHOUT the strip's own level (set_data adds the
    strip's raw median back; a 0.5 Hz high-pass has removed the DC anyway).

    display: adaptive 50 Hz cleanup, 50 / 60 Hz notches, baseline wander
    removal when `baseline_on` (two_stage_median_baseline_filter, bridged
    across the `mask_spans_sec` wide beats), 0.5 Hz high-pass, then
    _display_tail. wiggle_input: notches, 0.5 Hz high-pass, _display_tail
    only -- the older path the Artifact wiggle and Unidentified markings
    are judged on (_visible_mains_wiggle), unchanged on purpose.

    Shared by set_data (its own padded strip) and Full Disclosure's block
    cache (holter_full_disclosure._DisplayFilterCache: 30 s blocks filtered
    once, every scroll frame then only slices them). The filters are
    zero-phase and local (notch and high-pass transients die within the 2 s
    of real padding, the medians and the Gaussian see a fixed window), so a
    slice out of a filtered block equals the strip filtered on its own
    within 0.35% of the trace's peak-to-peak (median 0.0002 ADC; 10 and 30 s
    windows at 5 positions of 2026-12-10_10-54-52, 2026-12-10) -- under a
    tenth of a pixel on an 80 px strip.
    """
    fs = float(fs or 500.0)
    padded = np.asarray(padded, dtype=float)
    # The older filtered input for Artifact / Unidentified marking and
    # StableBeatTimes. Only the display copy below gets the stronger
    # interpolated AC cleanup.
    marking = _notch_cached(padded, fs)
    # The adaptive cleaner runs on the un-notched display copy; pre-notching
    # would hide the tone its phase / slip tracker measures.
    x = padded
    if apply_ac_filter_multi is not None:
        x = apply_ac_filter_multi(x, fs, "50")
    if apply_ac_third_harmonic_multi is not None:
        # Harmonic cleanup before the median smoother, which can otherwise
        # fold 150 Hz into 50 Hz.
        x = apply_ac_third_harmonic_multi(x, fs, "50")
    x = _notch_cached(x, fs)
    # Baseline wander removal (on in Full Disclosure): the two-stage median
    # baseline is taken out before the 0.5 Hz high-pass, which then runs as
    # it always has. The Artifact wiggle is judged WITHOUT this step.
    if baseline_on:
        try:
            from ...holter.two_stage_median_baseline_filter import remove_baseline_wander
            spans = [(int((a - pad_start_sec) * fs), int((b - pad_start_sec) * fs))
                     for a, b in (mask_spans_sec or [])]
            x = remove_baseline_wander(x, fs, spans)
        except Exception:
            pass
    x = _highpass_05_cached(x, fs)
    marking = _highpass_05_cached(marking, fs)
    return _display_tail(x, fs), _display_tail(marking, fs)


# Waveform colour (and lead I "A" mark) for the visible mains wiggle of an
# auto-detected Artifact, and for a lead's electrode artifact
# (LeadArtifactMarks: coloured on the leads that show it, "A" on lead I).
AUTO_ARTIFACT_COLOR = "#F4A460"

# PVC / PAC beats of ectopic_beats_detector (Full Disclosure sets them, see
# ECGStripCanvas._ectopic_marks): the beat's QRS and T wave in this colour on
# every lead, and its letter "V" / "S" above it on lead I. Red / blue, as
# Holter systems mark ventricular / supraventricular ectopy; on the Graph
# Mode paper (pink, red grid) the darker pair, so the red does not merge
# with the grid. Not used by any segment band or other marking colour.
ECTOPIC_MARK_COLORS = {
    'dark': {'V': '#FF1744', 'S': '#2979FF', 'VE': '#FF1744', 'AE': '#00B8D4', 'JE': '#FF9100'},
    'graph': {'V': '#B71C1C', 'S': '#1565C0', 'VE': '#B71C1C', 'AE': '#008FA3', 'JE': '#C56F00'},
}
# y (px from the lead I strip's top) of the "V" / "S" letter and its time.
ECTOPIC_LABEL_BASELINE = 28


def _visible_mains_wiggle(d, fs, start_sec, events):
    """Sample spans (start_idx, end_idx) of the displayed strip `d` where an
    auto-detected mains Artifact's interference is still visible on screen.

    The display notch removes steady 50/60 Hz, so the stretch inside an
    Artifact looks clean; what stays visible is the notch's short wiggle
    where the interference starts and stops (~0.2-0.5 s). Only those spots
    are returned: the strip's 40-70 Hz envelope, within 1 s of an Artifact
    start or end, above twice this lead's own baseline level elsewhere
    (QRS left out, so a tall-QRS lead such as V2 still shows its wiggle).
    A QRS falling inside a wiggle is left uncoloured."""
    if scipy_filtfilt is None or d.size < int(fs) or fs <= 140:
        return []
    n = d.size
    zone = np.zeros(n, dtype=bool)
    for ev in events or []:
        if str(ev.get('source', '')).lower() != 'auto':
            continue
        if str(ev.get('label', ev.get('type', '')) or '').strip().lower() != 'artifact':
            continue
        if ev.get('end_timestamp') is None:
            continue
        for edge in (float(ev.get('timestamp', 0.0) or 0.0), float(ev['end_timestamp'])):
            a = int((edge - 1.0 - start_sec) * fs)
            b = int((edge + 1.0 - start_sec) * fs)
            if b > 0 and a < n:
                zone[max(0, a):min(n, b)] = True
    if not zone.any() or zone.sum() > 0.8 * n:
        return []
    from scipy.signal import butter
    from scipy.ndimage import binary_closing, binary_dilation, maximum_filter1d, median_filter
    d = np.asarray(d, dtype=float)
    bb, ab = butter(2, [40.0 / (fs / 2.0), 70.0 / (fs / 2.0)], 'band')
    env = maximum_filter1d(np.abs(scipy_filtfilt(bb, ab, d)), max(1, int(0.025 * fs)))
    # QRS: far from the strip's slow 0.2 s median, compared with its tallest beat.
    swing = np.abs(d - median_filter(d, size=int(0.2 * fs) | 1, mode='nearest'))
    qrs = binary_dilation(swing > 0.25 * float(np.percentile(swing, 99.5)),
                          structure=np.ones(int(0.04 * fs) + 1, dtype=bool))
    quiet = ~zone & ~qrs
    if not quiet.any():
        return []
    ref = float(np.percentile(env[quiet], 99))
    wiggle = binary_closing(zone & (env > 2.0 * ref), structure=np.ones(int(0.1 * fs) + 1, dtype=bool))
    idx = np.flatnonzero(wiggle & ~qrs)
    spans = []
    for i in idx:
        if spans and i == spans[-1][1] + 1:
            spans[-1][1] = i
        else:
            spans.append([i, i])
    return [(a, b) for a, b in spans if b - a >= int(0.03 * fs)]


def keep_artifact_wiggle_in_all_leads(canvases):
    """An Artifact wiggle is marked only where it shows in every lead: each
    canvas keeps a wiggle span of its own only if every other lead with a
    signal also has one within 0.25 s of it. Call after set_data() on all
    the canvases of one window (they must cover the same samples)."""
    leads = [c for c in canvases
             if getattr(c, '_data', None) is not None and np.asarray(c._data).size > 1
             and float(np.ptp(np.asarray(c._data, dtype=float))) > 0.0]
    if not leads:
        return
    n = min(np.asarray(c._data).size for c in leads)
    pad = int(0.25 * float(leads[0]._fs or 500))
    common = np.ones(n, dtype=bool)
    for c in leads:
        has = np.zeros(n, dtype=bool)
        for a, b in getattr(c, '_artifact_wiggle', []):
            has[max(0, a - pad):min(n, b + pad + 1)] = True
        common &= has
    for c in canvases:
        c._artifact_wiggle = [(a, b) for a, b in getattr(c, '_artifact_wiggle', [])
                              if common[min(a, n - 1):min(b, n - 1) + 1].any()]
        c.update()


# Each Artifact edge is judged on these fixed 10 s "virtual strips" (start =
# edge + offset), the same check the visible strip used to run; a wiggle
# found on any of them is kept. Extra filter room read on each side.
_ARTIFACT_STRIP_OFFSETS_SEC = (-8.0, -5.0, -2.0)
_ARTIFACT_STRIP_SEC = 10.0
_ARTIFACT_EDGE_PAD_SEC = 2.0
_artifact_wiggle_cache = {}


def _display_filtered(raw, fs, lead_in, n):
    """The strip's own display filtering (ECGStripCanvas.set_data) on a
    padded read: 50/60 Hz notch, 0.5 Hz high-pass, 3-point median, 25 Hz
    Gaussian; returns the n samples starting at lead_in."""
    # Keep this helper on the original display-filter path. It is also used
    # by artifact-wiggle detection and StableBeatTimes; changing it would
    # change artifact/unidentified markings and displayed beat labels.
    x = _remove_mains(np.asarray(raw, dtype=float), fs)
    if apply_dft_filter is not None:
        x = np.asarray(apply_dft_filter(x, fs, "0.5"), dtype=float)
    x = x[lead_in:lead_in + n]
    if gaussian_lowpass is not None and x.size >= 3:
        p = np.pad(x, (1, 1), mode="edge")
        x = gaussian_lowpass(np.median(np.stack((p[:-2], p[1:-1], p[2:]), axis=0), axis=0), 25.0, fs)
    return np.asarray(x, dtype=float)


class StableBeatTimes:
    """R-peak times for the RR / HR labels of the Full Disclosure strips,
    found once per FIXED chunk of the recording (CHUNK_SEC, aligned at
    multiples of CHUNK_SEC) instead of on whatever slice is on screen, so a
    beat's label does not change while the strip is scrolled.

    Why: Pan-Tompkins' threshold is mean + k * std of its envelope over the
    whole signal it is given. Run on the visible slice, one scroll step that
    brings a big artifact into the slice's edge (seen: a sine burst at the
    right edge) lifts that threshold above every ordinary beat -- 39 peaks
    on the strip at one position, 2 peaks 1 s further on, and all the RR / HR
    numbers gone. Here a chunk's peaks depend only on that chunk (+/-
    KEEP_PAD_SEC, so a beat on a chunk edge is still found; peaks outside
    the chunk are dropped, and two found close together at a join count
    once -- see peaks_between). The chunk is read with
    FILTER_PAD_SEC of real samples around it only to run the display filters
    (they bend the first / last second of a short slice).

    Same recipe as the strip's own detection: the strip's display filtering
    of Lead I, Pan-Tompkins, and a companion lead (II, V5, V6, V4, V3, V2,
    aVF) when it is >= 1.3x larger or Lead I gives <= 2 peaks and it finds
    more. Used only for the RR / HR numbers; the strip's other peak uses
    (vertical lines, click snapping) are unchanged."""

    CHUNK_SEC = 10.0
    KEEP_PAD_SEC = 0.5
    FILTER_PAD_SEC = 2.0
    ALT_LEADS = ('II', 'V5', 'V6', 'V4', 'V3', 'V2', 'aVF')
    MIN_GAP_SEC = 0.2
    # peaks_between: closer than FAST_GAP_SEC is the same beat; FAST_GAP_SEC
    # to MIN_GAP_SEC is a fast-rate beat (pan_tompkins' FAST_GAP_SEC and
    # FAST_MIDDLE_FRAC, FIX-PT5).
    FAST_GAP_SEC = 0.16
    FAST_MIDDLE_FRAC = 0.80
    HOLE_SEC = 2.0

    def __init__(self, reader):
        self._reader = reader
        self._cache = {}

    def _chunk_peaks(self, k):
        reader = self._reader
        fs = float(reader.fs)
        names = [str(n) for n in (getattr(reader, 'lead_names', None) or [])]
        dur = float(reader.duration_sec)
        c0, c1 = k * self.CHUNK_SEC, min(dur, (k + 1) * self.CHUNK_SEC)
        if c1 - c0 < 0.5 or 'I' not in names:
            return []
        r0 = max(0.0, c0 - self.FILTER_PAD_SEC - self.KEEP_PAD_SEC)
        r1 = min(dur, c1 + self.FILTER_PAD_SEC + self.KEEP_PAD_SEC)
        raw = reader.read_range(r0, r1)
        if raw is None or raw.shape[1] < int(fs):
            return []
        # The detection slice: the chunk +/- KEEP_PAD_SEC (clipped to the read).
        a = int(round((max(r0, c0 - self.KEEP_PAD_SEC) - r0) * fs))
        b = int(round((min(r1, c1 + self.KEEP_PAD_SEC) - r0) * fs))
        b = min(b, raw.shape[1])
        if b - a < 50:
            return []
        try:
            from ecg.pan_tompkins import pan_tompkins
        except ImportError:
            from ...pan_tompkins import pan_tompkins

        def filtered(lead):
            return _display_filtered(raw[names.index(lead)], fs, a, b - a)

        sig = filtered('I')
        best = pan_tompkins(sig, fs=fs)
        ptp_i = float(np.ptp(sig)) if sig.size else 0.0
        for lead in self.ALT_LEADS:
            if lead not in names or names.index(lead) >= raw.shape[0]:
                continue
            alt = filtered(lead)
            if float(np.ptp(alt)) > ptp_i * 1.3 or len(best) <= 2:
                alt_peaks = pan_tompkins(alt, fs=fs)
                if len(alt_peaks) > len(best):
                    best = alt_peaks
        t_a = r0 + a / fs
        # Fill beat-free holes (>= HOLE_SEC, chunk edges included) in the
        # chosen lead from a companion lead -- only its peaks INSIDE a hole
        # are added, the chosen lead's own peaks never change. Seen: the
        # simulator switching mid-chunk from narrow beats to wide beats with
        # a 5x taller Lead I envelope; the chunk-wide threshold (mean +
        # 0.5 std) then sits just above every narrow beat, Lead I keeps only
        # the wide ones and the strip shows one 5257 ms label over five
        # unlabelled beats, where Lead II finds all of them.
        # The MIN_GAP_SEC margin keeps a hole off the chosen lead's own peaks
        # (the same beat seen a few ms apart on another lead); it is not
        # applied at the chunk edges, which are not beats.
        own = sorted(int(p) for p in best)
        lo, hi = int(round((max(c0, t_a) - t_a) * fs)), int(round((min(c1, r0 + b / fs) - t_a) * fs))
        margin = int(round(self.MIN_GAP_SEC * fs))
        edges = [(lo, 0)] + [(p, margin) for p in own] + [(hi, 0)]
        holes = [(x + mx, y - my) for (x, mx), (y, my) in zip(edges, edges[1:])
                 if y - x >= self.HOLE_SEC * fs]
        if holes:
            fill = []
            for lead in self.ALT_LEADS:
                if lead not in names or names.index(lead) >= raw.shape[0]:
                    continue
                inside = [int(p) for p in pan_tompkins(filtered(lead), fs=fs)
                          if any(h0 < int(p) < h1 for h0, h1 in holes)]
                if len(inside) > len(fill):
                    fill = inside
            best = own + fill
        return sorted(t for t in (t_a + int(p) / fs for p in best) if c0 <= t < c1)

    def _peaks_of(self, k):
        if k not in self._cache:
            self._cache[k] = self._chunk_peaks(k)
        return self._cache[k]

    def peaks_between(self, start_sec, end_sec):
        """Sorted peak times (s) inside [start_sec, end_sec].

        The chunks' peaks are joined in time order. A peak less than
        FAST_GAP_SEC after the one kept before it is that same beat and is
        dropped. One FAST_GAP_SEC to MIN_GAP_SEC after it:
          - from the same chunk: kept. Pan-Tompkins keeps a peak that close
            only as a fast-rate beat (FIX-PT5: QRS-sized, midway, in a run).
          - at a chunk join (the two from different chunks): kept only when
            it sits midway between the peak before it and the one after it
            (shorter gap >= FAST_MIDDLE_FRAC x longer, FIX-PT5's own test),
            i.e. inside a fast run; otherwise dropped, as before.
        Until 2026-12-17 (E2) every peak under MIN_GAP_SEC was dropped, and
        an RR of exactly 0.2 s comes out as 0.19999... in floats: 2026-11-12
        16:19:27 NoWander 203-263 s (300 bpm) had 299 beats in the chunks,
        194 on the strip (~192 bpm). The join test keeps out the two 300+
        bpm readings a plain 0.16 s join gave, each where one chunk's chosen
        lead saw noise next to the other chunk's real beat: 2026-10-30
        14:55:20 at 450.15 s (V3 noise 194 ms after a QRS; 309 bpm where the
        rhythm is 87) and 2026-11-27 14:38:41 at 130.0 s (a real beat 198 ms
        after Lead I noise at 129.80 s)."""
        dur = float(self._reader.duration_sec)
        k0 = int(max(0.0, start_sec) // self.CHUNK_SEC)
        k1 = int(min(dur, end_sec) // self.CHUNK_SEC)
        merged, merged_k = [], None
        for k in range(k0, k1 + 1):
            peaks = self._peaks_of(k)
            for i, t in enumerate(peaks):
                if merged:
                    gap = t - merged[-1]
                    if gap < self.FAST_GAP_SEC:
                        continue
                    if gap < self.MIN_GAP_SEC and merged_k != k:
                        nxt = peaks[i + 1] if i + 1 < len(peaks) else next(iter(self._peaks_of(k + 1)), None)
                        if nxt is None or min(gap, nxt - t) < self.FAST_MIDDLE_FRAC * max(gap, nxt - t):
                            continue
                merged.append(t)
                merged_k = k
        return [t for t in merged if start_sec <= t <= end_sec]


def _artifact_edge_wiggle(reader, edge, events):
    """{lead name: [(t0, t1), ...]} (recording seconds) of the visible wiggle
    at one Artifact edge. The strip's own check (_visible_mains_wiggle, then
    the every-lead rule) is run on fixed 10 s virtual strips around the edge
    (_ARTIFACT_STRIP_OFFSETS_SEC) and their marks are united -- the same
    answer however the real strip is scrolled. Cached per edge."""
    key = (str(getattr(reader, 'path', id(reader))), round(float(edge), 3),
           tuple((round(float(e['timestamp']), 3), round(float(e['end_timestamp']), 3)) for e in events))
    if key in _artifact_wiggle_cache:
        return _artifact_wiggle_cache[key]
    out = {}
    try:
        fs = float(getattr(reader, 'fs', 500) or 500)
        total = float(getattr(reader, 'duration_sec', edge + 20.0) or (edge + 20.0))
        names = list(getattr(reader, 'lead_names', []) or [])
        for off in _ARTIFACT_STRIP_OFFSETS_SEC:
            w0 = max(0.0, edge + off)
            w1 = min(total, w0 + _ARTIFACT_STRIP_SEC)
            r0 = max(0.0, w0 - _ARTIFACT_EDGE_PAD_SEC)
            r1 = min(total, w1 + _ARTIFACT_EDGE_PAD_SEC)
            blk = reader.read_range(r0, r1)
            lead_in, n = int(round((w0 - r0) * fs)), int(round((w1 - w0) * fs))
            if blk is None or n < int(fs):
                continue
            spans_by_lead = {}
            for i, name in enumerate(names[:blk.shape[0]]):
                raw = np.asarray(blk[i], dtype=float)
                if raw.size < lead_in + n or float(np.ptp(raw)) <= 0.0:
                    continue
                d = _display_filtered(raw, fs, lead_in, n)
                spans_by_lead[name] = _visible_mains_wiggle(d, fs, w0, events)
            if not spans_by_lead:
                continue
            # Every-lead rule (keep_artifact_wiggle_in_all_leads) on this strip.
            pad = int(0.25 * fs)
            common = np.ones(n, dtype=bool)
            for spans in spans_by_lead.values():
                has = np.zeros(n, dtype=bool)
                for a, b in spans:
                    has[max(0, a - pad):min(n, b + pad + 1)] = True
                common &= has
            for name, spans in spans_by_lead.items():
                for a, b in spans:
                    t0, t1 = w0 + a / fs, w0 + b / fs
                    if abs(0.5 * (t0 + t1) - edge) <= 1.5 and common[min(a, n - 1):min(b, n - 1) + 1].any():
                        out.setdefault(name, []).append((t0, t1))
        for name, spans in out.items():
            spans.sort()
            merged = [list(spans[0])]
            for t0, t1 in spans[1:]:
                if t0 <= merged[-1][1]:
                    merged[-1][1] = max(merged[-1][1], t1)
                else:
                    merged.append([t0, t1])
            out[name] = [tuple(m) for m in merged]
    except Exception:
        out = {}
    _artifact_wiggle_cache[key] = out
    return out


# Inside an Artifact, away from its edges, the display notch can still leave
# a visible wiggle where the interference itself jumps (seen: 50 Hz Artifact
# 16:50:04-16:50:47, the 60 Hz part jumping from ~130 to ~536 at a rhythm
# change, 16:50:20 -- wiggle 77-83 on the strip vs ~3-7 around it, on every
# lead, and left uncoloured since it was 16 s from either edge). Judged on
# fixed tiles of the recording (so it stays put while scrolling): a lead's
# wiggle is where its 40-70 Hz envelope is over _INTERIOR_WIGGLE_FACTOR x
# its own 90th percentile in that tile (QRS left out), inside an Artifact.
_ARTIFACT_TILE_SEC = 20.0
_INTERIOR_WIGGLE_FACTOR = 3.0
_artifact_tile_cache = {}


def _interior_mains_wiggle(d, fs):
    """Sample spans of the displayed strip `d` whose 40-70 Hz envelope
    stands out from the strip's own residual (see _ARTIFACT_TILE_SEC)."""
    if scipy_filtfilt is None or d.size < int(fs) or fs <= 140:
        return []
    from scipy.signal import butter
    from scipy.ndimage import binary_closing, binary_dilation, maximum_filter1d, median_filter
    d = np.asarray(d, dtype=float)
    bb, ab = butter(2, [40.0 / (fs / 2.0), 70.0 / (fs / 2.0)], 'band')
    env = maximum_filter1d(np.abs(scipy_filtfilt(bb, ab, d)), max(1, int(0.025 * fs)))
    swing = np.abs(d - median_filter(d, size=int(0.2 * fs) | 1, mode='nearest'))
    qrs = binary_dilation(swing > 0.25 * float(np.percentile(swing, 99.5)),
                          structure=np.ones(int(0.04 * fs) + 1, dtype=bool))
    if qrs.all():
        return []
    ref = float(np.percentile(env[~qrs], 90))
    if ref <= 0.0:
        return []
    wiggle = binary_closing(env > _INTERIOR_WIGGLE_FACTOR * ref,
                            structure=np.ones(int(0.1 * fs) + 1, dtype=bool)) & ~qrs
    spans = []
    for i in np.flatnonzero(wiggle):
        if spans and i == spans[-1][1] + 1:
            spans[-1][1] = i
        else:
            spans.append([i, i])
    return [(a, b) for a, b in spans if b - a >= int(0.03 * fs)]


def _artifact_tile_wiggle(reader, tile0, art_spans):
    """{lead name: [(t0, t1), ...]} (recording seconds) of the interior
    wiggle in one tile [tile0, tile0 + _ARTIFACT_TILE_SEC), kept only inside
    an Artifact (art_spans) and only where every lead shows it (within
    0.25 s), as the edge check does. Cached per tile."""
    key = (str(getattr(reader, 'path', id(reader))), round(float(tile0), 3),
           tuple((round(a, 3), round(b, 3)) for a, b in art_spans))
    if key in _artifact_tile_cache:
        return _artifact_tile_cache[key]
    out = {}
    try:
        fs = float(getattr(reader, 'fs', 500) or 500)
        total = float(getattr(reader, 'duration_sec', tile0 + _ARTIFACT_TILE_SEC) or (tile0 + _ARTIFACT_TILE_SEC))
        names = list(getattr(reader, 'lead_names', []) or [])
        w0, w1 = tile0, min(total, tile0 + _ARTIFACT_TILE_SEC)
        r0, r1 = max(0.0, w0 - _ARTIFACT_EDGE_PAD_SEC), min(total, w1 + _ARTIFACT_EDGE_PAD_SEC)
        blk = reader.read_range(r0, r1)
        lead_in, n = int(round((w0 - r0) * fs)), int(round((w1 - w0) * fs))
        if blk is not None and n >= int(fs):
            spans_by_lead = {}
            for i, name in enumerate(names[:blk.shape[0]]):
                raw = np.asarray(blk[i], dtype=float)
                if raw.size < lead_in + n or float(np.ptp(raw)) <= 0.0:
                    continue
                spans_by_lead[name] = _interior_mains_wiggle(_display_filtered(raw, fs, lead_in, n), fs)
            if spans_by_lead:
                pad = int(0.25 * fs)
                common = np.ones(n, dtype=bool)
                for spans in spans_by_lead.values():
                    has = np.zeros(n, dtype=bool)
                    for a, b in spans:
                        has[max(0, a - pad):min(n, b + pad + 1)] = True
                    common &= has
                for name, spans in spans_by_lead.items():
                    for a, b in spans:
                        t0, t1 = w0 + a / fs, w0 + b / fs
                        if common[min(a, n - 1):min(b, n - 1) + 1].any() \
                                and any(s <= t0 and t1 <= e for s, e in art_spans):
                            out.setdefault(name, []).append((t0, t1))
    except Exception:
        out = {}
    _artifact_tile_cache[key] = out
    return out


def apply_artifact_wiggle_from_recording(canvases, reader, events):
    """Colour each strip's Artifact wiggle from the recording itself, not
    from what the strip happens to show: the wiggle at each auto Artifact
    edge is judged once on a fixed stretch around that edge
    (_artifact_edge_wiggle), so it stays put while scrolling. Was judged on
    the visible 10 s strip, whose own quiet part set the threshold -- a
    noisy stretch scrolling into view lifted it over the wiggle in a few
    leads and the every-lead rule then dropped the mark (seen: threshold
    6.8 with the strip at 32 s, 34.6 at 33 s, wiggle 38.4; aVL/V1/V2 lost
    it and the mark vanished). Same check, now on fixed virtual strips per
    edge (_artifact_edge_wiggle). Call after set_data() on all canvases."""
    if reader is None:
        keep_artifact_wiggle_in_all_leads(canvases)
        return
    artifacts = [
        ev for ev in events or []
        if isinstance(ev, dict) and str(ev.get('source', '')).lower() == 'auto'
        and str(ev.get('label', ev.get('type', '')) or '').strip().lower() == 'artifact'
        and ev.get('end_timestamp') is not None
    ]
    # Only edges whose wiggle zone (+/- 1 s) can reach the shown strip.
    shown = [(float(getattr(c, '_start_sec', 0.0) or 0.0),
              float(getattr(c, '_start_sec', 0.0) or 0.0)
              + np.asarray(c._data).size / float(getattr(c, '_fs', 500) or 500))
             for c in canvases if getattr(c, '_data', None) is not None and np.asarray(c._data).size]
    view0 = min((a for a, _ in shown), default=0.0) - 1.5
    view1 = max((b for _, b in shown), default=0.0) + 1.5
    times = {}
    for ev in artifacts:
        for edge in (float(ev.get('timestamp', 0.0) or 0.0), float(ev['end_timestamp'])):
            if not (view0 <= edge <= view1):
                continue
            near = [e for e in artifacts
                    if float(e['timestamp']) < edge + _ARTIFACT_STRIP_SEC
                    and float(e['end_timestamp']) > edge - _ARTIFACT_STRIP_SEC]
            for name, spans in _artifact_edge_wiggle(reader, edge, near).items():
                times.setdefault(name, []).extend(spans)
    # Interior wiggle (_artifact_tile_wiggle), on the tiles the view touches.
    art_spans = sorted((float(ev['timestamp']), float(ev['end_timestamp'])) for ev in artifacts)
    tile = _ARTIFACT_TILE_SEC
    k = int(np.floor(max(0.0, view0) / tile))
    while k * tile < view1:
        t0, t1 = k * tile, (k + 1) * tile
        inside = [(a, b) for a, b in art_spans if a < t1 and b > t0]
        if inside:
            for name, spans in _artifact_tile_wiggle(reader, t0, inside).items():
                times.setdefault(name, []).extend(spans)
        k += 1
    # One edge shared by two Artifacts (one ends where the next starts) is
    # judged twice; merge so each wiggle is listed once.
    for name, spans in times.items():
        spans.sort()
        merged = [list(spans[0])]
        for t0, t1 in spans[1:]:
            if t0 <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], t1)
            else:
                merged.append([t0, t1])
        times[name] = [tuple(m) for m in merged]
    for c in canvases:
        data = getattr(c, '_data', None)
        n = np.asarray(data).size if data is not None else 0
        fs = float(getattr(c, '_fs', 500) or 500)
        s0 = float(getattr(c, '_start_sec', 0.0) or 0.0)
        out = []
        for t0, t1 in times.get(getattr(c, 'lead_name', ''), []):
            a, b = int(round((t0 - s0) * fs)), int(round((t1 - s0) * fs))
            if b < 0 or a >= n:
                continue
            out.append((max(0, a), min(n - 1, b)))
        c._artifact_wiggle = out
        c.update()


def _true_runs(mask):
    """[(start, end)) index pairs of the True runs of a 1-D bool array."""
    d = np.diff(np.concatenate(([0], np.asarray(mask, dtype=np.int8), [0])))
    return list(zip(np.flatnonzero(d == 1).tolist(), np.flatnonzero(d == -1).tolist()))


class LeadArtifactMarks(QObject):
    """Electrode artifact per lead, for Full Disclosure (2026-12-16): where
    each lead's trace is spoiled by an artifact, in recording seconds.

    Why per lead: in a 12-lead Holter an artifact comes from one electrode
    moving or losing contact, so it shows on the leads built from that
    electrode only (Einthoven / Wilson): LA -> I, III, aVL in full, aVR / aVF
    half, V1-V6 a third; RA -> I, II, aVR; LL -> II, III, aVF; a chest
    electrode -> its own V lead. Seen on the human recordings:
    2026-10-29_16-36-56 16:39:42 is exactly the LA pattern (I +1.00, II 0.00,
    III -1.00, aVR / aVF -0.50, aVL +1.00, V -0.30..-0.35), 16:49:56 the RA
    one; V2 / V3 / V6 alone on 2026-10-30_13-51-44, 2026-12-14_11-13-55 and
    16-36-56; all 8 recorded leads together in only 0-4 % of the artifact
    2 s blocks. So, as a standard 12-lead Holter shows it, the trace is
    coloured on every lead where the artifact is (all 12 when all 12 have
    it), and one "A" per episode goes above lead I whichever leads it is on,
    like the "V" / "S" letters (apply_lead_artifact_marks, paintEvent). The
    mains wiggle colouring (_visible_mains_wiggle, every-lead rule) is
    separate and unchanged.

    Found per fixed tile of the recording (TILE_SEC, judged with CTX_SEC of
    signal around it, so it stays put while scrolling) on the strip's own
    display filtering (display_filter_block, baseline wander removal on),
    with the ectopic beats detector's beats (the doctor's labels applied):
     1. Each N / Q beat is compared with its template: the median of the K
        nearest N beats within NEIGH_SEC whose RR is within RR_MATCH x its
        own (a rate change changes the T wave too: 2026-11-28_15-04-51
        1669-1672 s, slow Q beats after SVT beats, read as artifact against
        the SVT's template).
     2. The beat is lined up with its template first (within LAG_SEC: in an
        artifact the detector's beat time was 36-88 ms off, 16:39:43-
        16:39:49) and used only when the SHAPE_Q quantile of its leads' QRS
        correlation is >= SHAPE_CORR -- about a third of the leads with the
        template's QRS. An artifact spoils the QRS of the leads it is on,
        another kind of beat spoils all of them (INCART I05: "N" beats of
        another shape, 0.69 / 0.73). V / S / P beats, beats of another
        shape and the baseline after them are not judged (but see 2b).
     2b. An N / Q beat that 1-2 leave out -- a Q beat whose template fails
        the shape test, or a beat with < MIN_TEMPLATE N beats within
        NEIGH_SEC (its template then from the K nearest RR-matched N beats
        within NEIGH_WIDE_SEC) -- is judged when an electrode is what
        spoils it (_q_beat_flags). 2026-10-29_16-36-56 16:39:24-16:39:38:
        Q beats with 0-3 N beats within 10 s, II the same beat as the N
        beats up to 30 s away (QRS 0.96-1.00, size 0.9-1.3 x) and the other
        leads spoilt by the LA electrode (I / III / aVL QRS up to 6.6 x):
         a. one of ANCHOR_LEADS is the beat unspoilt (_anchor_lag): one bad
            limb electrode always leaves one of I / II / III clean (LA -> II,
            RA -> III, LL -> I), a chest electrode all three;
         b. another such beat within ANCHOR_NEAR_BEATS beats: an electrode
            stays bad over beats, a chance match is one beat (the simulator
            2026-10-29_12-43-51 165.6 / 168.2 / 173.8 s, wide Q beats of
            another shape with one limb lead matching, each alone);
         c. a lead is marked there only where its difference from the
            template is not repeated (corr >= REPEAT_CORR, size within
            REPEAT_AMP x) by at least half of the N / Q beats within
            ANCHOR_NEAR_BEATS: noise changes from beat to beat, a beat's own
            shape repeats. A lead that lost its beat (QRS < LOST_QRS x the
            template's) repeats "- template" but is the electrode even so.
        The baseline after such a beat is judged as after a matched beat.
        Its marks are only added to step 3's; nothing else changes.
     3. Per lead, the RMS_SEC RMS of (strip - templates) outside the QRS,
        over the median QRS height of the template's leads: >= RES_RATIO
        is artifact.
     4. ADC clipping (raw at the rail outside the QRS; III / aVR / aVL / aVF
        from their I / II) is artifact where >= CLIP_FRAC of RMS_SEC sits
        at the rail and either the lead looks flat on screen (a stuck lead)
        or the rail is held for >= STUCK_SEC somewhere in it and the lead
        does not match its beats (ratio >= CLIP_RATIO, or not judged). Mains
        hum alone touches the rail for <= 12 ms at a time with a clean trace
        on screen (2026-12-14_11-13-55 11:14:09, raw I / II at the rail on
        each hum peak); motion and stuck leads held it 16-450 ms.
     5. Per lead: gaps < CLOSE_SEC closed, an unjudged beat window <=
        BRIDGE_SEC between two marked parts bridged, pieces < MIN_SEC
        dropped; a lone episode < LONE_SEC with nothing else within
        LONE_GAP_SEC dropped (one odd beat: 2026-10-28_17-39-47 17:40:30, a
        T wave 90 ms early on every lead); the same waveform on I / V1 / V5
        (simulator / test signal, pqrst_measure.IDENTICAL_LEADS) is not an
        electrode artifact.
    Checked on 15 recordings (2026-12-16): 0 s on the clean
    2026-10-28_17-39-47 and inside the simulators' AF / AFL / VF / VT;
    16:39:42 LA I / III / aVL 86 %, II 8 %; 16:49:56 RA I 100 %, II / aVR
    82 %, III 0 %; the stuck V2 of 11-13-55 (11:18:37) 72 %, other leads
    0 %; INCART I01's LL artifact on II / III / aVF, I clean. Step 2b
    added marks over 56.0 s of 16-36-56 (16:39:24-16:39:38 on all leads
    but II), 1.6 s of 11-13-55 (11:13:57 I / III / aVL / V5), 0.8 s of
    2026-11-13_12-30-24 (V4), 1.2 s of I01 (II / III / aVF) and 0.5 s of
    I41; none on the other 10, none taken away.

    Tiles are worked out on a thread with its own reader (ECGHFileReader;
    read only), ~0.12-0.17 s a tile (median; up to ~0.36 s where step 2b
    reads the N beats 30 s away, 2026-12-16) -- the shown ones first, then
    one on each side; tile_ready is emitted when a shown one is done. The
    thread works only while the strips are left alone (scrollbar not held,
    no frame for QUIET_SEC; it waits between leads and every few beats):
    run beside a drag it held Python's lock often enough to take a 10 s
    drag step from 26 to 90 ms median (2026-10-29_16-36-56, 2026-12-16).
    Display only."""

    tile_ready = pyqtSignal()

    TILE_SEC = 20.0
    CTX_SEC = 4.0          # signal judged around the tile (templates, closing)
    PAD_SEC = 2.0          # real samples read around that for the filters
    PRE_SEC, POST_SEC = 0.25, 0.45     # beat window around the detector's time
    CORE_PAD_SEC = 0.025   # QRS core: QRS / 2 + this each side (not judged)
    K, MIN_TEMPLATE = 9, 3
    NEIGH_SEC = 10.0
    RR_MATCH = 1.3
    LAG_SEC = 0.1
    SHAPE_Q, SHAPE_CORR = 0.7, 0.9
    NEIGH_WIDE_SEC = 30.0  # step 2b: template from N beats this far when too few within NEIGH_SEC
    ANCHOR_LEADS = ('I', 'II', 'III')
    ANCHOR_CORR, ANCHOR_AMP, ANCHOR_MIN_QRS = 0.93, 1.33, 0.3
    ANCHOR_NEAR_BEATS = 2
    REPEAT_CORR, REPEAT_AMP = 0.8, 1.5
    LOST_QRS = 0.25
    RMS_SEC = 0.3
    RES_RATIO = 0.2
    CLIP_FRAC, CLIP_RATIO = 0.3, 0.1
    FLAT_RATIO = 0.1       # 1 s peak-to-peak < this x QRS height: flat on screen
    STUCK_SEC = 0.016
    CLIP_DILATE_SEC = 0.05
    CLOSE_SEC, BRIDGE_SEC, MIN_SEC = 0.3, 1.0, 0.2
    LONE_SEC, LONE_GAP_SEC = 0.6, 3.0
    QUIET_SEC = 0.3        # the thread waits this long after the last frame
    PAUSE_BEATS = 8        # ... checked again every this many beats

    def __init__(self, path, beats, parent=None):
        super().__init__(parent)
        self._path = path
        rows = sorted((float(b['timestamp']), str(b.get('label') or ''), float(b.get('qrs_ms') or 0.0))
                      for b in (beats or []) if isinstance(b, dict) and b.get('timestamp') is not None)
        self._t = np.array([r[0] for r in rows], dtype=float)
        self._lab = np.array([r[1] for r in rows], dtype='<U4')
        self._qrs = np.array([r[2] for r in rows], dtype=float)
        self._rr = np.diff(self._t, prepend=np.nan)
        self._lock = threading.Lock()
        self._tiles = {}           # tile index -> {lead name: [(t0, t1), ...]}
        self._wanted = []
        self._worker = None
        self._view = (0, -1)       # tiles of the last window asked for
        self._quiet_until = 0.0
        self._held = False

    def spans_between(self, start_sec, end_sec, frame=True, held=False):
        """{lead name: [(t0, t1), ...]} from the tiles touching
        [start_sec, end_sec] that are worked out; the missing ones (and one
        tile on each side) are queued for the thread. `frame`: a new frame
        of the strips (the thread then waits QUIET_SEC; with `held`, the
        scrollbar is held: it waits until a frame without); False for the
        redraw after tile_ready."""
        k0 = int(max(0.0, start_sec) // self.TILE_SEC)
        k1 = int(max(start_sec, end_sec) // self.TILE_SEC)
        out = {}
        with self._lock:
            if frame:
                self._quiet_until = time.monotonic() + self.QUIET_SEC
                self._held = bool(held)
            self._view = (k0, k1)
            for k in range(k0, k1 + 1):
                for name, spans in self._tiles.get(k, {}).items():
                    out.setdefault(name, []).extend(spans)
            self._wanted = [k for k in list(range(k0, k1 + 1)) + [k1 + 1, k0 - 1]
                            if k >= 0 and k not in self._tiles]
            if self._wanted and self._worker is None and self._path:
                self._worker = threading.Thread(target=self._run, name="fd-lead-artifact", daemon=True)
                self._worker.start()
        return out

    def _run(self):
        try:
            from ..file_format import ECGHFileReader
        except ImportError:
            from ecg.holter.file_format import ECGHFileReader
        reader = None
        try:
            reader = ECGHFileReader(self._path)
            while True:
                self._wait_quiet()         # the tile wanted after the scroll, not before it
                with self._lock:
                    while self._wanted and self._wanted[0] in self._tiles:
                        self._wanted.pop(0)
                    if not self._wanted:
                        self._worker = None
                        return
                    k = self._wanted.pop(0)
                try:
                    spans = self._tile_spans(reader, k * self.TILE_SEC, pause=self._wait_quiet)
                except Exception as e:
                    print(f"[Full Disclosure] lead artifact, tile {k}: {e}")
                    spans = {}
                with self._lock:
                    self._tiles[k] = spans
                    shown = self._view[0] <= k <= self._view[1]
                if shown:
                    try:
                        self.tile_ready.emit()
                    except RuntimeError:
                        pass       # the dialog is gone
        except Exception as e:
            print(f"[Full Disclosure] lead artifact marks: {e}")
            with self._lock:
                self._worker = None
        finally:
            try:
                if reader is not None:
                    reader.close()
            except Exception:
                pass

    def _wait_quiet(self):
        """Sleep while the strips are being scrolled (scrollbar held, or a
        frame within the last QUIET_SEC)."""
        while True:
            with self._lock:
                left = 0.05 if self._held else self._quiet_until - time.monotonic()
            if left <= 0:
                return
            time.sleep(min(left, 0.05) + 0.005)

    @classmethod
    def _shape_q(cls, sw, ys):
        """Per shift: the SHAPE_Q quantile over the leads of the QRS
        correlation (sw: leads x shifts x samples, ys: leads x samples), or
        None when no lead has any swing."""
        xm = sw - sw.mean(axis=-1, keepdims=True)
        ym = ys - ys.mean(axis=-1, keepdims=True)
        num = np.einsum('lkt,lt->lk', xm, ym)
        den = np.sqrt((xm ** 2).sum(-1) * (ym ** 2).sum(-1)[:, None])
        with np.errstate(invalid='ignore', divide='ignore'):
            c = np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan)
        ok = ~np.all(np.isnan(c), axis=0)
        if not ok.any():
            return None
        q = np.full(c.shape[1], -2.0)
        q[ok] = np.nanquantile(c[:, ok], cls.SHAPE_Q, axis=0)
        return q

    @classmethod
    def _match_lag(cls, X, p, h, ys, max_lag, pre, post):
        """Shift (samples, within +/- max_lag) that lines the beat at p up
        with its template QRS ys (leads x 2h); None when even the best shift
        leaves the beat another shape (step 2)."""
        n = X.shape[1]
        lo = max(-max_lag, pre - p, h - p)
        hi = min(max_lag, n - post - p, n - h - p)
        if lo > hi:
            return None
        if lo <= 0 <= hi:          # most beats: in place, no search
            q0 = cls._shape_q(X[:, p - h:p + h][:, None, :], ys)
            if q0 is not None and q0[0] >= cls.SHAPE_CORR:
                return 0
        seg = X[:, p - h + lo:p + h + hi]
        q = cls._shape_q(np.lib.stride_tricks.sliding_window_view(seg, 2 * h, axis=1), ys)
        if q is None:
            return None
        j = int(np.argmax(q))
        return lo + j if q[j] >= cls.SHAPE_CORR else None

    @classmethod
    def _max_rms(cls, D, keep, fs):
        """Per lead: the largest RMS_SEC RMS of D (leads x beat window) over
        the samples in `keep` (the window outside the QRS core), as step 3
        measures it; nan when the window has too few of them."""
        win = max(3, int(cls.RMS_SEC * fs))
        k = keep.astype(float)
        m2 = np.stack([np.convolve(d ** 2 * k, np.ones(win), 'valid') for d in D])
        cnt = np.convolve(k, np.ones(win), 'valid')
        good = cnt >= 0.4 * win
        if not good.any():
            return np.full(D.shape[0], np.nan)
        return np.sqrt(np.max(m2[:, good] / cnt[good], axis=1))

    @classmethod
    def _anchor_lag(cls, X, rows, p, h, tpl, max_lag, pre, post, fs):
        """Step 2b a: the shift (samples, within +/- max_lag) at which one
        of the leads `rows` (I / II / III) is the beat at p unspoilt -- QRS
        correlation with the template >= ANCHOR_CORR, QRS size within
        ANCHOR_AMP x the template's and that QRS >= ANCHOR_MIN_QRS x the
        template's median QRS height, and its step 3 RMS over the whole
        window < RES_RATIO x that height; None when no lead is."""
        n = X.shape[1]
        lo = max(-max_lag, pre - p, h - p)
        hi = min(max_lag, n - post - p, n - h - p)
        if lo > hi or not rows:
            return None
        tpl_common = float(np.median(np.ptp(tpl, axis=1)))
        if tpl_common <= 0:
            return None
        Xr, tr = X[rows], tpl[rows]
        ys = tr[:, pre - h:pre + h]
        y_ptp = np.ptp(ys, axis=1)
        sw = np.lib.stride_tricks.sliding_window_view(Xr[:, p - h + lo:p + h + hi], 2 * h, axis=1)
        xm = sw - sw.mean(axis=-1, keepdims=True)
        ym = ys - ys.mean(axis=-1, keepdims=True)
        num = np.einsum('lkt,lt->lk', xm, ym)
        den = np.sqrt((xm ** 2).sum(-1) * (ym ** 2).sum(-1)[:, None])
        with np.errstate(invalid='ignore', divide='ignore'):
            c = np.where(den > 0, num / np.where(den > 0, den, 1.0), -1.0)
            amp = np.ptp(sw, axis=-1) / np.where(y_ptp > 0, y_ptp, np.inf)[:, None]
        ok = ((c >= cls.ANCHOR_CORR) & (amp >= 1.0 / cls.ANCHOR_AMP) & (amp <= cls.ANCHOR_AMP)
              & (y_ptp >= cls.ANCHOR_MIN_QRS * tpl_common)[:, None])
        if not ok.any():
            return None
        keep = np.ones(pre + post, dtype=bool)
        keep[pre - h:pre + h] = False
        ls, ss = np.nonzero(ok)
        for j in np.argsort(-c[ls, ss]):       # best correlation first
            r, lag = int(ls[j]), lo + int(ss[j])
            q = p + lag
            res = cls._max_rms(Xr[r:r + 1, q - pre:q + post] - tr[r:r + 1], keep, fs)[0]
            if np.isfinite(res) and res < cls.RES_RATIO * tpl_common:
                return lag
        return None

    def _q_beat_flags(self, reader, X, names, t_sel, rr, pos, halves, own, fallback,
                      owner, recon, judged, core, common, pre, post, max_lag, pause):
        """Step 2b: the step 3 marks (leads x samples) of the N / Q beats in
        `fallback` -- (beat index, its template) for a Q beat whose template
        failed the shape test, (beat index, None) for a beat with too few N
        beats within NEIGH_SEC. `owner` is the beat whose template `recon`
        holds at each sample (-1: none); `judged` / `core` as in
        _tile_spans. Only adds: the caller ORs these into step 3."""
        L, n = X.shape
        extra = np.zeros((L, n), dtype=bool)
        rows = [names.index(nm) for nm in self.ANCHOR_LEADS if nm in names]
        if not fallback or not rows or common <= 0:
            return extra
        from scipy.ndimage import uniform_filter1d
        fs = float(reader.fs)
        dur = float(reader.duration_sec)
        # Templates from the K nearest RR-matched N beats within
        # NEIGH_WIDE_SEC, read once for the whole tile.
        need = {}
        for k, tpl in fallback:
            if tpl is None and rr[k] > 0:
                far = np.flatnonzero((self._lab == 'N') & (np.abs(self._t - t_sel[k]) <= self.NEIGH_WIDE_SEC)
                                     & (self._rr >= rr[k] / self.RR_MATCH) & (self._rr <= rr[k] * self.RR_MATCH))
                if far.size >= self.MIN_TEMPLATE:
                    need[k] = far[np.argsort(np.abs(self._t[far] - t_sel[k]))[:self.K]]
        wide_tpl = {}
        if need:
            idx = np.unique(np.concatenate(list(need.values())))
            a = max(0.0, float(self._t[idx].min()) - self.PRE_SEC - 0.5)
            b = min(dur, float(self._t[idx].max()) + self.POST_SEC + 0.5)
            wr0, wr1 = max(0.0, a - self.PAD_SEC), min(dur, b + self.PAD_SEC)
            wblk = reader.read_range(wr0, wr1)
            if wblk is not None and wblk.shape[0] >= L:
                Xw = np.empty((L, wblk.shape[1]))
                for i in range(L):
                    pause()
                    Xw[i] = display_filter_block(np.asarray(wblk[i], dtype=float), fs, wr0, baseline_on=True)[0]
                wins = {}
                for j in idx.tolist():
                    q = int(round((self._t[j] - wr0) * fs))
                    if q - pre >= 0 and q + post <= Xw.shape[1]:
                        wins[j] = Xw[:, q - pre:q + post]
                for k, nn in need.items():
                    ws = [wins[j] for j in nn.tolist() if j in wins]
                    if len(ws) >= self.MIN_TEMPLATE:
                        wide_tpl[k] = np.median(np.stack(ws), axis=0)
        # a. a clean I / II / III; b. another such beat close by.
        cand = {}
        for k, tpl in fallback:
            if tpl is None:
                tpl = wide_tpl.get(k)
            if tpl is None:
                continue
            lag = self._anchor_lag(X, rows, int(pos[k]), int(halves[k]), tpl, max_lag, pre, post, fs)
            if lag is not None:
                cand[k] = (int(pos[k]) + lag, tpl)
        nb = self.ANCHOR_NEAR_BEATS
        acc = sorted(k for k in cand if any(j in cand for j in range(k - nb, k + nb + 1) if j != k))
        if not acc:
            return extra
        # c. per lead, a difference from the template that the beats around
        # do not repeat (noise), or a lost beat.
        thr = self.RES_RATIO * common
        judged_x = np.zeros(n, dtype=bool)
        core_x = core.copy()
        allowed = np.zeros((L, n), dtype=bool)
        recon_x = recon.copy()
        owner = owner.copy()
        lead_ok_of = {}
        for k in acc:
            q, tpl = cand[k]
            a, b = q - pre, q + post
            h = int(halves[k])
            keep = np.ones(pre + post, dtype=bool)
            keep[pre - h:pre + h] = False
            Dk = X[:, a:b] - tpl
            rk = self._max_rms(Dk, keep, fs)
            reps = np.zeros(L, dtype=int)
            cnt = 0
            for j in range(max(0, k - nb), min(len(t_sel), k + nb + 1)):
                if j == k or not own[j]:
                    continue
                qj = cand[j][0] if j in cand else int(pos[j])
                if qj - pre < 0 or qj + post > n:
                    continue
                Dj = X[:, qj - pre:qj + post] - tpl
                rj = self._max_rms(Dj, keep, fs)
                xk, xj = Dk[:, keep], Dj[:, keep]
                xk = xk - xk.mean(axis=1, keepdims=True)
                xj = xj - xj.mean(axis=1, keepdims=True)
                den = np.sqrt((xk ** 2).sum(1) * (xj ** 2).sum(1))
                with np.errstate(invalid='ignore', divide='ignore'):
                    cc = np.where(den > 0, (xk * xj).sum(1) / np.where(den > 0, den, 1.0), 0.0)
                    same_size = np.maximum(rk, rj) <= self.REPEAT_AMP * np.minimum(rk, rj)
                reps += (rk >= thr) & (rj >= thr) & (cc >= self.REPEAT_CORR) & same_size
                cnt += 1
            lead_ok = reps < max(1, (cnt + 1) // 2)
            y_ptp = np.ptp(tpl[:, pre - h:pre + h], axis=1)
            x_ptp = np.ptp(X[:, q - h:q + h], axis=1)
            lead_ok |= (y_ptp > 0) & (x_ptp < self.LOST_QRS * y_ptp)
            lead_ok_of[k] = lead_ok
            # As in the beat loop, a later beat's template overwrites an
            # earlier one's where their windows overlap.
            mine = owner[a:b] < k
            recon_x[:, a:b][:, mine] = tpl[:, mine]
            owner[a:b][mine] = k
            judged_x[a:b] = True
            core_x[max(0, q - h):min(n, q + h)] = True
            allowed[lead_ok, a:b] = True
        # The baseline after such a beat, up to the next beat window, is
        # judged against 0 as after a matched beat.
        qq = np.array([cand[k][0] if k in lead_ok_of else int(pos[k]) for k in range(len(t_sel))], dtype=int)
        covered = np.zeros(n, dtype=bool)
        for p in qq:
            covered[max(0, p - pre):min(n, p + post)] = True
        for a, b in _true_runs(~covered):
            prev = np.flatnonzero(qq < a)
            if prev.size and int(prev[-1]) in lead_ok_of:
                judged_x[a:b] = True
                allowed[lead_ok_of[int(prev[-1])], a:b] = True
        judged_x &= ~core_x
        m = ((judged & ~core_x) | judged_x).astype(float)
        win = max(3, int(self.RMS_SEC * fs))
        num = uniform_filter1d((X - recon_x) ** 2 * m[None, :], win, axis=1, mode='constant')
        den = uniform_filter1d(m, win, mode='constant')
        rms = np.sqrt(np.maximum(num, 0.0) / np.maximum(den, 1e-9)[None, :])
        return ((den >= 0.4) & judged_x)[None, :] & allowed & (rms >= thr)

    def _tile_spans(self, reader, tile0, pause=None):
        """{lead name: [(t0, t1), ...]} of the artifact in the tile
        [tile0, tile0 + TILE_SEC) (steps 1-5 of the class note). `pause`
        is called between leads and every PAUSE_BEATS beats."""
        pause = pause or (lambda: None)
        from scipy.ndimage import binary_closing, maximum_filter1d, minimum_filter1d, uniform_filter1d
        try:
            from ..analysis_pipeline import ADC_CLIP_HIGH, ADC_CLIP_LOW, DERIVED_LEAD_SOURCES
            from ..pqrst_measure import IDENTICAL_LEADS, IDENTICAL_LEADS_CORR
        except ImportError:
            from ecg.holter.analysis_pipeline import ADC_CLIP_HIGH, ADC_CLIP_LOW, DERIVED_LEAD_SOURCES
            from ecg.holter.pqrst_measure import IDENTICAL_LEADS, IDENTICAL_LEADS_CORR
        fs = float(reader.fs)
        names = [str(nm) for nm in (getattr(reader, 'lead_names', None) or [])]
        dur = float(reader.duration_sec)
        w0, w1 = float(tile0), min(dur, float(tile0) + self.TILE_SEC)
        if w1 - w0 < 1.0:
            return {}
        c0, c1 = max(0.0, w0 - self.CTX_SEC), min(dur, w1 + self.CTX_SEC)
        r0, r1 = max(0.0, c0 - self.PAD_SEC), min(dur, c1 + self.PAD_SEC)
        blk = reader.read_range(r0, r1)
        if blk is None:
            return {}
        off = int(round((c0 - r0) * fs))
        L = min(len(names), blk.shape[0])
        n = min(int(round((c1 - c0) * fs)), blk.shape[1] - off)
        if L == 0 or n < int(fs):
            return {}
        names = names[:L]
        raw = np.asarray(blk[:L, off:off + n], dtype=float)
        X = np.empty((L, n))
        for i in range(L):
            pause()
            X[i] = display_filter_block(np.asarray(blk[i], dtype=float), fs, r0, baseline_on=True)[0][off:off + n]

        # Steps 1-3: each lead against its beats' templates.
        pre, post = int(self.PRE_SEC * fs), int(self.POST_SEC * fs)
        i0, i1 = np.searchsorted(self._t, [c0, c1])
        t_sel, lab, rr = self._t[i0:i1], self._lab[i0:i1], self._rr[i0:i1]
        qrs = self._qrs[i0:i1]
        pos = np.round((t_sel - c0) * fs).astype(int)
        halves = np.minimum(np.round((np.where(qrs > 0, qrs, 100.0) / 2000.0 + self.CORE_PAD_SEC) * fs).astype(int), pre)
        inside = (pos - pre >= 0) & (pos + post <= n)
        own = np.isin(lab, ('N', 'Q')) & inside
        src = np.flatnonzero(own)
        judged = np.zeros(n, dtype=bool)
        res_flag = np.zeros((L, n), dtype=bool)
        ratio = np.full((L, n), np.nan)
        common = 0.0
        fallback = []                      # step 2b: (beat, its template or None)
        if src.size >= self.MIN_TEMPLATE:
            judged[:] = True
            Wn = np.stack([X[:, pos[k] - pre:pos[k] + post] for k in src])
            t_src, rr_src, is_n = t_sel[src], rr[src], lab[src] == 'N'
            recon = np.zeros((L, n))
            owner = np.full(n, -1)         # the beat whose template recon holds
            matched = np.zeros(len(t_sel), dtype=bool)
            max_lag = int(self.LAG_SEC * fs)
            with np.errstate(invalid='ignore'):
                for k in range(len(t_sel)):
                    if k % self.PAUSE_BEATS == 0:
                        pause()
                    if own[k]:
                        near = np.flatnonzero(is_n & (np.abs(t_src - t_sel[k]) <= self.NEIGH_SEC)
                                              & (rr_src >= rr[k] / self.RR_MATCH) & (rr_src <= rr[k] * self.RR_MATCH))
                        if near.size >= self.MIN_TEMPLATE:
                            nn = near[np.argsort(np.abs(t_src[near] - t_sel[k]))[:self.K]]
                            tpl = np.median(Wn[nn], axis=0)
                            h = int(halves[k])
                            lag = self._match_lag(X, int(pos[k]), h, tpl[:, pre - h:pre + h], max_lag, pre, post)
                            if lag is not None:
                                pos[k] += lag
                                recon[:, pos[k] - pre:pos[k] + post] = tpl
                                owner[pos[k] - pre:pos[k] + post] = k
                                matched[k] = True
                                continue
                            if lab[k] == 'Q':
                                fallback.append((k, tpl))
                        else:
                            fallback.append((k, None))
                    # V / S / P beat, or another shape: its window is not judged
                    # (a step 2b beat's marks come on top, below)
                    judged[max(0, pos[k] - pre):min(n, pos[k] + post)] = False
            # The baseline between beat windows is judged against 0 only
            # after a beat that matched its template (a PVC's T wave can run
            # past its window); before the first beat it is not judged.
            covered = np.zeros(n, dtype=bool)
            for p in pos:
                covered[max(0, p - pre):min(n, p + post)] = True
            for a, b in _true_runs(~covered):
                prev = np.flatnonzero(pos < a)
                if prev.size == 0 or not matched[prev[-1]]:
                    judged[a:b] = False
        core = np.zeros(n, dtype=bool)     # QRS cores: not judged; clipping there is a tall QRS
        for p, h in zip(pos, halves):
            core[max(0, p - h):min(n, p + h)] = True
        judged &= ~core
        win = max(3, int(self.RMS_SEC * fs))
        if src.size >= self.MIN_TEMPLATE:
            own_ptp = np.ptp(np.median(Wn[is_n] if is_n.sum() >= self.MIN_TEMPLATE else Wn, axis=0), axis=1)
            common = float(np.median(own_ptp[own_ptp > 0])) if np.any(own_ptp > 0) else 0.0
            if common > 0:
                m = judged.astype(float)
                num = uniform_filter1d((X - recon) ** 2 * m[None, :], win, axis=1, mode='constant')
                den = uniform_filter1d(m, win, mode='constant')
                rms = np.sqrt(np.maximum(num, 0.0) / np.maximum(den, 1e-9)[None, :])
                ok = (den >= 0.4) & judged
                ratio[:, ok] = rms[:, ok] / common
                res_flag = ok[None, :] & (rms >= self.RES_RATIO * common)
                # Step 2b: marks of the N / Q beats left out above, added
                # (judged, ratio and the rest stay as steps 1-3 left them).
                res_flag |= self._q_beat_flags(reader, X, names, t_sel, rr, pos, halves, own, fallback,
                                               owner, recon, judged, core, common, pre, post, max_lag, pause)

        # Step 4: ADC clipping.
        rail = (raw <= ADC_CLIP_LOW) | (raw >= ADC_CLIP_HIGH)
        stuck = np.zeros_like(rail)
        long_n = max(2, int(round(self.STUCK_SEC * fs)))
        for i in range(L):
            for a, b in _true_runs(rail[i]):
                if b - a >= long_n:
                    stuck[i, a:b] = True
        clip = rail & ~core[None, :]
        stuck &= ~core[None, :]
        for i, nm in enumerate(names):
            srcs = DERIVED_LEAD_SOURCES.get(nm)
            if srcs and all(s in names for s in srcs):
                clip[i] = np.logical_or.reduce([clip[names.index(s)] for s in srcs])
                stuck[i] = np.logical_or.reduce([stuck[names.index(s)] for s in srcs])
        frac = uniform_filter1d(clip.astype(float), win, axis=1, mode='constant')
        has_stuck = uniform_filter1d(stuck.astype(float), win, axis=1, mode='constant') > 0.5 / win
        s1 = max(1, int(fs))
        ptp1 = maximum_filter1d(X, s1, axis=1) - minimum_filter1d(X, s1, axis=1)
        flat_ref = common if common > 0 else float(np.median(ptp1))
        shown_flat = ptp1 < self.FLAT_RATIO * flat_ref
        with np.errstate(invalid='ignore'):
            clip = (frac >= self.CLIP_FRAC) & (shown_flat | (has_stuck & ~(ratio < self.CLIP_RATIO)))
        clip = maximum_filter1d(clip.astype(np.uint8), max(1, int(self.CLIP_DILATE_SEC * fs)) | 1, axis=1).astype(bool)
        flag = res_flag | clip

        # Step 5: tidy each lead, then the whole episode.
        close = np.ones(max(1, int(self.CLOSE_SEC * fs)), dtype=bool)
        bridge = int(self.BRIDGE_SEC * fs)
        unjudged = _true_runs(~judged)
        for i in range(L):
            f = binary_closing(flag[i], structure=close) | flag[i]
            for a, b in unjudged:
                if b - a <= bridge and a > 0 and b < n and f[a - 1] and f[b]:
                    f[a:b] = True
            flag[i] = f
        idl = [names.index(nm) for nm in IDENTICAL_LEADS if nm in names]
        if len(idl) == len(IDENTICAL_LEADS):
            for a, b in _true_runs(flag.any(axis=0)):
                seg = X[idl, a:b]
                if b - a > 5 and np.all(np.std(seg, axis=1) > 0):
                    cc = np.corrcoef(seg)
                    if np.all(cc[np.triu_indices(len(idl), 1)] >= IDENTICAL_LEADS_CORR):
                        flag[:, a:b] = False
        min_n = int(self.MIN_SEC * fs)
        for i in range(L):
            for a, b in _true_runs(flag[i]):
                if b - a < min_n:
                    flag[i, a:b] = False
        episodes = _true_runs(flag.any(axis=0))
        lone, gap = int(self.LONE_SEC * fs), int(self.LONE_GAP_SEC * fs)
        for j, (a, b) in enumerate(episodes):
            if b - a < lone and not any(eb > a - gap and ea < b + gap
                                        for jj, (ea, eb) in enumerate(episodes) if jj != j):
                flag[:, a:b] = False

        ta, tb = int(round((w0 - c0) * fs)), int(round((w1 - c0) * fs))
        out = {}
        for i in range(L):
            for a, b in _true_runs(flag[i, ta:tb]):
                out.setdefault(names[i], []).append((w0 + a / fs, w0 + b / fs))
        return out


# Pieces of the lead artifact closer than this share one "A" on lead I (the
# mains wiggle's letters use the same gap).
LEAD_ARTIFACT_LETTER_GAP_SEC = 0.5


def apply_lead_artifact_marks(canvases, marks, skip_spans=(), frame=True, held=False):
    """Give every Full Disclosure strip its lead's electrode artifact
    (LeadArtifactMarks; c._lead_artifact_sec, coloured on that lead) and
    every strip the episodes over all leads (c._lead_artifact_episodes_sec,
    drawn as one "A" each on lead I), in recording seconds; repaint the
    strips whose marks changed. Nothing inside `skip_spans` (Ventricular
    Fibrillation: no beats to judge against). `marks` None: no marks (the
    ectopic beats detector has not run yet). Call after set_data() on all
    canvases (frame True; held True while the scrollbar is held), and on
    marks.tile_ready (frame False: not a new frame, see
    LeadArtifactMarks.spans_between)."""
    shown = [(float(getattr(c, '_start_sec', 0.0) or 0.0),
              float(getattr(c, '_start_sec', 0.0) or 0.0)
              + np.asarray(c._data).size / float(getattr(c, '_fs', 500) or 500))
             for c in canvases if getattr(c, '_data', None) is not None and np.asarray(c._data).size]
    by_lead = {}
    if marks is not None and shown:
        by_lead = marks.spans_between(min(a for a, _ in shown), max(b for _, b in shown), frame=frame, held=held)
    cuts = sorted((float(a), float(b)) for a, b in (skip_spans or []) if float(b) > float(a))
    if cuts:
        for name, spans in by_lead.items():
            kept = []
            for t0, t1 in spans:
                pieces = [(t0, t1)]
                for a, b in cuts:
                    pieces = [q for p0, p1 in pieces
                              for q in ((p0, min(p1, a)), (max(p0, b), p1)) if q[1] > q[0]]
                kept.extend(pieces)
            by_lead[name] = kept
    episodes = []
    for t0, t1 in sorted(s for spans in by_lead.values() for s in spans):
        if episodes and t0 - episodes[-1][1] < LEAD_ARTIFACT_LETTER_GAP_SEC:
            episodes[-1][1] = max(episodes[-1][1], t1)
        else:
            episodes.append([t0, t1])
    for c in canvases:
        data = getattr(c, '_data', None)
        n = np.asarray(data).size if data is not None else 0
        s0 = float(getattr(c, '_start_sec', 0.0) or 0.0)
        s1 = s0 + n / float(getattr(c, '_fs', 500) or 500)
        mine = sorted((t0, t1) for t0, t1 in by_lead.get(getattr(c, 'lead_name', ''), []) if t1 > s0 and t0 < s1)
        eps = [tuple(e) for e in episodes if e[1] > s0 and e[0] < s1]
        if mine != getattr(c, '_lead_artifact_sec', None) or eps != getattr(c, '_lead_artifact_episodes_sec', None):
            c._lead_artifact_sec = mine
            c._lead_artifact_episodes_sec = eps
            c.update()


# 6. HOLTER RR / HR TREND CANVAS
class HolterRRTrendCanvas(QWidget):
    clicked = pyqtSignal(int)

    def __init__(self, parent=None, title: str = ""):
        super().__init__(parent)
        self._title = str(title or "Trend")
        self._points = []
        self._values = []
        self._current_index = -1
        self._start_epoch = None
        self.setMinimumHeight(120)
        self.setMouseTracking(True)
        self.setStyleSheet(f"background:{COL_BLACK};border:none;")

    def set_data(self, values):
        self.set_points([(idx, float(val)) for idx, val in enumerate(values or [])])

    def set_points(self, points, start_epoch=None):
        parsed = []
        for idx, item in enumerate(points or []):
            x = idx
            y = 0.0
            if isinstance(item, dict):
                x = item.get("x", item.get("t", idx))
                y = item.get("y", item.get("rr", item.get("hr", item.get("value", 0.0))))
            else:
                try:
                    if len(item) >= 2:
                        x, y = item[0], item[1]
                    elif len(item) == 1:
                        x, y = idx, item[0]
                except Exception:
                    x, y = idx, item
            try:
                parsed.append((float(x), float(y)))
            except Exception:
                continue
        self._points = parsed
        self._values = [p[1] for p in parsed]
        self._start_epoch = start_epoch
        self.update()

    def set_current_index(self, index: int):
        try:
            self._current_index = int(index)
        except Exception:
            self._current_index = -1
        self.update()
    def set_mode(self, mode):
        self._mode = str(mode or "").upper()
        self.update()

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton and self._points:
            idx = self._nearest_index(event.pos().x())
            if idx is not None:
                self.clicked.emit(idx)
        super().mousePressEvent(event)

    def _nearest_index(self, x_pos: int):
        if not self._points:
            return None
        # the same plot area and time axis as paintEvent
        rect = self.rect().adjusted(46, 22, -14, -20)
        if rect.width() <= 0:
            return 0
        xs = [p[0] for p in self._points]
        lo = 0.0
        hi = max(60.0, max(xs))
        span = max(hi - lo, 1e-9)
        best = None
        best_dist = None
        for idx, (x_val, _) in enumerate(self._points):
            xp = rect.left() + int(((x_val - lo) / span) * rect.width())
            dist = abs(xp - x_pos)
            if best_dist is None or dist < best_dist:
                best_dist = dist
                best = idx
        return best

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(COL_BLACK))
        painter.setRenderHint(QPainter.Antialiasing, True)

        # Seconds on X, milliseconds (RR) or BPM (HR) on Y. The plot area
        # stays inside the widget (was adjusted(..., +30): its bottom 30 px
        # and the time labels were drawn below the widget, out of sight).
        rect = self.rect().adjusted(46, 22, -14, -20)
        painter.setPen(QPen(QColor("#243242"), 1))
        painter.drawRect(rect)

        # Title Label styling matching workstation theme
        painter.setPen(QPen(QColor("#FFFFFF"), 1))
        painter.setFont(QFont("Segoe UI", 9, QFont.Bold))
        title = self._title
        mode = str(getattr(self, "_mode", "") or "").upper()
        if mode == "RR" and "Heart Rate" in title:
            title = title.replace("Heart Rate", "RR Interval")
        elif mode == "HR" and "RR Interval" in title:
            title = title.replace("RR Interval", "Heart Rate")
        painter.drawText(12, 13, title)

        if not self._points:
            painter.setPen(QPen(QColor(UI_MUTED)))
            painter.drawText(rect.center(), "No trend data")
            painter.end()
            return

        # X: the recording's own span -- was a fixed 0-12 h, so a 15 min
        # recording sat squeezed in the left 2% of the chart. Y stays fixed
        # (0-3000 ms / 0-300 bpm) so recordings remain comparable.
        x_lo = 0.0
        x_hi = max(60.0, max(p[0] for p in self._points))
        y_lo = 0.0
        y_hi = 300.0 if mode == "HR" else 3000.0

        def map_xy(x_val, y_val):
            px = rect.left() + ((x_val - x_lo) / (x_hi - x_lo)) * rect.width()
            py = rect.bottom() - ((y_val - y_lo) / (y_hi - y_lo)) * rect.height()
            return int(px), int(py)

        # Draw fixed-axis tick marks so the chart's scale is visible even when
        # the recording contains only a short or low-variation segment.
        painter.setFont(QFont("Segoe UI", 8))
        painter.setPen(QPen(QColor("#B0BEC5"), 1))
        y_ticks = np.arange(y_lo, y_hi + 75.0, 75.0) if mode == "HR" else (0.0, 1000.0, 2000.0, 3000.0)
        for value in y_ticks:
            _, py = map_xy(x_lo, value)
            painter.setPen(QPen(QColor(255, 255, 255, 18), 1))          # faint grid line
            painter.drawLine(rect.left(), py, rect.right(), py)
            painter.setPen(QPen(QColor("#B0BEC5"), 1))
            painter.drawLine(rect.left() - 4, py, rect.left(), py)
            painter.drawText(4, py + 4, f"{int(value)}")

        # time ticks: a round step giving 4-8 ticks over the span, labelled
        # as elapsed time (m:ss under 1 h, h:mm above)
        span = x_hi - x_lo
        step = next((st for st in (10, 30, 60, 120, 300, 600, 900, 1800, 3600, 7200, 10800, 21600, 43200)
                     if span / st <= 8), 86400)
        t_tick = 0.0
        while t_tick <= x_hi + 1e-6:
            px, _ = map_xy(t_tick, y_lo)
            painter.setPen(QPen(QColor(255, 255, 255, 18), 1))
            painter.drawLine(px, rect.top(), px, rect.bottom())
            painter.setPen(QPen(QColor("#B0BEC5"), 1))
            painter.drawLine(px, rect.bottom(), px, rect.bottom() + 4)
            if span < 3600:
                label = f"{int(t_tick // 60)}:{int(t_tick % 60):02d}"
            else:
                label = f"{int(t_tick // 3600)}h{int(t_tick % 3600 // 60):02d}"
            painter.drawText(px - 14, rect.bottom() + 16, label)
            t_tick += step

        painter.setPen(QPen(QColor(COL_GREEN_MID), 2))
        for i in range(1, len(self._points)):
            x1, y1 = map_xy(*self._points[i - 1])
            x2, y2 = map_xy(*self._points[i])
            painter.drawLine(x1, y1, x2, y2)

        for idx, (x_val, y_val) in enumerate(self._points):
            px, py = map_xy(x_val, y_val)
            if idx == self._current_index:
                painter.setBrush(QBrush(QColor(COL_RED)))
                painter.setPen(QPen(QColor(COL_RED), 2))
                painter.drawEllipse(px - 4, py - 4, 8, 8)
            else:
                painter.setBrush(QBrush(QColor(COL_GREEN)))
                painter.setPen(QPen(QColor(COL_GREEN), 1))
                painter.drawEllipse(px - 2, py - 2, 4, 4)

        painter.setPen(QPen(QColor("#B0BEC5")))
        painter.drawText(rect.right() - 30, rect.top() - 6, "Time")


HRTrendCanvas = HolterRRTrendCanvas

class ClickableSummaryTile(QFrame):
    clicked = pyqtSignal(str)

    def __init__(self, tile_key: str, parent=None):
        super().__init__(parent)
        self._tile_key = str(tile_key or "")
        self.setCursor(Qt.PointingHandCursor)

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.clicked.emit(self._tile_key)
        super().mousePressEvent(event)

class TendencyCanvas(HolterRRTrendCanvas):
    def __init__(self, parent=None, height: int = 70):
        super().__init__(parent, title="Tendency")
        self.setFixedHeight(height)
        self._threshold = None
        self._tendency_mode = "ST"

    def set_threshold(self, value):
        self._threshold = value
        self.update()

    def set_tendency_mode(self, mode):
        self._tendency_mode = str(mode or "ST").upper()
        self._title = "ST" if self._tendency_mode == "ST" else "T"
        self.update()

    def get_clicked_index(self):
        return getattr(self, "_current_index", -1)

# 6a. LORENZ CANVAS
class LorenzCanvas(QWidget):
    """Full-featured RR scatter / Poincar  plot with lasso selection, zoom,
    time-sharing view, DeltaRR mode, and right-click context menu."""

    beats_selected      = pyqtSignal(list)   # list of selected data indices
    beats_reclassified  = pyqtSignal(list, str)  # (indices, new_class)
    beats_deleted       = pyqtSignal(list)   # indices to remove

    # ------------------------------------------------------------------ init
    def __init__(self, parent=None):
        super().__init__(parent)
        # data
        self._x = []
        self._y = []
        self._beat_classes = []
        self._all_rr_points = []   # (t, rr, beat_class) for timesharing
        self._x_range = None
        self._y_range = None

        # display state
        self._view_mode    = "lorenz"     # "lorenz" | "delta_rr"
        self._display_mode = "complete"   # "complete" | "timesharing"
        self._zoom_level   = 1.0
        self._pixel_size   = 3            # dot radius in px
        self._rr_range     = (200, 2000)  # (min_ms, max_ms)

        # selection state
        self._selected_indices = set()
        self._is_dragging      = False
        self._drag_start       = None
        self._drag_current     = None

        self.setMinimumSize(200, 180)
        self.setStyleSheet(f"background:{COL_BLACK};border:none;")
        self.setMouseTracking(True)
        self.setContextMenuPolicy(Qt.DefaultContextMenu)

    # ---------------------------------------------------------------- data
    def set_data(self, x, y, x_range=None, y_range=None, beat_classes=None, rr_points=None,
                 empty_text=None):
        """`empty_text`: what an empty plot says (e.g. "No ventricular
        beats" for a filter with no beat of its class); "No RR data" when
        not given."""
        self._empty_text = empty_text or "No RR data"
        self._x = list(x)
        self._y = list(y)
        self._beat_classes = list(beat_classes) if beat_classes is not None else []
        self._x_range = x_range
        self._y_range = y_range
        if rr_points is not None:
            self._all_rr_points = list(rr_points)
        self._selected_indices.clear()
        self.update()

    # ------------------------------------------------------- mouse events
    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self._is_dragging  = True
            self._drag_start   = event.pos()
            self._drag_current = event.pos()
            self._selected_indices.clear()
            self.update()

    def mouseMoveEvent(self, event):
        if self._is_dragging:
            self._drag_current = event.pos()
            self.update()

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.LeftButton and self._is_dragging:
            self._is_dragging = False
            self._finalize_lasso_selection()
            self.update()

    def mouseDoubleClickEvent(self, event):
        if event.button() == Qt.LeftButton:
            self._selected_indices = set(range(len(self._x)))
            self.beats_selected.emit(list(self._selected_indices))
            self.update()

    def wheelEvent(self, event):
        delta = event.angleDelta().y()
        if delta > 0:
            self._zoom_level = max(0.2, self._zoom_level * 0.85)
        else:
            self._zoom_level = min(5.0, self._zoom_level * 1.15)
        self.update()

    def contextMenuEvent(self, event):
        menu = QMenu(self)
        menu.setStyleSheet(f"""
            QMenu {{ background: {COL_DARK}; color: white; border: 1px solid {COL_GREEN_DRK}; }}
            QMenu::item:selected {{ background: {COL_GREEN_DRK}; }}
            QMenu::separator {{ height: 1px; background: {COL_GREEN_DRK}; }}
        """)

        #    View submenu   
        view_menu = menu.addMenu("   View")
        act_lorenz   = view_menu.addAction("RR Interval Scatter (Lorenz)")
        act_delta_rr = view_menu.addAction("DeltaRR Difference Scatter")
        act_lorenz.setCheckable(True);   act_lorenz.setChecked(self._view_mode == "lorenz")
        act_delta_rr.setCheckable(True); act_delta_rr.setChecked(self._view_mode == "delta_rr")
        act_lorenz.triggered.connect(lambda: self._set_view("lorenz"))
        act_delta_rr.triggered.connect(lambda: self._set_view("delta_rr"))

        #    Display submenu   
        disp_menu = menu.addMenu("   Display")
        act_complete = disp_menu.addAction("Complete Scatter")
        act_timeshare = disp_menu.addAction("Time-sharing Scatter (16 panels)")
        act_complete.setCheckable(True);   act_complete.setChecked(self._display_mode == "complete")
        act_timeshare.setCheckable(True);  act_timeshare.setChecked(self._display_mode == "timesharing")
        act_complete.triggered.connect(lambda: self._set_display("complete"))
        act_timeshare.triggered.connect(lambda: self._set_display("timesharing"))

        menu.addSeparator()

        #    Zoom   
        zoom_menu = menu.addMenu("   Zoom")
        zoom_menu.addAction("Zoom In  (+)").triggered.connect(lambda: self._do_zoom(True))
        zoom_menu.addAction("Zoom Out (-)").triggered.connect(lambda: self._do_zoom(False))
        zoom_menu.addAction("Reset Zoom").triggered.connect(lambda: self._reset_zoom())

        #    Pixel size   
        pix_menu = menu.addMenu("   Pixel Size")
        pix_menu.addAction("Small  (2 px)").triggered.connect(lambda: self._set_pixel(2))
        pix_menu.addAction("Medium (3 px)").triggered.connect(lambda: self._set_pixel(3))
        pix_menu.addAction("Large  (5 px)").triggered.connect(lambda: self._set_pixel(5))

        #    RR Display Range   
        rng_menu = menu.addMenu("   RR Display Range")
        rng_menu.addAction("Auto (200--2000 ms)").triggered.connect(lambda: self._set_rr_range(200, 2000))
        rng_menu.addAction("Normal (400--1200 ms)").triggered.connect(lambda: self._set_rr_range(400, 1200))
        rng_menu.addAction("Wide (100--3000 ms)").triggered.connect(lambda: self._set_rr_range(100, 3000))
        rng_menu.addAction("Custom...").triggered.connect(self._custom_rr_range_dialog)

        menu.addSeparator()

        #    Beat Attribute   
        has_sel = len(self._selected_indices) > 0
        attr_menu = menu.addMenu("   Beat Attribute")
        attr_menu.setEnabled(has_sel)
        for cls_label, cls_code in [("Normal (N)", "N"), ("Supraventricular (S)", "S"),
                                    ("Ventricular (V)", "V"), ("Paced (P)", "P"),
                                    ("AF / AFl", "AF"), ("Other", "Other"), ("Artifact (X)", "X"),
                                    ("Unidentified (U)", "U")]:
            a = attr_menu.addAction(cls_label)
            a.triggered.connect(lambda checked=False, c=cls_code: self._reclassify(c))

        #    Delete   
        del_act = menu.addAction("   Delete Selected")
        del_act.setEnabled(has_sel)
        del_act.triggered.connect(self._delete_selected)

        menu.exec_(event.globalPos())

    # -------------------------------------------------------- private actions
    def _set_view(self, mode):
        self._view_mode = mode
        self._selected_indices.clear()
        self.update()

    def _set_display(self, mode):
        self._display_mode = mode
        self._selected_indices.clear()
        self.update()

    def _do_zoom(self, zoom_in):
        if zoom_in:
            self._zoom_level = max(0.2, self._zoom_level * 0.85)
        else:
            self._zoom_level = min(5.0, self._zoom_level * 1.15)
        self.update()

    def _reset_zoom(self):
        self._zoom_level = 1.0
        self.update()

    def _set_pixel(self, size):
        self._pixel_size = size
        self.update()

    def _set_rr_range(self, lo, hi):
        self._rr_range = (lo, hi)
        self._zoom_level = 1.0
        self.update()

    def _custom_rr_range_dialog(self):
        from PyQt5.QtWidgets import QDialog, QFormLayout, QSpinBox, QDialogButtonBox
        dlg = QDialog(self)
        dlg.setWindowTitle("Custom RR Display Range")
        dlg.setStyleSheet(f"background:{COL_DARK}; color:white;")
        form = QFormLayout(dlg)
        lo_spin = QSpinBox(); lo_spin.setRange(50, 3000); lo_spin.setValue(self._rr_range[0])
        hi_spin = QSpinBox(); hi_spin.setRange(100, 5000); hi_spin.setValue(self._rr_range[1])
        form.addRow("Min (ms):", lo_spin)
        form.addRow("Max (ms):", hi_spin)
        btns = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        btns.accepted.connect(dlg.accept); btns.rejected.connect(dlg.reject)
        form.addRow(btns)
        if dlg.exec_() == QDialog.Accepted:
            self._set_rr_range(lo_spin.value(), hi_spin.value())

    def _reclassify(self, new_class):
        indices = list(self._selected_indices)
        for idx in indices:
            if idx < len(self._beat_classes):
                self._beat_classes[idx] = new_class
        self.beats_reclassified.emit(indices, new_class)
        self.update()

    def _delete_selected(self):
        indices = sorted(self._selected_indices, reverse=True)
        for idx in indices:
            if idx < len(self._x):
                self._x.pop(idx)
                self._y.pop(idx)
            if idx < len(self._beat_classes):
                self._beat_classes.pop(idx)
        self.beats_deleted.emit(list(self._selected_indices))
        self._selected_indices.clear()
        self.update()

    def _finalize_lasso_selection(self):
        if self._drag_start is None or self._drag_current is None:
            return
        # Lasso = ellipse defined by drag rect
        x0, y0 = self._drag_start.x(), self._drag_start.y()
        x1, y1 = self._drag_current.x(), self._drag_current.y()
        cx = (x0 + x1) / 2.0
        cy = (y0 + y1) / 2.0
        rx = max(5, abs(x1 - x0) / 2.0)
        ry = max(5, abs(y1 - y0) / 2.0)
        new_sel = set()
        plot_coords = self._compute_plot_coords()
        for idx, (px, py) in enumerate(plot_coords):
            # Inside ellipse?
            if ((px - cx) / rx) ** 2 + ((py - cy) / ry) ** 2 <= 1.0:
                new_sel.add(idx)
        self._selected_indices = new_sel
        self.beats_selected.emit(list(new_sel))

    def _compute_plot_coords(self):
        """Return list of (px, py) pixel positions for current data points."""
        w, h = self.width(), self.height()
        left, top, right, bottom = 40, 16, 16, 28
        plot_w = max(1, w - left - right)
        plot_h = max(1, h - top - bottom)
        x_min, x_max, y_min, y_max = self._get_axis_range()
        rng_x = max(x_max - x_min, 1.0)
        rng_y = max(y_max - y_min, 1.0)
        xs, ys = self._get_plot_xy()
        coords = []
        for xv, yv in zip(xs, ys):
            px = int(left + (xv - x_min) / rng_x * plot_w)
            py = int(top + plot_h - (yv - y_min) / rng_y * plot_h)
            coords.append((px, py))
        return coords

    def _get_plot_xy(self):
        """Return (xs, ys) depending on view mode and rr_range filter."""
        rr_lo, rr_hi = self._rr_range
        if self._view_mode == "delta_rr":
            xs, ys, classes = [], [], []
            raw = self._x  # rr_n values
            for i in range(len(raw) - 1):
                rr_n   = raw[i]
                rr_np1 = raw[i+1]
                dv = rr_n - rr_np1
                xs.append(rr_n)
                ys.append(dv)
            return xs, ys
        else:
            filtered_x = [v for v in self._x if rr_lo <= v <= rr_hi]
            filtered_y = [v for v in self._y if rr_lo <= v <= rr_hi]
            n = min(len(filtered_x), len(filtered_y))
            return filtered_x[:n], filtered_y[:n]

    def _get_axis_range(self):
        """Return (x_min, x_max, y_min, y_max) with zoom applied."""
        rr_lo, rr_hi = self._rr_range
        if self._view_mode == "delta_rr":
            xs, ys = self._get_plot_xy()
            if not xs:
                return 200, 1500, -500, 500
            all_x = xs; all_y = ys
            x_center = float(np.median(all_x)) if all_x else 800
            y_center = float(np.median(all_y)) if all_y else 0
            x_half = max(500, float(np.percentile(np.abs(all_x), 95))) * self._zoom_level
            y_half = max(200, float(np.percentile(np.abs(all_y), 95))) * self._zoom_level
            return x_center - x_half, x_center + x_half, y_center - y_half, y_center + y_half

        # Standard Lorenz
        if self._x_range is not None:
            base_lo, base_hi = self._x_range
        else:
            all_vals = [v for v in self._x + self._y if rr_lo <= v <= rr_hi]
            if not all_vals:
                return rr_lo, rr_hi, rr_lo, rr_hi
            lo = float(np.percentile(all_vals, 5))
            hi = float(np.percentile(all_vals, 95))
            if hi - lo < 250:
                c = float(np.median(all_vals))
                lo, hi = c - 500.0, c + 500.0
            base_lo = max(0.0, lo - 50.0)
            base_hi = hi + 50.0

        center = (base_lo + base_hi) / 2.0
        half   = (base_hi - base_lo) / 2.0 * self._zoom_level
        lo = max(0.0, center - half)
        hi = center + half
        return lo, hi, lo, hi

    # ------------------------------------------------------------ paint
    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        painter.fillRect(self.rect(), QColor(COL_BLACK))

        if not self._x or not self._y:
            painter.setPen(QPen(QColor(COL_GREEN_DRK)))
            painter.drawText(self.rect(), Qt.AlignCenter, getattr(self, "_empty_text", "No RR data"))
            painter.end()
            return

        if self._display_mode == "timesharing":
            self._paint_timesharing(painter)
        else:
            self._paint_complete(painter)

        # Draw lasso drag rubber-band
        if self._is_dragging and self._drag_start and self._drag_current:
            x0, y0 = self._drag_start.x(), self._drag_start.y()
            x1, y1 = self._drag_current.x(), self._drag_current.y()
            pen = QPen(QColor(0, 220, 255, 200), 1, Qt.DashLine)
            painter.setPen(pen)
            painter.setBrush(QBrush(QColor(0, 180, 255, 30)))
            lx, ly = min(x0, x1), min(y0, y1)
            lw, lh = abs(x1-x0), abs(y1-y0)
            painter.drawEllipse(lx, ly, max(4, lw), max(4, lh))

    def _paint_complete(self, painter):
        w, h = self.width(), self.height()
        left, top, right, bottom = 44, 16, 16, 28
        plot_w = max(1, w - left - right)
        plot_h = max(1, h - top - bottom)
        x_min, x_max, y_min, y_max = self._get_axis_range()
        rng_x = max(x_max - x_min, 1.0)
        rng_y = max(y_max - y_min, 1.0)

        def to_px(vx, vy):
            px = int(left + (vx - x_min) / rng_x * plot_w)
            py = int(top + plot_h - (vy - y_min) / rng_y * plot_h)
            return px, py

        # Border
        painter.setPen(QPen(QColor("#2C3E50"), 1))
        painter.setBrush(Qt.NoBrush)
        painter.drawRect(left, top, plot_w, plot_h)

        # Identity diagonal
        painter.setPen(QPen(QColor("#4A5D6E"), 1, Qt.SolidLine))
        if x_max > x_min:
            s = to_px(x_min, x_min); e = to_px(x_max, x_max)
            painter.drawLine(s[0], s[1], e[0], e[1])

        # Perpendicular grid lines
        range_span = x_max - x_min
        step = 1000.0 if range_span > 2000 else (500.0 if range_span > 600 else 250.0)
        grid_pen = QPen(QColor("#2C3E50"), 1, Qt.SolidLine)
        painter.setPen(grid_pen)
        min_sum = x_min + y_min; max_sum = x_max + y_max
        sum_val = int(np.floor(min_sum / step) * step)
        while sum_val <= max_sum:
            if sum_val > 0:
                pts = []
                yl = sum_val - x_min
                if y_min <= yl <= y_max: pts.append((x_min, yl))
                yr = sum_val - x_max
                if y_min <= yr <= y_max: pts.append((x_max, yr))
                xb = sum_val - y_min
                if x_min <= xb <= x_max: pts.append((xb, y_min))
                xt = sum_val - y_max
                if x_min <= xt <= x_max: pts.append((xt, y_max))
                uniq = []
                for p in pts:
                    if not any(np.allclose(p, up) for up in uniq): uniq.append(p)
                if len(uniq) == 2:
                    p1 = to_px(uniq[0][0], uniq[0][1]); p2 = to_px(uniq[1][0], uniq[1][1])
                    painter.drawLine(p1[0], p1[1], p2[0], p2[1])
            sum_val += step

        # Beat colour map
        color_map = {
            "N":     QColor(0, 210, 21, 255),
            "S":     QColor(255, 51, 51, 255),
            "V":     QColor(255, 153, 0, 255),
            "E":     QColor(255, 102, 204, 255),
            "VE":    QColor(255, 102, 204, 255),
            "AE":    QColor(255, 102, 204, 255),
            "JE":    QColor(255, 102, 204, 255),
            "P":     QColor(0, 229, 255, 255),
            "AF":    QColor(255, 215, 0, 255),
            "X":     QColor(136, 136, 136, 255),
            "U":     QColor(200, 120, 255, 255),     # Unidentified (noise)
            # its own colour: as green as N, "Other" read as normal beats
            "Other": QColor(255, 255, 255, 255),
        }
        xs, ys = self._get_plot_xy()
        r = self._pixel_size
        for i, (xv, yv) in enumerate(zip(xs, ys)):
            # A plot given no classes (the OVERVIEW scatter) stays all green,
            # as before "Other" got its own colour: no class is not "Other".
            beat_class = self._beat_classes[i] if i < len(self._beat_classes) else "N"
            color = color_map.get(beat_class, color_map["Other"])
            px, py = to_px(xv, yv)
            if i in self._selected_indices:
                painter.setPen(QPen(QColor(255, 255, 0, 220), 1))
                painter.setBrush(QBrush(color.lighter(160)))
                painter.drawEllipse(px - r - 2, py - r - 2, (r + 2) * 2, (r + 2) * 2)
            else:
                painter.setPen(QPen(color))
                painter.setBrush(QBrush(color))
                painter.drawEllipse(px - r, py - r, r * 2, r * 2)

        # Axis ticks + labels
        # High-contrast axis text for the dark Lorenz canvas.
        painter.setPen(QPen(QColor(COL_WHITE)))
        painter.setFont(QFont("Arial", 8))
        start_tick = int(np.floor(x_min / step) * step)
        end_tick   = int(np.ceil(x_max / step) * step)
        tick = start_tick
        while tick <= end_tick:
            if x_min <= tick <= x_max:
                px = int(left + (tick - x_min) / rng_x * plot_w)
                painter.drawLine(px, top + plot_h, px, top + plot_h + 4)
                painter.drawText(QRect(px - 22, top + plot_h + 5, 44, 14), Qt.AlignCenter, str(int(tick)))
            if y_min <= tick <= y_max:
                py = int(top + plot_h - (tick - y_min) / rng_y * plot_h)
                painter.drawLine(left - 4, py, left, py)
                painter.drawText(QRect(left - 42, py - 7, 38, 14), Qt.AlignRight | Qt.AlignVCenter, str(int(tick)))
            tick += step

        # Axis titles
        painter.setFont(QFont("Arial", 8, QFont.Bold))
        if self._view_mode == "delta_rr":
            painter.drawText(left + 4, h - 8, "RR(n) ms")
            painter.drawText(w - 60, 14, "DeltaRR(n+1)")
        else:
            painter.drawText(left + 4, h - 8, "RR(n) ms")
            painter.drawText(w - 62, 14, "RR(n+1)")

        # Mode badge
        badge = "DeltaRR" if self._view_mode == "delta_rr" else "Lorenz"
        painter.setFont(QFont("Arial", 7))
        painter.setPen(QPen(QColor(COL_WHITE)))
        painter.drawText(left + 4, top + 12, badge)

    def _paint_timesharing(self, painter):
        """Draw 16 mini scatter plots in a 4x4 grid."""
        w, h = self.width(), self.height()
        n_cols, n_rows = 4, 4
        cell_w = w // n_cols
        cell_h = h // n_rows

        # Build 16 time segments from _all_rr_points if available, else use _x/_y
        if self._all_rr_points:
            pts = self._all_rr_points
        else:
            pts = [(0, xv, cls) for xv, cls in zip(self._x,
                   self._beat_classes if self._beat_classes else ["N"] * len(self._x))]

        if not pts:
            painter.setPen(QPen(QColor(COL_GREEN_DRK)))
            painter.drawText(self.rect(), Qt.AlignCenter, "No RR data")
            return

        n_segs = 16
        seg_size = max(1, len(pts) // n_segs)
        segments = [pts[i * seg_size:(i + 1) * seg_size] for i in range(n_segs)]
        # remaining beats go to last segment
        if len(pts) > n_segs * seg_size:
            segments[-1] = segments[-1] + pts[n_segs * seg_size:]

        # Global range from all data
        all_rr = [p[1] for p in pts if self._rr_range[0] <= p[1] <= self._rr_range[1]]
        if not all_rr:
            return
        g_lo = max(0.0, float(np.percentile(all_rr, 5)) - 50.0)
        g_hi = float(np.percentile(all_rr, 95)) + 50.0
        if g_hi - g_lo < 250:
            c = float(np.median(all_rr))
            g_lo, g_hi = max(0, c - 400), c + 400
        g_rng = max(g_hi - g_lo, 1.0)

        color_map = {
            "N": QColor(0, 210, 21, 220), "S": QColor(255, 51, 51, 220),
            "V": QColor(255, 153, 0, 220), "E": QColor(255, 102, 204, 220),
            "VE": QColor(255, 102, 204, 220), "AE": QColor(255, 102, 204, 220),
            "JE": QColor(255, 102, 204, 220),
            "P": QColor(0, 229, 255, 220),
            "AF": QColor(255, 215, 0, 220), "X": QColor(136, 136, 136, 220),
            "U": QColor(200, 120, 255, 220),
            # its own colour: as green as N, "Other" read as normal beats
            "Other": QColor(255, 255, 255, 220),
        }

        for seg_idx, seg in enumerate(segments):
            col = seg_idx % n_cols
            row = seg_idx // n_cols
            ox = col * cell_w
            oy = row * cell_h
            pad = 4

            # Cell background + border
            painter.setPen(QPen(QColor("#2C3E50"), 1))
            painter.setBrush(QBrush(QColor("#080C12")))
            painter.drawRect(ox, oy, cell_w, cell_h)

            # Segment number
            painter.setFont(QFont("Arial", 7))
            painter.setPen(QPen(QColor("#4A5D6E")))
            painter.drawText(ox + 3, oy + 10, str(seg_idx + 1))

            # Build local pairs
            local_rr = [p[1] for p in seg if self._rr_range[0] <= p[1] <= self._rr_range[1]]
            local_cls = [p[2] if len(p) > 2 else "N" for p in seg
                         if self._rr_range[0] <= p[1] <= self._rr_range[1]]
            if len(local_rr) < 2:
                continue

            pw = cell_w - 2 * pad
            ph = cell_h - 2 * pad - 4

            def to_mini(vx, vy):
                mx = int(ox + pad + (vx - g_lo) / g_rng * pw)
                my = int(oy + pad + ph - (vy - g_lo) / g_rng * ph)
                return mx, my

            # Identity diagonal
            painter.setPen(QPen(QColor("#2C3E50"), 1))
            s = to_mini(g_lo, g_lo); e = to_mini(g_hi, g_hi)
            painter.drawLine(s[0], s[1], e[0], e[1])

            # Dots
            for i in range(len(local_rr) - 1):
                xv, yv = local_rr[i], local_rr[i+1]
                cls = local_cls[i] if i < len(local_cls) else "N"
                color = color_map.get(cls, color_map["Other"])
                px, py = to_mini(xv, yv)
                painter.setPen(QPen(color))
                painter.setBrush(QBrush(color))
                painter.drawEllipse(px - 1, py - 1, 2, 2)

        # Mode badge
        painter.setFont(QFont("Arial", 8, QFont.Bold))
        painter.setPen(QPen(QColor(COL_GREEN_DRK)))
        painter.drawText(2, h - 4, "Time-sharing  (16 panels)")

# 6b. ECG STRIP CANVAS
def _trace_points(xs, ys, width):
    """The points a trace (the strip's whole trace, or one coloured piece of
    it) is drawn through: all of them while there are at most two samples
    per pixel column the piece spans, otherwise each column's lowest and
    highest sample (in time order) -- what the other samples of that column
    would have drawn lies between those two on the same column. Flat
    stretches (asystole, lead off) give one point per column."""
    keep = _trace_keep(xs, ys, width)
    if keep is None:
        return xs, ys
    return xs[keep], ys[keep]


def _trace_keep(xs, ys, width):
    """Indices of the samples _trace_points draws through, or None for all
    of them. Also used by paintEvent to split the strip's whole trace into
    pieces (a lead's electrode artifact) without thinning each piece again."""
    n = xs.size
    if width <= 0 or n < 3:
        return None
    col = np.minimum(xs.astype(np.int64), int(width) - 1)        # monotonic: xs = index * x_scale
    if n <= 2 * (int(col[-1]) - int(col[0]) + 1):
        return None
    starts = np.flatnonzero(np.diff(col)) + 1
    bounds = np.concatenate(([0], starts))
    counts = np.diff(np.concatenate((bounds, [n])))
    mins = np.repeat(np.minimum.reduceat(ys, bounds), counts)
    maxs = np.repeat(np.maximum.reduceat(ys, bounds), counts)
    cand_min = np.flatnonzero(ys == mins)
    cand_max = np.flatnonzero(ys == maxs)
    _, first_min = np.unique(col[cand_min], return_index=True)   # first sample at the column's minimum
    _, first_max = np.unique(col[cand_max], return_index=True)
    return np.union1d(cand_min[first_min], cand_max[first_max])


def _polyline(xs, ys):
    """QPolygonF through (xs, ys), its points written straight from numpy
    into the polygon's own buffer (a QPointF is two float64) instead of one
    lineTo call per point -- the 3,200 calls a strip's trace took were
    ~1.3 ms of its ~4 ms paint, x 12 strips a frame. None if PyQt does not
    hand out the buffer (the caller then builds a QPainterPath as before)."""
    try:
        n = int(xs.size)
        poly = QPolygonF(n)
        if n:
            buf = poly.data()
            buf.setsize(n * 16)
            arr = np.frombuffer(buf, dtype=np.float64).reshape(n, 2)
            arr[:, 0] = xs
            arr[:, 1] = ys
        return poly
    except Exception:
        return None


class ECGStripCanvas(QWidget):
    """Simple ECG strip renderer with interactive measurement tools."""
    def __init__(self, parent=None, height: int = 80, color: str = "#00FF00", pen_width: float = 0.7, lead_name: str = "", show_vertical_lines: bool = True, show_annotations: bool = True, disable_all_coloring: bool = False, show_rr_numbers: bool = True, draw_background: bool = True):
        super().__init__(parent)
        self._data = np.zeros(200)
        self._color = color
        self._pen_width = pen_width
        self.lead_name = lead_name
        self._start_sec = 0.0
        self._show_vertical_lines = show_vertical_lines  # Control whether to show R-peak vertical lines
        self._show_annotations = show_annotations  # Control whether to show beat badge labels
        self._show_rr_numbers = show_rr_numbers  # Control whether to show RR interval numbers (e.g. 476, 632)
        # Optional StableBeatTimes: when set (Full Disclosure sets it on its
        # strips), the RR / HR numbers come from beats found on fixed chunks
        # of the recording, not from this strip's visible slice.
        self._beat_time_source = None
        self._disable_all_coloring = disable_all_coloring  # CRITICAL: Disable ALL coloring (for replay/overview)
        # When False, this canvas paints no black fill / grid of its own -
        # used when a shared background widget behind several canvases
        # (e.g. Full Disclosure's page-wide grid) already provides both,
        # so the grid reads as one continuous sheet instead of restarting
        # inside every lead's own small container.
        self._draw_background = draw_background
        # Full Disclosure supplies the shared background, so draw_background
        # alone cannot tell whether the current theme is dark or graph.
        self._display_theme_mode = "dark"
        # [(start_sec, end_sec, t, 'V' / 'S')] PVC / PAC beats to colour,
        # set by Full Disclosure (_apply_ectopic_marks); empty elsewhere.
        self._ectopic_marks = []
        # Baseline wander removal (two_stage_median_baseline_filter) ahead of
        # the 0.5 Hz high-pass: on/off, and the wide-beat spans (sec) the
        # baseline is bridged across. Full Disclosure turns it on for every
        # strip before set_data(); off elsewhere.
        self._baseline_filter_on = False
        self._baseline_mask_spans_sec = []
        self._gain = 1.0
        self._speed = 25
        self._inverted = False
        self.setFixedHeight(height)
        if draw_background:
            self.setStyleSheet(f"background:{COL_BLACK};border:none;")
        else:
            self.setStyleSheet("background:transparent;border:none;")
        self.setMouseTracking(True)
        self._mode = TOOL_SELECT
        self._start_pos = None
        self._curr_pos = None
        self._hover_pos = None
        self._magnify_locked = False
        self._caliper_line1 = None
        self._caliper_line2 = None
        self._caliper_y = None
        # Ruler/Measuring ruler state: track start and end points separately
        self._ruler_start = None  # Start point (persists)
        self._ruler_end = None    # End point (current measurement)
        self._ruler_press_pos = None  # Press anchor; a click alone is not a measurement
        self._magnify_pos = None
        self._fs = 500.0
        self._filter_ba = None
        
        # Click-based vertical line tracking: only show line where user clicked
        self._clicked_beat_timestamp = None  # Timestamp of the clicked peak
        self._clicked_beat_label = None  # Label (N, S, V, etc.) of clicked peak
        self._clicked_beat_x_pos = None  # X pixel position of clicked beat
        
        # Drag selection: multiple selected beats
        self._selected_beats = []  # List of timestamps for all selected beats

    def set_invert(self, inverted: bool):
        self._inverted = bool(inverted)
        self.update()

    def set_theme_mode(self, mode: str):
        """Set display theme mode: 'dark' (default) or 'graph' (medical ECG paper)."""
        # TODO: Testing display mode toggle support
        self._theme_mode = mode
        if mode == 'graph':
            self._color = "#000000"
            self._pen_width = 1.8  # Thickened black trace for clear visibility on ECG paper
        else:
            self._color = COL_GREEN
            self._pen_width = 0.7
        self.update()

    def _find_magnifier_host(self):
        parent = self.parentWidget()
        while parent is not None:
            if hasattr(parent, "set_magnifier_focus") and hasattr(parent, "clear_magnifier_focus"):
                return parent
            parent = parent.parentWidget()
        return None

    def _get_reader_start_time(self):
        parent = self.parent()
        while parent is not None:
            if hasattr(parent, "_engine"):
                if hasattr(parent._engine, "_reader") and hasattr(parent._engine._reader, "start_time"):
                    return parent._engine._reader.start_time
            parent = parent.parent()
        return None

    def _magnifier_source_payload(self):
        return {
            "data": np.asarray(self._data, dtype=float).copy(),
            "speed": float(self._speed),
            "gain": float(self._gain),
            "lead_name": getattr(self, "lead_name", ""),
            "fs": float(self._fs),
        }

    def set_gain(self, gain: float):
        self._gain = gain
        self.update()

    def set_display_theme_mode(self, mode: str):
        """Set the parent Full Disclosure background theme for annotations."""
        self._display_theme_mode = str(mode or "dark").lower()
        self.update()

    def set_paper_speed(self, speed: int):
        self._speed = speed
        self.update()

    def set_mode(self, mode: str):
        host = self._find_magnifier_host()
        if host is not None and self._mode == TOOL_MAGNIFY and canonical_tool(mode) != TOOL_MAGNIFY:
            host.clear_magnifier_focus(self)
        self._mode = canonical_tool(mode)
        self._start_pos = None
        self._curr_pos = None
        self._hover_pos = None
        self._magnify_locked = False
        self._magnify_pos = None
        self._caliper_line1 = None
        self._caliper_line2 = None
        self._caliper_y = None
        self._ruler_start = None
        self._ruler_end = None
        self._ruler_press_pos = None
        self.update()

    def clear_interaction(self):
        self._start_pos = None
        self._curr_pos = None
        self._hover_pos = None
        self._magnify_locked = False
        self._magnify_pos = None
        self._caliper_line1 = None
        self._caliper_line2 = None
        self._ruler_start = None
        self._ruler_end = None
        # Clear clicked beat
        self._clicked_beat_timestamp = None
        self._clicked_beat_label = None
        self._clicked_beat_x_pos = None
        self.update()

    def set_data(self, *args, beat_annotations=None, start_sec=0.0, structured_events=None, fast_preview=False,
                 context_before=None, context_after=None, prefiltered=None):
        """New samples for this strip. `prefiltered`: (display, wiggle_input)
        for exactly these samples, already through display_filter_block
        (Full Disclosure's block cache hands them over while scrolling);
        the filter pass is then skipped. `fast_preview`: a scroll frame
        between two full ones (see paintEvent: no Pan-Tompkins on lead I)."""
        if len(args) == 2:
            raw_data = np.asarray(args[1], dtype=float)
        elif len(args) == 1:
            raw_data = np.asarray(args[0], dtype=float)
        else:
            raw_data = np.zeros(0)
        # Real recording samples just outside this strip (up to ~2 s each
        # side), used to pad the mains notch and baseline high-pass. Mirror
        # padding breaks the 50 Hz sine's phase at the strip edge and the
        # notch rings there for ~0.15 s; real neighbouring samples do not.
        before = np.asarray(context_before if context_before is not None else [], dtype=float)
        after = np.asarray(context_after if context_after is not None else [], dtype=float)
        self._raw_context_before = before
        self._raw_context_after = after

        # Filtering always runs for display (display_filter_block: adaptive
        # 50 Hz cleanup, 50 / 60 Hz notches, baseline wander removal when on,
        # 0.5 Hz zero-phase Butterworth high-pass -- the same DFT filter the
        # 12-lead dashboard uses, zero phase so the ST segment is not
        # shifted -- then a 3-point median and one 25 Hz Gaussian pass, which
        # unlike a Butterworth low-pass does not ring around QRS edges into a
        # false J-point notch). The strip is padded with up to 2 s of real
        # neighbouring samples on each side first (_padded_raw): a 0.5 Hz
        # high-pass run on a short page bends its first and last second.
        # Display-only: _raw_data below stays unfiltered for PR/QRS
        # measurement, and detection reads the recording itself.
        self._wiggle_input = None
        if len(raw_data) > 15:
            try:
                fs = float(self._fs or 500)
                level = float(np.median(raw_data))
                if prefiltered is not None:
                    # Filtered already (Full Disclosure's block cache); only
                    # the strip's own level is put back, as below.
                    disp, wig = prefiltered
                    self._data = np.asarray(disp, dtype=float) + level
                    self._wiggle_input = np.asarray(wig, dtype=float) + level
                elif raw_data.size > 30 and (apply_dft_filter is not None or make_notch is not None):
                    padded, lead_in = self._padded_raw(raw_data, fs)
                    disp, wig = display_filter_block(
                        padded, fs, start_sec - lead_in / fs,
                        baseline_on=getattr(self, '_baseline_filter_on', False),
                        mask_spans_sec=getattr(self, '_baseline_mask_spans_sec', None))
                    # Keep the strip's own level: the high-pass removes the
                    # DC offset too, and the vertical placement in
                    # _get_display_signal works from the signal's median.
                    self._data = disp[lead_in:lead_in + raw_data.size] + level
                    # The older filtering path, kept on purpose: the auto
                    # Artifact wiggles and Unidentified markings are judged
                    # on it (_visible_mains_wiggle below).
                    self._wiggle_input = wig[lead_in:lead_in + raw_data.size] + level
                else:
                    self._data = _display_tail(raw_data, fs)
            except Exception:
                self._data = raw_data
        else:
            self._data = raw_data
        self._fast_preview = bool(fast_preview)

        # Kept alongside the filtered self._data so PR/QRS measurement code
        # (e.g. holter_full_disclosure._update_pr_qrs_label) can read the
        # pre-filter signal instead of the display-smoothed one.
        self._raw_data = raw_data

        self._beat_annotations = beat_annotations or []
        self._structured_events = structured_events or []
        self._start_sec = start_sec
        try:
            # _wiggle_input has had the same median / Gaussian steps as the
            # displayed data (display_filter_block); judged per strip, as
            # _visible_mains_wiggle compares the wiggle with the strip's own
            # quiet level.
            wig_src = getattr(self, '_wiggle_input', None)
            if wig_src is None or wig_src.size != self._data.size:
                wig_src = np.asarray(self._data, dtype=float)
            self._artifact_wiggle = _visible_mains_wiggle(
                wig_src, float(self._fs or 500), start_sec, self._structured_events)
        except Exception:
            self._artifact_wiggle = []
        self._wiggle_input = None
        self._rr_intervals = self._calculate_rr_intervals() if beat_annotations else []
        self.update()

    def _padded_raw(self, raw_data, fs):
        """raw_data with ~2 s on each side: the real neighbouring samples
        passed to set_data, topped up by mirroring only where the recording
        itself starts or ends. Returns (padded, index of raw_data[0])."""
        want = int(min(raw_data.size - 1, 2.0 * fs))
        before = getattr(self, '_raw_context_before', np.zeros(0))[-want:] if want > 0 else np.zeros(0)
        after = getattr(self, '_raw_context_after', np.zeros(0))[:want] if want > 0 else np.zeros(0)
        padded = np.concatenate((before, raw_data, after))
        extra_l = min(want - before.size, padded.size - 1)
        extra_r = min(want - after.size, padded.size - 1)
        if extra_l > 0 or extra_r > 0:
            padded = np.pad(padded, (max(0, extra_l), max(0, extra_r)), mode="reflect")
        return padded, before.size + max(0, extra_l)

    def mains_free_raw(self):
        """This strip's unfiltered samples with only the 50/60 Hz notches
        applied (padded the same way as the display), for measurements that
        read _raw_data -- e.g. the Full Disclosure PR/QRS header. None if
        there is no data."""
        raw = getattr(self, '_raw_data', None)
        if raw is None or len(raw) <= 30:
            return raw
        fs = float(self._fs or 500)
        padded, lead_in = self._padded_raw(np.asarray(raw, dtype=float), fs)
        return np.asarray(_remove_mains(padded, fs), dtype=float)[lead_in:lead_in + len(raw)]

    def _calculate_rr_intervals(self):
        """Calculate RR intervals (N-N intervals) between consecutive R-peaks."""
        if not self._beat_annotations:
            return []
        
        # Filter and sort beats by timestamp
        beats_in_window = []
        end_sec = self._start_sec + (len(self._data) / self._fs) if len(self._data) > 0 else self._start_sec
        
        for beat in self._beat_annotations:
            ts = beat.get('timestamp', 0.0)
            if self._start_sec <= ts <= end_sec:
                beats_in_window.append({
                    'timestamp': ts,
                    'label': beat.get('label', 'N')
                })
        
        beats_in_window.sort(key=lambda x: x['timestamp'])
        
        # Calculate intervals between consecutive beats
        intervals = []
        for i in range(len(beats_in_window) - 1):
            curr_beat = beats_in_window[i]
            next_beat = beats_in_window[i + 1]
            
            # Calculate RR interval in ms
            rr_ms = (next_beat['timestamp'] - curr_beat['timestamp']) * 1000.0
            
            intervals.append({
                'start_ts': curr_beat['timestamp'],
                'end_ts': next_beat['timestamp'],
                'rr_ms': rr_ms,
                'start_label': curr_beat['label'],
                'end_label': next_beat['label']
            })
        
        return intervals

    def _clamp_measurement_point(self, point, right=None):
        """Keep ruler endpoints inside the portion of the waveform actually plotted."""
        if point is None:
            return None
        max_x = max(0, self.width() - 1) if right is None else max(0, min(self.width() - 1, int(right)))
        return QPoint(max(0, min(max_x, point.x())), max(0, min(self.height() - 1, point.y())))

    def wheelEvent(self, event):
        """Scroll time scrollbar forward/backward on mouse wheel."""
        delta = event.angleDelta().y()
        if delta != 0:
            # One standard wheel notch reports angleDelta().y() == 120 (Qt's
            # own convention) -- normalize by that instead of treating every
            # wheelEvent() call as exactly one notch. Some mice/trackpads
            # report a single physical click as a larger delta.
            parent = self.parentWidget()
            while parent is not None:
                if hasattr(parent, '_consume_wheel_notches'):
                    # Debounced there too (see _consume_wheel_notches) --
                    # a trackpad flick confirmed to fire this wheelEvent()
                    # twice in very quick succession, each a normal,
                    # correctly-formed single notch on its own, which
                    # doubled the scroll before the debounce was added.
                    parent._consume_wheel_notches(delta / 120.0)
                    break
                parent = parent.parentWidget()

    def mousePressEvent(self, event):
        # Let the event propagate to parent's eventFilter for vertical line handling
        # Only consume the event if we're in a tool mode
        
        if self._mode == TOOL_MAGNIFY and event.button() == Qt.LeftButton:
            # Click-to-lock magnifier: each click moves the zoom lens to that point.
            # Switching away from the tool clears the lock.
            self._magnify_locked = True
            self._magnify_pos = event.pos()
            self._hover_pos = event.pos()
            host = self._find_magnifier_host()
            if host is not None:
                host.set_magnifier_focus(self, self._magnifier_source_payload(), event.pos())
            self.update()
            return

        if self._mode == TOOL_CALIPER and event.button() == Qt.LeftButton:
            if self._caliper_line1 is None:
                self._caliper_line1 = event.pos().x()
                self._caliper_line2 = None
            else:
                self._caliper_line2 = event.pos().x()
            self._caliper_y = event.pos().y()
            self.update()
            return

        # Ruler/Measuring ruler: handle two-click measurement
        if self._mode == TOOL_RULER and event.button() == Qt.LeftButton:
            # Wait for an actual drag. A single click must not create a dot or
            # a one-point ruler.
            self._ruler_press_pos = self._clamp_measurement_point(event.pos())
            self._ruler_start = None
            self._ruler_end = None
            self.update()
            return

        if self._mode != TOOL_SELECT:
            self._start_pos = event.pos()
            self._curr_pos = event.pos()
            self._hover_pos = event.pos()
            self.update()
            return
        
        # In SELECT mode, don't consume the event - let it propagate to eventFilter
        # This allows the Full Disclosure dialog to handle vertical line drawing
        event.ignore()

    def mouseMoveEvent(self, event):
        if self._mode == TOOL_MAGNIFY:
            if self._magnify_locked:
                if event.buttons() & Qt.LeftButton:
                    self._magnify_pos = event.pos()
                    host = self._find_magnifier_host()
                    if host is not None:
                        host.set_magnifier_focus(self, self._magnifier_source_payload(), event.pos())
                self.update()
                return
            self._hover_pos = event.pos()
            self.update()
            return
        
        # For caliper tool, show preview of second line while hovering (if first line is set)
        if self._mode == TOOL_CALIPER:
            if self._caliper_line1 is not None and self._caliper_line2 is None:
                # First line is set, show preview of second line as hover
                self._hover_pos = event.pos()
                self._caliper_y = event.pos().y()
                self.update()
            return
        
        # For ruler tool, show preview of end point while hovering (if start point is set)
        if self._mode == TOOL_RULER:
            if event.buttons() & Qt.LeftButton and self._ruler_press_pos is not None:
                point = self._clamp_measurement_point(event.pos())
                if (point - self._ruler_press_pos).manhattanLength() >= 3:
                    self._ruler_start = self._ruler_press_pos
                    self._ruler_end = None
                    self._hover_pos = point
                    self.update()
                    return
            if self._ruler_start is not None and self._ruler_end is None:
                # Start point is set, show preview of end point as hover
                self._hover_pos = self._clamp_measurement_point(event.pos())
                self.update()
            return
            
        self._hover_pos = event.pos()
        if self._mode != TOOL_SELECT and self._start_pos is not None:
            self._curr_pos = event.pos()
            self.update()

    def mouseReleaseEvent(self, event):
        if self._mode == TOOL_MAGNIFY:
            if not self._magnify_locked:
                self._hover_pos = event.pos()
            self.update()
            return
        if self._mode != TOOL_SELECT:
            self._curr_pos = event.pos()
            self.update()

        if self._mode == TOOL_CALIPER and self._caliper_line1 is not None and self._caliper_line2 is None:
            # Complete Parallel Ruler with a normal press-drag-release.
            self._caliper_line2 = event.pos().x()
            self._caliper_y = event.pos().y()
            self._hover_pos = event.pos()
            self.update()
            return

        if self._mode == TOOL_RULER and self._ruler_start is not None and self._ruler_end is None:
            # Complete the ruler with a normal press-drag-release gesture.
            self._ruler_end = self._clamp_measurement_point(event.pos())
            self._hover_pos = self._ruler_end
            self._ruler_press_pos = None
            self.update()
            return
        if self._mode == TOOL_RULER and event.button() == Qt.LeftButton:
            # A click without a drag leaves no ruler artifact.
            self._ruler_press_pos = None
            self._ruler_start = None
            self._ruler_end = None
            self.update()
            return

    def leaveEvent(self, event):
        if not self._magnify_locked:
            self._hover_pos = None
        self.update()
        super().leaveEvent(event)

    def _get_display_signal(self):
        if self._data.size < 2:
            return np.array([]), 0.0, 1.0
        sig = np.asarray(self._data, dtype=float)
        baseline = float(np.median(sig))
        
        if self.lead_name == "aVR":
            # aVR: shift so baseline centers at -2048
            target_center = -2048.0
            shift = target_center - baseline
            d = sig + shift
            mn = -4096.0
            rng = 4096.0
        else:
            # All other leads: shift so baseline centers at 2048
            target_center = 2048.0
            shift = target_center - baseline
            d = sig + shift
            mn = 0.0
            rng = 4096.0
        
        # Apply gain: higher gain = taller waves
        # Center around baseline, apply gain, then shift back
        if hasattr(self, '_gain') and self._gain != 1.0:
            center = (mn + rng / 2.0)
            d = center + (d - center) * self._gain

        # Apply waveform inversion around baseline if enabled
        if getattr(self, '_inverted', False):
            center = (mn + rng / 2.0)
            d = center - (d - center)

        # Do not normalize the amplified signal to the current time window.
        # That made the apparent gain change whenever horizontal scrolling
        # brought a larger or smaller beat into view. Gain must remain fixed
        # across all windows; any out-of-range samples are clipped at draw time.

        return d, mn, rng

    def _x_to_index(self, x: int, width: int, n: int) -> int:
        if n <= 1 or width <= 1:
            return 0
        x = max(0, min(x, width - 1))
        return int(round((x / float(width - 1)) * (n - 1)))

    def _check_and_store_clicked_beat(self, click_x: int):
        """Check if user clicked near a beat peak and store it for display."""
        w = self.width()
        if w <= 0 or not hasattr(self, '_data') or self._data.size < 2:
            self._clicked_beat_timestamp = None
            self._clicked_beat_label = None
            self._clicked_beat_x_pos = None
            return
        
        end_sec = self._start_sec + len(self._data) / self._fs
        tolerance_pixels = 15  # Reasonable tolerance for user clicking
        
        # Try to snap to the closest detected peak timestamp first
        parent_dialog = None
        curr = self.parent()
        while curr is not None:
            if hasattr(curr, '_detected_r_peaks'):
                parent_dialog = curr
                break
            curr = curr.parent()
            
        # 1. Try to snap to detected R-peaks from parent_dialog
        if parent_dialog and hasattr(parent_dialog, '_detected_r_peaks') and parent_dialog._detected_r_peaks:
            best_ts = None
            best_dist_pixels = 999999
            for ts in parent_dialog._detected_r_peaks:
                pct = (ts - self._start_sec) / (end_sec - self._start_sec) if (end_sec - self._start_sec) > 0 else 0.0
                beat_x = int(pct * w)
                dist = abs(click_x - beat_x)
                if dist < best_dist_pixels:
                    best_dist_pixels = dist
                    best_ts = ts
                    
            if best_dist_pixels <= tolerance_pixels:
                self._clicked_beat_timestamp = best_ts
                self._clicked_beat_label = 'N'
                if hasattr(self, '_beat_annotations') and self._beat_annotations:
                    for beat in self._beat_annotations:
                        if abs(beat.get('timestamp', 0) - best_ts) < 0.05:
                            self._clicked_beat_label = beat.get('label', 'N')
                            break
                pct = (best_ts - self._start_sec) / (end_sec - self._start_sec) if (end_sec - self._start_sec) > 0 else 0.0
                self._clicked_beat_x_pos = int(pct * w)
                self.update()
                return
        
        # 2. Try to snap to provided beat_annotations
        elif hasattr(self, '_beat_annotations') and self._beat_annotations:
            best_ts = None
            best_dist_pixels = 999999
            for beat in self._beat_annotations:
                ts = beat.get('timestamp', 0.0)
                if self._start_sec <= ts <= end_sec:
                    pct = (ts - self._start_sec) / (end_sec - self._start_sec) if (end_sec - self._start_sec) > 0 else 0.0
                    beat_x = int(pct * w)
                    dist = abs(click_x - beat_x)
                    if dist < best_dist_pixels:
                        best_dist_pixels = dist
                        best_ts = ts
                        
            if best_dist_pixels <= tolerance_pixels:
                self._clicked_beat_timestamp = best_ts
                self._clicked_beat_label = 'N'
                for beat in self._beat_annotations:
                    if abs(beat.get('timestamp', 0) - best_ts) < 0.05:
                        self._clicked_beat_label = beat.get('label', 'N')
                        break
                pct = (best_ts - self._start_sec) / (end_sec - self._start_sec) if (end_sec - self._start_sec) > 0 else 0.0
                self._clicked_beat_x_pos = int(pct * w)
                self.update()
                return
        
        # 3. Fallback: Check if click is actually ON or VERY NEAR a local maximum
        # Convert click position to sample index
        click_sample_idx = int((click_x / float(w)) * len(self._data))
        click_sample_idx = max(0, min(click_sample_idx, len(self._data) - 1))
        
        # Look in a small neighborhood (+/-20ms) around the click
        neighborhood_size = max(5, int(0.02 * self._fs))  # 20ms window
        start_check = max(0, click_sample_idx - neighborhood_size)
        end_check = min(len(self._data), click_sample_idx + neighborhood_size)
        
        if end_check > start_check:
            neighborhood = self._data[start_check:end_check]
            
            # Find the maximum value in the neighborhood
            local_max_idx = np.argmax(neighborhood)
            local_max_sample_idx = start_check + local_max_idx
            local_max_value = neighborhood[local_max_idx]
            
            # Check if this is a significant peak (not just noise)
            # Compare to median baseline of entire strip
            baseline = np.median(self._data)
            peak_height = local_max_value - baseline
            
            # Need at least 100 ADC units above baseline (adjust based on your data range)
            # This filters out flat areas and noise
            overall_range = np.max(self._data) - np.min(self._data)
            min_peak_height = 0.2 * overall_range  # Peak must be at least 20% of total range
            
            if peak_height > min_peak_height:
                # Found a significant peak! Now check if it's close enough to click
                ts = self._start_sec + (local_max_sample_idx / self._fs)
                pct = (ts - self._start_sec) / (end_sec - self._start_sec) if (end_sec - self._start_sec) > 0 else 0.0
                beat_x = int(pct * w)
                
                distance = abs(click_x - beat_x)
                
                if distance <= tolerance_pixels:
                    # This is a valid peak click!
                    self._clicked_beat_timestamp = ts
                    self._clicked_beat_label = 'N'
                    self._clicked_beat_x_pos = beat_x
                    self.update()
                    return
        
        # No valid peak found near click - clear everything
        self._clicked_beat_timestamp = None
        self._clicked_beat_label = None
        self._clicked_beat_x_pos = None
        self.update()

    def _find_beats_in_range(self, start_x: int, end_x: int):
        """Find all R-peaks EXACTLY between start_x and end_x pixel positions."""
        w = self.width()
        if w <= 0 or not hasattr(self, '_data') or self._data.size < 2:
            return []
        
        # Convert pixel positions to sample indices PRECISELY
        start_sample = int((start_x / float(w)) * len(self._data))
        end_sample = int((end_x / float(w)) * len(self._data))
        
        # Clamp to valid range
        start_sample = max(0, min(start_sample, len(self._data) - 1))
        end_sample = max(0, min(end_sample, len(self._data) - 1))
        
        # Ensure start < end
        if start_sample > end_sample:
            start_sample, end_sample = end_sample, start_sample
        
        # Ensure minimum range
        if (end_sample - start_sample) < 20:
            return []
        
        try:
            # Extract ONLY the data in the selected range
            range_data = self._data[start_sample:end_sample + 1]
            
            beat_timestamps = []
            end_sec = self._start_sec + len(self._data) / self._fs
            
            # Peak detection parameters
            min_samples_between = int(0.3 * self._fs)  # 300ms minimum
            
            # Use FULL DATA baseline for consistency
            full_baseline = np.median(self._data)
            full_range = np.max(self._data) - np.min(self._data)
            threshold = full_baseline + 0.25 * full_range
            
            last_peak_sample = start_sample - min_samples_between - 1
            
            # Find local maxima ONLY within the selected range
            for i in range(len(range_data)):
                current_val = range_data[i]
                
                # Skip if below threshold
                if current_val <= threshold:
                    continue
                
                # Calculate actual sample index (in full data array)
                actual_idx = start_sample + i
                
                # Check if this is a local maximum
                is_local_max = False
                
                if i == 0:
                    # First point in range - only compare with right
                    if len(range_data) > 1 and current_val > range_data[i + 1]:
                        is_local_max = True
                elif i == len(range_data) - 1:
                    # Last point in range - only compare with left
                    if current_val > range_data[i - 1]:
                        is_local_max = True
                else:
                    # Middle points - compare both sides
                    if current_val > range_data[i - 1] and current_val > range_data[i + 1]:
                        is_local_max = True
                
                # Check spacing from previous peak
                if not is_local_max:
                    continue
                
                if (actual_idx - last_peak_sample) < min_samples_between:
                    continue
                
                # FINAL CHECK: Ensure beat is within selected range
                if actual_idx < start_sample or actual_idx > end_sample:
                    continue
                
                ts = self._start_sec + (actual_idx / self._fs)
                
                # Final timestamp validation
                if self._start_sec <= ts <= end_sec:
                    beat_timestamps.append(ts)
                    last_peak_sample = actual_idx
            
            return sorted(beat_timestamps)
            
        except Exception as e:
            return []

    def paintEvent(self, event):
        painter = QPainter(self)
        w, h = self.width(), self.height()
        if self._draw_background:
            if getattr(self, '_theme_mode', 'dark') == 'graph':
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
                painter.fillRect(self.rect(), QColor(COL_BLACK))
                minor_pen = QPen(QColor(COL_GRID_MINOR))
                minor_pen.setWidth(1)
                major_pen = QPen(QColor(COL_GRID_MAJOR))
                major_pen.setWidth(1)
                for gx in range(0, w, 20):
                    painter.setPen(major_pen if gx % 100 == 0 else minor_pen)
                    painter.drawLine(gx, 0, gx, h)
                for gy in range(0, h, 20):
                    painter.setPen(major_pen if gy % 100 == 0 else minor_pen)
                    painter.drawLine(0, gy, w, gy)

        if self._data.size < 2:
            painter.end()
            return
        d, mn, rng = self._get_display_signal()
        if d.size < 2:
            painter.end()
            return
        
        # --- Paper speed ---
        # The caller already sizes the fetched window for the current paper
        # speed (e.g. 20s at 12.5mm/s, 10s at 25mm/s, 5s at 50mm/s), so `d`
        # already holds exactly the time span that should fill the canvas
        # width. Re-cropping/stretching it here by speed again would double
        # the scaling (e.g. 50mm/s would show only the last 2.5s of its 5s
        # window, stretched to fill the width), so just fit it as-is.
        x_scale = w / max(1, len(d) - 1)
        
        # Determine colored intervals based on annotations and structured events
        colored_intervals = []
        end_sec = self._start_sec + len(d) / self._fs
        
        # 1. Color full regions for arrhythmias from _structured_events
        # CRITICAL FIX: Only apply structured event coloring if disable_all_coloring is False
        # For replay/overview panels (disable_all_coloring=True), always show plain green waveforms
        # For Full Disclosure (disable_all_coloring=False), show waveform coloring regardless of show_annotations
        if not self._disable_all_coloring and hasattr(self, '_structured_events') and self._structured_events:
            # Expanded color mapping for all arrhythmia types
            label_colors = {
                "V": "#FF3333",      # Ventricular Premature - Red
                "AF": "#FF00FF",     # Atrial Fibrillation - Magenta
                "S": "#00FFFF",      # Sinus Bradycardia/Tachycardia - Cyan
                "P": "#FF00FF",      # Paced/AV Blocks - Magenta
                "C": "#FFA500",      # Conduction Blocks - Orange
                "T": "#9932CC",      # TV Paced - Purple
                "A": "#FFFF00",      # ACLS - Yellow
                "X": "#0000FF",      # Asystole/Artifact - Blue
            }
            # Go through events and find regions
            for i, ev in enumerate(self._structured_events):
                ev_ts = float(ev.get('timestamp', 0.0) or 0.0)
                region_start_ts = ev_ts
                
                # Quickly determine region end to skip invisible events
                region_end_ts = ev.get('end_timestamp')
                if region_end_ts is None:
                    if i + 1 < len(self._structured_events):
                        region_end_ts = float(self._structured_events[i+1].get('timestamp', 0.0) or 0.0)
                    else:
                        region_end_ts = end_sec + 10.0
                else:
                    region_end_ts = float(region_end_ts)
                    
                if region_end_ts < self._start_sec or region_start_ts > end_sec:
                    continue
                    
                ev_lbl = str(ev.get('label', '')).lower()
                ev_lbl_orig = str(ev.get('label', ''))
                source = str(ev.get('source', '')).lower()
                is_manual_structured = source in {'manual', 'manual_parallel_multi', 'restored_parallel_multi'}

                # Check if this event starts an arrhythmia
                active_label = 'N'
                # Check for single-letter labels first (from manual marking)
                if ev_lbl == 'v':
                    active_label = 'V'
                elif ev_lbl == 's':
                    active_label = 'S'
                elif ev_lbl == 'af':
                    active_label = 'AF'
                elif ev_lbl == 'p':
                    active_label = 'P'
                elif ev_lbl == 'c':  # Conduction blocks
                    active_label = 'C'
                elif ev_lbl == 't':  # TV Paced
                    active_label = 'T'
                elif ev_lbl == 'a':  # ACLS
                    active_label = 'A'
                elif ev_lbl == 'x':
                    active_label = 'X'
                # Check for full label names (from auto-detection)
                elif 'asystole' in ev_lbl or 'artifact' in ev_lbl:
                    active_label = 'X'
                elif 'ventricular fibrillation' in ev_lbl or 'vfib' in ev_lbl:
                    active_label = 'V'
                elif 'supraventricular tachycardia (svt)' in ev_lbl:
                    # Must be checked BEFORE 'ventricular tachycardia' because
                    # 'supraventricular tachycardia' contains 'ventricular tachycardia'
                    # as a substring, causing a false VT match.
                    active_label = 'S'
                elif 'ventricular tachycardia' in ev_lbl or 'vtach' in ev_lbl:
                    active_label = 'V'
                elif 'atrial fibrillation' in ev_lbl or 'afib' in ev_lbl:
                    active_label = 'AF'
                elif 'atrial flutter' in ev_lbl or 'aflutter' in ev_lbl:
                    active_label = 'AF'
                elif 'sinus bradycardia' in ev_lbl:
                    active_label = 'S'
                elif 'sinus tachycardia' in ev_lbl:
                    active_label = 'S'
                elif 'sinus arrhythmia' in ev_lbl:
                    active_label = 'S'
                elif 'bradycardia (non-sinus)' in ev_lbl:
                    active_label = 'S'
                elif 'tachycardia (non-sinus)' in ev_lbl:
                    active_label = 'S'
                elif '1st-degree av block' in ev_lbl or '2nd-degree av block' in ev_lbl or '3rd-degree av block' in ev_lbl:
                    active_label = 'P'
                elif 'right bundle branch block' in ev_lbl or 'left bundle branch block' in ev_lbl:
                    active_label = 'P'
                elif 'premature ventricular contraction' in ev_lbl or 'pvc' in ev_lbl:
                    active_label = 'V'
                elif 'premature atrial contraction' in ev_lbl or 'pac' in ev_lbl:
                    active_label = 'S'
                elif 'st elevation' in ev_lbl or 'st depression' in ev_lbl:
                    active_label = 'X'
                
                # Also check the original label (case-sensitive) for single letters
                if active_label == 'N':
                    if ev_lbl_orig == 'V':
                        active_label = 'V'
                    elif ev_lbl_orig == 'S':
                        active_label = 'S'
                    elif ev_lbl_orig == 'AF':
                        active_label = 'AF'
                    elif ev_lbl_orig == 'P':
                        active_label = 'P'
                    elif ev_lbl_orig == 'X':
                        active_label = 'X'

                # Auto-detected Artifact: only its visible wiggle is coloured
                # (_artifact_wiggle, added below), not the whole stretch.
                if not is_manual_structured and ev_lbl == 'artifact' and ev.get('end_timestamp') is not None:
                    continue

                # Automatic arrhythmia regions are represented by the
                # Full Disclosure segment overlay. Keep this canvas pass for
                # explicit manual structured markings only, so auto-detected
                # QRS peaks are not highlighted.
                if active_label != 'N' and is_manual_structured:
                    # Use color from event if available, otherwise use label_colors
                    color = ev.get('color', label_colors.get(active_label, "#FF3333"))
                    # Calculate overlapping indices
                    if region_end_ts >= self._start_sec and region_start_ts <= end_sec:
                        # Determine if this arrhythmia should color the whole region or just QRS complexes.
                        # Asystole, Artifact, and Ventricular Fibrillation lack normal QRS and should color the whole region.
                        # Tachycardia, Bradycardia, AFib, PVC, PAC etc. should color ONLY the QRS complexes.
                        color_whole_region = is_manual_structured and ('ventricular fibrillation' in ev_lbl or 'vfib' in ev_lbl or 
                                              'asystole' in ev_lbl or 'artifact' in ev_lbl or active_label == 'X')
                        
                        r_peak_tss = []
                        if not color_whole_region:
                            if hasattr(self, '_beat_annotations') and self._beat_annotations:
                                r_peak_tss = [b.get('timestamp', 0.0) for b in self._beat_annotations]
                            else:
                                r_peak_tss = getattr(self, '_detected_peaks_cache', [])
                                if not r_peak_tss:
                                    parent = self.parent()
                                    while parent is not None:
                                        if hasattr(parent, '_detected_r_peaks'):
                                            r_peak_tss = parent._detected_r_peaks
                                            break
                                        parent = parent.parent()
                        
                        # Find peaks inside this region
                        region_peaks = [ts for ts in r_peak_tss if region_start_ts <= ts <= region_end_ts]
                        
                        if color_whole_region or (not region_peaks and is_manual_structured):
                            # Color the entire region (fallback for no peaks, or explicitly requested for X / VFib)
                            start_idx = max(0, int((region_start_ts - self._start_sec) * self._fs))
                            end_idx = min(len(d) - 1, int((region_end_ts - self._start_sec) * self._fs))
                            if start_idx < end_idx:
                                colored_intervals.append((start_idx, end_idx, color))
                        else:
                            # Color ONLY the QRS complexes (+/- 60ms around each R-peak)
                            for ts in region_peaks:
                                qrs_start_ts = max(self._start_sec, ts - 0.06)
                                qrs_end_ts = min(end_sec, ts + 0.06)
                                start_idx = max(0, int((qrs_start_ts - self._start_sec) * self._fs))
                                end_idx = min(len(d) - 1, int((qrs_end_ts - self._start_sec) * self._fs))
                                if start_idx < end_idx:
                                    colored_intervals.append((start_idx, end_idx, color))
        
        # ------------------------------------------------------------------
        # Auto-Detection Pattern-Specific QRS Peak Coloring
        # ------------------------------------------------------------------
        # Colors each auto-detected QRS peak using its EXACT badge pattern color
        # (e.g. PVC Triplet/Quadruplet/Run=#FF0000, Bigeminy=#FF6600, Couplet=#FF3333, Single PVC=#FF6666,
        #        PAC Triplet/Quadruplet/Run=#00CCFF, PAC Bigeminy=#00FFFF, PAC Couplet=#66FFFF, Single PAC=#99FFFF)
        #
        # IMPORTANT: Manual beats (is_manual=True) are COMPLETELY EXCLUDED from this pass.
        # Manual marking coloring is handled exclusively by the _structured_events loop above.
        # ------------------------------------------------------------------
        if not self._disable_all_coloring and hasattr(self, '_beat_annotations') and self._beat_annotations:
            try:
                from ecg.holter.holter_summary_calc import label_beat_sequences, _get_badge_appearance

                # Manual Beat Marking QRS Peak Coloring
                manual_label_colors = {
                    "S": "#00FFFF",      # Supraventricular - Cyan
                    "P": "#FF00FF",      # Premature - Magenta
                    "V": "#FF3333",      # Ventricular - Red
                    "C": "#FFA500",      # Conduction - Orange
                    "T": "#9932CC",      # TV Paced - Dark Orchid (Purple)
                    "A": "#FFFF00",      # ACLS - Yellow
                    "X": "#0000FF",      # Artifact - Blue
                }

                for beat in self._beat_annotations:
                    if beat.get('is_manual', False):
                        lbl = str(beat.get('label', 'N')).upper()
                        code = lbl.split('(')[1].split(')')[0] if ('(' in lbl and ')' in lbl) else lbl
                        code = beat.get('short_code', code)

                        if code in ('N', ''):
                            continue

                        color = beat.get('color') or manual_label_colors.get(code, "#FFFF00")
                        if not color or color.upper() in ('#FFFFFF', '#FFF', 'WHITE', '#00FF00'):
                            continue

                        ts = float(beat.get('timestamp', 0.0))
                        if not (self._start_sec <= ts <= end_sec):
                            continue

                        qrs_start_ts = max(self._start_sec, ts - 0.06)
                        qrs_end_ts   = min(end_sec,          ts + 0.06)
                        s_idx = max(0,          int((qrs_start_ts - self._start_sec) * self._fs))
                        e_idx = min(len(d) - 1, int((qrs_end_ts   - self._start_sec) * self._fs))
                        if s_idx < e_idx:
                            colored_intervals.append((s_idx, e_idx, color))

                # Only process auto-detected beats — never touch manual beats
                # Suppress automatic QRS peak highlighting. Manual beat
                # coloring is handled by the loop above and is preserved.
                auto_beats_for_color = []

                if auto_beats_for_color:
                    # Run pattern sequencing to assign rhythm_pattern (Bigeminy, Couplet, VT Run etc.)
                    # Safe to call multiple times — idempotent operation
                    label_beat_sequences(auto_beats_for_color)

                    for beat in auto_beats_for_color:
                        # Get short code: V, S, AF, P  (skip N — no coloring needed)
                        lbl = str(beat.get('label', 'N')).upper()
                        code = lbl.split('(')[1].split(')')[0] if ('(' in lbl and ')' in lbl) else lbl
                        # Also check short_code if already set by reclassifier
                        code = beat.get('short_code', code)

                        if code not in ('V', 'S', 'AF', 'P'):
                            continue

                        pattern = beat.get('rhythm_pattern', '')
                        # Get the pattern-specific color (granular: Bigeminy vs Couplet vs Single)
                        color, _ = _get_badge_appearance(code, pattern, beat)

                        # Skip white / normal / suppressed colors
                        if not color or color.upper() in ('#FFFFFF', '#FFF', 'WHITE'):
                            continue

                        ts = float(beat.get('timestamp', 0.0))
                        if not (self._start_sec <= ts <= end_sec):
                            continue

                        # ±60 ms window centered on R-peak
                        qrs_start_ts = max(self._start_sec, ts - 0.06)
                        qrs_end_ts   = min(end_sec,          ts + 0.06)
                        s_idx = max(0,          int((qrs_start_ts - self._start_sec) * self._fs))
                        e_idx = min(len(d) - 1, int((qrs_end_ts   - self._start_sec) * self._fs))
                        if s_idx < e_idx:
                            colored_intervals.append((s_idx, e_idx, color))

            except Exception as _exc:
                pass   # Never crash paint — coloring is decorative

        # PVC / PAC beats (ectopic_beats_detector, set by Full Disclosure):
        # QRS + T wave in the ectopic colour. A beat the user labelled by hand
        # (is_manual, within 150 ms -- the detector times a beat at its QRS
        # centre) keeps the manual marking instead.
        ectopic_marks = [] if self._disable_all_coloring else list(getattr(self, '_ectopic_marks', None) or [])
        ectopic_palette = ECTOPIC_MARK_COLORS[
            'graph' if 'graph' in (getattr(self, '_theme_mode', 'dark'), getattr(self, '_display_theme_mode', 'dark'))
            else 'dark']
        if ectopic_marks:
            manual_ts = [float(b.get('timestamp', 0.0) or 0.0) for b in (getattr(self, '_beat_annotations', None) or [])
                         if isinstance(b, dict) and b.get('is_manual', False)]
            shown_marks = []
            for m_start, m_end, m_t, m_code in ectopic_marks:
                if m_code not in ectopic_palette or any(abs(m_t - mt) <= 0.15 for mt in manual_ts):
                    continue
                s_idx = max(0, int((m_start - self._start_sec) * self._fs))
                e_idx = min(len(d) - 1, int((m_end - self._start_sec) * self._fs))
                if s_idx < e_idx:
                    colored_intervals.append((s_idx, e_idx, ectopic_palette[m_code]))
                shown_marks.append((m_t, m_code))
            ectopic_marks = shown_marks

        if not self._disable_all_coloring:
            for start_idx, end_idx in getattr(self, '_artifact_wiggle', []):
                colored_intervals.append((start_idx, end_idx, AUTO_ARTIFACT_COLOR))

        colored_intervals.sort(key=lambda x: x[0])
        
        painter.setRenderHint(QPainter.Antialiasing, True)
        default_pen = QPen(QColor(self._color))
        default_pen.setWidthF(self._pen_width)
        default_pen.setCapStyle(Qt.RoundCap)
        default_pen.setJoinStyle(Qt.RoundJoin)

        n = len(d)
        # Vectorized coordinate computation (numpy) instead of a per-sample Python loop.
        xs = np.arange(n, dtype=np.float64) * x_scale
        # Leave a small vertical margin.  At higher gain the transformed
        # signal can approach the canvas limits; drawing directly against the
        # edge makes peaks appear clipped or touch the next full-disclosure
        # lead row.
        plot_top = 4.0
        plot_h = max(1.0, float(h) - 8.0)
        ys = plot_top + plot_h - (d - mn) / rng * plot_h

        # Build the whole trace as a single QPainterPath and draw it in one call.
        # This replaces issuing one drawLine() call per sample (extremely slow for
        # large windows like 1 Min / 2 Min, and the main cause of scrollbar-drag lag),
        # cutting per-frame Qt paint calls from O(n) down to O(1) + a handful for
        # colored arrhythmia/annotation sub-segments.
        # The path takes at most two samples per pixel column (_trace_points:
        # the column's lowest and highest, in time order), which draws the
        # same pixels as every sample would -- a 10 s strip has 3 samples per
        # column, a 2 Min strip 37, and the 60,000 lineTo calls of one 2 Min
        # frame were ~30 ms of it. xs / ys stay full length: the coloured
        # sub-segments and the marks below index them by sample.
        # This lead's electrode artifact (LeadArtifactMarks, set by Full
        # Disclosure via apply_lead_artifact_marks) is drawn as part of the
        # trace, in the Artifact colour at the trace's own width, and the
        # trace is drawn around it -- one stretch can be the whole strip on
        # several leads: over the trace at the marks' wider pen it took a
        # 10 s drag step from 29 to 75 ms median, and at the trace's width
        # on top of it the colour blended into the trace's (2026-12-16).
        # The trace's points are thinned once (_trace_keep) and cut into
        # pieces that share their end points. The marks below still go on
        # top (a PVC inside it keeps its colour).
        art_spans = []
        if not self._disable_all_coloring:
            for t0, t1 in sorted(getattr(self, '_lead_artifact_sec', None) or []):
                start_idx = max(0, int((t0 - self._start_sec) * self._fs))
                end_idx = min(n - 1, int((t1 - self._start_sec) * self._fs))
                if end_idx <= start_idx:
                    continue
                if art_spans and start_idx <= art_spans[-1][1]:
                    art_spans[-1][1] = max(art_spans[-1][1], end_idx)
                else:
                    art_spans.append([start_idx, end_idx])

        def _draw_points(pxs, pys):
            piece = _polyline(pxs, pys)
            if piece is not None:
                painter.drawPolyline(piece)
            else:
                piece_path = QPainterPath()
                piece_path.moveTo(pxs[0], pys[0])
                for xv, yv in zip(pxs[1:].tolist(), pys[1:].tolist()):
                    piece_path.lineTo(xv, yv)
                painter.drawPath(piece_path)

        painter.setPen(default_pen)
        if art_spans:
            keep = _trace_keep(xs, ys, w)
            if keep is None:
                keep = np.arange(n)
            txs, tys = xs[keep], ys[keep]
            pieces, done = [], 0          # (first, last point, artifact?) in the thinned trace
            for start_idx, end_idx in art_spans:
                ka = int(np.searchsorted(keep, start_idx, 'left'))
                kb = int(np.searchsorted(keep, end_idx, 'right')) - 1
                if kb <= ka:
                    continue              # narrower than one pixel column here
                if ka > done:
                    pieces.append((done, ka, False))
                pieces.append((ka, kb, True))
                done = kb
            if done < len(keep) - 1:
                pieces.append((done, len(keep) - 1, False))
            for i, j, is_art in pieces:
                if not is_art:
                    _draw_points(txs[i:j + 1], tys[i:j + 1])
            art_pen = QPen(QColor(AUTO_ARTIFACT_COLOR))
            art_pen.setWidthF(self._pen_width)
            art_pen.setCapStyle(Qt.RoundCap)
            art_pen.setJoinStyle(Qt.RoundJoin)
            painter.setPen(art_pen)
            for i, j, is_art in pieces:
                if is_art:
                    _draw_points(txs[i:j + 1], tys[i:j + 1])
        else:
            txs, tys = _trace_points(xs, ys, w)
            poly = _polyline(txs, tys)
            if poly is not None:
                painter.drawPolyline(poly)
            else:
                trace_path = QPainterPath()
                trace_path.moveTo(txs[0], tys[0])
                for xv, yv in zip(txs[1:].tolist(), tys[1:].tolist()):
                    trace_path.lineTo(xv, yv)
                painter.drawPath(trace_path)

        # Overlay colored sub-segments (arrhythmia regions / annotated beats) on top
        # of the base trace. Each goes through the same per-pixel-column points
        # and polyline as the base trace (_trace_points, _polyline): a 2 Min
        # strip with ~35 PVC / PAC marks drew ~9,000 samples one lineTo at a
        # time, 1.6 million calls and ~2.4 s over 20 drag frames of 9 strips
        # (2026-12-11, 10-54-52 at 11:23).
        for start_idx, end_idx, color in colored_intervals:
            start_idx = max(0, start_idx)
            end_idx = min(n - 1, end_idx)
            if end_idx <= start_idx:
                continue
            seg_pen = QPen(QColor(color))
            seg_pen.setWidthF(max(2.0, self._pen_width * 1.3))
            seg_pen.setCapStyle(Qt.RoundCap)
            seg_pen.setJoinStyle(Qt.RoundJoin)
            painter.setPen(seg_pen)
            sxs, sys_ = _trace_points(xs[start_idx:end_idx + 1], ys[start_idx:end_idx + 1], w)
            seg_poly = _polyline(sxs, sys_)
            if seg_poly is not None:
                painter.drawPolyline(seg_poly)
            else:
                seg_path = QPainterPath()
                seg_path.moveTo(sxs[0], sys_[0])
                for xv, yv in zip(sxs[1:].tolist(), sys_[1:].tolist()):
                    seg_path.lineTo(xv, yv)
                painter.drawPath(seg_path)

        # The "A" letters on lead I: the mains wiggle's and the electrode
        # artifact episodes' (on any lead, apply_lead_artifact_marks).
        artifact_wiggle = list(getattr(self, '_artifact_wiggle', []))
        for t0, t1 in getattr(self, '_lead_artifact_episodes_sec', None) or []:
            s_idx = max(0, int((t0 - self._start_sec) * self._fs))
            e_idx = min(n - 1, int((t1 - self._start_sec) * self._fs))
            if s_idx <= e_idx:
                artifact_wiggle.append((s_idx, e_idx))
        if artifact_wiggle and not self._disable_all_coloring and getattr(self, 'lead_name', '') == 'I':
            painter.save()
            mark_font = painter.font()
            mark_font.setBold(True)
            mark_font.setPointSize(10)
            painter.setFont(mark_font)
            painter.setPen(QColor(AUTO_ARTIFACT_COLOR))
            fm = painter.fontMetrics()
            # One "A" per wiggle / episode: pieces split by a QRS (< 0.5 s
            # apart) share it, and so do a wiggle and an episode that meet.
            groups = []
            for start_idx, end_idx in sorted(artifact_wiggle):
                if groups and start_idx - groups[-1][1] < int(0.5 * self._fs):
                    groups[-1][1] = max(groups[-1][1], end_idx)
                else:
                    groups.append([start_idx, end_idx])
            for start_idx, end_idx in groups:
                mid = min((start_idx + end_idx) // 2, n - 1)
                painter.drawText(int(xs[mid] - fm.horizontalAdvance("A") / 2), fm.ascent(), "A")
            painter.restore()

        # "V" / "S" above each coloured PVC / PAC beat, on lead I only (like
        # the Artifact "A"), in the beat's colour, with the beat's system time
        # (HH:MM:SS, as the bottom label shows it) just right of the letter in
        # a smaller font. Beats too close for that (the 1 / 2 Min views) share
        # one time, their first beat's, after the last letter; a time that
        # would still run into the next letter is left out. Letters are always
        # drawn. Baseline ECTOPIC_LABEL_BASELINE: below the
        # segment band's name / start / end time (Full Disclosure overlay,
        # baseline 20 px from its top, ~15 px into this strip -- at the top
        # they ran into each other) and above the HR / RR numbers (top ~31 px).
        if ectopic_marks and getattr(self, 'lead_name', '') == 'I':
            from datetime import datetime
            painter.save()
            mark_font = painter.font()
            mark_font.setBold(True)
            mark_font.setPointSize(10)
            time_font = painter.font()
            time_font.setBold(False)
            time_font.setPointSize(8)
            painter.setFont(time_font)
            time_fm = painter.fontMetrics()
            painter.setFont(mark_font)
            fm = painter.fontMetrics()
            reader_start = self._get_reader_start_time()
            strip_end = self._start_sec + n / float(self._fs or 500)
            shown = sorted((m_t, m_code) for m_t, m_code in ectopic_marks if self._start_sec <= m_t <= strip_end)
            letter_x = [int(xs[min(max(int((m_t - self._start_sec) * self._fs), 0), n - 1)]
                            - fm.horizontalAdvance(m_code) / 2) for m_t, m_code in shown]
            # Beats too close for a time between their letters (a couplet in
            # the 1 / 2 Min views) form one group: its letters, then the time
            # of its first beat -- as the bottom label times a couplet / run.
            time_w = time_fm.horizontalAdvance('00:00:00')
            groups = []
            for k in range(len(shown)):
                if groups:
                    j = groups[-1][-1]
                    if letter_x[j] + fm.horizontalAdvance(shown[j][1]) + 3 + time_w > letter_x[k] - 4:
                        groups[-1].append(k)
                        continue
                groups.append([k])
            for g, group in enumerate(groups):
                painter.setFont(mark_font)
                for k in group:
                    painter.setPen(QColor(ectopic_palette[shown[k][1]]))
                    painter.drawText(letter_x[k], ECTOPIC_LABEL_BASELINE, shown[k][1])
                if reader_start:
                    first_t, first_code = shown[group[0]]
                    last = group[-1]
                    txt = datetime.fromtimestamp(reader_start + first_t).strftime('%H:%M:%S')
                    tx = letter_x[last] + fm.horizontalAdvance(shown[last][1]) + 3
                    limit = letter_x[groups[g + 1][0]] - 4 if g + 1 < len(groups) else w
                    if tx + time_fm.horizontalAdvance(txt) <= limit:
                        painter.setPen(QColor(ectopic_palette[first_code]))
                        painter.setFont(time_font)
                        painter.drawText(tx, ECTOPIC_LABEL_BASELINE, txt)
            painter.restore()

        # --- Draw Auto-Detected Arrhythmia Labels ---
        # (REMOVED: Floating overlay labels have been migrated to the ArrhythmiaBadgeBar at the bottom of the window)


            
        # --- Draw Clinical Beat Annotations ---
        lead_name = getattr(self, 'lead_name', '')
        show_vertical_lines = getattr(self, '_show_vertical_lines', True)
        
        detected_peaks = []
        annotated_beats = {}  # Map timestamp to beat annotation dictionary
        end_sec = self._start_sec + (len(d) / self._fs) if len(d) > 0 else self._start_sec
        
        # First, get annotated beats from annotations if available
        if hasattr(self, '_beat_annotations') and self._beat_annotations:
            for beat in self._beat_annotations:
                ts = beat['timestamp']
                if self._start_sec <= ts <= end_sec:
                    annotated_beats[ts] = beat
        
        if lead_name == 'I' and show_vertical_lines:
            # Only redo R-peak detection when the underlying data has actually
            # changed (id(self._data) changes every time set_data() gets new
            # samples). Otherwise reuse the last result â€” a plain repaint
            # (resize, overlay refresh, etc.) should not re-run scipy.find_peaks
            # over the whole window again.
            data_key = id(self._data)
            preview_source = getattr(self, '_beat_time_source', None) if getattr(self, '_fast_preview', False) else None
            if getattr(self, '_peak_cache_key', None) == data_key and getattr(self, '_peak_cache_start_sec', None) == self._start_sec:
                detected_peaks = self._detected_peaks_cache
                organized_map = getattr(self, '_peak_organized_cache', {})
            elif preview_source is not None:
                # A scroll frame between two full ones (set_data fast_preview,
                # Full Disclosure scrubbing): no Pan-Tompkins + measure_beat
                # on this slice (~80 ms of a frame, 2026-12-10). The vertical
                # lines take the fixed-chunk beats the RR / HR numbers use
                # anyway (StableBeatTimes); every beat counts as organized
                # here, so a number inside a chaotic stretch can show until
                # the next full frame, which judges the slice itself (the
                # release of the scrollbar always is one).
                organized_map = {}
                try:
                    detected_peaks = list(preview_source.peaks_between(self._start_sec, end_sec))
                except Exception as e:
                    print(f"[ECGStripCanvas] preview beat times error: {e}")
                    detected_peaks = []
                parent = self.parent()
                while parent is not None:
                    if hasattr(parent, '_detected_r_peaks'):
                        parent._detected_r_peaks = detected_peaks
                        parent._r_peak_start_sec = self._start_sec
                        parent._r_peak_data_len = len(d)
                        break
                    parent = parent.parent()
                self._detected_peaks_cache = detected_peaks
                self._peak_cache_key = data_key
                self._peak_cache_start_sec = self._start_sec
                self._peak_organized_cache = organized_map
            else:
                organized_map = {}
                # Detect R-peaks using the full Pan-Tompkins algorithm
                # (same function used by heart_rate.py and comprehensive_analysis.py)
                if len(d) > 50:
                    try:
                        try:
                            from ecg.pan_tompkins import pan_tompkins
                        except ImportError:
                            from ...pan_tompkins import pan_tompkins

                        signal = np.asarray(d, dtype=float)
                        lead_i_ptp = float(np.ptp(signal)) if signal.size else 0.0
                        peak_indices = pan_tompkins(signal, fs=self._fs)

                        # If Lead I has low voltage or missed beats, check companion rhythm leads (Lead II, V5, V6, V4)
                        alt_canvases = []
                        win = self.window()
                        if hasattr(win, '_canvases') and win._canvases:
                            alt_canvases = win._canvases
                        else:
                            p = self.parent()
                            while p is not None:
                                if hasattr(p, '_canvases') and p._canvases:
                                    alt_canvases = p._canvases
                                    break
                                p = p.parent()

                        best_indices = peak_indices
                        best_count = len(peak_indices)
                        
                        for c in alt_canvases:
                            if c != self and getattr(c, 'lead_name', '') in ('II', 'V5', 'V6', 'V4', 'V3', 'V2', 'aVF'):
                                alt_d = getattr(c, '_data', None)
                                if alt_d is not None and len(alt_d) == len(d):
                                    alt_sig = np.asarray(alt_d, dtype=float)
                                    alt_ptp = float(np.ptp(alt_sig)) if alt_sig.size else 0.0
                                    if alt_ptp > lead_i_ptp * 1.3 or best_count <= 2:
                                        alt_peaks = pan_tompkins(alt_sig, fs=self._fs)
                                        if len(alt_peaks) > best_count:
                                            best_indices = alt_peaks
                                            best_count = len(alt_peaks)

                        peak_indices = best_indices

                        # Convert peak indices to timestamps
                        for peak_idx in peak_indices:
                            ts = self._start_sec + (int(peak_idx) / self._fs)
                            detected_peaks.append(ts)

                        if len(detected_peaks) == 0 and hasattr(self, '_beat_annotations') and self._beat_annotations:
                            for b in self._beat_annotations:
                                b_ts = float(b.get('timestamp', 0.0))
                                if self._start_sec <= b_ts <= end_sec:
                                    detected_peaks.append(b_ts)
                            detected_peaks.sort()

                        # Whether a peak's own QRS is "organized" is judged
                        # here per-beat, via measure_beat()'s isoelectric-
                        # boundary search (the same check the VFib detector
                        # itself uses). A single-beat version of this check
                        # was tried and removed before: that search assumes
                        # the baseline goes genuinely quiet between beats,
                        # which is true for sinus rhythm and for VFib's own
                        # chaos, but NOT for Atrial Flutter/Fibrillation --
                        # those have continuous sawtooth/fibrillatory
                        # baseline activity between otherwise completely
                        # normal QRS complexes, so the search failed on an
                        # essentially-random subset of genuinely fine beats
                        # and blanked their numbers one at a time.
                        #
                        # Requiring BOTH ends of an interval to fail avoids
                        # that: an isolated, random single-beat miss (the
                        # Flutter/AFib failure mode above) almost never also
                        # catches its very next neighbor, so those beats keep
                        # their numbers. A genuinely chaotic, no-clean-QRS
                        # stretch (plain noise/lead artifact, not a real
                        # rhythm) fails on nearly every beat in a row, so
                        # consecutive pairs both failing is common there --
                        # exactly the case this is meant to catch (see
                        # the RR/HR label loop below, which skips an
                        # interval only when both its beats are unresolved).
                        try:
                            try:
                                from ecg.arrhythmia_detector import measure_beat as _measure_beat
                            except ImportError:
                                from ...arrhythmia_detector import measure_beat as _measure_beat
                            signal_for_beats = np.asarray(d, dtype=float)
                            for ts in detected_peaks:
                                idx = int(round((ts - self._start_sec) * self._fs))
                                if 0 <= idx < len(signal_for_beats):
                                    beat = _measure_beat(signal_for_beats, idx, self._fs)
                                    organized_map[ts] = bool(beat and beat.get('qrs_bounds_resolved'))
                        except Exception:
                            organized_map = {}

                        # Store detected peaks in parent panel for cross-lead vertical lines
                        parent = self.parent()
                        while parent is not None:
                            if hasattr(parent, '_detected_r_peaks'):
                                parent._detected_r_peaks = detected_peaks
                                parent._r_peak_start_sec = self._start_sec
                                parent._r_peak_data_len = len(d)
                                break
                            parent = parent.parent()
                            
                    except Exception as e:
                        print(f"[ECGStripCanvas] R-peak detection error: {e}")

                self._detected_peaks_cache = detected_peaks
                self._peak_cache_key = data_key
                self._peak_cache_start_sec = self._start_sec
                self._peak_organized_cache = organized_map

            # The RR / HR numbers use the scroll-independent beat times when
            # a source is set (see StableBeatTimes); `detected_peaks` itself,
            # and everything else that reads it, stays as detected on this
            # slice. No beats from the source (or an error): the slice's own.
            label_peaks = detected_peaks
            beat_source = getattr(self, '_beat_time_source', None)
            if beat_source is not None:
                try:
                    stable_peaks = beat_source.peaks_between(self._start_sec, end_sec)
                    if stable_peaks:
                        label_peaks = stable_peaks
                except Exception as e:
                    print(f"[ECGStripCanvas] stable beat times error: {e}")

            # Calculate and store RR intervals from detected peaks (always keep for internal use)
            if label_peaks:
                self._rr_intervals = []
                for i in range(len(label_peaks) - 1):
                    curr_ts = label_peaks[i]
                    next_ts = label_peaks[i + 1]
                    rr_ms = (next_ts - curr_ts) * 1000.0

                    # A genuinely chaotic/VFib-like stretch must never leak a
                    # stray RR/HR number, even scrolled to by hand -- a
                    # strict "both ends of just this one interval failed"
                    # check (tried first) still let the rare resolved-by-
                    # chance beat through. Looking at a small NEIGHBORHOOD
                    # of beats instead (this interval's own two ends plus
                    # two beats on each side) and requiring a majority of
                    # them to be unresolved closes that gap: one lucky
                    # resolved beat sitting inside mostly-chaotic neighbors
                    # still gets suppressed. Confirmed directly against this
                    # module's own test recordings: this reaches 100%
                    # suppression through an 8-beat VFib stretch (vs. 7/8
                    # for the stricter pairwise check) while still leaving
                    # EVERY beat in Flutter/AFib/AV-Block/Tachycardia/NSR
                    # test windows alone (0 false suppressions in each).
                    lo = max(0, i - 2)
                    hi = min(len(label_peaks), i + 2 + 2)
                    neighborhood = [organized_map.get(label_peaks[j], True) for j in range(lo, hi)]
                    unresolved_fraction = (len(neighborhood) - sum(neighborhood)) / max(1, len(neighborhood))
                    no_clean_qrs = len(neighborhood) >= 3 and unresolved_fraction > 0.5

                    self._rr_intervals.append({
                        'no_clean_qrs': no_clean_qrs,
                        'start_ts': curr_ts,
                        'end_ts': next_ts,
                        'rr_ms': rr_ms,
                        'start_label': 'N',
                        'end_label': 'N',
                    })

        # Draw beat labels ONLY for:
        #   1. Explicitly annotated beats (from _beat_annotations) with non-N labels (manual marks)
        #   2. Detected peaks that fall inside an active arrhythmia structured event (non-N)
        # Default auto-detected N labels are intentionally suppressed in Full Disclosure view.
        if self._show_annotations:
            try:
                from ecg.holter.holter_summary_calc import get_template_beats_for_badges
                
                # Use beat annotations (which includes all beats in window) and structured events
                window_beats = list(getattr(self, '_beat_annotations', []))
                window_events = getattr(self, '_structured_events', [])
                
                # If _beat_annotations is empty, construct beat objects from Pan-Tompkins detected peaks
                # so that Stage 4, 5 & 7 badge logic can run reclassification and generate badges
                if not window_beats and getattr(self, '_detected_peaks_cache', None):
                    peaks = self._detected_peaks_cache
                    for i, ts in enumerate(peaks):
                        rr_ms = (peaks[i] - peaks[i-1]) * 1000.0 if i > 0 else 800.0
                        s_idx = max(0, int((ts - self._start_sec - 0.3) * self._fs))
                        e_idx = min(len(d), int((ts - self._start_sec + 0.3) * self._fs))
                        seg = d[s_idx:e_idx] if s_idx < e_idx else None
                        window_beats.append({
                            'timestamp': ts,
                            'rr_ms': rr_ms,
                            'label': 'N',
                            'short_code': 'N',
                            'segment': seg,
                            'fs': self._fs
                        })
                
                # DEBUG: Print what we have
                if lead_name == 'I':  # Only print once per refresh
                    print(f"[BADGE DEBUG] Lead={lead_name}, window_beats={len(window_beats)}, window_events={len(window_events)}")
                
                # Keep automatic beat badges hidden in Full Disclosure.
                # Explicit manual badges are still added below.
                badges = []
                
                if lead_name == 'I':  # Only print once per refresh
                    print(f"[BADGE DEBUG] Generated {len(badges)} badges")
                    if badges:
                        for b in badges[:3]:  # Show first 3
                            print(f"  Badge: {b['name']} at {b['timestamp']:.2f}s, color={b['color']}")
                
                # Add explicitly manual annotations if not already there
                manual_badges = []
                for annot_ts, beat in annotated_beats.items():
                    if beat.get('is_manual', False) and beat.get('label', 'N') != 'N':
                        lbl = beat.get('label', 'N')
                        short_code = lbl
                        if '(' in lbl and ')' in lbl:
                            short_code = lbl.split('(')[1].split(')')[0]
                        # Only add if not already in badges at similar timestamp
                        if not any(abs(b['timestamp'] - annot_ts) < 0.1 for b in badges):
                            color = beat.get('color', '#FFFF00')
                            if not color or color == '#FFFF00': # fallback
                                 if short_code == 'V': color = "#FF3333"
                                 elif short_code == 'S': color = "#00FFFF"
                                 elif short_code in ['AF', 'P']: color = "#FF00FF"
                            manual_badges.append({
                                'timestamp': annot_ts,
                                'code': short_code,
                                'name': lbl,
                                'color': color
                            })
                
                all_badges = badges + manual_badges
                
                if all_badges:
                    start_time = self._get_reader_start_time()
                    from datetime import datetime
                    
                    for badge in all_badges:
                        ts = badge['timestamp']
                        if not (self._start_sec <= ts <= end_sec):
                            continue

                        color = badge.get('color', '#FFFFFF')
                        # Skip white labels (e.g. [TACHY] Normal) - only render colored arrhythmia badges
                        if color and color.upper() in ['#FFFFFF', '#FFF', 'WHITE']:
                            continue
                        
                        pct = (ts - self._start_sec) / (end_sec - self._start_sec) if (end_sec - self._start_sec) > 0 else 0.0
                        bx = int(pct * w)
                        
                        color = badge['color']
                        code_str = f"[{badge['code']}]"
                        name_str = badge['name']
                        time_str = datetime.fromtimestamp(start_time + ts).strftime('%H:%M:%S') if start_time else ""
                        
                        # Set up fonts
                        restore_font = painter.font()
                        font = painter.font()
                        font.setPixelSize(10)
                        font.setBold(True)
                        painter.setFont(font)
                        
                        fm = painter.fontMetrics()
                        code_w = fm.horizontalAdvance(code_str)
                        name_w = fm.horizontalAdvance(name_str)
                        
                        font.setBold(False)
                        painter.setFont(font)
                        fm_time = painter.fontMetrics()
                        time_w = fm_time.horizontalAdvance(time_str)
                        
                        padding = 4
                        spacing = 4
                        total_w = code_w + name_w + time_w + (spacing * 2) + (padding * 2)
                        total_h = fm.height() + padding * 2
                        
                        # Position badge slightly above the trace
                        rect_x = bx - total_w // 2
                        rect_y = 5
                        
                        # Draw pill background (transparent dark with cyan border)
                        painter.setPen(QPen(QColor(color), 1))
                        painter.setBrush(QColor(20, 20, 20, 200)) # Dark transparent
                        painter.drawRoundedRect(rect_x, rect_y, total_w, total_h, 4, 4)
                        
                        # Draw code (cyan, bold)
                        font.setBold(True)
                        painter.setFont(font)
                        curr_x = rect_x + padding
                        painter.setPen(QPen(QColor(color)))
                        painter.drawText(curr_x, rect_y + fm.ascent() + padding, code_str)
                        curr_x += code_w + spacing
                        
                        # Draw name (white, bold)
                        painter.setPen(QPen(QColor("#FFFFFF")))
                        painter.drawText(curr_x, rect_y + fm.ascent() + padding, name_str)
                        curr_x += name_w + spacing
                        
                        # Draw time (light blue, normal)
                        font.setBold(False)
                        painter.setFont(font)
                        painter.setPen(QPen(QColor("#A0C4E8")))
                        painter.drawText(curr_x, rect_y + fm.ascent() + padding, time_str)
                        
                        # Restore font
                        painter.setFont(restore_font)
            except Exception as e:
                print(f"[ECGStripCanvas] Error drawing beat badges: {e}")

        
        # --- Draw square boxes for selected beats (only on Lead I) ---
        # NOTE: Vertical lines are now drawn by VerticalLineOverlay to avoid gaps
        end_sec = self._start_sec + len(d) / self._fs
        
        # ONLY DRAW BOXES ON LEAD I
        if lead_name == 'I':
            # Check if we have multiple selected beats (drag selection)
            if hasattr(self, '_selected_beats') and self._selected_beats and len(self._selected_beats) > 0:
                # Draw boxes for all selected beats with their specific colors
                painter.setBrush(Qt.NoBrush)
                
                for beat_ts in self._selected_beats:
                    # Verify beat is actually in this canvas's visible range
                    if self._start_sec <= beat_ts <= end_sec:
                        pct = (beat_ts - self._start_sec) / (end_sec - self._start_sec) if (end_sec - self._start_sec) > 0 else 0.0
                        bx = int(pct * w)
                        
                        # Find the beat's color from annotations
                        beat_color = "#FFFF00"  # Default yellow
                        beat_label = "N"
                        if hasattr(self, '_beat_annotations'):
                            for beat in self._beat_annotations:
                                if abs(beat['timestamp'] - beat_ts) < 0.01:  # Match timestamp
                                    beat_color = beat.get('color', "#FFFF00")
                                    beat_label = beat.get('label', 'N')
                                    break
                        
                        # Box removed â€” label + time text is sufficient visual indicator
                        # Label text is already drawn by the main R-peak loop
            
            # Otherwise, draw single beat selection
            elif self._clicked_beat_timestamp is not None:
                if self._start_sec <= self._clicked_beat_timestamp <= end_sec:
                    pct = (self._clicked_beat_timestamp - self._start_sec) / (end_sec - self._start_sec) if (end_sec - self._start_sec) > 0 else 0.0
                    bx = int(pct * w)
                    
                    # Find the beat's color from annotations
                    beat_color = "#FFFF00"  # Default yellow
                    beat_label = "N"
                    if hasattr(self, '_beat_annotations'):
                        for beat in self._beat_annotations:
                            if abs(beat['timestamp'] - self._clicked_beat_timestamp) < 0.01:
                                beat_color = beat.get('color', "#FFFF00")
                                beat_label = beat.get('label', 'N')
                                break
                    
                    # Box removed â€” label + time text is sufficient visual indicator
        
        # --- Draw N-N (R-R) Interval Labels ONLY on Lead I ---
        if lead_name == 'I' and hasattr(self, '_rr_intervals') and self._rr_intervals and self._show_annotations and getattr(self, '_show_rr_numbers', True):  # Only show if annotations & rr numbers enabled
            font = painter.font()
            font.setPixelSize(11)
            font.setBold(False)
            painter.setFont(font)

            end_sec = self._start_sec + len(d) / self._fs

            # VFib has no organized QRS, so the "R-R interval" Pan-Tompkins
            # measures across it is noise, not a real beat-to-beat gap --
            # showing a number there misleads a reviewer into reading it as
            # a genuine interval. Suppress any RR label whose interval falls
            # inside an auto-detected VFib region. VT has organized,
            # measurable ventricular complexes, so its RR/HR labels remain
            # visible. This is
            # a window-level, rhythm-label check, not a per-beat signal
            # check -- a per-beat isoelectric-baseline check was tried and
            # removed, since it also misfired on Atrial Flutter/Fibrillation
            # (continuous sawtooth/fibrillatory baseline between otherwise
            # normal QRS complexes), blanking numbers on a random-looking
            # subset of perfectly fine beats there.
            vfib_regions = []
            for ev in getattr(self, '_structured_events', []) or []:
                # Auto-detected VFib regions can arrive tagged with any
                # of several source strings depending on which pipeline wrote
                # them -- 'auto'/'arrhythmia' from the live auto-segment
                # detector, 'analysis'/'classified' from the recording-time
                # chunk classifier loaded via replay_engine's layered store.
                # Only manual annotations should be excluded here.
                source = str(ev.get('source', '')).lower()
                if 'manual' in source:
                    continue
                ev_lbl = str(ev.get('label', ev.get('type', '')) or '').lower()
                if 'ventricular fibrillation' in ev_lbl or 'vfib' in ev_lbl:
                    v_start = float(ev.get('timestamp', 0.0) or 0.0)
                    v_end = float(ev.get('end_timestamp', ev.get('end_ts', v_start)) or v_start)
                    if v_end > v_start:
                        vfib_regions.append((v_start, v_end))
            # VFib spans Full Disclosure got from its own background
            # detection run: hide the numbers there whether or not "Auto
            # Arrhythmia Detection" was pressed (its events above only exist
            # once it was).
            vfib_regions.extend(getattr(self, '_vfib_label_spans', None) or [])

            def _in_vfib_region(a, b):
                return any(a <= v_end and b >= v_start for v_start, v_end in vfib_regions)

            # Asystole is a flatline: no beats, so no RR/HR either. Any
            # "interval" touching an Asystole span is Pan-Tompkins picking
            # peaks out of a flat line (seen: 109/549, 44/1374 ... drawn over
            # a 130 s all-lead flatline). Spans come from Full Disclosure's
            # own Asystole detector (_asystole_segments), set on every canvas.
            asystole_spans = getattr(self, '_asystole_spans', None) or []

            def _in_asystole_span(a, b):
                return any(a < a_end and b > a_start for a_start, a_end in asystole_spans)

            for interval in self._rr_intervals:
                start_ts = interval['start_ts']
                end_ts = interval['end_ts']
                rr_ms = interval['rr_ms']

                if vfib_regions and _in_vfib_region(start_ts, end_ts):
                    continue
                if asystole_spans and _in_asystole_span(start_ts, end_ts):
                    continue

                # Check if interval is within visible window
                if (self._start_sec <= start_ts <= end_sec) or (self._start_sec <= end_ts <= end_sec):
                    # Calculate x coordinates for start and end
                    start_pct = (start_ts - self._start_sec) / (end_sec - self._start_sec) if (end_sec - self._start_sec) > 0 else 0.0
                    end_pct = (end_ts - self._start_sec) / (end_sec - self._start_sec) if (end_sec - self._start_sec) > 0 else 0.0
                    
                    start_x = int(start_pct * w)
                    end_x = int(end_pct * w)
                    mid_x = (start_x + end_x) // 2
                    
                    # Draw HR (derived from this specific R-R gap) just under
                    # the time-axis labels, and the R-R interval value itself
                    # just below that -- one HR number per interval, not a
                    # single window-wide average. They are black on the
                    # light full-disc graph background and remain white on
                    # the dark canvas; the HR
                    # text is centered directly over the RR text below it
                    # rather than sharing its left edge, since the two
                    # strings are rarely the same width (e.g. "81" over
                    # "737").
                    interval_text = f"{int(rr_ms)}"
                    hr_bpm = 60000.0 / rr_ms if rr_ms > 0 else 0.0
                    hr_text = f"{int(round(hr_bpm))}"

                    fm = painter.fontMetrics()
                    rr_w = fm.horizontalAdvance(interval_text)
                    hr_w = fm.horizontalAdvance(hr_text)
                    rr_x = mid_x - rr_w // 2
                    hr_x = mid_x - hr_w // 2

                    # Full-disc graph mode uses the light ECG paper background;
                    # keep the original white labels on the dark canvas.
                    label_color = "#000000" if self._display_theme_mode == "graph" else "#FFFFFF"
                    painter.setPen(QPen(QColor(label_color)))
                    painter.drawText(hr_x, 40, hr_text)
                    painter.drawText(rr_x, 54, interval_text)
                    
        if self._mode == TOOL_RULER:
            # Draw persistent ruler (start point stays after measurement)
            if self._ruler_start is not None:
                # The trace may occupy only part of the canvas at some paper
                # speeds.  Do not let the measurement box extend into the
                # unused area beyond the plotted waveform.
                plot_right = min(w - 1, int(round(max(0, len(d) - 1) * x_scale)))
                ruler_start = self._clamp_measurement_point(self._ruler_start, plot_right)
                ruler_end = self._clamp_measurement_point(self._ruler_end, plot_right)
                ruler_hover = self._clamp_measurement_point(self._hover_pos, plot_right)
                rpen = QPen(QColor("#00FFFF"), 2)
                painter.setPen(rpen)
                # Draw line from start point to end point (or hover if end not set yet)
                end_point = ruler_end if ruler_end is not None else (ruler_hover if ruler_hover else ruler_start)
                
                if self._ruler_end is not None:
                    # Final measurement: box with time/BPM on the horizontal
                    # axis and amplitude on the vertical axis.
                    x1 = min(ruler_start.x(), ruler_end.x())
                    x2 = max(ruler_start.x(), ruler_end.x())
                    y1 = min(ruler_start.y(), ruler_end.y())
                    y2 = max(ruler_start.y(), ruler_end.y())
                    painter.drawRect(x1, y1, max(1, x2 - x1), max(1, y2 - y1))
                    dx = x2 - x1
                    dy = y2 - y1
                    ms = interval_ms_from_pixels(dx, max(1, w), len(d), self._fs)
                    bpm = 60000 / ms if ms > 0 else 0
                    dy_mv = amplitude_mv_from_pixels(dy, max(1, h), rng, ADC_TO_MV)
                    dy_uv = dy_mv * 1000.0
                    painter.setPen(QPen(QColor("#FFFF00")))
                    # Keep labels inside the box so they remain visible on
                    # every lead row and never get clipped by a canvas edge.
                    painter.drawText(x1 + 5, 14, f"{dy_uv:.0f} µV")
                    painter.drawText(max(x1 + 5, x1 + (dx // 2) - 35), h - 4, f"{bpm:.0f} bpm")
                elif self._hover_pos is not None:
                    # Preview rectangle while dragging/hovering.
                    pen_preview = QPen(QColor("#00FFFF"), 2, Qt.DashLine)
                    painter.setPen(pen_preview)
                    x1 = min(ruler_start.x(), ruler_hover.x())
                    x2 = max(ruler_start.x(), ruler_hover.x())
                    y1 = min(ruler_start.y(), ruler_hover.y())
                    y2 = max(ruler_start.y(), ruler_hover.y())
                    painter.drawRect(x1, y1, max(1, x2 - x1), max(1, y2 - y1))
                    dx = x2 - x1
                    dy = y2 - y1
                    ms = interval_ms_from_pixels(dx, max(1, w), len(d), self._fs)
                    bpm = 60000 / ms if ms > 0 else 0
                    dy_mv = amplitude_mv_from_pixels(dy, max(1, h), rng, ADC_TO_MV)
                    dy_uv = dy_mv * 1000.0
                    painter.setPen(QPen(QColor("#FFFF00")))
                    painter.drawText(x1 + 5, 14, f"{dy_uv:.0f} µV")
                    painter.drawText(max(x1 + 5, x1 + (dx // 2) - 35), h - 4, f"{bpm:.0f} bpm")
        elif self._mode == TOOL_CALIPER:

            if self._caliper_line1 is not None:
                ppen = QPen(QColor("#FFFF00"), 1)
                painter.setPen(ppen)
                
                line_y = max(12, min(h - 12, int(self._caliper_y if self._caliper_y is not None else h / 2)))
                if self._caliper_line2 is not None:
                    x1 = min(self._caliper_line1, self._caliper_line2)
                    x2 = max(self._caliper_line1, self._caliper_line2)
                    painter.drawLine(x1, line_y, x2, line_y)
                    painter.drawLine(x1, line_y - 5, x1, line_y + 5)
                    painter.drawLine(x2, line_y - 5, x2, line_y + 5)
                    dx = x2 - x1
                    ms = interval_ms_from_pixels(dx, max(1, w), len(d), self._fs)
                    painter.drawText(x1 + dx // 2 - 55, max(12, line_y - 7), caliper_label(ms))
                elif self._hover_pos is not None:
                    pen_preview = QPen(QColor("#FFFF00"), 1, Qt.DashLine)
                    painter.setPen(pen_preview)
                    hover_x = self._hover_pos.x()
                    x1 = min(self._caliper_line1, hover_x)
                    x2 = max(self._caliper_line1, hover_x)
                    painter.drawLine(x1, line_y, x2, line_y)
                    dx = abs(hover_x - self._caliper_line1)
                    ms = interval_ms_from_pixels(dx, max(1, w), len(d), self._fs)
                    painter.setPen(QPen(QColor("#FFFF00")))
                    painter.drawText(x1 + dx // 2 - 55, max(12, line_y - 7), caliper_label(ms))
        elif self._mode == TOOL_MAGNIFY:
            host = self._find_magnifier_host()
            if host is not None and hasattr(host, "_magnifier_overlay"):
                painter.end()
                return
            focus_pos = self._magnify_pos if self._magnify_locked else self._hover_pos
            if focus_pos is None:
                painter.end()
                return
            hover_x = max(0, min(focus_pos.x(), w - 1))
            hover_y = max(0, min(focus_pos.y(), h - 1))
            src_center = self._x_to_index(hover_x, w, len(d))
            span = max(12, int(len(d) / max(2.0, self._speed / 12.5) / max(2, getattr(self.parent(), "_curr_length_idx", 1) + 2)))
            half = max(8, int(span / max(2, self._gain * 1.5)))
            i0 = max(0, src_center - half)
            i1 = min(len(d), src_center + half)
            sub = d[i0:i1]

            panel_w = min(320, max(220, int(w * 0.34)))
            panel_h = min(180, max(120, int(h * 0.72)))
            panel_x = min(w - panel_w - 10, hover_x + 24)
            panel_y = max(8, hover_y - panel_h - 18)
            if panel_x < 8:
                panel_x = 8
            if panel_y < 8:
                panel_y = min(h - panel_h - 8, hover_y + 18)

            panel_rect = QRect(panel_x, panel_y, panel_w, panel_h)
            inner = panel_rect.adjusted(10, 10, -10, -10)

            painter.setBrush(QColor(8, 8, 8, 235))
            painter.setPen(QPen(QColor(COL_YELLOW), 3))
            painter.drawRoundedRect(panel_rect, 12, 12)

            painter.setPen(QPen(QColor(COL_GRID_MINOR), 1))
            for frac in (0.25, 0.5, 0.75):
                gx = int(inner.left() + inner.width() * frac)
                gy = int(inner.top() + inner.height() * frac)
                painter.drawLine(gx, inner.top(), gx, inner.bottom())
                painter.drawLine(inner.left(), gy, inner.right(), gy)

            if len(sub) > 1:
                sub_min = float(np.min(sub))
                sub_max = float(np.max(sub))
                
                # Symmetrically frame the magnifier around the local median baseline
                # This prevents asymmetrical waves from pushing the baseline to the bottom/top edge
                base_val = float(np.median(sub))
                max_dev = max(abs(sub_max - base_val), abs(sub_min - base_val))
                pad = max(20.0, max_dev * 0.35)
                view_min = base_val - max_dev - pad
                view_max = base_val + max_dev + pad
                view_rng = max(1.0, view_max - view_min)

                path_pen = QPen(QColor(self._color))
                path_pen.setWidthF(2.0)
                painter.setPen(path_pen)
                x_scale_sub = inner.width() / max(1, len(sub) - 1)
                prev = None
                for i in range(len(sub)):
                    xx = inner.left() + i * x_scale_sub
                    yy = inner.bottom() - ((sub[i] - view_min) / view_rng) * inner.height()
                    if prev is not None:
                        painter.drawLine(QPointF(prev[0], prev[1]), QPointF(xx, yy))
                    prev = (xx, yy)

                focus_x = int(inner.left() + ((src_center - i0) / max(1, len(sub) - 1)) * inner.width())
                focus_y = int(inner.bottom() - ((d[src_center] - view_min) / view_rng) * inner.height())
                painter.setPen(QPen(QColor("#ffffff"), 1))
                painter.drawLine(focus_x, inner.top(), focus_x, inner.bottom())
                painter.drawLine(inner.left(), focus_y, inner.right(), focus_y)

            painter.setPen(QPen(QColor(COL_WHITE)))
            painter.drawText(
                panel_rect.left() + 10,
                panel_rect.bottom() - 10,
                f"{getattr(self.parent(), '_curr_gain_idx', 1) + 2}x {'locked' if self._magnify_locked else 'hover'}"
            )

# 6c. MAGNIFIER OVERLAY
class MagnifierOverlay(QWidget):
    """Shared magnifier popup for the replay panel so zoom is never clipped by strip bounds.

    Full Disclosure (a host with _display_theme_mode), graph and dark mode:
    the clicked lead on its own calibrated ECG paper, the same on every
    screen and window size -- 1 mm = _LENS_PX_PER_MM px, 10 mm/mV x the
    strip's gain, the strip's paper speed in mm/s -- so at 10 mm/mV, 25 mm/s
    a small box (1 mm) is 0.1 mV x 40 ms and ST can be counted in boxes.
    Colours follow the mode (_LENS_COLORS). (The strips themselves are
    fitted to the window -- 4096 ADC per row height, 10 s per strip width --
    so boxes on the screen paper do not give mV / ms.) Other hosts: the
    lead's samples, auto-scaled to the lens."""

    _LENS_PX_PER_MM = 16.0
    _LENS_COLORS = {
        'graph': {'panel': "#FFFFFF", 'paper': "#FFE8EA", 'mm': "#EE9AA6", 'mm5': "#D9566A",
                  'trace': None, 'cross': (31, 78, 154, 170), 'border': "#990000",
                  'title': "#990000", 'hint': "#555555"},
        'dark': {'panel': "#000000", 'paper': "#000000", 'mm': "#1E3A26", 'mm5': "#2F7A45",
                 'trace': "#22FF44", 'cross': (255, 255, 255, 120), 'border': COL_YELLOW,
                 'title': "#FFFFFF", 'hint': "#BBBBBB"},
    }

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WA_NoSystemBackground, True)
        self.setAttribute(Qt.WA_TranslucentBackground, True)
        self._visible = False
        self._panel_rect = QRect()
        self._inner_rect = QRect()
        self._data = None
        self._focus_idx = 0
        self._focus_pos = QPoint(0, 0)
        self._gain = 1.0
        self._speed = 25.0
        self._fs = 500.0
        self._lead_name = ""
        self._source_widget = None
        self.hide()

    def set_focus(self, source_widget, payload: dict, focus_pos: QPoint):
        if payload is None or payload.get("data") is None:
            self.hide()
            return
        self._source_widget = source_widget
        self._data = np.asarray(payload.get("data"), dtype=float)
        self._gain = float(payload.get("gain", 1.0))
        self._speed = float(payload.get("speed", 25.0))
        self._fs = float(payload.get("fs", 500.0))
        self._lead_name = str(payload.get("lead_name", ""))
        self._focus_pos = QPoint(focus_pos)
        if self.parentWidget() is None:
            self.hide()
            return
        host = self.parentWidget()
        self.setGeometry(host.rect())
        self.raise_()
        self._visible = True
        self.show()
        self.update()

    def clear_focus(self, source_widget=None):
        if source_widget is not None and self._source_widget is not None and source_widget is not self._source_widget:
            return
        self._visible = False
        self._data = None
        self._source_widget = None
        self.hide()
        self.update()

    @staticmethod
    def _paper_lens_theme(host):
        """'graph' / 'dark' for a Full Disclosure host (its display theme),
        else None."""
        mode = getattr(host, '_display_theme_mode', None)
        if mode is None or getattr(host, '_canvas_frame', None) is None:
            return None
        return 'graph' if str(mode).lower() == 'graph' else 'dark'

    def _paint_paper_lens(self, host, theme):
        src = self._source_widget
        if not hasattr(src, '_get_display_signal'):
            return
        try:
            focus_host = src.mapTo(host, self._focus_pos)
            d, mn, rng = src._get_display_signal()
        except Exception:
            return
        if d.size < 2:
            return
        w, h = host.width(), host.height()
        panel_w = min(520, max(320, int(w * 0.38)))
        panel_h = min(420, max(220, int(h * 0.45)))
        hx, hy = focus_host.x(), focus_host.y()
        panel_x = hx + 24
        panel_y = hy - panel_h - 18
        if panel_x + panel_w > w - 8:
            panel_x = hx - panel_w - 24
        panel_x = max(8, panel_x)
        if panel_y < 8:
            panel_y = hy + 18
        if panel_y + panel_h > h - 8:
            panel_y = max(8, h - panel_h - 8)
        panel = QRect(panel_x, panel_y, panel_w, panel_h)
        inner = panel.adjusted(6, 24, -6, -6)
        self._panel_rect, self._inner_rect = panel, inner

        try:
            from ..ischemia_detection import _SCREEN_ADC_PER_MV as adc_per_mv
        except Exception:
            adc_per_mv = 1133.0
        mm = self._LENS_PX_PER_MM
        fs = float(getattr(src, '_fs', self._fs) or 500.0)
        speed = float(getattr(src, '_speed', self._speed) or 25.0)
        gain = float(getattr(src, '_gain', self._gain) or 1.0)
        px_per_sample = mm * speed / fs
        # d already carries the gain, so 10 mm per mV of d.
        px_per_unit = mm * 10.0 / adc_per_mv

        # Clicked point -> sample and display value, inverting the strip's own
        # mapping (ECGStripCanvas.paintEvent: x = i * w / (n - 1), 4 px margin).
        sw, sh = max(1, src.width()), max(1, src.height())
        fx_src = max(0, min(self._focus_pos.x(), sw - 1))
        fy_src = max(0, min(self._focus_pos.y(), sh - 1))
        ic = fx_src * (d.size - 1) / float(sw)
        plot_h = max(1.0, float(sh) - 8.0)
        vc = mn + (4.0 + plot_h - fy_src) / plot_h * rng
        cx, cy = inner.center().x(), inner.center().y()
        col = self._LENS_COLORS[theme]

        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor(col['panel']))
        painter.drawRoundedRect(panel, 10, 10)
        painter.save()
        painter.setBrush(Qt.NoBrush)
        painter.setClipRect(inner)
        painter.fillRect(inner, QColor(col['paper']))

        # Paper: 1 mm and 5 mm lines through the lens centre.
        pen_mm, pen_5mm = QPen(QColor(col['mm']), 1), QPen(QColor(col['mm5']), 1.6)
        nx = int(inner.width() / (2 * mm)) + 2
        ny = int(inner.height() / (2 * mm)) + 2
        for major in (False, True):
            painter.setPen(pen_5mm if major else pen_mm)
            for k in range(-nx, nx + 1):
                if (k % 5 == 0) == major:
                    painter.drawLine(QPointF(cx + k * mm, inner.top()), QPointF(cx + k * mm, inner.bottom()))
            for k in range(-ny, ny + 1):
                if (k % 5 == 0) == major:
                    painter.drawLine(QPointF(inner.left(), cy + k * mm), QPointF(inner.right(), cy + k * mm))

        # The clicked lead's trace on that paper.
        half = inner.width() / 2.0 / px_per_sample
        i0 = max(0, int(ic - half) - 1)
        i1 = min(d.size, int(ic + half) + 2)
        if i1 - i0 >= 2:
            path = QPainterPath()
            for i in range(i0, i1):
                lx = cx + (i - ic) * px_per_sample
                ly = cy - (d[i] - vc) * px_per_unit
                if i == i0:
                    path.moveTo(lx, ly)
                else:
                    path.lineTo(lx, ly)
            pen = QPen(QColor(col['trace'] or getattr(src, '_color', '#000000')))
            pen.setWidthF(2.0)
            pen.setCapStyle(Qt.RoundCap)
            pen.setJoinStyle(Qt.RoundJoin)
            painter.setPen(pen)
            painter.drawPath(path)
        painter.restore()

        # Crosshair on the clicked point.
        cross = QPen(QColor(*col['cross']), 1, Qt.DashLine)
        painter.setPen(cross)
        painter.drawLine(QPointF(cx, inner.top()), QPointF(cx, inner.bottom()))
        painter.drawLine(QPointF(inner.left(), cy), QPointF(inner.right(), cy))

        painter.setBrush(Qt.NoBrush)
        painter.setPen(QPen(QColor(col['border']), 3))
        painter.drawRoundedRect(panel, 10, 10)
        painter.setPen(QPen(QColor(col['title'])))
        font = painter.font()
        font.setBold(True)
        painter.setFont(font)
        painter.drawText(QRect(panel.left() + 10, panel.top() + 3, panel.width() - 20, 20),
                         Qt.AlignLeft | Qt.AlignVCenter,
                         f"{self._lead_name or 'Lead'}   small box 1 mm, large box 5 mm")
        font.setBold(False)
        painter.setFont(font)
        painter.setPen(QPen(QColor(col['hint'])))
        painter.drawText(QRect(panel.left() + 10, panel.top() + 3, panel.width() - 20, 20),
                         Qt.AlignRight | Qt.AlignVCenter, f"{10 * gain:g} mm/mV  {speed:g} mm/s")
        painter.end()

    def paintEvent(self, event):
        if not self._visible or self._data is None or self._source_widget is None:
            return
        d = np.asarray(self._data, dtype=float)
        if d.size < 2:
            return

        host = self.parentWidget()
        if host is None:
            return

        theme = self._paper_lens_theme(host)
        if theme is not None:
            self._paint_paper_lens(host, theme)
            return

        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)

        # Convert the focus point from source-widget coordinates into overlay coordinates.
        try:
            focus_pt = self._source_widget.mapTo(host, self._focus_pos)
        except Exception:
            focus_pt = self._focus_pos
        hover_x = max(0, min(int(focus_pt.x()), max(0, host.width() - 1)))
        hover_y = max(0, min(int(focus_pt.y()), max(0, host.height() - 1)))

        w, h = host.width(), host.height()
        source_w = max(1, int(self._source_widget.width()))
        local_x = max(0, min(int(self._focus_pos.x()), source_w - 1))
        src_center = int(round((local_x / float(max(1, source_w - 1))) * (len(d) - 1)))
        span = max(12, int(len(d) / max(2.0, self._speed / 12.5) / 2.0))
        half = max(8, int(span / max(2, self._gain * 1.5)))
        i0 = max(0, src_center - half)
        i1 = min(len(d), src_center + half)
        sub = d[i0:i1]
        if len(sub) < 2:
            painter.end()
            return

        panel_w = min(360, max(240, int(w * 0.34)))
        panel_h = min(220, max(140, int(h * 0.28)))
        panel_x = hover_x + 24
        panel_y = hover_y - panel_h - 18
        if panel_x + panel_w > w - 8:
            panel_x = hover_x - panel_w - 24
        if panel_x < 8:
            panel_x = 8
        if panel_y < 8:
            panel_y = hover_y + 18
        if panel_y + panel_h > h - 8:
            panel_y = max(8, h - panel_h - 8)
        self._panel_rect = QRect(panel_x, panel_y, panel_w, panel_h)
        self._inner_rect = self._panel_rect.adjusted(12, 12, -12, -12)

        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor(0, 0, 0, 220))
        painter.drawRoundedRect(self._panel_rect, 12, 12)
        painter.setBrush(Qt.NoBrush)
        painter.setPen(QPen(QColor(COL_YELLOW), 3))
        painter.drawRoundedRect(self._panel_rect, 12, 12)

        painter.setPen(QPen(QColor(COL_GRID_MINOR), 1))
        for frac in (0.25, 0.5, 0.75):
            gx = int(self._inner_rect.left() + self._inner_rect.width() * frac)
            gy = int(self._inner_rect.top() + self._inner_rect.height() * frac)
            painter.drawLine(gx, self._inner_rect.top(), gx, self._inner_rect.bottom())
            painter.drawLine(self._inner_rect.left(), gy, self._inner_rect.right(), gy)

        sub_min = float(np.min(sub))
        sub_max = float(np.max(sub))
        base_val = float(np.median(sub))
        max_dev = max(abs(sub_max - base_val), abs(sub_min - base_val))
        pad = max(20.0, max_dev * 0.35)
        view_min = base_val - max_dev - pad
        view_max = base_val + max_dev + pad
        view_rng = max(1.0, view_max - view_min)

        path_pen = QPen(QColor("#22FF44"))
        path_pen.setWidthF(2.0)
        painter.setPen(path_pen)
        x_scale_sub = self._inner_rect.width() / max(1, len(sub) - 1)
        prev = None
        for i in range(len(sub)):
            xx = self._inner_rect.left() + i * x_scale_sub
            yy = self._inner_rect.bottom() - ((sub[i] - view_min) / view_rng) * self._inner_rect.height()
            if prev is not None:
                painter.drawLine(QPointF(prev[0], prev[1]), QPointF(xx, yy))
            prev = (xx, yy)

        focus_x = int(self._inner_rect.left() + ((src_center - i0) / max(1, len(sub) - 1)) * self._inner_rect.width())
        focus_y = int(self._inner_rect.bottom() - ((d[src_center] - view_min) / view_rng) * self._inner_rect.height())
        painter.setPen(QPen(QColor("#ffffff"), 1))
        painter.drawLine(focus_x, self._inner_rect.top(), focus_x, self._inner_rect.bottom())
        painter.drawLine(self._inner_rect.left(), focus_y, self._inner_rect.right(), focus_y)

        painter.setPen(QPen(QColor(COL_WHITE)))
        painter.drawText(
            self._panel_rect.left() + 10,
            self._panel_rect.top() + 18,
            f"{self._lead_name or 'Lead'}  {self._gain:.1f}x"
        )
        painter.drawText(
            self._panel_rect.left() + 10,
            self._panel_rect.bottom() - 10,
            "click another wave to move"
        )


# 11a. HISTOGRAM CANVAS
class HistogramCanvas(QWidget):
    bar_clicked = pyqtSignal(dict)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._items = []
        self._mode = 'rri'
        self._selected_index = -1
        self._bar_rects = []
        self._bin_payloads = []
        self._bin_edges = []
        self._bins = []
        self.setMinimumHeight(260)
        self.setMouseTracking(True)
        self.setStyleSheet(f"background:{COL_BLACK};border:none;")

    def set_data(self, rr_values):
        points = [{'t': float(i), 'rr': float(v)} for i, v in enumerate(rr_values or [])]
        self.set_histogram_data(points, mode='rri')

    def set_ranked_data(self, ranked_points, mode: str = 'rri'):
        self.set_histogram_data(ranked_points, mode=mode)

    def set_histogram_data(self, items, mode: str = 'rri', data_type: str = 'RR Interval'):
        self._mode = mode
        self._data_type = data_type  # Store data type for histogram building
        normalized = []
        for item in items or []:
            if isinstance(item, dict):
                normalized.append({
                    't': float(item.get('t', 0.0) or 0.0),
                    'rr': float(item.get('rr', 0.0) or 0.0),
                    'hr': float(item.get('hr', 0.0) or 0.0),
                    'rri_ratio': float(item.get('rri_ratio', 1.0) or 1.0),
                    'hist_value': float(item.get('hist_value', item.get('rr', 0.0)) or 0.0),
                    'label': str(item.get('label', '')),
                })
            else:
                try:
                    t, rr = item
                    normalized.append({'t': float(t), 'rr': float(rr), 'hr': 0.0, 'rri_ratio': 1.0, 'label': ''})
                except Exception:
                    continue
        self._items = normalized
        self.update()

    def _palette(self):
        if self._mode == 'time':
            return QColor('#33D6FF'), QColor('#5AA7FF')
        if self._mode == 'prematurity':
            return QColor('#FF8A1E'), QColor('#FFB347')
        if self._mode == 'similarity':
            return QColor('#8A6CFF'), QColor('#B197FC')
        return QColor('#2F80ED'), QColor('#66A3FF')

    def _build_histogram(self):
        # Extract values based on data type
        data_type = getattr(self, '_data_type', 'RR Interval')
        
        if data_type in ('Time (s)', 'Prematurity Ratio', 'Similarity (%)'):
            values = [float(item.get('hist_value', 0.0) or 0.0)
                      for item in self._items if float(item.get('hist_value', 0.0) or 0.0) >= 0]
        elif data_type == 'Heart Rate':
            values = [float(item['hr']) for item in self._items if float(item.get('hr', 0.0) or 0.0) > 0]
        elif data_type == 'RRI Ratio':
            values = [float(item['rri_ratio']) for item in self._items if 0.1 < float(item.get('rri_ratio', 1.0) or 1.0) < 3.0]
        else:
            # Default: RR Interval
            values = [float(item['rr']) for item in self._items if float(item.get('rr', 0.0) or 0.0) > 0]
        
        if not values:
            self._bins = []
            self._bin_edges = []
            self._bin_payloads = []
            self._min_value = 0.0
            self._max_value = 0.0
            return np.array([]), np.array([])
        arr = np.asarray(values, dtype=float)
        
        # Store min/max for later use in paintEvent
        self._min_value = float(np.min(arr))
        self._max_value = float(np.max(arr))
        
        if arr.size < 2:
            self._bins = [(arr[0], arr[0] + 1.0, 1)]
            self._bin_edges = [arr[0], arr[0] + 1.0]
            self._bin_payloads = [list(self._items)]
            return np.array([1]), np.array(self._bin_edges)
        bins = int(min(36, max(12, round(math.sqrt(arr.size) * 2))))
        hist, edges = np.histogram(arr, bins=bins)
        bin_ids = np.clip(np.digitize(arr, edges, right=False) - 1, 0, bins - 1)
        payloads = [[] for _ in range(bins)]
        for item, bidx in zip(self._items, bin_ids):
            payloads[int(bidx)].append(item)
        self._bins = list(hist)
        self._bin_edges = list(edges)
        self._bin_payloads = payloads
        return hist, edges

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            clicked_bar = False
            for idx, rect in enumerate(self._bar_rects):
                if rect.contains(event.pos()) and idx < len(self._bin_payloads):
                    payload = self._payload_for_bin(idx)
                    self._selected_index = idx
                    self.bar_clicked.emit(payload)
                    clicked_bar = True
                    self.update()
                    break
            if not clicked_bar:
                self._selected_index = -1
                # Emit empty dict instead of None to match signal type
                self.bar_clicked.emit({})
                self.update()
        super().mousePressEvent(event)

    def _payload_for_bin(self, idx: int) -> dict:
        points = self._bin_payloads[idx] if idx < len(self._bin_payloads) else []
        if not points:
            left = self._bin_edges[idx] if idx < len(self._bin_edges) else 0.0
            right = self._bin_edges[idx + 1] if idx + 1 < len(self._bin_edges) else left
            return {'index': idx, 'range': (left, right), 'count': 0, 'times': [], 'center_rr': (left + right) / 2.0, 'center_t': 0.0}
        rr_vals = [float(p['rr']) for p in points]
        times = [float(p['t']) for p in points]
        left = self._bin_edges[idx] if idx < len(self._bin_edges) else min(rr_vals)
        right = self._bin_edges[idx + 1] if idx + 1 < len(self._bin_edges) else max(rr_vals)
        return {
            'index': idx,
            'range': (float(left), float(right)),
            'count': len(points),
            'times': times,
            'center_rr': float(np.median(rr_vals)),
            'center_t': float(np.median(times)),
        }

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        painter.fillRect(self.rect(), QColor(COL_BLACK))
        w, h = self.width(), self.height()

        left, top, right, bottom = 46, 22, 18, 28
        plot_w = max(1, w - left - right)
        plot_h = max(1, h - top - bottom)

        hist, edges = self._build_histogram()
        if hist.size == 0:
            painter.setPen(QPen(QColor(COL_GREEN_DRK)))
            painter.drawText(self.rect(), Qt.AlignCenter, 'No data')
            painter.end()
            return

        counts = hist.astype(int).tolist()
        max_count = max(counts) if counts else 1
        if max_count <= 0:
            max_count = 1

        # Use stored min/max values from _build_histogram
        min_rr = getattr(self, '_min_value', 0.0)
        max_rr = getattr(self, '_max_value', 0.0)

        painter.setPen(QPen(QColor('#22324B'), 1))
        for frac in (0.25, 0.5, 0.75):
            y = int(top + frac * plot_h)
            painter.drawLine(left, y, left + plot_w, y)
        for frac in (0.25, 0.5, 0.75):
            x = int(left + frac * plot_w)
            painter.drawLine(x, top, x, top + plot_h)

        x_label_left = 'low RR'
        x_label_right = 'high RR'
        if self._mode == 'time':
            x_label_left = 'early'
            x_label_right = 'late'
        elif self._mode == 'prematurity':
            x_label_left = 'less premature'
            x_label_right = 'more premature'
        elif self._mode == 'similarity':
            x_label_left = 'less similar'
            x_label_right = 'more similar'

        palette, highlight = self._palette()
        self._bar_rects = []
        bin_count = len(counts)
        gap = 2
        bar_w = max(2, int((plot_w - gap * (bin_count - 1)) / max(1, bin_count)))
        x0 = left
        for idx, count in enumerate(counts):
            bar_h = int((count / max_count) * max(10, plot_h - 8))
            x = int(x0 + idx * (bar_w + gap))
            y = int(top + plot_h - bar_h)
            rect = QRect(x, y, bar_w, bar_h)
            self._bar_rects.append(rect)
            selected = idx == self._selected_index
            color = highlight if selected else palette
            alpha = 255 if selected else 180
            painter.setBrush(QBrush(QColor(color.red(), color.green(), color.blue(), alpha)))
            painter.setPen(QPen(QColor(color.lighter(130)), 1))
            painter.drawRect(rect)
            if selected:
                painter.setPen(QPen(QColor('#F5D76E'), 2))
                painter.drawRect(rect.adjusted(0, 0, -1, -1))
            if count > 0:
                painter.setPen(QPen(QColor(COL_WHITE)))
                painter.drawText(rect.adjusted(0, -18, 0, -2), Qt.AlignCenter, str(count))

        painter.setPen(QPen(QColor(COL_GREEN_DRK)))
        painter.drawText(left, 14, x_label_left)
        painter.drawText(w - 118, 14, x_label_right)
        
        # Get data type and display appropriate labels
        data_type = getattr(self, '_data_type', 'RR Interval')
        
        if data_type == 'Time (s)':
            painter.drawText(left, h - 5, f'{min_rr:.1f} s')
            painter.drawText(w - 70, h - 5, f'{max_rr:.1f} s')
            painter.setPen(QPen(QColor(UI_MUTED)))
            painter.drawText(left + 110, 14, f'Time Range {min_rr:.1f}-{max_rr:.1f} s')
        elif data_type == 'Prematurity Ratio':
            painter.drawText(left, h - 5, f'{min_rr:.2f}')
            painter.drawText(w - 70, h - 5, f'{max_rr:.2f}')
            painter.setPen(QPen(QColor(UI_MUTED)))
            painter.drawText(left + 110, 14, f'Prematurity Ratio {min_rr:.2f}-{max_rr:.2f}')
        elif data_type == 'Similarity (%)':
            painter.drawText(left, h - 5, f'{min_rr:.0f}%')
            painter.drawText(w - 70, h - 5, f'{max_rr:.0f}%')
            painter.setPen(QPen(QColor(UI_MUTED)))
            painter.drawText(left + 110, 14, f'Similarity {min_rr:.0f}-{max_rr:.0f}%')
        elif data_type == 'Heart Rate':
            painter.drawText(left, h - 5, f'{min_rr:.0f} bpm')
            painter.drawText(w - 70, h - 5, f'{max_rr:.0f} bpm')
            painter.setPen(QPen(QColor(UI_MUTED)))
            painter.drawText(left + 110, 14, f'Heart Rate Range {min_rr:.0f}-{max_rr:.0f} bpm')
        elif data_type == 'RRI Ratio':
            painter.drawText(left, h - 5, f'{min_rr:.2f}')
            painter.drawText(w - 70, h - 5, f'{max_rr:.2f}')
            painter.setPen(QPen(QColor(UI_MUTED)))
            painter.drawText(left + 110, 14, f'RRI Ratio Range {min_rr:.2f}-{max_rr:.2f}')
        else:
            # Default: RR Interval
            painter.drawText(left, h - 5, f'{min_rr:.0f} ms')
            painter.drawText(w - 70, h - 5, f'{max_rr:.0f} ms')
            painter.setPen(QPen(QColor(UI_MUTED)))
            painter.drawText(left + 110, 14, f'RR Interval Range {min_rr:.0f}-{max_rr:.0f} ms')

        painter.end()


# 13a. ST CANVAS
class STCanvas(QWidget):
    def __init__(self, parent=None, height: int = 70):
        super().__init__(parent)
        self._data = []
        self.setFixedHeight(height)
        self.setStyleSheet(f"background:{COL_BLACK};border:none;")

    def set_data(self, vals):
        self._data = vals
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(COL_BLACK))
        w, h = self.width(), self.height()
        # Zero line
        pen = QPen(QColor(COL_GREEN_DRK))
        pen.setWidth(1)
        painter.setPen(pen)
        mid = h // 2
        painter.drawLine(0, mid, w, mid)
        if not self._data:
            painter.end()
            return
        d = np.array(self._data)
        mn, mx = min(d.min(), -0.1), max(d.max(), 0.1)
        rng = max(mx - mn, 0.2)
        pen = QPen(QColor(COL_GREEN))
        pen.setWidth(2)
        painter.setPen(pen)
        n = len(d)
        x_scale = w / max(n - 1, 1)
        for i in range(1, n):
            x1 = int((i-1) * x_scale)
            y1 = int(h - 5 - (d[i-1] - mn) / rng * (h - 10))
            x2 = int(i * x_scale)
            y2 = int(h - 5 - (d[i] - mn) / rng * (h - 10))
            painter.drawLine(x1, y1, x2, y2)
        # mV label
        painter.setPen(QPen(QColor(COL_GREEN_DRK)))
        if len(d) > 0:
            painter.drawText(w - 70, 14, f"{d[min(len(d)//2,len(d)-1)]:.3f}mV")

        painter.end()


# 13b. ST/T MARKER CANVAS
class STTMarkerCanvas(QWidget):
    markerMoved = pyqtSignal(str, int)
    def __init__(self, parent=None, height: int = 200):
        super().__init__(parent)
        self._data = np.zeros((1, 100))
        self._fs = 500
        self._i_pos = 0
        self._j_pos = 0
        self._k_pos = 0
        self._t_pos = 0
        self._dragging_marker = None
        self.setFixedHeight(height)
        self.setStyleSheet(f"background:{COL_BLACK};border:none;")
        self.setMouseTracking(True)
        
    def set_data(self, data, fs):
        self._data = data
        self._fs = fs
        self.update()
        
    def set_marker_positions(self, i_pos, j_pos, k_pos, t_pos):
        self._i_pos = i_pos
        self._j_pos = j_pos
        self._k_pos = k_pos
        self._t_pos = t_pos
        self.update()
        
    def mousePressEvent(self, event):
        event.accept()
        x = event.x()
        w = self.width()
        n_samples = self._data.shape[1] if len(self._data.shape) >1 else len(self._data)
        sample_x = int((x / w) * n_samples)
        # Check which marker is near
        markers = [('I', self._i_pos), ('J', self._j_pos), ('K', self._k_pos), ('T', self._t_pos)]
        for name, pos in markers:
            pos_x = (pos / n_samples) * w
            if abs(x - pos_x) < 10:
                self._dragging_marker = name
                break
                
    def mouseMoveEvent(self, event):
        if self._dragging_marker is None:
            return
        x = event.x()
        w = self.width()
        n_samples = self._data.shape[1] if len(self._data.shape) >1 else len(self._data)
        new_pos = int((x / w) * n_samples)
        new_pos = max(0, min(n_samples - 1, new_pos))
        if self._dragging_marker == 'I':
            self._i_pos = new_pos
        elif self._dragging_marker == 'J':
            self._j_pos = new_pos
        elif self._dragging_marker == 'K':
            self._k_pos = new_pos
        elif self._dragging_marker == 'T':
            self._t_pos = new_pos
        self.markerMoved.emit(self._dragging_marker, new_pos)
        self.update()
        
    def mouseReleaseEvent(self, event):
        self._dragging_marker = None
        
    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(COL_BLACK))
        w, h = self.width(), self.height()
        
        n_leads = self._data.shape[0] if len(self._data.shape) >1 else 1
        lead_h = h // n_leads
        n_samples = self._data.shape[1] if len(self._data.shape) >1 else len(self._data)
        x_scale = w / max(n_samples - 1, 1) if n_samples > 1 else w
        
        colors = [
            "#00FF00",
            "#0099FF",
            "#FF9900",
            "#FF0000",
            "#9900FF",
            "#00FFFF",
            "#FFFF00",
            "#FF00FF",
            "#00FF99",
            "#99FF00",
            "#FF99FF",
            "#99FFFF"
        ]
        
        for i in range(n_leads):
            lead_data = self._data[i] if n_leads > 1 else self._data
            y0 = i * lead_h
            # Normalize and draw
            if len(lead_data) > 0:
                mn = np.min(lead_data)
                mx = np.max(lead_data)
                rng = mx - mn if (mx - mn) > 0 else 1
                y_offset = y0 + lead_h // 2
                y_scale = (lead_h - 20) / rng * 0.5
                
                # Draw grid lines
                grid_pen = QPen(QColor(COL_GREEN_DRK))
                grid_pen.setWidthF(0.5)
                painter.setPen(grid_pen)
                for grid_y in [y0 + lead_h//4, y0 + lead_h//2, y0 + 3*lead_h//4]:
                    painter.drawLine(0, grid_y, w, grid_y)
                
                # Draw ECG
                pen = QPen(QColor(colors[i % len(colors)]))
                pen.setWidth(1)
                painter.setPen(pen)
                for x in range(1, len(lead_data)):
                    x1 = int((x-1)*x_scale)
                    y1 = int(y_offset - (lead_data[x-1] - mn) * y_scale)
                    x2 = int(x * x_scale)
                    y2 = int(y_offset - (lead_data[x] - mn) * y_scale)
                    painter.drawLine(x1, y1, x2, y2)

        # Draw markers
        marker_colors = {
            'I': "#FF9900",
            'J': "#00FFFF",
            'K': "#FF00FF",
            'T': "#00FF00"
        }
        marker_labels = {
            'I': "I",
            'J': "J",
            'K': "K",
            'T': "T"
        }
        
        for name, pos in [('I', self._i_pos), ('J', self._j_pos), ('K', self._k_pos), ('T', self._t_pos)]:
            x = int(pos * x_scale)
            if 0 <= x < w:
                pen = QPen(QColor(marker_colors[name]))
                pen.setWidth(2)
                painter.setPen(pen)
                painter.drawLine(x, 0, x, h)
                
                # Draw label
                font = QFont()
                font.setPointSize(10)
                font.setBold(True)
                painter.setFont(font)
                painter.drawText(x + 5, 15, marker_labels[name])

        painter.end()
