"""Lead-off spans of a recording, for the Full Disclosure "Lead off: ..." label.

How a lead-off is in the recording: the device reports each electrode's
contact bit (ecg/serial/packet_parser.py, la/ra/ll_present and each chest
lead's own bit), the parser turns a lead with a missing electrode into None,
and main.py writes Live12LeadPlotter.fill_lead_off(packet): a lead that is
off holds its last valid value. So in the .ecgh file a lead-off is a run of
exactly identical consecutive samples -- set by the electrode bit, not by
the signal being small.

A run counts as lead-off from LEAD_OFF_MIN_SEC on. Measured on all 166
recordings in src/recordings (the 14 h and 72 h ones left out), the
longest run of identical samples of each lead of each recording (1992):
1893 under 0.5 s, one 0.8 s, none 1-2 s, and 98 of 2 s or longer -- the
lead-off ones (e.g. V4 1490-1505 s and V5 1170-1185 s on
2026-11-13_12-30-24, all 12 leads 657-787 s on 2026-10-30_13-51-44).

A lead stuck at the ADC's limit is off too (2026-12-15): the amplifier is
saturated, so the lead carries no ECG although its electrode bit says
connected -- its samples still change by a few counts, so the
identical-sample rule above misses it. Seen: I, II and V1 at 0-6 counts
(the limit 0; their normal level ~2077) 1513.4-1516.4 s on
2026-12-14_11-13-55 right after a motion artifact swung them over the whole
range, while V2-V6 kept their QRS every 0.70 s; every chest lead 0-4 counts
from 4095 at 123.6-126.8 s on 2026-11-12_13-54-02. A run of samples within
ADC_LIMIT_MARGIN of 0 or 4095 counts from LEAD_OFF_MIN_SEC on, on the
leads the device sends (I, II, V1-V6); III, aVR, aVL and aVF are computed
from I and II (ecg/serial/packet_parser.py), so a stuck I or II puts all
four off for the same time.

All 12 leads off means no electrode is reporting -- nothing is known about
the heart then. This module only reports the spans; it does not decide
Asystole (that is detect_asystole_segments in
auto_segment_arrthymia_detection.py, a separate detector), but that
detector reads a lead as unreadable by the same two rules (off_samples).

Independent of every arrhythmia detector: own cache file, own background
thread, read only by the Full Disclosure bottom bar.
"""
import copy
import json
import os
import threading
from typing import Callable, Dict, List, Optional

import numpy as np

LEAD_OFF_MIN_SEC = 1.0
# The device's samples are 12-bit, 0-4095 (packet_parser.decode_lead: 5 + 7
# bits; 2048 = 0 mV).
ADC_MIN = 0
ADC_MAX = 4095
# A sample this close to 0 or 4095 is at the limit. Measured on the two
# stuck stretches above: 0-6 counts from the limit (99th percentile 2-4).
ADC_LIMIT_MARGIN = 16
# The leads the device sends; the other four are computed from I and II.
DIRECT_LEADS = ('I', 'II', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6')
_DERIVED_FROM_I_II = ('III', 'aVR', 'aVL', 'aVF')
_CHUNK_SEC = 300
_CACHE_FILENAME = 'lead_off_cache.json'
# Bump when the scan changes, so old cache files are not reused.
# 2: leads stuck at the ADC limit (2026-12-15).
_CACHE_VERSION = 2

_memory_cache: Dict[str, List[Dict[str, object]]] = {}
_async_jobs: Dict[str, object] = {}


def _cache_key(path: Optional[str]) -> Optional[str]:
    if not path:
        return None
    try:
        st = os.stat(path)
    except OSError:
        return None
    return f"{os.path.abspath(path)}|{st.st_size}|{st.st_mtime_ns}|v{_CACHE_VERSION}|min{LEAD_OFF_MIN_SEC}"


def _cache_path(path: str) -> str:
    return os.path.join(os.path.dirname(os.path.abspath(path)), _CACHE_FILENAME)


def at_adc_limit(x) -> np.ndarray:
    """Bool per sample of x (one lead's raw ADC counts): within
    ADC_LIMIT_MARGIN of ADC_MIN or ADC_MAX."""
    x = np.asarray(x)
    return (x <= ADC_MIN + ADC_LIMIT_MARGIN) | (x >= ADC_MAX - ADC_LIMIT_MARGIN)


def _true_runs(mask: np.ndarray):
    """(starts, ends) sample indices of each run of True in mask; end is one
    past the run's last sample."""
    d = np.diff(np.concatenate(([0], np.asarray(mask, dtype=np.int8), [0])))
    return np.flatnonzero(d == 1), np.flatnonzero(d == -1)


def off_samples(x, fs: float, at_limit_too: bool = True) -> np.ndarray:
    """Bool per sample of x (one lead's raw ADC counts): True where the lead
    is off by this module's rules -- a run of identical samples, or (with
    at_limit_too, for a lead the device sends) a run of samples at the ADC
    limit, LEAD_OFF_MIN_SEC or longer. The same rules as _scan, on one array
    held in memory (a run cut by the array's edge counts only its part
    inside the array)."""
    x = np.asarray(x)
    n = x.size
    off = np.zeros(n, dtype=bool)
    if n == 0:
        return off
    min_len = int(round(LEAD_OFF_MIN_SEC * fs))
    bounds = np.concatenate(([0], np.flatnonzero(np.diff(x) != 0) + 1, [n]))
    lengths = np.diff(bounds)
    off |= np.repeat(lengths >= min_len, lengths)
    if at_limit_too:
        starts, ends = _true_runs(at_adc_limit(x))
        for s, e in zip(starts, ends):
            if e - s >= min_len:
                off[s:e] = True
    return off


def _scan(reader) -> List[Dict[str, object]]:
    """[{'lead', 'start_sec', 'end_sec'}] of every run of identical samples
    >= LEAD_OFF_MIN_SEC, per lead; and of every run of samples at the ADC
    limit >= LEAD_OFF_MIN_SEC on a lead the device sends (DIRECT_LEADS),
    with III, aVR, aVL and aVF off over the runs of I and II. Overlapping
    spans of one lead merged; sorted by start."""
    fs = float(getattr(reader, 'fs', 500) or 500)
    names = list(getattr(reader, 'lead_names', []) or [])
    total = float(getattr(reader, 'duration_sec', 0.0) or 0.0)
    if not names or total <= 0:
        return []
    min_len = int(round(LEAD_OFF_MIN_SEC * fs))
    # Per lead: value of the last sample read, and the sample index where
    # the current run of that value started (runs continue across chunks).
    last_val = [None] * len(names)
    run_start = [0] * len(names)
    # Per lead: sample index where the current run at the ADC limit started,
    # None when the last sample read was not at the limit.
    limit_start = [None] * len(names)
    direct = [n in DIRECT_LEADS for n in names]
    spans = []
    limit_runs = []  # (lead index, start sample, end sample)
    pos = 0  # sample index of the chunk's first sample
    t = 0
    while t < total:
        data = reader.read_range(float(t), float(min(total, t + _CHUNK_SEC)))
        if data is None or data.shape[1] == 0:
            break
        n = data.shape[1]
        for i in range(min(len(names), data.shape[0])):
            x = np.asarray(data[i])
            # Sample indices (within the chunk) where the value changes from
            # the sample before; index 0 compares with the previous chunk.
            change = np.flatnonzero(np.diff(x) != 0) + 1
            if last_val[i] is not None and x[0] != last_val[i]:
                change = np.concatenate(([0], change))
            for c in change:
                start = run_start[i]
                if pos + c - start >= min_len:
                    spans.append({'lead': names[i], 'start_sec': float(start / fs), 'end_sec': float((pos + c) / fs)})
                run_start[i] = pos + int(c)
            last_val[i] = x[-1]
            if not direct[i]:
                continue
            lim = at_adc_limit(x)
            if limit_start[i] is not None and not lim[0]:
                # The run carried over ended with the previous chunk.
                if pos - limit_start[i] >= min_len:
                    limit_runs.append((i, limit_start[i], pos))
                limit_start[i] = None
            starts, ends = _true_runs(lim)
            for s, e in zip(starts, ends):
                g0 = limit_start[i] if (s == 0 and limit_start[i] is not None) else pos + int(s)
                if e == n:
                    limit_start[i] = g0  # still at the limit: continues
                    continue
                if pos + int(e) - g0 >= min_len:
                    limit_runs.append((i, g0, pos + int(e)))
                limit_start[i] = None
        pos += n
        t += _CHUNK_SEC
    for i in range(len(names)):
        if last_val[i] is not None and pos - run_start[i] >= min_len:
            spans.append({'lead': names[i], 'start_sec': float(run_start[i] / fs), 'end_sec': float(pos / fs)})
        if limit_start[i] is not None and pos - limit_start[i] >= min_len:
            limit_runs.append((i, limit_start[i], pos))
    for i, s, e in limit_runs:
        leads = [names[i]]
        if names[i] in ('I', 'II'):
            leads += [d for d in _DERIVED_FROM_I_II if d in names]
        for lead in leads:
            spans.append({'lead': lead, 'start_sec': float(s / fs), 'end_sec': float(e / fs)})
    if limit_runs:
        spans = _merge_overlaps(spans)
    spans.sort(key=lambda s: (s['start_sec'], names.index(s['lead'])))
    return spans


def _merge_overlaps(spans: List[Dict[str, object]]) -> List[Dict[str, object]]:
    """Spans of one lead that overlap made one (spans that only touch kept
    apart, as _scan gives them from identical samples)."""
    merged = []
    last = {}  # lead -> its last span in merged
    for s in sorted(spans, key=lambda s: (s['lead'], s['start_sec'])):
        prev = last.get(s['lead'])
        if prev is not None and s['start_sec'] < prev['end_sec']:
            prev['end_sec'] = max(prev['end_sec'], s['end_sec'])
            continue
        s = dict(s)
        merged.append(s)
        last[s['lead']] = s
    return merged


def get_cached_lead_off(path: Optional[str]) -> Optional[List[Dict[str, object]]]:
    key = _cache_key(path)
    if key is None:
        return None
    if key in _memory_cache:
        return copy.deepcopy(_memory_cache[key])
    try:
        with open(_cache_path(path), 'r', encoding='utf-8') as f:
            saved = json.load(f)
    except (OSError, ValueError):
        return None
    if saved.get('key') != key or not isinstance(saved.get('spans'), list):
        return None
    _memory_cache[key] = saved['spans']
    return copy.deepcopy(saved['spans'])


def detect_lead_off_spans(reader) -> List[Dict[str, object]]:
    """Cached _scan() of the recording the reader has open."""
    path = getattr(reader, 'path', None)
    cached = get_cached_lead_off(path)
    if cached is not None:
        return cached
    spans = _scan(reader)
    key = _cache_key(path)
    if key is not None:
        _memory_cache[key] = copy.deepcopy(spans)
        try:
            tmp = _cache_path(path) + '.tmp'
            with open(tmp, 'w', encoding='utf-8') as f:
                json.dump({'key': key, 'spans': spans}, f)
            os.replace(tmp, _cache_path(path))
        except (OSError, TypeError, ValueError) as e:
            print(f"[Lead Off] Could not save cache: {e}")
    return spans


def detect_lead_off_spans_async(path: str, on_done: Callable[[List[Dict[str, object]]], None]) -> None:
    """detect_lead_off_spans() on a worker thread; on_done(spans) is called
    on the Qt main thread. Must be called from the Qt main thread (same
    pattern as detect_asystole_segments_async)."""
    from PyQt5.QtCore import QObject, QTimer, pyqtSignal, pyqtSlot

    cached = get_cached_lead_off(path)
    if cached is not None:
        QTimer.singleShot(0, lambda: on_done(cached))
        return
    key = _cache_key(path) or os.path.abspath(path)
    job = _async_jobs.get(key)
    if job is not None:
        job.callbacks.append(on_done)
        return

    class _LeadOffJob(QObject):
        done = pyqtSignal(object)

        def __init__(self):
            super().__init__()
            self.callbacks = [on_done]
            self.done.connect(self._deliver)

        @pyqtSlot(object)
        def _deliver(self, spans):
            _async_jobs.pop(key, None)
            for cb in self.callbacks:
                try:
                    cb(copy.deepcopy(spans))
                except RuntimeError:
                    pass  # the receiving widget was closed meanwhile
                except Exception as e:
                    print(f"[Lead Off] Callback error: {e}")

    job = _LeadOffJob()
    _async_jobs[key] = job

    def _run():
        try:
            from .file_format import ECGHFileReader
            reader = ECGHFileReader(path)
            try:
                spans = detect_lead_off_spans(reader)
            finally:
                close = getattr(reader, 'close', None)
                if close:
                    close()
        except Exception as e:
            print(f"[Lead Off] Background scan failed: {e}")
            spans = []
        job.done.emit(spans)

    threading.Thread(target=_run, name='lead-off-scan', daemon=True).start()


def leads_off_in(spans, start_sec: float, end_sec: float, lead_order) -> List[str]:
    """Lead names (in lead_order) off at any time in [start_sec, end_sec)."""
    off = {s['lead'] for s in spans or [] if s['start_sec'] < end_sec and s['end_sec'] > start_sec}
    return [n for n in lead_order if n in off]


def lead_off_text(leads: List[str], all_leads) -> str:
    """'' when no lead is off; 'Lead off: All leads' when every lead is;
    otherwise 'Lead off: V4, V5'."""
    if not leads:
        return ''
    if all_leads and len(leads) >= len(list(all_leads)):
        return 'Lead off: All leads'
    return 'Lead off: ' + ', '.join(leads)
