"""QT Dispersion -- the QT interval of each of the 12 leads, 10 s by 10 s,
over the whole recording (UTILITIES -> QT Dispersion; 2026-12-07, the user,
after a clinical Holter's screen). A display / report value, not used by the
arrhythmia detection.

QT dispersion (QTd, Day 1990) is the longest QT less the shortest QT among
the leads of one 12-lead ECG: the T wave ends at different times on
different leads when the ventricles repolarise unevenly. QTcd is the same
with each lead's QT corrected for the heart rate (the formula chosen on the
page). Its limits are known (Kors 1999, Malik & Batchvarov 2000): the T end
of a flat T wave can't be placed, so a lead whose T wave is smaller than
T_MIN_MV is left out, and a frame needs MIN_LEADS measured leads.

Per 10 s frame -- the Full Disclosure frame (ischemia_detection._chunks):
  1. The frame with 1.5 s each side, every lead through the Full Disclosure
     strip's filter (_read_chunk: its 50 / 60 Hz notches, then the ST page's
     ischemia_detection._fd_filter).
  2. Beats: Pan-Tompkins on Lead II; the frame's own beats (R in the frame).
     An irregular RR (ischemia_detection._rr_irregular: Atrial
     Fibrillation, frequent ectopics) leaves the frame out.
  3. The beats aligned on Lead II (correlation, +-20 ms) and only those
     whose QRS correlates >= BEAT_CORR with the frame's typical QRS are
     kept -- an ectopic beat (other shape) or a noisy one is left out; at
     least MIN_BEATS. The median of the kept beats, lead by lead, is the
     frame's median beat -- the 12 median beats are what is measured (as
     a 12-lead ECG's measurement program does).
  4. QRS onset / end: the global QRS of the median beats
     (pqrst_measure._global_qrs on its QRS leads, the Full Disclosure top
     bar's own QRS measurement). A QRS >= MAX_QRS_MS (bundle branch block,
     ventricular rhythm) leaves the frame out: the QT there holds the wide
     QRS and its dispersion means something else.
  5. T end of each lead: the tangent method (pqrst_measure._t_end, the
     Full Disclosure QT's) on that lead's median beat. The lead's QT = its
     T end - the global QRS onset, kept when within QT_RANGE_MS. A lead is
     left out of the frame when
       - its own beats differ (median correlation of each beat with the
         lead's median beat, QRS onset - 20 ms to the end of the T window,
         under LEAD_CORR): a lead off / a noisy lead. On the recordings
         below the leads kept 0.92 - 1.00 (1st percentile), the bad ones
         0.09 - 0.40 (V2 at 14:01:54 of 2026-10-30_13-51-44: no ECG, QT
         592 ms read);
       - its T wave is under T_MIN_MV (_t_size_adc: the smaller of its
         height above / below the PR segment and its fall after the peak).
         The flat T's end can't be placed: at 0.10 mV, V1 / III read QT
         264 - 292 ms beside ~350 on the other leads (2026-10-30_13-51-44,
         23 frames over 65 ms, the largest 122 ms); at 0.15 none, the
         other two recordings unchanged;
       - its T peak is more than T_PEAK_SPREAD_MS from the other measured
         leads' (median): noise or the next P taken for the T (III at
         13:57:54 of 2026-10-30_13-51-44: a bump at R+380 ms, the other
         leads' T peaks at ~R+215 ms, QT 474 ms).
  6. QT average = the mean of the measured leads (>= MIN_LEADS_QT); with
     >= MIN_LEADS leads measured, QTd = max - min. The RR for the QTc is
     the median RR of the kept beats. A frame's 'why' is WHY_FEW_LEADS
     under MIN_LEADS (no QTd), its leads' QTs are kept.
  7. A frame whose signal can't be read has no QT (2026-12-08):
     pqrst_measure.frame_status on the raw frame not 'ok' -- Lead II signal
     quality under sqi_min ('noise'), a test signal, the same waveform on
     every lead. Its hr / rr / QRS stay, its why is WHY_UNREADABLE. The
     same check as the Full Disclosure top bar's and the report's interval
     statistics' (pqrst_measure.summarize: no QT unless 'ok'); the page
     had measured through it -- 2026-11-28_15-04-51, QT 346 ms at 15:20:51
     on the median beats of muscle noise over a Flutter (the detector's
     Unidentified there, the Full Disclosure '--'), 358 ms on a square
     test wave at 15:34:21 - 15:34:51 (the QT REPORT's Max QTc 413 ms).
     ~3 ms a frame.
  8. Where the frames are shown (the page, the QT REPORT), a frame in an
     Atrial Flutter segment has no QT (rhythm_frames; the F waves hide the
     T end -- pqrst_measure.NO_QT_RHYTHMS, as the Full Disclosure top bar).

Checked (2026-12-07) on three recordings, every frame (with the mains
notches of step 1; the lead-correlation figures above are from before
them):
  - 2026-10-28_17-39-47 (human, 25 min, 53 - 76 bpm): QT 376 ms (the Full
    Disclosure's 362 - 394), QTd 32 ms median (22 - 40), 152 of 153
    frames; the T ends on the median beats checked by eye.
  - 2026-10-30_13-51-44 (human, 20 min): QTd 10 ms median, max 60 (V1's
    small T), 104 of 118 frames.
  - 2026-10-30_16-03-13 (simulator, 30 - 180 bpm; its T ends at one time
    on every lead): QTd 2 ms median, max 20, 147 of 202 frames (the rest
    irregular RR, wide QRS, few leads).
  The notches moved these three by little (a lead's QT by <= 10 ms, a
  QTd by <= 6 ms, 3 frames more measured). On 2026-11-28_15-04-51
  (simulator with mains and muscle noise added in parts) 42 frames under
  176 - 457 uV of mains (Lead II), "QRS not found" before, are measured
  now (QT 212 ms at 200 bpm, the T end between the T and the next P), and
  one flutter frame (15:20:11, its QRS onset in the F waves) went from
  QRS 118 to 124 ms, out as a wide QRS; its muscle
  noise (15:20:21 - 15:21:11, 115 - 255 uV above 40 Hz, against 7 - 15 on
  its clean frames) stays on the median beats, as on the Full Disclosure
  strip. The dummy 14 h recording (2026-10-13_18-35-55) lost its QT in
  all 4148 frames (V3 - V5, V2 in 3 of them; 316 ms): see frame_values.
  Tried and left out: each beat less a straight line through its PR level
  and the next beat's -- QTd max 20 -> 54 ms on the simulator, 122 -> 152
  ms on 2026-10-30_13-51-44.
  ~50 - 85 ms a frame: 366 - 431 s for the 14 h dummy recording
  (2026-10-13_18-35-55; 431 with the notches and a report build running
  beside it), so ~30 - 35 min for 72 h.

Cached in memory and next to the recording (qt_dispersion_cache.json),
keyed by the file and the code (cache_fingerprint), as the ST page's
result. Computed when the QT Dispersion page is first shown for a
recording, on a worker thread (qt_dispersion_async); not a part of the
recording's analysis (recording_analysis._RESULT_FILES), so the recordings
already analysed stay so.
"""

from typing import Any, Callable, Dict, List, Optional

import numpy as np

_CACHE_FILENAME = 'qt_dispersion_cache.json'

PRE_SEC = 0.45          # median beat from R - 0.45 s (pqrst_measure._quiet_qrs_leads reads R-400..-150 ms)
POST_SEC = 0.75         # to R + 0.75 s (_t_end looks up to R + 0.60 s and 50 ms more)
ALIGN_SEC = 0.02        # +-20 ms alignment, as the ST page's
CORE_SEC = 0.06         # the QRS compared: R +-60 ms
MIN_BEATS = 4
BEAT_CORR = 0.90
MAX_QRS_MS = 120.0
T_MIN_MV = 0.15
QT_RANGE_MS = (200.0, 700.0)
MIN_LEADS = 8           # for QTd / QTcd
MIN_LEADS_QT = 3        # for the average QT of a frame
LEAD_CORR = 0.80
T_PEAK_SPREAD_MS = 100.0

# why a frame has no QT dispersion (the 'why' of a frame)
WHY_FEW_BEATS = 'few beats'
WHY_IRREGULAR = 'irregular RR'
WHY_MIXED = 'beats of different shapes'
WHY_NO_QRS = 'QRS not found'
WHY_WIDE_QRS = 'wide QRS'
WHY_FEW_LEADS = 'too few leads with a T end'
# a frame whose signal can't be read (pqrst_measure.frame_status not 'ok'):
# no QT, its why WHY_UNREADABLE + ' (' + the reason + ')' (2026-12-08)
WHY_UNREADABLE = 'signal not readable'
_UNREADABLE_REASON = {'noise': 'noise', 'test_signal': 'test signal',
                      'non_ecg': 'the same waveform on every lead'}


def _aligned(data: np.ndarray, peaks: List[int], ref_idx: int, fs: float):
    """(beats [beat, lead, sample] of the beats matching the frame's typical
    QRS, R index in a beat, their RR-intervals' median ms or None) or a
    WHY_* string. As ischemia_detection._aligned_beats, with a longer window
    (PRE_SEC / POST_SEC) and the beats of another shape left out one by one
    rather than the whole frame."""
    pre, post = int(PRE_SEC * fs), int(POST_SEC * fs)
    lag_max = int(ALIGN_SEC * fs)
    core = int(CORE_SEC * fs)
    n = data.shape[1]
    usable = [p for p in peaks if p - pre - lag_max >= 0 and p + post + lag_max <= n]
    if len(usable) < MIN_BEATS:
        return WHY_FEW_BEATS
    ref = data[ref_idx]
    template = np.median(np.array([ref[p - core:p + core] for p in usable], dtype=float), axis=0)
    template = template - template.mean()
    t_norm = float(np.linalg.norm(template))
    kept = []
    for p in usable:
        best_lag, best_c = 0, -2.0
        for lag in range(-lag_max, lag_max + 1):
            s = ref[p + lag - core:p + lag + core]
            s = s - s.mean()
            denom = float(np.linalg.norm(s)) * t_norm
            c = float(np.dot(s, template) / denom) if denom > 0 else -1.0
            if c > best_c:
                best_lag, best_c = lag, c
        if best_c >= BEAT_CORR:
            kept.append((p, p + best_lag))
    if len(kept) < MIN_BEATS:
        return WHY_MIXED
    # RR between consecutive peaks that are both kept beats
    kept_set = {p for p, _ in kept}
    rrs = [(b - a) * 1000.0 / fs for a, b in zip(peaks[:-1], peaks[1:]) if a in kept_set and b in kept_set]
    beats = np.array([[lead[q - pre:q + post] for lead in data] for _, q in kept], dtype=float)
    return beats, pre, (float(np.median(rrs)) if rrs else None)


def _t_size_adc(x: np.ndarray, base_lo: int, base_hi: int, t_lo: int, t_hi: int, end_hi: int):
    """(A lead's T wave size (ADC), its T peak sample): the size is the smaller of its peak's height above /
    below the PR segment and its fall from the peak to the trough after it
    (up to end_hi) -- the T-peak window and the end window of _t_end. The
    height alone let a flat T on a raised ST-T level count (simulator, aVF
    at 16:06:53 of 2026-10-30_16-03-13, 40 bpm: T ~0.06 mV over a level
    0.1 mV above the PR segment read 0.17 mV, its tangent crossed the PR
    level late, QT 414 ms beside 354-374 on the other leads)."""
    base = float(np.median(x[base_lo:base_hi]))
    w = x[t_lo:t_hi] - base
    if w.size == 0:
        return 0.0, t_lo
    k = int(np.argmax(np.abs(w)))
    sign = 1.0 if w[k] >= 0 else -1.0
    tail = (x[t_lo + k:max(t_lo + k + 1, end_hi)] - base) * sign
    return min(abs(float(w[k])), float(tail[0] - np.min(tail))), t_lo + k


def _lead_consistency(beats: np.ndarray, med: np.ndarray) -> float:
    """How alike one lead's beats are: the median correlation of each beat
    with the lead's median beat, QRS onset - 20 ms to the end of the T
    window."""
    cs = []
    for b in beats:
        sb, sm = float(np.std(b)), float(np.std(med))
        cs.append(float(np.mean((b - b.mean()) * (med - med.mean())) / (sb * sm)) if sb > 0 and sm > 0 else 0.0)
    return float(np.median(cs)) if cs else 0.0


def measure_frame(data: np.ndarray, lead_names: List[str], fs: float, frame_lo: int, frame_hi: int,
                  pan_tompkins, keep_beat: bool = False) -> Dict[str, Any]:
    """One frame (samples [frame_lo, frame_hi) of the filtered `data`, the
    padding around them): {'hr', 'rr_ms', 'qrs_ms', 'qt': [ms | None per
    lead], 'why': '' | WHY_*}; with keep_beat also 'median' (lead x sample,
    ADC), 'r', 'onset', 'offset', 't_end' (sample per lead | None) for the
    page's median-beat view. See the module docstring."""
    from .ischemia_detection import _rr_irregular, _SCREEN_ADC_PER_MV
    from .pqrst_measure import QRS_LEADS, FAST_T_MAX_RR_MS, _global_qrs, _quiet_qrs_leads, _t_end
    out: Dict[str, Any] = {'hr': None, 'rr_ms': None, 'qrs_ms': None, 'qt': [None] * len(lead_names), 'why': ''}
    ref_name = next((n for n in ('II', 'V5', 'I', 'V6') if n in lead_names), lead_names[0])
    ref_idx = lead_names.index(ref_name)
    peaks = sorted(int(p) for p in pan_tompkins(np.asarray(data[ref_idx], dtype=float), fs=fs))
    own = [p for p in peaks if frame_lo <= p < frame_hi]
    rr_all = np.diff(peaks) * 1000.0 / fs
    if len(own) >= 2 and rr_all.size:
        out['rr_ms'] = float(np.median(rr_all))
        out['hr'] = 60000.0 / out['rr_ms']
    if len(own) < MIN_BEATS:
        out['why'] = WHY_FEW_BEATS
        return out
    if _rr_irregular(peaks):
        out['why'] = WHY_IRREGULAR
        return out
    # the frame's own beats are measured; the neighbours only give the RR
    built = _aligned(data, own, ref_idx, fs)
    if isinstance(built, str):
        out['why'] = built
        return out
    beats, r, rr_kept = built
    own_set = set(own)
    rr_own = [(b - a) * 1000.0 / fs for a, b in zip(peaks[:-1], peaks[1:]) if b in own_set]
    rr = rr_kept or (float(np.median(rr_own)) if rr_own else out['rr_ms'])
    if not rr:
        out['why'] = WHY_FEW_BEATS
        return out
    out['rr_ms'], out['hr'] = float(rr), 60000.0 / float(rr)
    med = np.median(beats, axis=0)
    qrs_idx = [lead_names.index(n) for n in QRS_LEADS if n in lead_names and lead_names.index(n) < med.shape[0]]
    bounds = _global_qrs(med, _quiet_qrs_leads(med, qrs_idx, r, rr, fs), r, fs)
    if bounds is None:
        out['why'] = WHY_NO_QRS
        return out
    onset, offset = bounds
    out['qrs_ms'] = (offset - onset) * 1000.0 / fs
    if keep_beat:
        out.update({'median': med, 'r': r, 'onset': onset, 'offset': offset, 't_end': [None] * len(lead_names)})
    if out['qrs_ms'] >= MAX_QRS_MS:
        out['why'] = WHY_WIDE_QRS
        return out
    base_lo, base_hi = onset - int(0.04 * fs), onset - int(0.01 * fs)
    t_lo = offset + int((0.03 if rr < FAST_T_MAX_RR_MS else 0.06) * fs)
    t_hi = min(med.shape[1], r + int(min(0.45, 0.55 * rr / 1000.0) * fs))
    end_hi = min(med.shape[1], r + int(min(0.60, 0.75 * rr / 1000.0) * fs))
    if base_lo < 0 or t_hi - t_lo < 10:
        out['why'] = WHY_FEW_LEADS
        return out
    c_lo = onset - int(0.02 * fs)
    t_peak = {}
    for li in range(min(len(lead_names), med.shape[0])):
        x = med[li]
        if LEAD_CORR > 0 and _lead_consistency(beats[:, li, c_lo:end_hi], x[c_lo:end_hi]) < LEAD_CORR:
            continue
        size, peak = _t_size_adc(x, base_lo, base_hi, t_lo, t_hi, end_hi)
        if size / _SCREEN_ADC_PER_MV < T_MIN_MV:
            continue
        end = _t_end(x, onset, offset, r, rr, fs)
        if end is None:
            continue
        qt = (end - onset) * 1000.0 / fs
        if QT_RANGE_MS[0] <= qt <= QT_RANGE_MS[1]:
            out['qt'][li] = qt
            t_peak[li] = peak
            if keep_beat:
                out['t_end'][li] = end
    # a T peak far from the other leads' is not this beat's T wave (noise, the next P)
    if T_PEAK_SPREAD_MS > 0 and len(t_peak) >= 3:
        far = [li for li, pk in t_peak.items()
               if abs(pk - float(np.median([v for k, v in t_peak.items() if k != li]))) * 1000.0 / fs > T_PEAK_SPREAD_MS]
        for li in far:
            out['qt'][li] = None
            if keep_beat:
                out['t_end'][li] = None
    if sum(q is not None for q in out['qt']) < MIN_LEADS:
        out['why'] = WHY_FEW_LEADS
    return out


def _read_chunk(reader, t: float, t_end: float, total: float, fs: float):
    """The frame [t, t_end) plus _CHUNK_PAD_SEC each side, every lead through
    the Full Disclosure strip's filter in its order: the 50 and 60 Hz
    notches (enhanced_filter.remove_mains), then ischemia_detection's
    _fd_filter (baseline wander, 0.5 Hz high-pass, 3-point median, 25 Hz
    Gaussian). The ST page's own _read_chunk has no notches; its 25 Hz
    Gaussian passes ~25% of 50 Hz, a ripple on this page's median beats
    where the recording carries mains (2026-11-28_15-04-51: ~100 - 460 uV
    at 15:13:21, 15:20:11, 15:22:21, 15:23:51, 15:24:51 - 15:31:21; in 42
    of its frames the QRS was not found). The strip's
    adaptive mains cleaners (ecg_filters.apply_ac_filter_multi / ..._third_
    harmonic_multi) take a block of leads and return the strip's one lead
    unchanged, so the notches are its whole mains step. None when too
    short."""
    from ..enhanced_filter import remove_mains
    from .ischemia_detection import _CHUNK_PAD_SEC, _MIN_CHUNK_SEC, _fd_filter
    p0 = max(0.0, t - _CHUNK_PAD_SEC)
    p1 = min(total, t_end + _CHUNK_PAD_SEC)
    raw = reader.read_range(p0, p1)
    if raw is None or raw.shape[1] < int(fs * _MIN_CHUNK_SEC):
        return None
    return np.vstack([_fd_filter(remove_mains(x, fs), fs) for x in np.asarray(raw, dtype=float)])


def frame_beat(path: str, start_sec: float, end_sec: float) -> Optional[Dict[str, Any]]:
    """measure_frame(keep_beat=True) of one frame of the recording at
    `path`, plus 'leads', 'fs', 'adc_per_mv'; None when it can't be read."""
    from .file_format import ECGHFileReader
    from .ischemia_detection import _CHUNK_PAD_SEC, _SCREEN_ADC_PER_MV
    from ecg.pan_tompkins import pan_tompkins
    reader = ECGHFileReader(path)
    try:
        fs = float(reader.fs or 500)
        total = float(reader.duration_sec)
        names = list(reader.lead_names or [])
        data = _read_chunk(reader, start_sec, end_sec, total, fs)
        if data is None:
            return None
        lo = int(round((start_sec - max(0.0, start_sec - _CHUNK_PAD_SEC)) * fs))
        hi = lo + int(round((end_sec - start_sec) * fs))
        got = measure_frame(data, names[:data.shape[0]], fs, lo, hi, pan_tompkins, keep_beat=True)
    finally:
        reader.close()
    got.update({'leads': names, 'fs': fs, 'adc_per_mv': _SCREEN_ADC_PER_MV})
    return got


def compute_qt_dispersion(path: str, progress: Optional[Callable[[float], None]] = None) -> Dict[str, Any]:
    """Every 10 s frame of the recording at `path` (measure_frame):
    {'leads': [...], 'frames': [[start s, end s, hr, rr_ms, qrs_ms, [qt ms |
    None per lead], why], ...]}. A frame whose signal can't be read
    (pqrst_measure.frame_status not 'ok') keeps its hr / rr / QRS, its QTs
    None, its why WHY_UNREADABLE (module docstring, step 7). Blocking;
    cached (get_cached_qt_dispersion). `progress(fraction)` is called as it
    goes."""
    import json
    import os
    import threading
    from .file_format import ECGHFileReader
    from .ischemia_detection import _CHUNK_PAD_SEC, _chunks
    from .pqrst_measure import frame_status
    from ecg.pan_tompkins import pan_tompkins
    reader = ECGHFileReader(path)
    try:
        fs = float(reader.fs or 500)
        total = float(reader.duration_sec)
        names = list(reader.lead_names or [])
        frames = []
        last = -1.0
        for t, t_end in _chunks(total):
            row = [t, t_end, None, None, None, [None] * len(names), WHY_FEW_BEATS]
            try:
                data = _read_chunk(reader, t, t_end, total, fs)
                if data is not None:
                    lo = int(round((t - max(0.0, t - _CHUNK_PAD_SEC)) * fs))
                    hi = lo + int(round((t_end - t) * fs))
                    m = measure_frame(data, names[:data.shape[0]], fs, lo, hi, pan_tompkins)
                    qt = list(m['qt']) + [None] * (len(names) - len(m['qt']))
                    row = [t, t_end, m['hr'], m['rr_ms'], m['qrs_ms'], qt, m['why']]
                    status = frame_status(reader, t, t_end)
                    if status != 'ok':
                        row[5] = [None] * len(names)
                        row[6] = f"{WHY_UNREADABLE} ({_UNREADABLE_REASON.get(status, status)})"
            except Exception as e:
                print(f"[QT Dispersion] Frame {t:.0f} s: {e}")
            frames.append(row)
            if progress is not None and total > 0 and t_end / total - last >= 0.01:
                last = t_end / total
                progress(last)
    finally:
        reader.close()
    result = {'leads': names, 'frames': frames}
    key = _cache_key(path)
    if key is not None:
        _memory_cache[key] = result
        if _code_fingerprint():
            cache_path = os.path.join(os.path.dirname(os.path.abspath(path)), _CACHE_FILENAME)
            tmp = f"{cache_path}.{os.getpid()}.{threading.get_ident()}.tmp"
            try:
                with open(tmp, 'w', encoding='utf-8') as f:
                    json.dump({'key': key, 'result': result}, f, default=float)
                os.replace(tmp, cache_path)
            except OSError:
                try:
                    os.remove(tmp)
                except OSError:
                    pass
    return result


# ---------------------------------------------------------------------------
# cache (as ischemia_detection's)
# ---------------------------------------------------------------------------
_memory_cache: Dict[str, Dict[str, Any]] = {}
_jobs: Dict[str, Any] = {}
_code_hash: Optional[str] = None


def _code_fingerprint() -> str:
    """Hash of this module and everything of the ecg package it imports
    (the Full Disclosure strip's mains notches, the ST page's filter and
    frames, the Full Disclosure QT's QRS and T end, the R-peak detector, the
    file reader); '' when it can't be read -- no disk cache then."""
    import os
    global _code_hash
    if _code_hash is None:
        from .cache_fingerprint import code_fingerprint
        _code_hash = code_fingerprint([os.path.abspath(__file__)])
    return _code_hash


def _cache_key(path: str) -> Optional[str]:
    import os
    try:
        st = os.stat(path)
    except OSError:
        return None
    return f"{os.path.abspath(path)}|{st.st_size}|{st.st_mtime_ns}|{_code_fingerprint() or 'nocode'}"


def get_cached_qt_dispersion(path: str) -> Optional[Dict[str, Any]]:
    """The saved compute_qt_dispersion() result of this recording, or None."""
    import json
    import os
    key = _cache_key(path)
    if key is None:
        return None
    if key in _memory_cache:
        return _memory_cache[key]
    if not _code_fingerprint():
        return None
    try:
        with open(os.path.join(os.path.dirname(os.path.abspath(path)), _CACHE_FILENAME), 'r', encoding='utf-8') as f:
            saved = json.load(f)
    except (OSError, ValueError):
        return None
    if not isinstance(saved, dict) or saved.get('key') != key or not isinstance(saved.get('result'), dict):
        return None
    _memory_cache[key] = saved['result']
    return saved['result']


def qt_dispersion_async(path: str, on_done: Callable[[Dict[str, Any]], None],
                        on_progress: Optional[Callable[[float], None]] = None) -> None:
    """compute_qt_dispersion() on a worker thread; on_done(result) and
    on_progress(fraction) on the Qt main thread. From the Qt main thread."""
    import os
    import threading
    from PyQt5.QtCore import QObject, QTimer, pyqtSignal, pyqtSlot

    cached = get_cached_qt_dispersion(path)
    if cached is not None:
        QTimer.singleShot(0, lambda: on_done(cached))
        return
    key = _cache_key(path) or os.path.abspath(path)
    job = _jobs.get(key)
    if job is not None:
        job.callbacks.append(on_done)
        if on_progress is not None:
            job.progress_cbs.append(on_progress)
        return

    class _Job(QObject):
        done = pyqtSignal(object)
        progressed = pyqtSignal(float)

        def __init__(self):
            super().__init__()
            self.callbacks = [on_done]
            self.progress_cbs = [on_progress] if on_progress is not None else []
            self.done.connect(self._deliver)
            self.progressed.connect(self._progress)

        @pyqtSlot(float)
        def _progress(self, frac):
            for cb in self.progress_cbs:
                try:
                    cb(frac)
                except RuntimeError:
                    pass          # the receiving widget was closed meanwhile

        @pyqtSlot(object)
        def _deliver(self, result):
            _jobs.pop(key, None)
            for cb in self.callbacks:
                try:
                    cb(result)
                except RuntimeError:
                    pass
                except Exception as e:
                    print(f"[QT Dispersion] Callback error: {e}")

    job = _Job()
    _jobs[key] = job

    def _run():
        result = {'leads': [], 'frames': []}
        try:
            result = compute_qt_dispersion(path, progress=job.progressed.emit)
        except Exception as e:
            print(f"[QT Dispersion] Failed: {e}")
        job.done.emit(result)

    threading.Thread(target=_run, daemon=True, name='qt-dispersion').start()


# ---------------------------------------------------------------------------
# values per frame (the page)
# ---------------------------------------------------------------------------
FORMULAS = ('Bazett', 'Fridericia', 'Framingham', 'Hodges')

# Histogram bins (lowest edge, width, bars): the first bar is everything
# under lowest + width, the last everything from its left edge up -- the
# clinical Holter's (QT 330- ... 510+ by 20 ms, QTd 5- ... 95+ by 15 ms).
# The UTILITIES page and the report's QT REPORT page both use these.
QT_HIST = (330.0, 20.0, 9)
QTD_HIST = (5.0, 15.0, 6)
# the share of frames over / under these: QT / QTc ICH E14's categories
# (> 450, > 480, > 500 ms); QTd / QTcd <= 50 ms the usual normal range, > 65
# ms reported with a higher risk, > 100 ms abnormal
QT_LIMITS = (450.0, 480.0, 500.0)
QTD_NORMAL, QTD_LIMITS = 50.0, (65.0, 100.0)


def hist_counts(values, spec) -> List[int]:
    """The count of `values` in each bar of a QT_HIST / QTD_HIST spec."""
    lo, step, n = spec
    counts = [0] * int(n)
    for v in values:
        counts[int(min(n - 1, max(0, (float(v) - lo) // step)))] += 1
    return counts


def share_rows(values, key: str) -> List[tuple]:
    """[(label, percent)] of the frames under / over the limits of `key`
    ('qt' / 'qtc': QT_LIMITS, 'qtd' / 'qtcd': QTD_NORMAL / QTD_LIMITS)."""
    x = np.asarray(list(values), dtype=float)
    if x.size == 0:
        return []
    if key in ('qt', 'qtc'):
        rows = [(f"<{QT_LIMITS[0]:.0f}ms", x <= QT_LIMITS[0])] + [(f">{v:.0f}ms", x > v) for v in QT_LIMITS]
    else:
        rows = [(f"<{QTD_NORMAL:.0f}ms", x <= QTD_NORMAL)] + [(f">{v:.0f}ms", x > v) for v in QTD_LIMITS]
    return [(label, float(np.mean(cond)) * 100.0) for label, cond in rows]


def qtc(qt_ms: float, rr_ms: float, formula: str = 'Bazett') -> float:
    """QT corrected for the heart rate: Bazett QT / RR^0.5, Fridericia QT /
    RR^(1/3) (RR in s), Framingham QT + 154 (1 - RR), Hodges QT + 1.75 (HR -
    60)."""
    rr_s = rr_ms / 1000.0
    if formula == 'Fridericia':
        return qt_ms / rr_s ** (1.0 / 3.0)
    if formula == 'Framingham':
        return qt_ms + 154.0 * (1.0 - rr_s)
    if formula == 'Hodges':
        return qt_ms + 1.75 * (60.0 / rr_s - 60.0)
    return qt_ms / rr_s ** 0.5


def frame_values(frame: list, channel: Optional[int], formula: str) -> Optional[Dict[str, float]]:
    """One cached frame's {'qt', 'qtc', 'qtd', 'qtcd', 'hr', 'leads'} --
    `channel` a lead index, None for the average of the measured leads -- or
    None when the frame has no QT there. The average needs MIN_LEADS_QT
    leads; QTd / QTcd need MIN_LEADS (None otherwise). Was MIN_LEADS for
    the average too: the dummy 14 h recording (2026-10-13_18-35-55, T waves
    0.02 - 0.16 mV, only V3 - V5 over T_MIN_MV) then had no QT at all. With
    the mains notches (_read_chunk, 2026-12-07) its V3 - V5 T waves read
    0.14 - 0.15 mV -- the 49.5 Hz mains ripple on V4 (~145 uV raw) had
    lifted them over T_MIN_MV -- and it has no QT again; its T ends sat
    where they were."""
    _t, _e, hr, rr, _qrs, qts, _why = frame
    if not rr:
        return None
    lead_qt = [(i, float(q)) for i, q in enumerate(qts) if q is not None]
    full = len(lead_qt) >= MIN_LEADS
    if channel is None:
        if len(lead_qt) < MIN_LEADS_QT:
            return None
        qt = float(np.mean([q for _, q in lead_qt]))
    else:
        qt = qts[channel] if channel < len(qts) else None
        if qt is None:
            return None
        qt = float(qt)
    out = {'qt': qt, 'qtc': qtc(qt, rr, formula), 'hr': float(hr) if hr else 60000.0 / rr,
           'qtd': None, 'qtcd': None, 'leads': len(lead_qt)}
    if full:
        vals = [q for _, q in lead_qt]
        cvals = [qtc(q, rr, formula) for q in vals]
        out['qtd'] = max(vals) - min(vals)
        out['qtcd'] = max(cvals) - min(cvals)
    return out


WHY_RHYTHM = 'QT not measurable in '     # + the rhythm's label (rhythm_frames)


def rhythm_frames(frames: list, spans) -> list:
    """`frames` with each frame that a span (start s, end s, label) touches
    -- the recording's Atrial Flutter segments, auto_segment_edits.
    rhythm_spans(session_dir, pqrst_measure.NO_QT_RHYTHMS) -- left without
    QT: its leads' QTs None, its why WHY_RHYTHM + the label (2026-12-08, the
    user: no QT in Atrial Flutter). Flutter's F waves are held at a fixed
    place after each QRS, so they stay on the median beat and pass every
    check of measure_frame (regular RR, alike beats and leads, 0.33 mV, one
    T peak place on every lead); the tangent T end lands on whichever is a
    hair deeper -- 2026-11-28_15-04-51, Flutter 5:1 at 60 bpm, QT 566 at
    15:20:01 (on the F wave at R+440 ms; 346 at 15:20:51 on an earlier
    one, a frame the detector calls Unidentified -- muscle noise -- left
    out by compute_qt_dispersion's readability check, WHY_UNREADABLE, not
    here), 368 with QTd at 15:21:41. Applied where the
    frames are shown (the page, the QT REPORT), not to the cache, so the
    doctor's segment changes count without measuring again."""
    spans = [(float(s), float(e), str(lbl)) for s, e, lbl in spans or []]
    if not spans:
        return list(frames)
    out = []
    for f in frames:
        lbl = next((l for s, e, l in spans if s < float(f[1]) and e > float(f[0])), None)
        if lbl is None:
            out.append(f)
        else:
            out.append([f[0], f[1], f[2], f[3], f[4], [None] * len(f[5]), WHY_RHYTHM + lbl])
    return out
