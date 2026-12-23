"""Clinical Holter heart-rate trend data from the saved 12-lead beat stream."""

from __future__ import annotations

import os
from typing import Dict, Optional

import numpy as np

from .holter_helpers import _recording_start_time


EVENT_LANES = (
    ('AFib / Flutter', ('Atrial Fibrillation', 'Atrial Flutter')),
    ('Other SVT', ('Supraventricular Tachycardia', 'Atrial Tachycardia')),
    ('Pause', ('Pause',)),
    ('AV Block', ('AV Block', 'Mobitz', '2nd degree', '3rd degree', 'Third-degree')),
    ('VT', ('Ventricular Tachycardia', 'Ventricular Fibrillation')),
)


def _lane(label: str) -> Optional[str]:
    text = str(label or '')
    for name, words in EVENT_LANES:
        if any(word.lower() in text.lower() for word in words):
            return name
    return None


def _segments(session_dir: str) -> list:
    try:
        from .auto_segment_arrthymia_detection import get_cached_detection
        from .auto_segment_edits import apply_edits_to_segments
        path = os.path.join(session_dir, 'recording.ecgh')
        return apply_edits_to_segments(get_cached_detection(path), session_dir) or []
    except Exception:
        return []


def calculate_hr_trend(session_dir: str) -> Optional[Dict[str, object]]:
    if not session_dir:
        return None
    try:
        from .lorenz_beats import saved_beat_classes
        got = saved_beat_classes(session_dir)
    except Exception:
        return None
    if got is None:
        return None
    beats, classes = got
    times, readable = [], []
    for beat, cls in zip(beats, classes):
        try:
            t = float(beat.get('timestamp', 0.0) or 0.0)
        except (TypeError, ValueError):
            continue
        times.append(t)
        readable.append(str(cls) not in {'X', 'U', 'Other'} and str(beat.get('label', '')) != 'Q')

    rr_t, rr_ms = [], []
    for i in range(1, len(times)):
        if not readable[i] or not readable[i - 1]:
            continue
        rr = (times[i] - times[i - 1]) * 1000.0
        if 200.0 <= rr <= 10000.0:
            rr_t.append(times[i])
            rr_ms.append(rr)
    rr_t, rr_ms = np.asarray(rr_t, dtype=float), np.asarray(rr_ms, dtype=float)
    hr = 60000.0 / rr_ms if rr_ms.size else np.zeros(0, dtype=float)

    duration = max(times) if times else 0.0
    if rr_t.size:
        minute = np.floor(rr_t / 60.0).astype(int)
        t, mean, lo, hi = [], [], [], []
        for m in np.unique(minute):
            vals = hr[minute == m]
            t.append((m + 0.5) * 60.0)
            mean.append(float(np.mean(vals)))
            lo.append(float(np.min(vals)))
            hi.append(float(np.max(vals)))
        minute_data = {'t': np.asarray(t), 'mean': np.asarray(mean),
                       'lo': np.asarray(lo), 'hi': np.asarray(hi)}
    else:
        minute_data = {key: np.zeros(0, dtype=float) for key in ('t', 'mean', 'lo', 'hi')}

    events = []
    for segment in _segments(session_dir):
        lane = _lane(segment.get('label'))
        if lane is None:
            continue
        try:
            start, end = float(segment['start_sec']), float(segment['end_sec'])
        except (KeyError, TypeError, ValueError):
            continue
        if end > start:
            events.append({'lane': lane, 'label': str(segment.get('label', lane)),
                           'start': start, 'end': end})

    def episode_count(words):
        return [e for e in _segments(session_dir)
                if any(w.lower() in str(e.get('label', '')).lower() for w in words)]

    brady = episode_count(('Bradycardia',))
    tachy = [e for e in _segments(session_dir)
             if 'tachycardia' in str(e.get('label', '')).lower()
             and 'ventricular' not in str(e.get('label', '')).lower()]
    total_duration = max(1.0, duration)
    return {
        'duration_sec': duration,
        'start_epoch': _recording_start_time(session_dir),
        'minute': minute_data,
        'rr_t': rr_t,
        'hr': hr,
        'events': events,
        'beats': beats,
        'classes': classes,
        'min_hr': float(np.min(hr)) if hr.size else None,
        'max_hr': float(np.max(hr)) if hr.size else None,
        'avg_hr': float(np.mean(hr)) if hr.size else None,
        'brady_count': len(brady),
        'tachy_count': len(tachy),
        'brady_percent': 100.0 * sum(max(0.0, float(e.get('end', 0)) - float(e.get('start', 0))) for e in brady) / total_duration,
        'tachy_percent': 100.0 * sum(max(0.0, float(e.get('end', 0)) - float(e.get('start', 0))) for e in tachy) / total_duration,
    }
