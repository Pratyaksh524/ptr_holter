"""Clinical Holter heart-rate trend data from the saved 12-lead beat stream:
calculate_hr_trend, read by the report's HEART RATE TREND page
(report_generator._HrTrendReportChart and its tables), the Utilities > HR
Trend page (panels.holter_utilities._HrTrendPage: the cards and the
Rhythm events table) and the HOLTER STATISTICS OVERVIEW figure
(clinical_impressions).

The trend line: the R-Rs and clock minutes of the app's own HR trend
(panels.holter_lorenz.RRTrendCanvas.set_beats / _set_rr -- LORENZ,
OVERVIEW, REPLAY and the Utilities graph; keep the two the same): every
R-R between two beats whose QRS was read (not 'Q', not class 'Other' -- a
Ventricular Fibrillation segment's waves), at most TREND_MAX_RR_SEC;
Artifact and Unidentified beats count when read (their R-R is real). Each
clock minute: its mean heart rate (60000 / its mean R-R) and the rates of
its longest and shortest R-R; a minute counts when its R-Rs cover
TREND_MIN_COVER of its part inside the recording, the others are gaps
(trend_rr, trend_minutes).
Min / Max / Avg HR: page 1's (report_generator.saved_hr_pairs,
_hr_min_avg_max: Min / Max the slowest / fastest mean of HR_AVG_BEATS beats
in a row, with its time); Sinus Max / Min: hr_focus (OVERVIEW and EDIT
SEGMENTS show the same).
Bradycardia / Tachycardia: page 1's Brady / Tachy time episodes
(report_generator.rate_episodes: runs of RATE_RUN_BEATS beats or more all
under BRADY_BPM / over TACHY_BPM), by rate and duration as a clinical
Holter counts them -- whatever the rhythm label.
The event lanes: the auto rhythm segments (with the doctor's changes) by
EVENT_LANES, and page 1's pauses (report_generator.pause_list: every R-R of
PAUSE_SEC or more between beats, Unidentified / Ventricular Fibrillation
left out) in the Pause lane -- no auto segment is called "Pause".
The report summarises them one row per kind (lane_summary) and prints the
hourly heart rate (report_generator.hourly_hr); a recording longer than
MULTI_DAY_SEC gives its times with the day (clock_text) and one trend row
per day.
(2026-12-28, E98. Was: every R-R of 200 ms - 10 s between beats outside
Artifact / Unidentified -- 16 R-Rs of 2320 beats on 2026-12-22_16-52-56,
an empty chart -- in minutes from the start, drawn straight across gaps;
Min / Max of single R-Rs; the Pause lane always empty; Bradycardia /
Tachycardia % always 0.00%, read from keys the segments do not have.
2026-12-29, E98, the user: "all implement kr do as per standard 12 lead
holter reports ke according" -- Bradycardia / Tachycardia were the
segments labelled so (an Atrial Tachycardia counted again, an SVT not),
not page 1's time; one report row per event; no Sinus Max / Min, no
hourly heart rate, no day on a time.)"""

from __future__ import annotations

import os
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .holter_helpers import _recording_start_time


EVENT_LANES = (
    ('AFib / Flutter', ('Atrial Fibrillation', 'Atrial Flutter')),
    ('Other SVT', ('Supraventricular Tachycardia', 'Atrial Tachycardia')),
    ('Pause', ('Pause',)),
    ('AV Block', ('AV Block', 'Mobitz', '2nd degree', '3rd degree', 'Third-degree')),
    ('VT', ('Ventricular Tachycardia',)),
    # Ventricular Fibrillation in its own lane (2026-12-29, E98, the user:
    # "isme jo Vfib hai vo bhi VT me aarha, toh Vfib ka label bhi add kro
    # uper and niche list me"); it was in the VT lane.
    ('VFib', ('Ventricular Fibrillation',)),
)
PAUSE_LANE = 'Pause'                 # also page 1's pauses (calculate_hr_trend)
TREND_MAX_RR_SEC = 10.0              # RRTrendCanvas._MAX_RR_SEC: longer, no beats found there
TREND_MIN_COVER = 0.5                # RRTrendCanvas._MIN_COVER: a minute's R-Rs cover this of it
# Longer than this a recording is multi-day: every time carries its day
# (clock_text, "D2 12:43:00") and the report draws one trend row per day. A
# 24 h Holter runs a little over 24 h (hook-up, removal) and stays one day.
MULTI_DAY_SEC = 25 * 3600.0
# The report's second pause row: pauses of this or more, apart from all of
# page 1's (PAUSE_SEC) -- the length a clinical Holter summary reports on
# its own.
PAUSE_LONG_SEC = 3.0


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


def trend_rr(beats, classes) -> Tuple[np.ndarray, np.ndarray]:
    """(end time s, R-R ms) of every R-R between two read beats of `beats`
    (time order) with their `classes` -- lorenz_beats.saved_beat_classes --
    as RRTrendCanvas.set_beats: a beat is read when it is not 'Q' and its
    class is not 'Other'; an R-R longer than TREND_MAX_RR_SEC is none."""
    t_out, rr_out = [], []
    prev = None                      # the beat before: (its time, read)
    for beat, cls in zip(beats or [], classes or []):
        try:
            t = float(beat.get('timestamp', 0.0) or 0.0)
        except (TypeError, ValueError):
            continue
        read = str(beat.get('label', 'N')) != 'Q' and str(cls) != 'Other'
        if read and prev is not None and prev[1] and 0.0 < t - prev[0] <= TREND_MAX_RR_SEC:
            t_out.append(t)
            rr_out.append((t - prev[0]) * 1000.0)
        prev = (t, read)
    return np.asarray(t_out, dtype=float), np.asarray(rr_out, dtype=float)


def trend_minutes(rr_t: np.ndarray, rr_ms: np.ndarray, start_epoch, t_end: float) -> Dict[str, np.ndarray]:
    """The clock minutes of the R-Rs (trend_rr), as RRTrendCanvas._set_rr,
    in heart rate: 't' (s from the start: the middle of the minute's part
    inside the recording), 'mean' (60000 / the minute's mean R-R), 'lo' /
    'hi' (the rate of its longest / shortest R-R), 'run' (consecutive
    minutes share one: the line goes along a run and breaks between runs).
    Only the minutes whose R-Rs cover TREND_MIN_COVER of their part inside
    the recording; minutes from the start without a start time."""
    empty = {k: np.zeros(0, dtype=float) for k in ('t', 'mean', 'lo', 'hi', 'run')}
    if rr_t.size == 0:
        return empty
    try:
        base = float(start_epoch) if start_epoch and float(start_epoch) > 1e9 else 0.0
    except (TypeError, ValueError):
        base = 0.0
    key = np.floor((base + rr_t) / 60.0).astype(np.int64)
    minute, inv = np.unique(key, return_inverse=True)
    total = np.bincount(inv, weights=rr_ms)
    mean = total / np.bincount(inv)
    lo = np.full(minute.size, np.inf)
    hi = np.full(minute.size, -np.inf)
    np.minimum.at(lo, inv, rr_ms)
    np.maximum.at(hi, inv, rr_ms)
    a = np.maximum(minute * 60.0 - base, 0.0)                       # the minute inside the recording
    b = np.minimum(minute * 60.0 - base + 60.0, max(float(t_end), float(rr_t[-1])))
    ok = total / 1000.0 >= TREND_MIN_COVER * np.maximum(b - a, 1.0)
    if not ok.any():
        return empty
    m = minute[ok]
    return {'t': ((a + b) / 2.0)[ok], 'mean': 60000.0 / mean[ok],
            'lo': 60000.0 / hi[ok], 'hi': 60000.0 / lo[ok],
            'run': np.cumsum(np.r_[1, np.diff(m) != 1]).astype(float)}


def _span(segment) -> Optional[Tuple[float, float]]:
    """(start_sec, end_sec) of a segment; None when unreadable or empty."""
    try:
        a, b = float(segment['start_sec']), float(segment['end_sec'])
    except (KeyError, TypeError, ValueError):
        return None
    return (a, b) if b > a else None


def _merged_seconds(spans: List[Tuple[float, float]]) -> float:
    """Seconds covered by `spans`, an overlap counted once."""
    total, cur = 0.0, None
    for a, b in sorted(spans):
        if cur is None or a > cur[1]:
            if cur is not None:
                total += cur[1] - cur[0]
            cur = [a, b]
        else:
            cur[1] = max(cur[1], b)
    if cur is not None:
        total += cur[1] - cur[0]
    return total


def clock_text(start_epoch, sec, multi_day: bool = False) -> str:
    """System time "HH:MM:SS" of `sec` s into the recording that started at
    `start_epoch`; with `multi_day` "Dn HH:MM:SS", n its calendar day (D1
    the start's date: a midnight starts the next, as the chart's
    "D2 00:00"). Without a start time the time from the start ("Dn" its
    24 h block)."""
    try:
        base = float(start_epoch) if start_epoch and float(start_epoch) > 1e9 else None
    except (TypeError, ValueError):
        base = None
    sec = max(0.0, float(sec or 0.0))
    if base is None:
        day, rest = divmod(sec, 86400.0) if multi_day else (0.0, sec)
        text = f"{int(rest // 3600):02d}:{int(rest % 3600 // 60):02d}:{int(rest % 60):02d}"
        return f"D{int(day) + 1} {text}" if multi_day else text
    moment = datetime.fromtimestamp(base + sec)
    text = moment.strftime('%H:%M:%S')
    if multi_day:
        text = f"D{(moment.date() - datetime.fromtimestamp(base).date()).days + 1} {text}"
    return text


def _recording_seconds(session_dir: str, fallback: float) -> float:
    """The recording's length (the .ecgh's, as page 1's percentages);
    `fallback` when it cannot be read."""
    try:
        from .file_format import ECGHFileReader
        reader = ECGHFileReader(os.path.join(session_dir, 'recording.ecgh'))
        try:
            return float(reader.duration_sec) or fallback
        finally:
            reader.close()
    except Exception:
        return fallback


def _pair_rates(pairs):
    """A function (start s, end s) -> mean heart rate (bpm) of the HR beat
    pairs (hr_beat_pairs, time order) inside it -- the pairs / their time,
    as page 1's AF HR -- or None without one (a VFib segment: its pairs are
    left out)."""
    if not pairs:
        return lambda a, b: None
    t0 = np.asarray([p[0] for p in pairs], dtype=float)
    t1 = np.asarray([p[1] for p in pairs], dtype=float)
    cum = np.r_[0.0, np.cumsum([p[2] for p in pairs])]

    def rate(a, b):
        i0 = int(np.searchsorted(t0, a, side='left'))
        i1 = int(np.searchsorted(t1, b, side='right'))
        if i1 <= i0 or cum[i1] - cum[i0] <= 0:
            return None
        return 60.0 * (i1 - i0) / (cum[i1] - cum[i0])
    return rate


def _summary_row(name, episodes, recording_sec, rate, merged=True):
    """One lane_summary row of `episodes` [(start s, end s, mean bpm or
    None)]: 'name', 'episodes', 'total_sec' / 'percent' (their time, an
    overlap once when `merged`, of `recording_sec`), 'longest' (s, start,
    end), 'fastest' / 'slowest' (bpm, start; the first when equal), 'first'
    (s). `rate` False: no time / rate columns (pauses)."""
    row: Dict[str, Any] = {'name': name, 'episodes': len(episodes), 'total_sec': None, 'percent': None,
                           'longest': None, 'fastest': None, 'slowest': None, 'first': None}
    if not episodes:
        if rate:
            row['total_sec'], row['percent'] = 0.0, 0.0
        return row
    row['first'] = min(a for a, _b, _r in episodes)
    longest = max(episodes, key=lambda e: (e[1] - e[0], -e[0]))
    row['longest'] = (longest[1] - longest[0], longest[0], longest[1])
    if not rate:
        return row
    spans = [(a, b) for a, b, _r in episodes]
    total = _merged_seconds(spans) if merged else sum(b - a for a, b in spans)
    row['total_sec'] = total
    row['percent'] = 100.0 * total / recording_sec if recording_sec > 0 else 0.0
    rated = [e for e in episodes if e[2] is not None]
    if rated:
        fast = max(rated, key=lambda e: (round(e[2], 6), -e[0]))
        slow = min(rated, key=lambda e: (round(e[2], 6), e[0]))
        row['fastest'], row['slowest'] = (fast[2], fast[0]), (slow[2], slow[0])
    return row


def lane_summary(rate_eps, events, pauses, pairs, recording_sec, pause_sec) -> List[Dict[str, Any]]:
    """The HEART RATE TREND report's event summary, one row per kind
    (_summary_row), as a clinical Holter's episode table: Bradycardia /
    Tachycardia (rate_eps: report_generator.rate_episodes -- their sum is
    page 1's Brady / Tachy time), each EVENT_LANES lane but Pause (its
    segments in `events`, the mean rate of the HR beat pairs inside each),
    then the pauses (page 1's, `pauses` [(s, RR s)]) of `pause_sec` and of
    PAUSE_LONG_SEC or more: count, longest, first."""
    rate = _pair_rates(pairs)
    rows = []
    for name, kind in (('Bradycardia', 'brady'), ('Tachycardia', 'tachy')):
        eps = [(e['start'], e['end'], e['avg']) for e in rate_eps if e['kind'] == kind]
        rows.append(_summary_row(name, eps, recording_sec, True, merged=False))
    for name, _words in EVENT_LANES:
        if name == PAUSE_LANE:
            continue
        eps = [(e['start'], e['end'], rate(e['start'], e['end'])) for e in events if e['lane'] == name]
        rows.append(_summary_row(name, eps, recording_sec, True))
    for limit in (pause_sec, PAUSE_LONG_SEC):
        eps = [(t0, t0 + rr, None) for t0, rr in pauses if rr >= limit]
        rows.append(_summary_row(f'Pause >= {limit:.1f} s', eps, recording_sec, False))
    return rows


def calculate_hr_trend(session_dir: str) -> Optional[Dict[str, object]]:
    """The heart-rate trend of the recording in `session_dir` (module
    docstring); None without its saved beats:
      'duration_sec' -- the last beat's time (s); 'start_epoch';
      'minute' -- trend_minutes; 'rr_t' / 'hr' -- each R-R's end time and
        rate (trend_rr);
      'events' -- [{'lane', 'label', 'start', 'end'}] in time order: the
        lane segments and the pauses ("Pause 2.34 s", first beat to next);
      'beats', 'classes' -- lorenz_beats.saved_beat_classes;
      'min_hr' / 'min_hr_t' / 'max_hr' / 'max_hr_t' / 'avg_hr' -- page 1's
        (None without a readable pair);
      'sinus_max' / 'sinus_min' -- hr_focus's (bpm, s) or None;
      'recording_sec' -- the recording's length (the .ecgh's);
      'multi_day' -- longer than MULTI_DAY_SEC (clock_text);
      'brady_count' / 'tachy_count' -- page 1's Brady / Tachy episodes
        (report_generator.rate_episodes); 'brady_percent' / 'tachy_percent'
        -- their time of the recording, page 1's percentages;
      'pauses' -- page 1's [(s, RR s)];
      'summary' -- lane_summary;
      'hourly' -- one row per hour from the start (the hourly statistics
        sheet's rows): {'hour', 'start', 'end' (s), 'avg', 'min', 'min_t',
        'max', 'max_t' (report_generator.hourly_hr; None without a pair in
        the hour), 'tachy_sec', 'brady_sec' (its part of the episodes)}."""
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
    start_epoch = _recording_start_time(session_dir)
    times = []
    for beat in beats:
        try:
            times.append(float(beat.get('timestamp', 0.0) or 0.0))
        except (TypeError, ValueError):
            continue
    duration = max(times) if times else 0.0
    rr_t, rr_ms = trend_rr(beats, classes)
    hr = 60000.0 / rr_ms if rr_ms.size else np.zeros(0, dtype=float)
    segments = _segments(session_dir)

    # page 1's heart rate and pauses -- one definition for the report's page
    # 1, this page, OVERVIEW / REPLAY and the Utilities cards
    hr_stats, pauses, pairs, rate_eps, hourly, pause_sec = None, [], [], [], {}, 2.0
    try:
        from .report_generator import (PAUSE_SEC, STATS_NO_QRS_LABELS, _hr_min_avg_max, hourly_hr,
                                       pause_list, rate_episodes, saved_hr_pairs)
        pause_sec = PAUSE_SEC
        pairs = saved_hr_pairs(session_dir) or []
        hr_stats = _hr_min_avg_max(pairs) if pairs else None
        rate_eps = rate_episodes(pairs)
        hourly = hourly_hr(pairs)
        no_qrs = [s for s in (_span(x) for x in segments
                              if str(x.get('label', '')) in STATS_NO_QRS_LABELS) if s]
        pauses = pause_list(times, no_qrs)
    except Exception as exc:
        print(f"[HR Trend] page 1 heart rate / pauses unavailable: {exc}")
    sinus_max = sinus_min = None
    try:
        from .hr_focus import hr_focus_points
        focus = hr_focus_points(session_dir)
        sinus_max, sinus_min = focus.get('sinus_max_hr'), focus.get('sinus_min_hr')
    except Exception as exc:
        print(f"[HR Trend] sinus HR unavailable: {exc}")

    events = []
    for segment in segments:
        lane = _lane(segment.get('label'))
        span = _span(segment)
        if lane is None or span is None:
            continue
        events.append({'lane': lane, 'label': str(segment.get('label', lane)),
                       'start': span[0], 'end': span[1]})
    for t0, rr in pauses:
        events.append({'lane': PAUSE_LANE, 'label': f'Pause {rr:.2f} s', 'start': t0, 'end': t0 + rr})
    events.sort(key=lambda e: (e['start'], e['end']))

    recording_sec = _recording_seconds(session_dir, duration)
    brady = [e for e in rate_eps if e['kind'] == 'brady']
    tachy = [e for e in rate_eps if e['kind'] == 'tachy']

    def percent(eps):                # page 1's: the episodes' R-Rs of the recording
        total = sum(rr for e in eps for _t0, rr in e['rrs'])
        return 100.0 * total / recording_sec if recording_sec > 0 else 0.0

    hours = []
    for k in range(max(1, int(np.ceil(recording_sec / 3600.0)))):
        got = hourly.get(k) or {}
        hours.append({'hour': k, 'start': k * 3600.0, 'end': min((k + 1) * 3600.0, recording_sec),
                      'avg': got.get('avg'), 'min': got.get('min'), 'min_t': got.get('min_t'),
                      'max': got.get('max'), 'max_t': got.get('max_t'),
                      'tachy_sec': 0.0, 'brady_sec': 0.0})
    for e in rate_eps:
        for t0, rr in e['rrs']:
            k = int(t0 // 3600)
            if 0 <= k < len(hours):
                hours[k][e['kind'] + '_sec'] += rr

    return {
        'duration_sec': duration,
        'start_epoch': start_epoch,
        'minute': trend_minutes(rr_t, rr_ms, start_epoch, duration),
        'rr_t': rr_t,
        'hr': hr,
        'events': events,
        'beats': beats,
        'classes': classes,
        'min_hr': hr_stats['min'] if hr_stats else None,
        'min_hr_t': hr_stats['min_t'] if hr_stats else None,
        'max_hr': hr_stats['max'] if hr_stats else None,
        'max_hr_t': hr_stats['max_t'] if hr_stats else None,
        'avg_hr': hr_stats['avg'] if hr_stats else None,
        'sinus_max': sinus_max,
        'sinus_min': sinus_min,
        'recording_sec': recording_sec,
        'multi_day': recording_sec > MULTI_DAY_SEC,
        'brady_count': len(brady),
        'tachy_count': len(tachy),
        'brady_percent': percent(brady),
        'tachy_percent': percent(tachy),
        'pauses': pauses,
        'summary': lane_summary(rate_eps, events, pauses, pairs, recording_sec, pause_sec),
        'hourly': hours,
    }
