"""
ecg/holter/report_strips.py
===========================
Report strips -- the whole feature in this one file (2026-12-11, the user:
one new file, its logic in separate functions; the other files only call
into it). Four parts:

  PART 1  The strips file, one strip, the Add Event popup's defaults
  PART 2  Auto strips: where each one goes, from the report's own numbers
  PART 3  The report's ECG STRIPS pages (just before Full Disclosure)
  PART 4  Full Disclosure: the dashed boxes and the controller (add / edit /
          delete, Undo, right-click menu, the auto strips on a worker thread,
          the popup's "Instant print" / "Export as pdf")

What a strip is (the user's decisions, 2026-12-11):
  * A fixed stretch of the recording that goes into the report as an ECG
    strip: start and end in the recording's own (system) time, HH:MM:SS.
    A strip the doctor adds starts at the Add Event popup's "Strip start
    time" and lasts its "Print Len." (default 7 s, as an event in Full
    Disclosure); it is not moved to centre on an event. Print Len. is a
    whole number of printed rows of the popup's "Print orientation"
    (2026-12-18, E82): Vertical 7, 14, ... 70 s (rows of 7 s), Horizontal
    10, 20, ... 100 s (rows of 10 s) -- ROW_SEC, print_lengths().
  * Default leads II + V1 + V5 (DEFAULT_STRIP_LEADS): II shows the P wave,
    V1 the P / flutter waves and the bundle branch pattern, V5 the ST
    segment. The popup's "3-CH" choice uses them.
  * In the report each strip has a 1 minute context line under it
    (CONTEXT_SEC); the ECG STRIPS pages come right before Full Disclosure.
  * In Full Disclosure every strip of the report is a dashed box over the
    strips (ReportStripOverlay) tagged "STRIP  label  start - end" (the
    doctor's) or "AUTO  ..." (auto), so the doctor sees it is already in the
    report. Right-click inside the box: "Edit strip" (the Add Event popup,
    filled in) and "Delete strip" / "Delete auto strip". Each one is a Full
    Disclosure Undo step.

Saved in the recording folder as STRIPS_FILENAME (report_strips.json):
    {"version": 1, "strips": [ {strip}, ... ],
     "deleted_auto": [ {"kind", "event_sec", "label", "deleted"}, ... ]}
one {strip} per strip the doctor added or edited, see make_strip(); one
"deleted_auto" entry per kind of an auto strip the doctor deleted
(is_deleted). Auto strips themselves are not saved. Not an analysis cache:
re-analysis never deletes it (recording_analysis._RESULT_FILES does not
list it).

PART 2 -- the auto strips, one per finding, where the report prints it:
  kind            label                       from (the report's own numbers)
  max_hr          Max HR <bpm>                page 1 Heart Rate box: the fastest mean of
                                              5 beats in a row (recording_stats 'hr')
  min_hr          Min HR <bpm>                the slowest one
  longest_rr      Longest RR <ms> /           page 1 "Longest RR Interval" (longest_rr);
                  Longest pause <s>           "pause" when >= PAUSE_SEC (2.0 s)
  longest_v_run   Longest V run <n>, <bpm>    page 1 VE box: 3+ V beats in a row faster
                                              than 100 bpm (fast_run_parts), most beats
  fastest_v_run   Fastest V run <n>, <bpm>    the same runs, the highest rate
  longest_sv_run  Longest SV run ...          page 1 SVE box, the same rules for S beats
  fastest_sv_run  Fastest SV run ...
  af              Atrial Fibrillation onset   page 1 AF / Flutter box's episodes
                  (longest episode <time>)    (report_generator.af_episodes): the
                                              longest Atrial Fibrillation one
  afl             Atrial Flutter onset        the longest Atrial Flutter one -- each
                  (longest episode <time>)    type its own strip since 2026-12-30 (the
                                              user: "AF and AFL ki alag strips kr do";
                                              was one strip, the longest of the two)
  st_elevation    Max ST Elevation <mV>       ST ANALYSIS page: the episode with the highest
                  (<lead>)                    ST (the doctor's ST TENDENCY changes applied),
                                              at the 10 s frame of its largest change
  st_depression   Max ST Depression <mV>      the lowest
                  (<lead>)
  The two ST strips are printed on the ST ANALYSIS pages, not the ECG
  STRIPS pages (st_strip_flowables; 2026-12-28, E94, the user: "ST
  analysis me hi rhega ye").
  When the longest and the fastest run are the same run, one strip carries
  both names. A finding the recording does not have gives no strip.
  * Every rule follows the report (the user: "usi niyam par"): every strip
    is printed whether or not "Auto Arrhythmia Detection" was clicked (the
    report prints those numbers either way) -- AF / Flutter too since
    2026-12-30 (E100 (6): the report reads the rhythms without the click;
    before, AF / Flutter only after it).
  * The strip starts on the event's own second: the whole second of
    system time at or before the event (the finding's first beat / the
    episode's start), so the event sits 0-1 s after the strip's start and
    the strip's printed start is the time Full Disclosure shows for the
    event (2026-12-30, the user: Full Disclosure shows AF from 12:26:20,
    "saari auto strips ko Fd me dashed vala bhi sahi start time k
    according bnao or auto strip vala report me bhi"; before, the strip
    started 2 s before the event -- 2026-12-23_12-22-57 AF strip from
    12:26:18). Its printed start, its first second mark and its dashed
    box in Full Disclosure are the same second, as a manual strip's
    (make_strip, the popup's whole seconds). Only an ST strip keeps
    ST_EVENT_AT_SEC (2 s) before its event: its event is not a start but
    the middle of the frame with the episode's largest ST
    change (ischemia_detection 'st_max_sec'; was the episode's start until
    2026-12-28, E94), so the 7 s lie inside that frame. The strip is
    7 s (DEFAULT_STRIP_SEC), longer when the finding itself is longer (the 5
    beats of a slow Min HR, a long pause, a run) so it ends AFTER_SEC after
    it. A longer auto strip is printed in continuous rows; it is not cut to
    an arbitrary maximum. At the recording's end the strip is moved back so
    it keeps its length when possible.
  * Leads II + V1 + V5; an ST strip adds the lead with the episode's largest
    ST change as a 4th row only when it is not one of them (E94, the user:
    "4th row me max wali lead agar II, V1, V5 me se koi nhi ho toh hi").
  * Worked out again from the saved results every time (the report, Full
    Disclosure), so re-running a detection or relabelling beats moves the
    auto strips with it; the doctor's own strips are never touched. A
    deleted auto strip stays out unless the finding moves (another beat
    becomes the Max HR ...), which is a new strip; "Edit strip" on an auto
    strip saves it as the doctor's own strip and leaves the auto one out the
    same way.
  * Reads saved results only (the PVC / PAC beats, the auto segments,
    Asystole, the ST episodes): compute_auto_strips() gives None while one
    of them is not saved, never runs a detection.

PART 3 -- what the ECG STRIPS pages print (strip_flowables):
  * "ECG STRIPS" title and an index: No., start - end (system time),
    length, label, leads, Manual / Auto, note. The auto strips not deleted
    first, then the doctor's strips (strips_for_report), each in start-time
    order (2026-12-18, E82, the user: "phele auto strips fir manual marked
    strips"; were all in start-time order). Not the two Max ST strips: they
    are on the ST ANALYSIS pages (st_strip_flowables, below; E94).
  * The ST ANALYSIS page's Max ST strips (st_strip_flowables; 2026-12-28,
    E94, the user: "naya page mat jodna, jo table hai ST vali ussi k uper
    daal do"): above the ST Event list, the Max ST Elevation strip and the
    Max ST Depression strip -- both when the recording has both kinds of
    episode, else the one it has -- 7 s, leads II + V1 + V5 (+ the
    episode's largest-change lead as a 4th row when not one of them), as
    tall as the ECG STRIPS pages' strips (_row_height_mm), each with a
    one-line header (no episode span: the ST Event list has it) and no
    context line. One strip, the ST Event list's 5 rows, T wave and the
    Conclusion fit the page; with both strips the list goes on to the next.
    No ST episode: one empty strip (paper, the three lead names) with a
    faded "No Max ST episode" across it; ST episodes but the doctor deleted
    their strips in Full Disclosure: the same, "Max ST strip deleted in
    Full Disclosure". Images report_st_strip_<n>.png next to the recording.
  * Each strip: a header (label, start - end, length, leads, average HR,
    Manual / Auto, note) and the strip on ECG paper at true size -- 25 mm/s,
    each lead at its own gain from the Add Event popup (10 mm/mV unless
    changed), 1 mm / 5 mm grid -- with:
      - above each beat its HR (bpm) and RR (ms) and, for a beat that is
        not normal, its letter (V, S, P) -- the PVC / PAC detector's beats
        with the doctor's beat labels (ectopic_beats_detector +
        beat_label_edits), as the rest of the report; the HR / RR the
        detector's, and for an unreadable 'Q' beat (no RR of its own to
        trust) the one the Full Disclosure screen shows for it (its own
        beats, report_generator._full_disclosure_beat_times; 2026-12-18,
        E85: a strip in 50 Hz hum, all 'Q', showed no numbers and "Avg HR
        --" where Full Disclosure showed them all); the numbers and the
        "HR" / "ms" row names bold black 6 pt (BEAT_TEXT_PT), the image at
        STRIP_DPI; a beat at the
        piece's edge has its numbers moved inside the paper, or left out
        when they would then sit on the next beat's;
      - the system time of every second under the leads;
      - under the strip, a 1 minute context line with the strip's own
        stretch boxed (CONTEXT_SEC), and the context's start / end time; its
        lead the popup's "Preview channel" ("Auto", or a lead the recording
        has not: the strip's first lead; 2026-12-17, E79).
    The strip is printed in rows one under the other, by the popup's
    "Print orientation" (strip_orientation; 2026-12-18, E82, the user:
    "horizontal me ussi according chapna chaiye report me strip"):
      - Vertical: upright A4 pages, rows of at most 7 s (175 mm -- what the
        page's width holds at 25 mm/s);
      - Horizontal: landscape A4 pages, rows of at most 10 s (250 mm); with
        6 or more leads the leads' rows are lower than on an upright page
        (_row_height_mm), so a one-row strip still fits one page.
    A strip longer than one row is cut into continuous rows of the selected
    orientation (7 s vertical, 10 s horizontal); only the final row may be
    shorter. The popup's Print Len. is whole rows (print_lengths), so these
    are full rows for normal manual strips (70 s: 10 x 7 s). The context
    line, as wide as a row, is under the last row. In the report a horizontal strip starts a
    landscape page (the report's page template `landscape_template`) and the
    next upright strip a new upright page. Lead names sit inside the paper,
    top-left of each lead's row.
  * Signal: Full Disclosure's own display filtering
    (holter_widgets.display_filter_block: 50 Hz cleanup and notches,
    baseline wander removal bridged across the PVC beats, 0.5 Hz high-pass,
    smoothing) -- the strip looks as the doctor saw it when adding it; mV at
    the recorder's scale (ischemia_detection._SCREEN_ADC_PER_MV). 0.5-40 Hz
    (as the report's R-on-T strip) only if that filter cannot be loaded.
    The popup's Lead exchange is applied (_lead_exchange): "Limb
    electrodes" -- one of the three limb electrode swaps undone exactly
    (LIMB_SWAPS: RA / LA: I inverted, II <-> III, aVR <-> aVL; LA / LL:
    I <-> II, III inverted, aVL <-> aVF; RA / LL: I <-> -III, II inverted,
    aVR <-> aVF; V1-V6 never change) -- and "Chest lead exchange" (the two
    chosen chest leads swapped); the strip's header line says which
    (lead_exchange_text; 2026-12-17, E78).
  * Not used yet: the popup's Strip Display Type. The strip's average HR in its
    header is always worked out from its beats (the popup has no HR box
    since 2026-12-17, E81).
  * One strip on its own page(s), for the popup's "Export as pdf" /
    "Instant print" (strip_pdf; 2026-12-17, E80): its block as on these
    pages under an "ECG STRIP" title (no index), with the report's header
    line (recording start date / time, patient name) and footer; landscape
    pages for a horizontal strip, and printed on landscape sheets
    (_print_pdf; 2026-12-18, E82); its images in a temporary folder.
  * Images are written next to the recording as report_strip_<n>_<k>.png
    (the report's other charts are written there too; the PREVIEW tab's data
    key leaves .png files out). Old ones are removed first.

Who calls what:
  holter_full_disclosure.HolterFullDisclosureDialog
      _build_ui                      -> ReportStripController(self, canvas_frame)
      _update_canvases, _refresh_segment_overlay, the canvas frame's resize
                                     -> controller.sync_overlay()
      eventFilter (right-click)      -> controller.strip_at_sec(), add_menu_actions(),
                                        show_strip_menu()
      _snapshot_state / _undo_last_action
                                     -> controller.snapshot() / controller.restore()
  holter_full_disclosure.HolterToolHandlers._on_event_added (Add Event popup)
                                     -> controller.add_from_dialog(); "Instant print" /
                                        "Export as pdf": controller.output_from_dialog()
  holter_full_disclosure.HolterToolHandlers.handle_add_event (popup open)
                                     -> controller.set_preview() (the popup's strip
                                        as a dashed box, << / >> move it)
  add_event_dialog.AddEventDialog    -> DEFAULT_STRIP_LEADS, load_dialog_defaults(),
                                        save_dialog_defaults()
  report_generator._generate_pdf_report (just before FULL DISCLOSURE)
                                     -> strip_flowables(landscape_template='Landscape')
                                        (its page templates:
                                        _build_with_page1_frame)
  report_generator._generate_pdf_report (ST ANALYSIS, after the ST / T
  Conclusion)                        -> st_strip_flowables()
  panels.holter_edit_preview          prints a landscape page on a landscape sheet
                                        (_paint_pages)
"""

import copy
import glob
import json
import math
import os
import threading
import time
import uuid
from datetime import datetime
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PyQt5.QtCore import Qt, QPoint, QRectF, QTimer
from PyQt5.QtGui import QColor, QFont, QPainter, QPen
from PyQt5.QtWidgets import QWidget


# ======================================================================
# PART 1  The strips file, one strip, the Add Event popup's defaults
# ======================================================================

STRIPS_FILENAME = 'report_strips.json'
STRIPS_VERSION = 1
DEFAULT_STRIP_LEADS = ('II', 'V1', 'V5')
# The Add Event popup's "Limb electrodes" list (2026-12-17, E78; was one
# "limb lead reversal" box, RA / LA only): the limb electrode swaps that can
# be undone exactly on the strip (_lead_exchange) -- (code, popup text);
# '' none. A swap with RL (the ground) is not here: it loses a lead's signal.
LIMB_SWAPS = (('', 'None'), ('RA-LA', 'RA ⇄ LA'), ('LA-LL', 'LA ⇄ LL'), ('RA-LL', 'RA ⇄ LL'))
DEFAULT_STRIP_SEC = 7
# The popup's "Print orientation" (2026-12-18, E82, the user: vertical "7 14
# 21 28 35 42 49 56 63 70 secs", horizontal "10 20 30 40 50 60 70 80 90
# 100 secs"): the seconds of one printed row -- what the page's width holds
# at 25 mm/s: upright A4 175 mm = 7 s, landscape A4 250 mm = 10 s -- and
# the popup's Print Len. list, whole rows up to PRINT_ROWS (print_lengths)
ROW_SEC = {'vertical': 7, 'horizontal': 10}
PRINT_ROWS = 10
CONTEXT_SEC = 60                    # the report's context line under each strip (PART 3)
_DEFAULTS_SETTING = 'holter_strip_defaults'   # SettingsManager key: the popup's "Set as default"

# The dashed box: one colour that reads on the dark and the paper (Graph) display.
STRIP_BOX_COLOR = '#2EA8FF'
AUTO_TAG_COLOR = '#FFC14D'          # an auto strip's tag text ("AUTO ...")
PREVIEW_SOURCE = 'preview'          # the open Add Event popup's strip (set_preview), not saved
AUTO_CHECK_SEC = 1.5                # Full Disclosure looks for changed results at most this often


def strip_orientation(strip: Optional[dict]) -> str:
    """A strip's "Print orientation": 'horizontal', else 'vertical' (also
    a strip saved without one)."""
    return 'horizontal' if (strip or {}).get('orientation') == 'horizontal' else 'vertical'


def print_lengths(orientation: str) -> List[int]:
    """The popup's Print Len. list for an orientation: whole rows of
    ROW_SEC, 1 to PRINT_ROWS of them (7, 14, ... 70 s / 10, 20, ... 100 s)."""
    row = ROW_SEC.get(orientation, ROW_SEC['vertical'])
    return [row * k for k in range(1, PRINT_ROWS + 1)]


# ----------------------------------------------------------------------
# The strips file
# ----------------------------------------------------------------------
def strips_path(session_dir: str) -> str:
    return os.path.join(session_dir, STRIPS_FILENAME)


def _read_file(session_dir: str) -> dict:
    try:
        with open(strips_path(session_dir), 'r', encoding='utf-8') as f:
            data = json.load(f)
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def load_strips(session_dir: str) -> List[dict]:
    """The recording's saved strips -- the doctor's own (oldest first); []
    when there are none or the file cannot be read."""
    strips = _read_file(session_dir).get('strips')
    if not isinstance(strips, list):
        return []
    return [s for s in strips if isinstance(s, dict) and 'start_sec' in s and 'end_sec' in s]


def load_deleted_auto(session_dir: str) -> List[dict]:
    """The auto strips the doctor deleted ({"kind", "event_sec", ...} each;
    is_deleted, PART 2)."""
    deleted = _read_file(session_dir).get('deleted_auto')
    if not isinstance(deleted, list):
        return []
    return [d for d in deleted if isinstance(d, dict) and 'kind' in d and 'event_sec' in d]


def save_strips(session_dir: str, strips: List[dict], deleted_auto: Optional[List[dict]] = None) -> bool:
    """Write the strips and the deleted auto strips (`deleted_auto` None:
    the file's own kept) via a temporary file, so a crash never leaves half
    a file. False when it could not be written."""
    if deleted_auto is None:
        deleted_auto = load_deleted_auto(session_dir)
    path = strips_path(session_dir)
    tmp = path + '.tmp'
    try:
        with open(tmp, 'w', encoding='utf-8') as f:
            json.dump({'version': STRIPS_VERSION, 'strips': strips, 'deleted_auto': deleted_auto},
                      f, indent=2)
        os.replace(tmp, path)
        return True
    except OSError as e:
        print(f"[Report Strips] Could not save {path}: {e}")
        return False


def clock_text(recording_start_epoch: float, sec: float) -> str:
    """HH:MM:SS system time of `sec` seconds into the recording. To the
    millisecond first: a strip starting on a whole second (start - the
    recording's start, saved to 3 decimals) can add up to 0.9996 of the
    second before, which the cut to HH:MM:SS would print one second early."""
    return datetime.fromtimestamp(round(float(recording_start_epoch) + float(sec), 3)).strftime('%H:%M:%S')


def system_second_floor(recording_start_epoch: float, sec: float) -> float:
    """Seconds into the recording of the whole second of system time at or
    before `sec` (a recording rarely starts on a whole second:
    2026-12-23_12-22-57 started at 12:22:57.716). 1 ms of slack for the
    3 decimals strips are saved with."""
    t0 = float(recording_start_epoch)
    return math.floor(t0 + float(sec) + 1e-3) - t0


def make_strip(data: dict, recording_start_epoch: float, duration_sec: float,
               old: Optional[dict] = None) -> Optional[dict]:
    """A strip from the Add Event popup's data (AddEventDialog._collect_event_data):
    start = the popup's "Strip start time" (whole seconds of system time),
    end = start + "Print Len.", cut at the recording's end. `old`: the strip
    being edited (keeps its id, source and creation time). None when the
    start lies outside the recording."""
    start_sec = float(data.get('timestamp', 0)) - float(recording_start_epoch)
    if start_sec < 0.0 and start_sec > -1.0:
        start_sec = 0.0             # the popup keeps whole seconds; the recording may start mid-second
    if start_sec < 0.0 or start_sec >= float(duration_sec):
        return None
    length = float(data.get('print_length_sec') or DEFAULT_STRIP_SEC)
    end_sec = min(start_sec + length, float(duration_sec))
    now = datetime.now().isoformat(timespec='seconds')
    strip = {
        'id': (old or {}).get('id') or uuid.uuid4().hex,
        'source': (old or {}).get('source', 'manual'),
        'start_sec': round(start_sec, 3),
        'end_sec': round(end_sec, 3),
        'length_sec': round(end_sec - start_sec, 3),
        # what the popup showed: its start time (epoch seconds) and Print Len.
        # -- the Edit popup is filled from these, not from start_sec
        'start_epoch': int(data.get('timestamp', 0)),
        'print_length_sec': int(round(length)),
        'start_time': clock_text(recording_start_epoch, start_sec),
        'end_time': clock_text(recording_start_epoch, end_sec),
        'label': str(data.get('label', '')),
        'note': str(data.get('note', '') or ''),
        # (no 'hr' since 2026-12-17, E81: the popup has no HR box; the
        # report prints the average HR of the strip's beats)
        'leads': list(data.get('selected_channels') or DEFAULT_STRIP_LEADS),
        'gains': dict(data.get('channel_gains') or {}),
        'channel_mode': data.get('channel_mode', '3-CH'),
        'orientation': data.get('orientation', 'vertical'),
        'display_type': data.get('display_type', 'Default'),
        'preview_channel': data.get('preview_channel', 'Auto'),
        'limb_swap': limb_swap_of(data),
        'limb_reversal': limb_swap_of(data) == 'RA-LA',    # the field before E78: RA / LA reversed
        'chest_exchange': bool(data.get('chest_exchange', False)),
        'chest_from': data.get('chest_from'),
        'chest_to': data.get('chest_to'),
        'created': (old or {}).get('created') or now,
        'modified': now,
    }
    return strip


def same_strip(a: dict, b: dict) -> bool:
    """Same stretch, leads and label (the second click on Add Event for
    the same strip)."""
    return (abs(float(a.get('start_sec', 0)) - float(b.get('start_sec', 0))) < 0.5
            and abs(float(a.get('end_sec', 0)) - float(b.get('end_sec', 0))) < 0.5
            and list(a.get('leads') or []) == list(b.get('leads') or [])
            and a.get('label') == b.get('label'))


# ----------------------------------------------------------------------
# The popup's "Set as default"
# ----------------------------------------------------------------------
_DEFAULT_KEYS = ('print_length_sec', 'orientation', 'preview_channel', 'display_type',
                 'channel_mode', 'selected_channels', 'channel_gains')


def _settings():
    try:
        from utils.settings_manager import SettingsManager
    except ImportError:
        try:
            from ecg.utils.settings_manager import SettingsManager
        except ImportError:
            return None
    try:
        return SettingsManager()
    except Exception:
        return None


def load_dialog_defaults() -> dict:
    """The popup settings saved with "Set as default" ({} when none)."""
    s = _settings()
    if s is None:
        return {}
    try:
        d = s.get_setting(_DEFAULTS_SETTING, {}) or {}
        return {k: d[k] for k in _DEFAULT_KEYS if k in d}
    except Exception:
        return {}


def save_dialog_defaults(data: dict) -> bool:
    """Keep the popup's length, orientation, preview channel, display type,
    channel mode, leads and gains for the next strips. Not the time, label
    or note -- those belong to one strip."""
    s = _settings()
    if s is None:
        return False
    try:
        s.set_setting(_DEFAULTS_SETTING, {k: data.get(k) for k in _DEFAULT_KEYS})
        return True
    except Exception as e:
        print(f"[Report Strips] Could not save the strip defaults: {e}")
        return False


# ======================================================================
# PART 2  Auto strips (where each one goes)
# ======================================================================
ST_EVENT_AT_SEC = 2.0       # a Max ST strip only: its event (the middle of the largest-change frame) this far into it; every other strip starts on its event's own second
AFTER_SEC = 1.0             # a longer finding: the strip ends this far after it
SAME_EVENT_SEC = 1.0        # a deleted auto strip: the same kind within this of its event

# The order the kinds are listed in (and their strips made in).
AUTO_KINDS = ('max_hr', 'min_hr', 'longest_rr', 'longest_v_run', 'fastest_v_run',
              'longest_sv_run', 'fastest_sv_run', 'sinus_brady', 'sinus_tachy',
              'af', 'afl', 'st_elevation', 'st_depression')
# The Max ST strips: printed on the ST ANALYSIS pages (st_strip_flowables),
# not the ECG STRIPS pages (2026-12-28, E94).
ST_STRIP_KINDS = ('st_elevation', 'st_depression')

# The saved results the auto strips come from: a change to one of these
# files (a re-analysis, a beat relabelled, a segment edited / deleted, an AF
# episode marked by hand, an ST TENDENCY change) works them out again. The
# Auto Arrhythmia button's file is not one since 2026-12-30: the segments
# are read without it (report_generator._load_auto_segment_events).
_INPUT_FILES = ('recording.ecgh', 'analysis_done.json',
                'ectopic_beats_cache.json', 'beat_label_edits.json',
                'auto_segments_cache.json', 'relabeled_auto_segments.json',
                'deleted_auto_segments.json', 'asystole_segments_cache.json',
                'manual_segments.json',
                'ischemia_cache.json', 'st_tendency.json')

_auto_cache: Dict[str, Tuple[tuple, List[dict]]] = {}      # session dir -> (fingerprint, strips)
_auto_cache_lock = threading.Lock()


# ----------------------------------------------------------------------
# Auto strips: when to work them out again
# ----------------------------------------------------------------------
def input_fingerprint(session_dir: str) -> tuple:
    """(name, size, mtime) of each input file (None when missing) -- equal
    fingerprints, equal auto strips. ~0.1 ms."""
    out = []
    for name in _INPUT_FILES:
        try:
            st = os.stat(os.path.join(session_dir, name))
            out.append((name, st.st_size, st.st_mtime_ns))
        except OSError:
            out.append((name, None))
    return tuple(out)


def _deleted_kind(d: dict):
    """The kind of a "deleted_auto" entry. One saved before AF and Flutter
    had their own strips (2026-12-30) says 'af' for a Flutter strip too --
    its label tells ("Atrial Flutter onset ..."): 'afl', so that strip
    stays deleted."""
    kind = d.get('kind')
    if kind == 'af' and 'flutter' in str(d.get('label', '') or '').lower():
        return 'afl'
    return kind


def is_deleted(strip: dict, deleted: Sequence[dict]) -> bool:
    """True when the doctor deleted this auto strip (report_strips.json
    "deleted_auto": the same kind (_deleted_kind), its event within
    SAME_EVENT_SEC)."""
    kinds = set(strip.get('auto_kinds') or [])
    ev = float(strip.get('event_sec', 0.0) or 0.0)
    for d in deleted or []:
        try:
            if _deleted_kind(d) in kinds and abs(float(d.get('event_sec', 0.0)) - ev) <= SAME_EVENT_SEC:
                return True
        except (TypeError, ValueError, AttributeError):
            continue
    return False


# ----------------------------------------------------------------------
# Auto strips: working them out
# ----------------------------------------------------------------------
def compute_auto_strips(session_dir: str) -> Optional[List[dict]]:
    """Every auto strip of the recording (deleted ones too -- see
    is_deleted), in AUTO_KINDS order; None while the saved results are not
    there yet. Kept in memory per input_fingerprint(): the report and Full
    Disclosure ask for the same thing. Safe to call from a worker thread."""
    path = os.path.join(session_dir or '', 'recording.ecgh')
    if not session_dir or not os.path.exists(path):
        return None
    fp = input_fingerprint(session_dir)
    with _auto_cache_lock:
        hit = _auto_cache.get(session_dir)
        if hit is not None and hit[0] == fp:
            return [dict(s) for s in hit[1]]
    if not _results_saved(path):
        return None
    try:
        strips = _work_out(session_dir, path)
    except Exception as e:
        import traceback
        print(f"[Auto Strips] Could not work out the auto strips: {e}")
        traceback.print_exc()
        return None
    with _auto_cache_lock:
        _auto_cache[session_dir] = (fp, strips)
    return [dict(s) for s in strips]


def strips_for_report(session_dir: str) -> List[dict]:
    """The report's strips: the doctor's own (report_strips.json) and the
    auto strips the doctor has not deleted."""
    out = list(load_strips(session_dir))
    deleted = load_deleted_auto(session_dir)
    out += [s for s in (compute_auto_strips(session_dir) or []) if not is_deleted(s, deleted)]
    return out


def _results_saved(path: str) -> bool:
    """The PVC / PAC beats, the auto segments and Asystole are saved (the
    report's numbers below would run a detection otherwise)."""
    try:
        from .ectopic_beats_detector import get_cached_ectopic_beats
        from .auto_segment_arrthymia_detection import get_cached_asystole, get_cached_detection
        return (get_cached_ectopic_beats(path) is not None and get_cached_detection(path) is not None
                and get_cached_asystole(path) is not None)
    except Exception as e:
        print(f"[Auto Strips] Saved results unavailable: {e}")
        return False


def _work_out(session_dir: str, path: str) -> List[dict]:
    from .report_generator import HR_AVG_BEATS, PAUSE_SEC, recording_stats
    stats = recording_stats(session_dir)
    if not stats:
        return []
    rec_start = float(stats.get('start_time', 0.0) or 0.0)
    duration = float(stats.get('duration_sec', 0.0) or 0.0)
    found = []          # (kinds, label, event s, finding's own length s, hr, extra leads)

    hr = stats.get('hr') or {}
    if hr.get('max'):
        found.append((['max_hr'], f"Max HR {hr['max']:.0f} bpm", hr['max_t'],
                      (HR_AVG_BEATS - 1) * 60.0 / hr['max'], hr['max'], []))
    if hr.get('min'):
        found.append((['min_hr'], f"Min HR {hr['min']:.0f} bpm", hr['min_t'],
                      (HR_AVG_BEATS - 1) * 60.0 / hr['min'], hr['min'], []))

    rr_ms = float(stats.get('longest_rr_ms', 0.0) or 0.0)
    if rr_ms > 0:
        label = (f"Longest pause {rr_ms / 1000.0:.2f} s" if rr_ms >= PAUSE_SEC * 1000.0
                 else f"Longest RR {rr_ms:.0f} ms")
        found.append((['longest_rr'], label, stats.get('longest_rr_t', 0.0), rr_ms / 1000.0, None, []))

    runs = _fast_runs(session_dir, path) or {}
    for code, name in (('V', 'V run'), ('S', 'SV run')):
        key = 'v_run' if code == 'V' else 'sv_run'
        longest, fastest = _longest_and_fastest(runs.get(code) or [])
        if longest is None:
            continue
        if fastest is not None and abs(fastest[2] - longest[2]) < 1e-6:
            pairs = [(['longest_' + key, 'fastest_' + key], f"Longest + fastest {name}", longest)]
        else:
            pairs = [(['longest_' + key], f"Longest {name}", longest)]
            if fastest is not None:
                pairs.append((['fastest_' + key], f"Fastest {name}", fastest))
        for kinds, title, (n, bpm, t0) in pairs:
            found.append((kinds, f"{title} {n} beats, {bpm:.0f} bpm", t0,
                          (n - 1) * 60.0 / bpm if bpm > 0 else 0.0, bpm, []))

    sinus_rates = _longest_sinus_rate_episodes(session_dir)
    for kind, episode in sinus_rates.items():
        if episode is None:
            continue
        a0, a1, label = episode
        found.append(([kind], f"{label} episode ({_dur_text(a1 - a0)})",
                      a0, max(0.0, a1 - a0), None, []))

    # one strip per type: the longest Atrial Fibrillation and the longest
    # Atrial Flutter episode (2026-12-30, the user: "AF and AFL ki alag
    # strips kr do"; was one strip, the longest of the two together)
    for kind, episode in _longest_af_by_type(session_dir).items():
        if episode is None:
            continue
        a0, a1, label = episode
        found.append(([kind], f"{label} onset (longest episode {_dur_text(a1 - a0)})", a0, 0.0, None, []))

    found += _st_found(_st_extremes(path, session_dir))

    return [_strip(kinds, label, ev, span, hr_val, extra, rec_start, duration)
            for kinds, label, ev, span, hr_val, extra in found]


def _st_found(extremes: List[Tuple[str, dict]]) -> list:
    """_work_out's entries of the Max ST strips (_st_extremes' episodes):
    "Max ST Elevation +0.25 mV (V2)" (the value '_max_mv', as the ST
    ANALYSIS table prints it), the event at the middle of the frame
    of the largest change ('_max_sec'), the largest-change lead added to
    II / V1 / V5 when not one of them (_strip)."""
    return [([kind], f"Max {ep['label']} {float(ep['_max_mv']):+.2f} mV ({ep['_lead']})",
             float(ep['_max_sec']), 0.0, None, [ep['_lead']]) for kind, ep in extremes]


def _strip(kinds: List[str], label: str, event_sec: float, span_sec: float, hr_val,
           extra_leads: List[str], rec_start: float, duration: float) -> dict:
    """One auto strip in make_strip()'s shape (PART 1), plus 'auto_kinds'
    and 'event_sec'. Start: the event's own second -- the whole second of
    system time at or before the event (system_second_floor), the second
    Full Disclosure shows for it; a Max ST strip (ST_STRIP_KINDS, event =
    the middle of a frame) ST_EVENT_AT_SEC before its event instead (the
    recording's first sample when that is before it). Length: DEFAULT_STRIP_SEC (7 s),
    or longer -- whole seconds -- to AFTER_SEC (1 s) after the finding's
    end (event + `span_sec`). At the recording's end moved back (on a
    whole second), the same length."""
    event_sec = float(event_sec or 0.0)
    span_sec = max(0.0, float(span_sec or 0.0))
    lead_in = ST_EVENT_AT_SEC if set(kinds) & set(ST_STRIP_KINDS) else 0.0
    start = max(0.0, system_second_floor(rec_start, event_sec - lead_in))
    length = float(max(DEFAULT_STRIP_SEC,
                       math.ceil(event_sec + span_sec + AFTER_SEC - start - 1e-3)))
    if start + length > duration:
        # at the end: moved back, same length
        start = max(0.0, system_second_floor(rec_start, duration - length))
    end = min(duration, start + length)
    leads = list(DEFAULT_STRIP_LEADS) + [l for l in extra_leads if l and l not in DEFAULT_STRIP_LEADS]
    return {
        'id': f"auto:{kinds[0]}:{event_sec:.3f}",
        'source': 'auto',
        'auto_kinds': list(kinds),
        'event_sec': round(event_sec, 3),
        'start_sec': round(start, 3),
        'end_sec': round(end, 3),
        'length_sec': round(end - start, 3),
        'start_epoch': int(math.floor(rec_start + start + 1e-3)),   # whole second (Edit popup)
        'print_length_sec': int(round(length)),
        'start_time': clock_text(rec_start, start),
        'end_time': clock_text(rec_start, end),
        'label': label,
        'note': '',
        'hr': int(round(hr_val)) if hr_val else 0,
        'leads': leads,
        'gains': {},
        'channel_mode': '3-CH' if len(leads) == 3 and tuple(leads) == tuple(DEFAULT_STRIP_LEADS) else 'Custom',
        'orientation': 'vertical',
        'display_type': 'Default',
        'preview_channel': 'Auto',
        'limb_swap': None,
        'limb_reversal': False,
        'chest_exchange': False,
        'chest_from': None,
        'chest_to': None,
    }


def _dur_text(sec: float) -> str:
    """HH:MM:SS, whole seconds cut -- as report page 1 prints the AF /
    Flutter "Longest" (51.7 s: 00:00:51)."""
    h, rem = divmod(max(0, int(sec)), 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


# ----------------------------------------------------------------------
# Auto strips: the V / SV runs, as report page 1 finds them
# ----------------------------------------------------------------------
def _fast_runs(session_dir: str, path: str) -> Optional[Dict[str, List[Tuple[int, float, float]]]]:
    """{'V': [...], 'S': [...]}: (beats, s of the first, mean RR s) of every
    fast part of every 3+ V (S) stretch -- the same steps as
    report_generator._generate_pdf_report's VE / SVE boxes: the detector's
    beats with the doctor's labels (pattern_beats), every beat of a VT (SVT)
    segment a V (S) beat and an Artifact / unreadable one 'Q'
    (lorenz_beats.beat_classes), an unreadable stretch inside one VT / SVT
    segment bridged (bridged_unreadable_beats), the patterns
    (label_beat_sequences), each stretch cut where it slows
    (fast_run_parts). None when the beats are not saved."""
    from .ectopic_beats_detector import get_cached_ectopic_beats, pattern_beats
    from .beat_label_edits import apply_beat_edits
    from .auto_segment_arrthymia_detection import get_cached_detection
    from .auto_segment_edits import apply_edits_to_segments
    from .lorenz_beats import beat_classes
    from .holter_summary_calc import label_beat_sequences
    from .report_generator import (LONGEST_RUN_MIN_BEATS, bridged_unreadable_beats, fast_run_parts,
                                   junctional_premature_out_of_sve)
    raw = get_cached_ectopic_beats(path)
    if raw is None:
        return None
    raw = apply_beat_edits(raw, session_dir)
    beats = pattern_beats(raw)
    for g, r in zip(beats, raw):
        if r.get('edited'):
            g['edited'] = True
    segments = apply_edits_to_segments(get_cached_detection(path), session_dir) or []
    beats.sort(key=lambda b: float(b.get('timestamp', 0.0) or 0.0))
    classes = beat_classes(beats, segments)
    for b, c in zip(beats, classes):
        if c in ('V', 'S') and b.get('label') in ('N', 'S', 'V'):
            b['label'] = c
        elif c in ('X', 'U', 'Other') and b.get('label') != 'P':
            b['label'] = 'Q'
    # as page 1: a junctional premature beat is no SV run beat
    junctional_premature_out_of_sve(beats, classes)
    seq = beats
    bridged = bridged_unreadable_beats(beats, segments)
    if bridged:
        seq = [b for b in beats if id(b) not in bridged]
    label_beat_sequences(seq)
    pos = {id(b): k for k, b in enumerate(beats)}
    runs: Dict[str, List[Tuple[int, float, float]]] = {'V': [], 'S': []}
    prev = None
    for i, b in enumerate(seq):
        code = b.get('short_code', '')
        first = code != prev
        prev = code
        if code not in ('V', 'S'):
            continue
        n = int(b.get('run_length', 0) or 0)
        if first and n >= LONGEST_RUN_MIN_BEATS:
            runs[code].extend(fast_run_parts(seq[i:i + n], pos))
    return runs


def _longest_and_fastest(runs):
    """((beats, bpm, first beat s) of the longest run -- report page 1's
    "Longest V / SV run", the first of equal ones -- , the same of the
    fastest run, the first of equal rates); (None, None) without a run of
    LONGEST_RUN_MIN_BEATS+ beats over LONGEST_RUN_MIN_BPM."""
    from .report_generator import LONGEST_RUN_MIN_BEATS, LONGEST_RUN_MIN_BPM
    longest = fastest = None
    for n, t0, mean_rr in runs:
        bpm = (60.0 / mean_rr) if mean_rr > 0 else 0.0
        if n < LONGEST_RUN_MIN_BEATS or bpm <= LONGEST_RUN_MIN_BPM:
            continue
        if longest is None or n > longest[0]:
            longest = (n, bpm, t0)
        if fastest is None or bpm > fastest[1]:
            fastest = (n, bpm, t0)
    return longest, fastest


# ----------------------------------------------------------------------
# Auto strips: AF, Flutter and ST, as the report lists them
# ----------------------------------------------------------------------
# strip kind -> report_generator.af_type_of's type
AF_STRIP_KINDS = (('af', 'Atrial Fibrillation'), ('afl', 'Atrial Flutter'))


def _longest_af_by_type(session_dir: str) -> Dict[str, Optional[Tuple[float, float, str]]]:
    """{'af': (start s, end s, 'Atrial Fibrillation') of the longest Atrial
    Fibrillation episode, 'afl': the same of the longest Atrial Flutter
    episode}, the first of equal ones; None for a type the recording does
    not have. The episodes are page 1's AF / Flutter box's
    (report_generator.af_episodes: the auto segments, read without the
    "Auto Arrhythmia Detection" button, deleted ones left out, the doctor's
    label changes in, and the ones marked by hand).
    Each type its own strip since 2026-12-30 (the user: "AF and AFL ki alag
    strips kr do"): before, one strip went to the longest of the two
    together, so a shorter Flutter next to a longer AF had none
    (2026-12-23_12-22-57: AF 12:26:20, 4 min 12 s; Flutter 12:30:33,
    21 s)."""
    from .report_generator import af_episodes

    kind_of = {t: k for k, t in AF_STRIP_KINDS}
    best: Dict[str, Optional[Tuple[float, float, str]]] = {k: None for k, _ in AF_STRIP_KINDS}
    for e in af_episodes(session_dir):
        kind = kind_of.get(e['type'])
        if kind is None:
            continue
        a0, a1 = e['start_sec'], e['end_sec']
        cur = best[kind]
        if cur is None or (a1 - a0) > (cur[1] - cur[0]):
            best[kind] = (a0, a1, e['type'])
    return best


def _longest_sinus_rate_episodes(session_dir: str) -> Dict[str, Optional[Tuple[float, float, str]]]:
    """Return the longest confirmed Sinus Bradycardia and Sinus Tachycardia
    episodes from the saved segment-marking results.

    This deliberately does not infer an episode from an isolated low/high HR
    beat: the segment logic must have produced the sinus rhythm label.  Use
    rhythm_spans(), whose segment results are independent of the Full
    Disclosure "Auto Arrhythmia Detection" display button; deleted segments
    and doctor label edits are still respected.
    """
    wanted = {
        'Sinus Bradycardia': 'sinus_brady',
        'Sinus Tachycardia': 'sinus_tachy',
    }
    best: Dict[str, Optional[Tuple[float, float, str]]] = {
        kind: None for kind in wanted.values()
    }
    from .auto_segment_edits import rhythm_spans
    for label, kind in wanted.items():
        for a0, a1, segment_label in rhythm_spans(session_dir, (label,)):
            a0, a1 = float(a0), float(a1)
            if a1 <= a0:
                continue
            candidate = (a0, a1, str(segment_label or label))
            if best[kind] is None or (a1 - a0) > (best[kind][1] - best[kind][0]):
                best[kind] = candidate
    return best


def _st_extremes(path: str, session_dir: str) -> List[Tuple[str, dict]]:
    """_st_pick of the ST ANALYSIS page's episodes
    (report_generator._load_st_episodes, the doctor's ST TENDENCY changes
    applied). Only when the ST measurement is saved (it is not run here)."""
    from .ischemia_detection import get_cached_ischemia
    if get_cached_ischemia(path) is None:
        return []
    from .report_generator import _load_st_episodes
    return _st_pick(_load_st_episodes(session_dir))


def _st_pick(episodes: List[dict]) -> List[Tuple[str, dict]]:
    """[('st_elevation', the ST Elevation episode with the highest ST),
    ('st_depression', the ST Depression episode with the lowest)] of
    `episodes` (a kind the recording has not: left out; by 'st_mv', the
    finest value saved, the first of equal ones), each a copy with
    '_lead': its lead with the largest ST change, '_max_sec': the middle
    of the frame of that change (ischemia_detection 'st_max_sec'; the
    episode's start when the episode has none or it is outside the episode
    -- a result of older code), and '_max_mv': the value to print (below).
    The one max of the report: the ST ANALYSIS table, the Max ST strips,
    page 1's ST cell and the findings page all take it from here
    (2026-12-28, E94: the table and the findings page picked the first
    episode reaching the largest 0.1 mm value -- another episode than the
    strip's when two rounded the same -- and page 1 / the strip printed
    'st_mv')."""
    from .ischemia_detection import ST_DEPRESSION, ST_ELEVATION
    out = []
    for kind, label, pick in (('st_elevation', ST_ELEVATION, max), ('st_depression', ST_DEPRESSION, min)):
        eps = [e for e in episodes if e.get('label') == label]
        if not eps:
            continue
        # the first of equal ones (max / min keep the first)
        ep = dict(pick(eps, key=lambda e: float(e.get('st_mv', 0.0) or 0.0)))
        per_lead = ep.get('st_lead_max_mm') or {}
        if ep.get('st_max_lead'):           # the same lead, picked by ischemia_detection._st_max_frame
            ep['_lead'] = ep['st_max_lead']
        elif per_lead:
            ep['_lead'] = pick(per_lead, key=lambda n: float(per_lead[n]))
        else:
            ep['_lead'] = (ep.get('st_leads') or ['II'])[0]
        s0, s1 = float(ep.get('start_sec', 0.0) or 0.0), float(ep.get('end_sec', 0.0) or 0.0)
        try:
            at = float(ep.get('st_max_sec'))
        except (TypeError, ValueError):
            at = None
        ep['_max_sec'] = at if at is not None and s0 <= at <= s1 else s0
        # printed: the lead's largest value rounded once, to 0.1 mm = 0.01
        # mV ('st_lead_max_mm' / 10). 'st_mv' is that value rounded to
        # 0.001 mV; printed with 2 decimals it was rounded twice (2026-10-30
        # _14-30-07: 3.349 mm -> 0.335 -> "+0.34" where the table had +0.33)
        lead_mm = per_lead.get(ep['_lead'])
        ep['_max_mv'] = float(lead_mm) / 10.0 if lead_mm is not None else float(ep.get('st_mv', 0.0) or 0.0)
        out.append((kind, ep))
    return out


# ======================================================================
# PART 3  The report's ECG STRIPS pages
# ======================================================================
MM_PER_SEC = 25.0
# One printed row: ROW_SEC of its orientation (PART 1) -- 7 s x 25 mm/s =
# 175 mm on an upright page, 10 s = 250 mm on a landscape one
# (_row_width_mm); the context line is as wide. (CHUNK_SEC = 7 s and
# PAPER_W_MM = 175 mm were the only row until 2026-12-18, E82.)
LABEL_COL_MM = 0.0                  # lead names inside the paper (the page frame is 175.8 mm wide)
HR_BAND_MM = 11.0                   # HR / RR / beat letter above the leads
TIME_BAND_MM = 4.5                  # the seconds' system time under the leads
EDGE_TIME_MM = 3.8                  # half a second's HH:MM:SS text
# Each beat's HR / RR numbers (and the "HR" / "ms" row names, 2026-12-11):
# solid black, bold, 6 pt, and the strip image
# at 300 dpi. Was 5 pt regular at 200 dpi: strokes ~2 px wide, so a PDF at
# 100% on screen showed them grey (median text pixel 142 of 255, 4% solid);
# now 62 and 58% (the user, 2026-12-11: "font black color fade kyu").
BEAT_TEXT_PT = 6.0
DIGIT_MM = 1.5                      # one digit at BEAT_TEXT_PT bold (DejaVu Sans Bold 0.696 em)
TEXT_GAP_MM = 0.6                   # least gap between two beats' numbers
STRIP_DPI = 300
CTX_GAP_MM = 3.0
CTX_H_MM = 12.0
_PNG_PREFIX = 'report_strip_'
_LETTER_COLOURS = {'V': '#C62828', 'S': '#1565C0', 'P': '#6A1B9A'}


# ----------------------------------------------------------------------
# ECG STRIPS pages: the signal and the beats
# ----------------------------------------------------------------------
def _gain_mm_per_mv(text) -> float:
    try:
        return float(str(text).lower().split('mm')[0])
    except (TypeError, ValueError):
        return 10.0


def _row_height_mm(n_leads: int, orientation: str = 'vertical') -> float:
    """Height of one lead's row: 22 mm (+-1.1 mV at 10 mm/mV) for up to 3
    leads, less when more leads share the strip (12 leads: 12.5 mm). On a
    landscape page (a 177.8 mm tall frame, not 264.8 mm) the leads share at
    most 120 mm (12 leads: 10 mm; 2026-12-18, E82), so a one-row strip with
    its header, note and context line fits one page."""
    if n_leads <= 3:
        return 22.0
    if orientation == 'horizontal':
        return max(10.0, min(22.0, 120.0 / n_leads))
    return max(12.0, min(22.0, 150.0 / n_leads))


def _row_width_mm(orientation: str) -> float:
    """One printed row's paper: 175 mm (7 s) upright, 250 mm (10 s) landscape."""
    return ROW_SEC.get(orientation, ROW_SEC['vertical']) * MM_PER_SEC


def _read_mv(reader, t0: float, t1: float, mask_spans=None,
             pad: float = 2.0) -> Tuple[Optional[Dict[str, np.ndarray]], float]:
    """Every lead of [t0, t1] in mV, filtered as Full Disclosure shows it
    (display_filter_block, baseline wander removal on, bridged across
    `mask_spans` -- the PVC beats) with `pad` s of real signal on each
    side, then cut. 0.5-40 Hz when that filter cannot be loaded. ({}, fs)
    when nothing can be read."""
    from .ischemia_detection import _SCREEN_ADC_PER_MV
    try:
        from .panels.holter_widgets import display_filter_block
    except Exception as e:
        print(f"[ECG Strips] Full Disclosure filter unavailable, 0.5-40 Hz: {e}")
        display_filter_block = None
    fs = float(reader.fs)
    dur = float(reader.duration_sec)
    a0, a1 = max(0.0, t0 - pad), min(dur, t1 + pad)
    data = reader.read_range(a0, a1)
    if data is None or data.shape[1] < int(1.0 * fs):
        return {}, fs
    i0 = int(round((t0 - a0) * fs))
    i1 = i0 + int(round((t1 - t0) * fs))
    out = {}
    for k, name in enumerate(reader.lead_names):
        if k >= data.shape[0]:
            break
        x = np.asarray(data[k], dtype=float)
        if x.size < 16:
            continue
        y = None
        if display_filter_block is not None:
            try:
                y = display_filter_block(x - float(np.median(x)), fs, a0, baseline_on=True,
                                         mask_spans_sec=mask_spans or None)[0]
            except Exception as e:
                print(f"[ECG Strips] {name}: Full Disclosure filter failed, 0.5-40 Hz: {e}")
        if y is None:
            from scipy.signal import butter, filtfilt
            b, a = butter(2, [0.5 / (fs / 2.0), 40.0 / (fs / 2.0)], btype='band')
            y = filtfilt(b, a, x - float(np.median(x)))
        out[name] = np.asarray(y, dtype=float)[i0:min(i1, len(y))] / _SCREEN_ADC_PER_MV
    return out, fs


def _pvc_spans(beats: List[dict], t0: float, t1: float) -> List[Tuple[float, float]]:
    """The PVC beats' QRS + T spans in [t0, t1] -- the spans Full Disclosure's
    baseline wander removal bridges across (holter_full_disclosure
    _baseline_mask_spans / _ectopic_mark_spans: QRS/2 + 0.02 s before the
    beat time, QRS/2 + 0.25 s after it)."""
    out = []
    for b in beats:
        if b.get('label') != 'V':
            continue
        t = float(b.get('timestamp', -1.0))
        if t < t0 - 1.0 or t > t1 + 1.0:
            continue
        half = (float(b['qrs_ms']) if b.get('qrs_ms') else 100.0) / 2000.0
        out.append((t - half - 0.02, t + half + 0.25))
    return out


def limb_swap_of(strip: dict) -> Optional[str]:
    """The strip's limb electrode swap (LIMB_SWAPS code), None for none; a
    strip saved before E78 with "limb lead reversal" ticked: 'RA-LA'."""
    code = strip.get('limb_swap')
    if code in {c for c, _ in LIMB_SWAPS if c}:
        return code
    return 'RA-LA' if code is None and strip.get('limb_reversal') else None


def lead_exchange_text(strip: dict) -> str:
    """What the strip's header line says of its lead exchange
    ("RA/LA corrected, V1/V2 swapped"); '' for none. Plain letters -- the
    report's font has no arrow."""
    parts = []
    swap = limb_swap_of(strip)
    if swap:
        parts.append(f"{swap.replace('-', '/')} corrected")
    a, b = strip.get('chest_from'), strip.get('chest_to')
    if strip.get('chest_exchange') and a and b and a != b:
        parts.append(f"{a}/{b} swapped")
    return ', '.join(parts)


def _lead_exchange(sig: Dict[str, np.ndarray], strip: dict) -> Dict[str, np.ndarray]:
    """The popup's lead exchange, undoing electrodes put on wrong:
    "Limb electrodes" (limb_swap_of) -- with RA / LA / LL the electrodes'
    potentials, I = LA - RA, II = LL - RA, III = LL - LA,
    aVR = RA - (LA + LL) / 2, ...; swapping two electrodes and working the
    leads out again gives
      RA / LA: I -> -I, II <-> III, aVR <-> aVL (aVF as it is)
      LA / LL: I <-> II, III -> -III, aVL <-> aVF (aVR as it is)
      RA / LL: I <-> -III, II -> -II, aVR <-> aVF (aVL as it is)
    each its own undo; V1-V6 never change (their reference is the three
    electrodes' mean) -- and the chest lead exchange (the two chosen leads
    swapped)."""
    sig = dict(sig)
    swap = limb_swap_of(strip)
    limb = ('I', 'II', 'III', 'aVR', 'aVL', 'aVF')
    if swap and all(k in sig for k in limb):
        I, II, III, aVR, aVL, aVF = (sig[k] for k in limb)
        if swap == 'RA-LA':
            new = (-I, III, II, aVL, aVR, aVF)
        elif swap == 'LA-LL':
            new = (II, I, -III, aVR, aVF, aVL)
        else:                                   # RA-LL
            new = (-III, -II, -I, aVF, aVL, aVR)
        sig.update(zip(limb, new))
    if strip.get('chest_exchange'):
        a, b = strip.get('chest_from'), strip.get('chest_to')
        if a and b and a != b and a in sig and b in sig:
            sig[a], sig[b] = sig[b], sig[a]
    return sig


def _beats(session_dir: str, ecgh: str) -> List[dict]:
    """The PVC / PAC detector's beats with the doctor's labels, each with
    the Full Disclosure screen's RR for it (_with_fd_rr); [] when not
    computed (the report computes them before this page)."""
    try:
        from .ectopic_beats_detector import get_cached_ectopic_beats
        from .beat_label_edits import apply_beat_edits
        beats = apply_beat_edits(get_cached_ectopic_beats(ecgh), session_dir) or []
    except Exception as e:
        print(f"[ECG Strips] Beats unavailable: {e}")
        return []
    return _with_fd_rr(beats, session_dir)


FD_MATCH_SEC = 0.08     # a detector beat this near a Full Disclosure beat is that beat


def _with_fd_rr(beats: List[dict], session_dir: str) -> List[dict]:
    """`beats` (copies) with 'fd_rr_ms': the RR the Full Disclosure screen
    prints for the beat -- from the Full Disclosure beat within FD_MATCH_SEC
    of it back to the one before (report_generator.
    _full_disclosure_beat_times, the beats Full Disclosure draws its HR / RR
    from; saved next to the recording, worked out once when not). No
    'fd_rr_ms' when Full Disclosure has no beat there (or its beats cannot
    be read). The strip prints it for 'Q' beats only (_beat_rr).
    2026-12-18, E85 (the user: "FD me aata hai toh vahi se utha lo naa
    values"): 2026-12-14_11-13-55 (start 11:13:55), PVC strip 11:14:03 -
    11:14:10 in 50 Hz hum: all 9 detector beats 'Q', so no numbers and
    "Avg HR --", where Full Disclosure showed 716 ... 822 ms on the same
    beats (8-10 ms apart)."""
    import bisect
    try:
        from .report_generator import _full_disclosure_beat_times
        fd = _full_disclosure_beat_times(session_dir) or []
    except Exception as e:
        print(f"[ECG Strips] Full Disclosure beats unavailable: {e}")
        fd = []
    out = [dict(b) for b in beats]
    if len(fd) < 2:
        return out
    for b in out:
        t = float(b.get('timestamp', -1.0))
        k = bisect.bisect_left(fd, t)
        near = [j for j in (k - 1, k) if 0 <= j < len(fd)]
        j = min(near, key=lambda j: abs(fd[j] - t))
        if abs(fd[j] - t) <= FD_MATCH_SEC and j > 0:
            b['fd_rr_ms'] = (fd[j] - fd[j - 1]) * 1000.0
    return out


def _beat_rr(b: dict) -> Optional[float]:
    """The RR (ms) a strip prints for beat `b`: the detector's; for an
    unreadable 'Q' beat (printed nothing before E85) Full Disclosure's
    ('fd_rr_ms', _with_fd_rr), none when Full Disclosure has no beat there.
    Not Full Disclosure's for every beat: on 2026-12-14_11-13-55 that
    changed 1,385 readable beats' numbers by more than 20 ms, some to its
    beats on noise (11:17:44, 848 -> 274 ms)."""
    if b.get('label') != 'Q':
        return float(b['rr_ms']) if b.get('rr_ms') else None
    return float(b['fd_rr_ms']) if b.get('fd_rr_ms') else None


def _beats_between(beats: List[dict], t0: float, t1: float) -> List[dict]:
    return [b for b in beats if t0 <= float(b.get('timestamp', -1.0)) < t1]


def _mean_hr(beats: List[dict]) -> Optional[int]:
    """The strip header's Avg HR: from the RRs the strip prints (_beat_rr),
    200 - 3000 ms; None ("--") when it prints none."""
    rr = [r for r in (_beat_rr(b) for b in beats) if r is not None and 200.0 <= r <= 3000.0]
    return int(round(60000.0 / float(np.mean(rr)))) if rr else None


# ----------------------------------------------------------------------
# ECG STRIPS pages: drawing one printed piece
# ----------------------------------------------------------------------
def _paper(ax, x0: float, x1: float, y0: float, y1: float):
    """ECG paper: 1 mm small and 5 mm big squares (in mm units)."""
    small_x = np.arange(x0, x1 + 1e-6, 1.0)
    small_y = np.arange(y0, y1 + 1e-6, 1.0)
    ax.vlines(small_x, y0, y1, colors='#F6DADA', linewidth=0.25, zorder=0)
    ax.hlines(small_y, x0, x1, colors='#F6DADA', linewidth=0.25, zorder=0)
    ax.vlines(small_x[::5], y0, y1, colors='#E8A5A5', linewidth=0.5, zorder=0)
    ax.hlines(y1 - np.arange(0.0, y1 - y0 + 1e-6, 5.0), x0, x1, colors='#E8A5A5', linewidth=0.5, zorder=0)


def _render_piece(path: str, p0: float, p1: float, leads: List[str], sig: Dict[str, np.ndarray],
                  sig_t0: float, fs: float, gains: Dict[str, str], beats: List[dict], clock,
                  context: Optional[dict] = None, orientation: str = 'vertical',
                  rec_start: float = 0.0) -> Tuple[float, float]:
    """One printed piece (row) [p0, p1] of a strip (all its leads, true
    size), with the context line under it when `context` is given. As wide
    as a full row of `orientation` (_row_width_mm: 175 mm vertical, 250 mm
    horizontal), the leads' rows as tall as _row_height_mm. `rec_start`:
    the recording's start (epoch s), for the second marks. Saves `path`;
    returns its (width, height) in mm."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    n = max(1, len(leads))
    rh = _row_height_mm(n, orientation)
    paper_w = (p1 - p0) * MM_PER_SEC
    full_w = _row_width_mm(orientation)         # a full row; the context line as wide
    ctx_h = (CTX_GAP_MM + CTX_H_MM + TIME_BAND_MM) if context else 0.0
    W = LABEL_COL_MM + full_w
    H = ctx_h + TIME_BAND_MM + n * rh + HR_BAND_MM
    fig = plt.figure(figsize=(W / 25.4, H / 25.4), dpi=STRIP_DPI)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis('off')
    L = LABEL_COL_MM
    y_bottom = ctx_h + TIME_BAND_MM             # bottom of the lead rows
    y_top = y_bottom + n * rh                   # top of the lead rows
    _paper(ax, L, L + paper_w, y_bottom, H)

    # the leads
    for k, name in enumerate(leads):
        base = y_top - (k + 0.5) * rh
        ax.text(L + 0.8, y_top - k * rh - 1.0, name, ha='left', va='top', fontsize=5.5, fontweight='bold',
                zorder=4, bbox=dict(boxstyle='square,pad=0.15', facecolor='white', edgecolor='none', alpha=0.8))
        x = sig.get(name)
        if x is None or x.size == 0:
            ax.text(L + 2, base, 'no signal', ha='left', va='center', fontsize=5, color='#888888')
            continue
        i0 = max(0, int(round((p0 - sig_t0) * fs)))
        i1 = min(x.size, int(round((p1 - sig_t0) * fs)))
        if i1 - i0 < 2:
            continue
        t = sig_t0 + np.arange(i0, i1) / fs
        y = base + x[i0:i1] * _gain_mm_per_mv(gains.get(name, '10mm/mV'))
        ax.plot(L + (t - p0) * MM_PER_SEC, np.clip(y, y_bottom, H), color='black', linewidth=0.55, zorder=2)

    # HR / RR / letter above each beat. A beat at the piece's edge has its
    # numbers moved inside the paper (not cut in half); when that would put
    # them on the next beat's numbers they are left out for that beat (seen
    # at 211 bpm: "209211"). Its letter stays over the beat.
    piece_beats = _beats_between(beats, p0, p1)
    marks = []          # [beat x, numbers x, half their width, (HR, RR) or None, label]
    for b in piece_beats:
        x = L + (float(b['timestamp']) - p0) * MM_PER_SEC
        rr = _beat_rr(b)            # a 'Q' beat: Full Disclosure's (E85)
        label = str(b.get('label') or '')
        texts = ((f"{int(60000.0 / rr)}", f"{int(round(rr))}")
                 if rr else None)
        half = DIGIT_MM * max(len(t) for t in texts) / 2.0 if texts else 0.0
        marks.append([x, min(max(x, L + half), L + paper_w - half), half, texts, label])
    for k, (x, tx, half, texts, label) in enumerate(marks):
        if texts and abs(tx - x) > 1e-9:            # moved in from the edge: room for it?
            j = k + 1 if tx > x else k - 1
            nb = marks[j] if 0 <= j < len(marks) else None
            if nb is not None and nb[3] and abs(nb[1] - tx) < half + nb[2] + TEXT_GAP_MM:
                marks[k][3] = texts = None
        if texts:
            ax.text(tx, H - 2.4, texts[0], ha='center', va='center',
                    fontsize=BEAT_TEXT_PT, fontweight='bold', color='black', zorder=3)
            ax.text(tx, H - 5.2, texts[1], ha='center', va='center',
                    fontsize=BEAT_TEXT_PT, fontweight='bold', color='black', zorder=3)
        if label in _LETTER_COLOURS:
            ax.text(min(max(x, L + 1.0), L + paper_w - 1.0), H - 8.4, label, ha='center', va='center',
                    fontsize=6, fontweight='bold', color=_LETTER_COLOURS[label], zorder=3)
    # the "HR" / "ms" row names, as the numbers (bold black BEAT_TEXT_PT;
    # were 5 pt dark grey, the user 2026-12-11: "gehre bold"), unless a
    # beat's numbers sit there: the names end at L + 4.1 mm ("ms" 3.47 mm
    # wide at 6 pt bold), so the numbers must start TEXT_GAP_MM after that
    if not any(m[3] and m[1] - m[2] < L + 4.7 for m in marks):
        ax.text(L + 0.6, H - 2.4, 'HR', ha='left', va='center',
                fontsize=BEAT_TEXT_PT, fontweight='bold', color='black', zorder=3)
        ax.text(L + 0.6, H - 5.2, 'ms', ha='left', va='center',
                fontsize=BEAT_TEXT_PT, fontweight='bold', color='black', zorder=3)

    # each whole second of system time, under that second (moved in at the
    # piece's edges). Were the recording's whole seconds with the system
    # time cut to the second -- each mark as late as the recording's start
    # was past a whole second (2026-12-23_12-22-57, start 12:22:57.716:
    # "12:26:20" stood at 12:26:20.716; 2026-12-30, the user: "strips ko
    # time k sath ache se waveform k according lagao")
    t0 = float(rec_start)
    for wall in range(int(math.ceil(t0 + p0 - 1e-3)), int(math.floor(t0 + p1 + 1e-3)) + 1):
        s = wall - t0
        sx = L + (s - p0) * MM_PER_SEC
        sx = min(max(sx, L + EDGE_TIME_MM), L + paper_w - EDGE_TIME_MM)
        ax.text(sx, y_bottom - TIME_BAND_MM / 2.0, datetime.fromtimestamp(wall).strftime('%H:%M:%S'),
                ha='center', va='center', fontsize=4.5, color='#37474F')

    # the 1 minute context line
    if context:
        c0, c1 = context['t0'], context['t1']
        cy0 = TIME_BAND_MM
        cy1 = cy0 + CTX_H_MM
        ax.add_patch(Rectangle((L, cy0), full_w, CTX_H_MM, facecolor='none',
                               edgecolor='#B0BEC5', linewidth=0.4, zorder=1))
        s0, s1 = max(c0, context['s0']), min(c1, context['s1'])
        if s1 > s0:
            sx0 = L + (s0 - c0) / (c1 - c0) * full_w
            sx1 = L + (s1 - c0) / (c1 - c0) * full_w
            ax.add_patch(Rectangle((sx0, cy0), sx1 - sx0, CTX_H_MM, facecolor='#2EA8FF', alpha=0.22,
                                   edgecolor='#2EA8FF', linewidth=0.6, zorder=1))
        cx = context['signal']
        if cx is not None and cx.size > 1:
            lo, hi = np.percentile(cx, 0.5), np.percentile(cx, 99.5)
            scale = (0.8 * CTX_H_MM) / max(hi - lo, 0.2)
            mid = (cy0 + cy1) / 2.0 - ((hi + lo) / 2.0) * scale
            ct = c0 + np.arange(cx.size) / fs
            ax.plot(L + (ct - c0) / (c1 - c0) * full_w, np.clip(mid + cx * scale, cy0, cy1),
                    color='black', linewidth=0.35, zorder=2)
        ax.text(L + 0.8, cy1 - 0.8, context['lead'], ha='left', va='top', fontsize=5, fontweight='bold',
                zorder=4, bbox=dict(boxstyle='square,pad=0.15', facecolor='white', edgecolor='none', alpha=0.8))
        ax.text(L, cy0 - TIME_BAND_MM / 2.0, clock(c0), ha='left', va='center', fontsize=4.5, color='#37474F')
        ax.text(L + full_w, cy0 - TIME_BAND_MM / 2.0, clock(c1), ha='right', va='center', fontsize=4.5,
                color='#37474F')
        ax.text(L + full_w / 2.0, cy0 - TIME_BAND_MM / 2.0,
                f"Context {int(round(c1 - c0))} s ({context['lead']})", ha='center', va='center',
                fontsize=4.5, color='#607080')

    fig.savefig(path, dpi=STRIP_DPI)
    plt.close(fig)
    return W, H


# ----------------------------------------------------------------------
# ECG STRIPS pages: the report's flowables
# ----------------------------------------------------------------------
def strip_flowables(session_dir: str, title_style, body_style, small_style,
                    accent, border, header_bg, text_colour,
                    only: Optional[dict] = None, png_dir: Optional[str] = None,
                    landscape_template: Optional[str] = None, portrait_template: str = 'Later') -> list:
    """The ECG STRIPS pages for report_generator (a PageBreak first), or []
    when the recording has no strips (the doctor's or auto). Styles and
    colours are the report's. `only`: just that strip, its block as on those
    pages under an "ECG STRIP" title, no PageBreak and no index (strip_pdf).
    `png_dir`: where the strip images go -- by default the recording folder,
    whose old strip images are removed first. `landscape_template` /
    `portrait_template`: the caller's page templates for a horizontal /
    vertical strip (2026-12-18, E82) -- a new page when the orientation
    changes, every page of a horizontal strip landscape, the pages after the
    strips upright. None: no page changes (strip_pdf: its page is already
    the strip's)."""
    if only is not None:
        strips = [only]
    else:
        # the auto strips first, then the doctor's, each in start-time order
        # (2026-12-18, E82, the user: "phele auto strips fir manual marked
        # strips"; were all in start-time order)
        # the Max ST strips not: they are on the ST ANALYSIS pages
        # (st_strip_flowables; 2026-12-28, E94)
        strips = sorted((s for s in strips_for_report(session_dir)
                         if not set(s.get('auto_kinds') or ()) & set(ST_STRIP_KINDS)),
                        key=lambda s: (0 if s.get('source') == 'auto' else 1, float(s.get('start_sec', 0.0))))
    ecgh = os.path.join(session_dir, 'recording.ecgh')
    if not strips or not os.path.exists(ecgh):
        return []

    from xml.sax.saxutils import escape
    from reportlab.lib import colors
    from reportlab.lib.units import mm
    from reportlab.platypus import (HRFlowable, Image, KeepTogether, NextPageTemplate, PageBreak, Paragraph,
                                    Spacer, Table, TableStyle)
    from .file_format import ECGHFileReader

    if png_dir is None:
        png_dir = session_dir
        for old in glob.glob(os.path.join(session_dir, _PNG_PREFIX + '*.png')):
            try:
                os.remove(old)
            except OSError:
                pass

    reader = ECGHFileReader(ecgh)
    try:
        rec_start = float(getattr(reader, 'start_time', 0.0) or 0.0)
        dur = float(reader.duration_sec)

        def clock(sec: float) -> str:
            return clock_text(rec_start, sec)      # to the ms: no second lost at a whole one

        beats = _beats(session_dir, ecgh)
        if only is not None:            # one strip on its own (strip_pdf)
            out = [Paragraph("SELECTED EVENTS", title_style),
                   HRFlowable(width="100%", thickness=2, color=accent, spaceAfter=2*mm)]
        else:
            out = [PageBreak(), Paragraph("SELECTED EVENTS", title_style),
                   HRFlowable(width="100%", thickness=2, color=accent, spaceAfter=2*mm)]

            # the index
            rows = [['No.', 'Start - End', 'Length', 'Label', 'Leads', 'Type', 'Note']]
            for i, s in enumerate(strips, 1):
                rows.append([str(i), f"{s.get('start_time', '')} - {s.get('end_time', '')}",
                             f"{float(s.get('length_sec', 0)):g} s",
                             Paragraph(escape(str(s.get('label', ''))), small_style),
                             Paragraph(escape(', '.join(s.get('leads') or [])), small_style),
                             'Auto' if s.get('source') == 'auto' else 'Manual',
                             Paragraph(escape(str(s.get('note', '') or '')), small_style)])
            index = Table(rows, colWidths=[10*mm, 32*mm, 15*mm, 38*mm, 30*mm, 15*mm, 40*mm], repeatRows=1)
            index.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), header_bg),
                ('TEXTCOLOR', (0, 0), (-1, -1), text_colour),
                ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                ('FONTSIZE', (0, 0), (-1, -1), 7.4),
                ('GRID', (0, 0), (-1, -1), 0.4, border),
                ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, header_bg]),
                ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
                ('PADDING', (0, 0), (-1, -1), 2.2),
            ]))
            out += [index, Spacer(1, 4*mm)]

        # the strips
        on_landscape = False            # the page now (the index's is upright)
        for i, s in enumerate(strips, 1):
            s0, s1 = float(s.get('start_sec', 0.0)), min(float(s.get('end_sec', 0.0)), dur)
            if s1 <= s0:
                continue
            leads = [l for l in (s.get('leads') or []) if l in reader.lead_names] or \
                    [l for l in ('II', 'V1', 'V5') if l in reader.lead_names]
            # on a whole second of system time, as the strip (its start / end
            # times then the line's own ends)
            c0 = max(0.0, min(system_second_floor(rec_start, (s0 + s1) / 2.0 - CONTEXT_SEC / 2.0),
                              dur - CONTEXT_SEC))
            c1 = min(dur, c0 + CONTEXT_SEC)
            r0, r1 = min(s0, c0), max(s1, c1)
            sig, fs = _read_mv(reader, r0, r1, _pvc_spans(beats, r0, r1))
            sig = _lead_exchange(sig, s)
            # the context line's lead: the popup's "Preview channel" (2026-12-17,
            # E79; was always the first lead); "Auto", or a lead this
            # recording has not, the strip's first lead
            pick = s.get('preview_channel')
            ctx_lead = pick if pick in sig else (leads[0] if leads else 'II')
            ctx_sig = sig.get(ctx_lead)
            if ctx_sig is not None:
                ctx_sig = ctx_sig[int(round((c0 - r0) * fs)):int(round((c1 - r0) * fs))]
            strip_beats = _beats_between(beats, s0, s1)
            hr = _mean_hr(strip_beats)
            gains = s.get('gains') or {}
            gain_set = sorted({str(gains.get(l, '10mm/mV')) for l in leads})
            exchange = lead_exchange_text(s)     # the reader knows a row is not as recorded
            # the label alone, no "Strip <n>:" (the user, 2026-12-11)
            head = (f"<b>{escape(str(s.get('label', '')))}</b> &nbsp; "
                    f"{s.get('start_time', '')} - {s.get('end_time', '')} ({s1 - s0:g} s) &nbsp;|&nbsp; "
                    f"Leads {escape(', '.join(leads))} &nbsp;|&nbsp; "
                    f"Avg HR {hr if hr is not None else '--'} bpm &nbsp;|&nbsp; "
                    f"25 mm/s, {escape(', '.join(g.replace('mm/mV', ' mm/mV') for g in gain_set))} &nbsp;|&nbsp; "
                    f"{'Auto' if s.get('source') == 'auto' else 'Manual'}"
                    + (f" &nbsp;|&nbsp; Lead exchange: {escape(exchange)}" if exchange else ""))
            block = [Paragraph(head, body_style)]
            if s.get('note'):
                block.append(Paragraph(f"Note: {escape(str(s['note']))}", small_style))
            # rows of the strip's orientation (E82): fixed-width continuous
            # rows (7 s vertical, 10 s horizontal); only the final row may
            # be shorter. Manual lengths are already whole row multiples,
            # while auto strips can end with a remainder.
            orient = strip_orientation(s)
            row_sec = float(ROW_SEC[orient])
            n_pieces = max(1, int(np.ceil((s1 - s0) / row_sec - 1e-9)))
            pieces = [(s0 + k * row_sec, min(s1, s0 + (k + 1) * row_sec))
                      for k in range(n_pieces)]
            images = []
            for k, (p0, p1) in enumerate(pieces):
                last = k == len(pieces) - 1
                path = os.path.join(png_dir, f"{_PNG_PREFIX}{i}_{k}.png")
                context = ({'t0': c0, 't1': c1, 's0': s0, 's1': s1, 'signal': ctx_sig, 'lead': ctx_lead}
                           if last else None)
                w, h = _render_piece(path, p0, p1, leads, sig, r0, fs, gains, beats, clock, context, orient,
                                     rec_start=rec_start)
                images.append(Image(path, width=w*mm, height=h*mm))
            parts = [KeepTogether(block + images[:1] + [Spacer(1, 4*mm)])]
            for img in images[1:]:
                parts += [img, Spacer(1, 4*mm)]
            if landscape_template:
                # a new page when the strip's orientation is not the page's
                land = orient == 'horizontal'
                if land != on_landscape:
                    out += [NextPageTemplate(landscape_template if land else portrait_template), PageBreak()]
                    on_landscape = land
                if land:
                    # every page the strip runs onto landscape too: the
                    # report's doc (a SimpleDocTemplate) makes each new page
                    # its 'Later' template unless told otherwise
                    parts = [x for p in parts for x in (NextPageTemplate(landscape_template), p)]
            out += parts
        if on_landscape:
            out.append(NextPageTemplate(portrait_template))     # the next section upright
        return out
    finally:
        reader.close()


# ----------------------------------------------------------------------
# ST ANALYSIS pages: the Max ST strips (2026-12-28, E94)
# ----------------------------------------------------------------------
_ST_PNG_PREFIX = 'report_st_strip_'
ST_NO_EPISODE_TEXT = 'No Max ST episode'
ST_DELETED_TEXT = 'Max ST strip deleted in Full Disclosure'
_FADED_TEXT = '#8A97A5'             # page 1's empty Significant ECG Events cell text


def _render_empty_piece(path: str, leads: List[str], text: str,
                        orientation: str = 'vertical') -> Tuple[float, float]:
    """An empty strip as large as _render_piece's without a context line:
    ECG paper, the lead names, and `text` faded (page 1's empty cell
    colour, bold) across its middle. Saves `path`; returns (width, height)
    in mm."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    n = max(1, len(leads))
    rh = _row_height_mm(n, orientation)
    full_w = _row_width_mm(orientation)
    W = LABEL_COL_MM + full_w
    H = TIME_BAND_MM + n * rh + HR_BAND_MM
    fig = plt.figure(figsize=(W / 25.4, H / 25.4), dpi=STRIP_DPI)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis('off')
    L = LABEL_COL_MM
    y_top = TIME_BAND_MM + n * rh
    _paper(ax, L, L + full_w, TIME_BAND_MM, H)
    for k, name in enumerate(leads):
        ax.text(L + 0.8, y_top - k * rh - 1.0, name, ha='left', va='top', fontsize=5.5, fontweight='bold',
                zorder=4, bbox=dict(boxstyle='square,pad=0.15', facecolor='white', edgecolor='none', alpha=0.8))
    ax.text(L + full_w / 2.0, TIME_BAND_MM + n * rh / 2.0, text, ha='center', va='center',
            fontsize=13, fontweight='bold', color=_FADED_TEXT, zorder=4,
            bbox=dict(boxstyle='square,pad=0.5', facecolor='white', edgecolor='none', alpha=0.85))
    fig.savefig(path, dpi=STRIP_DPI)
    plt.close(fig)
    return W, H


def st_strip_flowables(session_dir: str, episodes: List[dict], body_style,
                       png_dir: Optional[str] = None) -> list:
    """The Max ST strips for the ST ANALYSIS page (report_generator, above
    the ST Event list): one block per strip -- a header line as the ECG
    STRIPS pages' (label, start - end, length, leads, average HR, speed and
    gain; one line, so not the episode's start - end) and the strip as tall
    as theirs, 7 s, II + V1 + V5 and
    the episode's largest-change lead as a 4th row only when not one of
    them, no context line. `episodes`: the ST ANALYSIS page's
    (report_generator._load_st_episodes). Max ST Elevation then Max ST
    Depression, the one the recording has when only one (_st_pick); the
    strips are the auto strips Full Disclosure boxes (_st_found, _strip),
    so one the doctor deleted there is left out. No ST episode: one empty
    strip with a faded ST_NO_EPISODE_TEXT; episodes but every strip
    deleted: ST_DELETED_TEXT. [] when the recording cannot be read.
    `png_dir`: where the images go -- by default the recording folder,
    whose old ones (report_st_strip_*.png) are removed first."""
    ecgh = os.path.join(session_dir or '', 'recording.ecgh')
    if not session_dir or not os.path.exists(ecgh):
        return []
    from xml.sax.saxutils import escape
    from reportlab.lib.units import mm
    from reportlab.platypus import Image, KeepTogether, Paragraph, Spacer
    from .file_format import ECGHFileReader

    if png_dir is None:
        png_dir = session_dir
        for old in glob.glob(os.path.join(session_dir, _ST_PNG_PREFIX + '*.png')):
            try:
                os.remove(old)
            except OSError:
                pass

    reader = ECGHFileReader(ecgh)
    try:
        rec_start = float(getattr(reader, 'start_time', 0.0) or 0.0)
        dur = float(reader.duration_sec)

        def clock(sec: float) -> str:
            return clock_text(rec_start, sec)      # to the ms: no second lost at a whole one

        extremes = _st_pick(list(episodes or []))
        deleted = load_deleted_auto(session_dir)
        strips = [s for s in (_strip(kinds, label, ev, span, hr_val, extra, rec_start, dur)
                              for kinds, label, ev, span, hr_val, extra in _st_found(extremes))
                  if not is_deleted(s, deleted)]
        defaults = [l for l in DEFAULT_STRIP_LEADS if l in reader.lead_names] or list(DEFAULT_STRIP_LEADS)
        if not strips:
            path = os.path.join(png_dir, f"{_ST_PNG_PREFIX}0.png")
            w, h = _render_empty_piece(path, defaults, ST_DELETED_TEXT if extremes else ST_NO_EPISODE_TEXT)
            return [Image(path, width=w*mm, height=h*mm)]

        beats = _beats(session_dir, ecgh)
        out = []
        for i, s in enumerate(strips, 1):
            s0, s1 = float(s.get('start_sec', 0.0)), min(float(s.get('end_sec', 0.0)), dur)
            if s1 <= s0:
                continue
            leads = [l for l in (s.get('leads') or []) if l in reader.lead_names] or defaults
            sig, fs = _read_mv(reader, s0, s1, _pvc_spans(beats, s0, s1))
            hr = _mean_hr(_beats_between(beats, s0, s1))
            head = (f"<b>{escape(str(s.get('label', '')))}</b> &nbsp; "
                    f"{s.get('start_time', '')} - {s.get('end_time', '')} ({s1 - s0:g} s) &nbsp;|&nbsp; "
                    f"Leads {escape(', '.join(leads))} &nbsp;|&nbsp; "
                    f"Avg HR {hr if hr is not None else '--'} bpm &nbsp;|&nbsp; "
                    f"25 mm/s, 10 mm/mV")
            path = os.path.join(png_dir, f"{_ST_PNG_PREFIX}{i}.png")
            w, h = _render_piece(path, s0, s1, leads, sig, s0, fs, {}, beats, clock, None, 'vertical',
                                 rec_start=rec_start)
            # 2 mm under it (the ECG STRIPS pages' 4 mm): room on the ST
            # ANALYSIS page for the ST Event list, T wave and the Conclusion
            out.append(KeepTogether([Paragraph(head, body_style), Image(path, width=w*mm, height=h*mm),
                                     Spacer(1, 2*mm)]))
        return out
    finally:
        reader.close()


def _patient_info(session_dir: str) -> dict:
    """The recording's patient details as the app reads them for its
    report (holter_ui._load_patient_info_from_session); {} when they cannot
    be read."""
    try:
        from .holter_ui import _load_patient_info_from_session
        return _load_patient_info_from_session(session_dir) or {}
    except Exception as e:
        print(f"[ECG Strips] Patient details unavailable: {e}")
        return {}


def strip_pdf(session_dir: str, strip: dict, out_path: str):
    """One strip on its own A4 page(s), for the Add Event popup's "Export as
    pdf" / "Instant print" (2026-12-17, E80): its block exactly as on the
    report's ECG STRIPS page (strip_flowables(only=strip)) under an "ECG
    STRIP" title -- landscape pages for a horizontal strip (2026-12-18,
    E82) -- in the report's styles, with the report's header line
    (recording start date / time, patient name:
    report_generator._page_chrome_recording_start /
    _page_chrome_patient_name) and footer. The strip images go to a
    temporary folder, removed after. Raises when it cannot be made."""
    import shutil
    import tempfile
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_CENTER
    from reportlab.lib.pagesizes import A4, landscape
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import mm
    from reportlab.platypus import SimpleDocTemplate
    from . import report_generator as rg
    from .file_format import ECGHFileReader

    # the report's colours and styles (report_generator._generate_pdf_report)
    navy, dark, grey = colors.HexColor('#17324D'), colors.HexColor('#243447'), colors.HexColor('#607080')
    orange, panel, border = colors.HexColor('#E65100'), colors.HexColor('#EEF2F5'), colors.HexColor('#C9D3DC')
    base = getSampleStyleSheet()['Normal']
    title = ParagraphStyle('Title', parent=base, fontSize=18, leading=22, textColor=navy,
                           fontName='Helvetica-Bold', alignment=TA_CENTER, spaceAfter=3*mm)
    body = ParagraphStyle('Body', parent=base, fontSize=8.6, leading=11.2, textColor=dark, spaceAfter=0.8*mm)
    small = ParagraphStyle('Small', parent=base, fontSize=7.5, leading=10, textColor=grey)

    reader = ECGHFileReader(os.path.join(session_dir, 'recording.ecgh'))
    try:
        duration = float(reader.duration_sec)
    finally:
        reader.close()
    start_dt, _ = rg._page1_recording_times(session_dir, duration)
    name = rg._page1_patient_fields(_patient_info(session_dir))['Patient Name']
    pagesize = landscape(A4) if strip_orientation(strip) == 'horizontal' else A4
    page_w, page_h = pagesize

    def chrome(canvas, _doc):
        # as the report's pages from page 2 on (report_generator._draw_page_chrome)
        canvas.saveState()
        canvas.setStrokeColor(border)
        canvas.setLineWidth(0.5)
        canvas.line(15*mm, page_h - 11*mm, page_w - 15*mm, page_h - 11*mm)
        left_w, right_w = rg._page_chrome_recording_start(canvas, start_dt, 15*mm, page_w - 15*mm,
                                                          page_h - 8*mm, navy)
        rg._page_chrome_patient_name(canvas, name, page_w / 2.0, 15*mm + left_w + 6*mm,
                                     page_w - 15*mm - right_w - 6*mm, page_h - 8*mm, navy)
        canvas.line(15*mm, 11*mm, page_w - 15*mm, 11*mm)
        canvas.setFont('Helvetica', 7.5)
        canvas.setFillColor(grey)
        canvas.drawString(15*mm, 7*mm, 'For clinical review • Generated by Holter ECG Analysis')
        canvas.drawRightString(page_w - 15*mm, 7*mm, f'Page {canvas.getPageNumber()}')
        canvas.restoreState()

    tmp = tempfile.mkdtemp(prefix='holter_strip_')
    try:
        story = strip_flowables(session_dir, title, body, small, orange, border, panel, dark,
                                only=strip, png_dir=tmp)
        if len(story) <= 2:             # the title and its line only
            raise ValueError("the strip is outside the recording, nothing to draw")
        doc = SimpleDocTemplate(out_path, pagesize=pagesize, rightMargin=15*mm, leftMargin=15*mm,
                                topMargin=14*mm, bottomMargin=14*mm,
                                title=f"ECG strip {strip.get('label', '')} "
                                      f"{strip.get('start_time', '')} - {strip.get('end_time', '')}")
        doc.build(story, onFirstPage=chrome, onLaterPages=chrome)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ======================================================================
# PART 4  Full Disclosure: the dashed boxes and the controller
# ======================================================================
# ----------------------------------------------------------------------
# The dashed boxes over Full Disclosure
# ----------------------------------------------------------------------
class ReportStripOverlay(QWidget):
    """Transparent layer over Full Disclosure's canvas frame that draws
    every strip of the report as a dashed box across all leads -- its border
    only, the trace inside left as it is (2026-12-17, the user: "strip k
    andar fill in color nhi aan chaiye") -- with its tag
    at the bottom of the first lead's row -- clear of the segment labels (top
    of the frame) and of the HR / RR numbers the strips draw above the trace.
    The doctor's strips are tagged "STRIP", the auto ones "AUTO" (amber
    text), the open Add Event popup's strip (PREVIEW_SOURCE) with its times
    only; a tag that would cover another one moves up. Mouse events pass
    through to the strips (the right-click is hit-tested by time in
    ReportStripController.strip_at_sec)."""

    _TAG_Y = 26                     # used until set_view() gives the first row's bottom

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        self.setStyleSheet("background: transparent;")
        self._strips: List[dict] = []
        self._view = None           # (start_sec, end_sec, x0, x1) of the strips on screen
        self._row_bottom = None     # y of the first lead row's bottom edge

    def set_view(self, start_sec: float, end_sec: float, x0: int, x1: int, row_bottom: Optional[int] = None):
        self._view = (float(start_sec), float(end_sec), int(x0), int(x1))
        self._row_bottom = row_bottom
        self.update()

    def set_strips(self, strips: List[dict]):
        self._strips = list(strips)
        self.update()

    def paintEvent(self, event):
        if not self._strips or self._view is None:
            return
        v0, v1, x0, x1 = self._view
        if v1 <= v0 or x1 <= x0:
            return
        scale = (x1 - x0) / (v1 - v0)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, False)
        h = self.height()
        col = QColor(STRIP_BOX_COLOR)
        pen = QPen(col, 2, Qt.CustomDashLine)
        pen.setDashPattern([5, 4])
        font = QFont(painter.font())
        font.setPixelSize(10)
        font.setBold(True)
        painter.setFont(font)
        fm = painter.fontMetrics()
        placed: List[QRectF] = []           # tags drawn so far (one never covers another)
        for s in sorted(self._strips, key=lambda s: float(s.get('start_sec', 0))):
            a, b = float(s.get('start_sec', 0)), float(s.get('end_sec', 0))
            if b <= v0 or a >= v1:
                continue
            sx = x0 + (max(a, v0) - v0) * scale
            ex = x0 + (min(b, v1) - v0) * scale
            painter.setPen(pen)
            painter.drawLine(int(sx), 1, int(ex), 1)
            painter.drawLine(int(sx), h - 2, int(ex), h - 2)
            if a >= v0:                 # the strip's own edges only, not the screen's
                painter.drawLine(int(sx), 1, int(sx), h - 2)
            if b <= v1:
                painter.drawLine(int(ex), 1, int(ex), h - 2)
            auto = s.get('source') == 'auto'
            if s.get('source') == PREVIEW_SOURCE:     # not added yet: no label
                tag = f"{s.get('start_time', '')} - {s.get('end_time', '')}"
            else:
                tag = (f"{'AUTO' if auto else 'STRIP'}  {s.get('label', '')}  "
                       f"{s.get('start_time', '')} - {s.get('end_time', '')}")
            tw = fm.horizontalAdvance(tag) + 10
            th = fm.height() + 4
            tx = int(sx) + 4
            ty = (self._row_bottom - th - 4) if self._row_bottom else self._TAG_Y
            r = QRectF(tx, ty, tw, th)
            for _ in range(6):              # up one tag height while it covers another
                if not any(r.intersects(p) for p in placed) or r.top() - th - 2 < 0:
                    break
                r.translate(0, -(th + 2))
            placed.append(QRectF(r))
            painter.setPen(Qt.NoPen)
            painter.setBrush(QColor(10, 20, 35, 200))
            painter.drawRoundedRect(r, 3, 3)
            painter.setPen(QColor(AUTO_TAG_COLOR if auto else STRIP_BOX_COLOR))
            painter.drawText(r, Qt.AlignCenter, tag)
            painter.setBrush(Qt.NoBrush)
        painter.end()


# ----------------------------------------------------------------------
# Full Disclosure's side: add / edit / delete, Undo, the overlay
# ----------------------------------------------------------------------
# ----------------------------------------------------------------------
# "Instant print" / "Export as pdf" helpers (the controller's _output)
# ----------------------------------------------------------------------
PRINT_DPI = 300                     # a printed page's resolution at most (as EDIT PREVIEW)
_LAST_PDF_DIR = ['']                # the folder the last strip PDF went to, this run of the app


def _without_modified(strip: dict) -> dict:
    return {k: v for k, v in strip.items() if k != 'modified'}


def _pdf_start_dir() -> str:
    """Where "Export as pdf" opens: the folder used last, else Documents."""
    d = _LAST_PDF_DIR[0]
    if d and os.path.isdir(d):
        return d
    from PyQt5.QtCore import QStandardPaths
    docs = QStandardPaths.writableLocation(QStandardPaths.DocumentsLocation)
    return docs if docs and os.path.isdir(docs) else os.path.expanduser('~')


def _print_pdf(parent, pdf_path: str, doc_name: str) -> Optional[str]:
    """The Windows print dialog (A4), then every page of `pdf_path` on its
    own sheet, fitted to the printable area and centred, rendered at the
    printer's resolution up to PRINT_DPI -- as EDIT PREVIEW prints the report
    (holter_edit_preview._paint_pages). Each sheet turned as its page: a
    horizontal strip's landscape pages on landscape sheets (2026-12-18, E82;
    the dialog opens with the first page's). The printer's name; None when
    the dialog was cancelled. Raises when printing fails."""
    from PyQt5.QtCore import QRect
    from PyQt5.QtGui import QImage, QPageLayout
    from PyQt5.QtPrintSupport import QAbstractPrintDialog, QPrintDialog, QPrinter
    from PyQt5.QtWidgets import QApplication, QDialog
    try:
        import pymupdf
    except ImportError:
        import fitz as pymupdf
    doc = pymupdf.open(pdf_path)
    painter = QPainter()
    try:
        wide = [doc[n].rect.width > doc[n].rect.height for n in range(doc.page_count)]

        def turn(n: int):
            # before the painter starts / before each new page (Qt applies
            # a page layout from the next page on)
            printer.setPageOrientation(QPageLayout.Landscape if wide[n] else QPageLayout.Portrait)

        printer = QPrinter(QPrinter.HighResolution)
        printer.setDocName(doc_name)
        printer.setPageSize(QPrinter.A4)
        if wide:
            turn(0)
        dlg = QPrintDialog(printer, parent)
        dlg.setWindowTitle("Print strip")
        dlg.setOption(QAbstractPrintDialog.PrintPageRange, False)
        if dlg.exec_() != QDialog.Accepted:
            return None
        dpi = max(72, min(int(printer.resolution()), PRINT_DPI))
        if wide:
            turn(0)
        if not painter.begin(printer):
            raise RuntimeError("the printer could not be started")
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            for n in range(doc.page_count):
                if n:
                    turn(n)
                    if not printer.newPage():
                        raise RuntimeError("the printer did not take the next page")
                area = printer.pageRect()   # device pixels; the painter's 0, 0 is its top left
                pix = doc[n].get_pixmap(dpi=dpi, alpha=False)
                img = QImage(pix.samples, pix.width, pix.height, pix.stride, QImage.Format_RGB888)
                size = img.size().scaled(area.width(), area.height(), Qt.KeepAspectRatio)
                painter.drawImage(QRect((area.width() - size.width()) // 2,
                                        (area.height() - size.height()) // 2,
                                        size.width(), size.height()), img)
        finally:
            QApplication.restoreOverrideCursor()
    finally:
        if painter.isActive():
            painter.end()
        doc.close()
    return printer.printerName() or 'the printer'


class ReportStripController:
    """Owns one recording's strips while Full Disclosure is open: loads and
    saves the doctor's strips and the deleted auto strips, works out the
    auto strips (PART 2, on a worker thread: ~0.2 s for 1 h,
    seconds for 24-48 h), keeps the dashed boxes in step with the strips on
    screen, and runs Add / Edit / Delete (each one an Undo step of the
    dialog); while an Add Event / Edit popup is open, its strip is a
    dashed box too (set_preview). The popup's "Instant print" / "Export as
    pdf" add the strip and then print it / write it to a PDF
    (output_from_dialog)."""

    def __init__(self, fd_dialog, canvas_frame):
        self._fd = fd_dialog
        self._frame = canvas_frame
        self.overlay = ReportStripOverlay(canvas_frame)
        self.overlay.setGeometry(canvas_frame.rect())
        self.overlay.show()
        sd = self.session_dir
        self._strips: List[dict] = load_strips(sd) if sd else []           # the doctor's
        self._deleted_auto: List[dict] = load_deleted_auto(sd) if sd else []
        self._auto: List[dict] = []         # every auto strip (deleted ones too)
        self._auto_fp = None                # input_fingerprint the auto strips are from
        self._auto_job = None               # [fingerprint, result, done] of the running worker
        self._auto_checked = 0.0
        self._auto_timer = QTimer(self.overlay)
        self._auto_timer.setInterval(200)
        self._auto_timer.timeout.connect(self._auto_poll)
        self._preview: Optional[dict] = None    # the open Add Event popup's strip (set_preview)
        self._preview_hide: Optional[str] = None   # id of the strip that popup edits
        self._show()
        self.check_auto(force=True)

    # -- recording -----------------------------------------------------
    @property
    def session_dir(self) -> Optional[str]:
        p = getattr(getattr(self._fd, '_engine', None), 'ecgh_path', None)
        return os.path.dirname(p) if p else None

    def _recording_start(self) -> float:
        reader = getattr(getattr(self._fd, '_engine', None), '_reader', None)
        try:
            return float(getattr(reader, 'start_time', 0.0) or 0.0)
        except (TypeError, ValueError):
            return 0.0

    def _duration(self) -> float:
        try:
            return float(self._fd._engine.duration_sec)
        except Exception:
            return 0.0

    @property
    def strips(self) -> List[dict]:
        """The doctor's own strips."""
        return list(self._strips)

    def visible_auto(self) -> List[dict]:
        """The auto strips the doctor has not deleted."""
        return [s for s in self._auto if not is_deleted(s, self._deleted_auto)]

    # -- the auto strips -------------------------------------------------
    def check_auto(self, force: bool = False):
        """Work the auto strips out again (on a worker thread) when their
        saved results changed (_INPUT_FILES) -- a detection re-run, a beat
        relabelled, a segment edited, an AF episode marked by hand (not the
        Auto Arrhythmia button since 2026-12-30). Looks at most every
        AUTO_CHECK_SEC unless `force`."""
        sd = self.session_dir
        if not sd or self._auto_job is not None:
            return
        now = time.monotonic()
        if not force and now - self._auto_checked < AUTO_CHECK_SEC:
            return
        self._auto_checked = now
        fp = input_fingerprint(sd)
        if fp == self._auto_fp:
            return
        job = [fp, None, False]

        def work():
            try:
                job[1] = compute_auto_strips(sd)
            except Exception as e:
                print(f"[Report Strips] Auto strips failed: {e}")
            job[2] = True

        self._auto_job = job
        threading.Thread(target=work, name='report-auto-strips', daemon=True).start()
        self._auto_timer.start()

    def _auto_poll(self):
        job = self._auto_job
        if job is None or not job[2]:
            return
        self._auto_timer.stop()
        self._auto_job = None
        self._auto_fp = job[0]          # None (results not saved yet): tried again when they change
        self._auto = list(job[1] or [])
        self._show()
        self.sync_overlay()
        if job[1]:
            print(f"[Report Strips] {len(self._auto)} auto strips "
                  f"({len(self.visible_auto())} not deleted)")

    # -- overlay -------------------------------------------------------
    def _show(self):
        shown = [s for s in self._strips + self.visible_auto()
                 if self._preview_hide is None or s.get('id') != self._preview_hide]
        if self._preview is not None:
            shown.append(self._preview)
        self.overlay.set_strips(shown)

    def set_preview(self, data: Optional[dict], hide_id: Optional[str] = None,
                    follow: bool = True):
        """The open Add Event popup's strip as a dashed box (2026-12-17, the
        user: "Add event option select krte hi ya space dabate hi pop up k
        under FD vale screen par uss time se vo dashed line dikhne lag
        jaye"): from its Strip start time and Print Len. (`data`:
        AddEventDialog.strip_data / strip_changed), drawn again on every
        change -- << / >> move it 1 s. Tagged with its times only; the label
        comes when "Add Event" saves it (a STRIP box). `follow`: the screen
        moves with a box that leaves it (_keep_in_view). `hide_id`: the
        strip the popup edits, not drawn meanwhile. None: popup closed, box
        gone. Never saved, not in Undo."""
        self._preview_hide = hide_id if data is not None else None
        self._preview = None
        if data is not None:
            strip = make_strip(data, self._recording_start(), self._duration())
            if strip is not None:                   # None: start outside the recording
                strip['source'] = PREVIEW_SOURCE
                self._preview = strip
        self._show()
        self.sync_overlay()
        if self._preview is not None and follow:
            self._keep_in_view(self._preview)

    def _keep_in_view(self, strip: dict):
        """Scroll Full Disclosure the least that shows the whole box (a box
        longer than the screen: its start at the screen's left edge)."""
        go = getattr(self._fd, '_go_to_time', None)
        win = float(getattr(self._fd, '_window_sec', 0) or 0)
        bar = getattr(self._fd, 'time_scrollbar', None)
        if bar is not None:
            v0 = bar.value() / 100.0                # where the screen is going (a scroll may be queued)
        else:
            v0 = getattr(self._fd, '_current_start', None)
        if not callable(go) or win <= 0 or v0 is None:
            return
        a, b, v0 = float(strip['start_sec']), float(strip['end_sec']), float(v0)
        if a < v0 - 1e-6 or b - a > win:
            target = a
        elif b > v0 + win + 1e-6:
            target = b - win
        else:
            return
        if abs(target - v0) > 0.005:
            go(target)

    def sync_overlay(self):
        """Put the dashed boxes where the strips on screen are now (called
        on every Full Disclosure frame, ~0.1 ms; every AUTO_CHECK_SEC it also
        looks whether the auto strips' results changed, ~0.1 ms)."""
        self.overlay.setGeometry(self._frame.rect())
        self.check_auto()
        canvases = getattr(self._fd, '_canvases', None) or []
        ref = canvases[0] if canvases else None
        if ref is None or not hasattr(ref, '_start_sec') or getattr(ref, '_data', None) is None:
            return
        n, fs, w = len(ref._data), float(getattr(ref, '_fs', 0) or 0), ref.width()
        if n <= 0 or fs <= 0 or w <= 0:
            return
        x0 = ref.mapTo(self._frame, QPoint(0, 0)).x()
        bottom = ref.mapTo(self._frame, QPoint(w, ref.height()))
        self.overlay.set_view(ref._start_sec, ref._start_sec + n / fs, x0, bottom.x(), bottom.y())
        self.overlay.raise_()

    def strip_at_sec(self, sec: float) -> Optional[dict]:
        """The strip under a time: the doctor's (the latest added when
        several) before an auto one."""
        for s in list(reversed(self._strips)) + self.visible_auto():
            if float(s.get('start_sec', 0)) <= sec <= float(s.get('end_sec', 0)):
                return s
        return None

    # -- Undo ------------------------------------------------------------
    def snapshot(self) -> dict:
        return {'strips': copy.deepcopy(self._strips), 'deleted_auto': copy.deepcopy(self._deleted_auto)}

    def restore(self, snap):
        """Undo: the strips and deleted auto strips as they were (`snap` from
        snapshot(); a plain list: the doctor's strips only). Written only
        when they differ (an Undo of a beat / segment action leaves the file
        alone)."""
        if isinstance(snap, dict):
            strips = copy.deepcopy(snap.get('strips') or [])
            deleted = copy.deepcopy(snap.get('deleted_auto') or [])
        else:
            strips, deleted = copy.deepcopy(snap or []), list(self._deleted_auto)
        if strips == self._strips and deleted == self._deleted_auto:
            return
        self._strips, self._deleted_auto = strips, deleted
        self._save()

    def _save(self):
        if self.session_dir:
            save_strips(self.session_dir, self._strips, self._deleted_auto)
        self._show()
        self.sync_overlay()

    def _push_undo(self, label: str):
        snap = getattr(self._fd, '_snapshot_state', None)
        if callable(snap):
            snap(label)

    def _mark_auto_deleted(self, strip: dict):
        now = datetime.now().isoformat(timespec='seconds')
        for kind in strip.get('auto_kinds') or []:
            self._deleted_auto.append({'kind': kind, 'event_sec': strip.get('event_sec', strip.get('start_sec')),
                                       'label': strip.get('label', ''), 'deleted': now})

    # -- Add / Edit / Delete -------------------------------------------
    def _message(self, text: str, warning: bool = False):
        try:
            from PyQt5.QtWidgets import QMessageBox
            from .panels.holter_hrv import themed_message_box
            themed_message_box(self._fd, QMessageBox.Warning if warning else QMessageBox.Information,
                               "Report strip", text)
        except Exception as e:
            print(f"[Report Strips] {text} ({e})")

    def add_from_dialog(self, data: dict) -> Optional[dict]:
        """The Add Event popup's "Add Event": save the strip (one Undo step)."""
        strip = make_strip(data, self._recording_start(), self._duration())
        if strip is None:
            self._message("The strip start time is outside this recording.")
            return None
        for s in self._strips:
            if same_strip(s, strip):
                self._message(f"This strip is already in the report ({s.get('start_time')} - {s.get('end_time')}).")
                return None
        self._push_undo("Add strip")
        self._strips.append(strip)
        self._save()
        print(f"[Report Strips] Added {strip['label']} {strip['start_time']} - {strip['end_time']} "
              f"({strip['length_sec']:g} s, {', '.join(strip['leads'])})")
        return strip

    def edit(self, strip: dict):
        """Open the Add Event popup filled with this strip; its "Save" changes
        the strip (one Undo step). An auto strip saved this way becomes the
        doctor's own strip, and the auto one is left out (as deleted)."""
        try:
            from .add_event_dialog import AddEventDialog
        except ImportError:
            from ecg.holter.add_event_dialog import AddEventDialog
        start = datetime.fromtimestamp(self._recording_start())
        dlg = AddEventDialog(self._fd, start_time=start, current_sec=float(strip.get('start_sec', 0)))
        dlg.load_strip(strip)
        if strip.get('source') == 'auto':
            dlg.event_added.connect(lambda data: self._on_auto_edited(strip, data))
        else:
            sid = strip.get('id')
            dlg.event_added.connect(lambda data: self._on_edited(sid, data))
        # the strip being edited moves with << / >> as a dashed box (set_preview)
        hide = strip.get('id')
        dlg.strip_changed.connect(lambda data: self.set_preview(data, hide_id=hide))
        self.set_preview(dlg.strip_data(), hide_id=hide, follow=False)
        try:
            dlg.exec_()
        finally:
            self.set_preview(None)

    def _on_edited(self, sid: str, data: dict):
        # "Save"; "Instant print" / "Export as pdf" save the same way, then
        # print the strip / write it to a PDF (2026-12-17, E80; did nothing)
        action = data.get('action', 'add_event')
        if action != 'add_event' and action not in self.OUTPUT_ACTIONS:
            return
        idx = next((i for i, s in enumerate(self._strips) if s.get('id') == sid), None)
        if idx is None:
            return
        new = make_strip(data, self._recording_start(), self._duration(), old=self._strips[idx])
        if new is None:
            self._message("The strip start time is outside this recording.")
            return
        same = _without_modified(new) == _without_modified(self._strips[idx])
        if not (same and action in self.OUTPUT_ACTIONS):     # only printed: no empty Undo step
            self._push_undo("Edit strip")
            self._strips[idx] = new
            self._save()
            print(f"[Report Strips] Edited {new['label']} {new['start_time']} - {new['end_time']}")
        if action in self.OUTPUT_ACTIONS:
            self._output_later(self._strips[idx], action)

    def _on_auto_edited(self, auto_strip: dict, data: dict):
        # "Save" -- and "Instant print" / "Export as pdf", which save the same
        # way (the doctor's strip now) before printing it (2026-12-17, E80)
        action = data.get('action', 'add_event')
        if action != 'add_event' and action not in self.OUTPUT_ACTIONS:
            return
        new = make_strip(data, self._recording_start(), self._duration())
        if new is None:
            self._message("The strip start time is outside this recording.")
            return
        self._push_undo("Edit strip")
        self._strips.append(new)
        self._mark_auto_deleted(auto_strip)
        self._save()
        print(f"[Report Strips] Auto strip {auto_strip.get('label')} saved as the doctor's: "
              f"{new['label']} {new['start_time']} - {new['end_time']}")
        if action in self.OUTPUT_ACTIONS:
            self._output_later(new, action)

    # -- Instant print / Export as pdf (the Add Event popup) -------------
    OUTPUT_ACTIONS = ('instant_print', 'export_pdf')

    def output_from_dialog(self, data: dict, action: str) -> Optional[dict]:
        """The popup's "Instant print" / "Export as pdf" (2026-12-17, E80; were
        TODO: nothing was printed and the strip was not even saved): the
        strip is added as "Add Event" adds it (the same strip already in the
        report -- same stretch, leads and label -- not twice), then printed /
        written to a PDF as the popup set it, once the popup has closed
        (_output)."""
        strip = make_strip(data, self._recording_start(), self._duration())
        if strip is None:
            self._message("The strip start time is outside this recording.")
            return None
        if not any(same_strip(s, strip) for s in self._strips):
            strip = self.add_from_dialog(data) or strip
        self._output_later(strip, action)
        return strip

    def _output_later(self, strip: dict, action: str):
        QTimer.singleShot(0, lambda: self._output(strip, action))

    def _output(self, strip: dict, action: str):
        """The popup's "Export as pdf": the strip's page(s) (strip_pdf) to a
        file the doctor names (first time the Documents folder, then the last
        one used); "Instant print": the Windows print dialog, then the page(s)
        to the printer (_print_pdf). A message says where it went."""
        import shutil
        import tempfile
        from PyQt5.QtWidgets import QApplication, QFileDialog
        sd = self.session_dir
        if not sd:
            return
        stem = os.path.basename(os.path.normpath(sd)) or 'recording'
        name = f"{stem}_strip_{str(strip.get('start_time', '')).replace(':', '-')}"
        path = ''
        if action == 'export_pdf':
            path, _ = QFileDialog.getSaveFileName(self._fd, "Export strip as PDF",
                                                  os.path.join(_pdf_start_dir(), name + '.pdf'),
                                                  "PDF files (*.pdf)")
            if not path:
                return
            if not path.lower().endswith('.pdf'):
                path += '.pdf'
            _LAST_PDF_DIR[0] = os.path.dirname(path)
        tmp = tempfile.mkdtemp(prefix='holter_strip_pdf_')
        try:
            pdf = os.path.join(tmp, name + '.pdf')
            QApplication.setOverrideCursor(Qt.WaitCursor)
            try:
                strip_pdf(sd, strip, pdf)
            finally:
                QApplication.restoreOverrideCursor()
            if action == 'export_pdf':
                shutil.copyfile(pdf, path)
                self._message(f"The strip was saved as a PDF:\n{path}")
            else:
                printer = _print_pdf(self._fd, pdf, f"ECG strip {strip.get('label', '')} "
                                                    f"{strip.get('start_time', '')}")
                if printer is not None:
                    self._message(f"The strip was sent to {printer}.")
        except Exception as e:
            what = "save the PDF" if action == 'export_pdf' else "print the strip"
            self._message(f"Could not {what}:\n{e}", warning=True)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def delete(self, strip: dict):
        if strip.get('source') == 'auto':
            if is_deleted(strip, self._deleted_auto):
                return
            self._push_undo("Delete auto strip")
            self._mark_auto_deleted(strip)
            self._save()
            print(f"[Report Strips] Deleted auto strip {strip.get('label')} "
                  f"{strip.get('start_time')} - {strip.get('end_time')}")
            return
        sid = strip.get('id')
        if not any(s.get('id') == sid for s in self._strips):
            return
        self._push_undo("Delete strip")
        self._strips = [s for s in self._strips if s.get('id') != sid]
        self._save()
        print(f"[Report Strips] Deleted {strip.get('label')} {strip.get('start_time')} - {strip.get('end_time')}")

    # -- right-click menu ------------------------------------------------
    def add_menu_actions(self, menu, strip: dict):
        """"Edit strip" / "Delete strip" ("Delete auto strip") for the strip
        under the click, added to one of Full Disclosure's right-click menus."""
        from PyQt5.QtWidgets import QAction
        span = f"{strip.get('start_time', '')} - {strip.get('end_time', '')}"
        edit_act = QAction(f"Edit strip ({span})", menu)
        edit_act.triggered.connect(lambda _=False: self.edit(strip))
        menu.addAction(edit_act)
        del_act = QAction("Delete auto strip" if strip.get('source') == 'auto' else "Delete strip", menu)
        del_act.triggered.connect(lambda _=False: self.delete(strip))
        menu.addAction(del_act)

    def show_strip_menu(self, strip: dict, global_pos, style_sheet: str = ''):
        """A menu with only the strip's actions (Segment Selection mode,
        right-click on a strip outside any segment)."""
        from PyQt5.QtWidgets import QMenu
        menu = QMenu(self._fd)
        if style_sheet:
            menu.setStyleSheet(style_sheet)
        self.add_menu_actions(menu, strip)
        menu.exec_(global_pos)
