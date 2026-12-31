"""
ecg/holter/report_generator.py
================================
Generates a clinical Holter report PDF from a completed recording session.

Reads:  metrics.jsonl (produced by HolterAnalysisWorker)
        recording.ecgh (for representative ECG strip)
Writes: holter_report.pdf

Reuses existing infrastructure:
  - ecg_report_generator.py utilities (patient info formatting, PDF setup)
  - matplotlib for charts (already a dependency)
"""

import os
import sys
import json
import time
import traceback
import numpy as np
from datetime import datetime
from typing import Any, List, Dict, Optional, Sequence, Tuple

from .session_store import load_events, load_metrics

# Add project root
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(_THIS_DIR)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)


def _r_on_t_strip_png(session_dir: str, t_sec: float) -> Optional[str]:
    """A 10 s Lead II strip with the R-on-T PVC at t_sec in its middle,
    marked, on ECG paper (0.2 s / 0.5 mV big squares, 0.04 s / 0.1 mV small;
    mV at the recorder's own scale, ischemia_detection._SCREEN_ADC_PER_MV),
    using the same Full Disclosure display filter as the report's ECG strips;
    saved as r_on_t_strip.png next to the recording. The x axis is the system
    time. None when it can't be drawn."""
    try:
        from .file_format import ECGHFileReader
        from .report_strips import _read_mv
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        reader = ECGHFileReader(os.path.join(session_dir, 'recording.ecgh'))
        try:
            fs = float(reader.fs)
            names = list(reader.lead_names)
            t0 = max(0.0, t_sec - 5.0)
            t1 = min(float(reader.duration_sec), t0 + 10.0)
            sig, fs = _read_mv(reader, t0, t1)
        finally:
            reader.close()
        if 'II' not in names or not sig or sig.get('II') is None:
            return None
        mv = np.asarray(sig['II'], dtype=float)
        if mv.size < int(2 * fs):
            return None
        tt = t0 + np.arange(mv.size) / fs
        lo = min(-1.0, float(np.floor(np.percentile(mv, 0.5) * 2) / 2) - 0.5)
        hi = max(1.5, float(np.ceil(np.percentile(mv, 99.5) * 2) / 2) + 0.5)
        fig, ax = plt.subplots(figsize=(10.0, 2.6))
        for step, col, lw in ((0.04, '#F6DADA', 0.3), (0.2, '#E8A5A5', 0.6)):
            for gx in np.arange(t0, t1 + 1e-9, step):
                ax.axvline(gx, color=col, linewidth=lw, zorder=0)
        for step, col, lw in ((0.1, '#F6DADA', 0.3), (0.5, '#E8A5A5', 0.6)):
            for gy in np.arange(np.floor(lo / step) * step, hi + 1e-9, step):
                ax.axhline(gy, color=col, linewidth=lw, zorder=0)
        ax.plot(tt, mv, color='black', linewidth=0.8, zorder=2)
        ax.annotate('R-on-T PVC', xy=(t_sec, hi - 0.15), ha='center', va='top', fontsize=8,
                    color='#B03A2E', fontweight='bold', zorder=3)
        ax.axvline(t_sec, ymin=0.80, ymax=0.88, color='#B03A2E', linewidth=1.2, zorder=3)
        ticks = np.arange(np.ceil(t0), t1 + 1e-9, 1.0)
        ax.set_xticks(ticks)
        ax.set_xticklabels([_format_system_time(session_dir, float(v)) for v in ticks], fontsize=6)
        ax.set_yticks([])
        ax.set_xlim(t0, t1)
        ax.set_ylim(lo, hi)
        ax.text(0.005, 0.97, 'Lead II', transform=ax.transAxes, fontsize=7, va='top', fontweight='bold')
        for side in ax.spines.values():
            side.set_visible(False)
        path = os.path.join(session_dir, 'r_on_t_strip.png')
        fig.savefig(path, dpi=150, bbox_inches='tight')
        plt.close(fig)
        return path
    except Exception as e:
        print(f"[HolterReport] R-on-T strip not drawn: {e}")
        return None


def _detector_owns_label(label: str) -> bool:
    """Labels decided only by the waveform auto-segment detector. For these,
    the live recording pipeline's stored tally (summary['arrhythmia_counts'])
    is not used -- it has logged e.g. Sinus Bradycardia at a steady 60 bpm,
    which showed up here as episodes with no occurring time."""
    lower = str(label or '').lower()
    return lower in {
        'ventricular fibrillation', 'ventricular tachycardia', 'atrial fibrillation', 'atrial flutter',
        'supraventricular tachycardia (svt)', 'atrial tachycardia', 'sinus bradycardia', 'sinus tachycardia',
        'sinus arrhythmia', 'artifact',
    } or 'av block' in lower or 'bundle branch block' in lower


def _load_auto_segment_events(session_dir: str) -> List[Dict[str, object]]:
    """The segments of the same waveform auto-segment detector Full
    Disclosure uses, with the doctor's label changes in and the segments
    deleted in Full Disclosure / AF ANALYSIS left out.

    Read whether or not "Auto Arrhythmia Detection" was clicked in Full
    Disclosure (2026-12-30, the user: the report, OVERVIEW and REPLAY show
    the detected rhythms without the button; the button only shows the
    marks in Full Disclosure). Was: [] until the button was clicked, so the
    report showed plain NSR and AF / Flutter burden "-" while AF ANALYSIS
    listed the episodes.
    """
    ecgh_path = os.path.join(session_dir, 'recording.ecgh')
    if not os.path.exists(ecgh_path):
        return []
    try:
        from .file_format import ECGHFileReader
        from .auto_segment_arrthymia_detection import detect_arrhythmias
        reader = ECGHFileReader(ecgh_path)
        events = []

        # Load any auto segments that the user deleted in Full Disclosure
        deleted_segments = []
        del_path = os.path.join(session_dir, 'deleted_auto_segments.json')
        if os.path.exists(del_path):
            try:
                with open(del_path, 'r', encoding='utf-8') as df:
                    deleted_segments = json.load(df)
            except Exception as e:
                print(f"[HolterReport] Error reading deleted_auto_segments: {e}")

        def _is_deleted(start_s, end_s, lbl):
            lbl_lower = lbl.strip().lower()
            for ds in deleted_segments:
                ds_start = float(ds.get('start_sec', 0.0) or 0.0)
                ds_end = float(ds.get('end_sec', ds_start) or ds_start)
                ds_lbl = str(ds.get('label', '')).strip().lower()
                overlap = max(0.0, min(end_s, ds_end) - max(start_s, ds_start))
                if overlap > 0.5 or (abs(start_s - ds_start) < 1.0 and abs(end_s - ds_end) < 1.0):
                    if ds_lbl in lbl_lower or lbl_lower in ds_lbl:
                        return True
            return False

        from .ischemia_detection import ST_LABELS
        from .auto_segment_edits import apply_edits_to_segments
        # with the doctor's label changes (auto_segment_edits)
        for segment in apply_edits_to_segments(detect_arrhythmias(reader), session_dir):
            start_sec = float(segment.get('start_sec', 0.0) or 0.0)
            end_sec = float(segment.get('end_sec', 0.0) or 0.0)
            rhythm_lbl = str(segment.get('detected_rhythm', segment.get('label', 'Event')))
            # ST Elevation / Depression episodes have their own ST ANALYSIS
            # page (_load_st_episodes); they are not arrhythmia rows.
            if rhythm_lbl in ST_LABELS:
                continue
            if _is_deleted(start_sec, end_sec, rhythm_lbl):
                continue
            events.append({
                'timestamp': start_sec,
                'start_sec': start_sec,
                'end_sec': end_sec,
                'end_timestamp': end_sec,
                'label': rhythm_lbl,
                'event_type': rhythm_lbl,
                'start_time_str': segment.get('start_time_str', ''),
                'end_time_str': segment.get('end_time_str', ''),
                'duration': max(0.0, end_sec - start_sec),
                'source': 'Auto',
                'confidence': 1.0,
                'edited': bool(segment.get('edited')),
                'original_label': segment.get('original_label', ''),
            })
        return events
    except Exception as exc:
        print(f"[HolterReport] Could not load auto segments: {exc}")
        return []


def auto_segments_read(session_dir: str) -> bool:
    """True when the recording's auto segments could be read (the detection
    ran; _load_auto_segment_events had them, even none). Without them the
    report says the rhythm episodes / AF burden were not assessed, with
    them that none was detected."""
    try:
        from .auto_segment_arrthymia_detection import get_cached_detection
        return get_cached_detection(os.path.join(session_dir, 'recording.ecgh')) is not None
    except Exception:
        return False


def af_type_of(label) -> Optional[str]:
    """'Atrial Fibrillation' or 'Atrial Flutter' for an AF / flutter label
    (any wording, "AFib" too), None for every other -- Ventricular
    Fibrillation / VFib / VTach never ('fibrillation' alone would take them
    in). The one rule AF ANALYSIS (HolterAFPanel._af_type_from_label),
    page 1's AF / Flutter box, the findings page, OVERVIEW / REPLAY
    (recording_stats) and the Longest AF strip count AF / Flutter by."""
    low = str(label or '').lower()
    if 'ventricular' in low or 'vfib' in low or 'vtach' in low:
        return None
    if 'flutter' in low:
        return 'Atrial Flutter'
    if 'fibrillation' in low or 'afib' in low:
        return 'Atrial Fibrillation'
    return None


def af_episodes(session_dir: str, auto_events=None) -> List[Dict[str, Any]]:
    """Every AF / Flutter episode of the recording -- the list AF ANALYSIS
    shows (2026-12-30): the auto segments (`auto_events`, else
    _load_auto_segment_events: the doctor's label changes in, the deleted
    ones out) and the ones marked by hand in Full Disclosure
    (manual_segments.json; the burden left them out before). Each
    {'start_sec', 'end_sec', 'label', 'type' (af_type_of), 'source' 'Auto'
    / 'Manual'}, by start; an episode with end <= start left out."""
    if auto_events is None:
        auto_events = _load_auto_segment_events(session_dir)
    try:
        with open(os.path.join(session_dir, 'manual_segments.json'), 'r', encoding='utf-8') as f:
            manual = json.load(f) or []
    except (OSError, ValueError):
        manual = []
    out = []
    for source, items in (('Auto', auto_events or []), ('Manual', manual if isinstance(manual, list) else [])):
        for e in items:
            if not isinstance(e, dict):
                continue
            kind = af_type_of(e.get('label', ''))
            if kind is None:
                continue
            try:
                s = float(e.get('start_sec', 0.0) or 0.0)
                t = float(e.get('end_sec', s) or s)
            except (TypeError, ValueError):
                continue
            if t > s:
                out.append({'start_sec': s, 'end_sec': t, 'label': str(e.get('label', '')),
                            'type': kind, 'source': source})
    out.sort(key=lambda e: (e['start_sec'], e['end_sec']))
    return out


def af_summary(episodes, duration: float) -> Dict[str, Any]:
    """The AF / Flutter numbers of `episodes` (af_episodes; AF ANALYSIS's
    rows), the same on AF ANALYSIS, OVERVIEW / REPLAY (recording_stats),
    page 1's box and the findings page: 'episodes' (how many), 'by_type'
    [(type, n)] most first (equal ones in time order), 'total_sec' -- the
    time in AF / Flutter, a stretch two episodes share (one marked by hand
    over an auto one) counted once --, 'pct' (total / `duration`, the
    recording), 'longest_sec' and 'longest_start' (the first of equal ones;
    None without an episode)."""
    episodes = list(episodes or [])
    counts = {}
    for e in episodes:
        counts[e['type']] = counts.get(e['type'], 0) + 1
    longest = max(episodes, key=lambda e: e['end_sec'] - e['start_sec'], default=None)
    total = _span_union_sec([(e['start_sec'], e['end_sec']) for e in episodes])
    return {'episodes': len(episodes),
            'by_type': sorted(counts.items(), key=lambda x: -x[1]),
            'total_sec': total,
            'pct': (100.0 * total / duration) if duration > 0 else 0.0,
            'longest_sec': max(0.0, longest['end_sec'] - longest['start_sec']) if longest else 0.0,
            'longest_start': longest['start_sec'] if longest else None}


def _load_asystole_events(session_dir: str) -> List[Dict[str, object]]:
    """Asystole (sustained flatline) segments for this recording, from the
    fully independent detector in auto_segment_arrthymia_detection.py (see
    the banner comment above detect_asystole_segments_async there).

    Asystole is deliberately not part of the "Auto Arrhythmia Detection"
    pipeline, so it belongs in the Event Timeline whether or not that button
    was ever clicked for this session (since 2026-12-30 the auto segments,
    _load_auto_segment_events() above, are read without the button too).
    """
    ecgh_path = os.path.join(session_dir, 'recording.ecgh')
    if not os.path.exists(ecgh_path):
        return []
    try:
        from .file_format import ECGHFileReader
        from .auto_segment_arrthymia_detection import detect_asystole_segments
        reader = ECGHFileReader(ecgh_path)
        events = []
        for segment in detect_asystole_segments(reader):
            start_sec = float(segment.get('start_sec', 0.0) or 0.0)
            end_sec = float(segment.get('end_sec', 0.0) or 0.0)
            events.append({
                'timestamp': start_sec,
                'start_sec': start_sec,
                'end_sec': end_sec,
                'end_timestamp': end_sec,
                'label': 'Asystole',
                'event_type': 'Asystole',
                'start_time_str': segment.get('start_time_str', ''),
                'end_time_str': segment.get('end_time_str', ''),
                'duration': max(0.0, end_sec - start_sec),
                'source': 'Auto',
                'confidence': 1.0,
            })
        return events
    except Exception as exc:
        print(f"[HolterReport] Could not load Asystole segments: {exc}")
        return []


def _load_ischemia(session_dir: str) -> Dict[str, List[Dict[str, object]]]:
    """{'st': ST episodes, 't': T Inversion episodes, 'tall_t': Tall T Wave
    episodes, ...} of this recording from
    ischemia_detection (reads the recording itself; nothing to do with the
    auto arrhythmia detection). Uses the cached result when there is one.
    With the doctor's ST TENDENCY changes, as OVERVIEW / REPLAY show them:
    events removed there left out, ST at the confirmed I / J / K
    (panels.holter_st.apply_st_doctor_changes)."""
    ecgh_path = os.path.join(session_dir, 'recording.ecgh')
    if not os.path.exists(ecgh_path):
        return {'st': [], 't': []}
    try:
        from .ischemia_detection import compute_ischemia, get_cached_ischemia
        result = get_cached_ischemia(ecgh_path)
        if result is None:
            result = compute_ischemia(ecgh_path)
        try:
            from .panels.holter_st import apply_st_doctor_changes
            result = apply_st_doctor_changes(session_dir, result) or result
        except Exception as exc:
            print(f"[HolterReport] ST TENDENCY changes not applied: {exc}")
        return result
    except Exception as exc:
        print(f"[HolterReport] Could not load ST / T Inversion episodes: {exc}")
        return {'st': [], 't': []}


def _load_qt_dispersion(session_dir: str):
    """The QT of each lead on every 10 s frame (ecg.holter.qt_dispersion,
    the UTILITIES > QT Dispersion page's measurement), for the QT REPORT
    page: the cached result, else measured now (as _load_ischemia; ~6-7 min
    for 14 h the first time). None when there is no recording or it fails."""
    ecgh_path = os.path.join(session_dir, 'recording.ecgh')
    if not os.path.exists(ecgh_path):
        return None
    try:
        from .qt_dispersion import compute_qt_dispersion, get_cached_qt_dispersion
        result = get_cached_qt_dispersion(ecgh_path)
        if result is None:
            result = compute_qt_dispersion(ecgh_path)
        return result
    except Exception as exc:
        print(f"[HolterReport] Could not load the QT dispersion: {exc}")
        return None


def _load_st_episodes(session_dir: str) -> List[Dict[str, object]]:
    """ST Elevation / ST Depression episodes, for the ST ANALYSIS page."""
    episodes = _load_ischemia(session_dir).get('st', [])
    return sorted(episodes, key=lambda s: float(s.get('start_sec', 0.0) or 0.0))


def _load_t_episodes(session_dir: str) -> List[Dict[str, object]]:
    """T Inversion and Tall T Wave episodes together, in time order, for the
    T wave section of the ST ANALYSIS page."""
    result = _load_ischemia(session_dir)
    episodes = list(result.get('t', []) or []) + list(result.get('tall_t', []) or [])
    return sorted(episodes, key=lambda s: float(s.get('start_sec', 0.0) or 0.0))


def generate_holter_report(session_dir: str,
                            patient_info: dict,
                            summary: dict,
                            settings_manager=None,
                            qtc_formula='Bazett') -> str:
    """
    Main entry point. Generates holter_report.pdf in session_dir, with the
    sections ticked in EDIT PREVIEW (load_report_sections; ValueError when
    none is). Returns path to generated PDF.
    """
    try:
        from reportlab.lib.pagesizes import A4, landscape
        from reportlab.lib import colors
        from reportlab.lib.units import mm, cm
        from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer,
                                         Table, TableStyle, Image, PageBreak,
                                         HRFlowable)
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.lib.enums import TA_CENTER, TA_LEFT
        _has_reportlab = True
    except ImportError:
        _has_reportlab = False

    timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = os.path.join(session_dir, f'holter_report_{timestamp_str}.pdf')

    if not _has_reportlab:
        # Fallback: text report
        _generate_text_report(session_dir, patient_info, summary, output_path.replace('.pdf', '.txt'))
        return output_path.replace('.pdf', '.txt')

    # Nothing ticked in EDIT PREVIEW: say so (the text report below is
    # for a PDF that failed)
    if not load_report_sections(session_dir):
        raise ValueError(NO_REPORT_SECTIONS_MSG)

    try:
        with _PDF_BUILD_LOCK:
            return _generate_pdf_report(session_dir, patient_info, summary,
                                         output_path, settings_manager, qtc_formula)
    except Exception as e:
        print(f"[HolterReport] PDF generation error: {e}")
        traceback.print_exc()
        return _generate_text_report(session_dir, patient_info, summary,
                                      output_path.replace('.pdf', '.txt'))


# One PDF build at a time: the build writes its chart images to fixed names
# in session_dir (full_disclosure_page_N.png, hourly_hr_chart.png, ...), so a
# preview build and a "Generate Report" build of the same recording must not
# overlap.
import threading as _threading
_PDF_BUILD_LOCK = _threading.Lock()


def generate_holter_report_preview(session_dir: str,
                                   patient_info: dict,
                                   summary: dict,
                                   settings_manager=None,
                                   qtc_formula='Bazett') -> str:
    """The same PDF as generate_holter_report, written to the system temp
    folder instead of session_dir -- for the PREVIEW tab, so looking at the
    report never saves one. Older previews of this recording are removed.
    Raises on failure (no text-report fallback)."""
    import tempfile
    out_dir = os.path.join(tempfile.gettempdir(), 'holter_report_preview')
    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.basename(os.path.normpath(session_dir)) or 'recording'
    for f in os.listdir(out_dir):
        if f.startswith(stem + '_preview_') and f.endswith('.pdf'):
            try:
                os.remove(os.path.join(out_dir, f))
            except OSError:
                pass  # still open in the viewer; replaced next time
    output_path = os.path.join(out_dir, f'{stem}_preview_{time.time_ns()}.pdf')
    with _PDF_BUILD_LOCK:
        return _generate_pdf_report(session_dir, patient_info, summary,
                                    output_path, settings_manager, qtc_formula)


# -- The report pages the user picks (EDIT PREVIEW tab, 2026-12-15) -----------
# The user, with a standard Holter's "Print Options" list: "ab edit preview me
# ese hi similar options chaiye mujhe, mere report options k according ...
# taaki user konsa page generate krna h vo choose kr sake, ya direct export an
# all". The report's sections in report order -- (key, name, what it holds);
# the name is EDIT PREVIEW's tick box and the section's bookmark in the PDF.
# Every section starts on a new page. The ticks are kept per recording
# (REPORT_SECTIONS_FILE) and both the PREVIEW and Generate Report / PRINT
# build only the ticked sections (_generate_pdf_report).
REPORT_SECTIONS = (
    ('summary', 'Summary Page',
     'Recording summary, significant ECG events, clinical impression, sign-off'),
    ('findings', 'Comprehensive ECG Summary',
     "Findings in words from the Summary Page's numbers, and the doctor's "
     "conclusion (typed below in EDIT PREVIEW)"),
    ('statistics', 'Holter Statistics Overview',
     'Hourly heart rate chart, VE / SVE overview and the hourly table'),
    ('st', 'ST Analysis', 'ST / T trends, Max ST strips, ST event list, T wave and the ST / T conclusion'),
    ('hrv_summary', 'HRV Summary Report',
     'HRV time / frequency domain charts, Lorenz plot, RR histogram and the HRV conclusion'),
    ('hrv_time', 'HRV Time Domain Report', 'HRV time domain table'),
    ('hrv_freq', 'HRV Frequency Domain Report', 'Max / Min LF/HF spectra and the HRV frequency domain table'),
    ('numerical', 'Numerical Summary Table', 'Arrhythmia summary and the event timeline'),
    ('hrv_qt', 'HRV and QT / QTc Analysis',
     'HRV table, ECG interval statistics, QRS axis and R-on-T PVC'),
    ('qt_report', 'QT Report',
     'QT / QTc / QTd / QTcd histograms and the hourly table (when QT dispersion was measured)'),
    ('hr_trend', 'Heart Rate Trend', 'Full-recording heart-rate trend and rhythm event lanes'),
    ('hrt', 'Heart Rate Turbulence Report', 'PVC-triggered heart-rate turbulence: RR tachogram, TO and TS'),
    ('strips', 'Selected Events', 'Strips added in Full Disclosure and the auto strips (not Max ST: ST Analysis)'),
    ('full_disclosure', 'Full Disclosure', 'Every minute of the recording, 30 minutes per page'),
)
# In the recording folder: {"off": [keys]} -- the sections NOT ticked, so a
# section added later is printed until it is unticked. No file: everything.
REPORT_SECTIONS_FILE = 'report_sections.json'
NO_REPORT_SECTIONS_MSG = "No report pages are selected. Tick them in EDIT PREVIEW."


def load_report_sections(session_dir: str) -> set:
    """Keys (REPORT_SECTIONS) of the sections this recording's report
    prints: all but those unticked in EDIT PREVIEW. Every section when the
    file is missing or can't be read."""
    every = {k for k, _, _ in REPORT_SECTIONS}
    try:
        with open(os.path.join(session_dir, REPORT_SECTIONS_FILE), 'r', encoding='utf-8') as f:
            off = json.load(f).get('off')
    except (OSError, ValueError, TypeError, AttributeError):
        return every
    if not isinstance(off, list):
        return every
    selected = every - {str(k) for k in off}
    # An all-off file can be left behind by the Edit Preview "all" checkbox
    # (or by an older/stale page-selection file).  A report with zero pages
    # cannot be previewed or generated, so recover to the normal default:
    # every report page selected.  This also keeps the Edit Preview state and
    # the generator from disagreeing after a recording is reopened.
    return selected or every


def save_report_sections(session_dir: str, keys) -> None:
    """Keep EDIT PREVIEW's ticks (`keys`, the sections to print) with the
    recording. Raises OSError when the folder can't be written."""
    keys = set(keys)
    off = [k for k, _, _ in REPORT_SECTIONS if k not in keys]
    path = os.path.join(session_dir, REPORT_SECTIONS_FILE)
    with open(path + '.tmp', 'w', encoding='utf-8') as f:
        json.dump({'off': off}, f)
    os.replace(path + '.tmp', path)


# The doctor's conclusion, printed in the Conclusion box of the
# COMPREHENSIVE ECG SUMMARY page (the user, 2026-12-16: "niche conclusion
# aaye jo doctor likh sake ... auto maticaaly vo khaali hoga, lekin doctor
# edit preview me jaakar vaha conclusion type kr skta hai"). Typed in EDIT
# PREVIEW; in the recording folder: {"text": "..."}. No file: the box is
# left blank.
REPORT_CONCLUSION_FILE = 'report_conclusion.json'


def load_report_conclusion(session_dir: str) -> str:
    """The doctor's conclusion of this recording's report: '' when none was
    saved or the file can't be read."""
    try:
        with open(os.path.join(session_dir, REPORT_CONCLUSION_FILE), 'r', encoding='utf-8') as f:
            text = json.load(f).get('text', '')
    except (OSError, ValueError, TypeError, AttributeError):
        return ''
    return text if isinstance(text, str) else ''


def save_report_conclusion(session_dir: str, text: str) -> None:
    """Keep the doctor's conclusion (EDIT PREVIEW) with the recording.
    Raises OSError when the folder can't be written."""
    path = os.path.join(session_dir, REPORT_CONCLUSION_FILE)
    with open(path + '.tmp', 'w', encoding='utf-8') as f:
        json.dump({'text': str(text or '')}, f, ensure_ascii=False)
    os.replace(path + '.tmp', path)


def _report_sections_story(doc, story: list, starts: list, keep: set) -> list:
    """The story of the ticked sections only. `starts`: (key, index in
    `story`) where each section begins, in story order, the first at 0; a
    section runs to the next one's start. Leading page breaks are dropped
    (the first kept section's own page break -- the Summary Page's after
    the COMPREHENSIVE ECG SUMMARY page, any other's after the Summary Page
    -- would leave page 1 blank). The first flowable each kept section draws gets a PDF
    bookmark with the section's REPORT_SECTIONS name, on its page
    (doc.afterFlowable) -- EDIT PREVIEW reads them back for the pages of each
    section and the section of a page."""
    from reportlab.platypus import PageBreak
    names = {k: n for k, n, _ in REPORT_SECTIONS}
    ends = [i for _, i in starts[1:]] + [len(story)]
    out, firsts = [], {}
    for (key, start), end in zip(starts, ends):
        if key not in keep:
            continue
        part = story[start:end]
        first = next((f for f in part if not isinstance(f, PageBreak)), None)
        if first is not None:
            firsts[id(first)] = key
        out.extend(part)
    while out and isinstance(out[0], PageBreak):
        out.pop(0)

    def _bookmark(flowable):
        key = firsts.pop(id(flowable), None)
        if key is not None:
            doc.canv.bookmarkPage(key)
            doc.canv.addOutlineEntry(names[key], key, level=0)
    doc.afterFlowable = _bookmark
    return out


_NSR_CONFIRM_READERS: Dict[str, object] = {}


def _first_confirmed_nsr_beat(session_dir: str, t_from: float, t_to: float):
    """Report wrapper around first_confirmed_nsr_beat() for a session folder.
    Returns False when the recording can't be read."""
    try:
        from .file_format import ECGHFileReader
        reader = _NSR_CONFIRM_READERS.get(session_dir)
        if reader is None:
            path = os.path.join(session_dir, 'recording.ecgh')
            if not os.path.exists(path):
                return False
            reader = ECGHFileReader(path)
            _NSR_CONFIRM_READERS[session_dir] = reader
    except Exception as e:
        print(f"[HolterReport] NSR confirmation skipped: {e}")
        return False
    return first_confirmed_nsr_beat(reader, t_from, t_to)


def first_confirmed_nsr_beat(reader, t_from: float, t_to: float):
    """Time (s) of the first beat in [t_from, t_to) that opens a run of 3
    consecutive confirmed normal sinus beats, or None if there is none.

    Shared by the report's Event Timeline and Full Disclosure's rhythm
    label. A beat is confirmed sinus when, measured on Lead II with the same
    measure_beat(strict_pr=True) the auto-segment detector uses: a P wave
    precedes it with PR 120-200 ms, its QRS is narrow (< 120 ms), and the RR
    from the previous beat is 600-1000 ms (60-100 bpm; 10 ms of slack above
    1000 so an exact 60 bpm rhythm measuring 1000-1002 ms doesn't flicker
    between confirmed and not); the 3 beats' PRs agree within 50 ms. Returns False when the recording can't be read, so
    the caller can keep its previous behaviour.
    """
    try:
        from ecg.pan_tompkins import pan_tompkins
        from ecg.arrhythmia_detector import measure_beat
        names = list(getattr(reader, 'lead_names', []) or [])
        if 'II' not in names:
            return False
        fs = float(getattr(reader, 'fs', 500) or 500)
        total = float(getattr(reader, 'duration_sec', 0.0) or 0.0)
        t_to = min(t_to, t_from + 120.0, total)
        read_start = max(0.0, t_from - 1.5)
        read_end = min(total, t_to + 1.0)
        if read_end - read_start < 2.0:
            return None
        data = reader.read_range(read_start, read_end)
        lead_ii = np.asarray(data[names.index('II')], dtype=float)
        peaks = [int(p) for p in pan_tompkins(lead_ii, fs=fs)]
        half = int(fs)
        run = []  # (time, pr) of the current run of confirmed beats
        for k in range(1, len(peaks)):
            p = peaks[k]
            t = read_start + p / fs
            if t < t_from:
                continue
            if t >= t_to:
                break
            rr_ms = (p - peaks[k - 1]) * 1000.0 / fs
            lo, hi = max(0, p - half), min(lead_ii.size, p + half)
            beat = measure_beat(lead_ii[lo:hi], p - lo, fs, strict_pr=True, prev_rr_ms=rr_ms)
            pr = beat.get('pr_ms') if beat else None
            qrs = float(beat.get('qrs_ms') or 0.0) if beat else 0.0
            confirmed = (
                beat is not None and pr is not None and 120.0 <= float(pr) <= 200.0
                and 0.0 < qrs < 120.0 and 600.0 <= rr_ms <= 1010.0
            )
            if not confirmed:
                run = []
                continue
            run.append((t, float(pr)))
            if len(run) >= 3:
                prs = [v for _, v in run[-3:]]
                if max(prs) - min(prs) <= 50.0:
                    return run[-3][0]
                run = run[-2:]
        return None
    except Exception as e:
        print(f"[HolterReport] NSR confirmation skipped: {e}")
        return False


_FD_BEATS_CACHE = 'full_disclosure_beats_cache.json'


def _fd_beats_key(session_dir: str) -> Optional[str]:
    """The key full_disclosure_beats_cache.json is saved under: the file
    (size / time), the strip's beat-finding code (panels/holter_widgets.py,
    ectopic_beats_detector.py -- the pacing spikes taken out first -- and
    every ecg file they import) and the clinical configuration; None when
    the file or the code cannot be read (no disk cache then)."""
    ecgh = os.path.join(session_dir, 'recording.ecgh')
    try:
        from .cache_fingerprint import clinical_config_fingerprint, code_fingerprint
        st = os.stat(ecgh)
        here = os.path.dirname(os.path.abspath(__file__))
        code = code_fingerprint([os.path.join(here, 'panels', 'holter_widgets.py'),
                                 os.path.join(here, 'ectopic_beats_detector.py')])
        if code:
            return (f"fd_beats|{os.path.abspath(ecgh)}|{st.st_size}|{st.st_mtime_ns}|{code}"
                    f"|cfg={clinical_config_fingerprint()}")
    except Exception:
        pass
    return None


def _full_disclosure_beat_times(session_dir: str, compute: bool = True) -> Optional[List[float]]:
    """R-peak times (s) of the whole recording exactly as the Full Disclosure
    strip finds them for its RR / HR numbers (panels.holter_widgets.
    StableBeatTimes: fixed 10 s chunks, so the same beats whatever the
    scroll; on the signal without pacing spikes, ectopic_beats_detector.
    without_pacing_spikes -- a spike counted as a beat read 227 bpm in an
    AV-sequential paced rhythm, 2026-11-27 14:25:38). The report's Heart
    Rate came from these until 2026-12-09 (now the PVC / PAC detector's
    beats, hr_beat_pairs: on a lead with big artifact waves these read 273
    bpm where the rhythm was ~70); page 1 still uses them when the
    detector's beats cannot be read.

    Saved next to the recording (full_disclosure_beats_cache.json), keyed by
    the file (size / time), the strip's beat-finding code (panels/
    holter_widgets.py, ectopic_beats_detector.py for the pacing spikes, and
    every ecg file they import -- the second brings in the same files as the
    auto segments' key, so these are found again exactly when the analysis
    is, or when the strip's own code changes) and the clinical
    configuration: a 24 h recording takes about 2 min (12 ms per 10 s
    chunk), and a reopened report must not pay that again. None when the
    recording cannot be read -- or, with compute=False, when there is no
    saved result for the current file and code (recording_analysis asks so
    to know whether a recording still needs analysing)."""
    ecgh = os.path.join(session_dir, 'recording.ecgh')
    if not os.path.exists(ecgh):
        return None
    key = _fd_beats_key(session_dir)
    cache_path = os.path.join(session_dir, _FD_BEATS_CACHE)
    if key:
        try:
            with open(cache_path, 'r', encoding='utf-8') as f:
                saved = json.load(f)
            if saved.get('key') == key and isinstance(saved.get('beats'), list):
                return [float(t) for t in saved['beats']]
        except (OSError, ValueError, TypeError):
            pass
    if not compute:
        return None
    try:
        from .file_format import ECGHFileReader
        from .panels.holter_widgets import StableBeatTimes
        from .ectopic_beats_detector import without_pacing_spikes
        reader = ECGHFileReader(ecgh)
        try:
            beats = [float(t) for t in StableBeatTimes(without_pacing_spikes(reader)).peaks_between(
                0.0, float(reader.duration_sec))]
        finally:
            try:
                reader.close()
            except Exception:
                pass
    except Exception as e:
        print(f"[HolterReport] Full Disclosure beat times unavailable: {e}")
        return None
    if key:
        # a temp name of its own: a preview and a report build may both save
        tmp = f"{cache_path}.{os.getpid()}.{_threading.get_ident()}.tmp"
        try:
            with open(tmp, 'w', encoding='utf-8') as f:
                json.dump({'key': key, 'beats': [round(t, 4) for t in beats]}, f)
            os.replace(tmp, cache_path)
        except (OSError, TypeError, ValueError) as e:
            print(f"[HolterReport] Could not save Full Disclosure beat times: {e}")
            try:
                os.remove(tmp)
            except OSError:
                pass
    return beats


def hr_beat_pairs(beats, skip_spans):
    """(start s, end s, RR s) of every pair of consecutive beats of `beats`
    (dicts with 'timestamp' and 'label': the PVC / PAC detector's, with the
    doctor's labels -- beat_label_edits; any order) the Heart Rate is read
    from, leaving out
      - a pair with an unreadable 'Q' beat (its QRS could not be read: maybe
        no beat at all), and
      - a pair touching a span in `skip_spans` (start s, end s): Unidentified
        (noise, no QRS to read), VFib and Asystole -- no beat-to-beat rate.
    The detector's own labels, not the report's relabelled list (which calls
    every beat under an Artifact label 'Q': an SVT's beats there are still
    beats)."""
    seq = sorted((float(b.get('timestamp', 0.0) or 0.0), str(b.get('label', 'N')))
                 for b in beats or [])
    pairs = []
    for (t0, l0), (t1, l1) in zip(seq, seq[1:]):
        if l0 == 'Q' or l1 == 'Q' or t1 <= t0 or any(s <= t1 and t0 <= e for s, e in skip_spans):
            continue
        pairs.append((t0, t1, t1 - t0))
    return pairs


def saved_hr_pairs(session_dir: str):
    """hr_beat_pairs of the recording in `session_dir` from its saved PVC /
    PAC beats (the doctor's labels), Unidentified / VFib (the auto segments
    with the doctor's changes) and Asystole left out, as recording_stats
    reads them; None when the beats are not saved."""
    path = os.path.join(session_dir or '', 'recording.ecgh')
    if not session_dir or not os.path.exists(path):
        return None
    from .beat_label_edits import edited_cached_beats
    beats = edited_cached_beats(path)
    if beats is None:
        return None
    try:
        from .auto_segment_arrthymia_detection import get_cached_detection
        from .auto_segment_edits import apply_edits_to_segments
        segments = apply_edits_to_segments(get_cached_detection(path), session_dir) or []
    except Exception as e:
        print(f"[HolterReport] auto segments unavailable for the HR: {e}")
        segments = []
    skip = _stat_spans(segments, STATS_NO_QRS_LABELS) + _stat_spans(_load_asystole_events(session_dir))
    return hr_beat_pairs(beats, skip)


def _hr_min_avg_max(pairs):
    """Heart rate of the pairs from hr_beat_pairs (time order):
    {'avg', 'min', 'min_t', 'max', 'max_t'}.
      Min / Max -- the slowest / fastest mean RR of HR_AVG_BEATS beats in a
        row (HR_AVG_BEATS - 1 pairs sharing their beats; 60 / that mean),
        one value each, at the first stretch that has it (mean RRs equal to
        10 ms count as equal; the time is the stretch's first beat). When no
        stretch has that many beats in a row, the longest one there is.
      Avg -- the pairs counted / the time they span.
    None without a pair."""
    if not pairs:
        return None
    total = sum(rr for _t0, _t1, rr in pairs)
    slow = fast = None
    for cs, mean_rr, t_first in _hr_windows(pairs):
        if slow is None or cs > slow[0]:
            slow = (cs, mean_rr, t_first)
        if fast is None or cs < fast[0]:
            fast = (cs, mean_rr, t_first)
    return {'avg': 60.0 * len(pairs) / total,
            'min': 60.0 / slow[1], 'min_t': slow[2],
            'max': 60.0 / fast[1], 'max_t': fast[2]}


def _hr_runs(pairs):
    """`pairs` (hr_beat_pairs, time order) cut into stretches of pairs
    sharing their beats (one pair's end is the next one's start)."""
    runs, run = [], []
    for p in pairs or []:
        if run and abs(p[0] - run[-1][1]) > 1e-6:
            runs.append(run)
            run = []
        run.append(p)
    if run:
        runs.append(run)
    return runs


def _hr_window_width(pairs) -> int:
    """Pairs per stretch _hr_windows reads `pairs` in: HR_AVG_BEATS - 1
    (HR_AVG_BEATS beats), the longest stretch of pairs sharing their beats
    when none is that long; 0 without a pair. hr_focus reads Sinus Max / Min
    with the width of all the pairs (2026-12-29), so each sinus stretch is
    one of Max / Min's."""
    runs = _hr_runs(pairs)
    return max(1, min(HR_AVG_BEATS - 1, max(len(r) for r in runs))) if runs else 0


def _hr_windows(pairs, width=None):
    """Every stretch _hr_min_avg_max reads Min / Max from, in time order:
    (its mean RR in centiseconds, rounded -- RRs equal to 10 ms count as
    equal --, its mean RR s, its first beat's time s). A stretch is
    HR_AVG_BEATS beats in a row (HR_AVG_BEATS - 1 pairs of hr_beat_pairs
    sharing their beats), the longest one there when none has that many
    (_hr_window_width); `width` pairs instead when given (hr_focus, Sinus
    Max / Min: the width of all the pairs, 2026-12-29).
    Shared by _hr_min_avg_max (page 1) and hourly_hr (the HEART RATE TREND
    page's hourly rows), so the two read the same stretches (2026-12-29,
    E98: moved out of _hr_min_avg_max, its results unchanged)."""
    if not pairs:
        return
    if width is None:
        width = _hr_window_width(pairs)
    for run in _hr_runs(pairs):
        for k in range(len(run) - width + 1):
            mean_rr = sum(rr for _t0, _t1, rr in run[k:k + width]) / width
            yield int(round(mean_rr * 100.0)), mean_rr, run[k][0]


def hourly_hr(pairs) -> Dict[int, Dict[str, Optional[float]]]:
    """Page 1's Heart Rate (_hr_min_avg_max) hour by hour: {k: {'avg',
    'min', 'min_t', 'max', 'max_t'}} for every hour k (k h from the
    recording start, as the hourly statistics sheet's rows) with a pair of
    `pairs` (hr_beat_pairs, time order) starting in it.
      Min / Max -- the slowest / fastest stretch of _hr_windows whose first
        beat is in the hour (the first one with that value), so the slowest
        of all the hours is page 1's Min, the fastest page 1's Max; None
        when no stretch starts in the hour.
      Avg -- the pairs starting in the hour / their time.
    The HEART RATE TREND page's hourly table (hr_trend.calculate_hr_trend;
    2026-12-29, E98)."""
    acc: Dict[int, Dict[str, Any]] = {}

    def row(hour):
        return acc.setdefault(hour, {'slow': None, 'fast': None, 'n': 0, 'rr': 0.0})

    for t0, _t1, rr in pairs or []:
        r = row(int(t0 // 3600))
        r['n'] += 1
        r['rr'] += rr
    for cs, mean_rr, t_first in _hr_windows(pairs or []):
        r = row(int(t_first // 3600))
        if r['slow'] is None or cs > r['slow'][0]:
            r['slow'] = (cs, mean_rr, t_first)
        if r['fast'] is None or cs < r['fast'][0]:
            r['fast'] = (cs, mean_rr, t_first)
    out: Dict[int, Dict[str, Optional[float]]] = {}
    for hour, r in acc.items():
        slow, fast = r['slow'], r['fast']
        out[hour] = {'avg': (60.0 * r['n'] / r['rr']) if r['rr'] > 0 else None,
                     'min': 60.0 / slow[1] if slow else None, 'min_t': slow[2] if slow else None,
                     'max': 60.0 / fast[1] if fast else None, 'max_t': fast[2] if fast else None}
    return out


# ---------------------------------------------------------------------------
# The recording's summary numbers as the report prints them -- one source for
# the report (below), OVERVIEW and REPLAY (holter_ui._set_report_stats), so
# the three show the same values. From the saved analyses
# (recording_analysis), never the live 5 s chunks of metrics.jsonl (which
# read e.g. VE 0, SVE 0, Max HR 200 and AF Duration 0.0 m where the report
# had real values):
#   - total beats, VE / SVE, paced beats: the PVC / PAC detector
#     (ectopic_beats_detector) -- the report's page-1 denominator;
#   - Avg / Max / Min HR: the detector's beat pairs (hr_beat_pairs: pairs
#     with an unreadable 'Q' beat or touching Unidentified, Ventricular
#     Fibrillation or Asystole left out); Max / Min the mean of HR_AVG_BEATS
#     beats in a row (_hr_min_avg_max) -- report page 1 (hr_focus too);
#   - Sinus Max / Min HR: hr_focus (the same mean of HR_AVG_BEATS beats as
#     Max / Min, of stretches of the detector's sinus N-N intervals only);
#   - Longest RR and the pauses (>= PAUSE_SEC): the detector's beats,
#     Unidentified / VFib stretches left out;
#   - Tachy / Brady time: the same beat pairs, runs of RATE_RUN_BEATS beats
#     (rate_time);
#   - X (artifact beats): the Lorenz plots' X class (lorenz_beats);
#   - AF / Flutter: every AF / Flutter episode (af_episodes: the auto
#     segments, read without the "Auto Arrhythmia Detection" button, deleted
#     ones left out, and the ones marked by hand -- AF ANALYSIS's list), their
#     numbers by af_summary, their HR from the same beat pairs inside them;
#   - paced rate: the pacing interval (paced_stats).
# ---------------------------------------------------------------------------
STATS_NO_QRS_LABELS = ('Unidentified', 'Ventricular Fibrillation')
# A paced-to-paced RR counts as the pacing interval only under this x the
# median of the last PACING_RECENT such RRs: a missed capture between two
# paced beats makes it about twice the interval -- a pacing pause, not a rate
# (44 bpm at 2026-11-27 14:25:58, the pacing at 75). A local median follows a
# rate-responsive pacemaker.
PACING_PAUSE_FRACTION = 1.5
PACING_RECENT = 8
# Tachy / Brady time: the beat pairs of the report's HR (hr_beat_pairs)
# faster than TACHY_BPM / slower than BRADY_BPM, only in runs of at least
# RATE_RUN_BEATS beats in a row -- a lone fast PVC coupling or one long RR is
# no tachycardia / bradycardia (was: every live 5 s chunk whose mean HR was
# over / under, counted as 4 s).
TACHY_BPM = 100.0
BRADY_BPM = 60.0
RATE_RUN_BEATS = 5
# Max / Min HR (report page 1, OVERVIEW / REPLAY, EDIT STRIPS) and, since
# 2026-12-29, Sinus Max / Min HR (hr_focus, sinus stretches only): the mean RR
# of this many beats in a row (_hr_min_avg_max), as the Tachy / Brady runs --
# one RR alone is no heart rate: a PVC's short coupling, one beat put a
# little off or one extra / missed beat made it. 2026-12-09 (the user, E58):
# with the Full Disclosure strip's beats, one RR each, the human recording
# 2026-10-29_16-36-56 read Max 273 bpm at 16:39:52 -- Lead I's big artifact
# waves read as beats every 0.22 s (the beat finder's shortest gap), the
# rhythm ~70 there -- and Min 40 at 16:49:53 (two beats missed).
HR_AVG_BEATS = RATE_RUN_BEATS
# A pause: an RR of at least this between two of the detector's beats (the
# Longest RR's beats). Was: the live 5 s chunks' RRs -- a beat the live pass
# missed made one, a pause across two chunks was not seen.
PAUSE_SEC = 2.0
# Longest V / SV run (report page 1), the clinical Holter's VT / SVT run: at
# least this many V (or S) beats in a row, faster than this rate. A slower
# run (an idioventricular rhythm for V) is not one.
LONGEST_RUN_MIN_BEATS = 3
LONGEST_RUN_MIN_BPM = 100.0
# A V (S) stretch slowing to under LONGEST_RUN_MIN_BPM ends its fast run
# where this many RRs in a row are that slow (fast_run_parts); one slow RR
# alone -- a beat the detector missed in the run, mostly -- does not.
LONGEST_RUN_SLOW_RRS = 2


def _beat_code(beat: Dict[str, Any]) -> str:
    """A beat's class: the pattern code (short_code) when it has one, else
    the detector's label."""
    return str(beat.get('short_code') or beat.get('label') or '')


def _stat_spans(segments, labels: Optional[Sequence[str]] = None) -> List[Tuple[float, float]]:
    """(start s, end s) of the segments, only those labelled `labels` when given."""
    out = []
    for s in segments or []:
        if labels is not None and str(s.get('label', '')) not in labels:
            continue
        try:
            out.append((float(s.get('start_sec', 0.0) or 0.0), float(s.get('end_sec', 0.0) or 0.0)))
        except (TypeError, ValueError):
            continue
    return out


def paced_stats(beats: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Paced beats of `beats` (the detector's, time order; 'P' with 'pace'
    'A' / 'V' / 'AV'): {'total', 'by_kind': {'A', 'V', 'AV'}, 'rates_bpm'
    (60 / each pacing interval, see PACING_PAUSE_FRACTION), 'max', 'min',
    'avg' (bpm, None without a pacing interval)}. A pause before a paced
    beat from a sinus beat is no pacing rate either (39 bpm at
    2026-11-27 14:45:19)."""
    total = 0
    by_kind = {'A': 0, 'V': 0, 'AV': 0}
    rates: List[float] = []
    recent: List[float] = []
    prev = None
    for b in beats or []:
        ts = float(b.get('timestamp', 0.0) or 0.0)
        if _beat_code(b) == 'P':
            total += 1
            if b.get('pace') in by_kind:
                by_kind[b['pace']] += 1
            if prev is not None and _beat_code(prev) == 'P':
                rr = ts - float(prev.get('timestamp', 0.0) or 0.0)
                if rr > 0 and (not recent or rr < PACING_PAUSE_FRACTION * float(np.median(recent))):
                    rates.append(60.0 / rr)
                    recent = (recent + [rr])[-PACING_RECENT:]
        prev = b
    return {'total': total, 'by_kind': by_kind, 'rates_bpm': rates,
            'max': max(rates) if rates else None, 'min': min(rates) if rates else None,
            'avg': (sum(rates) / len(rates)) if rates else None}


def rr_cs(rr_sec: float) -> int:
    """An R-R (s) in the 10 ms steps it is shown in ("2.00 s"): two R-Rs
    with the same value here are equal (longest_first)."""
    return int(round(float(rr_sec) * 100.0))


def longest_first(rrs: Sequence[Tuple[float, float]]) -> Optional[Tuple[float, float]]:
    """(s of its first beat, R-R s) of the longest of `rrs` ((s, R-R s), in
    time order) to the 10 ms shown (rr_cs); of equal ones the first -- a
    pause (>= PAUSE_SEC) before a shorter R-R shown the same (1.996 or
    1.998 s show "2.00 s" too). One rule for Longest RR (longest_rr) and the
    longest pause (longest_pause), so the two name the same R-R whenever
    there is a pause (2026-12-29, E99 (11): on 2026-11-13_12-24-38 they
    named 12:25:20 and 12:26:46 -- the pause row took the exact maximum of
    20 equal 2.000 s pauses, which 1e-14 s of float rounding decided).
    None when `rrs` is empty."""
    best, best_key = None, None
    for t0, rr in rrs:
        key = (rr_cs(rr), float(rr) >= PAUSE_SEC)
        if best_key is None or key > best_key:
            best, best_key = (float(t0), float(rr)), key
    return best


def longest_rr(beat_times: Sequence[float], no_qrs: Sequence[Tuple[float, float]]) -> Tuple[float, float]:
    """(ms, s of its first beat) of the longest RR between consecutive beats,
    RRs touching a span of `no_qrs` (Unidentified / VFib: no QRS to read)
    left out; of RRs equal to the 10 ms shown the first one, a pause before
    a shorter one (longest_first: the longest pause is this R-R whenever
    there is a pause). (0, 0) when there is none."""
    ts = sorted(float(t) for t in beat_times)
    best = longest_first([(t0, t1 - t0) for t0, t1 in zip(ts, ts[1:])
                          if t1 > t0 and not any(s < t1 and t0 < e for s, e in no_qrs)])
    if best is None or rr_cs(best[1]) <= 0:
        return 0.0, 0.0
    return best[1] * 1000.0, best[0]


def longest_pause(pauses: Sequence[Tuple[float, float]]) -> Optional[Tuple[float, float]]:
    """(s of its first beat, R-R s) of the longest of `pauses` (pause_list)
    by longest_first's rule -- the Longest RR's R-R (longest_rr) -- None
    without pauses. OVERVIEW's pause row reads it."""
    return longest_first(pauses)


def pauses_longest_first(pauses: Sequence[Tuple[float, float]]) -> List[Tuple[float, float]]:
    """`pauses` (pause_list) longest first, to the 10 ms shown (rr_cs),
    equal ones in time order: the first is longest_pause. OVERVIEW's pause
    row steps through them in this order, one per click (2026-12-29,
    E99 (11): was time order)."""
    return sorted(pauses, key=lambda p: (-rr_cs(p[1]), float(p[0])))


def limit_row_names() -> Tuple[str, str, str]:
    """OVERVIEW / REPLAY table names of the rows counted with a limit,
    the limit read from here (TACHY_BPM, BRADY_BPM, PAUSE_SEC) so a changed
    limit changes the name too: "Tachycardia time (>100 bpm)", "Bradycardia
    time (<60 bpm)", "Pauses \u2265 2.0 s" (2026-12-29, E99 (10); were
    "During of Tachy." / "During of Brady." / "RRI (\u22652.0s)" on OVERVIEW,
    "During Tachy (>100)" / "During Brady (<60)" / "RRI (>=2.0s)" on REPLAY)."""
    return (f"Tachycardia time (>{TACHY_BPM:.0f} bpm)", f"Bradycardia time (<{BRADY_BPM:.0f} bpm)",
            f"Pauses \u2265 {PAUSE_SEC:.1f} s")


def pause_list(beat_times: Sequence[float], no_qrs: Sequence[Tuple[float, float]]) -> List[Tuple[float, float]]:
    """(s of its first beat, RR s) of every RR >= PAUSE_SEC between
    consecutive beats, RRs touching a span of `no_qrs` (Unidentified / VFib:
    no QRS to read) left out -- an Asystole is a pause and counts."""
    out = []
    ts = sorted(float(t) for t in beat_times)
    for t0, t1 in zip(ts, ts[1:]):
        if t1 - t0 >= PAUSE_SEC and not any(s < t1 and t0 < e for s, e in no_qrs):
            out.append((t0, t1 - t0))
    return out


def junctional_premature_out_of_sve(beats: Sequence[Dict[str, Any]], classes: Sequence[str]) -> None:
    """Give the junctional premature beats (lorenz_beats.
    is_junctional_premature) of class 'S', 'X', 'U' or 'Other' (`classes`, of
    `beats`, same order) the label 'J' in place, the MIT-BIH code of a
    junctional premature beat, after the report's relabelling ('S', or 'Q'
    for one under Artifact / Unidentified / VFib). label_beat_sequences then
    gives it no PAC pattern, so it is in no SVE count or pattern, Longest /
    Fastest SV run, hourly SVE column, SVE strip or SVE rate, and it is a
    beat (Total beats, the hourly Beats column). One of class 'N' / 'AF'
    keeps its 'N': it was no SVE and is in Total already; one in a VT run
    keeps its 'V', so the run and Total VE stay whole. Page 1 counts all of
    them in its "Junctional premature" row. Full Disclosure shows them the
    same way: JP, no PAC (2026-12-28, the user: "junctional premature PAC me
    na gine ... uske liye alag se 1st page par entry h naa toh ussi me aaye
    ye bss"). Run it before bridged_unreadable_beats and
    label_beat_sequences."""
    from .lorenz_beats import is_junctional_premature
    for b, c in zip(beats or [], classes or []):
        if c in ('S', 'X', 'U', 'Other') and is_junctional_premature(b):
            b['label'] = 'J'


def bridged_unreadable_beats(beats: Sequence[Dict[str, Any]], segments: Sequence[Dict[str, Any]]) -> set:
    """ids of the unreadable beats ('Q' after the report's relabelling) that
    do not end a V / S run: a stretch of them with a V beat on both sides
    inside one Ventricular Tachycardia segment (an S beat on both sides
    inside one SVT segment) -- the rhythm went on under the noise, so the
    run is one episode, as a clinical Holter reports it. Seen: one SVT
    16:09:08-16:09:55 counted as two PAC runs, 122 + 41 beats, around 5
    unreadable beats at 16:09:43 (2026-11-04_16-05-39). The beats stay
    unreadable (in no count); a stretch between two segments, or not inside
    a VT / SVT segment, still ends the run. `beats` in time order."""
    from .lorenz_beats import _spans, _VT_LABELS, _SVT_LABELS
    spans = {'V': _spans(segments, _VT_LABELS), 'S': _spans(segments, _SVT_LABELS)}
    out = set()
    i, n = 0, len(beats)
    while i < n:
        if beats[i].get('label') != 'Q':
            i += 1
            continue
        j = i
        while j < n and beats[j].get('label') == 'Q':
            j += 1
        # beats[i:j] unreadable, between beats[i - 1] and beats[j]
        if 0 < i and j < n:
            code = beats[i - 1].get('label')
            if code in ('V', 'S') and beats[j].get('label') == code:
                t0 = float(beats[i - 1].get('timestamp', 0.0) or 0.0)
                t1 = float(beats[j].get('timestamp', 0.0) or 0.0)
                if any(a <= t0 and t1 <= b for a, b in spans[code]):
                    out.update(id(b) for b in beats[i:j])
        i = j
    return out


def fast_run_parts(run: Sequence[Dict[str, Any]], grid_pos: Dict[int, int]) -> List[Tuple[int, float, float]]:
    """(beats, s of the first, mean RR s) of each fast part of one stretch
    of V (or S) beats in a row (`run`, in time order; `grid_pos`: id of a
    beat -> its index among all the report's beats). The stretch is cut
    where LONGEST_RUN_SLOW_RRS or more RRs in a row are slower than
    LONGEST_RUN_MIN_BPM: a clinical VT / SVT run ends where the rhythm
    slows. Seen: the VT segment 17:59:43-18:00:10 of 2026-10-31_17-55-39,
    ~12 beats at 125 bpm then ~17 at 80 bpm, 45 beats at 99 bpm as one --
    no Longest V run at all. One slow RR alone does not cut (cutting there
    gave 37 -> 16 beats on 2026-10-20 12:55:40, 12 -> 5 on 2026-11-03
    14:51:32, at one long RR). RRs are between two beats next to each other
    among all beats only (none across a bridged unreadable stretch, which
    does not cut either). A part without an RR is left out."""
    slow_rr = 60.0 / LONGEST_RUN_MIN_BPM
    pairs = []
    for x, y in zip(run, run[1:]):
        rr = None
        if grid_pos[id(y)] == grid_pos[id(x)] + 1:
            rr = float(y.get('timestamp', 0.0) or 0.0) - float(x.get('timestamp', 0.0) or 0.0)
        pairs.append(rr)
    slow = [rr is not None and rr >= slow_rr for rr in pairs]
    # a slow RR cuts only inside a row of LONGEST_RUN_SLOW_RRS+ slow ones
    cut = [False] * len(slow)
    k = 0
    while k < len(slow):
        if not slow[k]:
            k += 1
            continue
        m = k
        while m < len(slow) and slow[m]:
            m += 1
        if m - k >= LONGEST_RUN_SLOW_RRS:
            for q in range(k, m):
                cut[q] = True
        k = m
    out, part, rrs = [], [run[0]] if run else [], []
    for y, rr, c in zip(run[1:], pairs, cut):
        if c:
            if rrs:
                out.append((len(part), float(part[0].get('timestamp', 0.0) or 0.0), sum(rrs) / len(rrs)))
            part, rrs = [y], []
        else:
            part.append(y)
            if rr is not None:
                rrs.append(rr)
    if rrs:
        out.append((len(part), float(part[0].get('timestamp', 0.0) or 0.0), sum(rrs) / len(rrs)))
    return out


def rate_episodes(pairs: Sequence[Tuple[float, float, float]]) -> List[Dict[str, Any]]:
    """The tachycardia / bradycardia episodes of the HR beat pairs (t0, t1,
    RR s; hr_beat_pairs, skipped beats and stretches already out), in time
    order: every run of at least RATE_RUN_BEATS beats in a row (pairs
    sharing a beat) all faster than TACHY_BPM ('tachy'), or all slower than
    BRADY_BPM ('brady') -- {'kind', 'start' (s, its first beat), 'end' (s,
    its last beat), 'beats', 'avg' (bpm: its pairs / their time), 'rrs'
    [(t0, RR s)]}. rate_time (page 1's Tachy / Brady time) adds them up;
    the HEART RATE TREND page lists them (hr_trend.calculate_hr_trend;
    2026-12-29, E98: moved out of rate_time, its results unchanged)."""
    out: List[Dict[str, Any]] = []
    run_kind, run, last_t1 = None, [], None
    for t0, t1, rr in list(pairs) + [(None, None, None)]:
        hr = 60.0 / rr if rr else None
        kind = ('tachy' if hr is not None and hr > TACHY_BPM else
                'brady' if hr is not None and hr < BRADY_BPM else None)
        if kind is not None and kind == run_kind and last_t1 is not None and abs(t0 - last_t1) < 1e-6:
            run.append((t0, t1, rr))
        else:
            if run_kind is not None and len(run) + 1 >= RATE_RUN_BEATS:
                total = sum(p[2] for p in run)
                out.append({'kind': run_kind, 'start': run[0][0], 'end': run[-1][1],
                            'beats': len(run) + 1, 'avg': 60.0 * len(run) / total,
                            'rrs': [(p[0], p[2]) for p in run]})
            run_kind, run = kind, ([(t0, t1, rr)] if kind is not None else [])
        last_t1 = t1
    return out


def rate_time(pairs: Sequence[Tuple[float, float, float]]) -> Tuple[float, float]:
    """(tachy s, brady s) from the HR beat pairs (t0, t1, RR s;
    hr_beat_pairs, skipped beats and stretches already out): the RRs of
    runs of at least RATE_RUN_BEATS beats in a row (pairs sharing a beat)
    all faster than TACHY_BPM, or all slower than BRADY_BPM -- the
    rate_episodes added up."""
    totals = {'tachy': 0.0, 'brady': 0.0}
    for episode in rate_episodes(pairs):
        totals[episode['kind']] += sum(rr for _t0, rr in episode['rrs'])
    return totals['tachy'], totals['brady']


def keep_detector_ectopic_under_artifact(beats, classes) -> List[str]:
    """`classes` (lorenz_beats.beat_classes of `beats`, same order) with the
    report's Artifact exception: a beat the PVC / PAC detector itself
    labelled 'V' / 'S' (or the doctor did) that is 'X' only because an auto
    Artifact label (50 / 60 Hz) covers it keeps its V / S. Full Disclosure
    shows its letter; the report counts it (report_count_beats, since
    2026-12-22) and OVERVIEW / REPLAY too (recording_stats; 2026-12-29, the
    user: "overview ko report wala exception de do"); the Lorenz plots draw
    it V / S (lorenz_beats.lorenz_points; 2026-12-30, the user: "Lorenz ko
    bhi report wala exception de do"). Every other X stays
    X -- an N beat, or a beat V / S only by a VT / SVT segment, under
    Artifact -- but a junctional premature one is counted as that
    (lorenz_beats.junctional_premature_class, on these classes)."""
    out = list(classes)
    for i, (b, c) in enumerate(zip(beats, out)):
        label = str(b.get('label', '') or '')
        if c == 'X' and label in ('V', 'S'):
            out[i] = label
    return out


def report_count_beats(raw, segments, live_beats=None) -> Dict[str, Any]:
    """The beats the report reads its VE / SVE counts, patterns, runs and
    pauses from -- page 1, the hourly statistics sheet (hourly_report_counts)
    and the REPORT TABLE tab (report_table_rows), one way for all:
      `raw` -- the PVC / PAC detector's beats with the doctor's labels
        (beat_label_edits: apply_beat_edits / edited_cached_beats), or None
        when they cannot be read; then `live_beats` (the live 5 s chunks'
        all_beats) as they are;
      `segments` -- the auto segments that detection ran with (with the
        doctor's changes).
    {'from_detector', 'beats' (time order; from the detector: pattern_beats
    with the report's labels -- a beat of a VT / SVT segment 'V' / 'S', an
    X / U / VFib one 'Q', a detector V / S under Artifact kept; junctional
    premature beats out of SVE), 'seq' (the beats the V / S patterns are
    read from, label_beat_sequences run on them: all, less an unreadable
    stretch bridged inside one VT / SVT segment -- bridged_unreadable_beats),
    'escape' (summarize_escape_beats, its 'junctional_premature' by
    lorenz_beats.is_junctional_premature)}. (2026-12-29, E20: moved out of the
    report's page 1, its results unchanged.)"""
    from .holter_summary_calc import label_beat_sequences
    from_detector = raw is not None
    if from_detector:
        from .ectopic_beats_detector import pattern_beats
        beats = pattern_beats(raw)
        # the 'edited' mark carried over to the pattern beats (same order),
        # for beat_classes below
        for g, r in zip(beats, raw):
            if r.get('edited'):
                g['edited'] = True
    else:
        beats = list(live_beats or [])
    beats.sort(key=lambda b: float(b.get('timestamp', 0.0) or 0.0))
    try:
        from .escape_detection import summarize_escape_beats
        escape = summarize_escape_beats(raw if from_detector else beats)
    except Exception as e:
        print(f"[HolterReport] escape detection summary unavailable: {e}")
        escape = {}
    if from_detector:
        # Report count policy: the detector's confidently labelled V/S
        # beats are retained even when an auto Artifact layer overlaps
        # them.  Full Disclosure already shows those detector markings,
        # and the VE/SVE hourly table must use the same beat source.  A
        # normal beat under Artifact is still excluded, as are Q beats,
        # Unidentified beats and VFib waves.  This keeps the Artifact
        # quality layer separate from a detector-confirmed ectopic beat.
        # (keep_detector_ectopic_under_artifact -- OVERVIEW / REPLAY count
        # the same, recording_stats.)
        from .lorenz_beats import beat_classes
        classes = keep_detector_ectopic_under_artifact(beats, beat_classes(beats, segments))
        for b, c in zip(beats, classes):
            raw_label = str(b.get('label', '') or '')
            if c in ('V', 'S') and raw_label in ('N', 'S', 'V'):
                b['label'] = c
            elif c in ('X', 'U', 'Other') and b.get('label') != 'P':
                b['label'] = 'Q'
        # junctional premature beats: page 1's "Junctional premature" row
        # only, not SVE; one under Artifact / Unidentified is a beat too, not 'Q'
        junctional_premature_out_of_sve(beats, classes)
        if escape:
            from .lorenz_beats import is_junctional_premature
            escape['junctional_premature'] = sum(1 for b in beats if is_junctional_premature(b))
    # The beats the V / S patterns (runs, couplets ...) are read from: all
    # of them, less an unreadable stretch inside one VT / SVT segment
    # between two beats of its kind (bridged_unreadable_beats) -- the run
    # goes on through it, one episode. Those beats keep 'Q' (no count) and
    # the pattern fields every other 'Q' beat gets.
    seq = beats
    if from_detector:
        bridged = bridged_unreadable_beats(beats, segments)
        if bridged:
            seq = [b for b in beats if id(b) not in bridged]
            for b in beats:
                if id(b) in bridged:
                    b['short_code'] = 'Q'
                    b['rhythm_pattern'] = b.get('rhythm_pattern', 'Normal')
    label_beat_sequences(seq)
    return {'from_detector': from_detector, 'beats': beats, 'seq': seq, 'escape': escape}


def hourly_report_counts(metrics, detector_beats=None, pauses=None) -> Dict[int, Dict[str, Any]]:
    """The hourly statistics sheet's counts (report page 2; the REPORT TABLE
    tab shows the same, report_table_rows): {k: row} for every hour k (k h
    from the recording start) with a live chunk, a beat or a pause; row:
    'beats', 've', 'sve', 've_' / 'sve_' + 'single' / 'couplet' / 'triplet'
    / 'quadruplet' / 'run' / 'bigeminy' / 'trigeminy', 'pauses', and the
    live chunks' 'hr_min' / 'hr_avg' / 'hr_max' lists.
      `metrics` -- the live 5 s chunks (metrics.jsonl): their beats / VE /
        SVE / pauses count only without the detector / page 1's pauses;
      `detector_beats` -- report_count_beats 'seq' (None without the
        detector's beats);
      `pauses` -- page 1's pause_list (None: the live chunks' tally).
    Every hour's row comes from _new_hour_row, with every key the table
    reads. Was: two literal dicts without the VE / SVE pattern keys -- an
    hour with PVC / PAC beats but no live 5 s chunk (no live data at all:
    Dummy_72h, 2026-11-16_14-56-18; or an hour the live pass missed) got a
    row without 've_single', and its first PVC raised KeyError: the PDF
    failed and a .txt report was written instead. (2026-12-29, E20: moved
    out of the report's page 2, its results unchanged.)"""
    _hour_count_keys = ['beats', 've', 'sve'] + [
        _p + _k for _p in ('ve_', 'sve_')
        for _k in ('single', 'couplet', 'triplet', 'quadruplet', 'run', 'bigeminy', 'trigeminy')]

    def _new_hour_row():
        _r = {_k: 0 for _k in _hour_count_keys}
        _r.update({'hr_min': [], 'hr_avg': [], 'hr_max': [], 'pauses': 0})
        return _r

    _hourly_stats = {}
    for _metric in metrics or []:
        try:
            _hour = int(float(_metric.get('t', 0.0) or 0.0) // 3600)
        except (TypeError, ValueError):
            continue
        _row = _hourly_stats.setdefault(_hour, _new_hour_row())
        _row['beats'] += int(_metric.get('beat_count', _metric.get('n_beats', 0)) or 0)
        for _key, _field in (('hr_min', 'hr_min'), ('hr_avg', 'hr_mean'), ('hr_max', 'hr_max')):
            try:
                _value = float(_metric.get(_field, 0.0) or 0.0)
                if _value > 0:
                    _row[_key].append(_value)
            except (TypeError, ValueError):
                pass
        _row['ve'] += int(_metric.get('ve_beats', 0) or 0)
        _row['sve'] += int(_metric.get('sve_beats', 0) or 0)
        _row['pauses'] += int(_metric.get('pauses', 0) or 0)

    # Replace the legacy chunk beat/ectopy totals with the detector's
    # timestamped whole-recording beats when available -- the same beats as
    # the overview VE/SVE rows (the Full Disclosure strip finds its own beats
    # for its RR / HR numbers; the two counts can differ).
    if detector_beats is not None:
        for _row in _hourly_stats.values():
            for _key in _hour_count_keys:
                _row[_key] = 0
        _prev_detector_code = None
        # as page 1: a bridged unreadable stretch (all 'Q', in no count)
        # does not end an episode (bridged_unreadable_beats)
        for _b in detector_beats:
            try:
                _ts = float(_b.get('timestamp', 0.0) or 0.0)
            except (TypeError, ValueError):
                continue
            _hour = int(_ts // 3600)
            _row = _hourly_stats.setdefault(_hour, _new_hour_row())
            if _b.get('label') != 'Q':          # an unreadable complex is no beat (page 1's total)
                _row['beats'] += 1
            _code = str(_b.get('short_code', '') or '')
            if _code == 'V':
                _row['ve'] += 1
            elif _code == 'S':
                _row['sve'] += 1
            if _code in ('V', 'S'):
                _prefix = 've_' if _code == 'V' else 'sve_'
                _pattern = str(_b.get('rhythm_pattern', '') or '').lower()
                _first_episode = _code != _prev_detector_code
                if 'run' in _pattern:
                    if _first_episode: _row[_prefix + 'run'] += 1
                elif 'trigeminy' in _pattern or 'quadrigeminy' in _pattern:
                    _row[_prefix + 'trigeminy'] += 1
                elif 'bigeminy' in _pattern:
                    _row[_prefix + 'bigeminy'] += 1
                elif 'couplet' in _pattern:
                    if _first_episode: _row[_prefix + 'couplet'] += 1
                elif 'triplet' in _pattern:
                    if _first_episode: _row[_prefix + 'triplet'] += 1
                elif 'quadruplet' in _pattern:
                    # once per episode, as page 1; each of its 4 beats went
                    # to Single before (2026-11-04 16:06:13: 4 PACs, SVE
                    # Single 4 here, Quadruplet 1 on page 1)
                    if _first_episode: _row[_prefix + 'quadruplet'] += 1
                else:
                    _row[_prefix + 'single'] += 1
            _prev_detector_code = _code

    # Pauses: page 1's (the detector's beats, RR >= 2.0 s, Unidentified /
    # VFib left out), each in the hour of its first beat -- the column adds
    # up to page 1's count. Was the live 5 s chunks' tally: an RR across two
    # chunks, a chunk with under 3 RRs or a long RR dropped as an outlier
    # (clean_rr) counted none, and RR > 2000 ms left 2.00 s out (2026-11-28
    # 15:04:51: 1 in this column, 31 on page 1). The live tally stays only
    # when the detector could not run (as page 1's).
    if pauses is not None:
        for _row in _hourly_stats.values():
            _row['pauses'] = 0
        for _pause_s, _pause_rr in pauses:
            _row = _hourly_stats.setdefault(int(_pause_s // 3600), _new_hour_row())
            _row['pauses'] += 1
    return _hourly_stats


def report_table_rows(session_dir: str, metrics=None, duration_sec: float = 0.0) -> Dict[str, Any]:
    """The REPORT TABLE tab's hour-by-hour table, as a clinical Holter's
    hourly summary and the report's own numbers:
      - Beats, VE / SVE (Single, Couplets, Triplets / Quadruplets, Runs,
        Bigeminy, Trigeminy, Total, %) and Pauses -- the hourly statistics
        sheet's (report page 2: hourly_report_counts of report_count_beats'
        beats, page 1's pauses);
      - HR Min / Avg / Max -- the HEART RATE TREND page's hourly heart rate
        (hourly_hr of page 1's HR beat pairs, saved_hr_pairs);
      - the Total row: the hours added up (= page 1's Total beats, VE / SVE
        counts and pauses), page 1's Min / Avg / Max HR.
    One row per hour of the recording (k h from its start, as page 2; the
    recording's length `duration_sec`, the .ecgh's without it).
    {'hours': [row], 'total': row, 'from_detector': bool}; a row: 'start' /
    'end' (s), 'has_beats' (page 2 leaves an hour without beats blank),
    'beats', 'hr_min' / 'hr_avg' / 'hr_max' (bpm, None without a beat pair
    there), 've_*' / 'sve_*' (hourly_report_counts' keys), 'pauses'.
    Reads saved results only (edited_cached_beats); without the detector's
    saved beats the live chunks' counts and no heart rate, as the report.
    (2026-12-29, E20, the user: "isko sahi kro standard 12 lead holter or
    mere software k according" -- the tab's VE / SVE were "0" in the code,
    its HR the live chunks' (HR Max 30000), the Total row HR "-".)"""
    path = os.path.join(session_dir or '', 'recording.ecgh')
    raw, segments = None, []
    if session_dir and os.path.exists(path):
        try:
            from .beat_label_edits import edited_cached_beats
            raw = edited_cached_beats(path)
        except Exception as e:
            print(f"[ReportTable] detector beats unavailable: {e}")
            raw = None
        if raw is not None:
            try:
                from .auto_segment_arrthymia_detection import get_cached_detection
                from .auto_segment_edits import apply_edits_to_segments
                segments = apply_edits_to_segments(get_cached_detection(path), session_dir) or []
            except Exception as e:
                print(f"[ReportTable] auto segments unavailable: {e}")
    live = [dict(b) for m in metrics or [] for b in (m.get('all_beats') or []) if isinstance(b, dict)]
    counted = report_count_beats(raw, segments, live)
    beats = counted['beats']
    pauses = None
    if counted['from_detector'] and len(beats) >= 2:
        # page 1's pauses: Unidentified / VFib stretches of the detection
        # the beats came from (the report's auto segments without them)
        no_qrs = _stat_spans(segments or _load_auto_segment_events(session_dir), STATS_NO_QRS_LABELS)
        pauses = pause_list([float(b.get('timestamp', 0.0) or 0.0) for b in beats], no_qrs)
    hourly = hourly_report_counts(metrics or [], counted['seq'] if counted['from_detector'] else None, pauses)
    pairs = None
    if counted['from_detector']:
        try:
            pairs = saved_hr_pairs(session_dir)
        except Exception as e:
            print(f"[ReportTable] heart rate unavailable: {e}")
    hr_hours = hourly_hr(pairs or [])
    duration = float(duration_sec or 0.0)
    if duration <= 0 and os.path.exists(path):
        try:
            from .file_format import ECGHFileReader
            reader = ECGHFileReader(path)
            try:
                duration = float(reader.duration_sec)
            finally:
                reader.close()
        except Exception:
            duration = 0.0
    if duration <= 0:
        duration = 3600.0 * (max(hourly) + 1) if hourly else 0.0
    count_keys = ['beats', 've', 'sve'] + [p + k for p in ('ve_', 'sve_')
                                          for k in ('single', 'couplet', 'triplet', 'quadruplet',
                                                    'run', 'bigeminy', 'trigeminy')] + ['pauses']
    rows = []
    for k in range(max(1, int(np.ceil(duration / 3600.0))) if duration > 0 else 0):
        got = hourly.get(k, {})
        hr = hr_hours.get(k) or {}
        row = {key: int(got.get(key, 0) or 0) for key in count_keys}
        row.update({'start': k * 3600.0, 'end': min((k + 1) * 3600.0, duration),
                    'has_beats': bool(row['beats']),
                    'hr_min': hr.get('min'), 'hr_avg': hr.get('avg'), 'hr_max': hr.get('max')})
        rows.append(row)
    total = {key: sum(r[key] for r in rows) for key in count_keys}
    page1_hr = _hr_min_avg_max(pairs) if pairs else None
    total.update({'start': 0.0, 'end': duration, 'has_beats': bool(total['beats']),
                  'hr_min': page1_hr['min'] if page1_hr else None,
                  'hr_avg': page1_hr['avg'] if page1_hr else None,
                  'hr_max': page1_hr['max'] if page1_hr else None})
    return {'hours': rows, 'total': total, 'from_detector': counted['from_detector']}


def recording_stats(session_dir: str) -> Optional[Dict[str, Any]]:
    """The summary numbers of the recording in `session_dir` (see 'The
    recording's summary numbers' above), or None while the PVC / PAC beats
    are not saved:
      'start_time' (epoch s), 'duration_sec',
      'total_beats' (N + V + S + AF + P, the escape and junctional
      premature beats too), 've_total' (PVCs + VT beats), 'sve_total' (PACs
      + SVT beats, less the junctional premature ones -- lorenz_beats.
      junctional_premature_class) -- lorenz_beats.beat_classes with the
      report's Artifact exception (keep_detector_ectopic_under_artifact),
      'hr': {'avg', 'max', 'max_t', 'min', 'min_t'} or None,
      'sinus_max', 'sinus_min': (bpm, s) or None,
      'longest_rr_ms', 'longest_rr_t',
      'pauses': [(s, RR s)] (pause_list()),
      'tachy', 'brady': {'sec', 'pct'} (rate_time()),
      'x_total': beats under an Artifact label (50 / 60 Hz; the Lorenz X
      class) less the detector's own PVCs / PACs and the junctional
      premature beats there, 'u_total':
      unreadable 'Q' / Unidentified ones (Lorenz U),
      'af': {'episodes', 'total_sec', 'pct', 'longest_sec' (af_summary of
      af_episodes), 'avg_hr', 'spans': [(start s, end s, type)] in time order
      (OVERVIEW's / REPLAY's row click)},
      'paced': paced_stats(),
      'escape': escape_detection.summarize_escape_beats (the escape beats /
      escape rhythms of each kind) and 'junctional_premature' (the beats
      Full Disclosure marks JP: lorenz_beats.is_junctional_premature) --
      report page 1's rows; {} when it cannot be read.
    Times are seconds from the recording start. Reads saved results only."""
    path = os.path.join(session_dir or '', 'recording.ecgh')
    if not session_dir or not os.path.exists(path):
        return None
    from .beat_label_edits import edited_cached_beats
    beats = edited_cached_beats(path)       # with the doctor's beat labels (beat_label_edits)
    if beats is None:
        return None
    beats = sorted(beats, key=lambda b: float(b.get('timestamp', 0.0) or 0.0))
    from .file_format import ECGHFileReader
    reader = ECGHFileReader(path)
    try:
        start_time = float(getattr(reader, 'start_time', 0.0) or 0.0)
        duration = float(reader.duration_sec)
    finally:
        try:
            reader.close()
        except Exception:
            pass
    try:
        from .auto_segment_arrthymia_detection import get_cached_detection
        from .auto_segment_edits import apply_edits_to_segments
        segments = apply_edits_to_segments(get_cached_detection(path), session_dir) or []
    except Exception as e:
        print(f"[HolterReport] auto segments unavailable for the summary numbers: {e}")
        segments = []
    asystole = _load_asystole_events(session_dir)
    no_qrs = _stat_spans(segments, STATS_NO_QRS_LABELS)

    # Counted by the Lorenz plots' classes (lorenz_beats.beat_classes;
    # 2026-12-04, the user's choice): X Total = the beats under a Full
    # Disclosure "Artifact" label (50 / 60 Hz); U = the unreadable 'Q'
    # complexes / Unidentified; V Total = PVCs + every beat of a VT segment;
    # S Total = PACs + every beat of an SVT segment (AF / Flutter beats are
    # not SVE); Total = N + V + S + AF + P -- an X / U / VFib beat is not
    # counted again in Total, V or S. Until then Total took every complex
    # in, V / S Total the V / S labels only and X the Artifact / Asystole
    # beats on top (2026-11-28 15:04:51: Total 3346, V 68 with the VT's 47
    # beats left out, S 0 with an SVT of 1529 beats, X 1529 of which 1520
    # were in Total as N too).
    # With the report's Artifact exception (2026-12-29, the user: "overview
    # ko report wala exception de do"): a PVC / PAC the detector itself
    # labelled under an Artifact label is V / S here as on report page 1,
    # not X (keep_detector_ectopic_under_artifact). Before, OVERVIEW / REPLAY
    # put it in X: 2026-12-22_16-52-56_Unknown Total 17 / V 0 / X 2036
    # against page 1's 89 / VE 72 (all 72 PVCs under Artifact). The Lorenz /
    # HISTOGRAM classes are not changed (beat_classes).
    from .lorenz_beats import beat_classes
    classes = keep_detector_ectopic_under_artifact(beats, beat_classes(beats, segments))
    # a junctional premature beat: 'J', out of S Total as out of page 1's
    # SVE, and out of X / U -- counted in Total and in its own row ('escape'
    # below, OVERVIEW); one in a VT run stays V, and is in that row too
    from .lorenz_beats import is_junctional_premature, junctional_premature_class
    classes = [junctional_premature_class(b, c) for b, c in zip(beats, classes)]
    try:
        from .escape_detection import summarize_escape_beats
        escape = summarize_escape_beats(beats)
        escape['junctional_premature'] = sum(1 for b in beats if is_junctional_premature(b))
    except Exception as e:
        print(f"[HolterReport] escape summary unavailable: {e}")
        escape = {}
    out: Dict[str, Any] = {
        'start_time': start_time, 'duration_sec': duration,
        'total_beats': sum(1 for c in classes if c in ('N', 'V', 'S', 'J', 'VE', 'AE', 'JE', 'AF', 'P')),
        've_total': sum(1 for c in classes if c == 'V'),
        'sve_total': sum(1 for c in classes if c == 'S'),
        'x_total': sum(1 for c in classes if c == 'X'),
        'u_total': sum(1 for c in classes if c == 'U'),
        'escape': escape,
        'hr': None, 'sinus_max': None, 'sinus_min': None,
    }

    # Avg / Max / Min HR: report page 1, from the detector's beats (the
    # doctor's labels); Tachy / Brady time from the same beat pairs
    pairs = hr_beat_pairs(beats, no_qrs + _stat_spans(asystole))
    out['hr'] = _hr_min_avg_max(pairs)
    tachy, brady = rate_time(pairs)
    out['tachy'] = {'sec': tachy, 'pct': (100.0 * tachy / duration) if duration > 0 else 0.0}
    out['brady'] = {'sec': brady, 'pct': (100.0 * brady / duration) if duration > 0 else 0.0}

    # Sinus Max / Min: hr_focus (EDIT SEGMENTS shows the same)
    try:
        from .hr_focus import hr_focus_points
        focus = hr_focus_points(session_dir)
        out['sinus_max'], out['sinus_min'] = focus.get('sinus_max_hr'), focus.get('sinus_min_hr')
    except Exception as e:
        print(f"[HolterReport] sinus HR unavailable for the summary numbers: {e}")

    beat_times = [float(b.get('timestamp', 0.0) or 0.0) for b in beats]
    out['longest_rr_ms'], out['longest_rr_t'] = longest_rr(beat_times, no_qrs)
    out['pauses'] = pause_list(beat_times, no_qrs)

    # AF / Flutter: every AF / Flutter episode (af_episodes: the auto
    # segments and the ones marked by hand, AF ANALYSIS's list), numbers by
    # af_summary (as page 1's box and AF ANALYSIS); their HR from the HR beat
    # pairs inside them (pairs / time, as Avg HR)
    af = af_episodes(session_dir)
    afs = af_summary(af, duration)
    af_spans = _stat_spans(af)
    af_pairs = [p for p in pairs if any(s <= p[0] and p[1] <= e for s, e in af_spans)]
    af_rr = sum(p[2] for p in af_pairs)
    out['af'] = {'episodes': afs['episodes'], 'total_sec': afs['total_sec'], 'pct': afs['pct'],
                 'longest_sec': afs['longest_sec'],
                 'avg_hr': (60.0 * len(af_pairs) / af_rr) if af_rr > 0 else None,
                 'spans': [(e['start_sec'], e['end_sec'], e['type']) for e in af]}

    out['paced'] = paced_stats(beats)
    return out


def stats_clock(stats: Optional[Dict[str, Any]], sec: Optional[float]) -> str:
    """System time HH:MM:SS of `sec` seconds into the recording of `stats`
    (recording_stats; '' without a start time or a time)."""
    if not stats or sec is None or not stats.get('start_time'):
        return ''
    return datetime.fromtimestamp(float(stats['start_time']) + float(sec)).strftime('%H:%M:%S')


def _build_timeline_events(session_dir: str,
                           auto_segment_events=None,
                           metrics=None,
                           asystole_events=None) -> List[Dict[str, object]]:
    """
    Builds a clean, streamlined event timeline for the report:
    1. Loads manual markings (manual_segments.json and manual_beats.json) - EXACT MANUAL MARKING LOGIC.
    2. Loads auto-detected rhythm segments (Sinus Tachycardia, Sinus Bradycardia, AFib, VFib, VTach, etc.).
    3. Creates structured start/end markers for rhythm segments.
    4. Establishes baseline Normal Sinus Rhythm transitions outside segments without repetitive periodic polling spam.
    5. Loads auto-detected badge events (SVT, VT, Couplet, Bigeminy, PVC, PAC, etc.) outside manual/segment areas.
    5b. Loads Asystole events from the independent flatline detector (see
        _load_asystole_events) -- shown as its own overlay rows the same
        way Bundle Branch Block is, never gated by "Auto Arrhythmia
        Detection" and never suppressing or suppressed by the rhythm
        segment rows above.
    6. Appends manual beat and segment markings (unaltered).
    7. Chronologically sorts and deduplicates timeline events.
    """
    timeline_events = []

    # 1. Load manual segments (do NOT alter manual marking logic)
    manual_segments = []
    manual_segments_path = os.path.join(session_dir, 'manual_segments.json')
    if os.path.exists(manual_segments_path):
        try:
            with open(manual_segments_path, 'r') as _ms_f:
                manual_segments = json.load(_ms_f)
            print(f"[HolterReport] Loaded {len(manual_segments)} manual segments for timeline")
        except Exception as _ms_e:
            print(f"[HolterReport] Could not load manual segments for timeline: {_ms_e}")

    # 2. Load manual beats (do NOT alter manual marking logic)
    manual_beats = []
    manual_beats_path = os.path.join(session_dir, 'manual_beats.json')
    if os.path.exists(manual_beats_path):
        try:
            with open(manual_beats_path, 'r') as _mb_f:
                loaded_beats = json.load(_mb_f)
                manual_beats = [
                    mb for mb in loaded_beats 
                    if mb.get('is_manual', False) or (mb.get('marking_mode') is not None) or (mb.get('batch_id') is not None)
                ]
            print(f"[HolterReport] Loaded {len(manual_beats)} manual beats for timeline")
        except Exception as _mb_e:
            print(f"[HolterReport] Could not load manual beats for timeline: {_mb_e}")

    # 3. Load auto-detected rhythm segments
    auto_segments = (
        auto_segment_events
        if auto_segment_events is not None
        else _load_auto_segment_events(session_dir)
    )

    # 4. Extract all_beats from metrics for badge detection
    metrics = metrics if metrics is not None else load_metrics(session_dir)
    if not metrics:
        jsonl_path = os.path.join(session_dir, 'metrics.jsonl')
        if os.path.exists(jsonl_path):
            try:
                with open(jsonl_path, 'r', encoding='utf-8') as _jf:
                    for line in _jf:
                        line = line.strip()
                        if line:
                            metrics.append(json.loads(line))
            except Exception as _je:
                print(f"[HolterReport] Could not read metrics.jsonl: {_je}")

    all_beats = []
    for metric in metrics or []:
        for b in metric.get('all_beats', []) or []:
            if isinstance(b, dict):
                all_beats.append(b)

    # 5. Build auto segment events (start and end marker rows)
    # Suppress auto segments if they fall inside manual segments
    active_segments_ranges = []
    for seg in manual_segments:
        s_t = float(seg.get('start_sec', 0.0) or 0.0)
        e_t = float(seg.get('end_sec', s_t) or s_t)
        active_segments_ranges.append((s_t, e_t))
    manual_segment_ranges = list(active_segments_ranges)
    bundle_branch_block_ranges = []

    for seg in auto_segments:
        s_t = float(seg.get('start_sec', seg.get('timestamp', 0.0)) or 0.0)
        e_t = float(seg.get('end_sec', seg.get('end_timestamp', s_t)) or s_t)
        lbl = str(seg.get('label', 'Event'))

        # Bundle branch block and the auto Artifact are parallel layers, not
        # mutually-exclusive rhythms.  FD draws them alongside the rhythm:
        # an Artifact layer can coexist with VT/AF/AV block/SVT, and a bundle
        # branch block can coexist with sinus rhythm.  Keep bundle-branch
        # rows, while Artifact remains a non-blocking quality layer without
        # its own Event Timeline rows; neither range belongs in
        # active_segments_ranges, so Artifact cannot hide rhythm segments.
        lbl_lower = lbl.lower().strip()
        is_layer_segment = (
            'bundle branch block' in lbl_lower
            or lbl_lower in {'artifact', 'artifact (x)'}
        )
        if is_layer_segment:
            if any(ms < e_t and s_t < me for ms, me in manual_segment_ranges):
                continue
            if 'bundle branch block' in lbl_lower:
                bundle_branch_block_ranges.append((s_t, e_t))
                timeline_events.append({
                    'timestamp': s_t,
                    'sort_ts': s_t,
                    'label': f"Auto segment marked ({lbl})",
                    'event_type': lbl,
                    'source': 'Auto (Edited)' if seg.get('edited') else 'Auto'
                })
                if e_t > s_t + 0.1:
                    timeline_events.append({
                        'timestamp': e_t,
                        'sort_ts': e_t,
                        'label': f"Auto segment marked end ({lbl})",
                        'event_type': lbl,
                        'source': 'Auto (Edited)' if seg.get('edited') else 'Auto'
                    })
            continue

        # Check if inside manual segment (or a previously-processed auto
        # segment -- this list accumulates both). A strict/open-interval
        # overlap test (ms < e_t and s_t < me), not an inclusive endpoint
        # check: the inclusive version treated two segments that merely
        # TOUCH at a shared boundary (e.g. one auto-detected rhythm ending
        # at the exact same timestamp the next one starts, which is the
        # normal, correct way adjacent segments now meet) as "overlapping",
        # silently dropping the second segment from the timeline entirely --
        # confirmed directly: an Atrial Fibrillation segment starting
        # exactly where the preceding Ventricular Fibrillation segment
        # ended never appeared in the Event Timeline at all, even though it
        # showed correctly in the Arrhythmia Summary above (built
        # separately, without this check).
        in_manual = any(ms < e_t and s_t < me for ms, me in active_segments_ranges)
        if in_manual:
            continue

        active_segments_ranges.append((s_t, e_t))

        timeline_events.append({
            'timestamp': s_t,
            'sort_ts': s_t,
            'label': f"Auto segment marked ({lbl})",
            'event_type': lbl,
            'source': 'Auto (Edited)' if seg.get('edited') else 'Auto'
        })
        if e_t > s_t + 0.1:
            timeline_events.append({
                'timestamp': e_t,
                'sort_ts': e_t,
                'label': f"Auto segment marked end ({lbl})",
                'event_type': lbl,
                'source': 'Auto (Edited)' if seg.get('edited') else 'Auto'
            })

    # 5b. Asystole events (independent flatline detector -- see
    # _load_asystole_events). Treated exactly like Bundle Branch Block
    # above: its own start/end rows, held back only by a manual segment,
    # never added to active_segments_ranges so it can never suppress (or be
    # suppressed by) a rhythm segment row -- an Asystole stretch can sit
    # inside any auto rhythm segment (including one this module doesn't
    # otherwise touch) and still get its own timeline rows.
    asystole_segs = (
        asystole_events
        if asystole_events is not None
        else _load_asystole_events(session_dir)
    )
    # Ranges actually shown as Asystole rows below (manual-segment overlap
    # already excluded) -- used only by the baseline Normal Sinus Rhythm
    # fill-in further down, so a real flatline never gets mislabeled as a
    # "resumed to sinus rhythm" row just because it widened the gap between
    # two rhythm segments (e.g. the VFib-flatline-edge trim in
    # auto_segment_arrthymia_detection.py's _vfib_flatline_start_trim can
    # now leave such a gap where the flatline used to be swallowed whole
    # into the VFib region).
    asystole_ranges = []
    for seg in asystole_segs:
        s_t = float(seg.get('start_sec', seg.get('timestamp', 0.0)) or 0.0)
        e_t = float(seg.get('end_sec', seg.get('end_timestamp', s_t)) or s_t)
        lbl = str(seg.get('label', 'Asystole'))
        if any(ms < e_t and s_t < me for ms, me in manual_segment_ranges):
            continue
        asystole_ranges.append((s_t, e_t))
        timeline_events.append({
            'timestamp': s_t,
            'sort_ts': s_t,
            'label': f"Auto segment marked ({lbl})",
            'event_type': lbl,
            'source': 'Auto'
        })
        if e_t > s_t + 0.1:
            timeline_events.append({
                'timestamp': e_t,
                'sort_ts': e_t,
                'label': f"Auto segment marked end ({lbl})",
                'event_type': lbl,
                'source': 'Auto'
            })

    # 6. Baseline rhythm / transition events
    # Start with baseline Normal Sinus Rhythm at t=0 if recording has data and t=0 is not in a segment
    if metrics or auto_segments or manual_segments:
        # Do not append a trailing NSR marker when the preceding segment
        # reaches the recording end.  There is no post-segment data from
        # which to establish a return to sinus rhythm; adding one here made
        # the report show a false final NSR row after VFib/VT.
        recording_end_sec = 0.0
        try:
            # Chunk start time: metrics.jsonl rows store it as 't' (seconds
            # from recording start); 'timestamp' is the older key. Reading
            # only 'timestamp' gave 0 for every row, so the "recording end"
            # came out as one chunk (5 s) and every Normal Sinus Rhythm
            # return marker after a segment was skipped as "at the end".
            recording_end_sec = max(
                float(metric.get('timestamp', metric.get('t', 0.0)) or 0.0)
                + float(metric.get('duration_sec', metric.get('duration', 0.0)) or 0.0)
                for metric in (metrics or [])
                if isinstance(metric, dict)
            )
        except Exception:
            recording_end_sec = 0.0
        if recording_end_sec <= 0.0:
            recording_end_sec = max(
                [float(seg.get('end_sec', seg.get('end_timestamp', 0.0)) or 0.0)
                 for seg in auto_segments]
                + [float(seg.get('end_sec', 0.0) or 0.0) for seg in manual_segments]
                + [0.0]
            )
        starts_in_segment = any(ms <= 0.5 and me > 0.0 for ms, me in active_segments_ranges) \
            or any(a_s <= 0.5 < a_e for a_s, a_e in asystole_ranges)

        # Normal Sinus Rhythm rows are placed at the first CONFIRMED sinus
        # beat (_first_confirmed_nsr_beat: P with PR 120-200 ms, QRS < 120
        # ms, 60-100 bpm, 3 beats in a row) up to the next segment. With no
        # such beat (or an unreadable recording) the row stays where it was
        # before -- recording start, or the second after a segment ends --
        # matching Full Disclosure's label, which falls back to Normal Sinus
        # Rhythm whenever no segment is active.
        def _next_segment_start(after):
            starts = [ms for ms, me in active_segments_ranges if ms > after + 0.01]
            starts += [bs for bs, be in bundle_branch_block_ranges if bs > after + 0.01]
            if recording_end_sec > 0.0:
                starts.append(recording_end_sec)
            return min(starts) if starts else after + 120.0

        start_row_sec = 0.0
        if not starts_in_segment:
            confirmed_start = _first_confirmed_nsr_beat(session_dir, 0.0, _next_segment_start(-1.0))
            if confirmed_start not in (None, False):
                start_row_sec = float(confirmed_start)
        if not starts_in_segment:
            timeline_events.append({
                'timestamp': start_row_sec,
                'sort_ts': start_row_sec,
                'label': 'Normal Sinus Rhythm',
                'event_type': 'Normal Sinus Rhythm',
                'source': 'Auto'
            })

        # Add baseline return after segments if there's a gap before next segment
        #
        # After an AUTO segment the row is placed where Full Disclosure's
        # rhythm label itself switches to Normal Sinus Rhythm: that label
        # keeps showing the segment for as long as the visible frame's
        # wall-clock second is the segment's own end second, so the first
        # second it reads Normal Sinus Rhythm is the end second + 1 (end
        # 12:27:24.2 -> NSR 12:27:25). Rows after a manual segment are left
        # exactly as before.
        _report_start_wall = _report_recording_start_time(session_dir)

        def _display_resume(seg_end):
            if _report_start_wall:
                return float(np.floor(_report_start_wall + seg_end)) + 1.0 - _report_start_wall
            return float(np.floor(seg_end)) + 1.0

        manual_resume_times = set()
        for ms, me in active_segments_ranges:
            if (ms, me) in manual_segment_ranges:
                t_resume = me + 0.05
            else:
                confirmed = _first_confirmed_nsr_beat(session_dir, me, _next_segment_start(me))
                t_resume = _display_resume(me) if confirmed in (None, False) else float(confirmed)
            if recording_end_sec > 0.0 and t_resume >= recording_end_sec - 0.05:
                continue
            in_another = any(other_s <= t_resume <= other_e for other_s, other_e in active_segments_ranges if (other_s, other_e) != (ms, me))
            # A confirmed flatline (Asystole) right where this fallback
            # would otherwise place an unconfirmed "resumed to Normal Sinus
            # Rhythm" row (no beats at all were found to confirm sinus rhythm
            # there in the first place -- see the comment above
            # _next_segment_start) is not sinus rhythm. See the comment
            # above asystole_ranges.
            in_asystole = any(a_s <= t_resume <= a_e for a_s, a_e in asystole_ranges)
            if not in_another and not in_asystole:
                if (ms, me) in manual_segment_ranges:
                    manual_resume_times.add(t_resume)
                timeline_events.append({
                    'timestamp': t_resume,
                    'sort_ts': t_resume,
                    'label': 'Normal Sinus Rhythm',
                    'event_type': 'Normal Sinus Rhythm',
                    'source': 'Auto'
                })

        # Bundle branch block: while one is marked, Full Disclosure's label
        # reads the bundle branch block, not Normal Sinus Rhythm, so no
        # Normal Sinus Rhythm row falls inside one (rows after a manual
        # segment are left as they are). Where it ends with no rhythm
        # segment there, Normal Sinus Rhythm resumes by the same end-second
        # + 1 rule as after any other auto segment.
        if bundle_branch_block_ranges:
            def _in_bundle_branch_block(t):
                return any(bs <= t <= be for bs, be in bundle_branch_block_ranges)

            timeline_events[:] = [
                ev for ev in timeline_events
                if not (
                    ev.get('label') == 'Normal Sinus Rhythm'
                    and float(ev.get('timestamp', 0.0) or 0.0) not in manual_resume_times
                    and _in_bundle_branch_block(float(ev.get('timestamp', 0.0) or 0.0))
                )
            ]
            for bs, be in bundle_branch_block_ranges:
                confirmed = _first_confirmed_nsr_beat(session_dir, be, _next_segment_start(be))
                t_resume = _display_resume(be) if confirmed in (None, False) else float(confirmed)
                if recording_end_sec > 0.0 and t_resume >= recording_end_sec - 0.05:
                    continue
                if any(other_s <= t_resume <= other_e for other_s, other_e in active_segments_ranges) \
                        or _in_bundle_branch_block(t_resume) \
                        or any(a_s <= t_resume <= a_e for a_s, a_e in asystole_ranges):
                    continue
                timeline_events.append({
                    'timestamp': t_resume,
                    'sort_ts': t_resume,
                    'label': 'Normal Sinus Rhythm',
                    'event_type': 'Normal Sinus Rhythm',
                    'source': 'Auto'
                })

    #    Ectopic beat pattern badge events (Single PVC, PVC Couplet / Triplet / Quadruplet / Run,
    #    Bigeminy, Trigeminy, Quadrigeminy, Single PAC, PAC Couplet ... PAC Run, AFib from sliding window)
    #    are intentionally NOT added to the Event Timeline.
    #    Only auto-segment rhythm events (VF, AFib, AFlutter, Sinus Brady, Sinus Tachy)
    #    and manual markings are shown in the timeline.

    # 7. Generate auto-detection badge events (SVT, VT, Couplet, Bigeminy, PVC, PAC, etc.)
    # TODO: Baad mein enable karna — abhi Event Timeline mein sirf auto-segment rhythm events
    #       (VF, AFib, AFlutter, Sinus Brady, Sinus Tachy) aur manual markings dikhne chahiye.
    #       Ectopic beat pattern labels (Single PVC, Couplet, Bigeminy, PVC Run, PAC, PAC Run)
    #       timeline mein add karne ka kaam baad mein karein.
    # try:
    #     from .holter_summary_calc import get_template_beats_for_badges
    #     badges = get_template_beats_for_badges(all_beats, [])
    #     for b in badges:
    #         badge_name = b.get('name', '').strip()
    #         if not badge_name:
    #             continue
    #         b_ts = float(b.get('timestamp', 0.0) or 0.0)
    #
    #         # Check if inside any manual marking
    #         in_manual = False
    #         for ms, me in [(float(s.get('start_sec', 0.0)), float(s.get('end_sec', 0.0))) for s in manual_segments]:
    #             if ms <= b_ts <= me:
    #                 in_manual = True
    #                 break
    #         if not in_manual and manual_beats:
    #             for mb in manual_beats:
    #                 if abs(b_ts - float(mb.get('timestamp', 0.0))) < 0.15:
    #                     in_manual = True
    #                     break
    #         if in_manual:
    #             continue
    #
    #         if (b.get('code') in ['V', 'S', 'AF', 'P'] or
    #             b.get('critical', False) or
    #             any(k in badge_name.lower() for k in ['run', 'couplet', 'bigeminy', 'trigeminy', 'quadrigeminy', 'tachycardia', 'fibrillation', 'flutter'])):
    #             timeline_events.append({
    #                 'timestamp': b_ts,
    #                 'sort_ts': b_ts,
    #                 'label': badge_name,
    #                 'event_type': b.get('code', 'Arrhythmia'),
    #                 'source': 'Auto',
    #                 'confidence': 1.0,
    #             })
    # except Exception as _badge_e:
    #     print(f"[HolterReport] Error generating badge events: {_badge_e}")

    # 8. Load manual beats and append non-normal ones to timeline (parallel manual marking)
    # [EXACT ORIGINAL MANUAL MARKING LOGIC]
    for mb in manual_beats:
        if not (mb.get('is_manual', False) or (mb.get('marking_mode') is not None) or (mb.get('batch_id') is not None)):
            continue
        lbl = mb.get('label', 'N')
        short_code = lbl
        if '(' in lbl and ')' in lbl:
            short_code = lbl.split('(')[1].split(')')[0]
        if short_code != 'N':
            marking_mode = mb.get('marking_mode', 'parallel_single')
            if marking_mode == 'parallel_multi':
                label_text = f"Parallel multiple beat marked ({lbl})"
            else:
                label_text = f"Parallel single beat marked ({lbl})"
            timeline_events.append({
                'timestamp': float(mb.get('timestamp', 0.0)),
                'sort_ts': float(mb.get('timestamp', 0.0)),
                'label': label_text,
                'event_type': lbl,
                'source': 'Manual'
            })

    # 9. Load manual segments and append to timeline (segment manual marking)
    # [EXACT ORIGINAL MANUAL MARKING LOGIC]
    for seg in manual_segments:
        lbl = seg.get('label', 'Unknown')
        start_sec = seg.get('start_sec', 0.0)
        end_sec = seg.get('end_sec', 0.0)
        timeline_events.append({
            'timestamp': float(start_sec),
            'sort_ts': float(start_sec),
            'label': f"Segment manual marked ({lbl})",
            'event_type': lbl,
            'source': 'Manual'
        })
        timeline_events.append({
            'timestamp': float(end_sec),
            'sort_ts': float(end_sec),
            'label': f"Segment manual marked end ({lbl})",
            'event_type': lbl,
            'source': 'Manual'
        })

    # 10. Chronologically sort all events
    timeline_events.sort(key=lambda x: float(x.get("sort_ts", x.get("timestamp", 0.0)) or 0.0))

    # 11. Deduplicate consecutive identical rows
    deduped_timeline = []
    for ev in timeline_events:
        if deduped_timeline:
            last_ev = deduped_timeline[-1]
            if last_ev.get('label') == ev.get('label') and abs(float(last_ev.get('timestamp', 0.0)) - float(ev.get('timestamp', 0.0))) < 0.2:
                continue
            if last_ev.get('label') == 'Normal Sinus Rhythm' and ev.get('label') == 'Normal Sinus Rhythm':
                continue
        deduped_timeline.append(ev)

    return deduped_timeline


#    PDF Report                                                                  

def _with_nn_hrv(session_dir, summary: dict) -> dict:
    """`summary` with its HRV figures from the NN intervals of the PVC / PAC
    detector's beats (panels.holter_hrv.nn_summary -- the HRV tab's numbers; the
    summary from replay_engine.get_summary has them already, 'hrv_source'
    'nn'). Without saved beats it is returned as it is (the live worker's
    figures)."""
    summary = dict(summary or {})
    if summary.get('hrv_source') == 'nn' or not session_dir:
        return summary
    try:
        from .panels.holter_hrv import nn_summary
        path = os.path.join(session_dir, 'recording.ecgh')
        dur = float(summary.get('duration_sec', 0) or 0)
        if not dur and os.path.exists(path):
            from .file_format import ECGHFileReader
            _r = ECGHFileReader(path)
            dur = float(_r.duration_sec)
            _r.close()
        extra = nn_summary(path, dur) if os.path.exists(path) else None
        if extra:
            summary.update(extra)
    except Exception as e:
        print(f"[Report] NN HRV not computed: {e}")
    return summary


def _fd_invalid(summary: dict) -> bool:
    """True when the NN frequency-domain HRV could not be worked out (no 5 min
    segment with enough normal beats: panels.holter_hrv.hrv_frequency) --
    its VLF / LF / HF / LF/HF are then printed "--", as the HRV-FD table
    and the HRV FREQUENCY DOMAIN page say "Data invalid"; before, page 1,
    the HEART RATE VARIABILITY SUMMARY page and the text report printed
    the summary's 0.0 (E52, 2026-12-07). The live worker's
    figures (no 'hrv_source' 'nn') are printed as before."""
    return summary.get('hrv_source') == 'nn' and summary.get('fd_valid') is False


def _nn_hrv_periods(session_dir):
    """(NN intervals, recording start (epoch s), duration (s), periods) of the
    recording -- periods = [(name, start s, end s)]: Entire, D1, D2 ...
    (calendar days), Hour (each hour from the start), as the HRV tab's HRV
    Event rows; None without saved beats. The report's time-domain table
    (_nn_hrv_period_rows), its NN histograms (_generate_nn_histogram_plots)
    and the HRV SUMMARY page's charts (_generate_hrv_summary_plots) use it."""
    try:
        from datetime import datetime as _dt
        from .panels.holter_hrv import recording_nn
        from .file_format import ECGHFileReader
        path = os.path.join(session_dir, 'recording.ecgh')
        nn = recording_nn(path)
        if nn is None:
            return None
        _r = ECGHFileReader(path)
        t0, dur = float(_r.start_time or 0.0), float(_r.duration_sec)
        _r.close()
    except Exception as e:
        print(f"[Report] NN HRV periods not computed: {e}")
        return None
    periods = [('Entire', 0.0, dur)]
    if t0 > 0:
        day = _dt.fromtimestamp(t0).replace(hour=0, minute=0, second=0, microsecond=0)
        k = 1
        while day.timestamp() < t0 + dur:
            nxt = _dt.fromtimestamp(day.timestamp() + 36 * 3600).replace(hour=0, minute=0, second=0, microsecond=0)
            periods.append((f"D{k}", max(0.0, day.timestamp() - t0), min(dur, nxt.timestamp() - t0)))
            day, k = nxt, k + 1
    h = 0
    while h * 3600.0 < dur:
        periods.append(('Hour', h * 3600.0, min(dur, (h + 1) * 3600.0)))
        h += 1
    return nn, t0, dur, periods


def _nn_hrv_period_rows(session_dir, summary: dict) -> Optional[list]:
    """The HRV tab's HRV Event rows for the report's time-domain table:
    Entire, D1, D2 ... (calendar days), Hour (each hour from the start) --
    [type, start 'HH:MM:SS', duration 'HH:MM:SS', NNs, Mean NN, SDNN, SDANN,
    SDNNIDX, TRIIDX, rMSSD, pNN50] -- from the NN intervals; None without
    saved beats. The start with its seconds, as the HRV FREQUENCY DOMAIN
    table's (2026-12-28, the user: "start time vale column me secs nhi
    aata ... sahi kro"; was 'HH:MM')."""
    from datetime import datetime as _dt
    from .panels.holter_hrv import hrv_figures
    got = _nn_hrv_periods(session_dir)
    if got is None:
        return None
    nn, t0, dur, periods = got

    def f(v, nd=0, unit=''):
        return '--' if v is None else f"{v:.{nd}f}{unit}"
    rows = []
    for name, a, b in periods:
        fig = hrv_figures(nn, a, b)
        start = _dt.fromtimestamp(t0 + a).strftime('%H:%M:%S') if t0 > 0 else '--'
        rows.append([name, start, _grid_hms_static(b - a), str(fig['nns']), f(fig['mean_nn']), f(fig['sdnn']),
                     f(fig['sdann']), f(fig['sdnnidx']), f(fig['triidx'], 2), f(fig['rmssd']),
                     f(fig['pnn50'], 2, '%')])
    return rows


def _grid_hms_static(sec: float) -> str:
    s_ = int(round(max(0.0, sec)))
    return f"{s_ // 3600:02d}:{s_ % 3600 // 60:02d}:{s_ % 60:02d}"


# ----------------------------------------------------------------------
# Page 1's top: the heading band and the patient details (2026-12-15)
# ----------------------------------------------------------------------
# The user, from a standard Holter report summary (a heading band with
# "Recording Start Date" / "Recording Start Time" in its corners, then
# Patient Name, ID#, Address, Pacemaker, Supervising Physician, Indications,
# Medications, Age, DOB, Sex (printed "Gender", the user 2026-12-15),
# Weight, Height, Referring Physician or
# Facility): the heading "COMPREHENSIVE HOLTER ECG SUMMARY" (was
# "COMPREHENSIVE ECG ANALYSIS REPORT"), the recording's start date
# (dd-mm-yyyy) and start time in the corners of page 1's one heading box
# (_page1_heading_band; the user, 2026-12-15, moved them to every page's
# header line and then asked for all of it in one box like that summary's;
# the header line of page 2 on keeps them, _page_chrome_recording_start,
# in place of "HOLTER ECG | COMPREHENSIVE ANALYSIS" and "CONFIDENTIAL
# CLINICAL REPORT"), the details in that manner, Email and Phone kept.
# Was: the title line, then a 5 x 4 grid --
# Patient Name, Age / Gender, Doctor, Organisation, Email | Recording
# Duration, Report Date, Recording Start, Recording End, Phone. The fields
# the software does not ask for yet get a popup of their own (the user's);
# these functions only print what the recording's details hold.
#
# The keys read from the patient details (the window's patient_info:
# patient.json over session.json "patient_info"):
#   printed as              key (first one with a value)   asked by
#   Patient Name            name, patient_name             setup dialog, Edit Details
#   Age                     age                            setup dialog, Edit Details
#   Gender                  gender, sex                    setup dialog, Edit Details
#   Referring Physician     doctor                         setup dialog
#   Facility                org, Org.                      setup dialog
#   Phone                   phone, doctor_mobile           setup dialog
#   Email                   email                          setup dialog
#   ID#                     patient_id                     the new popup
#   DOB                     dob                            the new popup
#   Weight                  weight_kg                      the new popup
#   Height                  height_cm                      the new popup
#   Address                 address                        the new popup
#   Pacemaker               pacemaker                      the new popup
#   Supervising Physician   supervising_physician          the new popup
#   Indications             indications                    the new popup
#   Medications             medications                    the new popup
# A field without a value prints an empty line, as on the paper form
# ("Select" gender and "Unknown" name count as no value); a date YYYY-MM-DD
# (DOB) prints as DD-MM-YYYY; a plain number gets its unit (Age "years",
# Weight "kg", Height "cm").
#
# Size: page 1 is the summary page ending in the doctor's sign-off; with the
# old header only ~5 mm was left under the sign-off's empty signing row
# (recording 2026-12-14_11-13-55), so this header is no taller than the old
# one (a first version 24 mm taller pushed the Clinical Impression and the
# sign-off to page 2; one 5 mm taller left the empty signing row alone on a
# page 2 of its own). So the recording's duration, end and the report date
# are one thin strip under the heading, and the details are 7 rows; the
# heading box with that strip and the space under it is ~15.6 mm, as the
# band and orange rule before it (~3.5 mm was left under the sign-off on
# 2026-12-15).
_P1_DATE_FMT = '%d-%m-%Y'             # the user, 2026-12-15: dd-mm-yyyy
_P1_TITLE_PT = 14.0                   # 104 mm wide at 14 pt
_P1_SUB_PT = 7.2                      # the duration / end / report date strip, 60 mm each
_P1_BAND_CORNER_MM = 32.0             # each corner of the navy bar; the heading 116 mm
_P1_CORNER_CAP_PT = 6.8               # "Recording Start Date" 22 mm wide
_P1_CORNER_VALUE_PT = 10.5
_P1_BAR_CAPTION = '#AFC3D8'           # the corners' captions on the navy bar
_P1_BAR_DIVIDER = '#3A5878'           # the thin lines between the bar's corners and heading
_P1_RADIUS_PT = 4.0                   # the boxes' rounded corners
_P1_LABEL_PT = 8.0
_P1_VALUE_PT = 8.8
# Full width: A4 210 mm - 2 x 15 mm margins, as the old 180 mm grid. (The
# frame inside the margins is 175.8 mm; a 180 mm table sits centred over it,
# lined up with the page header's rule.)
_P1_WIDTH_MM = 180.0
_P1_INNER_MM = 176.0                  # the details' rows inside their box
_P1_PAIR_COLS_MM = (34, 60, 24, 58)   # label | value || label | value ("Supervising Physician:" 31 mm)
_P1_WIDE_COLS_MM = (34, 142)          # label | value across
# Age | Gender | DOB | Weight | Height ("Gender:" 12.9 mm, "Female" 12.5 mm).
# "Weight:" starts at 94 mm, under "ID#:" of the row above (34 + 60, the
# user, 2026-12-15): the DOB line 22 mm ("12-09-1965" needs 18.0), the 3 mm
# to the Height line, the row still _P1_INNER_MM.
_P1_BODY_COLS_MM = (9, 24, 13, 16, 10, 22, 14, 21, 14, 33)
_P1_VALUE_LINE = '#9AA9B8'            # the line under a value
_P1_SUBTLE = '#607080'                # the strip's captions; the header line's captions


def _page1_value(info: dict, *keys) -> str:
    """The first key with a value, as text; '' when none has one."""
    for key in keys:
        raw = (info or {}).get(key)
        if raw is None:
            continue
        text = str(raw).strip()
        if text and text.lower() not in ('select', 'unknown', 'unknown patient'):
            return text
    return ''


def _page1_with_unit(text: str, unit: str) -> str:
    """'70' -> '70 kg'; text that is not a plain number stays as it is."""
    import re
    return f"{text} {unit}" if re.fullmatch(r'\d+(\.\d+)?', text or '') else text


def _page1_dmy(text: str) -> str:
    """'1965-09-12' -> '12-09-1965'; any other text as it is."""
    try:
        return datetime.strptime(text, '%Y-%m-%d').strftime(_P1_DATE_FMT)
    except (TypeError, ValueError):
        return text


def _page1_escape(text: str) -> str:
    return (text or '').replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')


def _page1_recording_times(session_dir: str, duration_sec: float):
    """(start datetime, end datetime) of the recording, None each when they
    cannot be read -- _get_recording_start_end, the same times the report
    printed before."""
    out = []
    for text in _get_recording_start_end(session_dir, duration_sec):
        try:
            out.append(datetime.strptime(text, '%Y-%m-%d %H:%M:%S'))
        except (TypeError, ValueError):
            out.append(None)
    return out[0], out[1]


def _page1_patient_fields(info: dict) -> dict:
    """Every printed field's text ('' without a value), by printed name."""
    v = _page1_value
    return {
        'Patient Name': v(info, 'name', 'patient_name'),
        'ID#': v(info, 'patient_id'),
        'Age': _page1_with_unit(v(info, 'age'), 'years'),
        'Gender': v(info, 'gender', 'sex'),
        'DOB': _page1_dmy(v(info, 'dob')),
        'Weight': _page1_with_unit(v(info, 'weight_kg'), 'kg'),
        'Height': _page1_with_unit(v(info, 'height_cm'), 'cm'),
        'Address': v(info, 'address'),
        'Phone': v(info, 'phone', 'doctor_mobile'),
        'Email': v(info, 'email'),
        'Referring Physician': v(info, 'doctor'),
        'Facility': v(info, 'org', 'Org.'),
        'Supervising Physician': v(info, 'supervising_physician'),
        'Pacemaker': v(info, 'pacemaker'),
        'Indications': v(info, 'indications'),
        'Medications': v(info, 'medications'),
    }


def _page1_band_corner(caption: str, value: str, cap_color, value_color) -> list:
    """One corner of the heading box's bar: the caption, and under it the
    value (bold), centred in the corner."""
    from reportlab.lib.enums import TA_CENTER
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.platypus import Paragraph
    cap = ParagraphStyle('BandCornerCap', fontName='Helvetica-Bold', fontSize=_P1_CORNER_CAP_PT,
                         leading=_P1_CORNER_CAP_PT + 1.4, textColor=cap_color, alignment=TA_CENTER)
    val = ParagraphStyle('BandCornerVal', fontName='Helvetica-Bold', fontSize=_P1_CORNER_VALUE_PT,
                         leading=_P1_CORNER_VALUE_PT + 2, textColor=value_color, alignment=TA_CENTER)
    return [Paragraph(caption, cap), Paragraph(_page1_escape(value), val)]


def _page1_heading_band(title: str, start_dt, end_dt, duration_text: str, navy, orange, gray, border):
    """Page 1's one header box (the user, 2026-12-15: "isko pura ek issi box
    me bna lo", then "standard holter k according ... similar nhi lage kuch
    alag lage" -- the same things as the standard Holter summary's box, in
    the report's own look). Rounded corners; on top a navy bar: "Recording
    Start Date" / dd-mm-yyyy in its left corner, the heading in white in the
    middle, "Recording Start Time" / HH:MM:SS in its right corner ('--' when
    the start cannot be read), thin lines between them; an orange line; under
    it a light strip of three: Duration | Recording End | Report Date. About
    as tall as the band and orange rule before it, so page 1 keeps its
    length."""
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_CENTER
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.units import mm
    from reportlab.platypus import Paragraph, Table, TableStyle
    white = colors.white
    subtle = colors.HexColor(_P1_SUBTLE)
    head = ParagraphStyle('BandTitle', fontName='Helvetica-Bold', fontSize=_P1_TITLE_PT,
                          leading=_P1_TITLE_PT + 3, textColor=white, alignment=TA_CENTER)
    info = ParagraphStyle('BandInfo', fontName='Helvetica-Bold', fontSize=_P1_SUB_PT, leading=_P1_SUB_PT + 1.8,
                          textColor=subtle, alignment=TA_CENTER)

    value_hex = '#' + navy.hexval()[2:]        # '0x17324d' -> '#17324d'

    def _item(caption, value):
        return Paragraph(f"{caption}:&nbsp; <font name='Helvetica-Bold' color='{value_hex}'>"
                         f"{_page1_escape(value)}</font>", info)

    cap_color = colors.HexColor(_P1_BAR_CAPTION)
    left = _page1_band_corner('Recording Start Date',
                              start_dt.strftime(_P1_DATE_FMT) if start_dt else '--', cap_color, white)
    right = _page1_band_corner('Recording Start Time',
                               start_dt.strftime('%H:%M:%S') if start_dt else '--', cap_color, white)
    width, corner = _P1_WIDTH_MM * mm, _P1_BAND_CORNER_MM * mm
    divider = colors.HexColor(_P1_BAR_DIVIDER)
    bar = Table([[left, Paragraph(title, head), right]], colWidths=[corner, width - 2 * corner, corner])
    bar.setStyle(TableStyle([
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('LEFTPADDING', (0, 0), (-1, -1), 4),
        ('RIGHTPADDING', (0, 0), (-1, -1), 4),
        ('TOPPADDING', (0, 0), (-1, -1), 2.6),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 2.6),
        ('LINEAFTER', (0, 0), (0, 0), 0.6, divider),
        ('LINEBEFORE', (2, 0), (2, 0), 0.6, divider),
    ]))
    end_text = end_dt.strftime(f'{_P1_DATE_FMT} %H:%M:%S') if end_dt else '--'
    strip = Table([[_item('Duration', duration_text), _item('Recording End', end_text),
                    _item('Report Date', datetime.now().strftime(f'{_P1_DATE_FMT} %H:%M'))]],
                  colWidths=[width / 3] * 3)
    strip.setStyle(TableStyle([
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('LEFTPADDING', (0, 0), (-1, -1), 4),
        ('RIGHTPADDING', (0, 0), (-1, -1), 4),
        ('TOPPADDING', (0, 0), (-1, -1), 2.0),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 2.4),
        ('LINEAFTER', (0, 0), (1, 0), 0.6, border),
    ]))
    band = Table([[bar], [strip]], colWidths=[width])
    band.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (0, 0), navy),
        ('BACKGROUND', (0, 1), (0, 1), gray),
        ('LINEBELOW', (0, 0), (0, 0), 1.6, orange),
        ('BOX', (0, 0), (-1, -1), 0.8, navy),
        ('ROUNDEDCORNERS', [_P1_RADIUS_PT] * 4),
        ('LEFTPADDING', (0, 0), (-1, -1), 0),
        ('RIGHTPADDING', (0, 0), (-1, -1), 0),
        ('TOPPADDING', (0, 0), (-1, -1), 0),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 0),
    ]))
    return band


def _page1_detail_row(pairs, widths_mm, navy, dark):
    """One row of label / value pairs; a line under each value."""
    from reportlab.lib import colors
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.units import mm
    from reportlab.platypus import Paragraph, Table, TableStyle
    lab = ParagraphStyle('PdLabel', fontName='Helvetica-Bold', fontSize=_P1_LABEL_PT,
                         leading=_P1_LABEL_PT + 2, textColor=navy)
    val = ParagraphStyle('PdValue', fontName='Helvetica-Bold', fontSize=_P1_VALUE_PT,
                         leading=_P1_VALUE_PT + 1.4, textColor=dark)
    cells = []
    for label, text in pairs:
        cells.append(Paragraph(f"{label}:", lab))
        cells.append(Paragraph(_page1_escape(text), val))
    row = Table([cells], colWidths=[w * mm for w in widths_mm])
    # padding 0.8 / 0.6 pt (was 2.0 / 1.0; the user, 2026-12-15: "patient
    # details ko thoda uper shift krke space chaiye ho toh"): the 7 rows
    # 4 mm shorter, for the SIGNIFICANT ECG EVENTS box on page 1
    style = [
        ('VALIGN', (0, 0), (-1, -1), 'BOTTOM'),
        ('LEFTPADDING', (0, 0), (-1, -1), 2),
        ('RIGHTPADDING', (0, 0), (-1, -1), 4),
        ('TOPPADDING', (0, 0), (-1, -1), 0.8),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 0.6),
    ]
    line = colors.HexColor(_P1_VALUE_LINE)
    for k in range(len(pairs)):
        style.append(('LINEBELOW', (2 * k + 1, 0), (2 * k + 1, 0), 0.6, line))
    row.setStyle(TableStyle(style))
    return row


def _page1_details_block(info: dict, navy, dark, border):
    """The patient details, 7 rows in a thin box with rounded corners, as
    the heading box's; Age, Gender, DOB, Weight and Height share one, as on the
    form."""
    from reportlab.lib.units import mm
    from reportlab.platypus import Table, TableStyle
    f = _page1_patient_fields(info)
    row = _page1_detail_row
    pair, wide = _P1_PAIR_COLS_MM, _P1_WIDE_COLS_MM
    rows = [
        row([('Patient Name', f['Patient Name']), ('ID#', f['ID#'])], pair, navy, dark),
        row([('Age', f['Age']), ('Gender', f['Gender']), ('DOB', f['DOB']),
             ('Weight', f['Weight']), ('Height', f['Height'])], _P1_BODY_COLS_MM, navy, dark),
        row([('Address', f['Address'])], wide, navy, dark),
        row([('Phone', f['Phone']), ('Email', f['Email'])], pair, navy, dark),
        row([('Referring Physician', f['Referring Physician']), ('Facility', f['Facility'])], pair, navy, dark),
        row([('Supervising Physician', f['Supervising Physician']), ('Pacemaker', f['Pacemaker'])],
            pair, navy, dark),
        row([('Indications', f['Indications']), ('Medications', f['Medications'])], pair, navy, dark),
    ]
    pad = (_P1_WIDTH_MM - _P1_INNER_MM) / 2 * mm
    box = Table([[rows]], colWidths=[_P1_WIDTH_MM * mm])
    box.setStyle(TableStyle([
        ('BOX', (0, 0), (-1, -1), 0.8, border),
        ('ROUNDEDCORNERS', [_P1_RADIUS_PT] * 4),
        ('LEFTPADDING', (0, 0), (-1, -1), pad),
        ('RIGHTPADDING', (0, 0), (-1, -1), pad),
        ('TOPPADDING', (0, 0), (-1, -1), 0.5),
        ('BOTTOMPADDING', (0, 0), (-1, -1), pad),
    ]))
    return box


def _page1_header_flowables(session_dir: str, patient_info: dict, summary: dict, title: str,
                            navy, orange, dark, gray, border) -> list:
    """Page 1's top: the heading box (its orange line inside it, between the
    navy bar and the strip; until 2026-12-15 an orange rule under the box),
    the patient details. Colours are the report's own (_generate_pdf_report).
    No space after them: the next heading ("1. RECORDING SUMMARY") brings
    its own (2.5 mm on page 1). 1 mm between the two boxes (2.4 until
    2026-12-15, room for the SIGNIFICANT ECG EVENTS box)."""
    from reportlab.lib.units import mm
    from reportlab.platypus import Spacer
    duration = float((summary or {}).get('duration_sec', 0) or 0)
    start_dt, end_dt = _page1_recording_times(session_dir, duration)
    d = int(duration)
    duration_text = f"{d // 3600}h {(d % 3600) // 60}m {d % 60}s"
    return [
        _page1_heading_band(title, start_dt, end_dt, duration_text, navy, orange, gray, border),
        Spacer(1, 1.0 * mm),
        _page1_details_block(patient_info or {}, navy, dark, border),
    ]


def _page_chrome_recording_start(canvas, start_dt, x_left: float, x_right: float, y: float, navy):
    """The header line of page 2 on: "Recording Start Date: dd-mm-yyyy" in
    its left corner, "Recording Start Time: HH:MM:SS" in its right one --
    the user, 2026-12-15, in place of "HOLTER ECG | COMPREHENSIVE ANALYSIS"
    and "CONFIDENTIAL CLINICAL REPORT". Page 1 has no header line: the
    start date / time are its heading box's corners (_page1_heading_band).
    Caption grey, value bold navy, 7.5 pt as the line was; '--' when the
    start cannot be read. Returns (left text width, right text width), for
    the patient name between them (_page_chrome_patient_name)."""
    from reportlab.lib import colors
    cap_font, val_font, size = 'Helvetica-Bold', 'Helvetica-Bold', 7.5
    subtle = colors.HexColor(_P1_SUBTLE)
    date_text = start_dt.strftime(_P1_DATE_FMT) if start_dt else '--'
    time_text = start_dt.strftime('%H:%M:%S') if start_dt else '--'

    cap = 'Recording Start Date: '
    canvas.setFont(cap_font, size)
    canvas.setFillColor(subtle)
    canvas.drawString(x_left, y, cap)
    canvas.setFont(val_font, size)
    canvas.setFillColor(navy)
    canvas.drawString(x_left + canvas.stringWidth(cap, cap_font, size), y, date_text)
    left_w = canvas.stringWidth(cap, cap_font, size) + canvas.stringWidth(date_text, val_font, size)

    cap = 'Recording Start Time: '
    canvas.setFont(val_font, size)
    canvas.setFillColor(navy)
    canvas.drawRightString(x_right, y, time_text)
    canvas.setFont(cap_font, size)
    canvas.setFillColor(subtle)
    canvas.drawRightString(x_right - canvas.stringWidth(time_text, val_font, size), y, cap)
    right_w = canvas.stringWidth(cap, cap_font, size) + canvas.stringWidth(time_text, val_font, size)
    return left_w, right_w


def _page_chrome_patient_name(canvas, name: str, x_center: float, x_left: float, x_right: float,
                              y: float, navy) -> None:
    """The header line of page 2 on, in the middle between the start date /
    time corners (user, 2026-12-15): "Patient Name: <name>", centred on
    x_center (the page's middle), the same caption grey / value bold navy
    7.5 pt as the corners; the name is page 1's Patient Name
    (_page1_patient_fields), '--' without one. [x_left, x_right] is the free
    space between the corner texts: the text is kept inside it, and a name
    too long for it is cut and ends in '...'."""
    from reportlab.lib import colors
    cap_font, val_font, size = 'Helvetica-Bold', 'Helvetica-Bold', 7.5
    cap = 'Patient Name: '
    value = (name or '').strip() or '--'
    room = x_right - x_left
    cap_w = canvas.stringWidth(cap, cap_font, size)
    if cap_w + canvas.stringWidth(value, val_font, size) > room:
        while value and cap_w + canvas.stringWidth(value + '...', val_font, size) > room:
            value = value[:-1]
        value = value.rstrip() + '...'
    total = cap_w + canvas.stringWidth(value, val_font, size)
    # centred on the page (the corners differ in width), kept inside the room
    x = min(max(x_center - total / 2.0, x_left), x_right - total)
    canvas.setFont(cap_font, size)
    canvas.setFillColor(colors.HexColor(_P1_SUBTLE))
    canvas.drawString(x, y, cap)
    canvas.setFont(val_font, size)
    canvas.setFillColor(navy)
    canvas.drawString(x + cap_w, y, value)


def _generate_pdf_report(session_dir, patient_info, summary, output_path, settings_manager,
                         qtc_formula='Bazett'):
    # The sections ticked in EDIT PREVIEW (REPORT_SECTIONS): the story is
    # cut where each one starts (_section) and only those are built
    # (_report_sections_story); the QT, ECG Strips and Full
    # Disclosure pages are not even worked out when unticked
    _sections_on = load_report_sections(session_dir)
    if not _sections_on:
        raise ValueError(NO_REPORT_SECTIONS_MSG)
    _summary_on = 'summary' in _sections_on
    _findings_on = 'findings' in _sections_on
    # A page with its own heading box (the COMPREHENSIVE ECG SUMMARY page,
    # the Summary Page): page template 'First' -- its frame from
    # P1_FRAME_TOP_MM, no header line (_draw_page_chrome)
    _heading_pages_on = _summary_on or _findings_on
    # HRV from the NN intervals (panels.holter_hrv), as the HRV tab / OVERVIEW / REPLAY
    summary = _with_nn_hrv(session_dir, summary)
    from reportlab.lib.pagesizes import A4
    from reportlab.lib import colors
    from reportlab.lib.units import mm
    from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer,
                                     Table, TableStyle, Image, PageBreak,
                                     HRFlowable)
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.enums import TA_CENTER, TA_LEFT

    PAGE_W, PAGE_H = A4
    # Keep the existing orange identity, but pair it with the restrained
    # navy/blue-gray palette used by clinical monitoring reports.
    ORANGE = colors.HexColor('#E65100')
    NAVY   = colors.HexColor('#17324D')
    TEAL   = colors.HexColor('#197C86')
    DARK   = colors.HexColor('#243447')
    LIGHT  = colors.HexColor('#F8F5F0')
    PANEL  = colors.HexColor('#F7FAFC')
    GRAY   = colors.HexColor('#EEF2F5')
    BORDER = colors.HexColor('#C9D3DC')
    GREEN  = colors.HexColor('#2E7D32')
    RED    = colors.HexColor('#B71C1C')
    BLUE   = colors.HexColor('#1565C0')

    doc = SimpleDocTemplate(
        output_path,
        pagesize=A4,
        rightMargin=15*mm, leftMargin=15*mm,
        topMargin=14*mm, bottomMargin=14*mm,
        title="Comprehensive ECG Analysis Report",
    )

    # The recording's start and the patient's name, for the header line of
    # page 2 on
    _rec_start_dt, _ = _page1_recording_times(session_dir, float(summary.get('duration_sec', 0) or 0))
    _header_patient_name = _page1_patient_fields(patient_info or {})['Patient Name']

    def _draw_page_chrome(canvas, _doc):
        """Draw a quiet clinical header/footer without changing report data.
        The header line: the recording's start date / time in its
        corners (_page_chrome_recording_start; were "HOLTER ECG |
        COMPREHENSIVE ANALYSIS" and "CONFIDENTIAL CLINICAL REPORT" until
        2026-12-15) and the patient's name between them
        (_page_chrome_patient_name). A page with its own heading box has
        none: the box and the patient details carry them
        (_page1_heading_band, _page1_details_block) -- the COMPREHENSIVE ECG
        SUMMARY page and the Summary Page, laid out on page template 'First'
        (_build_with_page1_frame). Without both (unticked in EDIT PREVIEW)
        page 1 is another section's and has the header line too. The footer
        on every page. Both at the page's own size: across the width of a
        landscape ECG STRIPS page too (page template 'Landscape', a
        horizontal strip; 2026-12-18, E82)."""
        pw, ph = getattr(_doc.pageTemplate, 'pagesize', None) or (PAGE_W, PAGE_H)
        canvas.saveState()
        canvas.setStrokeColor(BORDER)
        canvas.setLineWidth(0.5)
        if not (_heading_pages_on and getattr(_doc.pageTemplate, 'id', '') == 'First'):
            canvas.line(15*mm, ph - 11*mm, pw - 15*mm, ph - 11*mm)
            left_w, right_w = _page_chrome_recording_start(canvas, _rec_start_dt, 15*mm, pw - 15*mm,
                                                           ph - 8*mm, NAVY)
            _page_chrome_patient_name(canvas, _header_patient_name, pw / 2.0,
                                      15*mm + left_w + 6*mm, pw - 15*mm - right_w - 6*mm,
                                      ph - 8*mm, NAVY)
        canvas.line(15*mm, 11*mm, pw - 15*mm, 11*mm)
        canvas.setFont('Helvetica-Bold', 7.5)
        canvas.setFillColor(colors.HexColor('#607080'))
        canvas.drawString(15*mm, 7*mm, 'For clinical review • Generated by Holter ECG Analysis')
        canvas.drawRightString(pw - 15*mm, 7*mm, f'Page {canvas.getPageNumber()}')
        canvas.restoreState()

    styles = getSampleStyleSheet()
    # Load the session-wide inputs once. Auto-segment detection and metrics
    # parsing are among the most expensive report steps; the same results are
    # consumed by the summary grid, arrhythmia table and event timeline.
    _report_metrics = load_metrics(session_dir) or []
    _report_auto_segment_events = _load_auto_segment_events(session_dir)

    title_style = ParagraphStyle('Title', parent=styles['Normal'],
                                  fontSize=18, leading=22, textColor=NAVY,
                                  fontName='Helvetica-Bold',
                                  alignment=TA_CENTER, spaceAfter=3*mm)
    h1_style = ParagraphStyle('H1', parent=styles['Normal'],
                               fontSize=12, leading=15, textColor=NAVY,
                               fontName='Helvetica-Bold',
                               spaceBefore=5*mm, spaceAfter=2*mm,
                               borderPad=(0, 0, 2, 0))
    h2_style = ParagraphStyle('H2', parent=styles['Normal'],
                               fontSize=10, leading=13, textColor=TEAL,
                               fontName='Helvetica-Bold',
                               spaceBefore=4*mm, spaceAfter=1.5*mm)
    body_style = ParagraphStyle('Body', parent=styles['Normal'],
                                 fontSize=8.6, leading=11.2, textColor=DARK, spaceAfter=0.8*mm)
    small_style = ParagraphStyle('Small', parent=styles['Normal'],
                                  fontSize=7.5, leading=10, textColor=colors.HexColor('#607080'))

    story = []
    # (REPORT_SECTIONS key, index in story) where each section starts
    _section_starts = [('summary', 0)]

    def _section(key):
        _section_starts.append((key, len(story)))

    #    PAGE 1: FINAL SUMMARY
    # Duration, name and start time: also the conclusion's and the HRV
    # pages' text below
    dur_h = int(summary.get('duration_sec', 0) // 3600)
    dur_m = int((summary.get('duration_sec', 0) % 3600) // 60)
    dur_s = int(summary.get('duration_sec', 0) % 60)
    pname = patient_info.get('name', patient_info.get('patient_name', 'Unknown'))
    
    st_time_str, end_time_str = _get_recording_start_end(session_dir, float(summary.get('duration_sec', 0)))

    # The heading band and the patient details: _page1_header_flowables
    # (2026-12-15; were the title line and a 5 x 4 Patient Name ... Phone
    # grid). The recording's start date / time: every page's header line.
    story.extend(_page1_header_flowables(session_dir, patient_info, summary,
                                         "COMPREHENSIVE HOLTER ECG SUMMARY",
                                         navy=NAVY, orange=ORANGE, dark=DARK, gray=GRAY, border=BORDER))

    # page 1's body, from here to the sign-off: one block, shrunk to fit
    # the page when it is too long (below, before the PageBreak)
    _page1_body_start = len(story)
    # Page 1's headings closer to what is around them than elsewhere (the
    # user, 2026-12-15, with a standard Holter summary page: "uper vali
    # headings and all ko thoda uper shift kr do naa taaki spacing mile"):
    # "1. RECORDING SUMMARY" 2.5 mm under the details box (h1_style: 5 mm),
    # 1 mm to its orange line (2 mm), the line 1.2 mm over "Brief Summary"
    # (2 mm); h2_page1 2.5 mm above "Brief Summary" / "Clinical Impression"
    # (h2_style: 4 mm)
    h2_page1 = ParagraphStyle('H2Page1', parent=h2_style, spaceBefore=2.5*mm)
    story.append(Paragraph("1. RECORDING SUMMARY", ParagraphStyle('H1Page1', parent=h1_style,
                                                                   spaceBefore=2.5*mm, spaceAfter=1*mm)))
    story.append(HRFlowable(width="100%", thickness=1, color=ORANGE, spaceAfter=1.2*mm))

    # ------------------------------------------------------------------
    # Six-panel clinical summary grid (Brief Summary / Heart Rate / AFib-
    # Flutter / VE & Rhythm / SVE & Rhythm / HRV). Purely additive: sits
    # above the existing Parameter/Value table below and doesn't change it.
    # Loads its own beats/RR intervals locally so it doesn't depend on
    # anything computed later in this function.
    # ------------------------------------------------------------------
    try:
        from .hrv_metrics import compute_hrv_summary
        from .holter_summary_calc import label_beat_sequences

        _grid_metrics = _report_metrics
        _grid_beats = []
        _grid_rr_ms = []
        for _m in _grid_metrics:
            for _b in (_m.get('all_beats') or []):
                if isinstance(_b, dict):
                    _grid_beats.append(dict(_b))
            for _rr in (_m.get('rr_intervals_list') or []):
                try:
                    _rr_f = float(_rr)
                    if _rr_f > 200:
                        _grid_rr_ms.append(_rr_f)
                except (TypeError, ValueError):
                    pass
        # VE / SVE patterns from ectopic_beats_detector (every beat, labelled
        # from the signal; computed here when not cached); the live labels
        # above only when the recording file cannot be read.
        _grid_beats_from_detector = False
        _ectopic_raw = []        # the detector's own beats (R-on-T index, coupling, QT)
        _grid_segments = []
        try:
            from .ectopic_beats_detector import detect_ectopic_beats
            from .file_format import ECGHFileReader
            _ecgh = os.path.join(session_dir, 'recording.ecgh')
            if os.path.exists(_ecgh):
                _rd = ECGHFileReader(_ecgh)
                try:
                    # with the doctor's beat labels (beat_label_edits)
                    from .beat_label_edits import apply_beat_edits
                    _ectopic_raw = apply_beat_edits(detect_ectopic_beats(_rd), session_dir)
                    _grid_beats_from_detector = True
                    # the auto segments that detection ran with (cached by it),
                    # whether or not "Auto Arrhythmia Detection" was clicked:
                    # the HR / RR below must leave noise out either way
                    from .auto_segment_arrthymia_detection import get_cached_detection
                    from .auto_segment_edits import apply_edits_to_segments
                    _grid_segments = apply_edits_to_segments(get_cached_detection(_ecgh), session_dir) or []
                finally:
                    try:
                        _rd.close()
                    except Exception:
                        pass
        except Exception as _e:
            print(f"[HolterReport] ectopic beats unavailable, live labels used: {_e}")
        # The beats every VE / SVE count, pattern, run and pause below is read
        # from, and the hourly statistics sheet's (report_count_beats; the
        # REPORT TABLE tab counts the same -- report_table_rows): the
        # detector's beats with the report's labels (_grid_beats) and the
        # ones the V / S patterns are read from (_seq_beats); the live labels
        # (_grid_beats above) only when the recording file cannot be read.
        _counted = report_count_beats(_ectopic_raw if _grid_beats_from_detector else None,
                                      _grid_segments, _grid_beats)
        _grid_beats, _seq_beats = _counted['beats'], _counted['seq']
        _escape_summary = _counted['escape']
        # index of each beat in _grid_beats: two beats of a run next to each
        # other there have an RR of the run (none across a bridged stretch)
        _grid_pos = {id(_b): _k for _k, _b in enumerate(_grid_beats)}

        # The whole-recording detector is the same beat source used by Full
        # Disclosure, so use its count as the report denominator -- without
        # the X / U / VFib ones (relabelled 'Q' above; as OVERVIEW's Total).
        _report_total_beats = (sum(1 for _b in _grid_beats if _b.get('label') != 'Q')
                               if _grid_beats_from_detector else len(_grid_beats))

        # Couplet (2) / Triplet (3) / Quadruplet (4) / Run (5+ consecutive,
        # label_beat_sequences) are counted once per episode, on its first
        # beat -- was once per beat, so one 18-beat run read "VT run: 18".
        # Single / Bigeminy / Trigeminy (+ Quadrigeminy) count ectopic beats.
        _pattern_keys = {'single': 0, 'couplet': 0, 'triplet': 0, 'quadruplet': 0,
                         'bigeminy': 0, 'trigeminy': 0, 'run': 0}
        _ve_patterns = dict(_pattern_keys)
        _sve_patterns = dict(_pattern_keys)
        _ve_total = _sve_total = 0
        _ve_runs = []        # (beats, first beat s, mean RR s) of every fast part of a 3+ V stretch
        _sve_runs = []       # the same of the S stretches
        _prev_code = None
        # _seq_beats: a bridged unreadable stretch does not end an episode
        for _i, _b in enumerate(_seq_beats):
            code = _b.get('short_code', '')
            first_of_episode = code != _prev_code
            _prev_code = code
            if code not in ('V', 'S'):
                continue
            bucket = _ve_patterns if code == 'V' else _sve_patterns
            if code == 'V':
                _ve_total += 1
            else:
                _sve_total += 1
            # every LONGEST_RUN_MIN_BEATS+ stretch (triplet, quadruplet, run)
            # for the Longest V / SV run below: its beats are this one and
            # the run_length - 1 after it (label_beat_sequences ran on this
            # same list), cut where it slows to under LONGEST_RUN_MIN_BPM
            # (fast_run_parts; its RRs only between two beats next to each
            # other in _grid_beats, not across a bridged unreadable stretch)
            _n = int(_b.get('run_length', 0) or 0)
            if first_of_episode and _n >= LONGEST_RUN_MIN_BEATS:
                (_ve_runs if code == 'V' else _sve_runs).extend(
                    fast_run_parts(_seq_beats[_i:_i + _n], _grid_pos))
            pl = str(_b.get('rhythm_pattern', '') or '').lower()
            if 'run' in pl:
                if first_of_episode:
                    bucket['run'] += 1
            elif 'quadrigeminy' in pl or 'trigeminy' in pl:
                bucket['trigeminy'] += 1
            elif 'bigeminy' in pl:
                bucket['bigeminy'] += 1
            elif 'couplet' in pl:
                bucket['couplet'] += 1 if first_of_episode else 0
            elif 'triplet' in pl:
                bucket['triplet'] += 1 if first_of_episode else 0
            elif 'quadruplet' in pl:
                bucket['quadruplet'] += 1 if first_of_episode else 0
            else:
                bucket['single'] += 1

        # Longest V / SV run, as a clinical Holter reports its longest VT /
        # SVT run: LONGEST_RUN_MIN_BEATS+ V (S) beats in a row faster than
        # LONGEST_RUN_MIN_BPM -- triplets and quadruplets too, a slower
        # stretch not (for V an idioventricular rhythm) -- with its beats,
        # rate and the time it started (the VE / SVE boxes). A stretch that
        # slows to under LONGEST_RUN_MIN_BPM is cut there (fast_run_parts):
        # its fast part is the run. The longest by beats, the first of equal
        # ones; the rate 60 / the mean of the run's own RRs in s (the
        # coupling RR into its first beat left out; with no bridged stretch
        # 60 x (beats - 1) / (last beat - first beat)). A run through a
        # bridged unreadable stretch (bridged_unreadable_beats) is one, its
        # readable beats counted. Was the longest 5+ "PVC / PAC Run" at any
        # rate, its beat count only: a 160 bpm PVC triplet gave 0
        # (2026-11-02 10:58:29); then the whole stretch's mean rate, so the
        # VT 17:59:43 of 2026-10-31_17-55-39 (12 beats at 125 bpm, then 80
        # bpm: 45 at 99) gave none. The run counts ("PVC run" / "PAC run",
        # 5+) are as before, but for the bridged stretches.
        def _longest_run(runs):
            best = None
            for _n, _t0, _mean_rr in runs:
                _bpm = (60.0 / _mean_rr) if _mean_rr > 0 else 0.0
                if (_n >= LONGEST_RUN_MIN_BEATS and _bpm > LONGEST_RUN_MIN_BPM
                        and (best is None or _n > best[0])):
                    best = (_n, _bpm, _t0)
            return best

        _longest_ve = _longest_run(_ve_runs)        # (beats, bpm, first beat s) or None
        _longest_sve = _longest_run(_sve_runs)
        # R-on-T PVCs (ectopic_beats_detector.mark_r_on_t), for the VE box,
        # the Brief Summary and the R-on-T section after the QT page
        _r_on_t_beats = [b for b in _ectopic_raw if b.get('r_on_t')]

        # Paced beats (the PVC / PAC detector's, with their 'pace'): count,
        # kinds and the pacing rate -- paced_stats (above), which OVERVIEW /
        # REPLAY show too (the rate is the pacing interval only).
        _paced = paced_stats(_grid_beats)
        _paced_total = _paced['total']
        _paced_by_kind = _paced['by_kind']
        _paced_rates_bpm = _paced['rates_bpm']

        def _grid_pct(part, total):
            return f"{(100.0 * part / total):.1f}%" if total else "0.0%"

        def _grid_pct_text(part, total):
            return f"{(100.0 * part / total):.0f}%" if total else "0%"

        # HRV from the NN intervals (panels.holter_hrv, via _with_nn_hrv above); the
        # live worker's RRs only when the beats are not saved
        if summary.get('hrv_source') == 'nn':
            _hrv = {'sdnn': summary.get('sdnn', 0), 'rmssd': summary.get('rmssd', 0),
                    'pnn50': summary.get('pnn50', 0), 'triangular_index': summary.get('triidx', 0),
                    'vlf': summary.get('vlf_power', 0), 'lf': summary.get('lf_power', 0),
                    'hf': summary.get('hf_power', 0), 'lf_hf_ratio': summary.get('lf_hf_ratio', 0)}
        else:
            _hrv = compute_hrv_summary(_grid_rr_ms) if _grid_rr_ms else {}
        _nn_units = summary.get('hrv_source') == 'nn'

        # AF / Flutter: every AF / Flutter episode (af_episodes: the auto
        # segments -- read without the "Auto Arrhythmia Detection" button
        # since 2026-12-30 -- and the ones marked by hand), numbers by
        # af_summary: the same as AF ANALYSIS, OVERVIEW / REPLAY and the
        # findings page; "-" without an episode.
        _auto_segment_events_all = _report_auto_segment_events
        _rec_dur_sec = float(summary.get('duration_sec', 0.0) or 0.0)
        _afib_events = af_episodes(session_dir, _auto_segment_events_all)
        _afib = af_summary(_afib_events, _rec_dur_sec)
        _afib_total_sec, _afib_longest_sec, _afib_burden_pct = _afib['total_sec'], _afib['longest_sec'], _afib['pct']

        # AV block episode counts, same auto-segment source as AFib/Flutter
        # above (auto_segment_arrthymia_detection.py labels 2nd-degree block
        # as "... (Mobitz I)" or "... (Mobitz II)").
        _av_block_2_1_count = sum(
            1 for e in _auto_segment_events_all
            if str(e.get('label', '')).lower() == 'second-degree av block (mobitz i)'
        )
        _av_block_2_2_count = sum(
            1 for e in _auto_segment_events_all
            if str(e.get('label', '')).lower() == 'second-degree av block (mobitz ii)'
        )
        # 2:1 block can't be graded type I or II (no PR trend): its own row.
        _av_block_2to1_count = sum(
            1 for e in _auto_segment_events_all
            if str(e.get('label', '')).lower() == 'second-degree av block (2:1)'
        )
        _av_block_3_count = sum(
            1 for e in _auto_segment_events_all
            if ('third' in str(e.get('label', '')).lower() or '3rd' in str(e.get('label', '')).lower())
            and 'av block' in str(e.get('label', '')).lower()
        )

        def _grid_hms(sec):
            sec = max(0, int(sec))
            h, rem = divmod(sec, 3600)
            m, s = divmod(rem, 60)
            return f"{h:02d}:{m:02d}:{s:02d}"

        def _grid_wallclock(sec):
            """DD-MM HH:MM:SS using the recording's real start time, same
            source _format_system_time reads; falls back to elapsed
            HH:MM:SS if the index file isn't available."""
            try:
                idx_path = os.path.join(session_dir, 'recording_index.json')
                if os.path.exists(idx_path):
                    with open(idx_path, 'r') as f:
                        start_time = json.load(f).get('start_time')
                    if start_time:
                        return datetime.fromtimestamp(float(start_time) + sec).strftime('%d-%m %H:%M:%S')
            except Exception:
                pass
            return _grid_hms(sec)

        # Longest RR Interval: the longest gap between two consecutive beats
        # of the recording -- one of the RR numbers the Full Disclosure strip
        # prints under each beat pair -- at the time of the beat it starts
        # from. Taken from the PVC / PAC detector's beats above (every beat of
        # the recording; on 2026-11-06_15-18-05 the same 134 beats and the
        # same longest RR, 1000 ms from 15:18:06.81, as the Full Disclosure
        # strip's own beat times). A gap that touches an Unidentified or a
        # Ventricular Fibrillation stretch is left out: there is no QRS to
        # read there (seen: 1.55 s from the last sinus beat to the first
        # fibrillation wave at a VFib onset, 2026-10-05_17-14-16 17:15:57).
        # Equal RRs (to the 10 ms shown) give the first one. Was: the live
        # 5 s chunks' own longest RR at the chunk's start time -- a beat the
        # live pass missed joined two RRs into "1.75s At 11-06 15:19:00", an
        # RR the recording does not have, and the time was the chunk's, not
        # the interval's. The live value stays the fallback when the
        # detector could not run.
        _longest_rr_ms, _longest_rr_t = 0.0, 0.0
        _report_pauses = int(summary.get('pauses', 0) or 0)   # the live tally only without the detector
        _report_pause_list = None     # [(s, RR s)] below; the hourly table (page 2) counts the same pauses
        if _grid_beats_from_detector and len(_grid_beats) >= 2:
            # Unidentified / VFib stretches from the detection the beats came
            # from (_grid_segments; _report_auto_segment_events without it --
            # both read without the "Auto Arrhythmia Detection" button since
            # 2026-12-30; seen: a 4.51 s "RR" across a noise stretch on
            # 2026-10-29_16-36-56 when only the button's segments were read)
            _no_qrs = []
            for _e in (_grid_segments or _report_auto_segment_events):
                if str(_e.get('label', '')) in ('Unidentified', 'Ventricular Fibrillation'):
                    try:
                        _no_qrs.append((float(_e.get('start_sec', 0.0) or 0.0), float(_e.get('end_sec', 0.0) or 0.0)))
                    except (TypeError, ValueError):
                        pass
            # longest_rr (above; OVERVIEW / REPLAY show the same): 10 ms
            # steps as shown, the first of equal ones
            _longest_rr_ms, _longest_rr_t = longest_rr(
                [float(_b.get('timestamp', 0.0) or 0.0) for _b in _grid_beats], _no_qrs)
            # pauses >= 2.0 s from the same beats (pause_list; OVERVIEW /
            # REPLAY show the same, and the hourly table on page 2 puts each
            # in the hour of its first beat); was the live 5 s chunks' tally
            _report_pause_list = pause_list(
                [float(_b.get('timestamp', 0.0) or 0.0) for _b in _grid_beats], _no_qrs)
            _report_pauses = len(_report_pause_list)
        # Heart Rate panel: the PVC / PAC detector's beats with their own
        # labels (_ectopic_raw, the doctor's included; not _grid_beats, whose
        # beats under an Artifact label are 'Q' here), as OVERVIEW / REPLAY
        # (recording_stats) -- hr_beat_pairs, _hr_min_avg_max:
        #   Min / Max -- the slowest / fastest mean RR of HR_AVG_BEATS beats
        #     in a row, at the first stretch that has it (10 ms steps).
        #   Avg -- the pairs counted / the time they span.
        # Pairs with an unreadable 'Q' beat or touching VFib, Asystole or
        # Unidentified (noise: no QRS to read) are left out.
        # Was (until 2026-12-09, E58): the Full Disclosure strip's own beats
        # (_full_disclosure_beat_times), one RR each -- Lead I's big artifact
        # waves read as beats every 0.22 s gave "Max 273 @ 16:39:52" on
        # 2026-10-29_16-36-56 (the rhythm ~70 there). Before that: the
        # detector's N-N pairs, one RR each -- "Max 294 @ 16:22:50" on
        # 2026-11-12_16-19-27 (a beat put in the wrong place; a steady 150
        # there); and the live 5 s chunks' mean HR.
        # The Full Disclosure beats only when the detector's cannot be read.
        _hr_skip_spans = []
        for _e in (_grid_segments or _report_auto_segment_events):
            if str(_e.get('label', '')) in ('Unidentified', 'Ventricular Fibrillation'):
                try:
                    _hr_skip_spans.append((float(_e.get('start_sec', 0.0) or 0.0), float(_e.get('end_sec', 0.0) or 0.0)))
                except (TypeError, ValueError):
                    pass
        for _e in _load_asystole_events(session_dir):
            try:
                _hr_skip_spans.append((float(_e.get('start_sec', 0.0) or 0.0), float(_e.get('end_sec', 0.0) or 0.0)))
            except (TypeError, ValueError):
                pass
        if _ectopic_raw:
            _hr_beats = _ectopic_raw
        else:
            _hr_beats = [{'timestamp': _t, 'label': 'N'}
                         for _t in (_full_disclosure_beat_times(session_dir) or [])]
        _report_hr = _hr_min_avg_max(hr_beat_pairs(_hr_beats, _hr_skip_spans))
        # HR of each PVC / PAC (60 / the RR that ends on it: the rate it came
        # at), for the VE / SVE rows of the statistics overview -- from the
        # PVC / PAC detector, the only source that says which beat is one
        _ectopic_hr = None
        if _grid_beats_from_detector and len(_grid_beats) >= 2:
            _beats_lab = sorted(((float(_b.get('timestamp', 0.0) or 0.0), str(_b.get('label', 'N')))
                                 for _b in _grid_beats), key=lambda x: x[0])
            _ectopic_hr = {'V': [], 'S': []}
            for (_t0, _l0), (_t1, _l1) in zip(_beats_lab, _beats_lab[1:]):
                if _t1 <= _t0 or any(_s < _t1 and _t0 < _e for _s, _e in _hr_skip_spans):
                    continue
                if _l0 == 'Q' or _l1 == 'Q':
                    continue
                if _l1 in _ectopic_hr:
                    _ectopic_hr[_l1].append(60.0 / (_t1 - _t0))

        if _longest_rr_ms <= 0.0:
            _longest_rr_chunk = max(_grid_metrics, key=lambda m: float(m.get('longest_rr', 0) or 0), default={})
            _longest_rr_ms = float(_longest_rr_chunk.get('longest_rr', 0) or 0) or float(summary.get('longest_rr_ms', 0) or 0)
            _longest_rr_t = float(_longest_rr_chunk.get('t', 0.0) or 0.0)
        _longest_rr_str = f"{_longest_rr_ms/1000:.2f}s At {_grid_wallclock(_longest_rr_t)}"

        # Brief Summary as prose, not a table cell -- the same numbers the
        # grid panel below used to show for this, pulled into one sentence.
        story.append(Paragraph("Brief Summary", h2_page1))
        # none found: "not detected" once the detection ran (auto_segments_read),
        # "not assessed" only when it could not be read
        _afib_sentence = (
            f"The atrial fibrillation/flutter burden was <b>{_afib_burden_pct:.2f}%</b> of the recording."
            if _afib_events else
            "No atrial fibrillation/flutter was detected." if auto_segments_read(session_dir) else
            "Atrial fibrillation/flutter burden was not assessed for this recording."
        )
        # Paced beats, only when there are any: count, share of all beats
        # and what was paced
        _paced_sentence = ""
        if _paced_total:
            _paced_kinds = [name for key, name in (('A', 'atrial'), ('V', 'ventricular'), ('AV', 'AV sequential'))
                            if _paced_by_kind[key]]
            _paced_sentence = (
                f" Paced beats: <b>{_paced_total:,}</b> ({_grid_pct_text(_paced_total, _report_total_beats)})"
                + (f" ({', '.join(_paced_kinds)})." if _paced_kinds else ".")
            )
        _brief_summary_text = (
            # total beats: the detector's count, as the VE / SVE beside it and
            # page 2 (was the live 5 s chunks' tally: 120 beside 134)
            f"This recording captured a total of "
            f"<b>{(_report_total_beats if _grid_beats_from_detector else summary.get('total_beats', 0)):,}</b> beats, "
            f"including <b>{_ve_total}</b> ventricular ectopic (VE) beat{'s' if _ve_total != 1 else ''}"
            f"{f' (<b>{len(_r_on_t_beats)}</b> R-on-T)' if _r_on_t_beats else ''} and "
            f"<b>{_sve_total}</b> supraventricular ectopic (SVE) beat{'s' if _sve_total != 1 else ''}. "
            f"{_afib_sentence}{_paced_sentence}"
        )
        story.append(Paragraph(_brief_summary_text, body_style))
        story.append(Spacer(1, 1.5*mm))    # 3 mm until 2026-12-15 (page 1 room)

        # Made larger per request -- bigger title/body text, more padding,
        # and 2 wide columns instead of 3 narrower ones (Brief Summary above
        # is no longer a panel here, so there are 5 panels left; Heart Rate
        # Variability spans the full width on its own row -- 8 lines, the
        # longest box, until 2026-12-15; its 8 figures in 4 columns since).
        # title space after 1.5 pt (was 3) and body leading 10.2 pt (was
        # 11.2), same font sizes: room on page 1 for the SIGNIFICANT ECG
        # EVENTS box under the grid (2026-12-15)
        grid_title_style = ParagraphStyle('GridTitle', parent=styles['Normal'], fontSize=10.2,
                                           textColor=TEAL, alignment=TA_CENTER, fontName='Helvetica-Bold',
                                           spaceAfter=1.5)
        grid_body_style = ParagraphStyle('GridBody', parent=styles['Normal'], fontSize=8.5,
                                          leading=10.2, textColor=DARK)

        # cell padding (pt): 4, was 6 -- with the SIGNIFICANT ECG EVENTS box
        # under the grid (2026-12-15) page 1 had to give up room
        _grid_pad = 4

        def _grid_panel(title, rows):
            lines = "<br/>".join(f"<b>{k}:</b> {v}" for k, v in rows)
            return [Paragraph(title, grid_title_style), Paragraph(lines, grid_body_style)]

        def _grid_panel_columns(title, rows, n_cols, width):
            # `rows` in n_cols equal columns, filled line by line, in a box
            # `width` wide (its padding included): the HRV box's 8 figures
            # on 2 lines, not 8 (2026-12-15, for the SIGNIFICANT ECG EVENTS
            # box under the grid; page 1 stays one page)
            items = [Paragraph(f"<b>{k}:</b> {v}", grid_body_style) for k, v in rows]
            lines = [items[i:i + n_cols] for i in range(0, len(items), n_cols)]
            lines[-1] += [''] * (n_cols - len(lines[-1]))
            inner = Table(lines, colWidths=[(width - 2 * _grid_pad) / n_cols] * n_cols)
            inner.setStyle(TableStyle([
                ('PADDING', (0, 0), (-1, -1), 0),
                ('VALIGN', (0, 0), (-1, -1), 'TOP'),
            ]))
            return [Paragraph(title, grid_title_style), inner]

        def _longest_run_text(longest):
            # "49 beats, 158 bpm @ 11-28 15:08:13" (the time as Max / Min HR
            # above); "0" when there is no V / SV run (_longest_run). One row
            # at the largest numbers too ("9999 beats, 300 bpm @ ..." 79 mm
            # of 87; of 83 in the 87 mm columns before 2026-12-15).
            if not longest:
                return "0"
            _n, _bpm, _t0 = longest
            return f"{_n} beats, {_bpm:.0f} bpm @ {_grid_wallclock(_t0)}"

        if _report_hr:
            _hr_rows = [
                ("Avg", f"{_report_hr['avg']:.0f}"),
                ("Max", f"{_report_hr['max']:.0f} @ {_grid_wallclock(_report_hr['max_t'])}"),
                ("Min", f"{_report_hr['min']:.0f} @ {_grid_wallclock(_report_hr['min_t'])}"),
            ]
        else:
            _hr_rows = [
                ("Avg", f"{summary.get('avg_hr', 0):.0f}"),
                ("Max", f"{summary.get('max_hr', 0):.0f} @ {summary.get('max_hr_time', '-')}"),
                ("Min", f"{summary.get('min_hr', 0):.0f} @ {summary.get('min_hr_time', '-')}"),
            ]
        hr_panel = _grid_panel("Heart Rate (bpm)", _hr_rows + [
            ("Longest RR Interval", _longest_rr_str),
            # pause_list counts R-R >= PAUSE_SEC; was labelled ">2.0s" (2026-12-29,
            # E99 (10)). ">=" in ASCII: Helvetica has no "\u2265" glyph.
            (f"Pause (&gt;={PAUSE_SEC:.1f}s)", str(_report_pauses)),
        ])
        afib_panel = _grid_panel("Atrial Fibrillation/Flutter", [
            ("Total Event", str(len(_afib_events))),
            ("Burden (Hour)", f"{_afib_total_sec/3600:.2f}" if _afib_events else "-"),
            ("Burden (%)", f"{_afib_burden_pct:.2f}%" if _afib_events else "-"),
            ("Longest", _grid_hms(_afib_longest_sec) if _afib_events else "-"),
        ])
        ve_panel = _grid_panel("VE and Rhythm", [
            ("Single", f"{_ve_patterns['single']} ({_grid_pct(_ve_patterns['single'], _ve_total)})"),
            ("Couplet", str(_ve_patterns['couplet'])),
            # one line, not two: with two rows the panel grew enough to push
            # page 1's last Clinical Impression line onto page 2
            ("Triplet / Quadruplet", f"{_ve_patterns['triplet']} / {_ve_patterns['quadruplet']}"),
            # Bigeminy and Trigeminy on one line (as Triplet / Quadruplet),
            # so the run count and the longest run can have a row each and
            # the box keeps its 8 lines: the longest run's beats, rate and
            # time do not fit one row with the count. Was "PVC run / Longest:
            # 5 / 49" on one row; with one line more the signature box went
            # to page 2 (2026-11-04 16:05:39, 2-line arrhythmia list)
            ("Bigeminy / Trigeminy", f"{_ve_patterns['bigeminy']} / {_ve_patterns['trigeminy']}"),
            ("PVC run", str(_ve_patterns['run'])),
            ("Ventricular escape", str(_escape_summary.get('ventricular_escape', 0))),
            ("Ventricular escape rhythm", str(_escape_summary.get('ventricular_escape_rhythm', 0))),
            # the clinical longest VT run (3+ V beats > 100 bpm), not the
            # longest of the 5+ "PVC run"s above -- _longest_run
            ("Longest V run", _longest_run_text(_longest_ve)),
            ("R-on-T PVC", str(len(_r_on_t_beats))),
            ("Total VE", str(_ve_total)),
        ])
        sve_panel = _grid_panel("SVE and Rhythm", [
            ("Single", f"{_sve_patterns['single']} ({_grid_pct(_sve_patterns['single'], _sve_total)})"),
            ("Couplet", str(_sve_patterns['couplet'])),
            # one line, not two: with two rows the panel grew enough to push
            # page 1's last Clinical Impression line onto page 2
            ("Triplet / Quadruplet", f"{_sve_patterns['triplet']} / {_sve_patterns['quadruplet']}"),
            ("Bigeminy / Trigeminy", f"{_sve_patterns['bigeminy']} / {_sve_patterns['trigeminy']}"),   # as the VE box
            ("PAC run", str(_sve_patterns['run'])),
            ("Atrial escape", str(_escape_summary.get('atrial_escape', 0))),
            ("Atrial escape rhythm", str(_escape_summary.get('atrial_escape_rhythm', 0))),
            ("Junctional premature", str(_escape_summary.get('junctional_premature', 0))),
            ("Junctional escape", str(_escape_summary.get('junctional_escape', 0))),
            ("Junctional escape rhythm", str(_escape_summary.get('junctional_escape_rhythm', 0))),
            ("Longest SV run", _longest_run_text(_longest_sve)),     # 3+ S beats > 100 bpm
            ("Total SVE", str(_sve_total)),
        ])
        # 4 columns: the time-domain figures on the first line, the
        # frequency-domain ones on the second (_grid_panel_columns)
        hrv_panel = _grid_panel_columns("Heart Rate Variability", [
            ("SDNN (ms)", f"{_hrv.get('sdnn', 0):.1f}" if _hrv else "-"),
            ("rMSSD (ms)", f"{_hrv.get('rmssd', 0):.1f}" if _hrv else "-"),
            ("pNN50 (%)", f"{_hrv.get('pnn50', 0):.2f}" if _hrv else "-"),
            ("Triangular Index", f"{_hrv.get('triangular_index', 0):.2f}" if _hrv else "-"),
            # the NN band powers in ms^2 (1 decimal); the live worker's are
            # seconds^2 (e.g. LF 0.022: 3 decimals, 1 showed them as 0.0)
            # "--" when the frequency domain could not be worked out (_fd_invalid)
            ("VLF (ms\u00b2)" if _nn_units else "VLF", "--" if _fd_invalid(summary) else
             f"{_hrv.get('vlf', 0):{'.1f' if _nn_units else '.3f'}}" if _hrv else "-"),
            ("LF (ms\u00b2)" if _nn_units else "LF", "--" if _fd_invalid(summary) else
             f"{_hrv.get('lf', 0):{'.1f' if _nn_units else '.3f'}}" if _hrv else "-"),
            ("HF (ms\u00b2)" if _nn_units else "HF", "--" if _fd_invalid(summary) else
             f"{_hrv.get('hf', 0):{'.1f' if _nn_units else '.3f'}}" if _hrv else "-"),
            ("LF/HF", "--" if _fd_invalid(summary) else f"{_hrv.get('lf_hf_ratio', 0):.3f}" if _hrv else "-"),
        ], 4, 180*mm)
        # four rows, as before (one more would push page 1's last Clinical
        # Impression line onto page 2): Total with the Paced %, the paced
        # kinds on one row, Max / Min on one row
        paced_panel = _grid_panel("Paced", [
            ("Total (Paced %)", f"{_paced_total} ({_grid_pct(_paced_total, _report_total_beats)})"),
            ("Atrial / Ventricular / AV seq.",
             f"{_paced_by_kind['A']} / {_paced_by_kind['V']} / {_paced_by_kind['AV']}"),
            ("Max / Min paced rate",
             f"{max(_paced_rates_bpm):.0f} / {min(_paced_rates_bpm):.0f} bpm" if _paced_rates_bpm else "-"),
            ("Ave paced rate", f"{sum(_paced_rates_bpm)/len(_paced_rates_bpm):.0f} bpm" if _paced_rates_bpm else "-"),
        ])
        others_panel = _grid_panel("Others", [
            ("2nd deg. AV block type I", str(_av_block_2_1_count) if _auto_segment_events_all else "-"),
            ("2nd deg. AV block type II", str(_av_block_2_2_count) if _auto_segment_events_all else "-"),
            ("2nd deg. AV block 2:1", str(_av_block_2to1_count) if _auto_segment_events_all else "-"),
            ("3rd deg. AV block", str(_av_block_3_count) if _auto_segment_events_all else "-"),
        ])

        grid_table = Table(
            [[hr_panel, afib_panel],
             [ve_panel, sve_panel],
             [hrv_panel, ''],
             [paced_panel, others_panel]],
            # 2 x 90 mm (was 2 x 87, until 2026-12-15): as wide as the heading
            # box and the patient details above, the SIGNIFICANT ECG EVENTS
            # box and the sign-off below (P1_EV_WIDTH_MM, _P1_WIDTH_MM)
            colWidths=[90*mm, 90*mm],
        )
        grid_table.setStyle(TableStyle([
            ('GRID', (0, 0), (-1, -1), 0.6, BORDER),
            ('VALIGN', (0, 0), (-1, -1), 'TOP'),
            ('PADDING', (0, 0), (-1, -1), _grid_pad),
            ('BACKGROUND', (0, 0), (-1, -1), PANEL),
            ('SPAN', (0, 2), (1, 2)),
        ]))
        story.append(grid_table)
        # SIGNIFICANT ECG EVENTS (the user, 2026-12-15): the events of the
        # boxes above as strips, and the HRV spectrum / R-R histogram, right
        # under the grid (its title in a band as the grid's box titles),
        # above the Clinical Impression -- _page1_events_flowables
        story.extend(_page1_events_flowables(
            session_dir,
            beats=_grid_beats if _grid_beats_from_detector else [],
            raw_beats=_ectopic_raw, hr=_report_hr,
            longest_rr=(_longest_rr_ms, _longest_rr_t), longest_v=_longest_ve,
            wallclock=_grid_wallclock, navy=NAVY, dark=DARK, border=BORDER, background=colors.white,
            title_colour=TEAL, band=PANEL))
        # no 4 mm Spacer here any more (2026-12-15): the Clinical Impression
        # heading's own 4 mm above it is the gap, as above every heading
    except Exception as _grid_err:
        print(f"[HolterReport] Could not build the summary grid panel: {_grid_err}")

    # Parameter/Value table removed per request -- its numbers are now
    # covered by the summary grid above (Brief Summary text + the 5-panel
    # grid). avg_hr/min_hr/max_hr are kept as plain variables since they
    # still feed the Clinical Impression paragraph below.
    avg_hr = summary.get('avg_hr', 0)
    max_hr = summary.get('max_hr', 0)
    min_hr = summary.get('min_hr', 0)
    # the Heart Rate panel's HR (see _report_hr in the grid above: the
    # detector's beats), so the Clinical Impression and page 2 say what the
    # Heart Rate panel says
    _report_hr = locals().get('_report_hr')
    if _report_hr:
        avg_hr, max_hr, min_hr = _report_hr['avg'], _report_hr['max'], _report_hr['min']

    # -------------------------------------------------------------------------
    # Compute Arrhythmias (combining auto detection with exact manual markings)
    # -------------------------------------------------------------------------
    manual_beats = []
    manual_beats_path = os.path.join(session_dir, 'manual_beats.json')
    if os.path.exists(manual_beats_path):
        try:
            with open(manual_beats_path, 'r') as _mb_f:
                manual_beats = json.load(_mb_f)
            print(f"[HolterReport] Loaded {len(manual_beats)} manual beats for arrhythmia summary")
        except Exception as _mb_e:
            print(f"[HolterReport] Could not load manual beats for arrhythmia summary: {_mb_e}")

    manual_segments = []
    manual_segments_path = os.path.join(session_dir, 'manual_segments.json')
    if os.path.exists(manual_segments_path):
        try:
            with open(manual_segments_path, 'r') as _ms_f:
                manual_segments = json.load(_ms_f)
            print(f"[HolterReport] Loaded {len(manual_segments)} manual segments for arrhythmia summary")
        except Exception as _ms_e:
            print(f"[HolterReport] Could not load manual segments for arrhythmia summary: {_ms_e}")

    # Count manual markings by label type
    manual_arrhy_counts = {}
    for mb in manual_beats:
        if not (mb.get('is_manual', False) or (mb.get('marking_mode') is not None) or (mb.get('batch_id') is not None)):
            continue
        lbl = mb.get('label', 'N')
        short_code = lbl
        if '(' in lbl and ')' in lbl:
            short_code = lbl.split('(')[1].split(')')[0]
        if short_code != 'N':
            manual_arrhy_counts[lbl] = manual_arrhy_counts.get(lbl, 0) + 1

    for seg in manual_segments:
        lbl = seg.get('label', 'Unknown')
        manual_arrhy_counts[lbl] = manual_arrhy_counts.get(lbl, 0) + 1

    auto_segment_events = _report_auto_segment_events
    auto_segment_counts = {}
    auto_segment_times = {}
    for event in auto_segment_events:
        label = str(event.get('label', 'Unknown'))
        auto_segment_counts[label] = auto_segment_counts.get(label, 0) + 1
        s_t = float(event.get('start_sec', event.get('timestamp', 0.0)) or 0.0)
        e_t = float(event.get('end_sec', event.get('end_timestamp', s_t)) or s_t)
        s_str = _format_system_time(session_dir, s_t)
        e_str = _format_system_time(session_dir, e_t)
        if e_t > s_t + 0.5:
            auto_segment_times.setdefault(label, []).append(f"{s_str} - {e_str}")
        else:
            auto_segment_times.setdefault(label, []).append(s_str)

    # Merge auto-detected and manual arrhythmia counts
    arrhy_counts = summary.get('arrhythmia_counts', {})
    combined_arrhy_counts = {}
    for label, count in arrhy_counts.items():
        if label not in auto_segment_counts and not _detector_owns_label(label):
            combined_arrhy_counts[label] = count
    for label, count in auto_segment_counts.items():
        combined_arrhy_counts[label] = count
    for label, count in manual_arrhy_counts.items():
        combined_arrhy_counts[label] = combined_arrhy_counts.get(label, 0) + count

    # Filter out noise/conduction terms
    excluded_summary_terms = (
        'long qt',
        'prolonged qt',
        'wide qrs',
        'premature ventricular contraction',
        'pvc',
        'second-degree',
        'second degree',
        'third-degree',
        'third degree',
        # Ventricular Tachycardia is intentionally never reported here --
        # auto_segment_arrthymia_detection.py's own VFib rule folds any
        # window chaotic enough to be VT into Ventricular Fibrillation by
        # design (see that module's own comment on the point), so this
        # detector never produces a "Ventricular Tachycardia" auto segment
        # with real timing of its own. Without this exclusion, the summary
        # fell back to the recording's separate, older stored real-time-
        # pipeline tally for that same label (arrhy_counts further above,
        # from `summary['arrhythmia_counts']`) purely because it wasn't in
        # auto_segment_counts -- showing an orphaned "Ventricular
        # Tachycardia" row with an episode count but no coherent start/end
        # time (the stored tally has no segment timing of its own to show).
        'ventricular tachycardia',
    )
    filtered_arrhy_counts = {}
    for label, count in combined_arrhy_counts.items():
        label_lower = label.lower()
        is_generic_sinus_rhythm = (
            'sinus rhythm' in label_lower
            and 'normal sinus rhythm' not in label_lower
        )
        # AV blocks (First-degree, Mobitz I, Mobitz II, Third-degree) and
        # Ventricular Tachycardia from the waveform auto-segment detector
        # carry their own segment timing and are reported. The note on
        # 'ventricular tachycardia' above predates the detector's own VT
        # rule (_is_ventricular_tachycardia_window); the terms above still
        # filter every other source (stored tally, manual) as before.
        # 'Supraventricular Tachycardia (SVT)' contains the text "ventricular
        # tachycardia", so the substring filter above removed it from the
        # summary even though the detector reported it with its own timing.
        is_auto_reported = label in auto_segment_counts and (
            'av block' in label_lower
            or label_lower in ('ventricular tachycardia', 'supraventricular tachycardia (svt)')
        )
        if is_generic_sinus_rhythm or (
            not is_auto_reported and any(term in label_lower for term in excluded_summary_terms)
        ):
            continue
        filtered_arrhy_counts[label] = count

    story.append(Paragraph("Clinical Impression", h2_page1))
    top_events = ", ".join(f"{label} ({count} episode{'s' if count > 1 else ''})" for label, count in sorted(filtered_arrhy_counts.items(), key=lambda item: -item[1])[:4]) or "No significant arrhythmias detected"
    avg_quality = summary.get('avg_quality', 0) * 100
    impression_text = (
        f"This Comprehensive ECG Analysis study for <b>{pname}</b> covers <b>{dur_h}h {dur_m}m {dur_s}s</b> with an average heart rate of "
        f"<b>{avg_hr:.0f} bpm</b> (minimum <b>{min_hr:.0f} bpm</b>, maximum <b>{max_hr:.0f} bpm</b>). "
        f"Overall signal quality was <b>{avg_quality:.1f}%</b>. The rhythm and arrhythmia summary shows: <b>{top_events}</b>."
    )
    story.append(Paragraph(impression_text, body_style))
    
    auto_conclusion = _auto_conclusion(summary, filtered_arrhy_counts)
    story.append(Paragraph(auto_conclusion, body_style))

    # Signature box
    sig_data = [
        ['Reference Report Confirmed by', 'Doctor Name', 'Doctor Sign'],
        ['', patient_info.get('doctor', ''), ''],
    ]
    _sig_style = TableStyle([
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, -1), 8),
        ('GRID', (0, 0), (-1, -1), 0.5, BORDER),
        ('ROWBACKGROUNDS', (0, 0), (-1, 0), [GRAY]),
        ('PADDING', (0, 0), (-1, -1), 4),
    ])

    def _sign_off(sign_row_h=None):
        # sign_row_h: the signing row's height (points), its own (~6 mm)
        # when None. It takes what page 1 has left, up to 18 mm --
        # _page1_body_fit's grow_last (2026-12-15); until then a
        # ('MINROWHEIGHT', ..., 18*mm) style line, which is no reportlab
        # command, so the row stayed ~6 mm
        t = Table(sig_data, colWidths=[70*mm, 50*mm, 60*mm], rowHeights=[None, sign_row_h])
        t.setStyle(_sig_style)
        return t
    story.append(_sign_off())

    # Page 1 is one page (the user, 2026-12-15): its body, "1. RECORDING
    # SUMMARY" to the sign-off, as one block shrunk, centred, just enough
    # to fit under the patient details when it is too long (a long
    # "Arrhythmias detected" list put the sign-off on a page 2 of its own,
    # the statistics on page 3); at full size when it fits -- _page1_body_fit.
    # The heading band and the patient details are never shrunk. Room
    # left over goes to the sign-off's signing row (up to 18 mm).
    story[_page1_body_start:] = [_page1_body_fit(story[_page1_body_start:], grow_last=(_sign_off, 18*mm))]

    # The COMPREHENSIVE ECG SUMMARY page, after the Summary Page (the user,
    # 2026-12-23): page 1's heading box and
    # patient details, the FINDINGS in words (_findings_sentences) from the
    # numbers worked out above for page 1 -- so the two pages never differ
    # -- and the doctor's Conclusion box (typed in EDIT PREVIEW,
    # load_report_conclusion; blank without one). Put in front now that
    # those numbers are known; page 1 then starts with a page break onto
    # page template 'First' (its own frame, no header line), dropped when
    # this page is unticked (_report_sections_story).
    if _findings_on:
        try:
            _findings = _findings_sentences(_findings_facts(
                locals(), session_dir, summary, f"{dur_h}h {dur_m}m {dur_s}s",
                _report_auto_segment_events, manual_segments, filtered_arrhy_counts))
        except Exception as _f_err:
            print(f"[HolterReport] Findings not worked out: {_f_err}")
            traceback.print_exc()
            _findings = []
        _findings_page = _findings_page_flowables(
            session_dir, patient_info, summary, _findings, load_report_conclusion(session_dir),
            h1_style, body_style, navy=NAVY, orange=ORANGE, dark=DARK, gray=GRAY, border=BORDER)
        story.append(PageBreak(nextTemplate='First'))
        _section_starts.append(('findings', len(story)))
        story.extend(_findings_page)

    # Start the detailed statistics and numerical summary on page 2 while
    # keeping the confirmation/signature block attached to page 1.
    _section('statistics')
    story.append(PageBreak())

    # Compact Holter statistics overview, based on the supplied reference
    # format, placed before the numerical summary on page 2.
    story.append(Spacer(1, 6*mm))
    story.append(Paragraph("HOLTER STATISTICS OVERVIEW", title_style))
    story.append(HRFlowable(width="100%", thickness=2, color=ORANGE, spaceAfter=3*mm))

    _snapshot_ve = locals().get('_ve_patterns', {'single': 0, 'couplet': 0, 'run': 0})
    _snapshot_sve = locals().get('_sve_patterns', {'single': 0, 'couplet': 0, 'run': 0})
    _snapshot_ve_total = int(locals().get('_ve_total', 0) or 0)
    _snapshot_sve_total = int(locals().get('_sve_total', 0) or 0)
    _report_total_beats = int(locals().get('_report_total_beats', summary.get('total_beats', 0)) or 0)
    _snapshot_pct = lambda value, total: f"{100.0 * value / total:.1f}%" if total else "0.0%"

    # Min / Avg / Max HR of the row's own ectopic beats: each beat's rate is
    # 60 / the RR that ends on it (PVCs for VE, PACs for SVE; from the PVC /
    # PAC detector's beats, Unidentified / VFib / Asystole left out), "--"
    # with none.
    # Was: the whole recording's HR on both rows (the same 60 / 78 / 80).
    _ectopic_hr = locals().get('_ectopic_hr')

    def _row_hr(code):
        if _ectopic_hr is None:
            return f"{min_hr:.0f}", f"{avg_hr:.0f}", f"{max_hr:.0f}"
        values = _ectopic_hr.get(code) or []
        if not values:
            return '--', '--', '--'
        return f"{min(values):.0f}", f"{sum(values) / len(values):.0f}", f"{max(values):.0f}"

    def _snapshot_row(name, patterns, total):
        # Same counts as page 1's VE / SVE and Rhythm panels: Couplets,
        # Triplets, Quadruplets and Runs are episodes; Single, Bigeminy and
        # Trigeminy (Quadrigeminy included) are ectopic beats. Triplets and
        # Quadruplets share a column, "triplets / quadruplets" (page 1's
        # "Triplet / Quadruplet"); quadruplets were not shown here before.
        return [name, *_row_hr('V' if name == 'VE' else 'S'),
                str(patterns.get('single', 0)), str(patterns.get('couplet', 0)),
                f"{patterns.get('triplet', 0)} / {patterns.get('quadruplet', 0)}", str(patterns.get('run', 0)),
                str(patterns.get('bigeminy', 0)), str(patterns.get('trigeminy', 0)),
                str(total), _snapshot_pct(total, _report_total_beats)]

    overview_data = [
        ['Rhythm', 'Min HR', 'Avg HR', 'Max HR', 'Single', 'Couplets', 'Triplets /\nQuadruplets', 'Runs',
         'Bigeminy', 'Trigeminy', 'Total', '%'],
        _snapshot_row('VE', _snapshot_ve, _snapshot_ve_total),
        _snapshot_row('SVE', _snapshot_sve, _snapshot_sve_total),
        # the pause count sits under Total; the cells before it are merged
        # (the merge used to take in the Total cell too, so the count never showed)
        [f'Pause (>={PAUSE_SEC:.1f}s)', '', '', '', '', '', '', '', '', '',
         str(int(locals().get('_report_pauses', summary.get('pauses', 0)) or 0)), ''],
    ]
    # widths from the header text at 7.2 pt bold + padding ("Trigeminy" 12.1 mm,
    # "Quadruplets" 15.0 mm; the "Pause (>=2.0s)" label spans the merged first cells)
    overview_table = Table(
        overview_data,
        colWidths=[21*mm, 12.5*mm, 12.5*mm, 12.5*mm, 12*mm, 14.5*mm,
                   18*mm, 11*mm, 15*mm, 15.5*mm, 11.5*mm, 12*mm],
        repeatRows=1,
    )
    overview_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), NAVY),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTNAME', (0, 1), (0, -1), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, -1), 7.2),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, PANEL]),
        ('GRID', (0, 0), (-1, -1), 0.45, BORDER),
        ('ALIGN', (1, 0), (-1, -1), 'CENTER'),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('PADDING', (0, 0), (-1, -1), 4),
        ('SPAN', (1, 3), (9, 3)),
    ]))
    # Detailed hourly statistics sheet. This mirrors the reference Holter
    # statistic layout: VE/SVE breakdown and pauses per hour.
    # the counts: hourly_report_counts (the REPORT TABLE tab shows the same,
    # report_table_rows)
    _hourly_stats = hourly_report_counts(
        _report_metrics,
        locals().get('_seq_beats', _grid_beats) if locals().get('_grid_beats_from_detector') else None,
        locals().get('_report_pause_list'))

    # Graphical overview: all values are supplied by the existing Holter
    # analysis pipeline.  This module only draws the reference-style figure;
    # it does not create a second detector or a second HRV calculation.
    try:
        from .clinical_impressions import build_statistics_overview
        from .hr_trend import calculate_hr_trend
        from .panels.holter_hrv import hrv_tendency
        from .lorenz_beats import lorenz_points

        _overview_hr_trend = calculate_hr_trend(session_dir)
        _overview_nn = None
        _overview_hrv_trend = None
        _overview_nn_periods = _nn_hrv_periods(session_dir)
        if _overview_nn_periods is not None:
            _overview_nn, _overview_t0, _overview_dur, _overview_periods = _overview_nn_periods
            _overview_hrv_trend = hrv_tendency(_overview_nn, _overview_dur)

        _overview_cells = _page1_events_cells(
            session_dir,
            beats=_grid_beats if locals().get('_grid_beats_from_detector') else [],
            raw_beats=_ectopic_raw,
            hr=_report_hr,
            longest_rr=(_longest_rr_ms, _longest_rr_t),
            longest_v=_longest_ve,
            wallclock=_grid_wallclock,
        )
        _overview_points = lorenz_points(session_dir)
        _overview_path = build_statistics_overview(
            session_dir=session_dir,
            hr_trend=_overview_hr_trend,
            hrv_trend=_overview_hrv_trend,
            hourly_stats=_hourly_stats,
            event_cells=_overview_cells,
            nn=_overview_nn,
            lorenz_points=_overview_points,
        )
        if _overview_path and os.path.exists(_overview_path):
            story.append(Image(_overview_path, width=180*mm, height=100*mm))
    except Exception as _overview_e:
        print(f"[HolterReport] Graphical statistics overview skipped: {_overview_e}")

    # Keep the existing numerical overview table unchanged below the graph.
    story.append(overview_table)

    _detail_rows = [[
        'Hourly\ntime', 'Beats',
        'VE premature', '', '', '', '', '', '', '',
        # ">=2.0s" without brackets: "(>=2.0s)" is 8.3 mm at 6.2 pt, the column 8.05 mm
        'SVE premature', '', '', '', '', '', '', '', f'Pause\n>={PAUSE_SEC:.1f}s'
    ], [
        '', '',
        'Single', 'Couplets', 'Triplets /\nQuadruplets', 'Runs', 'Bigeminy', 'Trigeminy', 'Total', '%',
        'Single', 'Couplets', 'Triplets /\nQuadruplets', 'Runs', 'Bigeminy', 'Trigeminy', 'Total', '%', ''
    ]]
    _detail_hours = max(1, int(np.ceil(float(summary.get('duration_sec', 0) or 0) / 3600.0)))
    # One row per hour of the recording: row k starts k hours after the
    # recording start (the Full Disclosure strip's first second), up to the
    # hour the recording ends in. An hour without beats (no data there:
    # leads off, no signal) shows its time and blank cells -- was a row of
    # zeros, read as "data, nothing found".
    # The start is the recording index's (as every other report time); a
    # recording without recording_index.json takes the .ecgh header's -- the
    # strip's own start -- not elapsed time ("00:00:00", 2026-11-04_11-08-19).
    _hour_start = _report_recording_start_time(session_dir)
    if not _hour_start:
        try:
            from .file_format import ECGHFileReader
            _hour_rd = ECGHFileReader(os.path.join(session_dir, 'recording.ecgh'))
            try:
                _hour_start = float(_hour_rd.start_time) or None
            finally:
                _hour_rd.close()
        except Exception:
            _hour_start = None

    # The last row's hour usually ends early, at the recording's end: it then
    # shows "start -" over its end time (as Full Disclosure's "Recording:
    # 12:01:08 - 13:27:59": start + duration), so the time its beats cover
    # is on the row. A full hour shows its start only.
    _rec_duration = float(summary.get('duration_sec', 0) or 0)

    def _hour_label(_h):
        def _clock(_sec):
            if _hour_start:
                return datetime.fromtimestamp(_hour_start + _sec).strftime('%H:%M:%S')
            return _format_system_time(session_dir, _sec)
        _label = _clock(_h * 3600)
        if 0 < _rec_duration < (_h + 1) * 3600:
            _label += ' -\n' + _clock(_rec_duration)
        return _label

    for _hour in range(_detail_hours):
        _row = _hourly_stats.get(_hour, {})
        if not int(_row.get('beats', 0) or 0):
            _detail_rows.append([_hour_label(_hour)] + [''] * 18)
            continue
        _ve_count = int(_row.get('ve', 0) or 0)
        _sve_count = int(_row.get('sve', 0) or 0)
        _detail_rows.append([
            _hour_label(_hour),
            str(_row.get('beats', 0)),
            str(_row.get('ve_single', 0)), str(_row.get('ve_couplet', 0)),
            f"{_row.get('ve_triplet', 0)} / {_row.get('ve_quadruplet', 0)}", str(_row.get('ve_run', 0)),
            str(_row.get('ve_bigeminy', 0)), str(_row.get('ve_trigeminy', 0)), str(_ve_count),
            _snapshot_pct(_ve_count, _row.get('beats', 0)),
            str(_row.get('sve_single', 0)), str(_row.get('sve_couplet', 0)),
            f"{_row.get('sve_triplet', 0)} / {_row.get('sve_quadruplet', 0)}", str(_row.get('sve_run', 0)),
            str(_row.get('sve_bigeminy', 0)), str(_row.get('sve_trigeminy', 0)), str(_sve_count),
            _snapshot_pct(_sve_count, _row.get('beats', 0)),
            str(_row.get('pauses', 0)),
        ])
    # Widened to use the full page width (was 169mm of the 180mm available
    # inside the 15mm margins) and given bigger font/padding so the hourly
    # grid reads clearly instead of looking cramped.
    _detail_table = Table(
        _detail_rows,
        # The 180 mm frame: each column is its widest text (header in 6.2 pt
        # bold, value in 7 pt; the time column's "13:01:08 -" of a last,
        # partial hour; "Quadruplets" of the "Triplets / Quadruplets"
        # header, 12.9 mm) plus the 1.5 pt side padding, the 0.6 mm left
        # over in the time column -- every text has the padding, ~0.5 mm,
        # clear on each side. With the Triplets column 9.5 mm ("Triplets"
        # alone) the other columns had ~0.8 mm. Was 173 mm with "Couplets",
        # "Triplets", "Bigeminy", "Trigeminy" wider than their columns
        # ("BigeminyTrigeminy" ran together). 19 columns at a bigger font do
        # not fit a portrait page.
        colWidths=[12.8*mm, 7.95*mm,
                   7.65*mm, 10.45*mm, 13.95*mm, 6.55*mm, 10.9*mm, 11.5*mm, 6.55*mm, 8.05*mm,
                   7.65*mm, 10.45*mm, 13.95*mm, 6.55*mm, 10.9*mm, 11.5*mm, 6.55*mm, 8.05*mm, 8.05*mm],
        repeatRows=2,
    )
    _detail_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 1), GRAY),
        ('TEXTCOLOR', (0, 0), (-1, 1), DARK),
        ('FONTNAME', (0, 0), (-1, 1), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, 1), 6.2),
        ('FONTSIZE', (0, 2), (-1, -1), 7.0),
        ('GRID', (0, 0), (-1, -1), 0.4, BORDER),
        ('SPAN', (0, 0), (0, 1)),
        ('SPAN', (1, 0), (1, 1)),
        ('SPAN', (2, 0), (9, 0)),
        ('SPAN', (10, 0), (17, 0)),
        ('SPAN', (18, 0), (18, 1)),
        ('ALIGN', (1, 0), (-1, -1), 'CENTER'),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('ROWBACKGROUNDS', (0, 2), (-1, -1), [colors.white, GRAY]),
        ('PADDING', (0, 0), (-1, -1), 2.5),
        ('LEFTPADDING', (0, 0), (-1, -1), 1.5),
        ('RIGHTPADDING', (0, 0), (-1, -1), 1.5),
    ]))
    story.append(Spacer(1, 4*mm))
    story.append(_detail_table)

    # -------------------------------------------------------------------------
    # PAGE 3: ST ANALYSIS
    # -------------------------------------------------------------------------
    _section('st')
    story.append(PageBreak())
    story.append(Paragraph("ST ANALYSIS", title_style))
    story.append(HRFlowable(width="100%", thickness=2, color=ORANGE, spaceAfter=4*mm))

    # ST events from ischemia_detection (12 leads, Full Disclosure graph-paper
    # mm; per 10 s frame limb leads >= 1 mm, chest leads >= 2 mm elevation,
    # >= 1 mm depression, any 2 leads of one group; >= 30 s). Per event
    # 'st_lead_mm' holds the leads that met the criteria with their average
    # over the whole event, 'st_lead_max_mm' their largest value (10 mm = 1 mV).
    _st_episodes = _load_st_episodes(session_dir)
    _st_dep = [e for e in _st_episodes if e.get('label') == 'ST Depression']
    _st_elev = [e for e in _st_episodes if e.get('label') == 'ST Elevation']
    _st_channel = '12'

    def _st_group_summary(eps):
        """[episodes, total duration, max (mV), start time of the episode
        holding that max] for one ST type. The max as the Max ST strip
        below, page 1 and the findings page print it (report_strips.
        _st_pick; 2026-12-28, E94: was the first episode reaching the
        largest 0.1 mm value, another episode than the strip's when two
        rounded the same)."""
        if not eps:
            return ['0', '-', '-', '-']
        total = sum(max(0.0, float(e['end_sec']) - float(e['start_sec'])) for e in eps)
        from .report_strips import _st_pick
        picked = _st_pick(eps)
        best_ep = picked[0][1] if picked else None
        best_val = best_ep['_max_mv'] if best_ep is not None else None
        return [
            str(len(eps)),
            _sec_to_hms(total),
            f"{best_val:+.2f}" if best_val is not None else '-',
            _format_system_time(session_dir, float(best_ep['start_sec'])) if best_ep is not None else '-',
        ]

    _st_summary_data = [
        ['Lead', 'ST Depression', '', '', '', 'ST Elevation', '', '', ''],
        ['', 'Episodes', 'Duration', 'Max (mV)', 'Start Time',
         'Episodes', 'Duration', 'Max (mV)', 'Start Time'],
        [_st_channel] + _st_group_summary(_st_dep) + _st_group_summary(_st_elev),
    ]
    _st_summary_table = Table(_st_summary_data,
                              colWidths=[15*mm, 15*mm, 20*mm, 17*mm, 23*mm,
                                         15*mm, 20*mm, 17*mm, 23*mm])
    _st_summary_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, -1), GRAY),
        ('GRID', (0, 0), (-1, -1), 0.5, DARK),
        ('FONTNAME', (0, 0), (-1, 1), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, -1), 7.5),
        ('ALIGN', (1, 0), (-1, -1), 'CENTER'),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('SPAN', (1, 0), (4, 0)),
        ('SPAN', (5, 0), (8, 0)),
        ('SPAN', (0, 0), (0, 1)),
        ('PADDING', (0, 0), (-1, -1), 4),
    ]))
    story.append(_st_summary_table)

    try:
        from .report_strips import st_strip_flowables
        _st_strips = st_strip_flowables(session_dir, _st_episodes, body_style)
    except Exception as _st_strips_e:
        print(f"[HolterReport] Max ST strips skipped: {_st_strips_e}")
        _st_strips = []
    # this page's headings 2 mm under what is above them (h2_style's 4 mm):
    # room for a Max ST strip, the ST Event list, T wave and the Conclusion
    _st_h2_style = ParagraphStyle('H2ST', parent=h2_style, spaceBefore=2*mm)
    if _st_strips:
        story.append(Paragraph("Max ST Strips", _st_h2_style))
        story.extend(_st_strips)
    else:
        story.append(Spacer(1, 8*mm))
    # the heading not alone at a page's foot: with it the table's header
    # and two rows, else the next page (with both Max ST strips the list
    # starts on the next page)
    from reportlab.platypus import CondPageBreak
    story.append(CondPageBreak(30*mm))
    story.append(Paragraph("ST Event list", _st_h2_style))

    # One row per lead of each episode that met the criteria: its value in
    # mV, the lead name (At), the episode's start - end system time, and
    # whether it is an elevation or a depression.
    _st_lead_order = ('I', 'II', 'III', 'aVR', 'aVL', 'aVF', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6')
    # fits the 26 mm "ST slope" column
    _ST_DEP_KIND_SHORT = {'Reciprocal': 'Reciprocal',
                          'Reciprocal (posterior)': 'Recip. posterior',
                          'Additional depression': 'Add. depression'}
    _st_event_rows = [['Index', 'Lead', 'Type', 'mV', 'At', 'Duration', 'ST slope']]
    _st_idx = 0
    for _event in _st_episodes:
        _span = (f"{_format_system_time(session_dir, float(_event['start_sec']))} - "
                 f"{_format_system_time(session_dir, float(_event['end_sec']))}")
        _slope = 'Elevation' if _event.get('label') == 'ST Elevation' else 'Depression'
        _lead_mm = _event.get('st_lead_mm') or {}
        for _lead in sorted(_lead_mm, key=lambda n: _st_lead_order.index(n) if n in _st_lead_order else 99):
            _st_idx += 1
            _st_event_rows.append([
                str(_st_idx), _st_channel, '12 lead', f"{float(_lead_mm[_lead]) / 10.0:+.2f}",
                _lead, _span, _slope,
            ])
        # Depression with an ST Elevation event, under its elevated leads
        # (ischemia_detection._depression_kinds).
        _dep_mm = _event.get('st_dep_mm') or {}
        _dep_kind = _event.get('st_dep_kind') or {}
        for _lead in _dep_mm:
            _st_idx += 1
            _st_event_rows.append([
                str(_st_idx), _st_channel, '12 lead', f"{float(_dep_mm[_lead]) / 10.0:+.2f}",
                _lead, _span, _ST_DEP_KIND_SHORT.get(_dep_kind.get(_lead), 'Depression'),
            ])
    # at least 5 rows (was 20, 2026-12-28, E94, the user: "20 rows ki
    # jagah 10 rows ho default me ... usse jyada hone par next page pe chla
    # jaega", then "toh 5 rows kar do fir"; 28 before that) so one Max ST
    # strip above and the T wave section and Conclusion below fit on this
    # page; more rows run on to the next page (its header row repeated)
    for _ in range(max(0, 5 - _st_idx)):
        _st_event_rows.append([''] * 7)
    _st_event_table = Table(_st_event_rows,
                            colWidths=[12*mm, 16*mm, 22*mm, 20*mm,
                                       18*mm, 46*mm, 26*mm],
                            repeatRows=1)
    _st_event_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), GRAY),
        ('GRID', (0, 0), (-1, -1), 0.45, DARK),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, -1), 7.5),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, GRAY]),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('PADDING', (0, 0), (-1, -1), 4),
    ]))
    story.append(_st_event_table)

    # T wave section (T Inversion and Tall T Wave, ischemia_detection): one
    # row per episode, in time order, small, under the ST Event list on the
    # same page. Max (mV) = the most negative T wave of an inversion / the
    # tallest of a tall T, At = the leads that met the criteria with their
    # value (mm), Duration = the episode's start - end system time, T wave =
    # Inversion / Tall.
    _t_episodes = _load_t_episodes(session_dir)
    story.append(Spacer(1, 2*mm))         # was 5 mm (E94: room for the Max ST strip)
    _t_head = Paragraph("T wave", _st_h2_style)   # kept with its table (below)
    _t_cell_style = ParagraphStyle('TWaveCell', parent=styles['Normal'], fontSize=7, leading=8.5,
                                   alignment=TA_CENTER)
    _t_rows = [['Index', 'Lead', 'Type', 'Max (mV)', 'At', 'Duration', 'T wave']]
    _T_MAX_ROWS = 4
    for _i, _ep in enumerate(_t_episodes[:_T_MAX_ROWS], start=1):
        _t_leads = sorted(_ep.get('st_lead_mm') or {},
                          key=lambda n: _st_lead_order.index(n) if n in _st_lead_order else 99)
        _t_rows.append([
            str(_i), _st_channel, '12 lead', f"{float(_ep.get('st_mv', 0.0)):+.2f}",
            Paragraph(', '.join(f"{n} {float(_ep['st_lead_mm'][n]):+.1f}" for n in _t_leads), _t_cell_style),
            f"{_format_system_time(session_dir, float(_ep['start_sec']))} - "
            f"{_format_system_time(session_dir, float(_ep['end_sec']))}",
            'Tall' if _ep.get('label') == 'Tall T Wave' else 'Inversion',
        ])
    if len(_t_episodes) > _T_MAX_ROWS:
        _t_rows.append(['', '', '', '', f"+{len(_t_episodes) - _T_MAX_ROWS} more episodes", '', ''])
    for _ in range(max(0, 3 - (len(_t_rows) - 1))):
        _t_rows.append([''] * 7)
    _t_table = Table(_t_rows,
                     colWidths=[11*mm, 15*mm, 20*mm, 18*mm, 40*mm, 36*mm, 20*mm],
                     repeatRows=1)
    _t_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), GRAY),
        ('GRID', (0, 0), (-1, -1), 0.45, DARK),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, -1), 7.5),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, GRAY]),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('PADDING', (0, 0), (-1, -1), 3),
    ]))
    # heading and table on one page (2026-12-28, E94: with a Max ST strip
    # above, the heading was left alone at the page's foot)
    from reportlab.platypus import KeepTogether as _KeepTogether
    story.append(_KeepTogether([_t_head, _t_table]))

    # the ST TENDENCY tab's Conclusion (panels.holter_st, the recording's
    # st_tendency.json) in a box, as the HRV SUMMARY page's Conclusion
    # (2026-12-09, the user: "esa hi conclusion ST/T Conclusion me"): always,
    # empty when the doctor wrote none; was a bold "ST / T Conclusion" line
    # and the text under it, only when written. At least 16 mm (the SLEEP
    # APNEA page's; HRV's 26 mm would not fit under 4-5 T wave rows on this
    # page), taller with the text; label and box on one page.
    try:
        from .panels.holter_st import load_st_doctor
        _st_conclusion = str(load_st_doctor(session_dir).get('conclusion') or '').strip()
    except Exception:
        _st_conclusion = ''
    from reportlab.platypus import KeepTogether
    from xml.sax.saxutils import escape as _xml_escape
    story.append(Spacer(1, 2*mm))         # was 3 mm (E94: room for the Max ST strip)
    _st_concl_p = Paragraph(_xml_escape(_st_conclusion).replace('\n', '<br/>'), body_style)
    _st_concl_h = _st_concl_p.wrap(175*mm - 8*mm, 1000*mm)[1]
    _st_concl_t = Table([[_st_concl_p]], colWidths=[175*mm], rowHeights=[max(16*mm, _st_concl_h + 6*mm)])
    _st_concl_t.setStyle(TableStyle([('BOX', (0, 0), (-1, -1), 0.6, BORDER),
                                     ('VALIGN', (0, 0), (-1, -1), 'TOP'),
                                     ('LEFTPADDING', (0, 0), (-1, -1), 4*mm),
                                     ('RIGHTPADDING', (0, 0), (-1, -1), 4*mm),
                                     ('TOPPADDING', (0, 0), (-1, -1), 3*mm)]))
    story.append(KeepTogether([Paragraph("<b>ST / T Conclusion:</b>", body_style), _st_concl_t]))

    # -------------------------------------------------------------------------
    # PAGE 4: HRV SUMMARY REPORT -- a clinical Holter's HRV summary page: the
    # HRV tab's HRV-TD and HRV-FD charts of the Entire row, the Lorenz plot
    # and the RR histogram (_generate_hrv_summary_plots), and under them the
    # Conclusion the doctor wrote in the HRV tab (holter_hrv.hrv_events.json)
    # -------------------------------------------------------------------------
    _section('hrv_summary')
    story.append(PageBreak())
    story.append(Paragraph("HRV SUMMARY REPORT", title_style))
    story.append(HRFlowable(width="100%", thickness=2, color=ORANGE, spaceAfter=4*mm))
    _hrv_sum_charts = _generate_hrv_summary_plots(session_dir) if summary.get('hrv_source') == 'nn' else None
    if _hrv_sum_charts:
        _cells = list(_hrv_sum_charts)
        _sum_table = Table([_cells[0:2], _cells[2:4]], colWidths=[87.5*mm, 87.5*mm])
        _sum_table.setStyle(TableStyle([('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                                        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
                                        ('GRID', (0, 0), (-1, -1), 0.6, BORDER),
                                        ('TOPPADDING', (0, 0), (-1, -1), 1),
                                        ('BOTTOMPADDING', (0, 0), (-1, -1), 1)]))
        story.append(_sum_table)
    else:
        story.append(Paragraph("The HRV summary charts need the recording's analysed beats "
                               "(this recording is not analysed yet).", body_style))
    try:
        from .panels.holter_hrv import load_hrv_conclusion
        _hrv_conclusion = load_hrv_conclusion(session_dir)
    except Exception:
        _hrv_conclusion = ''
    from xml.sax.saxutils import escape as _xml_escape
    story.append(Spacer(1, 3*mm))
    # "HRV Conclusion:" (2026-12-09, the user; was "Conclusion:")
    story.append(Paragraph("<b>HRV Conclusion:</b>", body_style))
    _concl_p = Paragraph(_xml_escape(_hrv_conclusion).replace('\n', '<br/>'), body_style)
    _concl_h = _concl_p.wrap(175*mm - 8*mm, 1000*mm)[1]
    _concl_table = Table([[_concl_p]], colWidths=[175*mm], rowHeights=[max(26*mm, _concl_h + 6*mm)])
    _concl_table.setStyle(TableStyle([('BOX', (0, 0), (-1, -1), 0.6, BORDER),
                                      ('VALIGN', (0, 0), (-1, -1), 'TOP'),
                                      ('LEFTPADDING', (0, 0), (-1, -1), 4*mm),
                                      ('RIGHTPADDING', (0, 0), (-1, -1), 4*mm),
                                      ('TOPPADDING', (0, 0), (-1, -1), 3*mm)]))
    story.append(_concl_table)

    # -------------------------------------------------------------------------
    # PAGE 5: HRV TIME DOMAIN REPORT
    # -------------------------------------------------------------------------
    _section('hrv_time')
    story.append(PageBreak())
    story.append(Paragraph("HRV TIME DOMAIN REPORT", title_style))
    story.append(HRFlowable(width="100%", thickness=2, color=ORANGE, spaceAfter=4*mm))

    _hrv_total_beats = int(summary.get('total_beats', 0) or 0)
    _hrv_avg_hr = float(summary.get('avg_hr', 0) or 0)
    _hrv_mean_nn = (60000.0 / _hrv_avg_hr) if _hrv_avg_hr > 0 else 0.0
    _hrv_sdnn = float(summary.get('sdnn', 0) or 0)
    _hrv_rmssd = float(summary.get('rmssd', 0) or 0)
    _hrv_pnn50 = float(summary.get('pnn50', 0) or 0)
    _hrv_triidx = float(summary.get('triidx', 0) or 0)
    _hrv_duration = _grid_hms(float(summary.get('duration_sec', 0) or 0))
    # Keep the report tables readable: the full ISO timestamp is too long
    # for the compact "Start at" column used by the reference layout.
    _hrv_start_display = str(st_time_str).split()[-1] if st_time_str else '--'
    # the NN histogram of each day (clinical Holter / HRV tab), two side by
    # side; the live worker's RR chart only without saved beats
    _nn_hists = _generate_nn_histogram_plots(session_dir) if summary.get('hrv_source') == 'nn' else None
    if _nn_hists:
        _cells = [ch for _, ch in _nn_hists]
        _grid = [_cells[i:i + 2] for i in range(0, len(_cells), 2)]
        if _grid:
            if len(_grid[-1]) == 1 and len(_cells) > 1:
                _grid[-1].append('')
            _hist_table = Table(_grid, colWidths=[68*mm] * len(_grid[0]))
            _hist_table.setStyle(TableStyle([('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                                             ('VALIGN', (0, 0), (-1, -1), 'TOP'),
                                             ('BOX', (0, 0), (-1, -1), 0, colors.white),
                                             ('TOPPADDING', (0, 0), (-1, -1), 0),
                                             ('BOTTOMPADDING', (0, 0), (-1, -1), 2)]))
            story.append(_hist_table)
    else:
        _hrv_plot_path = _generate_hrv_rr_plot(session_dir, _report_metrics)
        if _hrv_plot_path and os.path.exists(_hrv_plot_path):
            story.append(Image(_hrv_plot_path, width=78*mm, height=52*mm))
    _nn_rows = _nn_hrv_period_rows(session_dir, summary) if summary.get('hrv_source') == 'nn' else None
    _hrv_time_rows = [[
        'Type', 'Start at', 'Duration', 'NNs', 'Mean NN\nms', 'SDNN\nms',
        'SDANN\nms', 'SDNNIDX\nms', 'TRI IDX', 'rMSSD\nms', 'pNN50'
    ]] + (_nn_rows if _nn_rows else [[
        'Entire', _hrv_start_display, _hrv_duration, str(_hrv_total_beats),
        f"{_hrv_mean_nn:.0f}", f"{_hrv_sdnn:.0f}", '--', '--',
        f"{_hrv_triidx:.2f}", f"{_hrv_rmssd:.0f}", f"{_hrv_pnn50:.2f}%"
    ], [
        'D1', _hrv_start_display, _hrv_duration, str(_hrv_total_beats),
        f"{_hrv_mean_nn:.0f}", f"{_hrv_sdnn:.0f}", '--', '--',
        f"{_hrv_triidx:.2f}", f"{_hrv_rmssd:.0f}", f"{_hrv_pnn50:.2f}%"
    ], [
        'Hour', _hrv_start_display, _hrv_duration, str(_hrv_total_beats),
        f"{_hrv_mean_nn:.0f}", f"{_hrv_sdnn:.0f}", '--', '--',
        f"{_hrv_triidx:.2f}", f"{_hrv_rmssd:.0f}", f"{_hrv_pnn50:.2f}%"
    ]])
    # the empty rows of the reference layout, fewer when the periods fill them
    for _ in range(max(0, 23 - len(_hrv_time_rows))):
        _hrv_time_rows.append([''] * 11)
    _hrv_time_table = Table(
        _hrv_time_rows,
        colWidths=[15*mm, 24*mm, 16*mm, 14*mm, 17*mm, 15*mm,
                   15*mm, 17*mm, 14*mm, 16*mm, 17*mm],
        repeatRows=1,
    )
    _hrv_time_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), NAVY),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTNAME', (0, 1), (0, -1), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, -1), 7),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, GRAY]),
        ('GRID', (0, 0), (-1, -1), 0.45, BORDER),
        ('ALIGN', (1, 0), (-1, -1), 'CENTER'),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('PADDING', (0, 0), (-1, -1), 4),
    ]))
    story.append(_hrv_time_table)

    # -------------------------------------------------------------------------
    # PAGE 6: HRV FREQUENCY DOMAIN REPORT -- the spectra of the 5 min segments
    # with the highest and the lowest LF/HF side by side (as a clinical
    # 12-lead Holter's page; 2026-12-28), then the table
    # -------------------------------------------------------------------------
    _section('hrv_freq')
    story.append(PageBreak())
    story.append(Paragraph("HRV FREQUENCY DOMAIN REPORT", title_style))
    story.append(HRFlowable(width="100%", thickness=2, color=ORANGE, spaceAfter=4*mm))
    _lf_hf_charts = _generate_lf_hf_extreme_plots(session_dir) if summary.get('hrv_source') == 'nn' else None
    if _lf_hf_charts:
        _lf_hf_table = Table([_lf_hf_charts], colWidths=[87.5*mm, 87.5*mm])
        _lf_hf_table.setStyle(TableStyle([('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                                          ('VALIGN', (0, 0), (-1, -1), 'TOP'),
                                          ('BOX', (0, 0), (-1, -1), 0, colors.white),
                                          ('TOPPADDING', (0, 0), (-1, -1), 0),
                                          ('BOTTOMPADDING', (0, 0), (-1, -1), 2)]))
        story.append(_lf_hf_table)

    _vlf = float(summary.get('vlf_power', 0) or 0)
    _lf = float(summary.get('lf_power', 0) or 0)
    _hf = float(summary.get('hf_power', 0) or 0)
    _lf_hf = float(summary.get('lf_hf_ratio', 0) or 0)
    if summary.get('hrv_source') == 'nn':
        # NN intervals, 5 min segments averaged (panels.holter_hrv.hrv_frequency); ms^2
        if summary.get('fd_valid'):
            _fd_row = ['Entire', _hrv_start_display, _hrv_duration,
                       f"{float(summary.get('total_power', 0) or 0):.1f}", f"{_vlf:.1f}", f"{_lf:.1f}", f"{_hf:.1f}",
                       '--' if summary.get('lfnu') is None else f"{summary['lfnu']:.1f}",
                       '--' if summary.get('hfnu') is None else f"{summary['hfnu']:.1f}", f"{_lf_hf:.2f}"]
        else:
            _fd_row = ['Entire', _hrv_start_display, _hrv_duration] + ['--'] * 6 + ['Data invalid']
        _hrv_freq_rows = [[
            'Type', 'Start at', 'Duration', 'Total Power\nms\u00b2', 'VLF\nms\u00b2', 'LF\nms\u00b2', 'HF\nms\u00b2',
            'LFnu', 'HFnu', 'LF/HF'
        ], _fd_row]
    else:
        _hrv_freq_rows = [[
            'Type', 'Start at', 'Duration', 'Total Power', 'VLF', 'LF', 'HF',
            'LFnu', 'HFnu', 'LF/HF'
        ], [
            'Entire', _hrv_start_display, _hrv_duration, '--', f"{_vlf:.3f}",
            f"{_lf:.3f}", f"{_hf:.3f}", '--', '--', f"{_lf_hf:.3f}"
        ]]
    # the empty rows of the reference layout: 23 rows in all under the
    # Max / Min LF/HF spectra (as the HRV TIME DOMAIN page under its
    # histograms -- one page), 27 empty ones without them
    for _ in range(max(0, 23 - len(_hrv_freq_rows)) if _lf_hf_charts else 27):
        _hrv_freq_rows.append([''] * 10)
    _hrv_freq_table = Table(
        _hrv_freq_rows,
        colWidths=[16*mm, 25*mm, 18*mm, 25*mm, 15*mm,
                   15*mm, 15*mm, 15*mm, 15*mm, 21*mm],
        repeatRows=1,
    )
    _hrv_freq_table.setStyle(TableStyle([
        # the header navy, as the HRV TIME DOMAIN table's (2026-12-28, the
        # user: "jo 1st image ka bg color hai, labels ka vahi 2nd image ka bhi
        # kr do"; was TEAL)
        ('BACKGROUND', (0, 0), (-1, 0), NAVY),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTNAME', (0, 1), (0, -1), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, -1), 7.5),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, GRAY]),
        ('GRID', (0, 0), (-1, -1), 0.45, BORDER),
        ('ALIGN', (1, 0), (-1, -1), 'CENTER'),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('PADDING', (0, 0), (-1, -1), 4),
    ]))
    story.append(_hrv_freq_table)

    # Numerical summary is intentionally a separate page (page 7).
    _section('numerical')
    story.append(PageBreak())
    
    # =========================================================================
    # NUMERICAL SUMMARY TABLE
    # =========================================================================
    story.append(Spacer(1, 15*mm))
    story.append(Paragraph("NUMERICAL SUMMARY TABLE", title_style))
    story.append(HRFlowable(width="100%", thickness=2, color=ORANGE, spaceAfter=4*mm))
    
    story.append(Paragraph("2. ARRHYTHMIA SUMMARY", h1_style))
    story.append(HRFlowable(width="100%", thickness=1, color=ORANGE, spaceAfter=2*mm))

    arrhy_hdr_style = ParagraphStyle('ArrhyHdr', parent=styles['Normal'],
                                     fontSize=9, leading=11, textColor=colors.white, bold=True)
    arrhy_hdr_center = ParagraphStyle('ArrhyHdrCenter', parent=styles['Normal'],
                                      fontSize=9, leading=11, textColor=colors.white, bold=True, alignment=TA_CENTER)
    arrhy_cell_style = ParagraphStyle('ArrhyCell', parent=styles['Normal'],
                                      fontSize=8.5, leading=11, textColor=DARK)
    arrhy_cell_center = ParagraphStyle('ArrhyCellCenter', parent=styles['Normal'],
                                       fontSize=8.5, leading=11, textColor=DARK, alignment=TA_CENTER)

    # Artifact is a reportable signal-quality episode in this table, with its
    # episode count and occurrence times.  Unidentified remains excluded.
    # Artifact is intentionally not part of the Event Timeline (2B).
    arrhy_table_counts = {k: v for k, v in filtered_arrhy_counts.items()
                          if str(k).strip().lower() != 'unidentified'}

    if arrhy_table_counts:
        arrhy_data = [[
            Paragraph("Arrhythmia Type", arrhy_hdr_style),
            Paragraph("Episodes", arrhy_hdr_center),
            Paragraph("Occurring Time", arrhy_hdr_style),
            Paragraph("Source", arrhy_hdr_center)
        ]]

        for label, count in sorted(arrhy_table_counts.items(), key=lambda x: -x[1]):
            # Determine source
            source = []
            if label in arrhy_counts or label in auto_segment_counts:
                source.append("Auto")
            if label in manual_arrhy_counts:
                source.append("Manual")
            source_str = ", ".join(dict.fromkeys(source)) or "Auto"

            occurring = []
            if label in auto_segment_times:
                occurring.extend(auto_segment_times[label])
            if label in manual_arrhy_counts:
                for seg in manual_segments:
                    if str(seg.get('label', '')) == label:
                        s_t = float(seg.get('start_sec', 0.0) or 0.0)
                        e_t = float(seg.get('end_sec', s_t) or s_t)
                        s_str = _format_system_time(session_dir, s_t)
                        e_str = _format_system_time(session_dir, e_t)
                        if e_t > s_t + 0.5:
                            occurring.append(f"{s_str} - {e_str}")
                        else:
                            occurring.append(s_str)
                for mb in manual_beats:
                    if mb.get('label') == label:
                        occurring.append(_format_system_time(session_dir, float(mb.get('timestamp', 0.0) or 0.0)))

            # Each occurring time on its own line below the previous one: a
            # Paragraph each (2026-12-14) -- the row is cut between them at a
            # page end; one Paragraph joined by <br/> cut there left an
            # empty first line on the next page (ReportLab's split keeps the
            # <br/>)
            occ_para = ([Paragraph(x, arrhy_cell_style) for x in occurring] if occurring
                        else Paragraph("-", arrhy_cell_style))

            type_para = Paragraph(f"<b>{label}</b>", arrhy_cell_style)
            episodes_para = Paragraph(str(count), arrhy_cell_center)
            source_para = Paragraph(source_str, arrhy_cell_center)

            arrhy_data.append([type_para, episodes_para, occ_para, source_para])

        # A row may run on to the next page, the header row printed again
        # there (repeatRows): a rhythm's "Occurring Time" is one line per
        # episode, so many episodes made a row taller than a page and the
        # whole report failed (2026-12-14: 118 Sinus Bradycardia episodes,
        # a 1304 pt row in a 750 pt frame -- LayoutError, no report
        # preview). The table is cut inside a row first (splitByRow=0) --
        # cut between rows first, the rest of the page got a second header
        # over the next tall row --, and only where at least 3 lines of it
        # stay on the page (splitInRow, pt), else between rows.
        arrhy_table = Table(arrhy_data, colWidths=[55*mm, 20*mm, 75*mm, 25*mm],
                            repeatRows=1, splitByRow=0, splitInRow=3 * 11 + 8)
        arrhy_table.setStyle(TableStyle([
            # Red is reserved for clinically abnormal status values; the
            # table itself uses the report's calm clinical navy treatment.
            ('BACKGROUND', (0, 0), (-1, 0), NAVY),
            ('TEXTCOLOR',  (0, 0), (-1, 0), colors.white),
            ('FONTNAME',   (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE',   (0, 0), (-1, -1), 9),
            ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, PANEL]),
            ('GRID', (0, 0), (-1, -1), 0.5, BORDER),
            ('VALIGN', (0, 0), (-1, -1), 'TOP'),
            ('PADDING', (0, 0), (-1, -1), 4),
        ]))
        story.append(arrhy_table)
    else:
        story.append(Paragraph("No significant arrhythmias detected during this recording.", body_style))

    # Build complete timeline events (Badge labels for auto-detection + exact Manual Markings)
    timeline_events = _build_timeline_events(
        session_dir,
        auto_segment_events=_report_auto_segment_events,
        metrics=_report_metrics,
    )
    print(f"[HolterReport] Total timeline events: {len(timeline_events)}")

    if timeline_events:
        story.append(Spacer(1, 6*mm))
        story.append(Paragraph("2B. EVENT TIMELINE", h2_style))
        timeline_rows = [[
            Paragraph("Time", arrhy_hdr_style),
            Paragraph("Label", arrhy_hdr_style),
            Paragraph("Source", arrhy_hdr_center)
        ]]
        seen_events = set()
        for event in timeline_events:
            t_str = _format_system_time(session_dir, float(event.get("timestamp", 0.0) or 0.0))
            lbl   = str(event.get("label", event.get("event_type", "Event")))
            src   = str(event.get("source", ""))
            dedup_key = (t_str, lbl, src)
            if dedup_key in seen_events:
                continue
            seen_events.add(dedup_key)
            t_para = Paragraph(t_str, arrhy_cell_style)
            lbl_para = Paragraph(lbl, arrhy_cell_style)
            src_para = Paragraph(src, arrhy_cell_center)
            timeline_rows.append([t_para, lbl_para, src_para])

        timeline_table = Table(timeline_rows, colWidths=[40*mm, 105*mm, 30*mm],
                               repeatRows=1)          # repeat header on each page
        timeline_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), TEAL),
            ('TEXTCOLOR',  (0, 0), (-1, 0), colors.white),
            ('FONTNAME',   (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE',   (0, 0), (-1, -1), 7),     # compact font
            ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#F5FAFF')]),
            ('GRID',       (0, 0), (-1, -1), 0.3, BORDER),
            ('VALIGN',     (0, 0), (-1, -1), 'MIDDLE'),
            ('PADDING',    (0, 0), (-1, -1), 2),     # tight padding for more rows per page
        ]))
        story.append(timeline_table)


    # Keep the complete HRV section together on its own page. This prevents
    # the heading/header row from being stranded at the bottom of the prior
    # numerical-summary page.
    _section('hrv_qt')
    story.append(PageBreak())

    #    HRV ANALYSIS                                                    
    story.append(Spacer(1, 15*mm))
    story.append(Paragraph("HEART RATE VARIABILITY SUMMARY (HRV)", title_style))
    story.append(HRFlowable(width="100%", thickness=2, color=ORANGE, spaceAfter=4*mm))

    sdnn  = summary.get('sdnn', 0)
    rmssd = summary.get('rmssd', 0)
    pnn50 = summary.get('pnn50', 0)
    triidx = summary.get('triidx', 0)
    vlf = summary.get('vlf_power', 0)
    lf = summary.get('lf_power', 0)
    hf = summary.get('hf_power', 0)
    lf_hf = summary.get('lf_hf_ratio', 0)
    # NN band powers in ms^2 (1 decimal), the live worker's in s^2 (3);
    # "--" when the frequency domain could not be worked out (_fd_invalid)
    _pf2, _pu2 = ('.1f', ' ms\u00b2') if summary.get('hrv_source') == 'nn' else ('.3f', '')
    _fd_none = _fd_invalid(summary)
    _fd_txt = lambda v: '--' if _fd_none else f"{v:{_pf2}}{_pu2}"

    def hrv_status(sdnn):
        if sdnn > 100: return 'Normal', GREEN
        if sdnn > 50:  return 'Borderline', colors.orange
        return 'Reduced', RED

    hrv_label, hrv_color = hrv_status(sdnn)

    hrv_data = [
        ['Metric', 'Value', 'Reference', 'Status'],
        ['SDNN',   f"{sdnn:.1f} ms",  '>100 ms',  hrv_label],
        ['rMSSD',  f"{rmssd:.1f} ms", '>42 ms',   'Normal' if rmssd > 42 else 'Low'],
        ['pNN50',  f"{pnn50:.2f}%",   '>20%',     'Normal' if pnn50 > 20 else 'Low'],
        ['TriIdx', f"{triidx:.2f}",   'Higher is better', '--'],
        ['VLF',    _fd_txt(vlf), '0.0033-0.04 Hz',   '--'],
        ['LF',     _fd_txt(lf),  '0.04-0.15 Hz',     '--'],
        ['HF',     _fd_txt(hf),  '0.15-0.40 Hz',     '--'],
        ['LF/HF',  '--' if _fd_none else f"{lf_hf:.3f}",    'Balance marker',   '--'],
    ]
    hrv_table = Table(hrv_data, colWidths=[40*mm, 35*mm, 35*mm, 30*mm])
    hrv_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), NAVY),
        ('TEXTCOLOR',  (0, 0), (-1, 0), colors.white),
        ('FONTNAME',   (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTNAME',   (0, 1), (0, -1), 'Helvetica-Bold'),
        ('FONTSIZE',   (0, 0), (-1, -1), 9),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, LIGHT]),
        ('GRID', (0, 0), (-1, -1), 0.5, BORDER),
        ('TEXTCOLOR', (3, 1), (3, 1), hrv_color),
        ('PADDING', (0, 0), (-1, -1), 7),
    ]))
    story.append(hrv_table)
    story.append(Spacer(1, 10*mm))
    
    #    QT / QTC ANALYSIS                                               
    story.append(Spacer(1, 15*mm))
    story.append(Paragraph("QT / QTc ANALYSIS", title_style))
    story.append(HRFlowable(width="100%", thickness=2, color=ORANGE, spaceAfter=4*mm))
    
    interval_stats = _compute_interval_stats(session_dir, _report_auto_segment_events)

    story.append(Paragraph("3. ECG INTERVAL STATISTICS", h1_style))
    story.append(HRFlowable(width="100%", thickness=1, color=ORANGE, spaceAfter=2*mm))

    int_data = [['Interval', 'Mean', 'Std Dev', 'Min', 'Max', 'Normal Range']]
    for label, key, ref in [
        ('PR Interval',  'pr_ms',  '120--200 ms'),
        ('QRS Duration', 'qrs_ms', '60--120 ms'),
        ('QT Interval',  'qt_ms',  '350--450 ms'),
        ('QTc Interval', 'qtc_ms', '<440 ms'),
    ]:
        vals = interval_stats.get(key, [])
        if vals:
            int_data.append([label,
                             f"{np.mean(vals):.0f} ms",
                             f"{np.std(vals):.0f} ms",
                             f"{np.min(vals):.0f} ms",
                             f"{np.max(vals):.0f} ms",
                             ref])
        else:
            int_data.append([label, '--', '--', '--', '--', ref])

    # QRS axis (axis_detection, with the ischemia findings): Mean = dominant
    # axis, Std = spread around it, Min / Max = 5th - 95th percentile.
    from .axis_detection import AXIS_NORMAL_RANGE, AXIS_SHORT
    _axis = _load_ischemia(session_dir).get('axis') or {}
    if _axis.get('dominant') is not None:
        _lo, _hi = _axis.get('range') or (_axis['dominant'], _axis['dominant'])

        def _axis_deg(v):
            return f"{(float(v) + 180.0) % 360.0 - 180.0:+.0f}°"
        int_data.append(['QRS Axis',
                         f"{_axis_deg(_axis['dominant'])} {AXIS_SHORT.get(_axis.get('category'), '')}",
                         f"{float(_axis.get('sd', 0.0) or 0.0):.0f}°",
                         _axis_deg(_lo), _axis_deg(_hi), AXIS_NORMAL_RANGE])
    else:
        int_data.append(['QRS Axis', '--', '--', '--', '--', AXIS_NORMAL_RANGE])

    int_table = Table(int_data, colWidths=[35*mm, 22*mm, 22*mm, 22*mm, 22*mm, 32*mm])
    int_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), TEAL),
        ('TEXTCOLOR',  (0, 0), (-1, 0), colors.white),
        ('FONTNAME',   (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTNAME',   (0, 1), (0, -1), 'Helvetica-Bold'),
        ('FONTSIZE',   (0, 0), (-1, -1), 9),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, LIGHT]),
        ('GRID', (0, 0), (-1, -1), 0.5, BORDER),
        ('PADDING', (0, 0), (-1, -1), 7),
    ]))
    story.append(int_table)

    # Axis Deviation events (>= 30 s outside -30 to +90 deg), only when there are any.
    _axis_events = _axis.get('events') or []
    if _axis_events:
        story.append(Spacer(1, 4*mm))
        story.append(Paragraph("QRS Axis Deviation", h2_style))
        _ax_rows = [['Index', 'Type', 'Axis', 'Lowest', 'Highest', 'Start - End', 'Duration']]
        for _i, _e in enumerate(_axis_events, start=1):
            _ax_rows.append([
                str(_i), _e.get('label', ''), _axis_deg(_e['axis']),
                _axis_deg(_e['axis_min']), _axis_deg(_e['axis_max']),
                f"{_format_system_time(session_dir, float(_e['start_sec']))} - "
                f"{_format_system_time(session_dir, float(_e['end_sec']))}",
                _sec_to_hms(float(_e['end_sec']) - float(_e['start_sec'])),
            ])
        _ax_table = Table(_ax_rows, colWidths=[12*mm, 36*mm, 16*mm, 16*mm, 16*mm, 40*mm, 20*mm],
                          repeatRows=1)
        _ax_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), TEAL),
            ('TEXTCOLOR',  (0, 0), (-1, 0), colors.white),
            ('FONTNAME',   (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE',   (0, 0), (-1, -1), 8),
            ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, LIGHT]),
            ('GRID', (0, 0), (-1, -1), 0.5, BORDER),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('PADDING', (0, 0), (-1, -1), 4),
        ]))
        story.append(_ax_table)

    # R-on-T PVC (ectopic_beats_detector.mark_r_on_t), only when there are
    # any: how many, and a 10 s Lead II strip of the one most inside the T
    # wave (the lowest R-on-T index) with its system time, index, coupling
    # and QT. Not in the Arrhythmia Summary table: PVCs are not listed there.
    _r_on_t_beats = locals().get('_r_on_t_beats') or []
    if _r_on_t_beats:
        try:
            from .ectopic_beats_detector import R_ON_T_INDEX
            _ront = min(_r_on_t_beats, key=lambda b: float(b.get('r_on_t_index', 9.0)))
            _ront_t = float(_ront['timestamp'])
            story.append(Spacer(1, 4*mm))
            story.append(Paragraph("R-on-T PVC", h2_style))
            story.append(Paragraph(
                f"<b>{len(_r_on_t_beats)}</b> R-on-T PVC{'s' if len(_r_on_t_beats) != 1 else ''}: a PVC "
                f"starting inside the T wave of the beat before it (coupling interval / QT &lt; "
                f"{R_ON_T_INDEX:.2f}). Shown: <b>{_format_system_time(session_dir, _ront_t)}</b> - "
                f"R-on-T index <b>{float(_ront['r_on_t_index']):.2f}</b> "
                f"(coupling {int(_ront.get('r_on_t_coupling_ms', 0))} ms, QT {int(_ront.get('r_on_t_qt_ms', 0))} ms).",
                body_style))
            _ront_png = _r_on_t_strip_png(session_dir, _ront_t)
            if _ront_png:
                story.append(Spacer(1, 2*mm))
                story.append(Image(_ront_png, width=180*mm, height=46*mm))

            # List every detector-marked R-on-T beat below the representative
            # strip.  The rows come directly from the same R-on-T PVC beat
            # records used for the count and the displayed strip; no separate
            # event-detection logic is introduced for the report.
            _ront_rows = [['Occurring Time', 'Beat']]
            for _beat in sorted(_r_on_t_beats,
                                key=lambda b: float(b.get('timestamp', 0.0) or 0.0)):
                _ront_rows.append([
                    _format_system_time(session_dir, float(_beat.get('timestamp', 0.0) or 0.0)),
                    'R-on-T PVC',
                ])
            _ront_table = Table(_ront_rows, colWidths=[75*mm, 100*mm], repeatRows=1)
            _ront_table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), TEAL),
                ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
                ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                ('FONTSIZE', (0, 0), (-1, -1), 8),
                ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, LIGHT]),
                ('GRID', (0, 0), (-1, -1), 0.5, BORDER),
                ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
                ('PADDING', (0, 0), (-1, -1), 4),
            ]))
            story.append(Spacer(1, 3*mm))
            story.append(_ront_table)
        except Exception as _ront_e:
            print(f"[HolterReport] R-on-T section skipped: {_ront_e}")

    #    QT REPORT (2026-12-07, the user: before Full Disclosure, as a clinical
    #    Holter's QT report): the UTILITIES > QT Dispersion page's measurement
    #    (qt_dispersion: the QT of each lead on every 10 s frame's 12 median
    #    beats) -- the QT, QTc, QTd and QTcd histograms with the page's
    #    figures, then an hourly table (HR, QT, QTc, QTd, QTcd min / average /
    #    max) and its total. The average of the measured leads, Bazett, every
    #    heart rate: the page's defaults (the boxes' titles name the leads --
    #    "Leads: Average", was "Channel: Average" until 2026-12-08, the user --
    #    and the formula; no method note under the title -- the user took it
    #    out, the same day). A frame in Atrial Flutter has no QT (2026-12-08),
    #    nor one whose signal can't be read (qt_dispersion.WHY_UNREADABLE), as
    #    on the page; the hourly HR counts every readable frame. Not worked
    #    out when unticked in EDIT PREVIEW.
    try:
        _qt_result = _load_qt_dispersion(session_dir) if 'qt_report' in _sections_on else None
        if _qt_result is not None:
            from .qt_dispersion import QT_HIST, QTD_HIST, frame_values, hist_counts, share_rows
            _section('qt_report')
            story.append(PageBreak())
            story.append(Paragraph("QT REPORT", title_style))
            story.append(HRFlowable(width="100%", thickness=2, color=ORANGE, spaceAfter=2*mm))
            story.append(Spacer(1, 2*mm))
            # no QT in an Atrial Flutter frame (qt_dispersion.rhythm_frames;
            # its segments auto or manual, whether or not "Auto Arrhythmia
            # Detection" was clicked)
            from .qt_dispersion import rhythm_frames
            from .pqrst_measure import NO_QT_RHYTHMS
            from .auto_segment_edits import rhythm_spans
            _qt_all = rhythm_frames(_qt_result.get('frames') or [], rhythm_spans(session_dir, NO_QT_RHYTHMS))
            _qt_frames = [(f, frame_values(f, None, qtc_formula)) for f in _qt_all]
            _qt_frames = [(f, v) for f, v in _qt_frames if v is not None]

            def _qt_when(_sec):
                """'@D1 HH:MM:SS': the recording's day number and the system time."""
                if _hour_start:
                    _d0 = datetime.fromtimestamp(_hour_start).date()
                    _d = datetime.fromtimestamp(_hour_start + float(_sec))
                    return f"@D{(_d.date() - _d0).days + 1} {_d.strftime('%H:%M:%S')}"
                return '@' + _format_system_time(session_dir, float(_sec))

            for _key, _label, _spec, _title in (
                    ('qt', 'QT', QT_HIST, 'QT (Leads: Average)'),
                    ('qtc', 'QTc', QT_HIST, f'QTc (Leads: Average, {qtc_formula})'),
                    ('qtd', 'QTd', QTD_HIST, 'QTd'),
                    ('qtcd', 'QTcd', QTD_HIST, f'QTcd ({qtc_formula})')):
                _vals = [(float(v[_key]), float(f[0])) for f, v in _qt_frames if v.get(_key) is not None]
                if _vals:
                    _x = [v for v, _t in _vals]
                    _hi_v, _hi_t = max(_vals)
                    _lo_v, _lo_t = min(_vals)
                    _lines = [f"{_t}:  {_p:.2f}%" for _t, _p in share_rows(_x, _key)]
                    _lines += [f"Mean {_label}:  {sum(_x) / len(_x):.0f} ms",
                               f"Max {_label}:  {_hi_v:.0f} ms {_qt_when(_hi_t)}",
                               f"Min {_label}:  {_lo_v:.0f} ms {_qt_when(_lo_t)}"]
                    _note = None
                else:
                    _lines, _note = [f"No {_label} measured"], f"No {_label} measured"
                story.append(_QtHistRow(hist_counts([v for v, _t in _vals], _spec), _spec, _title,
                                        _lines, _note))
                story.append(Spacer(1, 1.5*mm))

            # the hourly table: one row per hour of the recording (as the
            # hourly statistics sheet). HR: every frame of that hour with a
            # heart rate, its QT measured or not (Atrial Flutter, an
            # irregular RR, a wide QRS ...; 2026-12-08, the user -- was the
            # frames with a QT only), not a frame whose signal can't be read
            # (qt_dispersion.WHY_UNREADABLE). QT, QTc, QTd, QTcd: the frames
            # with a QT in that hour.
            from .qt_dispersion import WHY_UNREADABLE
            _qt_hr = [(f, float(f[2])) for f in _qt_all if f[2] and not str(f[6]).startswith(WHY_UNREADABLE)]
            _qt_hours = {}
            for f, _hr in _qt_hr:
                _qt_hours.setdefault(int(float(f[0]) // 3600), ([], []))[0].append(_hr)
            for f, v in _qt_frames:
                _qt_hours.setdefault(int(float(f[0]) // 3600), ([], []))[1].append(v)

            def _qt_min_avg_max(_x):
                return [f"{min(_x):.0f}", f"{sum(_x) / len(_x):.0f}", f"{max(_x):.0f}"] if _x else ['--', '--', '--']

            def _qt_cells(_hrs, _vs):
                _out = _qt_min_avg_max(_hrs)
                for _k in ('qt', 'qtc', 'qtd', 'qtcd'):
                    _out += _qt_min_avg_max([float(v[_k]) for v in _vs if v.get(_k) is not None])
                return _out

            _qt_rows = [['Start time', 'HR (bpm)', '', '', 'QT (ms)', '', '', 'QTc (ms)', '', '',
                         'QTd (ms)', '', '', 'QTcd (ms)', '', ''],
                        [''] + ['Min', 'Avg', 'Max'] * 5]
            for _h in range(_detail_hours):
                _hv = _qt_hours.get(_h)
                _qt_rows.append([_hour_label(_h)] + (_qt_cells(*_hv) if _hv else [''] * 15))
            _qt_rows.append(['Total'] + (_qt_cells([_hr for _f, _hr in _qt_hr], [v for _f, v in _qt_frames])
                                         if _qt_hr or _qt_frames else ['--'] * 15))
            _qt_table = Table(_qt_rows, colWidths=[24*mm] + [10.4*mm] * 15, repeatRows=2)
            _qt_table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 1), GRAY),
                ('TEXTCOLOR', (0, 0), (-1, 1), DARK),
                ('FONTNAME', (0, 0), (-1, 1), 'Helvetica-Bold'),
                ('FONTSIZE', (0, 0), (-1, 1), 6.8),
                ('FONTSIZE', (0, 2), (-1, -1), 7.0),
                ('SPAN', (0, 0), (0, 1)),
                ('SPAN', (1, 0), (3, 0)), ('SPAN', (4, 0), (6, 0)), ('SPAN', (7, 0), (9, 0)),
                ('SPAN', (10, 0), (12, 0)), ('SPAN', (13, 0), (15, 0)),
                ('GRID', (0, 0), (-1, -1), 0.4, BORDER),
                ('LINEAFTER', (0, 0), (0, -1), 0.8, DARK),
                ('LINEAFTER', (3, 0), (3, -1), 0.8, DARK), ('LINEAFTER', (6, 0), (6, -1), 0.8, DARK),
                ('LINEAFTER', (9, 0), (9, -1), 0.8, DARK), ('LINEAFTER', (12, 0), (12, -1), 0.8, DARK),
                ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
                ('ROWBACKGROUNDS', (0, 2), (-1, -2), [colors.white, GRAY]),
                ('BACKGROUND', (0, -1), (-1, -1), GRAY),
                ('FONTNAME', (0, -1), (-1, -1), 'Helvetica-Bold'),
                ('LINEABOVE', (0, -1), (-1, -1), 0.8, DARK),
                ('PADDING', (0, 0), (-1, -1), 2.0),
            ]))
            story.append(Spacer(1, 2*mm))
            story.append(_qt_table)
    except Exception as _qt_e:
        print(f"[HolterReport] QT REPORT page skipped: {_qt_e}")

    # TODO: Re-enable the Sleep Apnea report when the Utilities page is
    # brought back. The original implementation is retained below as a
    # commented reference and is intentionally inactive for current reports.
    '''
    #    SLEEP APNEA REPORT (2026-12-08, the user: after the QT REPORT, laid
    #    out as a clinical Holter's sleep apnea page): the UTILITIES > Sleep
    #    Apnea page's screening as that page shows it
    #    (holter_utilities.sleep_apnea_summary -- its events after the
    #    doctor's Delete / Clear, the index per analysed hour, the Conclusion
    #    the doctor saved there, else the proposed one). The trends
    #    (_SaTrendChart: the screening's heart rate with the events, the HRV
    #    tab's SDNN / SDNNIDX / rMSSD), the event figures and the Day / Night
    #    HRV (_sa_day_night) in the recording's Day / Night hours (RECORD
    #    SETTINGS > HRV Setting, load_day_night_hours). No page while the
    #    recording is not analysed, nor when unticked in EDIT PREVIEW.
    try:
        from .panels.holter_utilities import sleep_apnea_summary
        _sa = sleep_apnea_summary(session_dir) if 'sleep_apnea' in _sections_on else None
        if _sa is not None:
            from .holter_helpers import _recording_start_time
            from .panels.holter_hrv import recording_nn, hrv_tendency
            from .panels.holter_record_settings import load_day_night_hours
            _sa_dur = float(_sa['screen']['duration_sec'] or summary.get('duration_sec', 0) or 0)
            _sa_start = _recording_start_time(session_dir) or _hour_start
            _sa_nn = recording_nn(os.path.join(session_dir, 'recording.ecgh'))
            _sa_trends = hrv_tendency(_sa_nn, _sa_dur) if _sa_nn is not None else {}
            _sa_hours = load_day_night_hours(session_dir)
            _sa_dn = _sa_day_night(_sa_nn, _sa_start, _sa_dur, _sa_hours['day'], _sa_hours['night'])
            _section('sleep_apnea')
            story.append(PageBreak())
            story.append(Paragraph("SLEEP APNEA REPORT", title_style))
            story.append(HRFlowable(width="100%", thickness=2, color=ORANGE, spaceAfter=2*mm))
            story.append(Spacer(1, 1*mm))
            story.append(_SaTrendChart(_sa['screen']['hr'], _sa['events'], _sa_trends, _sa_dur, _sa_start))
            story.append(Spacer(1, 3*mm))

            def _sa_when(_sec):
                """'D1 HH:MM:SS': the recording's day number and the system time."""
                if _sa_start:
                    _d0 = datetime.fromtimestamp(_sa_start).date()
                    _d = datetime.fromtimestamp(_sa_start + float(_sec))
                    return f"D{(_d.date() - _d0).days + 1} {_d.strftime('%H:%M:%S')}"
                return _sec_to_hms(float(_sec))

            def _sa_hms(_sec):
                _sec = int(round(_sec))
                return f"{_sec // 3600:02d}:{_sec % 3600 // 60:02d}:{_sec % 60:02d}"

            def _sa_ms(_sec):
                _sec = int(round(_sec))
                return f"{_sec // 60:02d}:{_sec % 60:02d}"

            _ev = _sa['events']
            _ev_durs = [float(e['end']) - float(e['start']) for e in _ev]
            _longest = max(range(len(_ev)), key=lambda i: _ev_durs[i]) if _ev else None
            _hours = float(_sa['hours'])
            _analysed = f"{_hours:.1f} h of {_sa_dur / 3600.0:.1f} h"
            if _hours < float(_sa['min_hours']):
                _analysed += f" (under {float(_sa['min_hours']):.0f} h)"
            _left = [
                ('Night range', f"{_sa_hours['night'][0]:02d}-{_sa_hours['night'][1]:02d} h"),
                ('Night duration', _sa_hms(_sa_dn['night_sec']) if _sa_dn['night_sec'] > 0 else '--'),
                ('Total suspected sleep apnea events', str(len(_ev))),
                ('Total duration of the events', _sa_hms(sum(_ev_durs)) if _ev else '--'),
                ('Longest event at', _sa_when(_ev[_longest]['start']) if _ev else '--'),
                ('Duration of the longest event', _sa_ms(_ev_durs[_longest]) + ' (mm:ss)' if _ev else '--'),
                ('Events per analysed hour', f"{float(_sa['index']):.1f} / h ({_sa['band']})" if _hours > 0 else '--'),
                ('Event duration per analysed hour', _sa_ms(sum(_ev_durs) / _hours) + ' (mm:ss) / h'
                 if _hours > 0 and _ev else '--'),
                ('Sinus rhythm analysed', _analysed),
            ]

            def _sa_v(_x, _signed=False):
                if _x is None:
                    return '--'
                return f"{_x:+.0f} ms" if _signed else f"{_x:.0f} ms"

            _right = [('Day range', f"{_sa_hours['day'][0]:02d}-{_sa_hours['day'][1]:02d} h")]
            for _k, _name in (('sdnn', 'SDNN'), ('sdnnidx', 'SDNNIDX'), ('rmssd', 'rMSSD')):
                _dv, _nv = _sa_dn['day'].get(_k), _sa_dn['night'].get(_k)
                _right += [(f"Day {_name}", _sa_v(_dv)), (f"Night {_name}", _sa_v(_nv)),
                           (f"Day-Night {_name}", _sa_v(_dv - _nv if _dv is not None and _nv is not None else None,
                                                         _signed=True))]
            _n = max(len(_left), len(_right))
            _left += [('', '')] * (_n - len(_left))
            _right += [('', '')] * (_n - len(_right))
            _sa_rows = [['Sleep apnea screening (ECG)', '', 'Day / Night HRV', '']]
            _sa_rows += [[a, b, c, d] for (a, b), (c, d) in zip(_left, _right)]
            _sa_table = Table(_sa_rows, colWidths=[53*mm, 37*mm, 48*mm, 37*mm])
            _sa_table.setStyle(TableStyle([
                ('SPAN', (0, 0), (1, 0)), ('SPAN', (2, 0), (3, 0)),
                ('BACKGROUND', (0, 0), (-1, 0), GRAY),
                ('TEXTCOLOR', (0, 0), (-1, -1), DARK),
                ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                ('FONTNAME', (1, 1), (1, -1), 'Helvetica-Bold'),
                ('FONTNAME', (3, 1), (3, -1), 'Helvetica-Bold'),
                ('FONTSIZE', (0, 0), (-1, -1), 7.4),
                ('ALIGN', (0, 0), (-1, 0), 'CENTER'),
                ('GRID', (0, 0), (-1, -1), 0.4, BORDER),
                ('LINEAFTER', (1, 0), (1, -1), 0.8, DARK),
                ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, GRAY]),
                ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
                ('PADDING', (0, 0), (-1, -1), 2.2),
            ]))
            story.append(_sa_table)
            from xml.sax.saxutils import escape as _xml_escape
            story.append(Spacer(1, 3*mm))
            # "Sleep Apnea Conclusion:" (2026-12-09, the user; was "Conclusion:")
            story.append(Paragraph("<b>Sleep Apnea Conclusion:</b>", body_style))
            _sa_concl = Paragraph(_xml_escape(_sa['conclusion']).replace('\n', '<br/>'), body_style)
            _sa_concl_h = _sa_concl.wrap(175*mm - 8*mm, 1000*mm)[1]
            _sa_concl_t = Table([[_sa_concl]], colWidths=[175*mm], rowHeights=[max(16*mm, _sa_concl_h + 6*mm)])
            _sa_concl_t.setStyle(TableStyle([('BOX', (0, 0), (-1, -1), 0.6, BORDER),
                                             ('VALIGN', (0, 0), (-1, -1), 'TOP'),
                                             ('LEFTPADDING', (0, 0), (-1, -1), 4*mm),
                                             ('RIGHTPADDING', (0, 0), (-1, -1), 4*mm),
                                             ('TOPPADDING', (0, 0), (-1, -1), 3*mm)]))
            story.append(_sa_concl_t)
    except Exception as _sa_e:
        print(f"[HolterReport] SLEEP APNEA REPORT page skipped: {_sa_e}")
    '''

    #    HEART RATE TREND REPORT: the Utilities > HR Trend page, with the
    #    full-recording rate and rhythm lanes (hr_trend.calculate_hr_trend:
    #    the app's HR trend minutes, page 1's Min / Max / Avg HR and pauses;
    #    _HrTrendReportChart), as a clinical Holter's heart-rate section:
    #    Min / Max / Avg and Sinus Min / Max HR, the trend (one row per day
    #    on a multi-day recording), one summary row per kind of event
    #    (hr_trend.lane_summary) and the hourly heart rate. Every time with
    #    its day on a multi-day recording (hr_trend.clock_text). (2026-12-29,
    #    E98, the user: "all implement kr do as per standard 12 lead holter
    #    reports ke according" -- was one table row per event and pause,
    #    times without a day, the Bradycardia / Tachycardia episodes in the
    #    top table, no Sinus Min / Max, no hourly heart rate.)
    try:
        from reportlab.platypus import KeepTogether
        from .hr_trend import calculate_hr_trend, clock_text
        _hr_trend = calculate_hr_trend(session_dir) if 'hr_trend' in _sections_on else None
        if _hr_trend is not None:
            _section('hr_trend')
            story.append(PageBreak())
            story.append(Paragraph("HEART RATE TREND", title_style))
            story.append(HRFlowable(width="100%", thickness=2, color=ORANGE, spaceAfter=2*mm))
            story.append(Spacer(1, 2*mm))
            _hr_start = _report_recording_start_time(session_dir) or _hr_trend.get('start_epoch')
            _hr_multi = bool(_hr_trend.get('multi_day'))
            _hr_clock = lambda sec: clock_text(_hr_start, float(sec), _hr_multi)
            _hr_fmt = lambda value: '--' if value is None else f"{float(value):.0f} bpm"
            # Min / Max with the time of the stretch, as page 1 prints them
            # (2026-12-28, E98)
            _hr_at = lambda value, at: (_hr_fmt(value) if value is None or at is None
                                        else f"{_hr_fmt(value)} @ {_hr_clock(at)}")
            _hr_point = lambda point: _hr_at(*point) if point else '--'     # hr_focus's (bpm, s)
            _hr_summary = Table([
                ['Min HR', 'Max HR', 'Avg HR', 'Sinus Min HR', 'Sinus Max HR'],
                [_hr_at(_hr_trend.get('min_hr'), _hr_trend.get('min_hr_t')),
                 _hr_at(_hr_trend.get('max_hr'), _hr_trend.get('max_hr_t')), _hr_fmt(_hr_trend.get('avg_hr')),
                 _hr_point(_hr_trend.get('sinus_min')), _hr_point(_hr_trend.get('sinus_max'))],
            ], colWidths=[36*mm] * 5)
            _hr_summary.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), GRAY), ('TEXTCOLOR', (0, 0), (-1, 0), DARK),
                ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'), ('FONTNAME', (0, 1), (-1, 1), 'Helvetica-Bold'),
                ('FONTSIZE', (0, 0), (-1, -1), 7.5), ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                ('GRID', (0, 0), (-1, -1), 0.4, BORDER), ('PADDING', (0, 0), (-1, -1), 3),
            ]))
            story.append(_hr_summary)
            story.append(Spacer(1, 2*mm))
            if _hr_multi:
                # one 24 h row per day, all on the same scale (each its own
                # flowable: the rows run on to the next page)
                for _w0, _w1, _day in _hr_trend_day_windows(_hr_start, _hr_trend.get('recording_sec', 0.0)):
                    story.append(_HrTrendReportChart(_hr_trend, _hr_start, window=(_w0, _w1),
                                                     title=f"Heart Rate Trend - {_day}",
                                                     height_mm=HR_TREND_DAY_ROW_MM))
                    story.append(Spacer(1, 1.5*mm))
            else:
                story.append(_HrTrendReportChart(_hr_trend, _hr_start))
                story.append(Spacer(1, 2*mm))

            # the event summary: one row per kind (hr_trend.lane_summary);
            # every event stays in the lanes above and in the app
            def _hr_span_text(span):
                if not span:
                    return '--'
                return f"{_hr_duration_text(span[0])}\n{_hr_clock(span[1])} - {_hr_clock(span[2])}"

            def _hr_rate_text(point):
                return '--' if not point else f"{point[0]:.0f} bpm\n{_hr_clock(point[1])}"

            _hr_rows = [['Event', 'Episodes', 'Total time', '% of\nrecording', 'Longest episode',
                         'Fastest\n(mean HR)', 'Slowest\n(mean HR)', 'First onset']]
            for _row in _hr_trend.get('summary', []):
                _pause_row = _row['total_sec'] is None
                _longest = _row['longest']
                _hr_rows.append([
                    _row['name'], str(_row['episodes']),
                    '--' if _pause_row else _hr_duration_text(_row['total_sec']),
                    '--' if _pause_row else f"{_row['percent']:.2f}%",
                    (f"{_longest[0]:.2f} s\n{_hr_clock(_longest[1])}" if _pause_row and _longest
                     else _hr_span_text(_longest)),
                    _hr_rate_text(_row['fastest']), _hr_rate_text(_row['slowest']),
                    '--' if _row['first'] is None else _hr_clock(_row['first']),
                ])
            _hr_event_table = Table(_hr_rows, colWidths=[24*mm, 15*mm, 19*mm, 16*mm, 39*mm, 22*mm, 22*mm, 22*mm],
                                    repeatRows=1)
            _hr_event_table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), GRAY), ('TEXTCOLOR', (0, 0), (-1, 0), DARK),
                ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'), ('FONTNAME', (0, 1), (0, -1), 'Helvetica-Bold'),
                ('GRID', (0, 0), (-1, -1), 0.4, BORDER),
                ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, GRAY]), ('FONTSIZE', (0, 0), (-1, -1), 7),
                ('LEADING', (0, 0), (-1, -1), 8.4), ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                ('ALIGN', (0, 1), (0, -1), 'LEFT'), ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
                ('PADDING', (0, 0), (-1, -1), 2.5),
            ]))
            story.append(KeepTogether([Paragraph("Event summary", h2_style), _hr_event_table]))
            story.append(Spacer(1, 2*mm))

            # the hourly heart rate: the hourly statistics sheet's rows (k h
            # from the start), page 1's Min / Max / Avg rule hour by hour
            # (report_generator.hourly_hr) and the hour's part of the
            # Tachycardia / Bradycardia episodes
            _hr_rec_sec = float(_hr_trend.get('recording_sec', 0.0) or 0.0)
            _hr_hours = [['Hour', 'Min HR', 'Min HR time', 'Avg HR', 'Max HR', 'Max HR time',
                          f"Tachycardia\n(> {TACHY_BPM:.0f} bpm)", f"Bradycardia\n(< {BRADY_BPM:.0f} bpm)"]]
            for _hour in _hr_trend.get('hourly', []):
                _label = _hr_clock(_hour['start'])
                if _hour['end'] < _hour['start'] + 3600.0 - 1e-6:   # a last, partial hour: "start -" over its end
                    _label += ' -\n' + _hr_clock(_hr_rec_sec)
                if _hour['avg'] is None:                          # no readable beat pair in it: blank, as the sheet
                    _hr_hours.append([_label] + [''] * 7)
                    continue
                _hr_hours.append([
                    _label, _hr_fmt(_hour['min']), '--' if _hour['min_t'] is None else _hr_clock(_hour['min_t']),
                    _hr_fmt(_hour['avg']), _hr_fmt(_hour['max']),
                    '--' if _hour['max_t'] is None else _hr_clock(_hour['max_t']),
                    _hr_duration_text(_hour['tachy_sec']), _hr_duration_text(_hour['brady_sec']),
                ])
            _hr_hour_table = Table(_hr_hours, colWidths=[26*mm, 18*mm, 24*mm, 18*mm, 18*mm, 24*mm, 26*mm, 26*mm],
                                   repeatRows=1)
            _hr_hour_table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), GRAY), ('TEXTCOLOR', (0, 0), (-1, 0), DARK),
                ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'), ('FONTNAME', (0, 1), (0, -1), 'Helvetica-Bold'),
                ('GRID', (0, 0), (-1, -1), 0.4, BORDER),
                ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, GRAY]), ('FONTSIZE', (0, 0), (-1, -1), 7),
                ('LEADING', (0, 0), (-1, -1), 8.4), ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'), ('PADDING', (0, 0), (-1, -1), 2.5),
            ]))
            story.append(Paragraph("Hourly heart rate", h2_style))
            story.append(_hr_hour_table)
            # no explanatory note under the tables (2026-12-29, E98, the
            # user: "ye paragrapgh mt do" -- was a paragraph on how the
            # values are read)
    except Exception as _hr_e:
        print(f"[HolterReport] HEART RATE TREND page skipped: {_hr_e}")

    #    HEART RATE TURBULENCE REPORT: legacy block retained for old cached
    #    section files; the current EDIT PREVIEW section is HR Trend.
    #    UTILITIES > HRT, placed after the Sleep Apnea page.
    try:
        from .hrt_analysis import hrt_from_session
        _hrt = hrt_from_session(session_dir) if 'hrt' in _sections_on else None
        if _hrt is not None:
            _section('hrt')
            story.append(PageBreak())
            story.append(Paragraph("HEART RATE TURBULENCE (HRT)", title_style))
            story.append(HRFlowable(width="100%", thickness=2, color=ORANGE, spaceAfter=2*mm))
            story.append(Spacer(1, 2*mm))
            story.append(Paragraph(
                "HRT is calculated from isolated premature ventricular beats and the sinus RR intervals around them. "
                "The beat stream is the analysed 12-lead classification, including doctor-edited labels.", body_style))
            story.append(Spacer(1, 2*mm))
            story.append(_HrtReportChart(_hrt.get('tachogram'), _hrt.get('tachogram_min'), _hrt.get('tachogram_max')))
            story.append(Spacer(1, 3*mm))
            _to = '--' if _hrt.get('to') is None else f"{float(_hrt['to']):.2f}%"
            _ts = '--' if _hrt.get('ts') is None else f"{float(_hrt['ts']):.2f} ms/RR"
            _hrt_rows = [
                ['HRT Result', 'Value', 'Reference'],
                ['Turbulence Onset (TO)', _to, '< 0%'],
                ['Turbulence Slope (TS)', _ts, '> 2.5 ms/RR'],
                ['Eligible PVC events', str(_hrt.get('eligible_pvcs', 0)), '>= 5 for reliability'],
                ['Total PVC candidates', str(_hrt.get('total_pvcs', 0)), '--'],
                ['Status', str(_hrt.get('classification', 'Not reliable')), 'Physician review'],
            ]
            _hrt_table = Table(_hrt_rows, colWidths=[70*mm, 45*mm, 60*mm])
            _hrt_table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), GRAY),
                ('TEXTCOLOR', (0, 0), (-1, 0), DARK),
                ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                ('FONTNAME', (1, 1), (1, -1), 'Helvetica-Bold'),
                ('GRID', (0, 0), (-1, -1), 0.4, BORDER),
                ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, GRAY]),
                ('FONTSIZE', (0, 0), (-1, -1), 8),
                ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
                ('PADDING', (0, 0), (-1, -1), 4),
            ]))
            story.append(_hrt_table)
            if _hrt.get('events'):
                story.append(Spacer(1, 3*mm))
                _event_rows = [['Index', 'Start time', 'TO (%)', 'Event TS (ms/RR)', 'Coupling (ms)', 'Pause (ms)']]
                for _i, _event in enumerate(_hrt['events'], 1):
                    _event_rows.append([
                        str(_i), _format_system_time(session_dir, float(_event['timestamp'])),
                        f"{float(_event['to']):.2f}",
                        '--' if _event.get('ts') is None else f"{float(_event['ts']):.2f}",
                        f"{float(_event['coupling_ms']):.0f}", f"{float(_event['pause_ms']):.0f}",
                    ])
                _event_table = Table(_event_rows, colWidths=[15*mm, 35*mm, 25*mm, 35*mm, 30*mm, 25*mm], repeatRows=1)
                _event_table.setStyle(TableStyle([
                    ('BACKGROUND', (0, 0), (-1, 0), GRAY),
                    ('TEXTCOLOR', (0, 0), (-1, 0), DARK),
                    ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                    ('GRID', (0, 0), (-1, -1), 0.35, BORDER),
                    ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, GRAY]),
                    ('FONTSIZE', (0, 0), (-1, -1), 7),
                    ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                    ('PADDING', (0, 0), (-1, -1), 3),
                ]))
                story.append(_event_table)
            story.append(Spacer(1, 3*mm))
            story.append(Paragraph(
                "Reference: TO < 0% and TS > 2.5 ms/RR. HRT is not reliable when fewer than five eligible PVCs are available. "
                "This is an autonomic response measure and is not a standalone diagnosis.", small_style))
    except Exception as _hrt_e:
        print(f"[HolterReport] HRT REPORT page skipped: {_hrt_e}")

    #    ECG STRIPS (2026-12-11, the user): the strips added in Full Disclosure
    #    (Add Event) and the auto strips (Max / Min HR, pause, V / SV runs,
    #    sinus brady / tachy, AF and Flutter -- one strip each since 2026-12-30;
    #    the Max ST strips are on the ST ANALYSIS pages since 2026-12-28, E94)
    #    on the pages just above Full Disclosure -- report_strips.py
    #    (strip_flowables); no strips, no pages. Not drawn when unticked in
    #    EDIT PREVIEW. A horizontal strip on landscape pages (page template
    #    'Landscape', _build_with_page1_frame; 2026-12-18, E82).
    try:
        if 'strips' in _sections_on:
            from .report_strips import strip_flowables
            _section('strips')
            story.extend(strip_flowables(session_dir, title_style, body_style, small_style,
                                         ORANGE, BORDER, GRAY, DARK, landscape_template='Landscape'))
    except Exception as _strips_e:
        print(f"[HolterReport] ECG STRIPS pages skipped: {_strips_e}")

    #    FULL DISCLOSURE ECG STRIPS                                              
    # User requested: "all waves should be attached to the report for how many time it has run all 12 lead data should go with time stamp"
    # Not drawn when unticked in EDIT PREVIEW (its pages are most of the
    # build's time).
    ecgh_path = os.path.join(session_dir, 'recording.ecgh')
    if os.path.exists(ecgh_path) and 'full_disclosure' in _sections_on:
        _section('full_disclosure')
        story.append(PageBreak())
        # The waveform image already contains its own "Full Disclosure"
        # title. Keeping a second title flowable here can push the image to
        # the next page and leave an otherwise empty heading-only page.
        
        try:
            from .replay_engine import HolterReplayEngine
            from .panels.holter_widgets import display_filter_block
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
            
            engine = HolterReplayEngine(ecgh_path)
            dur = int(engine.duration_sec)
            
            chunk_sec = 60.0 # 1 minute per row
            rows_per_page = 30 # 30 minutes per page
            fs = engine.fs if hasattr(engine, 'fs') else 250

            def _full_disclosure_report_lead(start_sec, end_sec):
                """Lead II for the report's Full Disclosure page through
                the same display filter used by the live Full Disclosure
                strips.  Keep the read to one lead: the page itself prints
                Lead II only, although the recording contains all leads."""
                names = list(getattr(engine._reader, 'lead_names', []) or [])
                if 'II' not in names:
                    return np.zeros(0, dtype=float), float(getattr(engine._reader, 'fs', fs) or fs), end_sec
                fd_fs = float(getattr(engine._reader, 'fs', fs) or fs)
                actual_end = min(float(end_sec), float(engine.duration_sec))
                a0 = max(0.0, float(start_sec) - 2.0)
                a1 = min(float(engine.duration_sec), actual_end + 2.0)
                raw = engine._reader.read_range(a0, a1)
                if raw is None or raw.ndim != 2 or raw.shape[0] <= names.index('II'):
                    return np.zeros(0, dtype=float), fd_fs, actual_end
                x = np.asarray(raw[names.index('II')], dtype=float)
                if x.size < int(fd_fs):
                    return np.zeros(0, dtype=float), fd_fs, actual_end
                level = float(np.median(x))
                filtered = display_filter_block(
                    x - level, fd_fs, a0, baseline_on=True,
                    mask_spans_sec=None
                )[0] + level
                i0 = max(0, int(round((float(start_sec) - a0) * fd_fs)))
                n = max(0, int(round((actual_end - float(start_sec)) * fd_fs)))
                return filtered[i0:min(i0 + n, filtered.size)], fd_fs, actual_end
            
            # --- Load manually marked QRS beats (saved by Full Disclosure dialog) ---
            manual_beats = []  # list of {timestamp, label, color}
            manual_beats_path = os.path.join(session_dir, 'manual_beats.json')
            if os.path.exists(manual_beats_path):
                try:
                    with open(manual_beats_path, 'r') as _mb_f:
                        raw_beats = json.load(_mb_f)
                        manual_beats = [
                            mb for mb in raw_beats 
                            if mb.get('is_manual', False) or (mb.get('marking_mode') is not None) or (mb.get('batch_id') is not None)
                        ]
                    print(f"[HolterReport] Loaded {len(manual_beats)} manual beats from {manual_beats_path}")
                except Exception as _mb_e:
                    print(f"[HolterReport] Could not load manual beats: {_mb_e}")
                    manual_beats = []
            
            # A manual beat's colour is its letter's
            # (holter_full_disclosure.PARALLEL_LABEL_COLORS), as Full
            # Disclosure draws it, not the copy saved with it: a Conduction
            # beat saved orange (#FFA500) before 2026-12-17 prints blue too
            # (the user: "report me bhi Conduction ka rang neela kar do").
            # Without that map, the saved colour.
            import re as _re
            try:
                from . import holter_full_disclosure as _fd_module
                _beat_colors = dict(_fd_module.PARALLEL_LABEL_COLORS)
            except Exception:
                _fd_module, _beat_colors = None, {}

            n_chunks = int(np.ceil(dur / chunk_sec))
            if n_chunks == 0: n_chunks = 1

            source_mtime = os.path.getmtime(ecgh_path)
            if os.path.exists(manual_beats_path):
                source_mtime = max(source_mtime, os.path.getmtime(manual_beats_path))
            # The page image cache must be invalidated when report rendering
            # code changes; otherwise an already-generated continuation page
            # could keep the old repeated Full Disclosure title.
            try:
                source_mtime = max(source_mtime, os.path.getmtime(__file__))
            except OSError:
                pass
            # ... and, when there are manual beats, when their colours'
            # file changes (_beat_colors)
            if manual_beats and _fd_module is not None:
                try:
                    source_mtime = max(source_mtime, os.path.getmtime(_fd_module.__file__))
                except (OSError, TypeError, AttributeError):
                    pass
            
            # Iterate by pages
            for page_idx in range(int(np.ceil(n_chunks / rows_per_page))):
                start_chunk = page_idx * rows_per_page
                end_chunk = min((page_idx + 1) * rows_per_page, n_chunks)
                actual_rows = end_chunk - start_chunk
                
                # Scale height dynamically so short recordings don't create huge blank spaces
                # Every disclosure page uses the same physical canvas.  A
                # continuation page can contain fewer rows (for example one
                # final minute), but that row must retain the same height as
                # a row on a full page instead of being scaled to 1/30 of the
                # figure and then scaled down again in the PDF.
                fig_height = 10.5

                chart_path = os.path.join(session_dir, f'full_disclosure_page_{page_idx}.png')
                # Full-disclosure rendering is expensive. Reuse a page image
                # when the recording/markings have not changed since it was
                # generated; this makes repeated Generate Report clicks fast.
                if (os.path.exists(chart_path)
                        and os.path.getmtime(chart_path) >= source_mtime):
                    # Cached disclosure pages use the same full-page canvas as
                    # newly rendered pages.  The unused rows are blank, but a
                    # final one-row page must not be scaled down in the PDF.
                    story.append(Image(chart_path, width=190*mm, height=250*mm))
                    if page_idx < int(np.ceil(n_chunks / rows_per_page)) - 1:
                        story.append(PageBreak())
                    continue
                
                # Keep a 30-row grid on every page.  On a continuation page
                # only the rows backed by data are drawn; the remaining axes
                # stay blank.  This preserves the exact strip height and
                # waveform width used by the first disclosure page.
                fig, axes = plt.subplots(rows_per_page, 1,
                                         figsize=(8.27, fig_height),
                                         gridspec_kw={'hspace': 0.0})
                axes = list(np.atleast_1d(axes))
                
                # The Full Disclosure heading belongs to the first report
                # page only. Continuation pages contain waveform rows only so
                # the heading cannot overlap the first waveform row.
                if page_idx == 0:
                    fig.suptitle("Full Disclosure(Lead II)", fontsize=14,
                                 fontweight='bold', y=0.98 if actual_rows > 5 else 1.1)
                
                for r in range(actual_rows):
                    chunk_i = start_chunk + r
                    start_t = chunk_i * chunk_sec
                    end_t = start_t + chunk_sec
                    # Full Disclosure renders Lead II only. Reading one lead
                    # avoids decoding/processing all 12 channels for every
                    # minute. Use the same display filtering as the live
                    # Full Disclosure strip so the report does not print raw
                    # mains/noise bands.
                    ch2_data, fd_fs, actual_end = _full_disclosure_report_lead(start_t, end_t)
                    
                    if ch2_data is None or ch2_data.size == 0:
                        continue

                    x_time = np.linspace(start_t, actual_end, len(ch2_data))
                    
                    ax = axes[r]
                    # A thin dark grey trace, as Holter full disclosure pages
                    # print (2026-12-14, the user: "bhot dark dikh rhi ...
                    # light kro"): was black 0.5 pt, the page printed too
                    # dark (now 35-45 % less ink on a page at print size,
                    # each page's PNG ~10 % bigger). Only the line style:
                    # the signal, its scale per row and its noise are
                    # drawn as before.
                    ax.plot(x_time, ch2_data, color='#404040', linewidth=0.2)
                    
                    # --- Overlay manually marked QRS beats for this time window ---
                    if manual_beats:
                        # Compute y-range for placing label text above the waveform
                        y_min = float(np.min(ch2_data)) if len(ch2_data) > 0 else -1.0
                        y_max = float(np.max(ch2_data)) if len(ch2_data) > 0 else 1.0
                        y_range = y_max - y_min if (y_max - y_min) > 0 else 1.0
                        tick_top = y_max + y_range * 0.05   # slightly above the signal
                        text_y   = y_max + y_range * 0.15   # label sits above the tick
                        
                        for mb in manual_beats:
                            ts = float(mb.get('timestamp', -1.0))
                            if start_t <= ts < end_t:
                                lbl   = str(mb.get('label', 'N'))
                                # The colour of the label's letter
                                # (_beat_colors), else the stored hex color
                                # (#RRGGBB); converted to a
                                # matplotlib-compatible tuple
                                _letter = _re.search(r'\(([A-Z])\)$', lbl)
                                raw_col = ((_beat_colors.get(_letter.group(1)) if _letter else None)
                                           or str(mb.get('color', '#FF0000')))
                                try:
                                    import matplotlib.colors as mcolors
                                    marker_color = mcolors.to_rgba(raw_col)
                                except Exception:
                                    marker_color = 'red'
                                
                                # Draw a short vertical tick line at the QRS position
                                ax.axvline(x=ts, color=marker_color, linewidth=0.8,
                                           alpha=0.85, ymin=0.85, ymax=1.0)
                                
                                # Draw the beat label and its actual system time above the tick
                                beat_time_str = _format_system_time(session_dir, ts)
                                label_text = f"{lbl}\n{beat_time_str}"
                                ax.text(ts, text_y, label_text,
                                        color=marker_color, fontsize=3.5,
                                        ha='center', va='bottom',
                                        fontweight='bold', clip_on=True)

                                # Highlight the QRS peak segment on the waveform itself
                                qrs_start_t = ts - 0.06
                                qrs_end_t = ts + 0.06
                                mask = (x_time >= qrs_start_t) & (x_time <= qrs_end_t)
                                if np.sum(mask) >= 2:
                                    ax.plot(x_time[mask], ch2_data[mask], color=marker_color, linewidth=1.0)
                    
                    # Format timestamp
                    time_str = _format_system_time(session_dir, start_t)
                    
                    ax.set_ylabel(time_str, fontsize=6, rotation=0, labelpad=25, va='center')
                    ax.axis('off') # remove borders
                    
                    # Add back the ylabel so it stays visible even with axis('off')
                    ax.text(-0.01, 0.5, time_str, transform=ax.transAxes, 
                            fontsize=8, fontweight='bold', va='center', ha='right')

                # Do not let unused continuation rows contribute any visual
                # content; they simply reserve the same space as page 1.
                for blank_ax in axes[actual_rows:]:
                    blank_ax.axis('off')
                            
                if page_idx == 0:
                    # Keep the established first-page layout, including its
                    # title spacing and tight crop.
                    plt.tight_layout(rect=[0.05, 0.02, 0.98, 0.92])
                    plt.savefig(chart_path, dpi=140, bbox_inches='tight')
                else:
                    # A short continuation page must keep the same per-row
                    # height as a full page.  tight_layout on a very short
                    # figure consumes most of its height as fixed padding,
                    # compressing the remaining waveform into a thin line.
                    # Fixed margins preserve the waveform row geometry while
                    # leaving the unused lower page area blank.
                    fig.subplots_adjust(left=0.10, right=0.98,
                                        bottom=0.02, top=0.92, hspace=0.0)
                    plt.savefig(chart_path, dpi=140)
                plt.close(fig)
                
                # Scale Image height in PDF so it aligns cleanly at the top
                # Keep the image at full-page height even when this page has
                # only a partial set of rows; the unused lower area remains
                # blank and the waveform keeps its normal row geometry.
                pdf_img_height = 250 * mm
                story.append(Image(chart_path, width=190*mm, height=pdf_img_height))
                
                if page_idx < int(np.ceil(n_chunks / rows_per_page)) - 1:
                    story.append(PageBreak())
                    
        except Exception as e:
            print(f"Error generating full disclosure: {e}")
            story.append(Paragraph(f"Could not generate waveforms: {e}", body_style))


    # Only the sections ticked in EDIT PREVIEW, each with its PDF bookmark.
    # Page 1's own frame (7 mm from the top) only for a page with its own
    # heading box (the COMPREHENSIVE ECG SUMMARY page, the Summary Page):
    # any other section has the header line on page 1 too -- page 1 then in
    # the doc's margins, as doc.build() laid it out until 2026-12-18 (E82:
    # _build_with_page1_frame also gives the ECG STRIPS pages their
    # 'Landscape' template).
    story = _report_sections_story(doc, story, _section_starts, _sections_on)
    if _heading_pages_on:
        _build_with_page1_frame(doc, story, _draw_page_chrome, P1_FRAME_TOP_MM * mm, P1_FRAME_BOTTOM_MM * mm)
    else:
        _build_with_page1_frame(doc, story, _draw_page_chrome, doc.topMargin, doc.bottomMargin)
    print(f"[HolterReport] PDF saved: {output_path}")
    return output_path


#    Helper functions

def _generate_nn_histogram_plots(session_dir: str) -> Optional[list]:
    """The HRV TIME DOMAIN page's NN histograms, as a clinical Holter prints
    them (and the HRV tab draws them, panels.holter_hrv.NNHistogramCanvas):
    one per calendar day of the recording (D1, D2 ... of _nn_hrv_periods),
    from the NN intervals of that day (holter_hrv.recording_nn: normal beats
    of sinus rhythm, 20% rule), 0 - 2.0 s on fixed 1/128 s bins (the bins
    TRIIDX is counted on, hrv_figures 'hist'), the period's date and clock
    time as the title, and under it NNs / Mean NN / TRIIDX / SDNN / SDANN /
    SDNNIDX / rMSSD / pNN50 of that day. [(name, chart)] -- _HrvChart, drawn
    by the report in its own Helvetica, made on every report (the chart
    always matches the numbers); None without saved beats -- the page then
    keeps the live worker's chart (_generate_hrv_rr_plot).
    Was _generate_hrv_rr_plot for every recording: every RR of the live 5 s
    chunks (PVC, SVT, AF ... -- 2735 RR on "Full test new", its tallest bar
    1527 SVT beats at 0.25-0.33 s, where there is no NN), 30 automatic bins,
    "D1" with no date, and an image kept until metrics.jsonl changed (still
    the 2026-11-28 one after the HRV changes of 2026-12-04)."""
    got = _nn_hrv_periods(session_dir)
    if got is None:
        return None
    nn, t0, dur, periods = got
    try:
        from .panels.holter_hrv import hrv_figures
    except Exception as exc:
        print(f"[HolterReport] NN histogram unavailable: {exc}")
        return None
    days = [p for p in periods if p[0].startswith('D')] or [p for p in periods if p[0] == 'Entire']
    out = []
    for name, a, b in days:
        try:
            out.append((name, _nn_histogram_chart(hrv_figures(nn, a, b), name, _hrv_period_span(t0, a, b))))
        except Exception as exc:
            print(f"[HolterReport] NN histogram {name} error: {exc}")
    return out or None


def _hrv_period_span(t0: float, a: float, b: float) -> str:
    """A period's title line on the HRV charts: its start and end date and
    clock time ("11-28 15:04~11-28 15:35"), the time from the recording's
    start without a start time."""
    from datetime import datetime as _dt
    if t0 > 0:
        return (f"{_dt.fromtimestamp(t0 + a).strftime('%d-%m-%Y %H:%M:%S')}~"
                f"{_dt.fromtimestamp(t0 + b).strftime('%d-%m-%Y %H:%M:%S')}")
    return f"{_grid_hms_static(a)}~{_grid_hms_static(b)}"


# ---------------------------------------------------------------------------
# HRV charts -- the HRV SUMMARY page's four, the HRV TIME DOMAIN page's day
# histograms and the HRV FREQUENCY DOMAIN page's Max / Min LF/HF spectra
# (2026-12-28) -- drawn by the report itself (_HrvChart, a reportlab
# flowable), so every word on them is the report's own Helvetica, the same
# as the ST Event list (2026-12-07, the user: "Helvetica hi rakho, same"):
# the title Helvetica-Bold 10 pt teal (the pages' h2 headings, "ST Event
# list"), the figures' labels Helvetica-Bold 7.5 pt and their values
# Helvetica 7.5 pt black (the ST Event list's header and rows), the period,
# tick labels, axis names and the key Helvetica 7.5 pt black. Bars, the
# spectrum, lines and frame are drawn as lines too; only the Lorenz plot's
# points (tens of thousands) are a picture, with no text in it. Before (the
# same day): a matplotlib PNG each -- serif, then Arial; a picture cannot
# use the PDF's Helvetica.
# ---------------------------------------------------------------------------
try:
    from reportlab.platypus.flowables import Flowable as _Flowable
except Exception:                  # no reportlab: the text report, no charts
    _Flowable = object

_HRV_TD_PAGE_MM = (64.0, 73.0)     # the HRV TIME DOMAIN page's day histograms, as printed
_HRV_FD_PAGE_MM = (84.0, 73.0)     # the HRV FREQUENCY DOMAIN page's Max / Min LF/HF spectra, as printed
                                   # (the day histograms' height; wider for the ten figures)
_HRV_SUMMARY_MM = (84.0, 96.0)     # the HRV SUMMARY page's four charts, as printed
_HRV_FONT, _HRV_FONT_BOLD = 'Helvetica-Bold', 'Helvetica-Bold'
_HRV_FS = 7.5                      # the ST Event list's text size
_HRV_TITLE_FS = 10.0               # h2_style ("ST Event list")
_HRV_TITLE_COLOR = '#197C86'       # the report's TEAL
_HRV_TOP_PT = 28.0                 # the title and the period above the plot
_HRV_ROW_PT = 10.0                 # one line of figures
_HRV_MARGIN_PT = 4.0
_HRV_RR_AXIS_MS = (200.0, 3000.0)  # the Lorenz / RR histogram axes, ms (holter_hrv's NN range)


def _hrv_ticks(top: float, integer: bool = True) -> list:
    """[(value, label)] of an axis from 0 to `top`: at most 6 round values
    (matplotlib's MaxNLocator, the steps the charts had)."""
    from matplotlib.ticker import MaxNLocator
    vals = MaxNLocator(5, integer=integer).tick_values(0.0, float(top))
    out = []
    for v in vals:
        if -1e-9 <= v <= top * (1 + 1e-9):
            out.append((float(v), str(int(round(v))) if integer else f"{v:g}"))
    return out


class _HrvChart(_Flowable):
    """One HRV chart, drawn on the report's page in its Helvetica (see the
    note above): the title and the period on top, the plot (frame, ticks
    outward, tick labels, axis names), and the figures under it -- columns
    of (label, value), "Label: value" with the label bold. The plot's
    content is set on the object before it is drawn: bars, a filled curve,
    dashed band edges with their names, grey lines, points (a picture),
    a note in the middle."""

    def __init__(self, size_mm, title: str, span: str, figures=None, legend=None):
        super().__init__()
        self.width, self.height = size_mm[0] * 72.0 / 25.4, size_mm[1] * 72.0 / 25.4
        self.title, self.span = title, span
        self.figures = [list(c) for c in (figures or [])]
        self.legend = legend               # [(colour, text)]: the key under the plot
        self.xlim, self.ylim = (0.0, 1.0), (0.0, 1.0)
        self.xticks, self.yticks = [], []  # [(value, label)]
        self.xlabel, self.xlabel_right, self.ylabel = None, False, None
        self.square = False
        self.bars = None                   # (lefts, width, heights)
        self.curve = None                  # (xs, ys): filled grey, black line
        self.vlines = []                   # (x, name of the band to its left or None)
        self.bands = []                    # (x centre, name): written at the plot's top
        self.lines = []                    # ((x0, y0), (x1, y1)) grey
        self.points = None                 # [(xs, ys, colour)]: drawn as a picture
        self.note = None                   # text in the middle of the plot

    def wrap(self, avail_w, avail_h):
        return self.width, self.height

    # -- layout ---------------------------------------------------------------
    @staticmethod
    def _sw(text, bold=False, size=_HRV_FS):
        from reportlab.pdfbase.pdfmetrics import stringWidth
        return stringWidth(str(text), _HRV_FONT_BOLD if bold else _HRV_FONT, size)

    def _figure_columns(self):
        """(columns, x of each column): the given columns in equal shares of
        the width when they fit, else spread by their width (>= 6 pt apart),
        else the same figures in two columns -- the text stays 7.5 pt."""
        avail = self.width - 2 * _HRV_MARGIN_PT

        def width(col):
            return max((self._sw(f"{l}:", True) + 2.5 + self._sw(v) for l, v in col), default=0.0)

        tries = [self.figures]
        flat = [it for c in self.figures for it in c]
        if len(self.figures) > 2 and flat:
            half = (len(flat) + 1) // 2
            tries.append([flat[:half], flat[half:]])
        for cols in tries:
            ws = [width(c) for c in cols]
            share = avail / len(cols)
            if all(w <= share - 4.0 for w in ws):
                return cols, [_HRV_MARGIN_PT + k * share for k in range(len(cols))]
            gap = (avail - sum(ws)) / max(1, len(cols) - 1)
            if gap >= 6.0 or cols is tries[-1]:
                xs, x = [], _HRV_MARGIN_PT
                for w in ws:
                    xs.append(x)
                    x += w + max(gap, 6.0)
                return cols, xs
        return [], []

    def _layout(self):
        cols, col_x = self._figure_columns() if self.figures else ([], [])
        n_rows = max((len(c) for c in cols), default=0) + (1 if self.legend else 0)
        bottom = _HRV_MARGIN_PT + n_rows * _HRV_ROW_PT + 3.0 + 4.0 + _HRV_FS + (_HRV_FS + 2.0 if self.xlabel else 0.0)
        y_lab_w = max((self._sw(t) for _, t in self.yticks), default=0.0)
        left = _HRV_MARGIN_PT + (_HRV_FS + 3.0 if self.ylabel else 0.0) + y_lab_w + 4.0
        right = self.width - 10.0
        top = self.height - _HRV_TOP_PT
        if self.square:
            side = min(right - left, top - bottom)
            left += (right - left - side) / 2.0
            right, bottom = left + side, top - side
        return (left, bottom, right, top), cols, col_x, n_rows

    # -- drawing --------------------------------------------------------------
    def draw(self):
        from reportlab.lib import colors
        c = self.canv
        black = colors.black
        (x0, y0, x1, y1), cols, col_x, n_rows = self._layout()
        (xa, xb), (ya, yb) = self.xlim, self.ylim

        def px(x):
            return x0 + (float(x) - xa) / (xb - xa) * (x1 - x0)

        def py(y):
            return y0 + (float(y) - ya) / (yb - ya) * (y1 - y0)

        # title and period
        c.setFillColor(colors.HexColor(_HRV_TITLE_COLOR))
        c.setFont(_HRV_FONT_BOLD, _HRV_TITLE_FS)
        c.drawCentredString(self.width / 2.0, self.height - 10.0, self.title)
        c.setFillColor(black)
        c.setFont(_HRV_FONT, _HRV_FS)
        if self.span:
            c.drawCentredString(self.width / 2.0, self.height - 21.0, self.span)

        # the plot's content, clipped to the plot
        c.saveState()
        clip = c.beginPath()
        clip.rect(x0, y0, x1 - x0, y1 - y0)
        c.clipPath(clip, stroke=0, fill=0)
        if self.points:
            self._draw_points(c, x0, y0, x1, y1)
        if self.bars is not None:
            lefts, w, heights = self.bars
            c.setFillColor(black)
            for lx, h in zip(lefts, heights):
                if h > 0:
                    c.rect(px(lx), y0, max(0.3, px(lx + w) - px(lx)), py(h) - y0, stroke=0, fill=1)
        if self.curve is not None:
            xs, ys = self.curve
            if len(xs):
                path = c.beginPath()
                path.moveTo(px(xs[0]), y0)
                for x, y in zip(xs, ys):
                    path.lineTo(px(x), py(y))
                path.lineTo(px(xs[-1]), y0)
                path.close()
                c.setFillColor(colors.HexColor('#B0B0B0'))
                c.drawPath(path, stroke=0, fill=1)
                line = c.beginPath()
                line.moveTo(px(xs[0]), py(ys[0]))
                for x, y in zip(xs[1:], ys[1:]):
                    line.lineTo(px(x), py(y))
                c.setStrokeColor(black)
                c.setLineWidth(0.7)
                c.drawPath(line, stroke=1, fill=0)
        c.setStrokeColor(colors.HexColor('#707070'))
        c.setLineWidth(0.5)
        for (ax_, ay_), (bx_, by_) in self.lines:
            c.line(px(ax_), py(ay_), px(bx_), py(by_))
        c.setDash(3, 2)
        for x in self.vlines:
            c.line(px(x), y0, px(x), y1)
        c.setDash()
        c.restoreState()
        c.setFillColor(black)
        c.setFont(_HRV_FONT, _HRV_FS)
        for xm, name in self.bands:
            # inside the frame (VLF's band is narrower than its name)
            c.drawCentredString(max(px(xm), x0 + self._sw(name) / 2.0 + 1.5), y1 - _HRV_FS - 1.5, name)
        if self.note:
            c.drawCentredString((x0 + x1) / 2.0, (y0 + y1) / 2.0, self.note)

        # frame, ticks, tick labels, axis names
        c.setStrokeColor(black)
        c.setLineWidth(0.7)
        c.rect(x0, y0, x1 - x0, y1 - y0, stroke=1, fill=0)
        lab_y = y0 - 4.0 - 0.72 * _HRV_FS
        for v, t in self.xticks:
            x = px(v)
            c.line(x, y0, x, y0 - 2.0)
            c.drawCentredString(x, lab_y, t)
        for v, t in self.yticks:
            y = py(v)
            c.line(x0, y, x0 - 2.0, y)
            c.drawRightString(x0 - 4.0, y - 0.36 * _HRV_FS, t)
        if self.xlabel:
            ly = lab_y - _HRV_FS - 2.0
            if self.xlabel_right:
                c.drawRightString(x1, ly, self.xlabel)
            else:
                c.drawCentredString((x0 + x1) / 2.0, ly, self.xlabel)
        if self.ylabel:
            y_lab_w = max((self._sw(t) for _, t in self.yticks), default=0.0)
            c.saveState()
            c.translate(x0 - 4.0 - y_lab_w - 3.0, (y0 + y1) / 2.0)
            c.rotate(90)
            c.drawCentredString(0.0, 0.0, self.ylabel)
            c.restoreState()

        # the key and the figures under the plot
        row_y = [_HRV_MARGIN_PT + (n_rows - r - 1) * _HRV_ROW_PT + 2.5 for r in range(n_rows)]
        if self.legend:
            items = [(col, txt, self._sw(txt)) for col, txt in self.legend]
            total = sum(w + 6.0 for _, _, w in items) + 10.0 * (len(items) - 1)
            x = (self.width - total) / 2.0
            y = row_y[-1]
            for col, txt, w in items:
                c.setFillColor(colors.HexColor(col))
                c.circle(x + 1.8, y + 0.36 * _HRV_FS, 1.8, stroke=0, fill=1)
                c.setFillColor(black)
                c.drawString(x + 6.0, y, txt)
                x += w + 6.0 + 10.0
        for x, col in zip(col_x, cols):
            for r, (label, value) in enumerate(col):
                c.setFont(_HRV_FONT_BOLD, _HRV_FS)
                lab = f"{label}:"
                c.drawString(x, row_y[r], lab)
                c.setFont(_HRV_FONT, _HRV_FS)
                c.drawString(x + self._sw(lab, True) + 2.5, row_y[r], str(value))

    def _draw_points(self, c, x0, y0, x1, y1):
        """The points as one picture of the plot's size (300 dpi, white
        ground): tens of thousands of beats as lines would make the PDF
        heavy. matplotlib draws them, nothing else."""
        import io
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from reportlab.lib.utils import ImageReader
        fig = plt.figure(figsize=((x1 - x0) / 72.0, (y1 - y0) / 72.0), dpi=300)
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_axis_off()
        ax.set_xlim(*self.xlim)
        ax.set_ylim(*self.ylim)
        for xs, ys, col in self.points:
            if len(xs):
                ax.scatter(xs, ys, s=1.6, color=col, linewidths=0)
        buf = io.BytesIO()
        fig.savefig(buf, format='png', dpi=300, facecolor='white')
        plt.close(fig)
        buf.seek(0)
        c.drawImage(ImageReader(buf), x0, y0, width=x1 - x0, height=y1 - y0)


def _nn_histogram_chart(fig_v: dict, title: str, span: str, size_mm=_HRV_TD_PAGE_MM) -> _HrvChart:
    """One NN histogram (the HRV tab's NNHistogramCanvas): the NN intervals
    of the period (hrv_figures `fig_v`), 0 - 2.0 s on fixed 1/128 s bins (the
    bins TRIIDX is counted on, 'hist'), `title` and `span` above it, NNs /
    Mean NN / TRIIDX / SDNN / SDANN / SDNNIDX / rMSSD / pNN50 under it
    (TRIIDX to 2 decimals, as the table and the HRV tab). The HRV TIME
    DOMAIN page's day histograms and the HRV SUMMARY page's HRV-TD Entire."""
    from .panels.holter_hrv import HIST_MAX_SEC, _TRI_BIN_MS
    hist = np.asarray(fig_v['hist'], dtype=float)

    def v(key, nd=0, unit='ms'):
        x = fig_v.get(key)
        return '--' if x is None else f"{x:.{nd}f}{unit}"
    ch = _HrvChart(size_mm, title, span, figures=[
        [('NNs', fig_v['nns']), ('Mean NN', v('mean_nn')), ('TRIIDX', v('triidx', 2, ''))],
        [('SDNN', v('sdnn')), ('SDANN', v('sdann')), ('SDNNIDX', v('sdnnidx'))],
        [('rMSSD', v('rmssd')), ('pNN50', v('pnn50', 2, '%'))]])
    bin_s = _TRI_BIN_MS / 1000.0
    top = float(hist.max()) if hist.size and hist.max() > 0 else 1.0
    if hist.size and hist.max() > 0:
        ch.bars = (np.arange(hist.size) * bin_s, bin_s, hist)
    ch.xlim, ch.ylim = (0.0, HIST_MAX_SEC), (0.0, top * 1.15)
    ch.xticks = [(x, f"{x:.1f}") for x in (0.0, 0.4, 0.8, 1.2, 1.6, 2.0)]
    ch.yticks = _hrv_ticks(top * 1.15)
    if fig_v['nns'] == 0:
        ch.note = 'No normal beats in this period'
    return ch


def _psd_chart(fd: dict, title: str, span: str, size_mm=_HRV_SUMMARY_MM) -> _HrvChart:
    """The power spectrum of the period (the HRV tab's HRV-FD PSDCanvas):
    hrv_frequency's `fd` -- the 5 min segments' spectra averaged, ms^2/Hz
    over 0 - 0.5 Hz, the VLF / LF / HF band edges dashed (0.04, 0.15,
    0.40 Hz) -- and its figures as the HRV-FD tab shows them (Analysis Dur,
    RRs, Mean NN, Total Power, VLF, LF, HF, LF/HF, LFnu, HFnu). No segment
    qualifying ('valid' False: the "Data invalid" of the HRV-FD table): the
    empty axes and "--", as the tab."""
    from .panels.holter_hrv import PSD_MAX_HZ
    ok = bool(fd and fd.get('valid'))

    def v(key, nd=1, unit='ms\u00b2'):
        x = fd.get(key) if ok else None
        return '--' if x is None else f"{x:.{nd}f}{unit}"
    ch = _HrvChart(size_mm, title, span, figures=[
        [('Analysis Dur', _grid_hms_static(fd['analysed_sec']) if fd else '--'),
         ('RRs', fd['nns'] if ok else '--'), ('Mean NN', v('mean_nn', 0, 'ms')), ('Total Power', v('tp'))],
        [('VLF', v('vlf')), ('LF', v('lf')), ('HF', v('hf'))],
        [('LF/HF', v('lf_hf', 2, '')), ('LFnu', v('lfnu', 1, '')), ('HFnu', v('hfnu', 1, ''))]])
    top = 10.0
    if ok:
        freqs, psd = np.asarray(fd['freqs'], dtype=float), np.asarray(fd['psd'], dtype=float)
        m = freqs <= PSD_MAX_HZ
        if m.any():
            ch.curve = (freqs[m], psd[m])
            top = max(float(psd[m].max()), 1e-9)
    ch.xlim, ch.ylim = (0.0, PSD_MAX_HZ), (0.0, top * 1.12)
    ch.xticks = [(x, f"{x:.1f}") for x in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5)]
    ch.yticks = _hrv_ticks(top * 1.12, integer=False)
    ch.xlabel, ch.xlabel_right, ch.ylabel = 'Hz', True, 'ms\u00b2/Hz'
    ch.vlines = [0.04, 0.15, 0.40]
    ch.bands = [(0.02, 'VLF'), (0.095, 'LF'), (0.275, 'HF')]
    return ch


def _lf_hf_extremes(nn, t0: float, dur: float) -> list:
    """[(title, start s, end s, fd)]: the 5 min segments of the recording with
    the highest and the lowest LF/HF -- "Max LF/HF", "Min LF/HF", as a
    clinical 12-lead Holter's HRV frequency domain page. The segments are
    the clock's whole 5 minutes inside the recording (16:55:00~17:00:00,
    17:00:00~17:05:00 ...; the minutes before the first such boundary and
    after the last whole one are in none), as the clinical Holter's page
    (2026-12-28, the user: "haa ghadi ke hisaab se 5 min segments kar do";
    the same day, before: 5 min from the recording's start); no start time
    (`t0` <= 0): from the recording's start. Each analysed alone
    (holter_hrv.hrv_frequency of its 5 min: its NNs must cover 80% of it);
    a segment that does not qualify or has no LF/HF (HF 0) is left out. The
    first of equal values; one qualifying segment is both. [] when none
    qualifies. (The table's Entire averages the 5 min segments from the
    recording's start: nn_summary.)"""
    from datetime import timedelta
    from .panels.holter_hrv import _FD_SEG_SEC, hrv_frequency
    first = 0.0
    if t0 > 0:
        d0 = datetime.fromtimestamp(t0)
        b0 = d0.replace(second=0, microsecond=0) - timedelta(minutes=d0.minute % 5)
        if b0 < d0:
            b0 += timedelta(minutes=5)
        first = b0.timestamp() - t0                   # the first clock 5 min boundary, s
    segs = []
    for k in range(int(max(0.0, float(dur) - first) // _FD_SEG_SEC)):
        a = first + k * _FD_SEG_SEC
        fd = hrv_frequency(nn, a, a + _FD_SEG_SEC)
        if fd.get('valid') and fd.get('lf_hf') is not None:
            segs.append((a, a + _FD_SEG_SEC, fd))
    if not segs:
        return []
    hi = max(segs, key=lambda s: s[2]['lf_hf'])      # max / min keep the first of equals
    lo = min(segs, key=lambda s: s[2]['lf_hf'])
    return [('Max LF/HF',) + hi, ('Min LF/HF',) + lo]


LF_HF_NO_SEGMENT_TEXT = 'No 5 min segment with enough normal beats'


def _generate_lf_hf_extreme_plots(session_dir: str) -> Optional[list]:
    """The HRV FREQUENCY DOMAIN page's two spectra, side by side above its
    table (2026-12-28, the user, with a clinical 12-lead Holter's page:
    "jaise time domain vale graph hai, vaise frequency domain page me bhi ye
    2 graphs dedo"): the 5 min segment of the highest and of the lowest
    LF/HF (_lf_hf_extremes), each as _psd_chart draws a period -- its
    spectrum 0 - 0.5 Hz (ms^2/Hz) with the VLF / LF / HF band edges dashed,
    its start and end date and clock time above, Analysis Dur, RRs, Mean NN,
    Total Power, VLF, LF, HF, LF/HF, LFnu, HFnu under it (the table's
    decimals; the times to the whole second: the clock's 5 minutes). No
    qualifying segment (the table's "Data invalid" -- for these the clock's
    5 minutes): the two empty charts (no band edges) with
    LF_HF_NO_SEGMENT_TEXT and "--". [chart, chart]; None without saved
    beats -- the page then has its table only."""
    got = _nn_hrv_periods(session_dir)
    if got is None:
        return None
    nn, t0, dur, _ = got
    try:
        ext = _lf_hf_extremes(nn, t0, dur)
    except Exception as exc:
        print(f"[HolterReport] Max / Min LF/HF spectra unavailable: {exc}")
        return None
    if not ext:
        out = []
        for title in ('Max LF/HF', 'Min LF/HF'):
            ch = _psd_chart(None, title, '', size_mm=_HRV_FD_PAGE_MM)
            ch.note = LF_HF_NO_SEGMENT_TEXT
            ch.vlines, ch.bands = [], []           # no dashed band edges through the note
            out.append(ch)
        return out
    def span(a, b):
        if t0 <= 0:
            return _hrv_period_span(t0, a, b)
        # rounded to the second: t0 + a is the clock boundary to a float's
        # error (16:54:59.9999999 would print 16:54:59)
        return (f"{datetime.fromtimestamp(round(t0 + a)).strftime('%d-%m-%Y %H:%M:%S')}~"
                f"{datetime.fromtimestamp(round(t0 + b)).strftime('%d-%m-%Y %H:%M:%S')}")
    return [_psd_chart(fd, title, span(a, b), size_mm=_HRV_FD_PAGE_MM) for title, a, b, fd in ext]


def _lorenz_chart(points, title: str, span: str, size_mm=_HRV_SUMMARY_MM) -> _HrvChart:
    """The Lorenz plot (the LORENZ tab's points, lorenz_beats.lorenz_points):
    each beat n at x = RR(n), y = RR(n+1), 0 - 3000 ms, square; normal beats
    ('N') black, every other class (V, S, AF, P, X, U) grey on top; the
    identity line and the lines of equal RR(n) + RR(n+1) every 1000 ms; the
    key under it. `points` None: the beats are not saved."""
    hi = _HRV_RR_AXIS_MS[1]
    ch = _HrvChart(size_mm, title, span,
                   legend=[('#000000', 'N beats'), ('#8C8C8C', 'Other beats (V, S, AF, P, X, U)')])
    ch.square = True
    ch.xlim = ch.ylim = (0.0, hi)
    ch.xticks = ch.yticks = [(t, str(t)) for t in (0, 500, 1000, 1500, 2000, 2500, 3000)]
    ch.xlabel, ch.ylabel = 'RR(n) ms', 'RR(n+1) ms'
    ch.lines = [((0.0, 0.0), (hi, hi))] + [((max(0.0, s - hi), min(hi, s)), (min(hi, s), max(0.0, s - hi)))
                                          for s in range(1000, int(2 * hi) + 1, 1000)]
    if points:
        xs = np.asarray([p[1] for p in points], dtype=float)
        ys = np.asarray([p[2] for p in points], dtype=float)
        normal = np.asarray([p[3] == 'N' for p in points], dtype=bool)
        ch.points = [(xs[normal], ys[normal], '#000000'), (xs[~normal], ys[~normal], '#8C8C8C')]
    else:
        ch.note = 'No saved beats'
    return ch


def _rr_histogram_chart(points, title: str, span: str, size_mm=_HRV_SUMMARY_MM) -> _HrvChart:
    """The RR histogram: RR(n) of every Lorenz point (the same beats, every
    class), 200 - 3000 ms on 1/128 s bins (as the NN histogram), the count
    of RRs and their mean under it. `points` None: the beats are not saved."""
    from .panels.holter_hrv import _TRI_BIN_MS
    lo, hi = _HRV_RR_AXIS_MS
    rr = np.asarray([p[1] for p in points or []], dtype=float)
    ch = _HrvChart(size_mm, title, span, figures=[
        [('RRs', rr.size)], [('Mean RR', f"{rr.mean():.0f}ms" if rr.size else '--')], []])
    top = 1.0
    if rr.size:
        edges = np.arange(lo, hi + _TRI_BIN_MS, _TRI_BIN_MS)
        counts, edges = np.histogram(rr, bins=edges)
        if counts.max() > 0:
            ch.bars = (edges[:-1], _TRI_BIN_MS, counts)
            top = float(counts.max())
    else:
        ch.note = 'No saved beats'
    ch.xlim, ch.ylim = (lo, hi), (0.0, top * 1.15)
    ch.xticks = [(t, str(t)) for t in (200, 600, 1000, 1400, 1800, 2200, 2600, 3000)]
    ch.yticks = _hrv_ticks(top * 1.15)
    ch.xlabel, ch.xlabel_right = 'ms', True
    return ch


# ---------------------------------------------------------------------------
# Page 1: SIGNIFICANT ECG EVENTS (the user, 2026-12-15, from a reference
# Holter report: "I need this thing in my holter monitor report in 1st page
# above clinical impression ... this should remain in this single page
# only"). One box between the summary grid and the Clinical Impression, two
# rows of four cells:
#     V-Run   | SVE    | Longest R-R | Spectral HRV
#     Min HR  | Max HR | ST Segment  | Time Domain HRV
# A strip cell: Leads II, V1, V5 (the report strips' leads,
# report_strips.DEFAULT_STRIP_LEADS) filtered as Full Disclosure shows them
# (report_strips._read_mv), the event's date and system time over them, its
# name and value under them. Each event is the one page 1 prints itself:
#   V-Run        the VE box's Longest V run, its V beats green;
#   SVE          a typical single SVE: the median ratio of its RR to the RR
#                before it (_page1_typical_sve; the most premature can be a
#                false one), magenta; any SVE when none is single;
#   Longest R-R  the Heart Rate box's Longest RR Interval, bracketed;
#   Min / Max HR the Heart Rate box's Min / Max (HR_AVG_BEATS beats in a row);
#   ST Segment   the ST ANALYSIS page's episode with the largest ST change
#                (report_strips._st_extremes), its lead in place of V5.
# Spectral HRV: the HRV-FD Entire spectrum (hrv_frequency, as the HRV SUMMARY
# page), 0 - 0.5 Hz in % of its peak, the band powers over it. Time Domain
# HRV: the R-R histogram of every beat (lorenz_points, as the HRV SUMMARY
# page's RR Histogram), 0 - 2000 ms. A cell with nothing to show says so.
# The traces are thumbnails: one gain for a cell's three leads (at most
# P1_EV_MAX_MM_PER_MV, less when its tallest lead would not fit its row) and
# P1_EV_SEC s squeezed into the cell's width -- not 25 mm/s, 10 mm/mV paper;
# the ECG STRIPS pages print these events true size.
# ---------------------------------------------------------------------------
P1_EV_SEC = 6.0                 # seconds of ECG in a strip cell
P1_EV_MAX_SEC = 15.0            # a longer Longest R-R / Min HR stretch: it and 1 s each side, up to this
P1_EV_TITLE = 'Significant ECG Events'
P1_EV_TITLE_MM = 5.6            # the title band on top (the grid's box titles' font and colours)
P1_EV_ROW_MM = 21.0             # one row of four cells
P1_EV_WIDTH_MM = 180.0          # the summary grid's width above it (2 x 90 mm), as the heading box
# Page 1's frame (mm from the page's top / bottom edge; pages 2 on: the doc's
# 14 / 14 mm): page 1 has no header line -- _build_with_page1_frame. The
# footer's line is 11 mm from the bottom.
P1_FRAME_TOP_MM = 7.0
P1_FRAME_BOTTOM_MM = 12.0
P1_EV_MAX_MM_PER_MV = 5.0
P1_EV_COLORS = {'V': '#2E7D32', 'S': '#C2185B'}           # V beats green, S beats magenta
P1_EV_BEAT_SPAN_SEC = {'V': (0.10, 0.35), 'S': (0.12, 0.12)}   # coloured around a beat: before, after
P1_EV_RR_AXIS_MS = 2000.0       # the R-R histogram's axis
_P1_EV_TOP_MM = 3.4             # the time / figures line on top of a cell
_P1_EV_BOTTOM_MM = 3.6          # the name / value line under it
_P1_EV_LEAD_COL_MM = 3.8        # the lead names left of the traces


def _page1_typical_sve(beats) -> Optional[Tuple[float, float, float]]:
    """(its RR / the RR before, beat s, its RR s) of a typical single SVE of
    `beats` (the report's beats in time order, relabelled by class, with
    label_beat_sequences' patterns): the one of median prematurity (its RR /
    the RR before it; the later of the middle two, an even count; the
    earliest of equals). An S beat whose two beats before it are readable;
    single = no run, couplet, triplet, quadruplet, bigeminy or trigeminy.
    Among the SVEs of any pattern when none is single; None without one.
    Not the most premature: on 2026-12-10 10:54:52 that was a false one, a
    26 ms spike taken for a beat at 11:26:35 (1903.574 s) split a normal
    cycle into 1288 + 210 ms (ratio 0.16); the 4 real single PACs,
    11:13:53 - 11:14:11, are 492 ms after 750 ms (0.66)."""
    singles, others = [], []
    for k in range(2, len(beats)):
        b, b1, b2 = beats[k], beats[k - 1], beats[k - 2]
        if _beat_code(b) != 'S' or _beat_code(b1) == 'Q' or _beat_code(b2) == 'Q':
            continue
        t = float(b.get('timestamp', 0.0) or 0.0)
        t1 = float(b1.get('timestamp', 0.0) or 0.0)
        t2 = float(b2.get('timestamp', 0.0) or 0.0)
        rr, rr_before = t - t1, t1 - t2
        if rr <= 0 or rr_before <= 0:
            continue
        pattern = str(b.get('rhythm_pattern', '') or '').lower()
        single = not any(w in pattern for w in ('run', 'geminy', 'couplet', 'triplet', 'quadruplet'))
        (singles if single else others).append((rr / rr_before, t, rr))
    found = sorted(singles or others)
    return found[len(found) // 2] if found else None


def _page1_event_window(centre: float, need_sec: float, duration: float) -> Tuple[float, float]:
    """(start s, end s) of a strip cell: P1_EV_SEC s, or need_sec + 2 s up to
    P1_EV_MAX_SEC, centred on `centre`, moved inside the recording."""
    length = min(P1_EV_MAX_SEC, max(P1_EV_SEC, need_sec + 2.0))
    t0 = max(0.0, min(centre - length / 2.0, duration - length))
    return t0, min(duration, t0 + length)


def _page1_events_cells(session_dir: str, beats, raw_beats, hr, longest_rr, longest_v, wallclock) -> list:
    """The eight cells of the SIGNIFICANT ECG EVENTS box (see the note above),
    in their order. `beats`: the report's beats (time order, relabelled by
    class, with their patterns); `raw_beats`: the PVC / PAC detector's (their
    QRS widths, for the Full Disclosure filter); `hr`: the Heart Rate box's
    {'max', 'max_t', 'min', 'min_t'} or None; `longest_rr`: (ms, s of its
    first beat); `longest_v`: (beats, bpm, s of the first) or None;
    `wallclock`: seconds -> the box's date and time text."""
    from .file_format import ECGHFileReader
    from .report_strips import DEFAULT_STRIP_LEADS, _pvc_spans, _read_mv, _st_extremes
    path = os.path.join(session_dir, 'recording.ecgh')
    leads3 = list(DEFAULT_STRIP_LEADS)
    reader = ECGHFileReader(path)
    try:
        duration = float(reader.duration_sec)
        names = list(reader.lead_names)

        def strip(title, event_t, centre, need_sec, value, leads=None, colour_code=None, bracket=None):
            t0, t1 = _page1_event_window(centre, need_sec, duration)
            sig, fs = _read_mv(reader, t0, t1, _pvc_spans(raw_beats or [], t0, t1))
            coloured = []
            if colour_code:
                before, after = P1_EV_BEAT_SPAN_SEC[colour_code]
                for b in beats:
                    t = float(b.get('timestamp', 0.0) or 0.0)
                    if t0 - after <= t <= t1 + before and _beat_code(b) == colour_code:
                        coloured.append((t - before, t + after, P1_EV_COLORS[colour_code]))
            return {'kind': 'strip', 'title': title, 'value': value, 'time': wallclock(event_t),
                    't0': t0, 't1': t1, 'fs': fs, 'sig': sig,
                    'leads': [l for l in (leads or leads3) if l in names], 'coloured': coloured,
                    'bracket': bracket}

        def empty(title, note):
            return {'kind': 'strip', 'title': title, 'value': '', 'time': '', 'note': note}

        cells = {}
        if longest_v:
            n, bpm, t_first = longest_v
            run_sec = (n - 1) * 60.0 / bpm if bpm > 0 else 0.0
            # from 1 s before the run: its onset in view, as much of it as fits
            t_start = max(0.0, t_first - 1.0)
            cells['v_run'] = strip('V-Run', t_first, t_start + P1_EV_SEC / 2.0, 0.0,
                                   f"{n} beats, {bpm:.0f} bpm", colour_code='V')
        else:
            cells['v_run'] = empty('V-Run', 'No V run')
        sve = _page1_typical_sve(beats)
        if sve:
            ratio, t_sve, rr_sve = sve
            cells['sve'] = strip('SVE', t_sve, t_sve, 0.0,
                                 f"coupling {rr_sve * 1000.0:.0f} ms ({ratio * 100.0:.0f}%)", colour_code='S')
        else:
            cells['sve'] = empty('SVE', 'No SVE')
        rr_ms, rr_t = longest_rr or (0.0, 0.0)
        if rr_ms > 0:
            rr_s = rr_ms / 1000.0
            cells['longest_rr'] = strip('Longest R-R', rr_t, rr_t + rr_s / 2.0, rr_s, f"{rr_s:.2f} s",
                                        bracket=(rr_t, rr_t + rr_s, f"{rr_s:.2f} s"))
        else:
            cells['longest_rr'] = empty('Longest R-R', 'No R-R interval')
        for key, title in (('min', 'Min HR'), ('max', 'Max HR')):
            if hr and hr.get(key):
                bpm, t_first = float(hr[key]), float(hr[key + '_t'])
                span = (HR_AVG_BEATS - 1) * 60.0 / bpm
                cells[key + '_hr'] = strip(title, t_first, t_first + span / 2.0, span, f"{bpm:.0f} bpm")
            else:
                cells[key + '_hr'] = empty(title, 'No heart rate')
        st = None
        try:
            extremes = _st_extremes(path, session_dir)
            if extremes:
                st = max((ep for _kind, ep in extremes), key=lambda ep: abs(float(ep.get('st_mv', 0.0) or 0.0)))
        except Exception as exc:
            print(f"[HolterReport] Significant events: ST episodes unavailable: {exc}")
        if st is not None:
            s0, s1 = float(st.get('start_sec', 0.0) or 0.0), float(st.get('end_sec', 0.0) or 0.0)
            lead = str(st.get('_lead') or 'II')
            leads = leads3 if lead in leads3 else leads3[:-1] + [lead]
            kind = 'Elevation' if 'elev' in str(st.get('label', '')).lower() else 'Depression'
            # inside the episode: from its start, as much of it as fits
            # the value as the ST ANALYSIS table / Max ST strip print it
            # ('_max_mv', report_strips._st_pick; was 'st_mv', E94)
            cells['st'] = strip('ST Segment', s0, s0 + min(P1_EV_SEC, max(0.0, s1 - s0)) / 2.0, 0.0,
                                f"{kind} {float(st['_max_mv']):+.2f} mV ({lead})", leads=leads)
        else:
            cells['st'] = empty('ST Segment', 'No ST episode')
    finally:
        try:
            reader.close()
        except Exception:
            pass

    # Spectral HRV and Time Domain HRV
    psd = {'kind': 'psd', 'title': 'Spectral HRV', 'value': 'Hz, % of peak', 'fd': None}
    rrh = {'kind': 'rr_hist', 'title': 'Time Domain HRV', 'value': 'all R-R, ms', 'rr': None}
    got = _nn_hrv_periods(session_dir)
    if got is not None:
        nn, _t0, dur, _periods = got
        try:
            from .panels.holter_hrv import hrv_frequency
            psd['fd'] = hrv_frequency(nn, 0.0, dur)
        except Exception as exc:
            print(f"[HolterReport] Significant events: HRV spectrum unavailable: {exc}")
    try:
        from .lorenz_beats import lorenz_points
        points = lorenz_points(session_dir)
        if points:
            rrh['rr'] = np.asarray([p[1] for p in points], dtype=float)
    except Exception as exc:
        print(f"[HolterReport] Significant events: R-R histogram unavailable: {exc}")
    return [cells['v_run'], cells['sve'], cells['longest_rr'], psd,
            cells['min_hr'], cells['max_hr'], cells['st'], rrh]


class _Page1EventsPanel(_Flowable):
    """The SIGNIFICANT ECG EVENTS box (see the note above): its title in a
    band on top (P1_EV_TITLE, as the summary grid's box titles: Helvetica-
    Bold 10.2 pt, centred, `title_colour` on `band`), then eight cells
    (_page1_events_cells) in two rows of four, drawn on the page in the
    report's Helvetica, the traces as lines. One flowable, so the box is
    never split across pages."""

    def __init__(self, cells, navy, dark, border, background, title_colour, band):
        super().__init__()
        self.cells = cells
        self.width = P1_EV_WIDTH_MM * 72.0 / 25.4
        self.title_h = P1_EV_TITLE_MM * 72.0 / 25.4
        self.height = self.title_h + 2 * P1_EV_ROW_MM * 72.0 / 25.4
        self.hAlign = 'CENTER'
        self.navy, self.dark, self.border, self.background = navy, dark, border, background
        self.title_colour, self.band = title_colour, band

    def wrap(self, avail_w, avail_h):
        return self.width, self.height

    def draw(self):
        c = self.canv
        body_h = self.height - self.title_h
        cw, rh = self.width / 4.0, body_h / 2.0
        c.saveState()
        c.setFillColor(self.band)
        c.rect(0, body_h, self.width, self.title_h, stroke=0, fill=1)
        c.setFillColor(self.title_colour)
        c.setFont('Helvetica-Bold', 10.2)
        c.drawCentredString(self.width / 2.0, body_h + (self.title_h - 10.2 * 0.7) / 2.0, P1_EV_TITLE)
        c.setFillColor(self.background)
        c.rect(0, 0, self.width, body_h, stroke=0, fill=1)
        for i, cell in enumerate(self.cells[:8]):
            c.saveState()
            c.translate((i % 4) * cw, body_h - (i // 4 + 1) * rh)
            try:
                if cell.get('kind') == 'psd':
                    self._psd(c, cell, cw, rh)
                elif cell.get('kind') == 'rr_hist':
                    self._rr_hist(c, cell, cw, rh)
                else:
                    self._strip(c, cell, cw, rh)
            except Exception as exc:
                print(f"[HolterReport] Significant events: cell {cell.get('title')} not drawn: {exc}")
            c.restoreState()
        c.setStrokeColor(self.border)
        c.setLineWidth(0.6)
        c.rect(0, 0, self.width, self.height, stroke=1, fill=0)
        c.line(0, body_h, self.width, body_h)
        c.line(0, rh, self.width, rh)
        for k in (1, 2, 3):
            c.line(k * cw, 0, k * cw, body_h)
        c.restoreState()

    # -- pieces ---------------------------------------------------------------
    @staticmethod
    def _fit(c, text, font, size, room):
        """`text` cut to `room` points wide (ending in '...')."""
        if c.stringWidth(text, font, size) <= room:
            return text
        while text and c.stringWidth(text + '...', font, size) > room:
            text = text[:-1]
        return text.rstrip() + '...'

    def _top_line(self, c, text, w, h, bold=True, size=6.8, centre=False):
        font = 'Helvetica-Bold'
        mm_ = 72.0 / 25.4
        while size > 4.6 and c.stringWidth(text, font, size) > w - 2.4 * mm_:
            size -= 0.2
        text = self._fit(c, text, font, size, w - 2.4 * mm_)
        c.setFont(font, size)
        c.setFillColor(self.navy if bold else self.dark)
        y = h - _P1_EV_TOP_MM * mm_ + 1.0 * mm_
        if centre:
            c.drawCentredString(w / 2.0, y, text)
        else:
            c.drawString(1.4 * mm_, y, text)

    def _caption(self, c, cell, w):
        """The cell's name (bold) and value under it, centred."""
        mm_ = 72.0 / 25.4
        title, value = str(cell.get('title', '')), str(cell.get('value', '') or '')
        t_font, t_size, v_font, v_size = 'Helvetica-Bold', 7.0, 'Helvetica-Bold', 6.4
        gap = '  ' if value else ''
        room = w - 2.0 * mm_
        value = self._fit(c, value, v_font, v_size, max(0.0, room - c.stringWidth(title + gap, t_font, t_size)))
        total = c.stringWidth(title + gap, t_font, t_size) + c.stringWidth(value, v_font, v_size)
        x = (w - total) / 2.0
        y = 1.15 * mm_
        c.setFillColor(self.navy)
        c.setFont(t_font, t_size)
        c.drawString(x, y, title + gap)
        c.setFillColor(self.dark)
        c.setFont(v_font, v_size)
        c.drawString(x + c.stringWidth(title + gap, t_font, t_size), y, value)

    def _note(self, c, text, x0, y0, x1, y1):
        from reportlab.lib import colors
        c.setFillColor(colors.HexColor('#8A97A5'))
        c.setFont('Helvetica-Bold', 6.4)
        c.drawCentredString((x0 + x1) / 2.0, (y0 + y1) / 2.0 - 2.0, text)

    @staticmethod
    def _polyline(c, xs, ys, colour, width):
        """xs, ys as one line; more points than ~3 a point of width are cut to
        each slice's lowest and highest (the QRS peaks stay)."""
        n = len(xs)
        if n < 2:
            return
        cols = max(2, int((xs[-1] - xs[0]) * 3.0))
        if n > 2 * cols:
            edges = np.linspace(0, n, cols + 1).astype(int)
            keep = []
            for a, b in zip(edges[:-1], edges[1:]):
                if b <= a:
                    continue
                seg = ys[a:b]
                lo, hi = a + int(np.argmin(seg)), a + int(np.argmax(seg))
                keep.extend((lo, hi) if lo <= hi else (hi, lo))
            xs, ys = xs[keep], ys[keep]
        p = c.beginPath()
        p.moveTo(float(xs[0]), float(ys[0]))
        for x, y in zip(xs[1:], ys[1:]):
            p.lineTo(float(x), float(y))
        c.setStrokeColor(colour)
        c.setLineWidth(width)
        c.drawPath(p, stroke=1, fill=0)

    def _strip(self, c, cell, w, h):
        from reportlab.lib import colors
        mm_ = 72.0 / 25.4
        self._caption(c, cell, w)
        x0, x1 = _P1_EV_LEAD_COL_MM * mm_, w - 1.0 * mm_
        y0, y1 = _P1_EV_BOTTOM_MM * mm_, h - _P1_EV_TOP_MM * mm_
        if cell.get('note') or not cell.get('sig'):
            self._note(c, cell.get('note') or 'No signal', 0.0, y0, w, y1)
            return
        self._top_line(c, cell.get('time', ''), w, h)
        leads = cell['leads']
        sig, fs, t0, t1 = cell['sig'], float(cell['fs']), float(cell['t0']), float(cell['t1'])
        row = (y1 - y0) / max(1, len(leads))
        ranges = []
        for name in leads:
            x = sig.get(name)
            if x is not None and x.size > 1:
                lo, hi = np.percentile(x, [0.5, 99.5])
                ranges.append(float(hi - lo))
        gain = min(P1_EV_MAX_MM_PER_MV * mm_, 0.92 * row / max(max(ranges, default=0.0), 0.05))
        to_x = lambda t: x0 + (t - t0) / max(t1 - t0, 1e-6) * (x1 - x0)
        black = colors.black
        for k, name in enumerate(leads):
            base = y1 - (k + 0.5) * row
            c.setFillColor(colors.HexColor('#607080'))
            c.setFont('Helvetica-Bold', 5.0)
            c.drawString(0.6 * mm_, base - 1.8, name)
            x = sig.get(name)
            if x is None or x.size < 2:
                continue
            lo, hi = np.percentile(x, [0.5, 99.5])
            ts = t0 + np.arange(x.size) / fs
            xs = to_x(ts)
            ys = np.clip(base + (x - (lo + hi) / 2.0) * gain, y0, y1)
            c.saveState()
            clip = c.beginPath()
            clip.rect(x0, y0, x1 - x0, y1 - y0)
            c.clipPath(clip, stroke=0, fill=0)
            self._polyline(c, xs, ys, black, 0.45)
            for a, b, col in cell.get('coloured') or []:
                m = (ts >= a) & (ts <= b)
                if m.sum() >= 2:
                    self._polyline(c, xs[m], ys[m], colors.HexColor(col), 0.6)
            c.restoreState()
        bracket = cell.get('bracket')
        if bracket:
            a, b, text = bracket
            xa, xb = to_x(max(t0, a)), to_x(min(t1, b))
            yb = y1 - 0.7 * mm_
            c.setStrokeColor(self.navy)
            c.setLineWidth(0.6)
            c.line(xa, yb, xb, yb)
            c.line(xa, yb - 1.2 * mm_, xa, yb + 0.3 * mm_)
            c.line(xb, yb - 1.2 * mm_, xb, yb + 0.3 * mm_)
            c.setFont('Helvetica-Bold', 5.6)
            tw = c.stringWidth(text, 'Helvetica-Bold', 5.6)
            c.setFillColor(colors.white)
            c.rect((xa + xb - tw) / 2.0 - 1.0, yb - 2.2, tw + 2.0, 6.0, stroke=0, fill=1)
            c.setFillColor(self.navy)
            c.drawCentredString((xa + xb) / 2.0, yb - 1.3, text)

    def _axes(self, c, w, h, xticks, xmax, yticks, ymax):
        """The plot frame of an HRV cell with its tick labels; returns the
        frame (x0, y0, x1, y1)."""
        from reportlab.lib import colors
        mm_ = 72.0 / 25.4
        x0, x1 = 6.4 * mm_, w - 2.2 * mm_
        y0, y1 = (_P1_EV_BOTTOM_MM + 3.0) * mm_, h - _P1_EV_TOP_MM * mm_ - 0.8 * mm_
        c.setStrokeColor(colors.black)
        c.setLineWidth(0.5)
        c.rect(x0, y0, x1 - x0, y1 - y0, stroke=1, fill=0)
        c.setFillColor(self.dark)
        c.setFont('Helvetica-Bold', 4.8)
        for v, t in xticks:
            x = x0 + v / xmax * (x1 - x0)
            c.line(x, y0, x, y0 - 1.5)
            c.drawCentredString(x, y0 - 1.6 * mm_ - 1.0, t)
        for v, t in yticks:
            y = y0 + v / ymax * (y1 - y0)
            c.line(x0, y, x0 - 1.5, y)
            c.drawRightString(x0 - 2.2, y - 1.6, t)
        return x0, y0, x1, y1

    def _psd(self, c, cell, w, h):
        from reportlab.lib import colors
        self._caption(c, cell, w)
        fd = cell.get('fd') or {}
        ok = bool(fd.get('valid'))

        def v(key):
            x = fd.get(key) if ok else None
            return '--' if x is None else f"{x:.1f}"
        self._top_line(c, f"Power {v('tp')}  VLF {v('vlf')}  LF {v('lf')}  HF {v('hf')} ms²",
                       w, h, bold=False, size=6.0, centre=True)
        x0, y0, x1, y1 = self._axes(c, w, h, [(x, f"{x:.1f}") for x in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5)], 0.5,
                                    [(0.0, '0'), (50.0, '50'), (100.0, '100')], 100.0)
        if not ok:
            self._note(c, 'Data invalid' if fd else 'No normal beats', x0, y0, x1, y1)
            return
        freqs, psd = np.asarray(fd['freqs'], dtype=float), np.asarray(fd['psd'], dtype=float)
        m = freqs <= 0.5
        if not m.any() or float(psd[m].max()) <= 0:
            self._note(c, 'No spectrum', x0, y0, x1, y1)
            return
        xs = x0 + freqs[m] / 0.5 * (x1 - x0)
        ys = y0 + psd[m] / float(psd[m].max()) * (y1 - y0)
        c.setStrokeColor(colors.HexColor('#9AA9B8'))
        c.setLineWidth(0.4)
        c.setDash(2, 1.5)
        for f in (0.04, 0.15, 0.40):
            c.line(x0 + f / 0.5 * (x1 - x0), y0, x0 + f / 0.5 * (x1 - x0), y1)
        c.setDash()
        self._polyline(c, xs, ys, colors.black, 0.6)

    def _rr_hist(self, c, cell, w, h):
        from reportlab.lib import colors
        from .panels.holter_hrv import _TRI_BIN_MS
        self._caption(c, cell, w)
        rr = cell.get('rr')
        n = 0 if rr is None else int(rr.size)
        self._top_line(c, (f"RRs {n:,}  Mean {float(rr.mean()):.0f} ms" if n else "RRs --"),
                       w, h, bold=False, size=6.0, centre=True)
        counts = None
        top = 1.0
        if n:
            edges = np.arange(0.0, P1_EV_RR_AXIS_MS + _TRI_BIN_MS, _TRI_BIN_MS)
            counts, edges = np.histogram(rr, bins=edges)
            top = float(max(1, counts.max()))
        x0, y0, x1, y1 = self._axes(c, w, h, [(x, str(int(x))) for x in (0, 500, 1000, 1500, 2000)],
                                    P1_EV_RR_AXIS_MS, [(0.0, '0'), (top, f"{int(top):,}")], top * 1.1)
        if counts is None:
            self._note(c, 'No saved beats', x0, y0, x1, y1)
            return
        c.setFillColor(colors.black)
        bw = (x1 - x0) * _TRI_BIN_MS / P1_EV_RR_AXIS_MS
        for k, cnt in enumerate(counts):
            if cnt > 0:
                c.rect(x0 + k * bw, y0, max(0.3, bw), cnt / (top * 1.1) * (y1 - y0), stroke=0, fill=1)


def _build_with_page1_frame(doc, story: list, on_page, top: float, bottom: float) -> None:
    """doc.build(story, onFirstPage=on_page, onLaterPages=on_page) as
    SimpleDocTemplate.build does it (page templates 'First' and 'Later', the
    doc switching to 'Later' after each page), except that the 'First'
    frame runs from `top` under the page's top edge to `bottom` over its
    bottom edge (points) instead of the doc's margins: a page with its own
    heading box has no header line, so the box can sit higher (the user,
    2026-12-15, with a standard Holter summary page: "uper vali headings and
    all ko thoda uper shift kr do naa taaki spacing mile"). 'First' is page
    1's, and the page a PageBreak(nextTemplate='First') starts -- the
    Summary Page after the COMPREHENSIVE ECG SUMMARY page (2026-12-16).
    Every other page keeps the doc's margins. A third template, 'Landscape':
    the doc's page turned, in the doc's margins -- a horizontal ECG strip's
    pages (report_strips.strip_flowables; 2026-12-18, E82). With `top` /
    `bottom` the doc's own margins, 'First' is laid out as 'Later'."""
    from reportlab.lib.pagesizes import landscape
    from reportlab.platypus import Frame, PageTemplate
    from reportlab.platypus.doctemplate import BaseDocTemplate
    doc._calc()
    later = Frame(doc.leftMargin, doc.bottomMargin, doc.width, doc.height, id='normal')
    first = Frame(doc.leftMargin, bottom, doc.width, doc.pagesize[1] - top - bottom, id='first')
    land_w, land_h = landscape(doc.pagesize)
    wide = Frame(doc.leftMargin, doc.bottomMargin, land_w - doc.leftMargin - doc.rightMargin,
                 land_h - doc.topMargin - doc.bottomMargin, id='landscape')
    doc.addPageTemplates([PageTemplate(id='First', frames=first, onPage=on_page, pagesize=doc.pagesize),
                          PageTemplate(id='Later', frames=later, onPage=on_page, pagesize=doc.pagesize),
                          PageTemplate(id='Landscape', frames=wide, onPage=on_page,
                                       pagesize=(land_w, land_h))])
    BaseDocTemplate.build(doc, story)


def _page1_body_fit(content: list, grow_last=None):
    """Page 1's body (`content`, "1. RECORDING SUMMARY" to the sign-off) as
    one flowable that fits what is left of page 1: at full size when it
    fits, else shrunk, centred, by the least scale that fits. A KeepInFrame
    (mode 'shrink') whose scale is found by bisection: reportlab's own
    estimate shrank page 1 to 87% and left 9 mm unused (2026-12-15, 2026-12-10
    10:54:52 copy). Laid out at width x scale, so the text wraps wider and
    fixed-width tables stay centred.
    grow_last: (build, tallest) -- when the body fits with room to spare,
    the last item (a Table, the sign-off) is rebuilt by build(row height,
    points) with its last row taller by that room, up to `tallest` points:
    the signing row takes what page 1 has left (2026-12-15; its 18 mm
    'MINROWHEIGHT' is no reportlab command, the row was ~6 mm). Never when
    the body is shrunk. The COMPREHENSIVE ECG SUMMARY page's body is one
    too (2026-12-16, _findings_page_flowables): FINDINGS, then its
    Conclusion box, whose text row takes what that page has left."""
    from reportlab.platypus.flowables import KeepInFrame, _listWrapOn

    class _Page1Fit(KeepInFrame):
        def wrap(self, avail_w, avail_h):
            max_w = float(min(self.maxWidth or avail_w, avail_w))
            max_h = float(min(self.maxHeight or avail_h, avail_h))
            if grow_last is not None:
                self._content[-1] = content[-1]      # every layout from the sign-off as built

            def size(s):
                w, h = _listWrapOn(self._content, s * max_w, self.canv, fakeWidth=self.fakeWidth)
                return w / s, h / s
            w, h = size(1.0)
            scale = 1.0
            if h <= max_h and grow_last is not None:
                build, tallest = grow_last
                row = float(content[-1]._rowHeights[-1])        # set by the layout above
                extra = min(max_h - h - 0.5, tallest - row)
                if extra > 0.5:
                    self._content[-1] = build(row + extra)
                    w, h = size(1.0)
            if h > max_h:
                # fits at s = h / max_h (text only gets shorter laid out
                # wider), not at 1: the least s that fits, to 0.1%
                lo, hi = 1.0, h / max_h
                while hi - lo > 0.001:
                    mid = (lo + hi) / 2.0
                    if size(mid)[1] <= max_h:
                        hi = mid
                    else:
                        lo = mid
                scale = hi
                w, h = size(scale)
            self._scale = scale
            self.width, self.height = w, h
            return w, h

    return _Page1Fit(0, 0, list(content), mode='shrink', hAlign='CENTER')


# -- The COMPREHENSIVE ECG SUMMARY page (2026-12-16) ---------------------------
# The report's first page, before the Summary Page (the user, with a
# standard Holter's first page -- its findings in words and a final
# interpretation: "mujhe ek Comprehensive ecg summary page chaiye,
# comphrehensive holter ecg summary page se phele jisme ye findings ki
# summary aaye ... or niche conclusion aaye jo doctor likh sake"): page 1's
# heading box and patient details, FINDINGS -- a paragraph in the standard
# Holter's order and wording, from page 1's own numbers (_findings_facts,
# _findings_sentences) -- and a Conclusion box with the doctor's text
# (EDIT PREVIEW, load_report_conclusion), blank without one, taking the
# rest of the page.
FINDINGS_PAGE_TITLE = "COMPREHENSIVE ECG SUMMARY"
# The Conclusion box's text row grows to fill the page, up to this (the
# whole page; _page1_body_fit's grow_last)
FINDINGS_CONCLUSION_MAX_MM = 250.0
# Rhythm labels of sinus origin for "Predominant underlying rhythm was Sinus
# Rhythm" (_predominant_rhythm). The AV blocks count there too: a sinus
# rhythm conducted slowly or not every time -- the standard Holter's
# findings say "Predominant underlying rhythm was Sinus Rhythm" over AV
# block episodes.
_SINUS_RHYTHM_LABELS = ('normal sinus rhythm', 'sinus bradycardia', 'sinus tachycardia', 'sinus arrhythmia')


def _is_af_label(label: str) -> bool:
    """Atrial Fibrillation / Atrial Flutter (any wording), as page 1's AF /
    Flutter box counts them -- 'fibrillation' alone would take Ventricular
    Fibrillation in too."""
    low = str(label or '').lower()
    return ('fibrillation' in low or 'flutter' in low) and 'ventricular' not in low


def _span_union_sec(spans) -> float:
    """Seconds the (start s, end s) spans cover, overlaps counted once."""
    total, reach = 0.0, None
    for s, e in sorted((float(a), float(b)) for a, b in spans):
        if e <= s:
            continue
        if reach is None or s >= reach:
            total += e - s
            reach = e
        elif e > reach:
            total += e - reach
            reach = e
    return total


def _predominant_rhythm(events, asystole, duration: float) -> Optional[str]:
    """The underlying rhythm of most of the recording, for the findings'
    "Predominant underlying rhythm was ...": the time of each rhythm in the
    report's auto segments (`events`, _load_auto_segment_events) and the
    Asystole stretches (`asystole`, _load_asystole_events), clipped to the
    recording. "Sinus Rhythm" is the time no segment covers (the report and
    Full Disclosure show it as Normal Sinus Rhythm) and the time of
    _SINUS_RHYTHM_LABELS and the AV blocks; every other rhythm label counts
    on its own. Left out: the bundle branch blocks (the detector draws them
    over the rhythm, a layer of their own: the rhythm under them is counted)
    and Artifact / Unidentified (noise: no rhythm to read, and not sinus
    time either). None without a recording length or any rhythm time."""
    if duration <= 0:
        return None
    time_of, covered = {}, []
    for e in list(events or []) + [dict(a, label='Asystole') for a in (asystole or [])]:
        label = str(e.get('label', '') or '').strip()
        low = label.lower()
        try:
            s = max(0.0, float(e.get('start_sec', 0.0) or 0.0))
            t = min(duration, float(e.get('end_sec', 0.0) or 0.0))
        except (TypeError, ValueError):
            continue
        if t <= s or 'bundle branch block' in low:
            continue
        covered.append((s, t))
        if low in _NOT_ARRHYTHMIA_LABELS:
            continue
        name = 'Sinus Rhythm' if (low in _SINUS_RHYTHM_LABELS or 'av block' in low) else label
        time_of[name] = time_of.get(name, 0.0) + (t - s)
    time_of['Sinus Rhythm'] = time_of.get('Sinus Rhythm', 0.0) + max(0.0, duration - _span_union_sec(covered))
    name, sec = max(time_of.items(), key=lambda kv: kv[1])
    return name if sec > 0 else None


def _findings_rank(label: str) -> tuple:
    """Where a rhythm label comes in the findings (a sort key; equal keys
    keep the ARRHYTHMIA SUMMARY's order): the AV blocks by degree -- first,
    second (Mobitz I, Mobitz II, 2:1), third -- then the bundle branch
    blocks; of the other rhythms the ventricular ones, then the rest, the
    sinus ones last."""
    low = str(label or '').lower()
    if 'av block' in low:
        for rank, key in enumerate(('first', 'mobitz i)', 'mobitz ii', '2:1', 'second', 'third')):
            if key in low:
                return (0, rank)
        return (0, 9)
    if 'bundle branch block' in low:
        return (1, 0)
    if 'ventricular' in low and 'supraventricular' not in low:
        return (2, 0)
    return (2, 2) if 'sinus' in low else (2, 1)


def _st_type_figures(episodes, wall) -> Optional[tuple]:
    """(episodes, total s, largest mV or None, its episode's start as
    wall(s) prints it) of one ST type (ST Elevation or ST Depression), as
    the ST ANALYSIS page's table works them out (_st_group_summary there:
    report_strips._st_pick -- the highest for elevation, the lowest for
    depression, as the Max ST strip and page 1; E94); None without an
    episode."""
    if not episodes:
        return None
    total = sum(max(0.0, float(e['end_sec']) - float(e['start_sec'])) for e in episodes)
    from .report_strips import _st_pick
    picked = _st_pick(episodes)
    best_ep = picked[0][1] if picked else None
    best_val = best_ep['_max_mv'] if best_ep is not None else None
    at = wall(float(best_ep['start_sec'])) if best_ep is not None else None
    return len(episodes), total, best_val, at


def _findings_facts(L: dict, session_dir: str, summary: dict, duration_text: str,
                    auto_events, manual_segments, arrhy_counts: dict) -> dict:
    """What the COMPREHENSIVE ECG SUMMARY page's findings say
    (_findings_sentences), from what _generate_pdf_report worked out for
    page 1: `L`, its locals after page 1 (a figure page 1's grid could not
    work out is left out), and the report's lists -- `auto_events`
    (_load_auto_segment_events), the doctor's `manual_segments`,
    `arrhy_counts` (the ARRHYTHMIA SUMMARY's labels and episodes, Artifact
    / Unidentified still in). Times as page 1 prints them (_grid_wallclock,
    MM-DD HH:MM:SS)."""
    wall = L.get('_grid_wallclock') or (lambda s: _format_system_time(session_dir, s))
    duration = float(summary.get('duration_sec', 0) or 0)
    f = {
        'duration_text': duration_text,
        # the Brief Summary's total: the detector's beats, the live tally without them
        'total_beats': int((L.get('_report_total_beats') if L.get('_grid_beats_from_detector')
                            else summary.get('total_beats', 0)) or 0),
        'quality_pct': float(summary.get('avg_quality', 0) or 0) * 100.0,     # as the Clinical Impression
    }

    # the Heart Rate box: Min / Max (5 beats in a row) at their times, Avg
    hr = L.get('_report_hr')
    if hr:
        f['hr'] = {'avg': float(hr['avg']), 'min': float(hr['min']), 'min_at': wall(hr['min_t']),
                   'max': float(hr['max']), 'max_at': wall(hr['max_t'])}
    elif float(summary.get('max_hr', 0) or 0) > 0:
        f['hr'] = {'avg': float(summary.get('avg_hr', 0) or 0),
                   'min': float(summary.get('min_hr', 0) or 0), 'min_at': str(summary.get('min_hr_time', '') or '-'),
                   'max': float(summary.get('max_hr', 0) or 0), 'max_at': str(summary.get('max_hr_time', '') or '-')}

    # The rhythm findings (predominant rhythm, AV / bundle branch blocks, AF,
    # other episodes) when the auto segments could be read
    # (auto_segments_read) -- with or without "Auto Arrhythmia Detection"
    # clicked since 2026-12-30 (_load_auto_segment_events); was: only after
    # the click
    f['auto_run'] = bool(auto_events) or auto_segments_read(session_dir)
    asystole = _load_asystole_events(session_dir)
    f['predominant'] = _predominant_rhythm(auto_events, asystole, duration) if f['auto_run'] else None

    # Each ARRHYTHMIA SUMMARY row (its episodes; Artifact / Unidentified
    # out, as there): Normal Sinus Rhythm and AF / Flutter have their own
    # sentences; the AV / bundle branch blocks are "conduction" -- the AV
    # blocks first, by degree, then the bundle branch blocks -- the rest
    # "other rhythm episodes": the ventricular ones first, the sinus ones
    # last (_findings_rank); in a group the table's order (most episodes
    # first). Total time: the label's auto and manual segments.
    spans = {}
    for e in list(auto_events or []) + list(manual_segments or []):
        try:
            s = float(e.get('start_sec', 0.0) or 0.0)
            t = float(e.get('end_sec', s) or s)
        except (TypeError, ValueError, AttributeError):
            continue
        spans.setdefault(str(e.get('label', '')), []).append((s, t))
    conduction, episodes = [], []
    rows = sorted(((k, v) for k, v in (arrhy_counts or {}).items()
                   if str(k).strip().lower() not in _NOT_ARRHYTHMIA_LABELS), key=lambda x: -x[1])
    for label, count in rows:
        low = str(label).strip().lower()
        if low == 'normal sinus rhythm' or _is_af_label(low):
            continue
        total = _span_union_sec(spans.get(label, [])) or None
        (conduction if ('av block' in low or 'bundle branch block' in low) else episodes).append(
            (str(label), int(count), total))
    f['conduction'] = sorted(conduction, key=lambda x: _findings_rank(x[0]))
    f['episodes'] = sorted(episodes, key=lambda x: _findings_rank(x[0]))

    # AF / Flutter as page 1's box: af_episodes (the auto segments and the
    # ones marked by hand), af_summary's numbers -- burden = their time / the
    # recording, the longest (the first of equal ones) at its start
    af = af_episodes(session_dir, auto_events)
    if af:
        afs = af_summary(af, duration)
        f['af'] = {'labels': afs['by_type'], 'burden_pct': afs['pct'],
                   'total_sec': afs['total_sec'], 'longest_sec': afs['longest_sec'],
                   'longest_at': wall(float(afs['longest_start']))}

    # Pauses (>= PAUSE_SEC) and the Longest RR, as the Heart Rate box: when
    # there is a pause, the longest one is the Longest RR (the same beats)
    f['pauses'] = int(L.get('_report_pauses', summary.get('pauses', 0)) or 0)
    rr_ms = float(L.get('_longest_rr_ms', 0.0) or 0.0)
    f['longest_rr'] = (rr_ms / 1000.0, wall(float(L.get('_longest_rr_t', 0.0) or 0.0))) if rr_ms > 0 else None
    if asystole:
        def a_len(e):
            return float(e.get('end_sec', 0.0) or 0.0) - float(e.get('start_sec', 0.0) or 0.0)
        a = max(asystole, key=a_len)
        f['asystole'] = {'count': len(asystole), 'longest_sec': max(0.0, a_len(a)),
                         'longest_at': wall(float(a.get('start_sec', 0.0) or 0.0))}

    # VE / SVE boxes: Single, Couplet, Triplet / Quadruplet, Bigeminy /
    # Trigeminy, the 5+ runs, Total, R-on-T
    for key, patterns, total in (('sve', '_sve_patterns', '_sve_total'), ('ve', '_ve_patterns', '_ve_total')):
        p = L.get(patterns)
        if p is not None:
            f[key] = dict(p, total=int(L.get(total, 0) or 0))
    if 've' in f:
        f['ve']['r_on_t'] = len(L.get('_r_on_t_beats') or [])
    f['escape'] = dict(L.get('_escape_summary') or {})
    # V / SV runs: LONGEST_RUN_MIN_BEATS+ beats faster than
    # LONGEST_RUN_MIN_BPM -- the boxes' Longest V / SV run, and the fastest
    # one as the ECG STRIPS' auto strips find it (_longest_and_fastest)
    from .report_strips import _longest_and_fastest
    for key, name in (('v_runs', '_ve_runs'), ('sv_runs', '_sve_runs')):
        runs = L.get(name)
        if runs is None:
            continue
        fast = [r for r in runs if r[0] >= LONGEST_RUN_MIN_BEATS and r[2] > 0 and 60.0 / r[2] > LONGEST_RUN_MIN_BPM]
        longest, fastest = _longest_and_fastest(runs)
        f[key] = {'count': len(fast),
                  'longest': None if longest is None else (longest[0], longest[1], wall(longest[2])),
                  'fastest': None if fastest is None else (fastest[0], fastest[1], wall(fastest[2])),
                  'same': longest is not None and fastest is not None and abs(longest[2] - fastest[2]) < 1e-6}

    # the Paced box
    paced = int(L.get('_paced_total', 0) or 0)
    if paced:
        rates = list(L.get('_paced_rates_bpm') or [])
        kinds = dict(L.get('_paced_by_kind') or {})
        f['paced'] = {'total': paced, 'atrial': int(kinds.get('A', 0) or 0),
                      'ventricular': int(kinds.get('V', 0) or 0), 'av': int(kinds.get('AV', 0) or 0),
                      'min': min(rates) if rates else None, 'max': max(rates) if rates else None,
                      'avg': (sum(rates) / len(rates)) if rates else None}

    # the ST ANALYSIS page's episodes
    st = _load_st_episodes(session_dir)
    f['st'] = {key: _st_type_figures([e for e in st if e.get('label') == label], wall)
               for key, label in (('depression', 'ST Depression'), ('elevation', 'ST Elevation'))}

    # the Heart Rate Variability box (LF/HF "--" there when the frequency
    # domain is invalid: left out here)
    hrv = L.get('_hrv') or {}
    if hrv:
        f['hrv'] = {'sdnn': float(hrv.get('sdnn', 0) or 0), 'rmssd': float(hrv.get('rmssd', 0) or 0),
                    'pnn50': float(hrv.get('pnn50', 0) or 0), 'tri': float(hrv.get('triangular_index', 0) or 0),
                    'lf_hf': None if _fd_invalid(summary) else float(hrv.get('lf_hf_ratio', 0) or 0)}
    return f


def _findings_sentences(f: dict) -> List[str]:
    """The FINDINGS paragraph of the COMPREHENSIVE ECG SUMMARY page, a
    sentence each (ReportLab markup, the figures bold), from
    _findings_facts: the recording, heart rate, predominant rhythm, AV /
    bundle branch blocks, V and SV runs, AF / Flutter, other rhythm
    episodes, pauses, asystole, SVE and VE beats, paced beats, ST, HRV --
    the standard Holter's findings' order and wording ("Patient had a min
    HR of ...", "Predominant underlying rhythm was ...", "... occurred,
    lasting a total of ..."). SVE / VE beats as a count and its share of
    all beats, their couplets / triplets / runs as counts (page 1's):
    no "rare / occasional / frequent" (no source for those words'
    cut-offs). Without the Auto Arrhythmia Detection click, one sentence
    says the rhythm findings were not assessed."""
    from xml.sax.saxutils import escape
    out = []
    tb = int(f.get('total_beats', 0) or 0)

    def b(text):
        return f"<b>{text}</b>"

    def count_of(n, one, many=None):
        return f"{n:,} {one if n == 1 else (many or one + 's')}"

    def bold_count(n, one, many=None):
        return f"{b(f'{n:,}')} {one if n == 1 else (many or one + 's')}"

    def share(beats):
        # % of all beats; "<0.01%" rather than "0.00%" for a few beats
        if not tb:
            return "--"
        pct = 100.0 * beats / tb
        return "<0.01%" if 0 < pct < 0.005 else f"{pct:.2f}%"

    def and_list(items):
        items = list(items)
        return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]

    quality = f"{float(f.get('quality_pct', 0.0) or 0.0):.1f}%"
    out.append(f"The recording lasted {b(escape(str(f.get('duration_text') or '--')))}; "
               f"{b(f'{tb:,}')} beats were analysed and the overall signal quality was {b(quality)}.")

    hr = f.get('hr')
    if hr:
        lo, hi, avg = f"{hr['min']:.0f} bpm", f"{hr['max']:.0f} bpm", f"{hr['avg']:.0f} bpm"
        out.append(f"Patient had a min HR of {b(lo)} ({escape(str(hr['min_at']))}), max HR of {b(hi)} "
                   f"({escape(str(hr['max_at']))}), and avg HR of {b(avg)}.")

    if not f.get('auto_run'):
        out.append("Rhythm episodes (atrial fibrillation / flutter, AV blocks and others) were not assessed: "
                   "the rhythm analysis could not be read for this recording.")
    elif f.get('predominant'):
        out.append(f"Predominant underlying rhythm was {b(escape(f['predominant']))}.")

    for label, n, total in f.get('conduction') or []:
        low = label.lower()
        if 'first-degree' in low or 'bundle branch block' in low:
            tail = f", total {_sec_to_hms(total)}" if total else ""
            out.append(f"{b(escape(label))} was present ({count_of(n, 'episode')}{tail}).")
        else:
            tail = f", lasting a total of {b(_sec_to_hms(total))}" if total else ""
            out.append(f"{b(f'{n:,}')} episode{'s' if n != 1 else ''} of {b(escape(label))} occurred{tail}.")

    for key, kind, beat in (('v_runs', 'ventricular', 'VE'), ('sv_runs', 'supraventricular', 'SVE')):
        r = f.get(key)
        if not r or not r.get('count') or r.get('longest') is None:
            continue

        def run_text(x):
            n_beats, bpm, at = x
            return f"{b(f'{n_beats} beats')} with an avg rate of {b(f'{bpm:.0f} bpm')} ({escape(str(at))})"
        n = r['count']
        head = (f"{b(f'{n:,}')} {kind} run{'s' if n != 1 else ''} ({LONGEST_RUN_MIN_BEATS} or more {beat} beats "
                f"faster than {LONGEST_RUN_MIN_BPM:.0f} bpm) occurred")
        if n == 1:
            tail = f", lasting {run_text(r['longest'])}"
        elif r.get('same') or r.get('fastest') is None:
            tail = f", the longest and fastest lasting {run_text(r['longest'])}"
        else:
            tail = f", the fastest lasting {run_text(r['fastest'])}, the longest lasting {run_text(r['longest'])}"
        out.append(head + tail + ".")

    if f.get('auto_run'):
        af = f.get('af')
        if af:
            names = and_list(f"{b(escape(label))} ({count_of(n, 'episode')})" for label, n in af['labels'])
            burden = f"{af['burden_pct']:.2f}%"
            at = escape(str(af['longest_at']))
            if sum(n for _, n in af['labels']) == 1:
                out.append(f"{names} occurred at {at}, lasting {b(_sec_to_hms(af['longest_sec']))}: "
                           f"a burden of {b(burden)}.")
            else:
                out.append(f"{names} occurred, with a burden of {b(burden)} (total {_sec_to_hms(af['total_sec'])}); "
                           f"the longest episode lasted {b(_sec_to_hms(af['longest_sec']))} ({at}).")
        else:
            out.append("No atrial fibrillation or flutter was detected.")

    episodes = f.get('episodes') or []
    if episodes:
        items = [f"{b(escape(label))} ({count_of(n, 'episode')}" + (f", total {_sec_to_hms(t)}" if t else "") + ")"
                 for label, n, t in episodes]
        out.append("Other rhythm episodes: " + ", ".join(items) + ".")

    n_pauses = int(f.get('pauses', 0) or 0)
    rr = f.get('longest_rr')
    if n_pauses:
        tail = ""
        if rr and rr[0] >= PAUSE_SEC:
            tail = (f", {'lasting' if n_pauses == 1 else 'the longest lasting'} {b(f'{rr[0]:.2f} s')} "
                    f"({escape(str(rr[1]))})")
        out.append(f"{b(f'{n_pauses:,}')} pause{'s' if n_pauses != 1 else ''} of {PAUSE_SEC:.1f} s or more "
                   f"occurred{tail}.")
    elif rr:
        out.append(f"No pause of {PAUSE_SEC:.1f} s or more occurred; the longest RR interval was "
                   f"{b(f'{rr[0]:.2f} s')} ({escape(str(rr[1]))}).")

    a = f.get('asystole')
    if a:
        n = a['count']
        longest = f"{a['longest_sec']:.1f} s"
        out.append(f"{b(f'{n:,}')} asystole episode{'s' if n != 1 else ''} occurred, "
                   f"{'lasting' if n == 1 else 'the longest lasting'} {b(longest)} ({escape(str(a['longest_at']))}).")

    for key, name, short, adj in (('sve', 'supraventricular ectopic (SVE)', 'SVE', 'Supraventricular'),
                                  ('ve', 'ventricular ectopic (VE)', 'VE', 'Ventricular')):
        e = f.get(key)
        if e is None:
            continue
        total = int(e.get('total', 0) or 0)
        if not total:
            out.append(f"No {name} beats were seen.")
            continue
        # the beats as a share of all beats; the box's patterns as counts
        # (couplets ... are episodes, as page 1 counts them)
        single, couplet, triplet = (int(e.get(k, 0) or 0) for k in ('single', 'couplet', 'triplet'))
        quad, runs = int(e.get('quadruplet', 0) or 0), int(e.get('run', 0) or 0)
        parts = [f"{b(f'{single:,}')} isolated", bold_count(couplet, 'couplet'), bold_count(triplet, 'triplet')]
        if quad:
            parts.append(bold_count(quad, 'quadruplet'))
        if runs:
            parts.append(bold_count(runs, 'run') + " of 5 or more beats")
        out.append(f"{short} beats: {b(f'{total:,}')} ({share(total)} of all beats): " + ", ".join(parts) + ".")
        geminy = [f"{word} ({count_of(int(e.get(word, 0) or 0), 'beat')})" for word in ('bigeminy', 'trigeminy')
                  if int(e.get(word, 0) or 0)]
        if geminy:
            out.append(f"{adj} {and_list(geminy)} {'were' if len(geminy) > 1 else 'was'} present.")
        if key == 've' and int(e.get('r_on_t', 0) or 0):
            n = int(e['r_on_t'])
            out.append(f"{b(f'{n:,}')} R-on-T PVC{'s' if n != 1 else ''} {'were' if n != 1 else 'was'} seen.")

    esc = f.get('escape') or {}
    escape_lines = (
        ('ventricular_escape', 'ventricular escape beat', 'ventricular escape rhythm'),
        ('atrial_escape', 'atrial escape beat', 'atrial escape rhythm'),
        ('junctional_escape', 'junctional escape beat', 'junctional escape rhythm'),
    )
    for key, beat_name, rhythm_name in escape_lines:
        n = int(esc.get(key, 0) or 0)
        r = int(esc.get(key + '_rhythm', 0) or 0)
        if n:
            text = f"{b(f'{n:,}')} {beat_name}{'s' if n != 1 else ''}"
            if r:
                text += f", including {b(f'{r:,}')} {rhythm_name}{'s' if r != 1 else ''}"
            # the verb goes with the beats: "1 ... beat was", "3 ... beats were"
            out.append(text + (" was observed." if n == 1 else " were observed."))
    jp = int(esc.get('junctional_premature', 0) or 0)
    if jp:
        out.append(f"{b(f'{jp:,}')} junctional premature beat{'s' if jp != 1 else ''} "
                   f"{'was' if jp == 1 else 'were'} observed.")

    p = f.get('paced')
    if p:
        kinds = f"atrial {p['atrial']:,}, ventricular {p['ventricular']:,}, AV sequential {p['av']:,}"
        rate = ""
        if p.get('min') is not None:
            rate = f", paced rate {p['min']:.0f}-{p['max']:.0f} bpm (avg {p['avg']:.0f} bpm)"
        paced_n = f"{p['total']:,}"
        out.append(f"Paced beats: {b(paced_n)} ({share(p['total'])} of all beats; {kinds}){rate}.")

    st = f.get('st')
    if st is not None:
        said = False
        for key, name in (('depression', 'ST depression'), ('elevation', 'ST elevation')):
            x = st.get(key)
            if not x:
                continue
            n, total, val, at = x
            tail = f", the largest {b(f'{val:+.2f} mV')} ({escape(str(at))})" if val is not None else ""
            out.append(f"{name}: {count_of(n, 'episode')} (total {_sec_to_hms(total)}){tail}.")
            said = True
        if not said:
            out.append("No ST elevation or depression episode was detected.")

    h = f.get('hrv')
    if h:
        lf_hf = f", LF/HF {b(format(h['lf_hf'], '.3f'))}" if h.get('lf_hf') is not None else ""
        out.append(f"Heart rate variability: SDNN {b(format(h['sdnn'], '.1f') + ' ms')}, "
                   f"rMSSD {b(format(h['rmssd'], '.1f') + ' ms')}, pNN50 {b(format(h['pnn50'], '.2f') + '%')}, "
                   f"triangular index {b(format(h['tri'], '.2f'))}{lf_hf}.")
    return out


def _findings_page_flowables(session_dir: str, patient_info: dict, summary: dict, sentences: List[str],
                             conclusion: str, h1_style, body_style, navy, orange, dark, gray, border) -> list:
    """The COMPREHENSIVE ECG SUMMARY page (see the note above): page 1's
    heading box and patient details (_page1_header_flowables, the title
    FINDINGS_PAGE_TITLE), then -- one block, shrunk only when it is too
    long for the page (_page1_body_fit) -- "FINDINGS" as page 1's "1.
    RECORDING SUMMARY" heading, the findings (`sentences`, one paragraph)
    and the Conclusion box: "Conclusion:" and the doctor's text
    (`conclusion`, its line breaks kept; nothing when empty), its text row
    taking what is left of the page (grow_last, up to
    FINDINGS_CONCLUSION_MAX_MM) -- room to write on a printed copy. The
    box is as wide as the findings, also when the block is shrunk
    (_AcrossBox)."""
    from xml.sax.saxutils import escape
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.units import mm
    from reportlab.platypus import HRFlowable, Paragraph, Spacer, Table, TableStyle
    from reportlab.platypus.flowables import Flowable
    head = _page1_header_flowables(session_dir, patient_info, summary, FINDINGS_PAGE_TITLE,
                                   navy=navy, orange=orange, dark=dark, gray=gray, border=border)
    heading = ParagraphStyle('H1Findings', parent=h1_style, spaceBefore=2.5 * mm, spaceAfter=1 * mm)
    text_style = ParagraphStyle('FindingsText', parent=body_style, fontSize=9.2, leading=12.8, spaceAfter=0)
    title_style = ParagraphStyle('ConclusionTitle', parent=body_style, fontName='Helvetica-Bold',
                                 fontSize=10.5, leading=13, textColor=dark, spaceAfter=0)
    note_style = ParagraphStyle('ConclusionText', parent=body_style, fontSize=9.6, leading=13.4, spaceAfter=0)
    text = (conclusion or '').strip()

    class _AcrossBox(Flowable):
        """The Conclusion box, built again at each layout: _P1_WIDTH_MM
        wide, as the boxes above it, at full size; when _page1_body_fit
        shrinks the block (laying it out wider) wider by as much, so it
        stays as wide as the findings -- a fixed 180 mm table came out
        narrower than them, centred (seen with a 159-sentence
        conclusion). The full-size layout is the narrowest one it gets
        (the first). `_rowHeights`: the table's, for grow_last."""

        def __init__(self, text_row_h=None):
            Flowable.__init__(self)
            self.hAlign = 'CENTER'            # as a Table: 180 mm, centred on the 176 mm text
            self._text_row_h = text_row_h
            self._table = None
            self._full_w = None

        def wrap(self, avail_w, avail_h):
            self._full_w = min(self._full_w or avail_w, avail_w)
            width = _P1_WIDTH_MM * mm * avail_w / self._full_w
            self._table = conclusion_box(width, self._text_row_h)
            self.width, self.height = self._table.wrap(avail_w, avail_h)
            self._rowHeights = self._table._rowHeights
            return self.width, self.height

        def draw(self):
            self._table.drawOn(self.canv, 0, 0)

    def conclusion_box(width, text_row_h=None):
        note = Paragraph(escape(text).replace('\r\n', '\n').replace('\n', '<br/>'), note_style) if text else ''
        t = Table([[Paragraph('Conclusion:', title_style)], [note]], colWidths=[width],
                  rowHeights=[None, text_row_h])
        t.setStyle(TableStyle([
            ('BOX', (0, 0), (-1, -1), 0.8, border),
            ('ROUNDEDCORNERS', [_P1_RADIUS_PT] * 4),
            ('VALIGN', (0, 0), (-1, -1), 'TOP'),
            ('LEFTPADDING', (0, 0), (-1, -1), 3 * mm),
            ('RIGHTPADDING', (0, 0), (-1, -1), 3 * mm),
            ('TOPPADDING', (0, 0), (-1, 0), 2.5 * mm),
            ('BOTTOMPADDING', (0, 0), (-1, 0), 1.0 * mm),
            ('TOPPADDING', (0, 1), (-1, 1), 1.0 * mm),
            ('BOTTOMPADDING', (0, 1), (-1, 1), 3.0 * mm),
        ]))
        return t

    findings = " ".join(sentences) if sentences else "The findings could not be worked out for this recording."
    body = [
        Paragraph("FINDINGS", heading),
        HRFlowable(width="100%", thickness=1, color=orange, spaceAfter=2.0 * mm),
        Paragraph(findings, text_style),
        Spacer(1, 4.0 * mm),
        _AcrossBox(),
    ]
    return head + [_page1_body_fit(body, grow_last=(_AcrossBox, FINDINGS_CONCLUSION_MAX_MM * mm))]


def _page1_events_flowables(session_dir: str, beats, raw_beats, hr, longest_rr, longest_v,
                            wallclock, navy, dark, border, background, title_colour, band) -> list:
    """Page 1's SIGNIFICANT ECG EVENTS box (see the note above), its title in
    its own band (no heading paragraph: page 1 has no room for one); []
    when the recording cannot be read (the rest of page 1 is unchanged)."""
    try:
        cells = _page1_events_cells(session_dir, beats, raw_beats, hr, longest_rr, longest_v, wallclock)
    except Exception as exc:
        print(f"[HolterReport] Significant ECG events not drawn: {exc}")
        return []
    return [_Page1EventsPanel(cells, navy, dark, border, background, title_colour, band)]


def _generate_hrv_summary_plots(session_dir: str) -> Optional[list]:
    """The HRV SUMMARY page's four charts, as a clinical Holter's HRV summary:
    HRV-TD Entire (the HRV tab's NN histogram and figures of its Entire row,
    0 s to the recording's end -- the same numbers as the HRV TIME DOMAIN
    table's Entire row), HRV-FD Entire (the HRV-FD tab's spectrum and
    figures of its Entire row), the Lorenz plot and the RR histogram (the
    LORENZ tab's points: the PVC / PAC detector's beats with the doctor's
    segment labels). [_HrvChart] in that order, made on every report; None
    without saved beats (the page then says so)."""
    got = _nn_hrv_periods(session_dir)
    if got is None:
        return None
    nn, t0, dur, _periods = got
    try:
        from .panels.holter_hrv import hrv_figures, hrv_frequency
        from .lorenz_beats import lorenz_points
    except Exception as exc:
        print(f"[HolterReport] HRV summary unavailable: {exc}")
        return None
    span = _hrv_period_span(t0, 0.0, dur)
    try:
        points = lorenz_points(session_dir)
    except Exception as exc:
        print(f"[HolterReport] HRV summary Lorenz points: {exc}")
        points = None
    try:
        return [_nn_histogram_chart(hrv_figures(nn, 0.0, dur), 'HRV-TD Entire', span, _HRV_SUMMARY_MM),
                _psd_chart(hrv_frequency(nn, 0.0, dur), 'HRV-FD Entire', span),
                _lorenz_chart(points, 'Lorenz Plot', span),
                _rr_histogram_chart(points, 'RR Histogram', span)]
    except Exception as exc:
        print(f"[HolterReport] HRV summary chart error: {exc}")
        return None


def _generate_hrv_rr_plot(session_dir: str, metrics: list) -> str:
    """The HRV page's chart for a recording without saved beats (live, not
    analysed -- its table then shows the live worker's figures too): every
    RR of the live 5 s chunks, 30 bins. Analysed recordings get
    _generate_nn_histogram_plots."""
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        rr_ms = []
        for metric in metrics or []:
            for value in (metric.get('rr_intervals_list') or []):
                try:
                    value = float(value)
                    if 250.0 <= value <= 3000.0:
                        rr_ms.append(value / 1000.0)
                except (TypeError, ValueError):
                    pass
        if not rr_ms:
            return ""

        plot_path = os.path.join(session_dir, 'hrv_rr_distribution.png')
        metrics_path = os.path.join(session_dir, 'metrics.jsonl')
        if (os.path.exists(plot_path)
                and (not os.path.exists(metrics_path)
                     or os.path.getmtime(plot_path) >= os.path.getmtime(metrics_path))):
            return plot_path

        fig, ax = plt.subplots(figsize=(4.6, 3.0))
        ax.hist(rr_ms, bins=30, color='#17324D', edgecolor='#17324D')
        ax.set_title('D1', fontsize=9, color='#17324D')
        ax.set_xlabel('RR interval (s)', fontsize=7)
        ax.set_ylabel('Count', fontsize=7)
        ax.tick_params(labelsize=7)
        ax.grid(True, axis='y', alpha=0.2)
        fig.tight_layout()
        fig.savefig(plot_path, dpi=120, bbox_inches='tight')
        plt.close(fig)
        return plot_path
    except Exception as exc:
        print(f"[HolterReport] HRV plot error: {exc}")
        return ""


def _generate_hourly_hr_chart(session_dir: str, hourly_hr: dict) -> str:
    """Generate bar chart of hourly mean HR, save as PNG."""
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        if not hourly_hr:
            return ""

        chart_path = os.path.join(session_dir, 'hourly_hr_chart.png')
        metrics_path = os.path.join(session_dir, 'metrics.jsonl')
        if (os.path.exists(chart_path)
                and (not os.path.exists(metrics_path)
                     or os.path.getmtime(chart_path) >= os.path.getmtime(metrics_path))):
            return chart_path

        hours = sorted(hourly_hr.keys())
        values = [hourly_hr[h] for h in hours]

        fig, ax = plt.subplots(figsize=(10, 3))
        bars = ax.bar(hours, values, color='#197C86', alpha=0.86, width=0.7)
        ax.axhline(y=60, color='#E65100', linestyle='--', alpha=0.7, label='60 bpm')
        ax.axhline(y=100, color='#B71C1C', linestyle='--', alpha=0.7, label='100 bpm')
        ax.set_xlabel('Hour of Recording', fontsize=9)
        ax.set_ylabel('Mean HR (bpm)', fontsize=9)
        ax.set_title('Hourly Heart Rate Trend', fontsize=10, fontweight='bold', color='#17324D')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3, axis='y')
        ax.set_xticks(hours)
        ax.tick_params(labelsize=8)
        plt.tight_layout()

        plt.savefig(chart_path, dpi=120, bbox_inches='tight')
        plt.close(fig)
        return chart_path
    except Exception as e:
        print(f"[HolterReport] Chart error: {e}")
        return ""


def _compute_interval_stats(session_dir: str, auto_segment_events=None) -> dict:
    """PR / QRS / QT / QTc values for the interval statistics, measured beat
    by beat on the recording itself (pqrst_measure.interval_stats): one
    value per 10 s frame where it can be read for that frame's rhythm --
    no PR in AFib / VFib / Third-degree AV Block ..., no QT in Atrial
    Flutter, nothing in a noisy or Unidentified frame. The rhythms count
    whether or not "Auto Arrhythmia Detection" was clicked: the Atrial
    Flutter segments, auto or manual, always (auto_segment_edits.
    rhythm_spans; 2026-12-08: QT 560 ms on a Flutter frame, its T end on an
    F wave), and `auto_segment_events` (_load_auto_segment_events) since
    2026-12-30 -- before, it held the auto ones only after the click, so a
    PR was still read in AFib, VT, SVT, VFib and third-degree AV block
    frames there (pqrst_measure.NO_PR_RHYTHMS; 2026-12-23_12-22-57: PR mean
    133 ms with those frames, 154 ms without them). Was: the live
    pipeline's metrics.jsonl values, which carried e.g. a PR in Atrial
    Fibrillation and a QT past the next beat at >= 120 bpm."""
    stats = {'pr_ms': [], 'qrs_ms': [], 'qt_ms': [], 'qtc_ms': []}
    ecgh_path = os.path.join(session_dir, 'recording.ecgh')
    if not os.path.exists(ecgh_path):
        return stats
    try:
        from .pqrst_measure import NO_QT_RHYTHMS, interval_stats
        from .auto_segment_edits import rhythm_spans
        segments = list(auto_segment_events or []) + [
            {'label': lbl, 'start_sec': s, 'end_sec': e} for s, e, lbl in rhythm_spans(session_dir, NO_QT_RHYTHMS)]
        return interval_stats(ecgh_path, segments)
    except Exception as e:
        print(f"[HolterReport] Interval statistics error: {e}")
        return stats


# Labels left out of page 1's "Arrhythmias detected" list (the user,
# 2026-12-16: "Artifact, unidetified vale episodes ko Arrhythmias detected
# list se hata do") and of the NUMERICAL SUMMARY TABLE's ARRHYTHMIA SUMMARY
# rows ("Numerical Summary Table vale me Arrthymia summary k arrthymia type
# se bhi hta do ye dono"): noise and an unreadable stretch, not a rhythm
# finding. Those two only, and the Full Disclosure's manual "Artifact (X)"
# marking (holter_full_disclosure.MANUAL_ARTIFACT_LABEL, 2026-12-17) with
# them -- page 1's "summary shows" sentence before the list and the EVENT
# TIMELINE still show them.
_NOT_ARRHYTHMIA_LABELS = ('artifact', 'unidentified', 'artifact (x)')


def _auto_conclusion(summary: dict, filtered_arrhy_counts: Optional[dict] = None) -> str:
    """
    Generate an auto-summary conclusion text.
    User request: Only show rhythm/arrhythmia findings, nothing extra.
    Artifact and Unidentified episodes are not listed (_NOT_ARRHYTHMIA_LABELS);
    when they are all there is, there is no "Arrhythmias detected" sentence.
    """
    lines = []
    arrhy = filtered_arrhy_counts if filtered_arrhy_counts is not None else summary.get('arrhythmia_counts', {})

    if not arrhy:
        lines.append("Normal sinus rhythm throughout the recording with no significant arrhythmias.")
    else:
        # Print detected issues/arrhythmias (not Artifact / Unidentified)
        listed = {k: v for k, v in arrhy.items() if str(k).strip().lower() not in _NOT_ARRHYTHMIA_LABELS}
        if listed:
            arrhy_list = ', '.join(f"{k} ({v} episode{'s' if v > 1 else ''})" for k, v in listed.items())
            lines.append(f"Arrhythmias detected: {arrhy_list}.")

    return " ".join(lines)


# ---------------------------------------------------------------------------
# QT REPORT page (2026-12-07, the user, after a clinical Holter's QT report):
# one row per histogram -- the bars on the left, its figures in a box on the
# right -- drawn in the report's Helvetica, as the HRV charts above.
# ---------------------------------------------------------------------------
_QT_ROW_MM = (180.0, 33.0)          # one histogram row, as printed
_QT_BOX_MM = 58.0                   # its figures box
_QT_FS = 6.8


class _QtHistRow(_Flowable):
    """One QT REPORT histogram (bars per bin of a qt_dispersion QT_HIST /
    QTD_HIST spec, the count over each bar, the bin edges under it with "lo-"
    / "hi+" at the ends, a round count axis whose top tick sits below the
    frame's top, so the count over a bar reaching it stays inside) and,
    right of it, a box with its title and its figures (lines of text)."""

    def __init__(self, counts, spec, box_title: str, lines, note=None):
        super().__init__()
        self.width, self.height = _QT_ROW_MM[0] * 72.0 / 25.4, _QT_ROW_MM[1] * 72.0 / 25.4
        self.counts, self.spec = list(counts), spec
        self.box_title, self.lines, self.note = box_title, list(lines), note

    def wrap(self, avail_w, avail_h):
        return self.width, self.height

    def draw(self):
        from reportlab.lib import colors
        c = self.canv
        w, h = self.width, self.height
        box_w = _QT_BOX_MM * 72.0 / 25.4
        x0, x1 = 26.0, w - box_w - 14.0
        y0, y1 = 13.0, h - 5.0
        y_top = y1 - 9.0                # the top tick; the frame's top (y1) above it
        lo, step, n = self.spec
        top = max(self.counts) if self.counts else 0
        unit = next((u for u in (1, 2, 5, 10, 20, 25, 50, 100, 200, 250, 500, 1000, 2000, 2500, 5000, 10000)
                     if top <= 4 * u), 25000)
        y_max = 4.0 * unit
        c.saveState()
        c.setFont('Helvetica-Bold', _QT_FS)
        c.setLineWidth(0.3)
        for k in range(5):
            y = y0 + k / 4.0 * (y_top - y0)
            c.setStrokeColor(colors.HexColor('#C9D3DC'))
            c.setDash(2, 2)
            c.line(x0, y, x1, y)
            c.setDash()
            c.setFillColor(colors.black)
            c.drawRightString(x0 - 3.0, y - 2.3, str(int(k * unit)))
        bar_w = (x1 - x0) / float(n)
        for i, cnt in enumerate(self.counts):
            if cnt <= 0:
                continue
            bh = cnt / y_max * (y_top - y0)
            c.setFillColor(colors.HexColor('#6E6E6E'))
            c.setStrokeColor(colors.black)
            c.setLineWidth(0.4)
            c.rect(x0 + i * bar_w + 1.5, y0, bar_w - 3.0, bh, stroke=1, fill=1)
            c.setFillColor(colors.black)
            c.drawCentredString(x0 + (i + 0.5) * bar_w, y0 + bh + 1.8, str(int(cnt)))
        c.setStrokeColor(colors.black)
        c.setLineWidth(0.6)
        c.rect(x0, y0, x1 - x0, y1 - y0, stroke=1, fill=0)
        c.setFillColor(colors.black)
        for k in range(n + 1):
            v = lo + k * step
            label = f"{v:.0f}-" if k == 0 else f"{v:.0f}+" if k == n else f"{v:.0f}"
            x = x0 + k * bar_w
            c.line(x, y0, x, y0 - 2.0)
            c.drawCentredString(x, y0 - 9.0, label)
        if self.note:
            c.setFillColor(colors.HexColor('#607080'))
            c.drawCentredString((x0 + x1) / 2.0, (y0 + y1) / 2.0, self.note)
        # the figures box
        bx = w - box_w
        c.setStrokeColor(colors.black)
        c.setLineWidth(0.6)
        c.roundRect(bx, 1.0, box_w, h - 2.0, 4.0, stroke=1, fill=0)
        c.setFillColor(colors.black)
        c.setFont('Helvetica-Bold', 7.2)
        c.drawCentredString(bx + box_w / 2.0, h - 11.0, self.box_title)
        c.setFont('Helvetica-Bold', _QT_FS)
        if self.lines:
            step_y = min(10.5, (h - 22.0) / float(len(self.lines)))
            y = h - 22.0
            for line in self.lines:
                c.drawString(bx + 8.0, y, line)
                y -= step_y
        c.restoreState()


# ---------------------------------------------------------------------------
# HEART RATE TREND REPORT page
# ---------------------------------------------------------------------------
# The chart's clock time axis (_hr_trend_ticks): ticks on whole steps of the
# shortest of these (minutes) that gives at most HR_TREND_MAX_TICKS ticks.
HR_TREND_TICK_MINUTES = (1, 2, 5, 10, 15, 30, 60, 120, 180, 240, 360, 720)
HR_TREND_MAX_TICKS = 12
# A multi-day recording's trend (hr_trend.MULTI_DAY_SEC): one row this tall
# (mm) per day (_hr_trend_day_windows), ticks every HR_TREND_DAY_TICK_HOURS.
HR_TREND_DAY_ROW_MM = 72
HR_TREND_DAY_TICK_HOURS = 2


def _hr_duration_text(sec) -> str:
    """A time span as the HEART RATE TREND tables print it: "0 s" (none),
    "4.2 s" (under 10 s), "42 s", "3 m 12 s", "1 h 02 m"."""
    sec = max(0.0, float(sec or 0.0))
    if sec <= 0.0:
        return "0 s"
    if sec < 10.0:
        return f"{sec:.1f} s"
    if sec < 59.5:
        return f"{sec:.0f} s"
    minutes, s = divmod(int(round(sec)), 60)
    if minutes < 60:
        return f"{minutes} m {s:02d} s"
    hours, minutes = divmod(minutes, 60)
    return f"{hours} h {minutes:02d} m"


def _hr_trend_day_windows(start_epoch, rec_sec: float) -> List[Tuple[float, float, str]]:
    """[(from s, to s from the recording start, name)] of a multi-day
    recording's trend rows: one per calendar day it touches, midnight to
    midnight ("D2, 2026-10-26"; D1 the start's date, as hr_trend.clock_text),
    so every row has the same 24 h scale and the same clock times line up
    (day / night); without a start time one per 24 h from the start
    ("D2")."""
    from datetime import timedelta
    rec_sec = max(0.0, float(rec_sec or 0.0))
    try:
        t0 = float(start_epoch) if start_epoch and float(start_epoch) > 1e9 else None
    except (TypeError, ValueError):
        t0 = None
    out = []
    if t0 is None:
        k = 0
        while k == 0 or k * 86400.0 < rec_sec:
            out.append((k * 86400.0, (k + 1) * 86400.0, f"D{k + 1}"))
            k += 1
        return out
    day = datetime.fromtimestamp(t0).replace(hour=0, minute=0, second=0, microsecond=0)
    n = 1
    while True:
        nxt = day + timedelta(days=1)
        a, b = day.timestamp() - t0, nxt.timestamp() - t0
        out.append((a, b, f"D{n}, {day:%Y-%m-%d}"))
        if b >= rec_sec:
            return out
        day, n = nxt, n + 1


def _hr_trend_day_ticks(w0: float, w1: float) -> List[Tuple[float, str]]:
    """[(s, label)] of one day row (_hr_trend_day_windows, from midnight or
    a 24 h block's start): every HR_TREND_DAY_TICK_HOURS, "00:00" ...
    "24:00"."""
    step = HR_TREND_DAY_TICK_HOURS * 3600.0
    out, k = [], 0
    while w0 + k * step <= w1 + 1e-6:
        out.append((w0 + k * step, f"{k * HR_TREND_DAY_TICK_HOURS:02d}:00"))
        k += 1
    return out


def _hr_trend_ticks(start_epoch, duration: float) -> List[Tuple[float, str]]:
    """[(s from the recording start, label)] of the HEART RATE TREND chart's
    time axis, as a clinical Holter's trend: clock times on whole steps of
    the shortest HR_TREND_TICK_MINUTES with at most HR_TREND_MAX_TICKS ticks
    over `duration` s (5 min for a 26 min recording, 10 min for 1 h 45 min,
    2 h for 24 h), "HH:MM", a midnight after the first day "D2 00:00";
    without a start time the time from the start ("01:30") on the same
    steps from 0."""
    import math
    from datetime import timedelta
    duration = max(0.0, float(duration or 0.0))
    step = next((m for m in HR_TREND_TICK_MINUTES if duration / 60.0 / m <= HR_TREND_MAX_TICKS),
                HR_TREND_TICK_MINUTES[-1])
    step_sec = step * 60.0
    try:
        t0 = float(start_epoch) if start_epoch and float(start_epoch) > 1e9 else None
    except (TypeError, ValueError):
        t0 = None
    ticks = []
    if t0 is None:
        k = 0
        while k * step_sec <= duration + 1e-6:
            s = k * step_sec
            ticks.append((s, f"{int(s // 3600):02d}:{int(s % 3600 // 60):02d}"))
            k += 1
        return ticks
    d0 = datetime.fromtimestamp(t0)
    midnight = d0.replace(hour=0, minute=0, second=0, microsecond=0)
    k = int(math.ceil((d0 - midnight).total_seconds() / step_sec - 1e-9))
    while True:
        tick = midnight + timedelta(seconds=k * step_sec)
        s = tick.timestamp() - t0
        if s > duration + 1e-6:
            break
        day = (tick.date() - d0.date()).days + 1
        label = f"D{day} 00:00" if day > 1 and tick.hour == 0 and tick.minute == 0 else tick.strftime('%H:%M')
        ticks.append((s, label))
        k += 1
    return ticks


class _HrTrendReportChart(_Flowable):
    """The HEART RATE TREND page's chart, as a clinical Holter's heart-rate
    trend (hr_trend.calculate_hr_trend, the app's HR trend minutes):
      - each counted clock minute's mean heart rate as a line that breaks
        at the gaps (hr_trend.trend_minutes 'run'; a lone minute a short
        dash) over a grey bar of its longest - shortest R-R's rate,
        0 - 250 bpm, the y axis labelled "bpm";
      - under it one lane per hr_trend.EVENT_LANES name (AFib / Flutter,
        Other SVT, Pause, AV Block, VT, VFib), its name left of a light track and
        each event a bar from its start to its end (at least 2 pt wide);
      - under the lanes the clock time axis (_hr_trend_ticks), its dotted
        lines running up through the lanes and the chart.
    The x axis is the recording from its start to its last beat; all of it
    inside the flowable. `start_epoch`: the report's start time
    (_report_recording_start_time, as the tables' times); the result's own
    without it. `window` (from s, to s from the start): one day row of a
    multi-day recording instead (_hr_trend_day_windows; its ticks
    _hr_trend_day_ticks), the part of it outside the recording shaded;
    `title` over the chart, `height_mm` its height. (2026-12-28, E98, the
    user: "iss text ko htao ... standard 12 lead holter k according" -- was
    a "Start" and an "End" word for the axis, drawn in among the lane
    names, no lane tracks, the line straight across gaps. 2026-12-29: the
    day rows.)"""

    LANE_ROW = 8.0                   # pt per lane

    def __init__(self, result, start_epoch=None, window=None, title='Heart Rate Trend', height_mm=105):
        super().__init__()
        self.width, self.height = 180 * 72.0 / 25.4, float(height_mm) * 72.0 / 25.4
        self.result = result or {}
        self.start_epoch = start_epoch or self.result.get('start_epoch')
        self.window = window
        self.title = title

    def wrap(self, avail_w, avail_h):
        return self.width, self.height

    def draw(self):
        from reportlab.lib import colors
        from .hr_trend import EVENT_LANES
        c = self.canv
        c.saveState()
        x0, x1 = 52.0, self.width - 8.0
        top = self.height - 12.0
        axis_label_y = 3.0                              # the time labels' baseline
        lanes_bottom = 13.0                             # the time axis line
        lane_names = [name for name, _words in EVENT_LANES]
        lanes_top = lanes_bottom + len(lane_names) * self.LANE_ROW
        chart_bottom, chart_top = lanes_top + 6.0, top - 4.0
        rec_sec = float(self.result.get('duration_sec', 0.0) or 0.0)
        if self.window:
            w0, w1 = float(self.window[0]), float(self.window[1])
            ticks = _hr_trend_day_ticks(w0, w1)
        else:
            w0, w1 = 0.0, max(1.0, rec_sec)
            ticks = _hr_trend_ticks(self.start_epoch, rec_sec)
        span = max(1.0, w1 - w0)

        def px(sec):
            return x0 + min(max((float(sec) - w0) / span, 0.0), 1.0) * (x1 - x0)

        def py(bpm):
            return chart_bottom + min(max(float(bpm) / 250.0, 0.0), 1.0) * (chart_top - chart_bottom)

        c.setFont('Helvetica-Bold', 8)
        c.setFillColor(colors.black)
        c.drawString(x0, top + 1.0, self.title)
        if self.window:
            # a day row: the part of the day outside the recording shaded
            rec_end = float(self.result.get('recording_sec', rec_sec) or rec_sec)
            c.setFillColor(colors.HexColor('#EEF1F4'))
            for a, b in ((w0, min(0.0, w1)), (max(rec_end, w0), w1)):
                if b > a:
                    c.rect(px(a), lanes_bottom, px(b) - px(a), chart_top - lanes_bottom, stroke=0, fill=1)
            c.setFillColor(colors.black)
        c.setFont('Helvetica-Bold', 6.5)
        c.drawRightString(x0 - 4, top + 1.0, 'bpm')
        c.setStrokeColor(colors.HexColor('#C9D3DC'))
        c.setLineWidth(1.0)
        c.rect(x0, chart_bottom, x1 - x0, chart_top - chart_bottom, stroke=1, fill=0)
        for bpm in (50, 100, 150, 200, 250):
            y = py(bpm)
            c.setDash(2, 2)
            c.line(x0, y, x1, y)
            c.setDash()
            c.drawRightString(x0 - 4, y - 2, str(bpm))
        # the time grid: a dotted line per tick up through the lanes and the chart
        c.setStrokeColor(colors.HexColor('#D5DCE3'))
        c.setLineWidth(0.4)
        c.setDash(1, 2)
        for sec, _label in ticks:
            c.line(px(sec), lanes_bottom, px(sec), chart_top)
        c.setDash()
        minute = self.result.get('minute') or {}
        t = np.asarray(minute.get('t', []), dtype=float)
        mean = np.asarray(minute.get('mean', []), dtype=float)
        lo = np.asarray(minute.get('lo', []), dtype=float)
        hi = np.asarray(minute.get('hi', []), dtype=float)
        run = np.asarray(minute.get('run', []), dtype=float)
        if run.size != t.size:
            run = np.ones(t.size)
        if self.window and t.size:   # this day's minutes only
            keep = (t >= w0) & (t <= w1)
            t, mean, lo, hi, run = t[keep], mean[keep], lo[keep], hi[keep], run[keep]
        if t.size:
            c.setStrokeColor(colors.HexColor('#9AA4AE'))
            c.setLineWidth(0.5)
            for tt, low, high in zip(t, lo, hi):
                c.line(px(tt), py(low), px(tt), py(high))
            c.setStrokeColor(colors.HexColor('#111111'))
            c.setLineWidth(1.1)
            first = 0
            for k in range(1, t.size + 1):
                if k < t.size and run[k] == run[first]:
                    continue
                if k - first == 1:          # a lone minute: a short dash
                    x, y = px(t[first]), py(mean[first])
                    c.line(x - 1.0, y, x + 1.0, y)
                else:
                    path = c.beginPath()
                    path.moveTo(px(t[first]), py(mean[first]))
                    for j in range(first + 1, k):
                        path.lineTo(px(t[j]), py(mean[j]))
                    c.drawPath(path, stroke=1, fill=0)
                first = k
        # the lanes
        c.setFont('Helvetica-Bold', 6.2)
        for lane_index, name in enumerate(lane_names):
            yc = lanes_top - (lane_index + 0.5) * self.LANE_ROW
            c.setFillColor(colors.HexColor('#555555'))
            c.drawRightString(x0 - 4, yc - 2.2, name)
            c.setStrokeColor(colors.HexColor('#C9D3DC'))
            c.setLineWidth(0.4)
            c.line(x0, yc, x1, yc)
            c.setFillColor(colors.HexColor('#4CAF50' if name == 'Other SVT' else '#D81B60'))
            for event in self.result.get('events', []):
                if event.get('lane') != name or event['end'] < w0 or event['start'] > w1:
                    continue
                a = px(event['start'])
                c.rect(a, yc - 2.0, max(2.0, px(event['end']) - a), 4.0, stroke=0, fill=1)
        # the clock time axis
        c.setStrokeColor(colors.HexColor('#9AA4AE'))
        c.setLineWidth(0.6)
        c.line(x0, lanes_bottom, x1, lanes_bottom)
        c.setFillColor(colors.black)
        c.setFont('Helvetica-Bold', 6.5)
        for sec, label in ticks:
            x = px(sec)
            c.line(x, lanes_bottom, x, lanes_bottom - 2.5)
            half = c.stringWidth(label, 'Helvetica-Bold', 6.5) / 2.0
            c.drawCentredString(min(max(x, half), self.width - half), axis_label_y, label)
        c.restoreState()


class _HrtReportChart(_Flowable):
    def __init__(self, values, minimum=None, maximum=None):
        super().__init__()
        self.width, self.height = 180 * 72.0 / 25.4, 70 * 72.0 / 25.4
        self.values = np.asarray(values if values is not None else [], dtype=float)
        self.minimum = np.asarray(minimum if minimum is not None else self.values, dtype=float)
        self.maximum = np.asarray(maximum if maximum is not None else self.values, dtype=float)

    def wrap(self, avail_w, avail_h):
        return self.width, self.height

    def draw(self):
        from reportlab.lib import colors
        c = self.canv
        x0, x1, y0, y1 = 38.0, self.width - 8.0, 18.0, self.height - 12.0
        finite = np.isfinite(self.values) if self.values.size else np.zeros(0, dtype=bool)
        c.setStrokeColor(colors.HexColor('#C9D3DC'))
        c.rect(x0, y0, x1 - x0, y1 - y0, stroke=1, fill=0)
        for i in range(5):
            y = y0 + i * (y1 - y0) / 4.0
            c.setDash(2, 2)
            c.line(x0, y, x1, y)
            c.setDash()
        if finite.any():
            vals = np.concatenate((self.minimum[np.isfinite(self.minimum)],
                                   self.maximum[np.isfinite(self.maximum)]))
            lo, hi = min(0.0, float(np.min(vals)) - 40.0), max(1000.0, float(np.max(vals)) + 40.0)
            def px(i): return x0 + i / max(1, len(self.values) - 1) * (x1 - x0)
            def py(v): return y0 + (float(v) - lo) / max(1.0, hi - lo) * (y1 - y0)
            def draw_line(values, color, width, dots=False):
                c.setStrokeColor(colors.HexColor(color))
                c.setFillColor(colors.HexColor(color))
                c.setLineWidth(width)
                last = None
                for i, v in enumerate(values):
                    if not np.isfinite(v):
                        last = None
                        continue
                    point = (px(i), py(v))
                    if last is not None:
                        c.line(last[0], last[1], point[0], point[1])
                    if dots:
                        c.circle(point[0], point[1], 1.8, stroke=0, fill=1)
                    last = point
            draw_line(self.minimum, '#607080', 0.7)
            draw_line(self.maximum, '#607080', 0.7)
            draw_line(self.values, '#1565C0', 1.5, True)
            c.setFillColor(colors.black)
            c.setFont('Helvetica-Bold', 6.5)
            for i in range(len(self.values)):
                c.drawCentredString(px(i), y0 - 9, str(i - 3))
        else:
            c.setFillColor(colors.HexColor('#607080'))
            c.setFont('Helvetica-Bold', 8)
            c.drawCentredString((x0 + x1) / 2.0, (y0 + y1) / 2.0, 'No eligible isolated PVC sequence')
        c.setFillColor(colors.black)
        c.setFont('Helvetica-Bold', 8)
        c.drawString(x0, self.height - 5, 'RR Tendency (min / mean / max, ms)')


# ---------------------------------------------------------------------------
# SLEEP APNEA REPORT page (2026-12-08, the user, after a clinical Holter's
# sleep apnea page): the trends over the whole recording, the figures of the
# UTILITIES > Sleep Apnea page's events, the Day / Night HRV, the Conclusion.
# ---------------------------------------------------------------------------
# Day and Night hours: the recording's own, from RECORD SETTINGS > HRV
# Setting (holter_record_settings.load_day_night_hours: saved in its folder
# on Apply / OK; Day 13 - 17 h, Night 23 - 05 h when nothing is saved).
_SA_CHART_MM = (180.0, 104.0)
_SA_FS = 6.8


def _sa_hour_mask(t, start_epoch: float, hours) -> np.ndarray:
    """True where the system time of `t` (s from the recording's start)
    falls in `hours` (a, b) -- across midnight when a > b."""
    d0 = datetime.fromtimestamp(float(start_epoch))
    since_midnight = d0.hour * 3600.0 + d0.minute * 60.0 + d0.second + d0.microsecond / 1e6
    hod = ((since_midnight + np.asarray(t, dtype=float)) % 86400.0) / 3600.0
    a, b = hours
    return ((hod >= a) & (hod < b)) if a < b else ((hod >= a) | (hod < b))


def _sa_day_night(nn, start_epoch, duration: float, day_hours, night_hours) -> dict:
    """{'day': {...}, 'night': {...}, 'night_sec'}: SDNN, SDNNIDX and rMSSD
    (holter_hrv.hrv_figures) of the HRV tab's NN intervals that end in the
    Day / Night hours (the recording's, load_day_night_hours) -- empty with
    fewer than a 5 min segment's minimum of NNs (holter_hrv._SEGMENT_MIN_NN)
    -- and the seconds of the recording in the Night hours. Nothing without
    the NNs or the recording's start time."""
    out = {'day': {}, 'night': {}, 'night_sec': 0.0}
    if not start_epoch or duration <= 0:
        return out
    out['night_sec'] = float(np.sum(_sa_hour_mask(np.arange(0.0, float(duration), 1.0), start_epoch,
                                                  night_hours)))
    if nn is None or not len(nn['t']):
        return out
    from .panels.holter_hrv import hrv_figures, _SEGMENT_MIN_NN
    for key, hours in (('day', day_hours), ('night', night_hours)):
        m = _sa_hour_mask(nn['t'], start_epoch, hours)
        if int(np.sum(m)) < _SEGMENT_MIN_NN:
            continue
        f = hrv_figures({k: np.asarray(v)[m] for k, v in nn.items()}, 0.0, float(duration) + 1.0)
        out[key] = {k: f.get(k) for k in ('sdnn', 'sdnnidx', 'rmssd')}
    return out


class _SaTrendChart(_Flowable):
    """The SLEEP APNEA REPORT trends over the whole recording on one time
    axis (system time, "D2" at midnight: the Sleep Apnea page's
    _time_axis_labels): on top the heart rate the screening reads (the
    sinus beats' 1 Hz rate, 0 - 200 bpm, each column its min - max, as that
    page draws it) with the suspected events as bars along its top; under it
    the HRV tab's SDNN, SDNNIDX and rMSSD trends (holter_hrv.hrv_tendency: a
    point per 5 min, the line broken where a segment has too few NNs) on
    that tab's axes, doubled to fit a larger value."""

    def __init__(self, hr, events, trends, duration, start_epoch):
        super().__init__()
        self.width, self.height = _SA_CHART_MM[0] * 72.0 / 25.4, _SA_CHART_MM[1] * 72.0 / 25.4
        self.hr = np.asarray(hr if hr is not None else [], dtype=float)
        self.events, self.trends = list(events or []), dict(trends or {})
        self.duration, self.start_epoch = max(1.0, float(duration or 0.0)), start_epoch

    def wrap(self, avail_w, avail_h):
        return self.width, self.height

    def _panel(self, c, x0, x1, bot, top, name, unit, y_max, labels, px, time_labels):
        """A frame with its name / unit, 0 and top ticks, the time grid."""
        from reportlab.lib import colors
        c.setLineWidth(0.3)
        c.setStrokeColor(colors.HexColor('#C9D3DC'))
        c.setDash(2, 2)
        for sec, _lab in labels:
            c.line(px(sec), bot, px(sec), top)
        c.line(x0, (bot + top) / 2.0, x1, (bot + top) / 2.0)
        c.setDash()
        c.setStrokeColor(colors.black)
        c.setLineWidth(0.6)
        c.rect(x0, bot, x1 - x0, top - bot, stroke=1, fill=0)
        c.setFillColor(colors.black)
        c.setFont('Helvetica-Bold', _SA_FS)
        c.drawRightString(x0 - 3.0, bot + 1.5, '0')
        c.drawRightString(x0 - 3.0, (bot + top) / 2.0 - 2.3, f"{y_max / 2.0:.0f}")
        c.drawRightString(x0 - 3.0, top - 7.0, f"{y_max:.0f}")
        c.setFont('Helvetica-Bold', 7.2)
        c.drawCentredString(22.0, (bot + top) / 2.0 + 2.0, name)
        c.setFont('Helvetica-Bold', _SA_FS)
        c.drawCentredString(22.0, (bot + top) / 2.0 - 7.0, unit)
        if time_labels:
            for sec, lab in labels:
                c.line(px(sec), bot, px(sec), bot - 2.5)
                c.drawCentredString(px(sec), bot - 10.0, lab)

    def draw(self):
        from reportlab.lib import colors
        from .panels.holter_utilities import _time_axis_labels
        from .panels.holter_hrv import TREND_ROWS
        c = self.canv
        w, h = self.width, self.height
        x0, x1 = 64.0, w - 8.0
        dur = self.duration
        labels = _time_axis_labels(self.start_epoch, dur)

        def px(sec):
            return x0 + min(1.0, max(0.0, float(sec) / dur)) * (x1 - x0)

        c.saveState()
        # heart rate
        hr_top = h - 12.0
        hr_bot = hr_top - 70.0
        self._panel(c, x0, x1, hr_bot, hr_top, 'HR', 'bpm', 200.0, labels, px, True)
        n = self.hr.size
        if n < 2 or np.isnan(self.hr).all():
            c.setFillColor(colors.HexColor('#607080'))
            c.drawCentredString((x0 + x1) / 2.0, (hr_bot + hr_top) / 2.0, 'No analysed sinus beats')
        else:
            cols = max(1, int(x1 - x0))
            edges = np.linspace(0, n, cols + 1).astype(int)
            c.setStrokeColor(colors.HexColor('#22303C'))
            c.setLineWidth(0.6)
            for i in range(cols):
                seg = self.hr[edges[i]:max(edges[i] + 1, edges[i + 1])]
                if seg.size == 0 or np.isnan(seg).all():
                    continue
                lo, hi = max(0.0, float(np.nanmin(seg))), min(200.0, float(np.nanmax(seg)))
                y_lo = hr_bot + lo / 200.0 * (hr_top - hr_bot)
                y_hi = hr_bot + hi / 200.0 * (hr_top - hr_bot)
                c.line(x0 + i + 0.5, y_lo, x0 + i + 0.5, max(y_hi, y_lo + 0.6))
        # the events, and what their bars are
        ev_col = colors.HexColor('#1565C0')
        c.setFillColor(ev_col)
        for ev in self.events:
            a, b = px(ev['start']), px(ev['end'])
            c.rect(a, hr_top - 4.5, max(1.0, b - a), 3.0, stroke=0, fill=1)
        c.rect(x1 - 118.0, hr_top + 3.0, 9.0, 3.0, stroke=0, fill=1)
        c.setFillColor(colors.black)
        c.setFont('Helvetica-Bold', _SA_FS)
        c.drawString(x1 - 106.0, hr_top + 2.4, f"Suspected sleep apnea event ({len(self.events)})")
        # SDNN / SDNNIDX / rMSSD, stacked
        rows = [r for r in TREND_ROWS if r[0] in ('sdnn', 'sdnnidx', 'rmssd')]
        st_top = hr_bot - 22.0
        row_h = (st_top - 14.0) / float(len(rows))
        t = np.asarray(self.trends.get('t', []), dtype=float)
        for i, (key, name, unit, base) in enumerate(rows):
            top = st_top - i * row_h
            bot = top - row_h
            v = np.asarray(self.trends.get(key, []), dtype=float)
            ok = np.isfinite(v) if v.size == t.size else np.zeros(0, dtype=bool)
            y_max = float(base)
            if ok.any():
                while float(np.max(v[ok])) > y_max:
                    y_max *= 2.0
            self._panel(c, x0, x1, bot, top, name, unit, y_max, labels, px, i == len(rows) - 1)
            if not ok.any():
                c.setFillColor(colors.HexColor('#607080'))
                c.drawCentredString((x0 + x1) / 2.0, (bot + top) / 2.0 - 2.0, 'Too few NN intervals')
                continue
            c.setStrokeColor(colors.HexColor('#22303C'))
            c.setFillColor(colors.HexColor('#22303C'))
            c.setLineWidth(0.7)

            def py(val):
                return bot + min(1.0, max(0.0, val / y_max)) * (top - bot)
            k = 0
            while k < t.size:
                if not ok[k]:
                    k += 1
                    continue
                j = k
                while j + 1 < t.size and ok[j + 1]:
                    j += 1
                if j == k:
                    c.circle(px(t[k]), py(v[k]), 0.9, stroke=0, fill=1)
                else:
                    path = c.beginPath()
                    path.moveTo(px(t[k]), py(v[k]))
                    for m in range(k + 1, j + 1):
                        path.lineTo(px(t[m]), py(v[m]))
                    c.drawPath(path, stroke=1, fill=0)
                k = j + 1
        c.restoreState()


def _generate_text_report(session_dir, patient_info, summary, output_path) -> str:
    """Fallback plain-text report when reportlab is unavailable."""
    summary = _with_nn_hrv(session_dir, summary)
    _pw = 'ms2' if summary.get('hrv_source') == 'nn' else 's2'
    _pf = '.1f' if summary.get('hrv_source') == 'nn' else '.3f'
    # "--" when the frequency domain could not be worked out (_fd_invalid)
    _fdv = lambda key: '--' if _fd_invalid(summary) else f"{summary.get(key, 0):{_pf}} {_pw}"
    lines = [
        "=" * 60,
        "COMPREHENSIVE ECG ANALYSIS REPORT",
        "=" * 60,
        f"Patient: {patient_info.get('name', 'Unknown')}",
        f"Doctor: {patient_info.get('doctor', '--')}",
        f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        "",
        "SUMMARY",
        f"  Duration: {summary.get('duration_sec',0)/3600:.1f} hours",
        f"  Total Beats: {summary.get('total_beats',0):,}",
        f"  Avg HR: {summary.get('avg_hr',0):.0f} bpm",
        f"  Max HR: {summary.get('max_hr',0):.0f} bpm",
        f"  Min HR: {summary.get('min_hr',0):.0f} bpm",
        "",
        "HRV",
        f"  SDNN:  {summary.get('sdnn',0):.1f} ms",
        f"  rMSSD: {summary.get('rmssd',0):.1f} ms",
        f"  pNN50: {summary.get('pnn50',0):.2f}%",
        f"  TriIdx: {summary.get('triidx',0):.2f}",
        f"  VLF: {_fdv('vlf_power')}",
        f"  LF: {_fdv('lf_power')}",
        f"  HF: {_fdv('hf_power')}",
        f"  LF/HF: {'--' if _fd_invalid(summary) else format(summary.get('lf_hf_ratio', 0), '.3f')}",
        "",
        "ARRHYTHMIAS",
    ]
    # Calculate combined and filtered arrhythmia counts
    auto_segment_events = _load_auto_segment_events(session_dir)
    auto_segment_counts = {}
    for event in auto_segment_events:
        label = str(event.get('label', 'Unknown'))
        auto_segment_counts[label] = auto_segment_counts.get(label, 0) + 1

    manual_beats = []
    manual_beats_path = os.path.join(session_dir, 'manual_beats.json')
    if os.path.exists(manual_beats_path):
        try:
            with open(manual_beats_path, 'r') as _mb_f:
                manual_beats = json.load(_mb_f)
        except Exception:
            pass

    manual_segments = []
    manual_segments_path = os.path.join(session_dir, 'manual_segments.json')
    if os.path.exists(manual_segments_path):
        try:
            with open(manual_segments_path, 'r') as _ms_f:
                manual_segments = json.load(_ms_f)
        except Exception:
            pass

    manual_arrhy_counts = {}
    for mb in manual_beats:
        if not (mb.get('is_manual', False) or (mb.get('marking_mode') is not None) or (mb.get('batch_id') is not None)):
            continue
        lbl = mb.get('label', 'N')
        short_code = lbl
        if '(' in lbl and ')' in lbl:
            short_code = lbl.split('(')[1].split(')')[0]
        if short_code != 'N':
            manual_arrhy_counts[lbl] = manual_arrhy_counts.get(lbl, 0) + 1

    for seg in manual_segments:
        lbl = seg.get('label', 'Unknown')
        manual_arrhy_counts[lbl] = manual_arrhy_counts.get(lbl, 0) + 1

    arrhy_counts = summary.get('arrhythmia_counts', {})
    combined_arrhy_counts = {}
    for label, count in arrhy_counts.items():
        if label not in auto_segment_counts and not _detector_owns_label(label):
            combined_arrhy_counts[label] = count
    for label, count in auto_segment_counts.items():
        combined_arrhy_counts[label] = count
    for label, count in manual_arrhy_counts.items():
        combined_arrhy_counts[label] = combined_arrhy_counts.get(label, 0) + count

    excluded_summary_terms = (
        'long qt', 'prolonged qt', 'wide qrs', 'premature ventricular contraction', 'pvc',
        'second-degree', 'second degree', 'third-degree', 'third degree',
    )
    # Auto-segment AV blocks are reported, same as in the PDF summary.
    filtered_arrhy_counts = {
        k: v for k, v in combined_arrhy_counts.items()
        if (
            (k in auto_segment_counts and 'av block' in k.lower())
            or not any(term in k.lower() for term in excluded_summary_terms)
        )
        and not ('sinus rhythm' in k.lower() and 'normal sinus rhythm' not in k.lower())
    }

    if filtered_arrhy_counts:
        for label, count in sorted(filtered_arrhy_counts.items(), key=lambda x: -x[1]):
            lines.append(f"  {label}: {count} episode(s)")
    else:
        lines.append("  None detected")

    # Build complete timeline events (Badge labels for auto-detection + exact Manual Markings)
    timeline_events = _build_timeline_events(session_dir)
    
    if timeline_events:
        lines += ["", "EVENT TIMELINE"]
        for event in timeline_events:
            lines.append(
                f"  {_format_system_time(session_dir, float(event.get('timestamp', 0.0) or 0.0))} | "
                f"{event.get('label', event.get('event_type', 'Event'))} | "
                f"{event.get('source', '')}"
            )

    lines += ["", "=" * 60, "Physician Signature: _______________", "Date: _______________"]

    with open(output_path, 'w') as f:
        f.write('\n'.join(lines))

    return output_path


def _sec_to_hms(seconds: float) -> str:
    seconds = max(0.0, float(seconds or 0.0))
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


# Called once per event/beat row while building the report (easily
# thousands of times on a long recording) -- caches recording_index.json's
# start_time per session_dir instead of re-reading and re-parsing that file
# (a per-second index, multiple MB on a 14h recording) on every call. Safe:
# the file is written once by ECGHFileWriter.finalize() and never changes
# for a completed session; the mtime check only guards a stale cache across
# repeated finalize()/reopen cycles within the same process.
_report_system_time_start_cache: dict = {}


def _report_recording_start_time(session_dir: str):
    index_path = os.path.join(session_dir, 'recording_index.json')
    try:
        mtime = os.path.getmtime(index_path)
    except OSError:
        return None
    cached = _report_system_time_start_cache.get(session_dir)
    if cached is not None and cached[0] == mtime:
        return cached[1]
    try:
        with open(index_path, 'r') as f:
            start_time = json.load(f).get('start_time')
    except Exception as e:
        print(f"[HolterReport] Error reading system time: {e}")
        start_time = None
    _report_system_time_start_cache[session_dir] = (mtime, start_time)
    return start_time


def _format_system_time(session_dir: str, chunk_timestamp: float) -> str:
    """
    Convert chunk timestamp to system recording time.
    Reads start_time from recording.ecgh index and adds chunk timestamp.
    """
    start_time = _report_recording_start_time(session_dir)
    if start_time:
        system_time = datetime.fromtimestamp(start_time + chunk_timestamp)
        return system_time.strftime('%H:%M:%S')
    # Fallback to chunk time in HH:MM:SS format
    return _sec_to_hms(chunk_timestamp)


def _get_recording_start_end(session_dir: str, duration_sec: float) -> tuple:
    """Return recording start and end date-time strings."""
    start_time = None
    try:
        import json
        index_path = os.path.join(session_dir, 'recording_index.json')
        if os.path.exists(index_path):
            with open(index_path, 'r') as f:
                index_data = json.load(f)
            start_time = index_data.get('start_time')
    except Exception as e:
        print(f"[HolterReport] Error reading start time: {e}")

    if not start_time:
        ecgh_path = os.path.join(session_dir, 'recording.ecgh')
        if os.path.exists(ecgh_path):
            start_time = os.path.getmtime(ecgh_path) - duration_sec
        else:
            import time
            start_time = time.time() - duration_sec

    from datetime import datetime
    start_dt = datetime.fromtimestamp(start_time)
    end_dt = datetime.fromtimestamp(start_time + duration_sec)
    return start_dt.strftime('%Y-%m-%d %H:%M:%S'), end_dt.strftime('%Y-%m-%d %H:%M:%S')
