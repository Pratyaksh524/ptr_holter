"""PR / QRS / QT of one Full Disclosure frame, measured in a worker PROCESS.

holter_full_disclosure._update_pr_qrs_label shows the frame's PR / QRS / QT
(pqrst_measure.measure_beats + frame_status). That measurement is pure
Python beat by beat (0.5-1.2 s for a 10 s frame, 3+ s for a 2 Min frame on
2026-12-10_10-54-52) and on a thread it still holds the GIL nearly the
whole time: the scroll frames then took 80-650 ms instead of 20-60
(measured 2026-12-11 with the real dialog offscreen). A process has its
own GIL, so the strips scroll on while it measures.

One process, started on first use (spawn, as the detection pools in
auto_segment_arrthymia_detection) and kept for the life of the app; the
child imports only this module, the reader and pqrst_measure. Not part of
any detection cache's code fingerprint (nothing in ecg/ imports it).
"""
from __future__ import annotations

import atexit
import multiprocessing
import os
import threading
from concurrent.futures import Future, ProcessPoolExecutor
from typing import Any, Dict, List, Optional, Tuple

_pool: Optional[ProcessPoolExecutor] = None
_pool_lock = threading.Lock()
_pool_broken = False


def measure_frame(path: str, start_sec: float, end_sec: float) -> Tuple[List[Dict[str, Any]], str]:
    """(beats, status) of the frame -- pqrst_measure.measure_beats and
    frame_status on the recording at `path`. Runs in the worker process
    (or wherever it is called)."""
    try:
        from ecg.holter.file_format import ECGHFileReader
        from ecg.holter.pqrst_measure import measure_beats, frame_status
    except ImportError:
        from .file_format import ECGHFileReader
        from .pqrst_measure import measure_beats, frame_status
    reader = ECGHFileReader(path)
    try:
        return measure_beats(reader, start_sec, end_sec), frame_status(reader, start_sec, end_sec)
    finally:
        try:
            reader.close()
        except Exception:
            pass


def _shutdown():
    global _pool
    with _pool_lock:
        pool, _pool = _pool, None
    if pool is not None:
        try:
            pool.shutdown(wait=False, cancel_futures=True)
        except Exception:
            pass


def submit(path: str, start_sec: float, end_sec: float) -> Optional[Future]:
    """Measure the frame in the worker process; the Future resolves to
    (beats, status). None when no worker process can be had (the caller
    then measures on a thread)."""
    global _pool, _pool_broken
    if _pool_broken or not path or not os.path.isfile(path):
        return None
    try:
        with _pool_lock:
            if _pool is None:
                _pool = ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context('spawn'))
                atexit.register(_shutdown)
            pool = _pool
        return pool.submit(measure_frame, path, float(start_sec), float(end_sec))
    except Exception as e:
        print(f"[Full Disclosure] PR/QRS/QT worker process unavailable: {e}")
        _pool_broken = True
        return None


def reset_after_failure():
    """A submitted measurement raised BrokenProcessPool (the child died):
    drop the pool so the next submit starts a fresh one."""
    _shutdown()
