"""Graphical Holter statistics overview.

This module is deliberately a presentation layer.  It does not detect beats,
calculate HRV, or create new clinical thresholds.  The caller supplies the
already calculated values from the Holter analysis pipeline and this module
only arranges them in the compact clinical overview figure.
"""

from __future__ import annotations

import os
from typing import Any, Dict, Iterable, Optional

import numpy as np


def _as_array(values: Iterable[Any]) -> np.ndarray:
    try:
        if values is None:
            return np.asarray([], dtype=float)
        return np.asarray(list(values), dtype=float)
    except (TypeError, ValueError):
        return np.asarray([], dtype=float)


def _plot_strip(ax, cell: Optional[Dict[str, Any]], label: str) -> None:
    """Draw the existing event-strip signal, using Lead II when available."""
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_facecolor('white')
    for spine in ax.spines.values():
        spine.set_color('#8A98A8')
        spine.set_linewidth(0.6)
    if not cell or cell.get('sig') is None:
        ax.text(0.5, 0.5, 'No readable strip', ha='center', va='center',
                fontsize=7, color='#607080', transform=ax.transAxes)
        ax.set_title(label, fontsize=7, color='#17324D', pad=2)
        return

    names = [str(name) for name in (cell.get('leads') or [])]
    raw_signal = cell.get('sig')
    if isinstance(raw_signal, dict):
        lead_name = 'II' if 'II' in raw_signal else next(iter(raw_signal), None)
        signal = np.asarray(raw_signal.get(lead_name, []), dtype=float) if lead_name else np.asarray([])
    else:
        signal = np.asarray(raw_signal, dtype=float)
        if signal.ndim == 1:
            signal = signal[None, :]
        lead_index = names.index('II') if 'II' in names else 0
        signal = signal[lead_index] if lead_index < signal.shape[0] else np.asarray([])
    if signal.size == 0:
        ax.text(0.5, 0.5, 'No readable Lead II', ha='center', va='center',
                fontsize=7, color='#607080', transform=ax.transAxes)
    else:
        fs = float(cell.get('fs') or 1.0)
        x = np.arange(signal.size, dtype=float) / max(fs, 1.0)
        ax.plot(x, signal, color='#111111', linewidth=0.55)
        ax.margins(x=0.01)
    ax.set_title(f'Lead II  |  {label}', fontsize=7, color='#17324D', pad=2)


def _plot_histogram(ax, nn: Optional[Dict[str, Any]]) -> None:
    ax.set_facecolor('white')
    values = _as_array((nn or {}).get('nn', []))
    values = values[np.isfinite(values)]
    if values.size:
        # The NN list and the 1/128-second bins are supplied by the existing
        # HRV pipeline; this is only the graphical representation.
        bins = np.arange(0.0, 3000.0 + 1000.0 / 128.0, 1000.0 / 128.0)
        ax.hist(values, bins=bins, color='#111111', edgecolor='#111111')
    else:
        ax.text(0.5, 0.5, 'No NN intervals', ha='center', va='center',
                fontsize=7, color='#607080', transform=ax.transAxes)
    ax.set_xlim(0, 2000)
    ax.set_xlabel('NN interval (ms)', fontsize=6, labelpad=0)
    ax.set_ylabel('Count', fontsize=6, labelpad=1)
    ax.set_title('NN Interval Histogram', fontsize=7, color='#17324D', pad=1)
    ax.tick_params(labelsize=5)
    ax.grid(True, alpha=0.22, axis='y')


def _plot_lorenz(ax, points: Optional[Iterable[Any]]) -> None:
    ax.set_facecolor('white')
    rows = list(points or [])
    normal_x, normal_y, other_x, other_y = [], [], [], []
    for point in rows:
        try:
            x, y = float(point[1]), float(point[2])
        except (IndexError, TypeError, ValueError):
            continue
        if str(point[3]) == 'N':
            normal_x.append(x)
            normal_y.append(y)
        else:
            other_x.append(x)
            other_y.append(y)
    if normal_x:
        ax.scatter(normal_x, normal_y, s=2, color='#111111', alpha=0.7,
                   label='N beats')
    if other_x:
        ax.scatter(other_x, other_y, s=3, color='#8C8C8C', alpha=0.75,
                   label='Other beats')
    ax.plot([0, 2000], [0, 2000], color='#8A98A8', linewidth=0.5)
    ax.set_xlim(0, 2000)
    ax.set_ylim(0, 2000)
    ax.set_xlabel('NN(n) ms', fontsize=6, labelpad=1)
    ax.set_ylabel('NN(n+1) ms', fontsize=6, labelpad=1)
    ax.set_title('Lorenz Plot', fontsize=7, color='#17324D', pad=1)
    ax.tick_params(labelsize=5)
    ax.grid(True, alpha=0.22)


def build_statistics_overview(
    session_dir: str,
    hr_trend: Optional[Dict[str, Any]],
    hrv_trend: Optional[Dict[str, Any]],
    hourly_stats: Optional[Dict[int, Dict[str, Any]]],
    event_cells: Optional[Iterable[Dict[str, Any]]],
    nn: Optional[Dict[str, Any]],
    lorenz_points: Optional[Iterable[Any]],
) -> str:
    """Create the graphical overview from existing Holter analysis outputs.

    ``event_cells`` are the same min/max event-strip cells already used by the
    report's Significant ECG Events panel.  ``hr_trend``, ``hrv_trend``,
    ``nn`` and ``lorenz_points`` are likewise produced by the existing HR/HRV
    and Lorenz modules.  An empty string is returned when the chart cannot be
    created, so the existing tables can still be printed.
    """
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from matplotlib.gridspec import GridSpec

        # Presentation-only change: keep the existing sizes, colours and
        # geometry, but use a heavier font weight so the exported PDF remains
        # legible at normal zoom and when printed.
        plt.rcParams.update({
            'font.weight': 'bold',
            'axes.labelweight': 'bold',
            'axes.titleweight': 'bold',
        })

        os.makedirs(session_dir, exist_ok=True)
        path = os.path.join(session_dir, 'holter_statistics_overview.png')

        # Slightly taller than the compact reference image so the labels and
        # waveforms remain readable on different report-preview screens.
        fig = plt.figure(figsize=(11.0, 6.1), facecolor='white')
        grid = GridSpec(4, 2, figure=fig, width_ratios=[3.9, 1.55],
                        height_ratios=[1, 1, 1, 1], wspace=0.18, hspace=0.52)
        left_axes = [fig.add_subplot(grid[i, 0]) for i in range(4)]
        right_axes = [fig.add_subplot(grid[i, 1]) for i in range(4)]

        duration = max(1.0, float((hr_trend or {}).get('duration_sec', 0.0) or 0.0))
        for ax in left_axes:
            ax.set_xlim(0, duration)
            ax.grid(True, alpha=0.25, linestyle='--')
            ax.tick_params(labelsize=5)

        # Existing HR trend beat intervals; no new rate calculation here.
        hr_data = hr_trend or {}
        hr_t = _as_array(hr_data.get('rr_t', []))
        hr = _as_array(hr_data.get('hr', []))
        if hr_t.size and hr.size:
            left_axes[0].plot(hr_t[:hr.size], hr, color='#111111', linewidth=0.45)
        else:
            minute = hr_data.get('minute') or {}
            left_axes[0].plot(_as_array(minute.get('t', [])),
                              _as_array(minute.get('mean', [])),
                              color='#111111', linewidth=0.7)
        left_axes[0].axhline(60, color='#E65100', linewidth=0.55, linestyle='--')
        left_axes[0].axhline(100, color='#B71C1C', linewidth=0.55, linestyle='--')
        left_axes[0].set_ylabel('HR\n(bpm)', fontsize=7, rotation=0,
                                labelpad=17, va='center')
        left_axes[0].set_title('Heart Rate Trend', fontsize=8,
                               fontweight='bold', color='#17324D', loc='left')
        for event in hr_data.get('events', []) or []:
            try:
                a, b = float(event['start']), float(event['end'])
            except (KeyError, TypeError, ValueError):
                continue
            left_axes[0].axvspan(a, b, color='#D81B60', alpha=0.08)

        # Existing 5-minute HRV tendency values.
        trend = hrv_trend or {}
        sd_t = _as_array(trend.get('t', []))
        sdnn = _as_array(trend.get('sdnn', []))
        if sd_t.size and sdnn.size:
            left_axes[1].plot(sd_t[:sdnn.size], sdnn, color='#111111',
                              linewidth=0.7, marker='.', markersize=2)
        left_axes[1].set_ylabel('SDNN\n(ms)', fontsize=7, rotation=0,
                                labelpad=17, va='center')
        left_axes[1].set_title('HRV / SDNN', fontsize=8,
                               fontweight='bold', color='#17324D', loc='left')

        # Existing hourly VE/SVE counts used by the report table.
        stats = hourly_stats or {}
        hours = sorted(stats)
        x = np.asarray([(h + 0.5) * 3600.0 for h in hours], dtype=float)
        ve = np.asarray([float(stats[h].get('ve', 0) or 0) for h in hours])
        sve = np.asarray([float(stats[h].get('sve', 0) or 0) for h in hours])
        if x.size:
            left_axes[2].plot(x, ve, color='#2E7D32', linewidth=0.8,
                              marker='.', markersize=3, label='VE')
            left_axes[3].plot(x, sve, color='#C2185B', linewidth=0.8,
                              marker='.', markersize=3, label='SVE')
        left_axes[2].set_ylabel('VE\n(beats)', fontsize=7, rotation=0,
                                labelpad=17, va='center')
        left_axes[3].set_ylabel('SVE\n(beats)', fontsize=7, rotation=0,
                                labelpad=17, va='center')
        left_axes[2].set_title('Ventricular Ectopic Beats', fontsize=8,
                               fontweight='bold', color='#17324D', loc='left')
        left_axes[3].set_title('Supraventricular / Atrial Beats', fontsize=8,
                               fontweight='bold', color='#17324D', loc='left')
        if x.size:
            left_axes[2].legend(fontsize=5, loc='upper right', frameon=False)
            left_axes[3].legend(fontsize=5, loc='upper right', frameon=False)
        left_axes[3].set_xlabel('Recording time (s)', fontsize=6)

        cells = list(event_cells or [])
        min_cell = cells[4] if len(cells) > 4 else None
        max_cell = cells[5] if len(cells) > 5 else None
        _plot_strip(right_axes[0], min_cell, 'Minimum HR')
        _plot_strip(right_axes[1], max_cell, 'Maximum HR')
        _plot_histogram(right_axes[2], nn)
        _plot_lorenz(right_axes[3], lorenz_points)

        # The overview is embedded in the PDF as an image.  At 150 dpi its
        # small labels are resampled by the PDF preview and look blurred even
        # though the font weight is correct.  Export at print-quality density
        # so the text remains crisp at normal zoom and on paper.
        fig.savefig(path, dpi=300, bbox_inches='tight')
        plt.close(fig)
        return path
    except Exception as exc:
        print(f'[HolterStatisticsOverview] chart error: {exc}')
        try:
            plt.close(fig)
        except Exception:
            pass
        return ''

