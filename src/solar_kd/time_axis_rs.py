"""Explicit time-axis integral RS for independent single-horizon forecasts.

This is a new evaluation protocol, not the row-wise multi-horizon RS.
"""
import numpy as np

from .tools.swinging_door import SwingingDoor


def _compressed_curve(values, minutes, sensitivity_percent):
    """Map project SDT sample indices back to real time; retain endpoints."""
    if len(values) <= 3:
        return minutes, values
    sparse_values, indices = SwingingDoor().compress_raw(values.tolist(), sensitivity_percent)
    points = {int(i): float(v) for i, v in zip(indices, sparse_values)}
    # The inherited compressor starts from sample 2. Preserve the two original
    # leading observations and the last observation for a complete support.
    points.update({0: float(values[0]), 1: float(values[1]), len(values)-1: float(values[-1])})
    index = np.asarray(sorted(points))
    return minutes[index], np.asarray([points[i] for i in index])


def time_axis_rs(prediction, target, target_timestamps, *, window_minutes=10,
                 max_gap_minutes=10, sensitivity_percent=5.):
    """Duration-weighted absolute differences of SDT window integrals.

    RS = sum_windows abs(integral(pred_SDT - true_SDT) dt) / total_duration.
    Windows start at each segment's first actual timestamp; the final partial
    window is included. No integration across dates or gaps >max_gap_minutes.
    Two-point segments use the observed piecewise-linear curve. Isolated points
    have zero duration and are omitted from RS, but not from nRMSE or MAE.
    SDT sensitivity is 5 percent here (compress_raw divides its input by 100).
    """
    p, y = np.asarray(prediction, dtype=float).reshape(-1), np.asarray(target, dtype=float).reshape(-1)
    times = np.asarray(target_timestamps, dtype='datetime64[s]').reshape(-1)
    if len(p) != len(y) or len(y) != len(times) or not len(y):
        raise ValueError('matching nonempty predictions, labels and timestamps required')
    if not np.isfinite(p).all() or not np.isfinite(y).all() or np.isnat(times).any():
        raise ValueError('finite predictions, labels and times required')
    if window_minutes <= 0 or max_gap_minutes <= 0 or sensitivity_percent < 0:
        raise ValueError('invalid RS settings')
    differences = np.diff(times).astype('timedelta64[s]').astype(int)
    if (differences <= 0).any():
        raise ValueError('target timestamps must be strictly increasing')
    dates = times.astype('datetime64[D]')
    cuts = np.flatnonzero((differences > max_gap_minutes*60) | (dates[1:] != dates[:-1]))+1
    bounds = np.r_[0, cuts, len(times)]
    numerator = duration = 0.
    segments = samples = windows = 0
    for begin, end in zip(bounds[:-1], bounds[1:]):
        if end-begin < 2:
            continue
        x = (times[begin:end]-times[begin]).astype('timedelta64[s]').astype(float)/60
        px, py = _compressed_curve(p[begin:end], x, sensitivity_percent)
        yx, yy = _compressed_curve(y[begin:end], x, sensitivity_percent)
        for left in np.arange(0, x[-1], window_minutes):
            right = min(left+window_minutes, x[-1])
            grid = np.unique(np.r_[left, right, px[(px>left)&(px<right)], yx[(yx>left)&(yx<right)]])
            signed_error = np.interp(grid, px, py)-np.interp(grid, yx, yy)
            numerator += abs(float(np.trapz(signed_error, x=grid)))
            windows += 1
        duration += float(x[-1])
        segments += 1
        samples += int(end-begin)
    if not duration:
        raise ValueError('no within-day intervals available for time-axis RS')
    return dict(RS_time_Wm2=numerator/duration, evaluated_samples=samples,
        isolated_samples=len(times)-samples, segments=segments, windows=windows,
        evaluated_duration_minutes=duration, window_minutes=window_minutes,
        max_gap_minutes=max_gap_minutes, sensitivity_percent=sensitivity_percent)
