"""Ramp Score (RS) and Ramp Skill computation.

Ported from ``Time_LLM_base/tools/ramp_score.py`` so that the clean
``solar_kd`` package can evaluate trajectory-similarity on its predictions.

Two flavours are supported:

* ``get_ramp_score``      – aligns with the original definition used in
  ``kd_solar/train.py``: Swinging-Door compression of both signals followed
  by trapezoidal integration of the absolute difference.
* ``calc_ramp_skill``     – the formulation used in the LLaMA training script
  (``run_llama_1B_main_DVTI.py``): sparse integration over the shared time
  range with an additional ``RampScore_skill`` reported relative to a
  persistence baseline.
"""

from __future__ import annotations

from typing import Iterable, List, Sequence, Tuple

import numpy as np

from .swinging_door import SwingingDoor


def _sparse_trapz(values: Sequence[float], times: Sequence[int], t_start: float, t_end: float) -> float:
    """Trapezoidal integral of ``values`` over ``times`` restricted to ``[t_start, t_end]``."""
    idx = [i for i, xi in enumerate(times) if t_start <= xi <= t_end]
    if len(idx) < 2:
        return 0.0
    xv = np.asarray([times[i] for i in idx], dtype=np.float64)
    yv = np.asarray([values[i] for i in idx], dtype=np.float64)
    return float(np.trapz(yv, x=xv))


def calc_ramp_score(
    reference_x: Iterable[float],
    reference_y: Iterable[float],
    competing_x: Iterable[float],
    competing_y: Iterable[float],
    avg_mins: int,
) -> float:
    """Compute the integral-based ramp score:

    ``rs = (1 / T) * Σ |∫ competing - ∫ reference|`` over ``avg_mins`` windows.
    """
    ref_x = list(reference_x)
    ref_y = list(reference_y)
    cmp_x = list(competing_x)
    cmp_y = list(competing_y)
    if not ref_x or not cmp_x:
        return 0.0
    t_min = int(min(ref_x[0], cmp_x[0]))
    t_max = int(max(ref_x[-1], cmp_x[-1]))
    if t_max <= t_min:
        return 0.0

    result: List[float] = []
    for i in range(t_min, t_max, avg_mins):
        end = i + avg_mins
        cmp_mask = (np.asarray(cmp_x) >= i) & (np.asarray(cmp_x) < end)
        ref_mask = (np.asarray(ref_x) >= i) & (np.asarray(ref_x) < end)
        if cmp_mask.sum() < 2 or ref_mask.sum() < 2:
            continue
        diff = abs(
            float(np.trapz(np.asarray(cmp_y)[cmp_mask], x=np.asarray(cmp_x)[cmp_mask]))
            - float(np.trapz(np.asarray(ref_y)[ref_mask], x=np.asarray(ref_x)[ref_mask]))
        )
        result.append(diff)

    return (1.0 / (t_max - t_min)) * float(sum(result))


def get_ramp_score(
    ref_ls: Iterable[float],
    pred_ls: Iterable[float],
    avg_mins: int = 2,
    sens: float = 5.0,
) -> float:
    """Return the raw ramp score after Swinging-Door compression of both signals."""
    kwh_sens = sens / 100.0
    ref_list = list(ref_ls)
    pred_list = list(pred_ls)
    if len(ref_list) < 3 or len(pred_list) < 3:
        return 0.0

    swinging_door = SwingingDoor()
    ref_c, ref_t = swinging_door.compress(ref_list, kwh_sens, avg_mins)
    pred_c, pred_t = swinging_door.compress(pred_list, kwh_sens, avg_mins)
    return calc_ramp_score(ref_t, ref_c, pred_t, pred_c, avg_mins)


def calc_ramp_skill(
    reference_y: np.ndarray,
    model_y: np.ndarray,
    avg_mins: int = 60,
    sens: float = 0.05,
    time_grid: Sequence[float] | None = None,
) -> Tuple[float, float]:
    """Compute ``(RS_model, RampScore_skill)`` using sparse integration.

    ``RampScore_skill = (1 - RS_model / RS_persist) * 100``  (higher is better).

    For short trajectories (e.g. 3 horizon points) the Swinging-Door
    compression degenerates to its endpoints, so we additionally fall back
    to a piecewise-linear integration on the supplied ``time_grid`` (in
    minutes) so that the metric is still meaningful.
    """
    reference_y = np.asarray(reference_y, dtype=np.float64)
    model_y = np.asarray(model_y, dtype=np.float64)
    n = min(len(reference_y), len(model_y))
    if n < 2:
        return 0.0, 0.0

    if time_grid is None:
        time_grid = np.arange(1, n + 1, dtype=np.float64) * float(avg_mins)
    time_grid = np.asarray(time_grid, dtype=np.float64)[:n]

    # Use the dense piecewise-linear integral over the supplied grid.
    # For very short trajectories (n ≤ 4) Swinging-Door degenerates to
    # endpoints, so we skip it entirely and just rely on np.trapz.
    use_sparse = n >= 8
    if use_sparse:
        sd = SwingingDoor()
        ref_c, ref_t = sd.compress_raw(reference_y.tolist(), sens)
        model_c, model_t = sd.compress_raw(model_y.tolist(), sens)
        persist_y = np.full(n, float(reference_y[0]), dtype=np.float64)
        persist_c, persist_t = sd.compress_raw(persist_y.tolist(), sens)
        t0 = max(ref_t[0], model_t[0])
        t1 = min(ref_t[-1], model_t[-1])
        if t1 > t0:
            int_ref = _sparse_trapz(ref_c, ref_t, t0, t1)
            int_model = _sparse_trapz(model_c, model_t, t0, t1)
            int_persist = _sparse_trapz(persist_c, persist_t, t0, t1)
            horizon = float(t1 - t0) + 1e-8
        else:
            use_sparse = False

    if not use_sparse:
        int_ref = float(np.trapz(reference_y[:n], x=time_grid))
        int_model = float(np.trapz(model_y[:n], x=time_grid))
        persist_y = np.full(n, float(reference_y[0]), dtype=np.float64)
        int_persist = float(np.trapz(persist_y, x=time_grid))
        horizon = float(time_grid[-1] - time_grid[0]) + 1e-8

    rs_model = abs(int_model - int_ref) / horizon
    rs_persist = abs(int_persist - int_ref) / horizon
    # Clamp the skill metric: if persistence is essentially the reference
    # (RS_persist ≈ 0) the skill is ill-defined; cap it to ±200 % so that
    # tiny denominators do not blow up the dashboard.
    if rs_persist < 1e-3:
        ramp_skill = 0.0 if rs_model < 1e-3 else -200.0
    else:
        ramp_skill = max(-200.0, min(200.0, (1.0 - rs_model / rs_persist) * 100.0))
    return float(rs_model), float(ramp_skill)
