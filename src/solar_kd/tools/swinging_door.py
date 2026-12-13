"""Swinging Door algorithm for time-series compression (ramp analysis)."""

from __future__ import annotations

import math
from typing import Dict, List, Tuple


class SwingingDoor:
    """Piecewise-linear compressor used to convert raw GHI trajectories into
    sparse (time, value) break-points for ramp-event analysis.

    The implementation mirrors ``Time_LLM_base/tools/swinging_door.py`` and is
    used by the ramp-score (RS) metric.
    """

    def init_snap(
        self,
        archived_pnt: Dict[str, float],
        value: float,
        trade_date: int,
        time: int,
        positive_dev: float,
        negative_dev: float,
    ) -> Dict[str, float]:
        """Build a candidate snapshot from the last archived point."""
        prev_val = float(archived_pnt["value"])
        prev_time = int(archived_pnt["time_value"])
        time = int(time)
        value = float(value)
        smax = (value + positive_dev * value - prev_val) / (time - prev_time)
        smin = (value - negative_dev * value - prev_val) / (time - prev_time)
        slope = (value - prev_val) / (time - prev_time)
        return {
            "value": value,
            "trade_date": trade_date,
            "time": time,
            "Smax": smax,
            "Smin": smin,
            "Slope": slope,
        }

    def snap_archive(self, snapshot: Dict[str, float], is_snap: bool) -> Dict[str, float]:
        return {
            "value": snapshot["value"],
            "trade_date": snapshot["trade_date"],
            "time_value": snapshot["time"],
            "is_snap": is_snap,
        }

    def compress_raw(
        self, time_series: List[float], kwh_sens: float
    ) -> Tuple[List[float], List[int]]:
        """Return sparse (value, time) break-points without expanding to per-minute resolution."""
        archive: List[Dict[str, float]] = []
        res: List[float] = []
        times: List[int] = []

        positive_dev: float = kwh_sens / 100.0
        negative_dev: float = positive_dev

        counter = 0
        archive_count = 0
        for idx, val in enumerate(time_series):
            value: float = val
            trade_date: int = idx

            if counter == 0:
                pass
            elif counter == 1:
                archive.append(
                    {
                        "value": value,
                        "trade_date": trade_date,
                        "time_value": counter,
                        "is_snap": False,
                    }
                )
                archive_count += 1
            elif counter == 2:
                snapshot: Dict[str, float] = self.init_snap(
                    archive[archive_count - 1],
                    value,
                    trade_date,
                    counter,
                    positive_dev,
                    negative_dev,
                )
                tmp_arch: Dict[str, float] = self.snap_archive(snapshot, False)
                archive.append(tmp_arch)
                res.append(tmp_arch["value"])
                times.append(tmp_arch["trade_date"])
            else:
                incoming: Dict[str, float] = self.init_snap(
                    archive[archive_count - 1],
                    value,
                    trade_date,
                    counter,
                    positive_dev,
                    negative_dev,
                )
                if snapshot["Smin"] <= incoming["Slope"] <= snapshot["Smax"]:
                    incoming["Smax"] = min(snapshot["Smax"], incoming["Smax"])
                    incoming["Smin"] = max(snapshot["Smin"], incoming["Smin"])
                    snapshot = incoming
                else:
                    tmp_arch = self.snap_archive(snapshot, False)
                    archive.append(tmp_arch)
                    res.append(tmp_arch["value"])
                    times.append(tmp_arch["trade_date"])
                    archive_count += 1
                    snapshot = self.init_snap(
                        archive[archive_count - 1],
                        value,
                        trade_date,
                        counter,
                        positive_dev,
                        negative_dev,
                    )
            counter += 1

        tmp_arch = self.snap_archive(snapshot, True)
        archive.append(tmp_arch)
        res.append(tmp_arch["value"])
        times.append(tmp_arch["trade_date"])

        return res, times

    def compress(
        self,
        time_series: List[float],
        kwh_sens: float,
        average_minutes: int,
    ) -> Tuple[List[float], List[int]]:
        """Return the Swinging Door compression of a time-series."""
        res, times = self.compress_raw(time_series, kwh_sens)
        return self.average_per_hour(res, times, average_minutes)

    def average_per_hour(
        self, series: List[float], times: List[int], minutes: int
    ) -> Tuple[List[float], List[int]]:
        """Expand sparse (value, time) pairs into per-minute averages."""
        res_times: List[int] = []
        res_series: List[float] = []

        end: int = times[-1] if times else 0
        end = math.ceil(end / minutes) * minutes

        for i in range(0, end, minutes):
            min_time: int = i
            max_time: int = i + minutes
            tmp_observations: List[float] = []

            for idx, val in enumerate(times):
                if min_time <= val <= max_time:
                    tmp_observations.append(series[idx])

            res_times.extend([x for x in range(i, i + minutes)])

            if not tmp_observations:
                tmp_observations = [res_series[-1]] if res_series else [0.0]

            avg: float = sum(tmp_observations) / len(tmp_observations)
            res_series.extend([avg for _ in range(0, minutes)])

        return res_series, res_times
