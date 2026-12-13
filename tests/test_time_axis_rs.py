import numpy as np
import pytest

from solar_kd.time_axis_rs import time_axis_rs


def test_constant_offset_is_exact_even_on_irregular_time_grid():
    stamps = ['2016-01-01 12:00:00', '2016-01-01 12:05:00', '2016-01-01 12:15:00',
              '2016-01-01 12:20:00', '2016-01-01 12:30:00']
    y = np.array([100., 100., 100., 100., 100.])
    result = time_axis_rs(y+13, y, stamps)
    assert result['RS_time_Wm2'] == pytest.approx(13)
    assert result['evaluated_duration_minutes'] == 30
    assert time_axis_rs(y, y, stamps)['RS_time_Wm2'] == 0


def test_linear_error_integrates_partial_window_in_physical_minutes():
    stamps = ['2016-01-01 12:00:00', '2016-01-01 12:05:00', '2016-01-01 12:15:00']
    # e(t)=t over 15min -> mean integrated error 7.5, not sample mean 20/3.
    result = time_axis_rs([0, 5, 15], [0, 0, 0], stamps)
    assert result['RS_time_Wm2'] == pytest.approx(7.5)
    assert result['windows'] == 2


def test_gaps_and_midnight_are_not_bridged_and_isolated_point_excluded():
    stamps = ['2016-01-01 12:00:00', '2016-01-01 12:10:00',
              '2016-01-01 23:55:00', '2016-01-02 00:00:00', '2016-01-02 00:05:00',
              '2016-01-02 01:00:00']
    result = time_axis_rs([2, 2, 9999, 4, 4, 9999], np.zeros(6), stamps)
    assert result['RS_time_Wm2'] == pytest.approx((2*10+4*5)/15)
    assert result['segments'] == 2 and result['isolated_samples'] == 2


def test_timestamp_order_cannot_be_silently_ignored():
    with pytest.raises(ValueError):
        time_axis_rs([1, 2], [1, 2], ['2016-01-01 12:05:00', '2016-01-01 12:00:00'])
