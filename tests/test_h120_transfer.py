import csv

import h5py
import numpy as np
import pytest

from solar_kd.h120_transfer import SingleHorizonDataset, export_predictions, joined_targets, validate_horizon


def test_exact_timestamp_join_drops_missing_instead_of_using_next_row():
    lookup = {np.datetime64('2014-06-01T14:00:00'): np.float32(100),
              np.datetime64('2014-06-01T14:10:00'): np.float32(300)}
    y, keep, inside = joined_targets(['2014-06-01 12:00:00', '2014-06-01 12:05:00',
                                     '2014-06-01 12:10:00'], lookup, 'train')
    assert y[0] == 100 and np.isnan(y[1]) and y[2] == 300
    assert keep.tolist() == [True, False, True] and inside.all()


def test_full_h120_support_cannot_cross_original_split_boundary():
    lookup = {np.datetime64('2015-07-31T23:55:00'): np.float32(10),
              np.datetime64('2015-08-01T00:00:00'): np.float32(20)}
    _, keep, inside = joined_targets(['2015-07-31 21:55:00', '2015-07-31 22:00:00'], lookup, 'train')
    assert keep.tolist() == inside.tolist() == [True, False]
    _, _, inside = joined_targets(['2015-08-01 00:25:00', '2015-08-01 00:30:00'], {}, 'val')
    assert inside.tolist() == [False, True]


@pytest.mark.parametrize('metadata', [dict(horizons_min=[120], target_indices=[11]),
    dict(horizons_min=[120], target_indices=[5]), dict(horizons_min=[60], target_indices=[None])])
def test_h120_cannot_claim_an_existing_hdf5_column(metadata):
    with pytest.raises(ValueError):
        validate_horizon(metadata)


@pytest.mark.parametrize('horizon', (120, 240))
def test_external_target_is_returned_with_original_history_and_sample_id(tmp_path, horizon):
    path, targets = tmp_path/'data.h5', tmp_path/'targets.npz'
    with h5py.File(path, 'w') as f:
        g = f.create_group('train')
        g['image_log'] = np.zeros((3,4,2,2,3), dtype=np.uint8)
        g['irradiance_log'] = np.array([[10,9,8,7], [20,19,18,17], [30,29,28,27]], dtype=np.float32)
        g['irradiance_pred'] = np.arange(18, dtype=np.float32).reshape(3,6)
    stamps = ['2014-01-03 12:00:00', '2014-01-03 12:10:00']
    np.savez(targets, train_indices=[2,0], train_timestamps=stamps,
             train_target=np.array([[999],[888]], dtype=np.float32), horizons_min=[horizon])
    cfg = dict(horizons_min=[horizon], target_indices=[None], dataset=str(path),
        local_mirror=str(tmp_path/'missing'), target_file=str(targets),
        splits={'train': dict(indices=[2,0], timestamps=stamps)})
    dataset = SingleHorizonDataset(cfg, 'train')
    _, history, y, raw = dataset[0]
    assert raw == 2 and y.tolist() == [999] and history.tolist() == [27,28,29,30]
    dataset.close()
    cfg['splits']['train'] = dict(indices=[0], timestamps=[stamps[1]])
    subset = SingleHorizonDataset(cfg, 'train')
    _, history, y, raw = subset[0]
    assert raw == 0 and y.tolist() == [888] and history.tolist() == [7,8,9,10]
    subset.close()


@pytest.mark.parametrize('horizon,hour', [(120, '01'), (240, '03')])
def test_external_export_has_correct_timestamp_and_filename(tmp_path, horizon, hour):
    cfg = dict(horizons_min=[horizon], target_indices=[None], seed=2026,
        splits={'test': dict(indices=[8], timestamps=['2016-01-01 23:00:00'])})
    export_predictions(tmp_path, cfg, 'test', np.array([[10.]]), np.array([[20.]]), np.array([8]), np.array([[30.]]))
    rows = list(csv.DictReader((tmp_path/f'test_predictions_{horizon}min.csv').open()))
    assert rows[0][f'target_timestamp_{horizon}'] == f'2016-01-02 {hour}:00:00'
    assert rows[0][f'pred_{horizon}_Wm2'] == '10.0' and rows[0][f'true_{horizon}_Wm2'] == '20.0'
    with np.load(tmp_path/'test_predictions.npz') as z:
        assert z['horizons_min'].tolist() == [horizon]


def test_h240_exact_join_never_uses_h120_label_and_purges_full_window():
    lookup = {np.datetime64('2015-07-31T21:55:00'): np.float32(120),
              np.datetime64('2015-07-31T23:55:00'): np.float32(240),
              np.datetime64('2015-08-01T00:00:00'): np.float32(999)}
    y, keep, inside = joined_targets(['2015-07-31 19:55:00', '2015-07-31 20:00:00',
                                     '2015-07-31 19:50:00'], lookup, 'train', horizon_min=240)
    assert y[:2].tolist() == [240, 999] and np.isnan(y[2])
    assert keep.tolist() == [True, False, False] and inside.tolist() == [True, False, True]
    with pytest.raises(ValueError):
        validate_horizon(dict(horizons_min=[240], target_indices=[23]))
