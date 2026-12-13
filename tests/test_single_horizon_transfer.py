import csv
import h5py
import numpy as np
import pytest
import torch
from torch.nn import functional as F

from solar_kd.single_horizon_transfer import SingleHorizonDataset,training_scales,validate_horizon,export_predictions


def test_h30_dataset_uses_third_target_not_h60_and_keeps_history_order(tmp_path):
    path = tmp_path/'data.h5'
    with h5py.File(path,'w') as f:
        g = f.create_group('train')
        images = np.zeros((3,4,2,2,3),dtype=np.uint8)
        for step in range(4): images[:,step]=step
        g['image_log'] = images
        g['irradiance_log'] = np.array([[10,9,8,7],[20,19,18,17],[30,29,28,27]],dtype=np.float32)
        g['irradiance_pred'] = np.arange(18,dtype=np.float32).reshape(3,6)
    cfg = dict(horizons_min=[30],target_indices=[2],local_mirror=str(tmp_path/'absent'),
               dataset=str(path),splits={'train':{'indices':[2,0]}})
    d = SingleHorizonDataset(cfg,'train')
    images,history,target,index = d[0]
    assert index==2 and target.item()==14. and target.item()!=17.
    assert history.tolist()==[27.,28.,29.,30.]
    assert images[:,0,0,0].tolist()==[3,2,1,0]
    d.close()


@pytest.mark.parametrize('record',[dict(horizons_min=[30],target_indices=[5]),
    dict(horizons_min=[30,60],target_indices=[2,5]),dict(horizons_min=[25],target_indices=[2])])
def test_horizon_metadata_mismatch_rejected(record):
    with pytest.raises(ValueError): validate_horizon(record)


def test_h30_training_scales_are_physical_persistence_errors():
    y,p = np.array([10.,100.,np.nan]),np.array([5.,20.,30.])
    s = training_scales(y,p)
    expected = F.huber_loss(torch.tensor(y[:2]),torch.tensor(p[:2]),delta=25.).item()
    assert s['samples']==2 and s['point_scale']==expected
    assert s['output_mse_scale']==(25+6400)/2


def test_h30_prediction_export_uses_30min_timestamps_and_names(tmp_path):
    cfg = dict(horizons_min=[30],target_indices=[2],seed=2026,
               splits={'test':dict(indices=[8],timestamps=['2016-01-01 12:00:00'])})
    export_predictions(tmp_path,cfg,'test',np.array([[10.]]),np.array([[20.]]),np.array([8]),np.array([[30.]]))
    rows = list(csv.DictReader((tmp_path/'test_predictions_30min.csv').open()))
    assert rows[0]['target_timestamp_30']=='2016-01-01 12:30:00'
    assert rows[0]['pred_30_Wm2']=='10.0' and rows[0]['true_30_Wm2']=='20.0'
    assert not (tmp_path/'test_predictions_60min.csv').exists()
    with np.load(tmp_path/'test_predictions.npz') as z:
        assert z['horizons_min'].tolist()==[30]
