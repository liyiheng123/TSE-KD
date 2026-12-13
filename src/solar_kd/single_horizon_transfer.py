"""Explicit horizon handling for isolated single-head transfer experiments."""
import csv
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import torch

from .data import SolarH5Dataset
from .temporal_replacements import H60TransformerTeacher, H60LMPStudent


def validate_horizon(record):
    horizons, indices = record['horizons_min'], record['target_indices']
    if len(horizons)!=1 or len(indices)!=1 or horizons[0] not in (10,20,30,40,50,60):
        raise ValueError('one explicit supported horizon is required')
    if indices[0] != horizons[0]//10-1:
        raise ValueError('horizon and HDF5 target index disagree')
    return int(horizons[0]),int(indices[0])


class SingleHorizonDataset(SolarH5Dataset):
    def __init__(self,cfg,split):
        self.horizon,self.target_index = validate_horizon(cfg)
        source = cfg['local_mirror'] if Path(cfg['local_mirror']).is_file() else cfg['dataset']
        super().__init__(source,split,raw_images=True,history_order='newest_first')
        self.indices = cfg['splits'][split]['indices']

    def __len__(self):
        return len(self.indices)

    def __getitem__(self,index):
        raw = self.indices[index]
        images,history,target = super().__getitem__(raw)
        return images,history,target[[self.target_index]],raw


def build_model(cfg,role,pretrained):
    validate_horizon(cfg)
    settings = dict(cfg[role+'_model'])
    settings.pop('model_type',None)
    settings['pretrained_backbone'] = pretrained
    # These existing class names contain H60, but the architecture is a scalar
    # residual regressor with no horizon-specific operation. Data/checkpoint
    # metadata explicitly select the horizon here; no H60 checkpoint is loaded.
    cls = H60TransformerTeacher if role=='teacher' else H60LMPStudent
    model = cls(**settings)
    assert model.predictor[-1].out_features==1
    return model


def training_scales(target,current,delta=25.):
    y,p = np.asarray(target,dtype=float),np.asarray(current,dtype=float)
    valid = np.isfinite(y)&np.isfinite(p)
    e = np.abs(y[valid]-p[valid])
    if not len(e):
        raise ValueError('no valid training labels')
    return dict(point_scale=max(float(np.mean(np.where(e<=delta,.5*e**2,delta*(e-.5*delta)))),1e-6),
                output_mse_scale=max(float(np.mean(e**2)),1e-6),samples=int(valid.sum()))


def metrics(prediction,target,persistence):
    p,y,base = [np.asarray(v,dtype=float).reshape(-1) for v in (prediction,target,persistence)]
    valid = np.isfinite(y)
    assert np.isfinite(p).all()
    p,y,base = p[valid],y[valid],base[valid]
    error = p-y
    rmse = float(np.sqrt(np.mean(error**2)))
    return dict(samples=len(y),RMSE_Wm2=rmse,MAE_Wm2=float(np.abs(error).mean()),
        Bias_Wm2=float(error.mean()),nRMSE_percent=float(100*rmse/np.abs(y).mean()),
        R2=float(1-np.sum(error**2)/np.sum((y-y.mean())**2)),
        persistence_RMSE_Wm2=float(np.sqrt(np.mean((base-y)**2))))


def export_predictions(folder,cfg,run_id,prediction,target,indices,persistence):
    horizon,_ = validate_horizon(cfg)
    stamps = cfg['splits']['test']['timestamps']
    np.testing.assert_array_equal(indices,cfg['splits']['test']['indices'])
    np.savez_compressed(folder/'test_predictions.npz',prediction=prediction,target=target,
        indices=indices,persistence=persistence,timestamps=stamps,horizons_min=[horizon])
    rows = [dict(run_id=run_id,seed=cfg['seed'],h5_index=int(i),origin_timestamp=t,
        **{f'target_timestamp_{horizon}':str(datetime.fromisoformat(t)+timedelta(minutes=horizon)),
           f'pred_{horizon}_Wm2':float(p[0]),f'true_{horizon}_Wm2':float(y[0])},
        persistence_Wm2=float(b[0]),**{f'valid_{horizon}':int(np.isfinite(y[0]))})
        for i,t,p,y,b in zip(indices,stamps,prediction,target,persistence)]
    with (folder/f'test_predictions_{horizon}min.csv').open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
