"""External +120/+240min targets joined by exact source time, outside the HDF5.

The historical module name and the default 120min join remain compatible.
"""
import csv
import hashlib
from datetime import datetime, timedelta
from pathlib import Path

import h5py
import numpy as np
import torch

from .data import SolarH5Dataset
from .single_horizon_transfer import build_model as _scalar_model
from .single_horizon_transfer import metrics, training_scales


def validate_horizon(record):
    if record.get('horizons_min') not in ([120], [240]) or record.get('target_indices') != [None]:
        raise ValueError('H120/H240 use external timestamp targets, not an HDF5 target column')
    return record['horizons_min'][0], None


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_ghi(path):
    with Path(path).open() as stream:
        rows = list(csv.DictReader(stream))
    stamps = np.asarray([r['Time'] for r in rows], dtype='datetime64[s]')
    values = np.asarray([r['GHI'] for r in rows], dtype=np.float32)
    if len(np.unique(stamps)) != len(stamps) or not np.isfinite(values).all():
        raise ValueError('source GHI requires unique timestamps and finite values')
    return dict(zip(stamps, values))


def joined_targets(stamps, lookup, split, horizon_min=120):
    """Use the exact future timestamp; no interpolation or crossing split bounds."""
    validate_horizon(dict(horizons_min=[horizon_min], target_indices=[None]))
    st = np.asarray(stamps, dtype='datetime64[s]')
    future = st + np.timedelta64(horizon_min, 'm')
    y = np.asarray([lookup.get(t, np.nan) for t in future], dtype=np.float32)
    train_val, val_test = np.datetime64('2015-08-01'), np.datetime64('2016-01-01')
    begin = st - np.timedelta64(30, 'm')
    inside = {'train': future < train_val,
              'val': (begin >= train_val) & (future < val_test),
              'test': begin >= val_test}[split]
    return y, np.isfinite(y) & inside, inside


def build_targets(base, source_csv, destination):
    """Keep original inputs/split assignments; drop unavailable or crossing labels."""
    horizon, _ = validate_horizon(base)
    lookup, arrays, splits, audit = load_ghi(source_csv), {}, {}, {}
    with h5py.File(base['dataset'], 'r', locking=False) as handle:
        for split in ('train', 'val', 'test'):
            original = base['splits'][split]
            ix = np.asarray(original['indices'], dtype=np.int64)
            stamps = np.asarray(original['timestamps'])
            history = handle[split]['irradiance_log'][:].astype(np.float32)[ix]
            labels = handle[split]['irradiance_pred'][:].astype(np.float32)[ix]
            reference = np.concatenate((history[:, ::-1], labels), axis=1)
            available_count = np.zeros(len(ix), dtype=int)
            for j, offset in enumerate((-30, -20, -10, 0, 10, 20, 30, 40, 50, 60)):
                times = np.asarray(stamps, dtype='datetime64[s]') + np.timedelta64(offset, 'm')
                observed = np.asarray([lookup.get(t, np.nan) for t in times], dtype=np.float32)
                present = np.isfinite(observed)
                np.testing.assert_array_equal(observed[present], reference[present, j])
                available_count += present
            assert available_count.min() >= 9, 'source does not certify the old HDF5 window'
            y, keep, inside = joined_targets(stamps, lookup, split, horizon)
            selected_ix, selected_stamps = ix[keep], stamps[keep]
            assert len(selected_ix) > 0
            arrays.update({split+'_indices': selected_ix, split+'_target': y[keep, None],
                           split+'_timestamps': selected_stamps})
            splits[split] = dict(indices=selected_ix.tolist(), timestamps=selected_stamps.tolist())
            audit[split] = dict(original_samples=len(ix), retained_samples=int(keep.sum()),
                missing_target_samples=int(np.isnan(y).sum()), boundary_excluded_samples=int((~inside).sum()),
                exact_present_reference_matches=True, minimum_reference_points=int(available_count.min()),
                denominator_Wm2=float(np.abs(y[keep].astype(float)).mean()),
                first_origin=str(selected_stamps[0]), last_origin=str(selected_stamps[-1]))
            if split == 'train':
                scales = training_scales(y[keep], history[keep, 0], base['huber_delta_Wm2'])
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(destination, **arrays, horizons_min=[horizon])
    return splits, scales, audit


class SingleHorizonDataset(SolarH5Dataset):
    def __init__(self, cfg, split):
        horizon, _ = validate_horizon(cfg)
        source = cfg['local_mirror'] if Path(cfg['local_mirror']).is_file() else cfg['dataset']
        super().__init__(source, split, raw_images=True, history_order='newest_first')
        self.indices = cfg['splits'][split]['indices']
        with np.load(cfg['target_file']) as z:
            positions = {int(raw): row for row, raw in enumerate(z[split+'_indices'])}
            rows = [positions[int(raw)] for raw in self.indices]
            np.testing.assert_array_equal(z[split+'_timestamps'][rows], cfg['splits'][split]['timestamps'])
            np.testing.assert_array_equal(z['horizons_min'], [horizon])
            self.targets = z[split+'_target'][rows].copy()
        assert self.targets.shape == (len(self.indices), 1) and np.isfinite(self.targets).all()

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        raw = self.indices[index]
        images, history, _ = super().__getitem__(raw)
        return images, history, torch.from_numpy(self.targets[index].copy()), raw


def build_model(cfg, role, pretrained):
    validate_horizon(cfg)
    # Only the existing scalar architecture factory is reused; H120 labels,
    # checkpoints and predictions always have explicit external-target metadata.
    return _scalar_model(dict(cfg, horizons_min=[60], target_indices=[5]), role, pretrained)


def export_predictions(folder, cfg, run_id, prediction, target, indices, persistence):
    horizon, _ = validate_horizon(cfg)
    stamps = cfg['splits']['test']['timestamps']
    np.testing.assert_array_equal(indices, cfg['splits']['test']['indices'])
    np.savez_compressed(folder/'test_predictions.npz', prediction=prediction, target=target,
        indices=indices, persistence=persistence, timestamps=stamps, horizons_min=[horizon])
    rows = [dict(run_id=run_id, seed=cfg['seed'], h5_index=int(i), origin_timestamp=t,
        **{f'target_timestamp_{horizon}': str(datetime.fromisoformat(t)+timedelta(minutes=horizon)),
           f'pred_{horizon}_Wm2': float(p[0]), f'true_{horizon}_Wm2': float(y[0]),
           f'valid_{horizon}': 1}, persistence_Wm2=float(b[0]))
        for i,t,p,y,b in zip(indices,stamps,prediction,target,persistence)]
    with (folder/f'test_predictions_{horizon}min.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
