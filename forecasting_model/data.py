"""Train-only scaling and shared rolling-origin windows."""
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from config import GROUPS, TARGET_COLUMNS, HORIZON, WARMUP


class LogStandardScaler:
    def __init__(self):
        self.scaler = StandardScaler()

    def fit(self, x):
        self.scaler.fit(np.log1p(x))
        return self

    def transform(self, x):
        return self.scaler.transform(np.log1p(x))

    def inverse_transform(self, x):
        return np.expm1(self.scaler.inverse_transform(x.astype(np.float64)))


def load_data(path, file_number):
    df = pd.read_csv(path).sort_values('t').reset_index(drop=True)
    required = {'t', 'split'} | {c for g in GROUPS for c in TARGET_COLUMNS[g]}
    if not required.issubset(df.columns):
        raise ValueError(f'Missing columns: {required - set(df.columns)}')
    if not np.all(np.diff(df.t.to_numpy()) == 1):
        raise ValueError('Expected consecutive 5-minute indices.')
    for g in GROUPS:
        raw = df[TARGET_COLUMNS[g]].to_numpy(dtype=np.float64)
        if not np.isfinite(raw).all() or (raw < 0).any():
            raise ValueError(f'Invalid counts: {g}')
    if file_number == 1:
        counts = {'train': 12296, 'val': 2635, 'test': 2636}
        labels = np.repeat(list(counts), list(counts.values()))
        if len(df) != 17567 or not np.array_equal(df.split.to_numpy(), labels):
            raise ValueError('Use the original file-1 chronological split.')
    elif len(df) != 17280 or df.t.iloc[0] != 17568 or df.t.iloc[-1] != 34847:
        raise ValueError('Use the independent original file-2 CSV.')
    return df


def origins(df, split=None):
    idx = np.arange(WARMUP, len(df) - HORIZON + 1, dtype=np.int64)
    if split is not None:
        labels = df.split.to_numpy()
        idx = idx[(labels[idx[:, None] + np.arange(HORIZON)] == split).all(axis=1)]
    if not len(idx):
        raise ValueError(f'No valid origins: {split}')
    return idx


def targets(raw, idx):
    return raw[idx[:, None] + np.arange(HORIZON)]


def fit_scaler(train_raw, cfg):
    scaler = LogStandardScaler() if cfg['transform'] == 'log1p' else StandardScaler()
    return scaler.fit(train_raw.astype(np.float32))


def prepare_data(df, group, cfg):
    raw = df[TARGET_COLUMNS[group]].to_numpy(dtype=np.float64)
    train_raw = raw[df.split.to_numpy() == 'train']
    scaler = fit_scaler(train_raw, cfg)
    scaled = scaler.transform(raw.astype(np.float32)).astype(np.float32)
    datasets = {}
    for split in ('train', 'val'):
        idx = origins(df, split)
        datasets[split] = dict(X=scaled[idx[:, None] + np.arange(-cfg['lookback'], 0)],
                               y=targets(scaled, idx), indices=idx)
    return datasets, scaler, raw, train_raw


def restore_predictions(pred, scaler):
    return np.maximum(scaler.inverse_transform(pred.reshape(-1, pred.shape[-1])).reshape(pred.shape), 0.0)
