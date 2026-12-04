"""Evaluate final trained models and baselines; no fitting on validation/test."""
import argparse
import shutil
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from config import DATA_DIR, CHECKPOINT_DIR, OUTPUT_DIR, TARGET_COLUMNS, TARGETS, GROUPS, MODELS, HORIZON, SEASONAL_PERIOD
from data import load_data, origins, targets as target_values, fit_scaler, restore_predictions
from models import build_model
from metrics import evaluate


def load_models(refs, checkpoint_dir, device):
    bundles = {}
    for name, cfg in MODELS.items():
        for group in GROUPS:
            model = build_model(name).to(device)
            path = checkpoint_dir / f'{name}_{group}_best.pt'
            model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
            model.eval()
            bundles[(name, group)] = (model, fit_scaler(refs[group], cfg), cfg, device)
    return bundles


@torch.inference_mode()
def neural_predict(bundle, raw, idx):
    model, scaler, cfg, device = bundle
    scaled = scaler.transform(raw.astype(np.float32)).astype(np.float32)
    offsets = np.arange(-cfg['lookback'], 0)
    outputs = []
    for start in range(0, len(idx), 128):
        part = idx[start:start+128]
        x = torch.from_numpy(scaled[part[:, None] + offsets]).to(device)
        p = model(x).cpu().numpy()
        outputs.append(p)
    pred = restore_predictions(np.concatenate(outputs), scaler)
    if pred.shape != (len(idx), HORIZON, 3) or not np.isfinite(pred).all():
        raise ValueError('Invalid model predictions.')
    return pred


def baseline_predict(name, raw, idx):
    if name == 'Naive':
        return np.repeat(raw[idx-1, None, :], HORIZON, axis=1)
    return raw[idx[:, None] + np.arange(HORIZON) - SEASONAL_PERIOD]


def prediction_frame(df, idx, actual, pred, dataset, group, model):
    t = df.t.to_numpy()
    result = pd.DataFrame(dict(dataset=dataset, group=group, model=model,
        split={'file1_test':'test','file1_val':'val'}.get(dataset,'external'),
        origin_t=np.repeat(t[idx-1], HORIZON),
        forecast_start_t=np.repeat(t[idx], HORIZON),
        target_t=t[idx[:, None]+np.arange(HORIZON)].ravel(),
        step=np.tile(np.arange(1,HORIZON+1), len(idx)),
        minutes=np.tile(np.arange(1,HORIZON+1)*5, len(idx))))
    for j, target in enumerate(TARGETS):
        result[f'actual_{target}'] = actual[:,:,j].ravel()
        result[f'pred_{target}'] = pred[:,:,j].ravel()
    return result


def evaluate_period(df, idx, dataset, bundles, refs, out):
    metrics, horizons, predictions, peaks = [], [], [], []
    for group in GROUPS:
        raw = df[TARGET_COLUMNS[group]].to_numpy(dtype=np.float64)
        actual = target_values(raw, idx)
        for model in ('Naive', 'Seasonal Naive', 'LSTM', 'N-BEATS'):
            if model in ('Naive','Seasonal Naive'):
                pred = baseline_predict(model, raw, idx)
            else:
                key = 'lstm' if model == 'LSTM' else 'nbeats'
                pred = neural_predict(bundles[(key,group)], raw, idx)
            meta = dict(dataset=dataset, group=group, model=model, n_origins=len(idx))
            scores = evaluate(actual, pred, refs[group]).assign(**meta)
            metrics.append(scores)
            for h in range(HORIZON):
                horizons.append(evaluate(actual[:,h:h+1], pred[:,h:h+1], refs[group])
                    .assign(**meta, step=h+1, minutes=(h+1)*5))
            predictions.append(prediction_frame(df,idx,actual,pred,dataset,group,model))
            # Peak threshold is defined in advance from file-1 train requests.
            threshold = float(np.quantile(refs[group][:,0], .95))
            mask = (actual[:,:,0] >= threshold) & (actual[:,:,0] > 0)
            a,p = actual[:,:,0][mask],pred[:,:,0][mask]
            peaks.append(dict(**meta, train_p95_requests=threshold, peak_forecast_pairs=len(a),
                peak_WAPE=100*np.abs(a-p).sum()/a.sum() if a.size else np.nan,
                peak_underprediction_rate_pct=100*np.mean(p<a) if a.size else np.nan))
            print(f'{dataset} | {group} | {model} | WAPE={scores.WAPE.mean():.4f}', flush=True)
    m = pd.concat(metrics,ignore_index=True)
    h = pd.concat(horizons,ignore_index=True)
    p = pd.concat(predictions,ignore_index=True)
    # Do not rank partially undefined metrics as if they were three-target averages.
    summary = m.groupby(['dataset','group','model'],sort=False).agg(
        mean_WAPE=('WAPE',lambda x: x.mean() if x.notna().all() else np.nan),
        mean_MASE=('MASE',lambda x: x.mean() if x.notna().all() else np.nan),
        WAPE_defined_targets=('WAPE','count'), MASE_defined_targets=('MASE','count'),
        n_origins=('n_origins','first')).reset_index()
    out.mkdir(parents=True, exist_ok=True)
    for suffix, table in [('metrics',m),('summary',summary),('horizon',h),('predictions',p),('peaks',pd.DataFrame(peaks))]:
        table.to_csv(out/f'{suffix}.csv',index=False)
    return h, p


def stepwise_metrics(h):
    keys = ['dataset', 'group', 'target', 'step']
    naive = (h.loc[h.model.eq('Naive'), keys + ['WAPE']]
             .rename(columns={'WAPE': 'naive_WAPE'}))
    result = h.merge(naive, on=keys, how='left', validate='many_to_one')
    denom = result['naive_WAPE'].where(result['naive_WAPE'] > 0)
    result['WAPE_improvement_vs_naive_pct'] = (
        100 * (result['naive_WAPE'] - result['WAPE']) / denom)
    req = result[result.target.eq('requests')].copy()
    minimum = req.groupby(['dataset', 'group', 'step'])['WAPE'].transform('min')
    best = req[req.WAPE.eq(minimum)].copy()
    return result, best


def underprediction(p, thresholds):
    rows = []
    for (dataset, group, model), sub in p.groupby(['dataset', 'group', 'model'], sort=False):
        slices = [('all_steps', None, sub)] + [
            ('step', int(step), part) for step, part in sub.groupby('step')]
        for scope, step, part in slices:
            a = part.actual_requests.to_numpy()
            pred = part.pred_requests.to_numpy()
            if not np.isfinite(a).all() or not np.isfinite(pred).all():
                raise ValueError('Non-finite request values.')
            positive = a > 0
            threshold = thresholds[group]
            peak = positive & (a >= threshold)
            under = pred < a
            def rate(mask):
                return 100 * under[mask].mean() if mask.any() else np.nan
            rows.append(dict(dataset=dataset, group=group, model=model,
                scope=scope, step=step, minutes=step * 5 if step is not None else None,
                n_forecast_pairs=len(a), n_underpredicted=int(under.sum()),
                overall_underprediction_rate_pct=100 * under.mean(),
                n_positive_pairs=int(positive.sum()),
                positive_underprediction_rate_pct=rate(positive),
                train_p95_requests=threshold, n_peak_pairs=int(peak.sum()),
                peak_underprediction_rate_pct=rate(peak)))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=DATA_DIR)
    parser.add_argument('--checkpoint-dir', type=Path, default=CHECKPOINT_DIR)
    parser.add_argument('--out', type=Path, default=OUTPUT_DIR / 'evaluation')
    parser.add_argument('--scope', choices=['all', 'file1', 'file2', 'validation'], default='all')
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    args = parser.parse_args()
    torch.set_num_threads(max(1, args.threads))
    device = torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device)
    df = load_data(args.data_dir / 'burstgpt_ts_5min.csv', 1)
    refs = {g: df.loc[df.split.eq('train'), TARGET_COLUMNS[g]].to_numpy(dtype=np.float64) for g in GROUPS}
    bundles = load_models(refs, args.checkpoint_dir, device)
    periods = []
    if args.scope in ('all', 'file1', 'validation'):
        periods.append((df, origins(df, 'val'), 'file1_val', 'main/file1_validation'))
    if args.scope in ('all', 'file1'):
        periods.append((df, origins(df, 'test'), 'file1_test', 'main/file1_test'))
    if args.scope in ('all', 'file2'):
        external = load_data(args.data_dir / 'burstgpt2_ts_5min.csv', 2)
        periods.extend([(external, origins(external), 'file2_all', 'main/file2_generalization/all'),
                        (external, origins(external, 'test'), 'file2_test', 'main/file2_generalization/test')])
    expected = {'file1_val': 2624, 'file1_test': 2625, 'file2_all': 16981, 'file2_test': 2581}
    for _, idx, name, _ in periods:
        if len(idx) != expected[name]:
            raise ValueError(f'Unexpected origin count: {name}, {len(idx)}')
    if args.out.exists() and any(args.out.iterdir()):
        raise FileExistsError('Output directory is not empty. Choose a new --out path.')
    additional = args.out / 'additional_results'
    additional.mkdir(parents=True, exist_ok=True)
    comparisons, best_models, risks = [], [], []
    thresholds = {g: float(np.quantile(refs[g][:, 0], .95)) for g in GROUPS}
    for frame, idx, name, path in periods:
        h, p = evaluate_period(frame, idx, name, bundles, refs, args.out / path)
        if name == 'file1_val':
            shutil.copyfile(args.out / path / 'predictions.csv', additional / 'file1_validation_predictions.csv')
        else:
            c, b = stepwise_metrics(h)
            comparisons.append(c)
            best_models.append(b)
            risks.append(underprediction(p, thresholds))
        del h, p
    for name, tables in [('stepwise_comparison', comparisons), ('stepwise_best_models', best_models), ('underprediction_summary', risks)]:
        if tables:
            pd.concat(tables, ignore_index=True).to_csv(additional / f'{name}.csv', index=False)
    print('Saved evaluation to', args.out)


if __name__ == '__main__':
    main()
