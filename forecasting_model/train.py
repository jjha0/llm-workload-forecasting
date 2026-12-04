"""Train only the four final file-1 models; no hyperparameter search."""
import argparse
import random
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from config import (DATA_DIR, CHECKPOINT_DIR, OUTPUT_DIR, MODELS, GROUPS, SEED,
                    BATCH_SIZE, EPOCHS, LEARNING_RATE, PATIENCE)
from data import load_data, prepare_data, targets, restore_predictions
from models import build_model
from metrics import evaluate


def set_seed():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)


def make_loader(dataset, shuffle=False):
    generator = torch.Generator().manual_seed(SEED)
    return DataLoader(TensorDataset(torch.from_numpy(dataset['X']).float(),
                                    torch.from_numpy(dataset['y']).float()),
                      batch_size=BATCH_SIZE, shuffle=shuffle, num_workers=0, generator=generator)


def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total = 0.0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        loss = criterion(model(x), y)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        total += loss.item() * len(x)
    return total / len(loader.dataset)


@torch.no_grad()
def predict(model, loader, criterion, device):
    model.eval()
    total, outputs = 0.0, []
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        pred = model(x)
        total += criterion(pred, y).item() * len(x)
        outputs.append(pred.cpu().numpy())
    return total / len(loader.dataset), np.concatenate(outputs)


def train_one(df, name, group, device, checkpoint_dir, output_dir):
    set_seed()
    model = build_model(name).to(device)
    datasets, scaler, raw, train_raw = prepare_data(df, group, MODELS[name])
    assert (len(datasets['train']['X']), len(datasets['val']['X'])) == (11997, 2624)
    train_loader = make_loader(datasets['train'], shuffle=True)
    val_loader = make_loader(datasets['val'])
    val_true = targets(raw, datasets['val']['indices'])
    criterion = nn.L1Loss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3, min_lr=1e-6)
    best, bad_epochs, history = float('inf'), 0, []
    checkpoint = checkpoint_dir / f'{name}_{group}_best.pt'
    for epoch in range(1, EPOCHS + 1):
        start = time.perf_counter()
        train_loss = train_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, pred = predict(model, val_loader, criterion, device)
        scores = evaluate(val_true, restore_predictions(pred, scaler), train_raw)
        if not np.isfinite(scores[['WAPE', 'MASE']].to_numpy()).all() or not np.isfinite([train_loss, val_loss]).all():
            raise ValueError('Non-finite validation metrics or loss.')
        wape, mase = scores.WAPE.mean(), scores.MASE.mean()
        lr = optimizer.param_groups[0]['lr']
        improved = wape < best
        if improved:
            best, bad_epochs = wape, 0
            torch.save(model.state_dict(), checkpoint)
        else:
            bad_epochs += 1
        scheduler.step(wape)
        row = dict(epoch=epoch, train_loss=train_loss, val_loss=val_loss, val_WAPE=wape, val_MASE=mase,
                   learning_rate=lr, elapsed_sec=time.perf_counter()-start, best_model=improved)
        for _, score in scores.iterrows():
            for metric in ('WAPE', 'MASE'):
                row[f"{score['target']}_{metric}"] = score[metric]
        history.append(row)
        pd.DataFrame(history).to_csv(output_dir / f'{name}_{group}_history.csv', index=False)
        print(f'{name}/{group} | Epoch {epoch:02d}/{EPOCHS} | WAPE={wape:.4f}% | MASE={mase:.4f}' + (' | Best saved' if improved else ''), flush=True)
        if bad_epochs >= PATIENCE:
            break


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=DATA_DIR)
    parser.add_argument('--checkpoint-dir', type=Path, default=CHECKPOINT_DIR)
    parser.add_argument('--out', type=Path, default=OUTPUT_DIR / 'training')
    parser.add_argument('--model', choices=[*MODELS, 'all'], default='all')
    parser.add_argument('--group', choices=[*GROUPS, 'all'], default='all')
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    args = parser.parse_args()
    torch.set_num_threads(max(1, args.threads))
    device = torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device)
    df = load_data(args.data_dir / 'burstgpt_ts_5min.csv', 1)
    models = list(MODELS) if args.model == 'all' else [args.model]
    groups = GROUPS if args.group == 'all' else [args.group]
    for name in models:
        for group in groups:
            if (args.checkpoint_dir / f'{name}_{group}_best.pt').exists() or (args.out / f'{name}_{group}_history.csv').exists():
                raise FileExistsError('Existing run found. Choose new checkpoint/output directories.')
    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    args.out.mkdir(parents=True, exist_ok=True)
    for name in models:
        for group in groups:
            train_one(df, name, group, device, args.checkpoint_dir, args.out)


if __name__ == '__main__':
    main()
