#!/usr/bin/env python3
"""Window length (T) sensitivity analysis for MESA.

Tests T=12, 24, 48, 96 on 4 representative datasets using a lightweight
TEAP ensemble (3 models) to show robustness to window length choice.

Uses the same architecture as the main experiment but with reduced model count.
"""
import os
import sys
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
from pathlib import Path
import time
import json

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import f1_score, accuracy_score
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight

WORK_DIR = Path(os.environ.get('MESA_WORK_DIR', str(Path(__file__).resolve().parent)))
sys.path.insert(0, str(WORK_DIR))

from models.teap_v3 import TEAPv3, EMA, StatisticalFeatureExtractor
from data.data_loader import SolarDataLoader, DataConfig, TemporalSplitter

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

RESULT_DIR = WORK_DIR / 'experiment_results_window_ablation'
RESULT_DIR.mkdir(exist_ok=True)

DATASETS = ['kernellog', 'kaggle_solar', 'pv_fault', 'pvdaq_2107']
WINDOW_LENGTHS = [12, 24, 48, 96]

TEAP_CONFIGS = [
    {'seed': 42, 'epochs': 50, 'lr': 0.0005, 'hidden': 128},
    {'seed': 123, 'epochs': 55, 'lr': 0.0005, 'hidden': 128},
    {'seed': 456, 'epochs': 50, 'lr': 0.0003, 'hidden': 128},
]


def set_seed(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)


def train_teap_single(X_train, y_train, stat_train, future_labels, n_features, seq_len, n_classes, config, batch_size=256):
    set_seed(config['seed'])
    n_classes_model = max(n_classes, 4)

    model = TEAPv3(
        input_size=n_features, hidden_size=config['hidden'], n_classes=n_classes_model,
        n_layers=4, n_heads=8, latent_size=64, seq_length=seq_len,
        dropout=0.1, drop_path=0.1, use_stat_features=True
    ).to(device)

    ema = EMA(model, decay=0.999)
    unique_classes = np.unique(y_train)
    cw = compute_class_weight('balanced', classes=unique_classes, y=y_train)
    weight_tensor = torch.zeros(n_classes_model, device=device)
    for i, c in enumerate(unique_classes):
        if c < n_classes_model:
            weight_tensor[c] = cw[i]
    for i in range(n_classes_model):
        if weight_tensor[i] == 0:
            weight_tensor[i] = 1.0

    optimizer = torch.optim.AdamW(model.parameters(), lr=config['lr'], weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config['epochs'])

    X_t = torch.FloatTensor(X_train).to(device)
    y_t = torch.LongTensor(y_train).to(device)
    s_t = torch.FloatTensor(stat_train).to(device)
    fl_t = [torch.LongTensor(f).to(device) for f in future_labels]

    dataset = TensorDataset(X_t, y_t, s_t, *fl_t)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=len(X_train) > batch_size)

    model.train()
    for epoch in range(config['epochs']):
        for batch in loader:
            x_b, y_b, s_b = batch[0], batch[1], batch[2]
            fl_b = [batch[3 + i] for i in range(len(future_labels))]

            out = model(x_b, s_b)
            recon_loss = F.mse_loss(out['recon'], x_b)
            mu, logvar = out.get('mu', None), out.get('logvar', None)
            if mu is not None and logvar is not None:
                kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / x_b.size(0)
            else:
                kl_loss = torch.tensor(0.0, device=device)
            cls_loss = F.cross_entropy(out['class_logits'], y_b, weight=weight_tensor)

            future_loss = torch.tensor(0.0, device=device)
            fl_out = out.get('future_logits', None)
            if fl_out is not None and isinstance(fl_out, list) and len(fl_out) > 0:
                for i, fl in enumerate(fl_b):
                    if i < len(fl_out):
                        future_loss += F.cross_entropy(fl_out[i], fl, weight=weight_tensor)
                future_loss /= max(len(fl_b), 1)

            loss = 0.5 * recon_loss + 0.001 * kl_loss + 1.5 * cls_loss + 0.3 * future_loss

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            ema.update()

        scheduler.step()

    ema.apply_shadow()
    return model


def get_teap_preds(model, X, stat, n_classes, batch_size=256):
    model.eval()
    n_cls_model = max(n_classes, 4)
    X_t = torch.FloatTensor(X).to(device)
    s_t = torch.FloatTensor(stat).to(device)
    dataset = TensorDataset(X_t, s_t)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    all_probs = []
    with torch.no_grad():
        for x_b, s_b in loader:
            out = model(x_b, s_b, return_latent=False)
            probs = F.softmax(out['class_logits'], dim=1).cpu().numpy()
            all_probs.append(probs[:, :n_classes])
    return np.concatenate(all_probs)


def run_window_experiment(dataset_name, window_length, n_splits=5):
    """Run TEAP ensemble with specific window length."""
    data_config = DataConfig(n_splits=n_splits, split_strategy='purged', scale_features=False)
    loader = SolarDataLoader(data_config)

    try:
        data_info, X_raw, class_labels, future_labels = loader.prepare_data(dataset_name, return_loader=False)
    except Exception as e:
        print(f"  Failed: {e}")
        return None

    n_samples_raw, seq_len_raw, n_features = X_raw.shape
    n_classes = data_info['n_classes']

    # Adjust window: sub-window or pad
    if window_length <= seq_len_raw:
        X = X_raw[:, -window_length:, :]
    else:
        pad = window_length - seq_len_raw
        X = np.pad(X_raw, ((0, 0), (pad, 0), (0, 0)), mode='edge')

    seq_len = window_length
    n_samples = X.shape[0]

    stat_features = StatisticalFeatureExtractor.extract_features(X)
    gap_ratio = min(0.01, 24.0 / n_samples)
    splits = TemporalSplitter.purged_walk_forward(n_samples, n_splits=n_splits, gap_ratio=gap_ratio)

    fold_f1s = []

    for fold_idx, (train_idx, test_idx) in enumerate(splits):
        gap_size = 24
        val_size = int(len(train_idx) * 0.2)
        if val_size + gap_size >= len(train_idx):
            gap_size = 0
            val_size = max(int(len(train_idx) * 0.2), 1)
        sub_train_idx = train_idx[:-(val_size + gap_size)]

        X_sub = X[sub_train_idx]
        X_test = X[test_idx]
        y_sub = class_labels[sub_train_idx]
        y_test = class_labels[test_idx]
        fl_sub = [f[sub_train_idx] for f in future_labels]

        scaler = StandardScaler()
        X_sub = scaler.fit_transform(X_sub.reshape(-1, n_features)).reshape(X_sub.shape)
        X_test = scaler.transform(X_test.reshape(-1, n_features)).reshape(X_test.shape)

        stat_sub = StatisticalFeatureExtractor.extract_features(X_sub)
        stat_test = StatisticalFeatureExtractor.extract_features(X_test)

        batch_size = 64 if len(X_sub) < 2000 else 256

        # Train 3 TEAP models
        all_probs_test = []
        for config in TEAP_CONFIGS:
            model = train_teap_single(X_sub, y_sub, stat_sub, fl_sub, n_features, seq_len, n_classes, config, batch_size)
            probs_test = get_teap_preds(model, X_test, stat_test, n_classes, batch_size)
            all_probs_test.append(probs_test)
            del model
            torch.cuda.empty_cache()

        avg_probs = np.mean(all_probs_test, axis=0)
        pred = np.argmax(avg_probs, axis=1)
        f1 = f1_score(y_test, pred, average='macro', zero_division=0)
        fold_f1s.append(f1)

    return {'mean_f1': np.mean(fold_f1s), 'fold_f1s': fold_f1s}


if __name__ == '__main__':
    all_results = {}

    for ds in DATASETS:
        print(f"\n{'='*60}")
        print(f"Dataset: {ds}")
        print(f"{'='*60}")

        ds_results = {}
        for T in WINDOW_LENGTHS:
            print(f"\n  T={T}:", end=" ", flush=True)
            t0 = time.time()
            try:
                res = run_window_experiment(ds, T)
                if res:
                    ds_results[T] = res
                    print(f"Mean F1={res['mean_f1']:.4f} ({time.time()-t0:.0f}s)")
                else:
                    ds_results[T] = {'mean_f1': 0.0, 'fold_f1s': []}
            except Exception as e:
                print(f"FAILED - {e}")
                import traceback; traceback.print_exc()
                ds_results[T] = {'mean_f1': 0.0, 'fold_f1s': []}

        all_results[ds] = ds_results

    # Summary
    print("\n" + "=" * 80)
    print("WINDOW LENGTH SENSITIVITY ANALYSIS SUMMARY")
    print("=" * 80)

    rows = []
    print(f"\n  {'Dataset':<20}" + "".join(f"  T={T:>3}" for T in WINDOW_LENGTHS) + "   Best T   Δ(max-min)")
    print("  " + "-" * 75)

    for ds in DATASETS:
        row = f"  {ds:<20}"
        f1s = {}
        for T in WINDOW_LENGTHS:
            if T in all_results[ds]:
                f1 = all_results[ds][T]['mean_f1']
                if f1 > 0:
                    f1s[T] = f1
                    row += f"  {f1:.4f}"
                else:
                    row += f"     N/A"
            else:
                row += f"     N/A"

        if f1s:
            best_T = max(f1s, key=f1s.get)
            delta = max(f1s.values()) - min(f1s.values())
            row += f"     {best_T:>3}   {delta:.4f}"
            rows.append({'dataset': ds, **{f'T={T}': f1s.get(T, None) for T in WINDOW_LENGTHS},
                         'best_T': best_T, 'delta': delta})
        print(row)

    pd.DataFrame(rows).to_csv(RESULT_DIR / 'window_ablation_summary.csv', index=False)

    with open(RESULT_DIR / 'window_ablation_full.json', 'w') as f:
        serializable = {}
        for ds, ds_res in all_results.items():
            serializable[ds] = {}
            for T, res in ds_res.items():
                serializable[ds][str(T)] = {
                    'mean_f1': float(res['mean_f1']),
                    'fold_f1s': [float(x) for x in res['fold_f1s']]
                }
        json.dump(serializable, f, indent=2)

    print(f"\nResults saved to: {RESULT_DIR}")
