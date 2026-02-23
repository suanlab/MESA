#!/usr/bin/env python3
"""Classical ML baselines (Random Forest, XGBoost) trained directly on raw features.

Purpose: Show that MESA's hierarchical 3-layer architecture provides value
beyond what classical ML can achieve on the same input data.

Two approaches:
1. RF/XGB on raw flattened features (T×D → T*D dimensional)
2. RF/XGB on statistical features only (mean, std, min, max, etc.)

Uses the same 5-fold purged walk-forward CV as MESA for fair comparison.
"""
import os
import sys
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import f1_score, accuracy_score
from sklearn.preprocessing import StandardScaler
import time

WORK_DIR = Path(os.environ.get('MESA_WORK_DIR', str(Path(__file__).resolve().parent)))
sys.path.insert(0, str(WORK_DIR))

from data.data_loader import SolarDataLoader, DataConfig, TemporalSplitter

DATASETS = ['kernellog', 'kaggle_solar', 'pvdaq_nrel', 'opsd_europe',
            'pv_fault', 'solar_ts_benchmark', 'pvdaq_2107', 'gefcom2014']

RESULT_DIR = WORK_DIR / 'experiment_results_classical_ml'
RESULT_DIR.mkdir(exist_ok=True)


def extract_statistical_features(X_3d):
    """Extract statistical features from 3D sequences (N, T, D) -> (N, D*7)."""
    features = []
    for i in range(X_3d.shape[0]):
        seq = X_3d[i]  # (T, D)
        feat = np.concatenate([
            seq.mean(axis=0),      # mean per feature
            seq.std(axis=0),       # std per feature
            seq.min(axis=0),       # min
            seq.max(axis=0),       # max
            seq[-1] - seq[0],      # trend (last - first)
            np.median(seq, axis=0),  # median
            seq[-1],               # last value
        ])
        features.append(feat)
    return np.array(features)


def run_experiment(dataset_name, n_splits=5):
    print(f"\n{'='*60}")
    print(f"Dataset: {dataset_name}")
    print(f"{'='*60}")

    data_config = DataConfig(n_splits=n_splits, split_strategy='purged', scale_features=False)
    loader = SolarDataLoader(data_config)

    try:
        data_info, X, class_labels, future_labels = loader.prepare_data(dataset_name, return_loader=False)
    except Exception as e:
        print(f"  Failed to load: {e}")
        return None

    n_samples, seq_len, n_features = X.shape
    n_classes = data_info['n_classes']
    print(f"  Samples: {n_samples}, SeqLen: {seq_len}, Features: {n_features}, Classes: {n_classes}")

    gap_ratio = min(0.01, 24.0 / n_samples)
    splits = TemporalSplitter.purged_walk_forward(n_samples, n_splits=n_splits, gap_ratio=gap_ratio)

    results = {
        'RF_raw': {'f1': [], 'acc': []},
        'XGB_raw': {'f1': [], 'acc': []},
        'RF_stat': {'f1': [], 'acc': []},
        'XGB_stat': {'f1': [], 'acc': []},
    }

    for fold_idx, (train_idx, test_idx) in enumerate(splits):
        print(f"\n  --- Fold {fold_idx+1}/{n_splits} ---")

        gap_size = 24
        val_size = int(len(train_idx) * 0.2)
        if val_size + gap_size >= len(train_idx):
            gap_size = 0
            val_size = max(int(len(train_idx) * 0.2), 1)
        sub_train_idx = train_idx[:-(val_size + gap_size)]

        X_train_3d = X[sub_train_idx]
        X_test_3d = X[test_idx]
        y_train = class_labels[sub_train_idx]
        y_test = class_labels[test_idx]

        # Per-fold scaling on raw features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train_3d.reshape(-1, n_features)).reshape(X_train_3d.shape)
        X_test_scaled = scaler.transform(X_test_3d.reshape(-1, n_features)).reshape(X_test_3d.shape)

        # Flatten for classical ML: (N, T, D) -> (N, T*D)
        X_train_flat = X_train_scaled.reshape(len(sub_train_idx), -1)
        X_test_flat = X_test_scaled.reshape(len(test_idx), -1)

        # Statistical features
        X_train_stat = extract_statistical_features(X_train_scaled)
        X_test_stat = extract_statistical_features(X_test_scaled)

        print(f"    Raw feature dim: {X_train_flat.shape[1]}, Stat feature dim: {X_train_stat.shape[1]}")

        # Limit RF/XGB training samples for speed
        max_train = min(len(X_train_flat), 10000)
        if max_train < len(X_train_flat):
            idx = np.random.RandomState(42).choice(len(X_train_flat), max_train, replace=False)
            X_train_flat_sub = X_train_flat[idx]
            X_train_stat_sub = X_train_stat[idx]
            y_train_sub = y_train[idx]
        else:
            X_train_flat_sub = X_train_flat
            X_train_stat_sub = X_train_stat
            y_train_sub = y_train

        # Check if training data has enough classes
        n_train_classes = len(np.unique(y_train_sub))

        # 1. Random Forest on raw features
        t0 = time.time()
        try:
            rf_raw = RandomForestClassifier(n_estimators=200, max_depth=20, min_samples_leaf=5,
                                             class_weight='balanced', random_state=42, n_jobs=-1)
            rf_raw.fit(X_train_flat_sub, y_train_sub)
            pred = rf_raw.predict(X_test_flat)
            f1 = f1_score(y_test, pred, average='macro', zero_division=0)
            acc = accuracy_score(y_test, pred)
        except Exception as e:
            print(f"    RF_raw failed: {e}")
            f1, acc = 0.0, 0.0
        results['RF_raw']['f1'].append(f1)
        results['RF_raw']['acc'].append(acc)
        print(f"    RF_raw:  F1={f1:.4f}, Acc={acc:.4f} ({time.time()-t0:.1f}s)")

        # 2. XGBoost on raw features
        t0 = time.time()
        try:
            if n_train_classes < 2:
                raise ValueError(f"Only {n_train_classes} class in training data")
            from sklearn.ensemble import HistGradientBoostingClassifier as HGBC
            xgb_raw = HGBC(max_iter=200, max_depth=6, learning_rate=0.1, random_state=42)
            xgb_raw.fit(X_train_flat_sub, y_train_sub)
            pred = xgb_raw.predict(X_test_flat)
            f1 = f1_score(y_test, pred, average='macro', zero_division=0)
            acc = accuracy_score(y_test, pred)
        except Exception as e:
            print(f"    XGB_raw failed: {e}")
            f1, acc = 0.0, 0.0
        results['XGB_raw']['f1'].append(f1)
        results['XGB_raw']['acc'].append(acc)
        print(f"    XGB_raw: F1={f1:.4f}, Acc={acc:.4f} ({time.time()-t0:.1f}s)")

        # 3. Random Forest on statistical features
        t0 = time.time()
        try:
            rf_stat = RandomForestClassifier(n_estimators=200, max_depth=20, min_samples_leaf=5,
                                              class_weight='balanced', random_state=42, n_jobs=-1)
            rf_stat.fit(X_train_stat_sub, y_train_sub)
            pred = rf_stat.predict(X_test_stat)
            f1 = f1_score(y_test, pred, average='macro', zero_division=0)
            acc = accuracy_score(y_test, pred)
        except Exception as e:
            print(f"    RF_stat failed: {e}")
            f1, acc = 0.0, 0.0
        results['RF_stat']['f1'].append(f1)
        results['RF_stat']['acc'].append(acc)
        print(f"    RF_stat: F1={f1:.4f}, Acc={acc:.4f} ({time.time()-t0:.1f}s)")

        # 4. XGBoost on statistical features
        t0 = time.time()
        try:
            if n_train_classes < 2:
                raise ValueError(f"Only {n_train_classes} class in training data")
            xgb_stat = HGBC(max_iter=200, max_depth=6, learning_rate=0.1, random_state=42)
            xgb_stat.fit(X_train_stat_sub, y_train_sub)
            pred = xgb_stat.predict(X_test_stat)
            f1 = f1_score(y_test, pred, average='macro', zero_division=0)
            acc = accuracy_score(y_test, pred)
        except Exception as e:
            print(f"    XGB_stat failed: {e}")
            f1, acc = 0.0, 0.0
        results['XGB_stat']['f1'].append(f1)
        results['XGB_stat']['acc'].append(acc)
        print(f"    XGB_stat: F1={f1:.4f}, Acc={acc:.4f} ({time.time()-t0:.1f}s)")

    return results


if __name__ == '__main__':
    all_results = {}
    per_fold_records = []

    for ds in DATASETS:
        res = run_experiment(ds)
        if res is not None:
            all_results[ds] = res
            for model, data in res.items():
                for fold_idx, (f1, acc) in enumerate(zip(data['f1'], data['acc'])):
                    per_fold_records.append({
                        'dataset': ds, 'model': model, 'fold': fold_idx + 1,
                        'f1': f1, 'accuracy': acc
                    })

    # Save per-fold results
    pd.DataFrame(per_fold_records).to_csv(RESULT_DIR / 'classical_ml_per_fold.csv', index=False)

    # Summary table
    print("\n" + "=" * 80)
    print("SUMMARY: Classical ML Baselines vs MESA")
    print("=" * 80)

    models = ['RF_raw', 'XGB_raw', 'RF_stat', 'XGB_stat']
    summary_rows = []

    for model in models:
        per_ds = []
        for ds in DATASETS:
            if ds in all_results and model in all_results[ds]:
                mean_f1 = np.mean(all_results[ds][model]['f1'])
                per_ds.append(mean_f1)
        if per_ds:
            mean_f1 = np.mean(per_ds)
            std_f1 = np.std(per_ds, ddof=1)
            summary_rows.append({'Model': model, 'Mean_F1': mean_f1, 'Std_F1': std_f1})
            print(f"  {model:<12}: Mean F1 = {mean_f1:.4f} (Std = {std_f1:.4f})")

    # Compare with MESA
    print(f"\n  MESA (paper): Mean F1 = 0.866 (Std = 0.086)")
    print(f"\n  Interpretation: If classical ML << MESA, the 3-layer architecture is justified.")

    pd.DataFrame(summary_rows).to_csv(RESULT_DIR / 'classical_ml_summary.csv', index=False)

    # Per-dataset comparison table
    print("\n\nPer-dataset F1 scores:")
    header = f"  {'Dataset':<20}" + "".join(f"{m:>12}" for m in models)
    print(header)
    print("  " + "-" * (20 + 12 * len(models)))

    for ds in DATASETS:
        if ds in all_results:
            row = f"  {ds:<20}"
            for m in models:
                if m in all_results[ds]:
                    row += f"{np.mean(all_results[ds][m]['f1']):>12.4f}"
                else:
                    row += f"{'N/A':>12}"
            print(row)

    print("\nDone. Results saved to:", RESULT_DIR)
