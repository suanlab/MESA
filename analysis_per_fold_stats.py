#!/usr/bin/env python3
"""Per-fold Wilcoxon signed-rank test + Bootstrap CI for MESA paper.

Uses v5 per-fold results (paper's source) for 8 original models,
v5b per-fold results for 3 PyOD baselines.
"""
import numpy as np
import pandas as pd
from scipy import stats
from pathlib import Path

WORK_DIR = Path(__file__).resolve().parent

# Load per-fold results
v5_fold = pd.read_csv(WORK_DIR / 'experiment_results_mesa_hybrid_v5' / 'mesa_v5_per_fold.csv')
v5b_fold = pd.read_csv(WORK_DIR / 'experiment_results_mesa_hybrid_v5b' / 'mesa_v5b_per_fold.csv')

# Paper's 8 datasets
DATASETS_8 = ['kernellog', 'kaggle_solar', 'pvdaq_nrel', 'opsd_europe',
              'pv_fault', 'solar_ts_benchmark', 'pvdaq_2107', 'gefcom2014']

# Original 8 models from v5
MODELS_8 = ['MESA_v5', 'Anomaly_Transformer', 'TranAD', 'DCdetector',
            'OmniAnomaly', 'USAD', 'Simple_Avg', 'Val_Best']

# PyOD models from v5b
PYOD_MODELS = ['LSCP', 'FeatureBagging', 'SUOD']

print("=" * 80)
print("PER-FOLD WILCOXON SIGNED-RANK TESTS")
print("=" * 80)

# Get MESA v5 per-fold F1 values (40 total: 8 datasets × 5 folds)
mesa_v5 = v5_fold[(v5_fold['model'] == 'MESA_v5') & (v5_fold['dataset'].isin(DATASETS_8))]
mesa_f1 = mesa_v5.sort_values(['dataset', 'fold'])['f1'].values

print(f"\nMESA per-fold F1 values (N={len(mesa_f1)}):")
print(f"  Mean: {mesa_f1.mean():.4f}, Std: {mesa_f1.std():.4f}")
print(f"  Min: {mesa_f1.min():.4f}, Max: {mesa_f1.max():.4f}")

# Per-fold Wilcoxon for each comparison model
print(f"\n{'Model':<25} {'N':>4} {'Mean Diff':>10} {'Wilcoxon p':>12} {'Significant':>12}")
print("-" * 70)

all_results = {}

for model in MODELS_8[1:] + PYOD_MODELS:  # Skip MESA itself
    if model in PYOD_MODELS:
        df = v5b_fold
    else:
        df = v5_fold

    model_data = df[(df['model'] == model) & (df['dataset'].isin(DATASETS_8))]
    model_f1 = model_data.sort_values(['dataset', 'fold'])['f1'].values

    if len(model_f1) != len(mesa_f1):
        print(f"  {model}: SKIPPED (mismatched lengths {len(model_f1)} vs {len(mesa_f1)})")
        continue

    diff = mesa_f1 - model_f1
    n_pos = np.sum(diff > 0)
    n_neg = np.sum(diff < 0)
    n_tie = np.sum(diff == 0)

    # Remove ties for Wilcoxon
    nonzero_diff = diff[diff != 0]
    if len(nonzero_diff) < 2:
        p_val = 1.0
    else:
        stat, p_val = stats.wilcoxon(nonzero_diff, alternative='two-sided')

    sig = "***" if p_val < 0.001 else "**" if p_val < 0.01 else "*" if p_val < 0.05 else "†" if p_val < 0.10 else "ns"

    all_results[model] = {
        'n': len(mesa_f1), 'mean_diff': diff.mean(), 'p_value': p_val,
        'wins': n_pos, 'losses': n_neg, 'ties': n_tie, 'sig': sig
    }

    print(f"  {model:<23} {len(mesa_f1):>4} {diff.mean():>+10.4f} {p_val:>12.6f} {sig:>12} ({n_pos}W/{n_neg}L/{n_tie}T)")

# ========================================
# Bootstrap Confidence Intervals
# ========================================
print("\n" + "=" * 80)
print("BOOTSTRAP CONFIDENCE INTERVALS (10,000 resamples)")
print("=" * 80)

np.random.seed(42)
n_bootstrap = 10000

for model in ['Val_Best', 'Simple_Avg', 'Anomaly_Transformer', 'TranAD']:
    if model in PYOD_MODELS:
        df = v5b_fold
    else:
        df = v5_fold

    model_data = df[(df['model'] == model) & (df['dataset'].isin(DATASETS_8))]
    model_f1 = model_data.sort_values(['dataset', 'fold'])['f1'].values
    diff = mesa_f1 - model_f1

    # Bootstrap resampling
    boot_means = np.array([
        np.mean(np.random.choice(diff, size=len(diff), replace=True))
        for _ in range(n_bootstrap)
    ])

    ci_95 = np.percentile(boot_means, [2.5, 97.5])
    ci_90 = np.percentile(boot_means, [5.0, 95.0])

    print(f"\n  MESA vs {model}:")
    print(f"    Mean Δ F1: {diff.mean():+.4f}")
    print(f"    95% CI: [{ci_95[0]:+.4f}, {ci_95[1]:+.4f}]")
    print(f"    90% CI: [{ci_90[0]:+.4f}, {ci_90[1]:+.4f}]")
    print(f"    P(MESA > {model}): {np.mean(boot_means > 0):.3f}")

# ========================================
# Dataset-level Wilcoxon (original N=8 analysis for comparison)
# ========================================
print("\n" + "=" * 80)
print("DATASET-LEVEL WILCOXON (N=8, for comparison)")
print("=" * 80)

v5_ds = pd.read_csv(WORK_DIR / 'experiment_results_mesa_hybrid_v5' / 'mesa_v5_per_dataset.csv')
v5b_ds = pd.read_csv(WORK_DIR / 'experiment_results_mesa_hybrid_v5b' / 'mesa_v5b_per_dataset.csv')

mesa_ds = v5_ds[DATASETS_8].loc[v5_ds.iloc[:, 0] == 'MESA_v5'].values.flatten()

print(f"\n{'Model':<25} {'N':>4} {'Wilcoxon p':>12} {'Significant':>12}")
print("-" * 60)

for model in MODELS_8[1:] + PYOD_MODELS:
    if model in PYOD_MODELS:
        ds_df = v5b_ds
    else:
        ds_df = v5_ds

    model_ds = ds_df[DATASETS_8].loc[ds_df.iloc[:, 0] == model].values.flatten()

    if len(model_ds) != 8:
        continue

    diff = mesa_ds - model_ds
    nonzero = diff[diff != 0]
    if len(nonzero) < 2:
        p_val = 1.0
    else:
        _, p_val = stats.wilcoxon(nonzero, alternative='two-sided')

    sig = "***" if p_val < 0.001 else "**" if p_val < 0.01 else "*" if p_val < 0.05 else "†" if p_val < 0.10 else "ns"
    n_pos = np.sum(diff > 0)
    n_neg = np.sum(diff < 0)

    print(f"  {model:<23} {8:>4} {p_val:>12.6f} {sig:>12} ({n_pos}W/{n_neg}L)")

# ========================================
# Clustered Wilcoxon (accounting for within-dataset correlation)
# ========================================
print("\n" + "=" * 80)
print("MIXED-EFFECTS ANALYSIS: Per-dataset mean of per-fold differences")
print("(Accounts for within-dataset correlation)")
print("=" * 80)

for model in ['Val_Best', 'Simple_Avg', 'Anomaly_Transformer']:
    if model in PYOD_MODELS:
        df = v5b_fold
    else:
        df = v5_fold

    # Compute per-dataset mean of fold-level differences
    ds_mean_diffs = []
    for ds in DATASETS_8:
        mesa_ds_folds = v5_fold[(v5_fold['model'] == 'MESA_v5') & (v5_fold['dataset'] == ds)].sort_values('fold')['f1'].values
        model_ds_folds = df[(df['model'] == model) & (df['dataset'] == ds)].sort_values('fold')['f1'].values
        if len(mesa_ds_folds) == len(model_ds_folds):
            ds_mean_diffs.append(np.mean(mesa_ds_folds - model_ds_folds))

    ds_mean_diffs = np.array(ds_mean_diffs)
    nonzero = ds_mean_diffs[ds_mean_diffs != 0]

    if len(nonzero) >= 2:
        _, p_val = stats.wilcoxon(nonzero, alternative='two-sided')
    else:
        p_val = 1.0

    # Also one-sample t-test on dataset means
    if len(ds_mean_diffs) >= 2:
        t_stat, t_p = stats.ttest_1samp(ds_mean_diffs, 0)
    else:
        t_stat, t_p = 0, 1.0

    sig_w = "***" if p_val < 0.001 else "**" if p_val < 0.01 else "*" if p_val < 0.05 else "†" if p_val < 0.10 else "ns"
    sig_t = "***" if t_p < 0.001 else "**" if t_p < 0.01 else "*" if t_p < 0.05 else "†" if t_p < 0.10 else "ns"

    print(f"\n  MESA vs {model} (N={len(ds_mean_diffs)} datasets):")
    print(f"    Mean of dataset-level Δ: {ds_mean_diffs.mean():+.4f}")
    print(f"    Wilcoxon p={p_val:.4f} {sig_w}")
    print(f"    t-test   p={t_p:.4f} {sig_t} (t={t_stat:.3f})")

print("\n\nDone.")
