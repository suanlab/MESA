#!/usr/bin/env python3
"""
Fast TPS/CLA Analysis (no MESA reconstruction needed)
=====================================================
1. TPS: Temporal Prediction Stability per class (uses teap_future only)
2. CLA: Cross-Layer Agreement rates (TEAP majority vs SOTA, no MESA needed)
"""

import numpy as np
import os
from collections import defaultdict
from scipy import stats as scipy_stats

RESULTS_DIR = '/home/suanlab/Projects/Solar/kosse_paper/experiment_results_mesa_hybrid_v5'
DATASETS = ['pv_fault', 'kernellog', 'kaggle_solar', 'pvdaq_nrel',
            'opsd_europe', 'solar_ts_benchmark', 'pvdaq_2107', 'gefcom2014']
SOTA_NAMES = ['AT', 'TranAD', 'DC', 'Omni', 'USAD']
N_FOLDS = 5


def load_fold(dataset, fold):
    path = os.path.join(RESULTS_DIR, f'cache_{dataset}_fold{fold}.npz')
    if not os.path.exists(path):
        return None
    return np.load(path, allow_pickle=True)


def compute_tps_per_sample(teap_future):
    """TPS = mean std of predicted probs across 4 horizons, averaged over 10 TEAP models."""
    n_models, n_horizons, N, C = teap_future.shape
    tps_per_model = np.zeros((n_models, N))
    for m in range(n_models):
        std_across_horizons = np.std(teap_future[m], axis=0)  # (N, C)
        tps_per_model[m] = std_across_horizons.mean(axis=1)
    return tps_per_model.mean(axis=0)


def compute_teap_majority_vote(teap_probs):
    preds = np.argmax(teap_probs, axis=2)  # (10, N)
    N = preds.shape[1]
    majority = np.zeros(N, dtype=int)
    for i in range(N):
        counts = np.bincount(preds[:, i])
        majority[i] = np.argmax(counts)
    return majority


# ==============================================================================
# PART 1: TPS
# ==============================================================================
print("=" * 80)
print("  PART 1: TEMPORAL PREDICTION STABILITY (TPS) ANALYSIS")
print("=" * 80)

summary_rows = []

for ds in DATASETS:
    tps_normal_all = []
    tps_anomaly_all = []
    tps_by_class = defaultdict(list)

    for fold in range(N_FOLDS):
        data = load_fold(ds, fold)
        if data is None:
            continue
        teap_future = data['teap_future_test']
        y_test = data['y_test']
        n_classes = int(data['n_classes'])

        tps = compute_tps_per_sample(teap_future)

        for c in range(n_classes):
            mask = y_test == c
            if mask.sum() > 0:
                tps_by_class[c].extend(tps[mask])

        normal_mask = y_test == 0
        anomaly_mask = y_test > 0
        if normal_mask.sum() > 0:
            tps_normal_all.extend(tps[normal_mask])
        if anomaly_mask.sum() > 0:
            tps_anomaly_all.extend(tps[anomaly_mask])

    print(f"\n--- {ds} (n_classes={n_classes}) ---")
    print(f"  {'Class':>6}  {'N':>8}  {'Mean TPS':>10}  {'Std TPS':>10}")
    for c in sorted(tps_by_class.keys()):
        vals = np.array(tps_by_class[c])
        print(f"  {c:>6d}  {len(vals):>8d}  {vals.mean():>10.6f}  {vals.std():>10.6f}")

    if len(tps_normal_all) > 0 and len(tps_anomaly_all) > 0:
        tps_n = np.array(tps_normal_all)
        tps_a = np.array(tps_anomaly_all)
        ratio = tps_a.mean() / tps_n.mean() if tps_n.mean() > 0 else float('inf')

        u_stat, p_val = scipy_stats.mannwhitneyu(tps_a, tps_n, alternative='greater')

        # Cohen's d
        pooled_std = np.sqrt(((len(tps_n)-1)*tps_n.std()**2 + (len(tps_a)-1)*tps_a.std()**2) /
                             (len(tps_n) + len(tps_a) - 2))
        d = (tps_a.mean() - tps_n.mean()) / pooled_std if pooled_std > 0 else 0

        sig = "***" if p_val < 0.001 else "**" if p_val < 0.01 else "*" if p_val < 0.05 else "ns"

        print(f"  Normal mean={tps_n.mean():.6f}  Anomaly mean={tps_a.mean():.6f}  "
              f"Ratio={ratio:.3f}x  Cohen's d={d:.3f}  p={p_val:.2e} ({sig})")

        summary_rows.append({
            'ds': ds, 'tps_n': tps_n.mean(), 'tps_a': tps_a.mean(),
            'ratio': ratio, 'd': d, 'p': p_val, 'sig': sig
        })

print("\n\n--- TPS SUMMARY TABLE ---")
print(f"  {'Dataset':<25}  {'TPS(Norm)':>10}  {'TPS(Anom)':>10}  {'Ratio':>7}  {'Cohen d':>8}  {'p-value':>10}  {'Sig':>4}")
print(f"  {'-'*25}  {'-'*10}  {'-'*10}  {'-'*7}  {'-'*8}  {'-'*10}  {'-'*4}")
for r in summary_rows:
    print(f"  {r['ds']:<25}  {r['tps_n']:>10.6f}  {r['tps_a']:>10.6f}  {r['ratio']:>7.3f}  "
          f"{r['d']:>8.3f}  {r['p']:>10.2e}  {r['sig']:>4}")

# Count significant
n_sig = sum(1 for r in summary_rows if r['p'] < 0.05)
print(f"\n  Significant (p<0.05): {n_sig}/{len(summary_rows)} datasets")
n_large = sum(1 for r in summary_rows if abs(r['d']) > 0.8)
print(f"  Large effect (|d|>0.8): {n_large}/{len(summary_rows)} datasets")


# ==============================================================================
# PART 2: CLA (without MESA reconstruction)
# ==============================================================================
print("\n\n" + "=" * 80)
print("  PART 2: CROSS-LAYER AGREEMENT (CLA) ANALYSIS")
print("=" * 80)
print("  Agreement between TEAP ensemble majority vote and each SOTA model.")

for ds in DATASETS:
    total_samples = 0
    agree_counts = defaultdict(int)
    disagree_counts = defaultdict(int)

    # Track: when TEAP and SOTA agree, are they correct?
    agree_correct = defaultdict(int)
    disagree_teap_correct = defaultdict(int)
    disagree_sota_correct = defaultdict(int)
    disagree_neither_correct = defaultdict(int)

    for fold in range(N_FOLDS):
        data = load_fold(ds, fold)
        if data is None:
            continue

        y_test = data['y_test']
        n_classes = int(data['n_classes'])
        teap_probs = data['teap_probs_test'][:, :, :n_classes]

        teap_majority = compute_teap_majority_vote(teap_probs)
        N = len(y_test)
        total_samples += N

        for name in SOTA_NAMES:
            sota_probs = data[f'sota_{name}_probs_test'][:, :n_classes]
            sota_pred = np.argmax(sota_probs, axis=1)

            agree = teap_majority == sota_pred
            disagree = ~agree

            agree_counts[name] += agree.sum()
            disagree_counts[name] += disagree.sum()

            # When they agree, is it correct?
            agree_correct[name] += (agree & (teap_majority == y_test)).sum()

            # When they disagree, who is correct?
            disagree_idx = np.where(disagree)[0]
            if len(disagree_idx) > 0:
                teap_right = (teap_majority[disagree_idx] == y_test[disagree_idx]).sum()
                sota_right = (sota_pred[disagree_idx] == y_test[disagree_idx]).sum()
                neither = len(disagree_idx) - teap_right - sota_right + \
                          ((teap_majority[disagree_idx] == y_test[disagree_idx]) &
                           (sota_pred[disagree_idx] == y_test[disagree_idx])).sum()

                disagree_teap_correct[name] += teap_right
                disagree_sota_correct[name] += sota_right
                disagree_neither_correct[name] += (len(disagree_idx) - teap_right - sota_right)

    if total_samples == 0:
        continue

    print(f"\n--- {ds} (N={total_samples}) ---")
    print(f"  {'SOTA':<12}  {'Agree':>7}  {'Disagree':>9}  {'Agree%':>7}  "
          f"{'Agree→Correct':>14}  {'Dis→TEAP':>10}  {'Dis→SOTA':>10}  {'Dis→Neither':>12}")
    print(f"  {'-'*12}  {'-'*7}  {'-'*9}  {'-'*7}  {'-'*14}  {'-'*10}  {'-'*10}  {'-'*12}")

    for name in SOTA_NAMES:
        total = agree_counts[name] + disagree_counts[name]
        agree_pct = agree_counts[name] / total * 100
        agree_correct_pct = agree_correct[name] / agree_counts[name] * 100 if agree_counts[name] > 0 else 0
        dis_total = disagree_counts[name]
        teap_pct = disagree_teap_correct[name] / dis_total * 100 if dis_total > 0 else 0
        sota_pct = disagree_sota_correct[name] / dis_total * 100 if dis_total > 0 else 0
        neither_pct = disagree_neither_correct[name] / dis_total * 100 if dis_total > 0 else 0

        print(f"  {name:<12}  {agree_counts[name]:>7}  {disagree_counts[name]:>9}  {agree_pct:>6.1f}%  "
              f"{agree_correct_pct:>13.1f}%  {teap_pct:>9.1f}%  {sota_pct:>9.1f}%  {neither_pct:>11.1f}%")

# Overall CLA summary
print("\n\n--- CLA SUMMARY ACROSS ALL DATASETS ---")
all_agree_rates = defaultdict(list)
all_agree_correct_rates = defaultdict(list)

for ds in DATASETS:
    for fold in range(N_FOLDS):
        data = load_fold(ds, fold)
        if data is None:
            continue
        y_test = data['y_test']
        n_classes = int(data['n_classes'])
        teap_probs = data['teap_probs_test'][:, :, :n_classes]
        teap_majority = compute_teap_majority_vote(teap_probs)

        for name in SOTA_NAMES:
            sota_probs = data[f'sota_{name}_probs_test'][:, :n_classes]
            sota_pred = np.argmax(sota_probs, axis=1)
            agree = (teap_majority == sota_pred).mean()
            agree_and_correct = ((teap_majority == sota_pred) & (teap_majority == y_test)).mean()
            all_agree_rates[name].append(agree)
            all_agree_correct_rates[name].append(agree_and_correct / agree if agree > 0 else 0)

print(f"  {'SOTA':<12}  {'Mean Agree%':>12}  {'Agree→Correct%':>16}")
for name in SOTA_NAMES:
    rates = np.array(all_agree_rates[name])
    correct = np.array(all_agree_correct_rates[name])
    print(f"  {name:<12}  {rates.mean()*100:>11.1f}%  {correct.mean()*100:>15.1f}%")

# Overall cross-paradigm agreement
all_rates = []
for name in SOTA_NAMES:
    all_rates.extend(all_agree_rates[name])
overall = np.mean(all_rates)
print(f"\n  Overall TEAP-SOTA agreement: {overall*100:.1f}%")
print(f"  This means ~{(1-overall)*100:.0f}% of samples have cross-paradigm disagreement,")
print(f"  providing discriminative CLA features for the meta-learner.")

print("\n\nDone!")
