#!/usr/bin/env python3
"""
MESA v5 Ablation Study

Loads NPZ caches from compare_mesa_hybrid_v5.py and runs ablation experiments
across 4 dimensions:
1. Meta-Feature Ablation (6 variants)
2. Meta-Learner Ablation (6 variants)
3. Base Model Contribution (4 variants)
4. OOF vs Direct Training (2 variants)

Outputs CSVs with per-dataset results and Friedman test p-values.
"""

import os
import sys
import time
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.ensemble import (
    HistGradientBoostingClassifier, RandomForestClassifier,
    ExtraTreesClassifier
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from sklearn.feature_selection import VarianceThreshold, SelectKBest, f_classif

WORK_DIR = Path(os.environ.get('MESA_WORK_DIR', str(Path(__file__).resolve().parent)))
sys.path.insert(0, str(WORK_DIR))

RESULT_DIR = WORK_DIR / 'experiment_results_mesa_hybrid_v5'
ABLATION_DIR = RESULT_DIR / 'ablation'
ABLATION_DIR.mkdir(exist_ok=True, parents=True)

DATASETS = [
    'kernellog', 'kaggle_solar', 'pvdaq_nrel', 'opsd_europe',
    'pv_fault', 'solar_ts_benchmark', 'pvdaq_2107', 'gefcom2014'
]
N_FOLDS = 5
SOTA_NAMES = ['AT', 'TranAD', 'DC', 'Omni', 'USAD']


# ============== Meta-Learner Configs (same as v5) ==============

ALL_META_CONFIGS = [
    {'type': 'hgb', 'max_iter': 500,  'lr': 0.05, 'depth': 3,  'min_samples': 20},
    {'type': 'hgb', 'max_iter': 500,  'lr': 0.05, 'depth': 5,  'min_samples': 20},
    {'type': 'hgb', 'max_iter': 500,  'lr': 0.1,  'depth': 5,  'min_samples': 20},
    {'type': 'hgb', 'max_iter': 800,  'lr': 0.05, 'depth': 7,  'min_samples': 10},
    {'type': 'hgb', 'max_iter': 800,  'lr': 0.03, 'depth': 5,  'min_samples': 30},
    {'type': 'hgb', 'max_iter': 1000, 'lr': 0.01, 'depth': 5,  'min_samples': 20},
    {'type': 'rf', 'n_estimators': 200, 'depth': 10, 'max_features': 'sqrt'},
    {'type': 'rf', 'n_estimators': 300, 'depth': 15, 'max_features': 'log2'},
    {'type': 'rf', 'n_estimators': 500, 'depth': None, 'max_features': 0.3},
    {'type': 'et', 'n_estimators': 300, 'depth': 15},
    {'type': 'et', 'n_estimators': 500, 'depth': None},
    {'type': 'lr_model', 'C': 1.0, 'max_iter': 1000},
    {'type': 'lr_model', 'C': 0.1, 'max_iter': 1000},
]

# For faster ablation: exclude slow GB configs, use representative subset
FAST_META_CONFIGS = [
    {'type': 'hgb', 'max_iter': 500,  'lr': 0.05, 'depth': 5,  'min_samples': 20},
    {'type': 'hgb', 'max_iter': 800,  'lr': 0.05, 'depth': 7,  'min_samples': 10},
    {'type': 'hgb', 'max_iter': 1000, 'lr': 0.01, 'depth': 5,  'min_samples': 20},
    {'type': 'rf', 'n_estimators': 300, 'depth': 15, 'max_features': 'log2'},
    {'type': 'rf', 'n_estimators': 500, 'depth': None, 'max_features': 0.3},
    {'type': 'et', 'n_estimators': 300, 'depth': 15},
    {'type': 'et', 'n_estimators': 500, 'depth': None},
    {'type': 'lr_model', 'C': 1.0, 'max_iter': 1000},
]


def create_meta_learner(cfg):
    """Factory: config → sklearn estimator."""
    t = cfg['type']
    if t == 'hgb':
        return HistGradientBoostingClassifier(
            max_iter=cfg['max_iter'], learning_rate=cfg['lr'],
            max_depth=cfg['depth'], min_samples_leaf=cfg.get('min_samples', 20),
            early_stopping=True, validation_fraction=0.15, n_iter_no_change=15,
            random_state=42
        )
    elif t == 'rf':
        return RandomForestClassifier(
            n_estimators=cfg['n_estimators'], max_depth=cfg['depth'],
            max_features=cfg.get('max_features', 'sqrt'),
            random_state=42, n_jobs=-1
        )
    elif t == 'et':
        return ExtraTreesClassifier(
            n_estimators=cfg['n_estimators'], max_depth=cfg['depth'],
            random_state=42, n_jobs=-1
        )
    elif t == 'lr_model':
        return LogisticRegression(
            C=cfg['C'], max_iter=cfg['max_iter'],
            multi_class='multinomial', solver='lbfgs',
            random_state=42, n_jobs=-1
        )
    raise ValueError(f"Unknown: {t}")


# ============== Feature Building ==============

def load_cache(dataset_name, fold_idx):
    """Load NPZ cache for a dataset/fold."""
    cache_file = RESULT_DIR / f'cache_{dataset_name}_fold{fold_idx}.npz'
    if not cache_file.exists():
        return None
    return np.load(cache_file, allow_pickle=True)


def build_features(cache, include_groups=None, teap_model_indices=None, use_sota=True):
    """
    Build meta-features from cache with flexible group inclusion.

    include_groups: set of group names to include. None = all.
    teap_model_indices: which TEAP models to use (default: all 10)
    use_sota: include SOTA features at all
    """
    if include_groups is None:
        include_groups = {
            'teap_stats', 'teap_individual', 'teap_confidence', 'teap_disagreement',
            'teap_future', 'teap_latent', 'sota_probs', 'sota_confidence',
            'sota_hidden', 'cross_agreement', 'stat_features'
        }

    if teap_model_indices is None:
        teap_model_indices = list(range(10))

    n_classes = int(cache['n_classes'])

    result = {}
    for split in ['sub_train', 'val', 'test']:
        teap_probs = cache[f'teap_probs_{split}']  # (10, N, C)
        teap_z = cache[f'teap_z_{split}']  # (10, N, 64)
        teap_mu = cache[f'teap_mu_{split}']
        teap_logvar = cache[f'teap_logvar_{split}']
        teap_future = cache[f'teap_future_{split}']  # (10, 4, N, MC)

        # Filter TEAP models
        teap_probs_sel = teap_probs[teap_model_indices]
        teap_z_sel = teap_z[teap_model_indices]
        teap_mu_sel = teap_mu[teap_model_indices]
        teap_logvar_sel = teap_logvar[teap_model_indices]
        teap_future_sel = teap_future[teap_model_indices]

        N = teap_probs_sel.shape[1]
        features = []

        # TEAP stats
        if 'teap_stats' in include_groups:
            avg = teap_probs_sel.mean(axis=0)
            std = teap_probs_sel.std(axis=0)
            mx = teap_probs_sel.max(axis=0)
            mn = teap_probs_sel.min(axis=0)
            features.extend([avg, std, mx, mn])

        # TEAP individual
        if 'teap_individual' in include_groups:
            for i in range(len(teap_model_indices)):
                features.append(teap_probs_sel[i])

        # TEAP confidence
        if 'teap_confidence' in include_groups:
            avg = teap_probs_sel.mean(axis=0)
            max_prob = avg.max(axis=1, keepdims=True)
            entropy = -np.sum(avg * np.log(avg + 1e-10), axis=1, keepdims=True)
            top2 = np.sort(avg, axis=1)[:, -2:]
            margin = top2[:, 1:] - top2[:, :1]
            features.extend([max_prob, entropy, margin])

        # TEAP disagreement
        if 'teap_disagreement' in include_groups:
            preds = np.argmax(teap_probs_sel, axis=2)  # (M, N)
            mode = np.apply_along_axis(
                lambda x: np.bincount(x, minlength=n_classes).argmax(), 0, preds)
            agree = np.mean(preds == mode[None, :], axis=0, keepdims=True).T
            n_distinct = np.array([len(np.unique(preds[:, i])) for i in range(N)]).reshape(-1, 1)
            features.extend([agree, n_distinct])

        # TEAP future
        if 'teap_future' in include_groups:
            for h in range(4):
                hp = teap_future_sel[:, h, :, :]  # (M, N, MC)
                features.append(hp.mean(axis=0))
            # Stability
            all_h = [teap_future_sel[:, h, :, :].mean(axis=0) for h in range(4)]
            stability = np.std(np.stack(all_h, axis=0), axis=0)
            features.append(stability)

        # TEAP latent
        if 'teap_latent' in include_groups:
            avg_z = teap_z_sel.mean(axis=0)
            std_z = teap_z_sel.std(axis=0)
            avg_mu = teap_mu_sel.mean(axis=0)
            avg_logvar = teap_logvar_sel.mean(axis=0)
            features.extend([avg_z, std_z, avg_mu, avg_logvar])

        # SOTA features
        if use_sota:
            for name in SOTA_NAMES:
                sp = cache[f'sota_{name}_probs_{split}']
                sh = cache[f'sota_{name}_hidden_{split}']

                if 'sota_probs' in include_groups:
                    features.append(sp)

                if 'sota_confidence' in include_groups:
                    sp_max = sp.max(axis=1, keepdims=True)
                    sp_ent = -np.sum(sp * np.log(sp + 1e-10), axis=1, keepdims=True)
                    sp_top2 = np.sort(sp, axis=1)[:, -2:]
                    sp_margin = sp_top2[:, 1:] - sp_top2[:, :1]
                    features.extend([sp_max, sp_ent, sp_margin])

                if 'sota_hidden' in include_groups:
                    features.append(sh)

            # Cross agreement
            if 'cross_agreement' in include_groups:
                teap_mode = np.apply_along_axis(
                    lambda x: np.bincount(x, minlength=n_classes).argmax(), 0,
                    np.argmax(teap_probs_sel, axis=2))
                for name in SOTA_NAMES:
                    sp = cache[f'sota_{name}_probs_{split}']
                    sota_pred = np.argmax(sp, axis=1)
                    agr = (teap_mode == sota_pred).astype(float).reshape(-1, 1)
                    features.append(agr)

        # Stat features
        if 'stat_features' in include_groups:
            features.append(cache[f'stat_{split}'][:, :20])

        result[split] = np.hstack(features)

    return result['sub_train'], result['val'], result['test']


def run_meta_stacking(stack_train, y_train, stack_val, y_val, stack_test, y_test,
                      meta_configs, use_oof=True, max_features=200):
    """Run meta-stacking pipeline: scale → select → OOF/direct → predict."""
    # Scale
    scaler = StandardScaler()
    st = scaler.fit_transform(stack_train)
    sv = scaler.transform(stack_val)
    stest = scaler.transform(stack_test)

    # Feature selection: VarianceThreshold
    vt = VarianceThreshold(threshold=1e-6)
    st = vt.fit_transform(st)
    sv = vt.transform(sv)
    stest = vt.transform(stest)

    # Feature selection: SelectKBest with f_classif (much faster than mutual_info)
    k = min(max_features, st.shape[1])
    if k < st.shape[1]:
        selector = SelectKBest(f_classif, k=k)
        st = selector.fit_transform(st, y_train)
        sv = selector.transform(sv)
        stest = selector.transform(stest)

    n_unique = len(np.unique(y_train))
    inner_cv = min(3, n_unique)
    if inner_cv < 2:
        inner_cv = 2

    best_f1 = -1
    best_pred = None

    for cfg in meta_configs:
        try:
            if use_oof:
                meta_oof = create_meta_learner(cfg)
                skf = StratifiedKFold(n_splits=inner_cv, shuffle=True, random_state=42)
                oof_preds = cross_val_predict(meta_oof, st, y_train, cv=skf, method='predict')
                oof_f1 = f1_score(y_train, oof_preds, average='macro', zero_division=0)

                meta_full = create_meta_learner(cfg)
                meta_full.fit(st, y_train)
                val_pred = meta_full.predict(sv)
                val_f1 = f1_score(y_val, val_pred, average='macro', zero_division=0)

                blended = 0.5 * oof_f1 + 0.5 * val_f1
            else:
                meta_full = create_meta_learner(cfg)
                meta_full.fit(st, y_train)
                val_pred = meta_full.predict(sv)
                blended = f1_score(y_val, val_pred, average='macro', zero_division=0)

            if blended > best_f1:
                best_f1 = blended
                best_pred = meta_full.predict(stest)
        except Exception:
            continue

    if best_pred is None:
        return 0.0

    return f1_score(y_test, best_pred, average='macro', zero_division=0)


# ============== Ablation 1: Meta-Feature Groups ==============

def ablation_meta_features():
    """Test which meta-feature groups contribute most."""
    print("\n" + "=" * 70, flush=True)
    print("ABLATION 1: Meta-Feature Groups", flush=True)
    print("=" * 70, flush=True)

    all_groups = {
        'teap_stats', 'teap_individual', 'teap_confidence', 'teap_disagreement',
        'teap_future', 'teap_latent', 'sota_probs', 'sota_confidence',
        'sota_hidden', 'cross_agreement', 'stat_features'
    }

    variants = {
        'MESA-full': all_groups,
        'MESA-no-latent': all_groups - {'teap_latent', 'sota_hidden'},
        'MESA-no-future': all_groups - {'teap_future'},
        'MESA-no-disagreement': all_groups - {'teap_disagreement', 'teap_confidence', 'sota_confidence', 'cross_agreement'},
        'MESA-3TEAP': all_groups,  # special: teap_model_indices=[0,3,7]
        'MESA-prob-only': {'teap_stats', 'teap_individual', 'sota_probs'},
    }
    teap_indices = {
        'MESA-full': list(range(10)),
        'MESA-no-latent': list(range(10)),
        'MESA-no-future': list(range(10)),
        'MESA-no-disagreement': list(range(10)),
        'MESA-3TEAP': [0, 3, 7],
        'MESA-prob-only': list(range(10)),
    }

    records = []
    for ds in DATASETS:
        print(f"\n  Dataset: {ds}", flush=True)
        # Preload all folds for this dataset
        caches = {}
        for fold in range(N_FOLDS):
            c = load_cache(ds, fold)
            if c is not None:
                caches[fold] = c
        print(f"    Loaded {len(caches)} folds", flush=True)

        for variant_name, groups in variants.items():
            fold_f1s = []
            for fold, cache in caches.items():
                y_train = cache['y_sub_train']
                y_val = cache['y_val']
                y_test = cache['y_test']

                try:
                    st, sv, stest = build_features(
                        cache, include_groups=groups,
                        teap_model_indices=teap_indices[variant_name]
                    )
                    f1 = run_meta_stacking(st, y_train, sv, y_val, stest, y_test, FAST_META_CONFIGS)
                    fold_f1s.append(f1)
                except Exception as e:
                    print(f"    [Error] {variant_name}/fold{fold}: {e}", flush=True)
                    continue

            if fold_f1s:
                mean_f1 = np.mean(fold_f1s)
                records.append({'variant': variant_name, 'dataset': ds, 'f1_mean': mean_f1})
                print(f"    {variant_name}: F1={mean_f1:.4f}", flush=True)

    df = pd.DataFrame(records)
    df.to_csv(ABLATION_DIR / 'ablation_meta_features.csv', index=False)

    # Pivot table
    if not df.empty:
        pivot = df.pivot(index='variant', columns='dataset', values='f1_mean')
        pivot['Mean_F1'] = pivot.mean(axis=1)
        pivot['Rank'] = pivot['Mean_F1'].rank(ascending=False)
        print(f"\n{pivot.round(4).to_string()}", flush=True)
        pivot.to_csv(ABLATION_DIR / 'ablation_meta_features_pivot.csv')

    return df


# ============== Ablation 2: Meta-Learner Types ==============

def ablation_meta_learners():
    """Test which meta-learner family works best."""
    print("\n" + "=" * 70, flush=True)
    print("ABLATION 2: Meta-Learner Types", flush=True)
    print("=" * 70, flush=True)

    learner_pools = {
        'HGB-only': [c for c in ALL_META_CONFIGS if c['type'] == 'hgb'],
        'RF-only': [c for c in ALL_META_CONFIGS if c['type'] == 'rf'],
        'ET-only': [c for c in ALL_META_CONFIGS if c['type'] == 'et'],
        'LR-only': [c for c in ALL_META_CONFIGS if c['type'] == 'lr_model'],
        'All-13': ALL_META_CONFIGS,
    }

    records = []
    for ds in DATASETS:
        print(f"\n  Dataset: {ds}", flush=True)
        caches = {}
        for fold in range(N_FOLDS):
            c = load_cache(ds, fold)
            if c is not None:
                caches[fold] = c
        print(f"    Loaded {len(caches)} folds", flush=True)

        # Build features once per fold (same for all meta-learner variants)
        fold_features = {}
        for fold, cache in caches.items():
            try:
                st, sv, stest = build_features(cache)
                fold_features[fold] = (st, sv, stest,
                                       cache['y_sub_train'], cache['y_val'], cache['y_test'])
            except Exception as e:
                print(f"    [Error] building features fold{fold}: {e}", flush=True)

        for variant_name, configs in learner_pools.items():
            fold_f1s = []
            for fold, (st, sv, stest, y_tr, y_v, y_te) in fold_features.items():
                try:
                    f1 = run_meta_stacking(st, y_tr, sv, y_v, stest, y_te, configs)
                    fold_f1s.append(f1)
                except Exception as e:
                    print(f"    [Error] {variant_name}/fold{fold}: {e}", flush=True)
                    continue

            if fold_f1s:
                mean_f1 = np.mean(fold_f1s)
                records.append({'variant': variant_name, 'dataset': ds, 'f1_mean': mean_f1})
                print(f"    {variant_name}: F1={mean_f1:.4f}", flush=True)

    df = pd.DataFrame(records)
    df.to_csv(ABLATION_DIR / 'ablation_meta_learners.csv', index=False)

    if not df.empty:
        pivot = df.pivot(index='variant', columns='dataset', values='f1_mean')
        pivot['Mean_F1'] = pivot.mean(axis=1)
        pivot['Rank'] = pivot['Mean_F1'].rank(ascending=False)
        print(f"\n{pivot.round(4).to_string()}", flush=True)
        pivot.to_csv(ABLATION_DIR / 'ablation_meta_learners_pivot.csv')

    return df


# ============== Ablation 3: Base Model Contribution ==============

def ablation_base_models():
    """Test contribution of TEAP vs SOTA base models."""
    print("\n" + "=" * 70, flush=True)
    print("ABLATION 3: Base Model Contribution", flush=True)
    print("=" * 70, flush=True)

    variants = {
        '10TEAP+5SOTA': {'teap': list(range(10)), 'use_sota': True},
        '10TEAP-only': {'teap': list(range(10)), 'use_sota': False},
        '5SOTA-only': {'teap': [], 'use_sota': True},
        '3TEAP+5SOTA': {'teap': [0, 3, 7], 'use_sota': True},
    }

    records = []
    for ds in DATASETS:
        print(f"\n  Dataset: {ds}", flush=True)
        caches = {}
        for fold in range(N_FOLDS):
            c = load_cache(ds, fold)
            if c is not None:
                caches[fold] = c
        print(f"    Loaded {len(caches)} folds", flush=True)

        for variant_name, config in variants.items():
            fold_f1s = []
            for fold, cache in caches.items():
                y_train = cache['y_sub_train']
                y_val = cache['y_val']
                y_test = cache['y_test']

                teap_idx = config['teap']
                use_sota = config['use_sota']

                # Determine which feature groups to include
                if not teap_idx:
                    # SOTA only
                    groups = {'sota_probs', 'sota_confidence', 'sota_hidden', 'stat_features'}
                elif not use_sota:
                    # TEAP only
                    groups = {'teap_stats', 'teap_individual', 'teap_confidence',
                              'teap_disagreement', 'teap_future', 'teap_latent', 'stat_features'}
                else:
                    groups = None  # All

                try:
                    st, sv, stest = build_features(
                        cache, include_groups=groups,
                        teap_model_indices=teap_idx if teap_idx else [0],
                        use_sota=use_sota
                    )
                    f1 = run_meta_stacking(st, y_train, sv, y_val, stest, y_test, FAST_META_CONFIGS)
                    fold_f1s.append(f1)
                except Exception as e:
                    print(f"    [Error] {variant_name}/fold{fold}: {e}", flush=True)
                    continue

            if fold_f1s:
                mean_f1 = np.mean(fold_f1s)
                records.append({'variant': variant_name, 'dataset': ds, 'f1_mean': mean_f1})
                print(f"    {variant_name}: F1={mean_f1:.4f}", flush=True)

    df = pd.DataFrame(records)
    df.to_csv(ABLATION_DIR / 'ablation_base_models.csv', index=False)

    if not df.empty:
        pivot = df.pivot(index='variant', columns='dataset', values='f1_mean')
        pivot['Mean_F1'] = pivot.mean(axis=1)
        pivot['Rank'] = pivot['Mean_F1'].rank(ascending=False)
        print(f"\n{pivot.round(4).to_string()}", flush=True)
        pivot.to_csv(ABLATION_DIR / 'ablation_base_models_pivot.csv')

    return df


# ============== Ablation 4: OOF vs Direct ==============

def ablation_oof_vs_direct():
    """Compare OOF meta-learner training vs direct (v4 style)."""
    print("\n" + "=" * 70, flush=True)
    print("ABLATION 4: OOF vs Direct Training", flush=True)
    print("=" * 70, flush=True)

    records = []
    for ds in DATASETS:
        print(f"\n  Dataset: {ds}", flush=True)
        caches = {}
        for fold in range(N_FOLDS):
            c = load_cache(ds, fold)
            if c is not None:
                caches[fold] = c
        print(f"    Loaded {len(caches)} folds", flush=True)

        # Build features once per fold
        fold_features = {}
        for fold, cache in caches.items():
            try:
                st, sv, stest = build_features(cache)
                fold_features[fold] = (st, sv, stest,
                                       cache['y_sub_train'], cache['y_val'], cache['y_test'])
            except Exception as e:
                print(f"    [Error] building features fold{fold}: {e}", flush=True)

        for use_oof, variant_name in [(True, 'OOF-3fold'), (False, 'Direct')]:
            fold_f1s = []
            for fold, (st, sv, stest, y_tr, y_v, y_te) in fold_features.items():
                try:
                    f1 = run_meta_stacking(
                        st, y_tr, sv, y_v, stest, y_te,
                        FAST_META_CONFIGS, use_oof=use_oof
                    )
                    fold_f1s.append(f1)
                except Exception as e:
                    print(f"    [Error] {variant_name}/fold{fold}: {e}", flush=True)
                    continue

            if fold_f1s:
                mean_f1 = np.mean(fold_f1s)
                records.append({'variant': variant_name, 'dataset': ds, 'f1_mean': mean_f1})
                print(f"    {variant_name}: F1={mean_f1:.4f}", flush=True)

    df = pd.DataFrame(records)
    df.to_csv(ABLATION_DIR / 'ablation_oof_vs_direct.csv', index=False)

    if not df.empty:
        pivot = df.pivot(index='variant', columns='dataset', values='f1_mean')
        pivot['Mean_F1'] = pivot.mean(axis=1)
        pivot['Rank'] = pivot['Mean_F1'].rank(ascending=False)
        print(f"\n{pivot.round(4).to_string()}", flush=True)
        pivot.to_csv(ABLATION_DIR / 'ablation_oof_vs_direct_pivot.csv')

    return df


# ============== Friedman Test ==============

def friedman_test(pivot_df):
    """Run Friedman test on a pivot table (variants × datasets)."""
    try:
        from scipy import stats
        # Remove non-dataset columns
        data_cols = [c for c in pivot_df.columns if c not in ('Mean_F1', 'Rank')]
        if len(data_cols) < 3:
            return None, None

        # Friedman test expects (k, N) where k=treatments, N=blocks
        # Each dataset is a block, each variant is a treatment
        # Convert to ranks per dataset (column)
        rank_matrix = np.zeros((len(data_cols), len(pivot_df)))
        for j, col in enumerate(data_cols):
            rank_matrix[j] = np.argsort(np.argsort(-pivot_df[col].values)) + 1

        stat, p = stats.friedmanchisquare(*[rank_matrix[j] for j in range(len(data_cols))])
        return stat, p
    except Exception:
        return None, None


# ============== Main ==============

def main():
    t0 = time.time()
    print("=" * 70, flush=True)
    print("MESA v5 Ablation Study", flush=True)
    print("=" * 70, flush=True)

    # Check that caches exist
    available = 0
    for ds in DATASETS:
        for fold in range(N_FOLDS):
            if (RESULT_DIR / f'cache_{ds}_fold{fold}.npz').exists():
                available += 1
    total_expected = len(DATASETS) * N_FOLDS
    print(f"\nCache files found: {available}/{total_expected}", flush=True)

    if available == 0:
        print("ERROR: No cache files found. Run compare_mesa_hybrid_v5.py first.")
        return

    # Run all 4 ablation dimensions
    # Skip Ablation 1 if already completed
    abl1_file = ABLATION_DIR / 'ablation_meta_features_pivot.csv'
    if abl1_file.exists():
        print("\n  [Ablation 1 already completed — skipping]", flush=True)
        df1 = pd.read_csv(ABLATION_DIR / 'ablation_meta_features.csv')
    else:
        t1 = time.time()
        df1 = ablation_meta_features()
        print(f"\n  [Ablation 1 completed in {time.time()-t1:.0f}s]", flush=True)

    t2 = time.time()
    df2 = ablation_meta_learners()
    print(f"\n  [Ablation 2 completed in {time.time()-t2:.0f}s]", flush=True)

    t3 = time.time()
    df3 = ablation_base_models()
    print(f"\n  [Ablation 3 completed in {time.time()-t3:.0f}s]", flush=True)

    t4 = time.time()
    df4 = ablation_oof_vs_direct()
    print(f"\n  [Ablation 4 completed in {time.time()-t4:.0f}s]", flush=True)

    # Summary with Friedman tests
    print("\n" + "=" * 70, flush=True)
    print("ABLATION SUMMARY WITH FRIEDMAN TESTS", flush=True)
    print("=" * 70, flush=True)

    for name, csv_file in [
        ('Meta-Features', 'ablation_meta_features_pivot.csv'),
        ('Meta-Learner Families', 'ablation_meta_learners_pivot.csv'),
        ('Base Models', 'ablation_base_models_pivot.csv'),
        ('OOF vs Direct', 'ablation_oof_vs_direct_pivot.csv'),
    ]:
        fpath = ABLATION_DIR / csv_file
        if fpath.exists():
            pivot = pd.read_csv(fpath, index_col=0)
            stat, p = friedman_test(pivot)
            if stat is not None:
                print(f"  {name}: Friedman chi2={stat:.4f}, p={p:.6f}", flush=True)
            else:
                print(f"  {name}: Friedman test not applicable", flush=True)

    print(f"\nTotal ablation time: {time.time()-t0:.0f}s", flush=True)
    print(f"\nAll ablation results saved to: {ABLATION_DIR}", flush=True)


if __name__ == '__main__':
    main()
