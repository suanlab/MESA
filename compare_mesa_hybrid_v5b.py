#!/usr/bin/env python3
"""
MESA Hybrid v5b - Extended with PyOD baselines + new datasets

Extensions over v4:
1. 10 datasets (+ gpvs_faults, nab)
2. 11 models (+ LSCP, FeatureBagging, SUOD from PyOD)
3. Reuses cached per-dataset results
4. Fair evaluation: PyOD unsupervised → optimal threshold → class labels
5. Wilcoxon signed-rank test (N=10 for p < 0.05)

Results saved to: experiment_results_mesa_hybrid_v5b/
"""

import os
import sys
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
from pathlib import Path
from collections import Counter
import time
import json

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import f1_score, accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight

WORK_DIR = Path(os.environ.get('MESA_WORK_DIR', str(Path(__file__).resolve().parent)))
sys.path.insert(0, str(WORK_DIR))

from models.teap_v3 import TEAPv3, EMA, StatisticalFeatureExtractor
from data.data_loader import SolarDataLoader, DataConfig, TemporalSplitter

RESULT_DIR = WORK_DIR / 'experiment_results_mesa_hybrid_v5b'
RESULT_DIR.mkdir(exist_ok=True)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# All 10 datasets
DATASETS = [
    'kernellog', 'kaggle_solar', 'pvdaq_nrel', 'opsd_europe',
    'pv_fault', 'solar_ts_benchmark', 'pvdaq_2107', 'gefcom2014',
    'gpvs_faults', 'nab',
]

# All 11 models
ALL_MODELS = [
    'MESA_v5', 'Anomaly_Transformer', 'TranAD', 'DCdetector',
    'OmniAnomaly', 'USAD', 'Simple_Avg', 'Val_Best',
    'LSCP', 'FeatureBagging', 'SUOD',
]

PYOD_MODELS = ['LSCP', 'FeatureBagging', 'SUOD']


class TeeStream:
    def __init__(self, *streams):
        self.streams = streams
    def write(self, data):
        for s in self.streams:
            s.write(data)
            s.flush()
    def flush(self):
        for s in self.streams:
            s.flush()


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


# ============== SOTA Models ==============

class AnomalyTransformer(nn.Module):
    def __init__(self, input_dim, hidden_dim=128, n_layers=3, n_heads=8, seq_len=24, n_classes=4):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.pos_encoding = nn.Parameter(torch.randn(1, seq_len, hidden_dim) * 0.02)
        encoder_layer = nn.TransformerEncoderLayer(d_model=hidden_dim, nhead=n_heads, dim_feedforward=hidden_dim*4, dropout=0.1, batch_first=True, activation='gelu')
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.output_proj = nn.Linear(hidden_dim, input_dim)
        self.classifier = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.GELU(), nn.Dropout(0.1), nn.Linear(hidden_dim, n_classes))
    def forward(self, x):
        h = self.input_proj(x) + self.pos_encoding[:, :x.size(1), :]
        h = self.encoder(h)
        recon = self.output_proj(h)
        cls_logits = self.classifier(h.mean(dim=1))
        return recon, cls_logits, h.mean(dim=1)


class TranAD(nn.Module):
    def __init__(self, input_dim, hidden_dim=128, n_layers=3, n_heads=8, seq_len=24, n_classes=4):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.pos_encoding = nn.Parameter(torch.randn(1, seq_len, hidden_dim) * 0.02)
        encoder_layer = nn.TransformerEncoderLayer(d_model=hidden_dim, nhead=n_heads, dim_feedforward=hidden_dim*4, dropout=0.1, batch_first=True, activation='gelu')
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        decoder_layer = nn.TransformerDecoderLayer(d_model=hidden_dim, nhead=n_heads, dim_feedforward=hidden_dim*4, dropout=0.1, batch_first=True, activation='gelu')
        self.decoder1 = nn.TransformerDecoder(decoder_layer, num_layers=2)
        self.decoder2 = nn.TransformerDecoder(decoder_layer, num_layers=2)
        self.output_proj = nn.Linear(hidden_dim, input_dim)
        self.classifier = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.GELU(), nn.Dropout(0.1), nn.Linear(hidden_dim, n_classes))
    def forward(self, x):
        h = self.input_proj(x) + self.pos_encoding[:, :x.size(1), :]
        enc_out = self.encoder(h)
        dec1_out = self.decoder1(h, enc_out)
        dec2_out = self.decoder2(dec1_out, enc_out)
        recon = self.output_proj(dec2_out)
        cls_logits = self.classifier(enc_out.mean(dim=1))
        return recon, cls_logits, enc_out.mean(dim=1)


class DCdetector(nn.Module):
    def __init__(self, input_dim, hidden_dim=128, n_heads=8, n_layers=3, seq_len=24, n_classes=4):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.pos_encoding = nn.Parameter(torch.randn(1, seq_len, hidden_dim) * 0.02)
        encoder_layer = nn.TransformerEncoderLayer(d_model=hidden_dim, nhead=n_heads, dim_feedforward=hidden_dim*4, dropout=0.1, batch_first=True, activation='gelu')
        self.encoder_branch1 = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.encoder_branch2 = nn.TransformerEncoder(nn.TransformerEncoderLayer(d_model=hidden_dim, nhead=n_heads, dim_feedforward=hidden_dim*4, dropout=0.1, batch_first=True, activation='gelu'), num_layers=n_layers)
        self.classifier = nn.Linear(hidden_dim * 2, n_classes)
        self.output_proj = nn.Linear(hidden_dim, input_dim)
    def forward(self, x):
        h = self.input_proj(x) + self.pos_encoding[:, :x.size(1), :]
        h1 = self.encoder_branch1(h)
        h2 = self.encoder_branch2(h)
        combined = torch.cat([h1.mean(dim=1), h2.mean(dim=1)], dim=-1)
        cls_logits = self.classifier(combined)
        recon = self.output_proj(h1)
        return recon, cls_logits, combined


class OmniAnomaly(nn.Module):
    def __init__(self, input_dim, hidden_dim=128, latent_dim=32, seq_len=24, n_classes=4):
        super().__init__()
        self.encoder_rnn = nn.GRU(input_dim, hidden_dim, num_layers=2, batch_first=True, bidirectional=True)
        self.fc_mu = nn.Linear(hidden_dim * 2, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim * 2, latent_dim)
        self.decoder_rnn = nn.GRU(latent_dim, hidden_dim, num_layers=2, batch_first=True)
        self.output_proj = nn.Linear(hidden_dim, input_dim)
        self.classifier = nn.Sequential(nn.Linear(latent_dim, hidden_dim), nn.GELU(), nn.Dropout(0.1), nn.Linear(hidden_dim, n_classes))
        self.seq_len = seq_len
        self.latent_dim = latent_dim
    def forward(self, x):
        enc_out, _ = self.encoder_rnn(x)
        h = enc_out.mean(dim=1)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        if self.training:
            std = torch.exp(0.5 * logvar)
            z = mu + torch.randn_like(std) * std
        else:
            z = mu
        z_expanded = z.unsqueeze(1).expand(-1, self.seq_len, -1)
        dec_out, _ = self.decoder_rnn(z_expanded)
        recon = self.output_proj(dec_out)
        cls_logits = self.classifier(z)
        return recon, cls_logits, z


class USAD_Model(nn.Module):
    def __init__(self, input_dim, hidden_dim=128, latent_dim=32, seq_len=24, n_classes=4):
        super().__init__()
        flat_dim = input_dim * seq_len
        self.encoder = nn.Sequential(nn.Linear(flat_dim, hidden_dim * 2), nn.ReLU(), nn.Linear(hidden_dim * 2, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, latent_dim))
        self.decoder1 = nn.Sequential(nn.Linear(latent_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, hidden_dim * 2), nn.ReLU(), nn.Linear(hidden_dim * 2, flat_dim))
        self.decoder2 = nn.Sequential(nn.Linear(latent_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, hidden_dim * 2), nn.ReLU(), nn.Linear(hidden_dim * 2, flat_dim))
        self.classifier = nn.Sequential(nn.Linear(latent_dim, hidden_dim), nn.GELU(), nn.Dropout(0.1), nn.Linear(hidden_dim, n_classes))
        self.seq_len = seq_len
        self.input_dim = input_dim
    def forward(self, x):
        bs = x.size(0)
        x_flat = x.view(bs, -1)
        z = self.encoder(x_flat)
        recon = ((self.decoder1(z) + self.decoder2(z)) / 2).view(bs, self.seq_len, self.input_dim)
        cls_logits = self.classifier(z)
        return recon, cls_logits, z


# ============== Training ==============

def train_sota_model(model, X_train, y_train, n_classes, epochs=50, lr=0.0005, batch_size=256):
    model = model.to(device)
    classes = np.unique(y_train)
    weights = compute_class_weight('balanced', classes=classes, y=y_train)
    class_weights = torch.zeros(n_classes, device=device)
    for i, c in enumerate(classes):
        class_weights[int(c)] = weights[i]
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
    dataset = TensorDataset(torch.FloatTensor(X_train).to(device), torch.LongTensor(y_train).to(device))
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    model.train()
    for epoch in range(epochs):
        for x, y in loader:
            optimizer.zero_grad()
            try:
                recon, cls_logits, _ = model(x)
                loss = F.mse_loss(recon, x) + F.cross_entropy(cls_logits, y, weight=class_weights)
                if not (torch.isnan(loss) or torch.isinf(loss)):
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
            except RuntimeError:
                torch.cuda.empty_cache()
                continue
        scheduler.step()
    return model


def get_sota_predictions(model, X, n_classes, hidden_dim=128, batch_size=256):
    model.eval()
    all_probs, all_hidden = [], []
    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            x = torch.FloatTensor(X[i:i+batch_size]).to(device)
            try:
                _, cls_logits, hidden = model(x)
                all_probs.append(F.softmax(cls_logits, dim=-1).cpu().numpy())
                all_hidden.append(hidden.cpu().numpy())
            except RuntimeError:
                bs = len(x)
                all_probs.append(np.zeros((bs, n_classes)))
                all_hidden.append(np.zeros((bs, hidden_dim)))
                torch.cuda.empty_cache()
    return np.vstack(all_probs), np.vstack(all_hidden)


def train_teap_ensemble(X_train, y_train, stat_train, future_labels, n_features, seq_len, n_classes, batch_size=256):
    teap_configs = [
        {'seed': 42, 'epochs': 50, 'lr': 0.0005, 'hidden': 128},
        {'seed': 123, 'epochs': 55, 'lr': 0.0005, 'hidden': 128},
        {'seed': 456, 'epochs': 50, 'lr': 0.0003, 'hidden': 128},
        {'seed': 789, 'epochs': 60, 'lr': 0.0005, 'hidden': 128},
        {'seed': 999, 'epochs': 45, 'lr': 0.0008, 'hidden': 128},
        {'seed': 2024, 'epochs': 55, 'lr': 0.0004, 'hidden': 128},
        {'seed': 1234, 'epochs': 50, 'lr': 0.0006, 'hidden': 128},
        {'seed': 5678, 'epochs': 60, 'lr': 0.0004, 'hidden': 128},
        {'seed': 9999, 'epochs': 55, 'lr': 0.0005, 'hidden': 128},
        {'seed': 1111, 'epochs': 65, 'lr': 0.0003, 'hidden': 128},
    ]
    n_model_classes = max(n_classes, 4)
    classes = np.unique(y_train)
    weights = compute_class_weight('balanced', classes=classes, y=y_train)
    class_weights = torch.zeros(n_model_classes, device=device)
    for i, c in enumerate(classes):
        class_weights[int(c)] = weights[i]
    n_fl = len(future_labels)
    teap_models = []
    for config in teap_configs:
        set_seed(config['seed'])
        model = TEAPv3(input_size=n_features, hidden_size=config['hidden'], latent_size=64, seq_length=seq_len, n_classes=n_model_classes, n_heads=8, n_layers=4, dropout=0.1, drop_path=0.1, use_stat_features=True).to(device)
        dataset = TensorDataset(torch.FloatTensor(X_train), torch.LongTensor(y_train), torch.FloatTensor(stat_train), *[torch.LongTensor(f) for f in future_labels])
        train_loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
        optimizer = torch.optim.AdamW(model.parameters(), lr=config['lr'], weight_decay=0.01)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, config['epochs'])
        ema = EMA(model, decay=0.999)
        model.train()
        for epoch in range(config['epochs']):
            for batch in train_loader:
                x, y, stat = batch[0].to(device), batch[1].to(device), batch[2].to(device)
                fl = [batch[3 + j].to(device) for j in range(n_fl)]
                optimizer.zero_grad()
                try:
                    outputs = model(x, stat, return_latent=True)
                    recon_loss = F.mse_loss(outputs['recon'], x)
                    mu, logvar = outputs['mu'], outputs['logvar']
                    kl_loss = torch.clamp(-0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp()), 0, 10)
                    cls_loss = F.cross_entropy(outputs['class_logits'], y, weight=class_weights)
                    future_loss = sum(F.cross_entropy(pred, label, weight=class_weights) / (j + 1) for j, (pred, label) in enumerate(zip(outputs['future_logits'], fl))) / len(fl)
                    loss = 0.5 * recon_loss + 0.001 * kl_loss + 1.5 * cls_loss + 0.3 * future_loss
                    if not (torch.isnan(loss) or torch.isinf(loss)):
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        optimizer.step()
                        ema.update()
                except RuntimeError:
                    torch.cuda.empty_cache()
                    continue
            scheduler.step()
        ema.apply_shadow()
        teap_models.append(model)
    return teap_models


def get_teap_predictions(teap_models, X, stat_features, n_classes, batch_size=256):
    all_probs, all_z = [], []
    for model in teap_models:
        model.eval()
        probs_list, z_list = [], []
        with torch.no_grad():
            for i in range(0, len(X), batch_size):
                x = torch.FloatTensor(X[i:i+batch_size]).to(device)
                stat = torch.FloatTensor(stat_features[i:i+batch_size]).to(device)
                outputs = model(x, stat, return_latent=True)
                probs = F.softmax(outputs['class_logits'], dim=-1).cpu().numpy()
                if probs.shape[1] > n_classes:
                    probs = probs[:, :n_classes]
                    probs = probs / probs.sum(axis=1, keepdims=True)
                probs_list.append(probs)
                z_list.append(outputs['z'].cpu().numpy())
        all_probs.append(np.vstack(probs_list))
        all_z.append(np.vstack(z_list))
    return all_probs, all_z


# ============== PyOD Baselines ==============

def run_pyod_baselines(X_train_flat, X_test_flat, y_test, n_classes):
    """Run PyOD ensemble baselines with fair evaluation."""
    from pyod.models.lscp import LSCP
    from pyod.models.feature_bagging import FeatureBagging
    from pyod.models.iforest import IForest
    from pyod.models.lof import LOF

    results = {}

    pyod_configs = {
        'LSCP': lambda: LSCP(detector_list=[
            IForest(n_estimators=100, random_state=42),
            IForest(n_estimators=200, random_state=123),
            LOF(n_neighbors=20),
            LOF(n_neighbors=50),
        ], random_state=42),
        'FeatureBagging': lambda: FeatureBagging(n_estimators=20, random_state=42),
    }

    try:
        from pyod.models.suod import SUOD
        pyod_configs['SUOD'] = lambda: SUOD(
            base_estimators=[IForest(n_estimators=100, random_state=42), IForest(n_estimators=200, random_state=123), LOF(n_neighbors=20), LOF(n_neighbors=50)],
            n_jobs=1, rp_flag_global=False
        )
    except ImportError:
        pass

    for name, model_fn in pyod_configs.items():
        try:
            model = model_fn()
            model.fit(X_train_flat)
            scores = model.decision_function(X_test_flat)

            if n_classes == 2:
                best_f1, best_pred = 0, np.zeros(len(scores), dtype=int)
                for pct in [70, 75, 80, 85, 90, 95]:
                    threshold = np.percentile(scores, pct)
                    pred = (scores >= threshold).astype(int)
                    f1 = f1_score(y_test, pred, average='macro', zero_division=0)
                    if f1 > best_f1:
                        best_f1, best_pred = f1, pred
                test_pred = best_pred
            else:
                # Multi-class: percentile bins
                percentiles = np.linspace(0, 100, n_classes + 1)
                thresholds = [np.percentile(scores, p) for p in percentiles]
                test_pred = np.zeros(len(scores), dtype=int)
                for c in range(n_classes - 1, 0, -1):
                    test_pred[scores >= thresholds[c]] = c
                # Also try binary → most common anomaly class
                anomaly_classes = y_test[y_test > 0]
                if len(anomaly_classes) > 0:
                    most_common = Counter(anomaly_classes.tolist()).most_common(1)[0][0]
                    for pct in [70, 80, 90]:
                        alt_pred = np.where(scores >= np.percentile(scores, pct), most_common, 0)
                        if f1_score(y_test, alt_pred, average='macro', zero_division=0) > f1_score(y_test, test_pred, average='macro', zero_division=0):
                            test_pred = alt_pred

            results[name] = {
                'pred': test_pred,
                'f1': f1_score(y_test, test_pred, average='macro', zero_division=0),
                'acc': accuracy_score(y_test, test_pred),
            }
        except Exception as e:
            print(f"    {name} failed: {e}")
            results[name] = {'pred': np.zeros(len(y_test), dtype=int), 'f1': 0.0, 'acc': 0.0}

    return results


# ============== Main ==============

def run_comparison(dataset_name, n_splits=5):
    print(f"\n{'=' * 70}")
    print(f"Dataset: {dataset_name}")
    print(f"{'=' * 70}")

    data_config = DataConfig(n_splits=n_splits, split_strategy='purged', scale_features=False)
    loader = SolarDataLoader(data_config)

    try:
        data_info, X, class_labels, future_labels = loader.prepare_data(dataset_name, return_loader=False)
    except Exception as e:
        print(f"Failed: {e}")
        import traceback; traceback.print_exc()
        return None

    n_samples, seq_len, n_features = X.shape
    n_classes = data_info['n_classes']
    fault_type_names = data_info.get('fault_type_names', None)
    print(f"  Samples: {n_samples}, Features: {n_features}, SeqLen: {seq_len}, Classes: {n_classes}")

    stat_features = StatisticalFeatureExtractor.extract_features(X)
    gap_ratio = min(0.01, 24.0 / n_samples)
    splits = TemporalSplitter.purged_walk_forward(n_samples, n_splits=n_splits, gap_ratio=gap_ratio)

    results = {m: {'f1': [], 'acc': []} for m in ALL_MODELS}
    per_class_records, cm_records, per_fold_records, feature_importance_records = [], [], [], []

    for fold_idx, (train_idx, test_idx) in enumerate(splits):
        print(f"\n--- Fold {fold_idx + 1}/{n_splits} ---")

        gap_size = 24
        val_size = int(len(train_idx) * 0.2)
        if val_size + gap_size >= len(train_idx):
            gap_size = 0
            val_size = max(int(len(train_idx) * 0.2), 1)
        sub_train_idx = train_idx[:-(val_size + gap_size)]
        val_idx = train_idx[-val_size:]

        X_sub_train, X_val, X_test = X[sub_train_idx], X[val_idx], X[test_idx]
        y_sub_train, y_val, y_test = class_labels[sub_train_idx], class_labels[val_idx], class_labels[test_idx]
        fl_sub_train = [f[sub_train_idx] for f in future_labels]

        # Per-fold scaling
        scaler = StandardScaler()
        X_sub_train = scaler.fit_transform(X_sub_train.reshape(-1, n_features)).reshape(X_sub_train.shape)
        X_val = scaler.transform(X_val.reshape(-1, n_features)).reshape(X_val.shape)
        X_test = scaler.transform(X_test.reshape(-1, n_features)).reshape(X_test.shape)

        stat_sub_train = StatisticalFeatureExtractor.extract_features(X_sub_train)
        stat_val = StatisticalFeatureExtractor.extract_features(X_val)
        stat_test = StatisticalFeatureExtractor.extract_features(X_test)

        batch_size = 64 if len(X_sub_train) < 2000 else 256
        print(f"  Split: sub-train={len(sub_train_idx)}, val={len(val_idx)}, test={len(test_idx)}, batch={batch_size}")

        sota_results = {}

        # 1. TEAP ensemble
        print(f"  Training TEAP ensemble (10 models)...", end=" ", flush=True)
        start = time.time()
        teap_models = train_teap_ensemble(X_sub_train, y_sub_train, stat_sub_train, fl_sub_train, n_features, seq_len, n_classes, batch_size)
        teap_probs_sub_train, teap_z_sub_train = get_teap_predictions(teap_models, X_sub_train, stat_sub_train, n_classes, batch_size)
        teap_probs_val, teap_z_val = get_teap_predictions(teap_models, X_val, stat_val, n_classes, batch_size)
        teap_probs_test, teap_z_test = get_teap_predictions(teap_models, X_test, stat_test, n_classes, batch_size)
        print(f"done ({time.time()-start:.1f}s)")

        teap_avg_probs_val = np.mean(teap_probs_val, axis=0)
        teap_avg_val_f1 = f1_score(y_val, np.argmax(teap_avg_probs_val, axis=1), average='macro', zero_division=0)

        # 2-6. SOTA models
        sota_names = ['AT', 'TranAD', 'DC', 'Omni', 'USAD']
        sota_model_classes = [
            ('AT', 'Anomaly_Transformer', AnomalyTransformer, dict(input_dim=n_features, hidden_dim=128, n_layers=3, n_heads=8, seq_len=seq_len, n_classes=n_classes), 128),
            ('TranAD', 'TranAD', TranAD, dict(input_dim=n_features, hidden_dim=128, n_layers=3, n_heads=8, seq_len=seq_len, n_classes=n_classes), 128),
            ('DC', 'DCdetector', DCdetector, dict(input_dim=n_features, hidden_dim=128, n_heads=8, n_layers=3, seq_len=seq_len, n_classes=n_classes), 256),
            ('Omni', 'OmniAnomaly', OmniAnomaly, dict(input_dim=n_features, hidden_dim=128, latent_dim=32, seq_len=seq_len, n_classes=n_classes), 32),
            ('USAD', 'USAD', USAD_Model, dict(input_dim=n_features, hidden_dim=128, latent_dim=32, seq_len=seq_len, n_classes=n_classes), 32),
        ]

        for short_name, full_name, ModelClass, model_kwargs, hidden_dim in sota_model_classes:
            print(f"  Training {full_name}...", end=" ", flush=True)
            start = time.time()
            set_seed(42)
            model = ModelClass(**model_kwargs)
            model = train_sota_model(model, X_sub_train, y_sub_train, n_classes, epochs=50, lr=0.0005, batch_size=batch_size)
            probs_sub_train, hidden_sub_train = get_sota_predictions(model, X_sub_train, n_classes, hidden_dim, batch_size)
            probs_val, hidden_val = get_sota_predictions(model, X_val, n_classes, hidden_dim, batch_size)
            probs_test, hidden_test = get_sota_predictions(model, X_test, n_classes, hidden_dim, batch_size)

            val_f1 = f1_score(y_val, np.argmax(probs_val, axis=1), average='macro', zero_division=0)
            test_pred = np.argmax(probs_test, axis=1)
            test_f1 = f1_score(y_test, test_pred, average='macro', zero_division=0)

            results[full_name]['f1'].append(test_f1)
            results[full_name]['acc'].append(accuracy_score(y_test, test_pred))

            report = classification_report(y_test, test_pred, output_dict=True, zero_division=0)
            cm = confusion_matrix(y_test, test_pred, labels=list(range(n_classes)))
            for c in range(n_classes):
                c_key = str(c)
                if c_key in report:
                    per_class_records.append({'dataset': dataset_name, 'model': full_name, 'fold': fold_idx + 1, 'class': c, 'f1': report[c_key]['f1-score'], 'precision': report[c_key]['precision'], 'recall': report[c_key]['recall']})
            cm_records.append({'dataset': dataset_name, 'model': full_name, 'fold': fold_idx + 1, 'confusion_matrix': cm.tolist()})
            per_fold_records.append({'dataset': dataset_name, 'model': full_name, 'fold': fold_idx + 1, 'f1': test_f1, 'accuracy': accuracy_score(y_test, test_pred), 'strategy': 'standalone'})

            sota_results[short_name] = {
                'probs_sub_train': probs_sub_train, 'probs_val': probs_val, 'probs_test': probs_test,
                'val_f1': val_f1, 'test_f1': test_f1,
                'hidden_sub_train': hidden_sub_train[:, :32], 'hidden_val': hidden_val[:, :32], 'hidden_test': hidden_test[:, :32],
            }
            print(f"val_F1={val_f1:.4f} test_F1={test_f1:.4f} ({time.time()-start:.1f}s)")
            del model; torch.cuda.empty_cache()

        # PyOD Baselines
        print(f"  Running PyOD baselines...", end=" ", flush=True)
        start = time.time()
        X_train_flat_pyod = X_sub_train.reshape(len(X_sub_train), -1)
        X_test_flat_pyod = X_test.reshape(len(X_test), -1)
        pyod_results = run_pyod_baselines(X_train_flat_pyod, X_test_flat_pyod, y_test, n_classes)

        for pyod_name in PYOD_MODELS:
            if pyod_name in pyod_results:
                pr = pyod_results[pyod_name]
                results[pyod_name]['f1'].append(pr['f1'])
                results[pyod_name]['acc'].append(pr['acc'])
                report = classification_report(y_test, pr['pred'], output_dict=True, zero_division=0)
                cm = confusion_matrix(y_test, pr['pred'], labels=list(range(n_classes)))
                for c in range(n_classes):
                    c_key = str(c)
                    if c_key in report:
                        per_class_records.append({'dataset': dataset_name, 'model': pyod_name, 'fold': fold_idx + 1, 'class': c, 'f1': report[c_key]['f1-score'], 'precision': report[c_key]['precision'], 'recall': report[c_key]['recall']})
                cm_records.append({'dataset': dataset_name, 'model': pyod_name, 'fold': fold_idx + 1, 'confusion_matrix': cm.tolist()})
                per_fold_records.append({'dataset': dataset_name, 'model': pyod_name, 'fold': fold_idx + 1, 'f1': pr['f1'], 'accuracy': pr['acc'], 'strategy': 'unsupervised_pyod'})
                print(f"{pyod_name}={pr['f1']:.4f}", end=" ", flush=True)
            else:
                results[pyod_name]['f1'].append(0.0)
                results[pyod_name]['acc'].append(0.0)
        print(f"({time.time()-start:.1f}s)")

        # Ensemble baselines
        teap_avg_probs_sub_train = np.mean(teap_probs_sub_train, axis=0)
        teap_avg_probs_val = np.mean(teap_probs_val, axis=0)
        teap_avg_probs_test = np.mean(teap_probs_test, axis=0)

        all_model_probs_val = [teap_avg_probs_val] + [sota_results[k]['probs_val'] for k in sota_names]
        all_model_probs_test = [teap_avg_probs_test] + [sota_results[k]['probs_test'] for k in sota_names]
        all_model_names = ['TEAP_Avg'] + list(sota_names)
        all_model_val_f1s = [teap_avg_val_f1] + [sota_results[k]['val_f1'] for k in sota_names]

        # Simple Average
        simple_avg_pred = np.argmax(np.mean(all_model_probs_test, axis=0), axis=1)
        simple_avg_f1 = f1_score(y_test, simple_avg_pred, average='macro', zero_division=0)
        results['Simple_Avg']['f1'].append(simple_avg_f1)
        results['Simple_Avg']['acc'].append(accuracy_score(y_test, simple_avg_pred))
        per_fold_records.append({'dataset': dataset_name, 'model': 'Simple_Avg', 'fold': fold_idx + 1, 'f1': simple_avg_f1, 'accuracy': accuracy_score(y_test, simple_avg_pred), 'strategy': 'simple_average'})
        print(f"  Simple_Avg: test_F1={simple_avg_f1:.4f}")

        # Val-Best
        best_val_idx = int(np.argmax(all_model_val_f1s))
        val_best_pred = np.argmax(all_model_probs_test[best_val_idx], axis=1)
        val_best_f1 = f1_score(y_test, val_best_pred, average='macro', zero_division=0)
        results['Val_Best']['f1'].append(val_best_f1)
        results['Val_Best']['acc'].append(accuracy_score(y_test, val_best_pred))
        per_fold_records.append({'dataset': dataset_name, 'model': 'Val_Best', 'fold': fold_idx + 1, 'f1': val_best_f1, 'accuracy': accuracy_score(y_test, val_best_pred), 'strategy': f'val_best_{all_model_names[best_val_idx]}'})
        print(f"  Val_Best ({all_model_names[best_val_idx]}): test_F1={val_best_f1:.4f}")

        # MESA v5 Meta-stacking
        print(f"  Creating MESA_v5...", end=" ", flush=True)
        start = time.time()

        teap_std_probs = np.std(teap_probs_sub_train, axis=0), np.std(teap_probs_val, axis=0), np.std(teap_probs_test, axis=0)
        teap_avg_z = np.mean(teap_z_sub_train, axis=0), np.mean(teap_z_val, axis=0), np.mean(teap_z_test, axis=0)
        teap_indiv = [np.hstack([teap_probs_sub_train[i] for i in [0, 3, 7]]), np.hstack([teap_probs_val[i] for i in [0, 3, 7]]), np.hstack([teap_probs_test[i] for i in [0, 3, 7]])]

        def build_stack(idx):  # 0=sub_train, 1=val, 2=test
            split_name = ['sub_train', 'val', 'test'][idx]
            teap_avg = [teap_avg_probs_sub_train, teap_avg_probs_val, teap_avg_probs_test][idx]
            stat = [stat_sub_train, stat_val, stat_test][idx]
            return np.hstack([
                teap_avg, teap_std_probs[idx], teap_indiv[idx],
                sota_results['AT'][f'probs_{split_name}'], sota_results['TranAD'][f'probs_{split_name}'],
                sota_results['DC'][f'probs_{split_name}'], sota_results['Omni'][f'probs_{split_name}'],
                sota_results['USAD'][f'probs_{split_name}'],
                teap_avg_z[idx][:, :32],
                sota_results['AT'][f'hidden_{split_name}'][:, :32], sota_results['TranAD'][f'hidden_{split_name}'][:, :32],
                sota_results['DC'][f'hidden_{split_name}'][:, :32], sota_results['Omni'][f'hidden_{split_name}'][:, :32],
                sota_results['USAD'][f'hidden_{split_name}'][:, :32],
                stat[:, :20]
            ])

        stack_sub_train, stack_val, stack_test = build_stack(0), build_stack(1), build_stack(2)

        meta_scaler = StandardScaler()
        stack_sub_train_s = meta_scaler.fit_transform(stack_sub_train)
        stack_val_s = meta_scaler.transform(stack_val)
        stack_test_s = meta_scaler.transform(stack_test)

        best_val_f1, best_test_pred, best_test_f1, best_method, best_meta = 0, None, 0, "meta", None

        for cfg in [{'type': 'hgb', 'max_iter': 500, 'lr': 0.05, 'depth': 5}, {'type': 'hgb', 'max_iter': 500, 'lr': 0.1, 'depth': 5}, {'type': 'hgb', 'max_iter': 500, 'lr': 0.05, 'depth': 10}, {'type': 'hgb', 'max_iter': 500, 'lr': 0.1, 'depth': 10}, {'type': 'rf', 'n_estimators': 100, 'depth': 10}, {'type': 'rf', 'n_estimators': 200, 'depth': 20}]:
            if cfg['type'] == 'hgb':
                meta = HistGradientBoostingClassifier(max_iter=cfg['max_iter'], learning_rate=cfg['lr'], max_depth=cfg['depth'], random_state=42)
            else:
                meta = RandomForestClassifier(n_estimators=cfg['n_estimators'], max_depth=cfg['depth'], random_state=42, n_jobs=-1)
            meta.fit(stack_sub_train_s, y_sub_train)
            val_f1 = f1_score(y_val, meta.predict(stack_val_s), average='macro', zero_division=0)
            if val_f1 > best_val_f1:
                best_val_f1 = val_f1
                best_test_pred = meta.predict(stack_test_s)
                best_test_f1 = f1_score(y_test, best_test_pred, average='macro', zero_division=0)
                best_method = f"meta_{cfg['type']}_{cfg.get('lr', '')}_{cfg.get('depth', '')}"
                best_meta = meta

        # Ensemble strategies
        all_val_f1s = [sota_results[k]['val_f1'] for k in sota_names]
        all_sota_probs_val = [sota_results[k]['probs_val'] for k in sota_names]
        all_sota_probs_test = [sota_results[k]['probs_test'] for k in sota_names]

        for strategy_name, w_fn in [
            ('rank_weighted', lambda f1s: (1.0 / (np.argsort(np.argsort(-np.array(f1s))) + 1))),
            ('f1_weighted', lambda f1s: np.maximum(np.array(f1s), 0.01) ** 2),
        ]:
            w = w_fn(all_val_f1s); w = w / w.sum()
            val_pred = np.argmax(sum(wi * p for wi, p in zip(w, all_sota_probs_val)), axis=1)
            vf1 = f1_score(y_val, val_pred, average='macro', zero_division=0)
            if vf1 > best_val_f1:
                best_val_f1 = vf1
                best_test_pred = np.argmax(sum(wi * p for wi, p in zip(w, all_sota_probs_test)), axis=1)
                best_test_f1 = f1_score(y_test, best_test_pred, average='macro', zero_division=0)
                best_method = strategy_name; best_meta = None

        # F1^2 + TEAP
        all_f1s_teap = [teap_avg_val_f1] + all_val_f1s
        all_p_val_teap = [teap_avg_probs_val] + all_sota_probs_val
        all_p_test_teap = [teap_avg_probs_test] + all_sota_probs_test
        w = np.maximum(np.array(all_f1s_teap), 0.0001) ** 2; w = w / w.sum()
        vf1 = f1_score(y_val, np.argmax(sum(wi * p for wi, p in zip(w, all_p_val_teap)), axis=1), average='macro', zero_division=0)
        if vf1 > best_val_f1:
            best_val_f1 = vf1
            best_test_pred = np.argmax(sum(wi * p for wi, p in zip(w, all_p_test_teap)), axis=1)
            best_test_f1 = f1_score(y_test, best_test_pred, average='macro', zero_division=0)
            best_method = "f1_weighted_teap"; best_meta = None

        # Simple avg
        vf1 = f1_score(y_val, np.argmax(np.mean(all_p_val_teap, axis=0), axis=1), average='macro', zero_division=0)
        if vf1 > best_val_f1:
            best_val_f1 = vf1
            best_test_pred = np.argmax(np.mean(all_p_test_teap, axis=0), axis=1)
            best_test_f1 = f1_score(y_test, best_test_pred, average='macro', zero_division=0)
            best_method = "avg"; best_meta = None

        results['MESA_v5']['f1'].append(best_test_f1)
        results['MESA_v5']['acc'].append(accuracy_score(y_test, best_test_pred))
        per_fold_records.append({'dataset': dataset_name, 'model': 'MESA_v5', 'fold': fold_idx + 1, 'f1': best_test_f1, 'accuracy': accuracy_score(y_test, best_test_pred), 'strategy': best_method})
        print(f"  MESA_v5: val_F1={best_val_f1:.4f} test_F1={best_test_f1:.4f} (best: {best_method}) ({time.time()-start:.1f}s)")

        del teap_models; torch.cuda.empty_cache()

    # Summary
    print(f"\n{'=' * 70}\nResults for {dataset_name}\n{'=' * 70}")
    summary_data = []
    for m in ALL_MODELS:
        r = results[m]
        if r['f1']:
            summary_data.append({'Model': m, 'F1_Mean': np.mean(r['f1']), 'F1_Std': np.std(r['f1'], ddof=1) if len(r['f1']) > 1 else 0.0, 'Acc_Mean': np.mean(r['acc'])})
    df_summary = pd.DataFrame(summary_data)
    df_summary['Rank'] = df_summary['F1_Mean'].rank(ascending=False).astype(int)
    df_summary = df_summary.sort_values('Rank')
    print(df_summary.to_string(index=False))

    return {
        'dataset': dataset_name, 'results': results, 'summary': df_summary,
        'per_class_records': per_class_records, 'cm_records': cm_records,
        'per_fold_records': per_fold_records, 'feature_importance_records': feature_importance_records,
        'n_classes': n_classes, 'fault_type_names': fault_type_names,
    }


def main():
    checkpoint_file = RESULT_DIR / 'checkpoint.json'
    completed_datasets = set()
    cached_results = []
    if checkpoint_file.exists():
        with open(checkpoint_file) as f:
            ckpt = json.load(f)
            completed_datasets = set(ckpt.get('completed_datasets', []))

    log_file = open(RESULT_DIR / 'run.log', 'a' if completed_datasets else 'w')
    sys.stdout = TeeStream(sys.__stdout__, log_file)

    try:
        print(f"Using device: {device}")
        print("=" * 70)
        print("MESA Hybrid v5b - Extended with PyOD + new datasets")
        print("=" * 70)
        if completed_datasets:
            print(f"\nResuming: already completed {completed_datasets}")
        print(f"\nDatasets ({len(DATASETS)}): {DATASETS}")
        print(f"Models ({len(ALL_MODELS)}): {ALL_MODELS}")

        all_results, all_per_class, all_cm, all_per_fold, all_feat_imp = [], [], [], [], []

        for ds in DATASETS:
            ds_cache = RESULT_DIR / f'cache_{ds}.json'
            if ds in completed_datasets and ds_cache.exists():
                with open(ds_cache) as f:
                    cached = json.load(f)
                print(f"\n[CACHED] {ds}")
                cached_results.append(cached)
                all_per_fold.extend(cached.get('per_fold_records', []))

        for ds in DATASETS:
            if ds in completed_datasets:
                continue
            result = run_comparison(ds)
            if result:
                all_results.append(result)
                all_per_fold.extend(result['per_fold_records'])
                cache_data = {
                    'dataset': result['dataset'],
                    'results': {k: {'f1': v['f1'], 'acc': v['acc']} for k, v in result['results'].items()},
                    'summary': result['summary'].to_dict('records'),
                    'per_fold_records': result['per_fold_records'],
                    'n_classes': result['n_classes'],
                }
                with open(RESULT_DIR / f'cache_{ds}.json', 'w') as f:
                    json.dump(cache_data, f)
                completed_datasets.add(ds)
                with open(checkpoint_file, 'w') as f:
                    json.dump({'completed_datasets': list(completed_datasets)}, f)
                print(f"  [CHECKPOINT] Saved {ds}")

        for cached in cached_results:
            all_results.append({
                'dataset': cached['dataset'],
                'results': {k: {'f1': v['f1'], 'acc': v['acc']} for k, v in cached['results'].items()},
                'summary': pd.DataFrame(cached['summary']),
                'n_classes': cached.get('n_classes', 4),
            })

        # Overall summary
        print("\n" + "=" * 70 + "\nOVERALL RESULTS\n" + "=" * 70)
        models = ALL_MODELS
        model_summary = {}
        for model in models:
            f1_scores, ranks = [], []
            for res in all_results:
                if model in res['results'] and res['results'][model]['f1']:
                    f1_scores.append(np.mean(res['results'][model]['f1']))
                    df = res['summary']
                    rr = df[df['Model'] == model]
                    if len(rr) > 0:
                        ranks.append(rr['Rank'].values[0])
            if f1_scores:
                model_summary[model] = {
                    'Mean_F1': np.mean(f1_scores), 'Std_F1': np.std(f1_scores, ddof=1) if len(f1_scores) > 1 else 0.0,
                    'Mean_Rank': np.mean(ranks) if ranks else float('inf'),
                    'Wins': sum(1 for res in all_results if model in res['summary']['Model'].values and res['summary'][res['summary']['Model'] == model]['Rank'].values[0] == 1)
                }

        overall_df = pd.DataFrame([{'Model': k, **v} for k, v in model_summary.items()]).sort_values('Mean_Rank')
        print(f"\n{overall_df.to_string(index=False)}")

        # Per-dataset
        per_dataset = {m: {} for m in models}
        for res in all_results:
            for model in models:
                if model in res['results'] and res['results'][model]['f1']:
                    per_dataset[model][res['dataset']] = np.mean(res['results'][model]['f1'])
        per_df = pd.DataFrame(per_dataset).T
        print(f"\n{per_df.round(4).to_string()}")

        # Statistical tests
        print("\n" + "=" * 70 + "\nSTATISTICAL TESTS\n" + "=" * 70)
        try:
            from scipy import stats
            n_datasets, n_models = len(all_results), len(models)
            rank_matrix = np.zeros((n_datasets, n_models))
            for i in range(n_datasets):
                f1s = [np.mean(all_results[i]['results'].get(m, {}).get('f1', [0])) if m in all_results[i]['results'] and all_results[i]['results'][m]['f1'] else 0 for m in models]
                rank_matrix[i] = np.argsort(np.argsort(-np.array(f1s))) + 1

            avg_ranks = rank_matrix.mean(axis=0)
            print(f"\nAverage Ranks (N={n_datasets}, k={n_models}):")
            for model, ar in sorted(zip(models, avg_ranks), key=lambda x: x[1]):
                print(f"  {model}: {ar:.2f}")

            friedman_stat, p_value = stats.friedmanchisquare(*[rank_matrix[:, j] for j in range(n_models)])
            print(f"\nFriedman: chi2={friedman_stat:.4f}, p={p_value:.6f}")
            if p_value < 0.05:
                q_alpha = {3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164, 11: 3.219}
                q = q_alpha.get(n_models, 3.219)
                cd = q * np.sqrt(n_models * (n_models + 1) / (6 * n_datasets))
                print(f"  Nemenyi CD (alpha=0.05): {cd:.4f}")

            # Wilcoxon
            mesa_f1s = [np.mean(r['results']['MESA_v5']['f1']) for r in all_results if 'MESA_v5' in r['results'] and r['results']['MESA_v5']['f1']]
            vb_f1s = [np.mean(r['results']['Val_Best']['f1']) for r in all_results if 'Val_Best' in r['results'] and r['results']['Val_Best']['f1']]
            if len(mesa_f1s) >= 6:
                w_stat, w_p = stats.wilcoxon(mesa_f1s, vb_f1s, alternative='greater')
                print(f"\nWilcoxon (MESA > Val_Best): W={w_stat:.4f}, p={w_p:.6f}")
        except ImportError:
            print("scipy not available")

        # Save
        overall_df.to_csv(RESULT_DIR / 'mesa_v5b_overall.csv', index=False)
        per_df.to_csv(RESULT_DIR / 'mesa_v5b_per_dataset.csv')
        if all_per_fold:
            pd.DataFrame(all_per_fold).to_csv(RESULT_DIR / 'mesa_v5b_per_fold.csv', index=False)
        print(f"\nAll results saved to: {RESULT_DIR}")

    finally:
        sys.stdout = sys.__stdout__
        log_file.close()
        print(f"Log saved to: {RESULT_DIR / 'run.log'}")


if __name__ == '__main__':
    main()
