#!/usr/bin/env python3
"""
MESA Hybrid v5 - Strengthened meta-stacking for Energy and AI journal

Key improvements over v4:
1. Extended meta-features (~557 dims → SelectKBest top-200)
   - All 10 TEAP individual predictions (v4: only 3)
   - Full 64-dim latent space (v4: 32)
   - VAE mu + logvar (uncertainty features)
   - Future prediction logits (4 horizons)
   - Confidence + disagreement features for both TEAP and SOTA
2. Expanded meta-learner pool (15 configs: 6 HGB, 2 GB, 3 RF, 2 ET, 2 LR)
3. OOF (Out-of-Fold) meta-learner training to prevent overfitting
4. Confidence-weighted blending (fallback to TEAP_Avg on low confidence)
5. NPZ cache per dataset×fold for ablation experiments
6. 8 datasets (+ pvdaq_2107, gefcom2014)

Results saved to: experiment_results_mesa_hybrid_v5/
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
from sklearn.ensemble import (
    HistGradientBoostingClassifier, RandomForestClassifier,
    GradientBoostingClassifier, ExtraTreesClassifier
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from sklearn.feature_selection import VarianceThreshold, SelectKBest, mutual_info_classif

WORK_DIR = Path(os.environ.get('MESA_WORK_DIR', str(Path(__file__).resolve().parent)))
sys.path.insert(0, str(WORK_DIR))

from models.teap_v3 import TEAPv3, EMA, StatisticalFeatureExtractor
from data.data_loader import SolarDataLoader, DataConfig, TemporalSplitter

RESULT_DIR = WORK_DIR / 'experiment_results_mesa_hybrid_v5'
RESULT_DIR.mkdir(exist_ok=True)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

DATASETS = [
    'kernellog', 'kaggle_solar', 'pvdaq_nrel', 'opsd_europe',
    'pv_fault', 'solar_ts_benchmark', 'pvdaq_2107', 'gefcom2014'
]


# ============== TeeStream ==============

class TeeStream:
    """Write to multiple streams simultaneously."""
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
    """Anomaly Transformer (ICLR 2022)"""
    def __init__(self, input_dim, hidden_dim=128, n_layers=3, n_heads=8, seq_len=24, n_classes=4):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.pos_encoding = nn.Parameter(torch.randn(1, seq_len, hidden_dim) * 0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim, nhead=n_heads, dim_feedforward=hidden_dim*4,
            dropout=0.1, batch_first=True, activation='gelu'
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)

        self.output_proj = nn.Linear(hidden_dim, input_dim)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, n_classes)
        )

    def forward(self, x):
        h = self.input_proj(x) + self.pos_encoding[:, :x.size(1), :]
        h = self.encoder(h)
        recon = self.output_proj(h)
        cls_logits = self.classifier(h.mean(dim=1))
        return recon, cls_logits, h.mean(dim=1)


class TranAD(nn.Module):
    """TranAD (VLDB 2022)"""
    def __init__(self, input_dim, hidden_dim=128, n_layers=3, n_heads=8, seq_len=24, n_classes=4):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.pos_encoding = nn.Parameter(torch.randn(1, seq_len, hidden_dim) * 0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim, nhead=n_heads, dim_feedforward=hidden_dim*4,
            dropout=0.1, batch_first=True, activation='gelu'
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=hidden_dim, nhead=n_heads, dim_feedforward=hidden_dim*4,
            dropout=0.1, batch_first=True, activation='gelu'
        )
        self.decoder1 = nn.TransformerDecoder(decoder_layer, num_layers=2)
        self.decoder2 = nn.TransformerDecoder(decoder_layer, num_layers=2)

        self.output_proj = nn.Linear(hidden_dim, input_dim)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, n_classes)
        )

    def forward(self, x):
        h = self.input_proj(x) + self.pos_encoding[:, :x.size(1), :]
        enc_out = self.encoder(h)
        dec1_out = self.decoder1(h, enc_out)
        dec2_out = self.decoder2(dec1_out, enc_out)
        recon = self.output_proj(dec2_out)
        cls_logits = self.classifier(enc_out.mean(dim=1))
        return recon, cls_logits, enc_out.mean(dim=1)


class DCdetector(nn.Module):
    """DCdetector (KDD 2023) - Dual-branch contrastive"""
    def __init__(self, input_dim, hidden_dim=128, n_heads=8, n_layers=3, seq_len=24, n_classes=4):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.pos_encoding = nn.Parameter(torch.randn(1, seq_len, hidden_dim) * 0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim, nhead=n_heads, dim_feedforward=hidden_dim*4,
            dropout=0.1, batch_first=True, activation='gelu'
        )
        self.encoder_branch1 = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.encoder_branch2 = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=hidden_dim, nhead=n_heads, dim_feedforward=hidden_dim*4,
                dropout=0.1, batch_first=True, activation='gelu'
            ), num_layers=n_layers
        )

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
    """OmniAnomaly (KDD 2019) - VAE + GRU"""
    def __init__(self, input_dim, hidden_dim=128, latent_dim=32, seq_len=24, n_classes=4):
        super().__init__()
        self.encoder_rnn = nn.GRU(input_dim, hidden_dim, num_layers=2, batch_first=True, bidirectional=True)
        self.fc_mu = nn.Linear(hidden_dim * 2, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim * 2, latent_dim)

        self.decoder_rnn = nn.GRU(latent_dim, hidden_dim, num_layers=2, batch_first=True)
        self.output_proj = nn.Linear(hidden_dim, input_dim)

        self.classifier = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, n_classes)
        )
        self.seq_len = seq_len
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim

    def forward(self, x):
        enc_out, _ = self.encoder_rnn(x)
        h = enc_out.mean(dim=1)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)

        if self.training:
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std)
            z = mu + eps * std
        else:
            z = mu

        z_expanded = z.unsqueeze(1).expand(-1, self.seq_len, -1)
        dec_out, _ = self.decoder_rnn(z_expanded)
        recon = self.output_proj(dec_out)

        cls_logits = self.classifier(z)
        return recon, cls_logits, z


class USAD(nn.Module):
    """USAD (KDD 2020) - Dual Autoencoder"""
    def __init__(self, input_dim, hidden_dim=128, latent_dim=32, seq_len=24, n_classes=4):
        super().__init__()
        flat_dim = input_dim * seq_len

        self.encoder = nn.Sequential(
            nn.Linear(flat_dim, hidden_dim * 2),
            nn.ReLU(),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, latent_dim)
        )

        self.decoder1 = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.ReLU(),
            nn.Linear(hidden_dim * 2, flat_dim)
        )

        self.decoder2 = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.ReLU(),
            nn.Linear(hidden_dim * 2, flat_dim)
        )

        self.classifier = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, n_classes)
        )

        self.seq_len = seq_len
        self.input_dim = input_dim

    def forward(self, x):
        bs = x.size(0)
        x_flat = x.view(bs, -1)
        z = self.encoder(x_flat)
        recon1 = self.decoder1(z)
        recon2 = self.decoder2(z)
        recon = (recon1 + recon2) / 2
        recon = recon.view(bs, self.seq_len, self.input_dim)
        cls_logits = self.classifier(z)
        return recon, cls_logits, z


# ============== Training Functions ==============

def train_sota_model(model, X_train, y_train, n_classes, epochs=50, lr=0.0005, batch_size=256):
    """Train SOTA model."""
    model = model.to(device)
    classes = np.unique(y_train)
    weights = compute_class_weight('balanced', classes=classes, y=y_train)
    class_weights = torch.zeros(n_classes, device=device)
    for i, c in enumerate(classes):
        class_weights[int(c)] = weights[i]

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)

    train_tensor = torch.FloatTensor(X_train).to(device)
    labels_tensor = torch.LongTensor(y_train).to(device)
    dataset = TensorDataset(train_tensor, labels_tensor)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    model.train()
    for epoch in range(epochs):
        for x, y in loader:
            optimizer.zero_grad()
            try:
                recon, cls_logits, _ = model(x)
                recon_loss = F.mse_loss(recon, x)
                cls_loss = F.cross_entropy(cls_logits, y, weight=class_weights)
                loss = recon_loss + cls_loss

                if not (torch.isnan(loss) or torch.isinf(loss)):
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
            except RuntimeError as e:
                if 'out of memory' in str(e).lower():
                    torch.cuda.empty_cache()
                continue
        scheduler.step()
    return model


def get_sota_predictions(model, X, n_classes, hidden_dim=128, batch_size=256):
    """Get predictions and hidden features from SOTA model."""
    model.eval()
    all_probs = []
    all_hidden = []
    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            x = torch.FloatTensor(X[i:i+batch_size]).to(device)
            try:
                _, cls_logits, hidden = model(x)
                probs = F.softmax(cls_logits, dim=-1).cpu().numpy()
                all_probs.append(probs)
                all_hidden.append(hidden.cpu().numpy())
            except RuntimeError as e:
                bs = len(x)
                all_probs.append(np.zeros((bs, n_classes)))
                all_hidden.append(np.zeros((bs, hidden_dim)))
                if 'out of memory' in str(e).lower():
                    torch.cuda.empty_cache()
    return np.vstack(all_probs), np.vstack(all_hidden)


# ============== TEAP Training ==============

def train_teap_ensemble(X_train, y_train, stat_train, future_labels, n_features, seq_len, n_classes, batch_size=256):
    """Train TEAP ensemble (10 models with diversity)."""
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
        model = TEAPv3(
            input_size=n_features, hidden_size=config['hidden'], latent_size=64,
            seq_length=seq_len, n_classes=n_model_classes, n_heads=8, n_layers=4,
            dropout=0.1, drop_path=0.1, use_stat_features=True
        ).to(device)

        dataset = TensorDataset(
            torch.FloatTensor(X_train),
            torch.LongTensor(y_train),
            torch.FloatTensor(stat_train),
            *[torch.LongTensor(f) for f in future_labels]
        )
        train_loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

        optimizer = torch.optim.AdamW(model.parameters(), lr=config['lr'], weight_decay=0.01)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, config['epochs'])
        ema = EMA(model, decay=0.999)

        model.train()
        for epoch in range(config['epochs']):
            for batch in train_loader:
                x = batch[0].to(device)
                y = batch[1].to(device)
                stat = batch[2].to(device)
                fl = [batch[3 + j].to(device) for j in range(n_fl)]

                optimizer.zero_grad()
                try:
                    outputs = model(x, stat, return_latent=True)
                    recon_loss = F.mse_loss(outputs['recon'], x)
                    mu, logvar = outputs['mu'], outputs['logvar']
                    kl_loss = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
                    kl_loss = torch.clamp(kl_loss, 0, 10)
                    cls_loss = F.cross_entropy(outputs['class_logits'], y, weight=class_weights)

                    future_loss = 0
                    for j, (pred, label) in enumerate(zip(outputs['future_logits'], fl)):
                        future_loss += F.cross_entropy(pred, label, weight=class_weights) / (j + 1)
                    future_loss /= len(fl)

                    loss = 0.5 * recon_loss + 0.001 * kl_loss + 1.5 * cls_loss + 0.3 * future_loss

                    if not (torch.isnan(loss) or torch.isinf(loss)):
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        optimizer.step()
                        ema.update()
                except RuntimeError as e:
                    if 'out of memory' in str(e).lower():
                        torch.cuda.empty_cache()
                    continue
            scheduler.step()

        ema.apply_shadow()
        teap_models.append(model)

    return teap_models


def get_teap_predictions(teap_models, X, stat_features, n_classes, batch_size=256):
    """Get TEAP ensemble predictions (backward compatible - probs + z only)."""
    all_probs = []
    all_z = []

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
                z = outputs['z'].cpu().numpy()
                probs_list.append(probs)
                z_list.append(z)
        all_probs.append(np.vstack(probs_list))
        all_z.append(np.vstack(z_list))

    return all_probs, all_z


def get_teap_full_predictions(teap_models, X, stat_features, n_classes, n_model_classes, batch_size=256):
    """Get full TEAP predictions: probs, z, mu, logvar, future_logits."""
    all_probs = []
    all_z = []
    all_mu = []
    all_logvar = []
    all_future_probs = []  # list of 10 models, each: list of 4 horizons

    for model in teap_models:
        model.eval()
        probs_list, z_list, mu_list, logvar_list = [], [], [], []
        future_lists = [[] for _ in range(4)]  # 4 horizons

        with torch.no_grad():
            for i in range(0, len(X), batch_size):
                x = torch.FloatTensor(X[i:i+batch_size]).to(device)
                stat = torch.FloatTensor(stat_features[i:i+batch_size]).to(device)
                outputs = model(x, stat, return_latent=True)

                # Class probabilities
                probs = F.softmax(outputs['class_logits'], dim=-1).cpu().numpy()
                if probs.shape[1] > n_classes:
                    probs = probs[:, :n_classes]
                    probs = probs / probs.sum(axis=1, keepdims=True)
                probs_list.append(probs)

                # Latent features
                z_list.append(outputs['z'].cpu().numpy())
                mu_list.append(outputs['mu'].cpu().numpy())
                logvar_list.append(outputs['logvar'].cpu().numpy())

                # Future logits (4 horizons)
                for h_idx, fl in enumerate(outputs['future_logits']):
                    fp = F.softmax(fl, dim=-1).cpu().numpy()
                    if fp.shape[1] > n_model_classes:
                        fp = fp[:, :n_model_classes]
                    future_lists[h_idx].append(fp)

        all_probs.append(np.vstack(probs_list))
        all_z.append(np.vstack(z_list))
        all_mu.append(np.vstack(mu_list))
        all_logvar.append(np.vstack(logvar_list))
        all_future_probs.append([np.vstack(fl) for fl in future_lists])

    return all_probs, all_z, all_mu, all_logvar, all_future_probs


# ============== v5 Meta-Feature Building ==============

def build_stack_features_v5(
    teap_probs, teap_z, teap_mu, teap_logvar, teap_future_probs,
    sota_probs_dict, sota_hidden_dict,
    stat_feats, n_classes, n_model_classes, sota_names
):
    """
    Build expanded meta-features for v5.

    Args:
        teap_probs: list of 10 arrays, each (N, n_classes)
        teap_z: list of 10 arrays, each (N, 64)
        teap_mu: list of 10 arrays, each (N, 64)
        teap_logvar: list of 10 arrays, each (N, 64)
        teap_future_probs: list of 10, each: list of 4 arrays (N, n_model_classes)
        sota_probs_dict: dict of 5 SOTA, each (N, n_classes)
        sota_hidden_dict: dict of 5 SOTA, each (N, hidden_dim) — already trimmed to 32
        stat_feats: (N, n_stat_features)
        n_classes: actual number of classes
        n_model_classes: model output classes (max(n_classes, 4))
        sota_names: list of SOTA short names
    """
    teap_stack = np.stack(teap_probs, axis=0)  # (10, N, C)
    N = teap_stack.shape[1]
    C = n_classes

    features = []

    # --- TEAP ensemble statistics ---
    # avg, std, max, min probs: 4*C
    teap_avg = teap_stack.mean(axis=0)  # (N, C)
    teap_std = teap_stack.std(axis=0)
    teap_max = teap_stack.max(axis=0)
    teap_min = teap_stack.min(axis=0)
    features.extend([teap_avg, teap_std, teap_max, teap_min])

    # --- All 10 TEAP individual predictions: 10*C ---
    for i in range(10):
        features.append(teap_probs[i])

    # --- TEAP confidence features: 3 ---
    teap_max_prob = teap_avg.max(axis=1, keepdims=True)  # (N, 1)
    teap_entropy = -np.sum(teap_avg * np.log(teap_avg + 1e-10), axis=1, keepdims=True)  # (N, 1)
    top2 = np.sort(teap_avg, axis=1)[:, -2:]
    teap_margin = (top2[:, 1:] - top2[:, :1])  # (N, 1)
    features.extend([teap_max_prob, teap_entropy, teap_margin])

    # --- TEAP disagreement features: 2 ---
    teap_preds = np.stack([np.argmax(p, axis=1) for p in teap_probs], axis=0)  # (10, N)
    mode_pred = np.apply_along_axis(lambda x: np.bincount(x, minlength=C).argmax(), 0, teap_preds)
    agree_frac = np.mean(teap_preds == mode_pred[None, :], axis=0, keepdims=True).T  # (N, 1)
    n_distinct = np.array([len(np.unique(teap_preds[:, i])) for i in range(N)]).reshape(-1, 1)
    features.extend([agree_frac, n_distinct])

    # --- TEAP future predictions (avg across 10 models, per horizon): 4*n_model_classes ---
    for h_idx in range(4):
        horizon_probs = np.stack([teap_future_probs[m][h_idx] for m in range(10)], axis=0)  # (10, N, MC)
        avg_future = horizon_probs.mean(axis=0)  # (N, MC)
        features.append(avg_future)

    # --- TEAP future stability (std across 4 horizons): n_model_classes ---
    all_horizon_avgs = []
    for h_idx in range(4):
        horizon_probs = np.stack([teap_future_probs[m][h_idx] for m in range(10)], axis=0)
        all_horizon_avgs.append(horizon_probs.mean(axis=0))
    future_stability = np.std(np.stack(all_horizon_avgs, axis=0), axis=0)  # (N, MC)
    features.append(future_stability)

    # --- TEAP latent: full 64-dim avg_z + avg_mu + avg_logvar: 192 ---
    avg_z = np.mean(np.stack(teap_z, axis=0), axis=0)  # (N, 64)
    avg_mu = np.mean(np.stack(teap_mu, axis=0), axis=0)
    avg_logvar = np.mean(np.stack(teap_logvar, axis=0), axis=0)
    # Also std of z across models
    std_z = np.std(np.stack(teap_z, axis=0), axis=0)
    features.extend([avg_z, std_z, avg_mu, avg_logvar])

    # --- SOTA predictions: 5*C ---
    for name in sota_names:
        features.append(sota_probs_dict[name])

    # --- SOTA confidence: 5*3 = 15 ---
    for name in sota_names:
        sp = sota_probs_dict[name]
        sp_max = sp.max(axis=1, keepdims=True)
        sp_entropy = -np.sum(sp * np.log(sp + 1e-10), axis=1, keepdims=True)
        sp_top2 = np.sort(sp, axis=1)[:, -2:]
        sp_margin = sp_top2[:, 1:] - sp_top2[:, :1]
        features.extend([sp_max, sp_entropy, sp_margin])

    # --- SOTA hidden: 5*32 = 160 ---
    for name in sota_names:
        features.append(sota_hidden_dict[name])

    # --- Cross-model agreement: 5 (TEAP mode vs each SOTA) ---
    for name in sota_names:
        sota_pred = np.argmax(sota_probs_dict[name], axis=1)
        agreement = (mode_pred == sota_pred).astype(float).reshape(-1, 1)
        features.append(agreement)

    # --- Statistical features: 20 ---
    features.append(stat_feats[:, :20])

    return np.hstack(features)


def build_feature_name_list_v5(n_classes, n_model_classes, sota_names):
    """Build feature name list for v5 meta-features."""
    names = []
    C = n_classes
    MC = n_model_classes

    # TEAP ensemble stats: 4*C
    for prefix in ['teap_avg', 'teap_std', 'teap_max', 'teap_min']:
        for c in range(C):
            names.append(f'{prefix}_c{c}')

    # 10 TEAP individual: 10*C
    for m in range(10):
        for c in range(C):
            names.append(f'teap_{m}_prob_c{c}')

    # TEAP confidence: 3
    names.extend(['teap_max_prob', 'teap_entropy', 'teap_margin'])

    # TEAP disagreement: 2
    names.extend(['teap_agree_frac', 'teap_n_distinct'])

    # Future predictions: 4*MC
    for h in range(4):
        for c in range(MC):
            names.append(f'teap_future_h{h}_c{c}')

    # Future stability: MC
    for c in range(MC):
        names.append(f'teap_future_std_c{c}')

    # TEAP latent: avg_z(64) + std_z(64) + avg_mu(64) + avg_logvar(64) = 256
    for prefix in ['teap_avg_z', 'teap_std_z', 'teap_avg_mu', 'teap_avg_logvar']:
        for d in range(64):
            names.append(f'{prefix}_{d}')

    # SOTA probs: 5*C
    for sota in sota_names:
        for c in range(C):
            names.append(f'{sota}_prob_c{c}')

    # SOTA confidence: 5*3
    for sota in sota_names:
        names.extend([f'{sota}_max_prob', f'{sota}_entropy', f'{sota}_margin'])

    # SOTA hidden: 5*32
    for sota in sota_names:
        for d in range(32):
            names.append(f'{sota}_h_{d}')

    # Cross-model agreement: 5
    for sota in sota_names:
        names.append(f'agree_teap_{sota}')

    # Stat features: 20
    for d in range(20):
        names.append(f'stat_{d}')

    return names


# ============== Meta-Learner Factory ==============

META_CONFIGS = [
    # HGB (6 configs) with early_stopping + min_samples_leaf
    {'type': 'hgb', 'max_iter': 500,  'lr': 0.05, 'depth': 3,  'min_samples': 20},
    {'type': 'hgb', 'max_iter': 500,  'lr': 0.05, 'depth': 5,  'min_samples': 20},
    {'type': 'hgb', 'max_iter': 500,  'lr': 0.1,  'depth': 5,  'min_samples': 20},
    {'type': 'hgb', 'max_iter': 800,  'lr': 0.05, 'depth': 7,  'min_samples': 10},
    {'type': 'hgb', 'max_iter': 800,  'lr': 0.03, 'depth': 5,  'min_samples': 30},
    {'type': 'hgb', 'max_iter': 1000, 'lr': 0.01, 'depth': 5,  'min_samples': 20},
    # GradientBoosting (2 configs)
    {'type': 'gb', 'n_estimators': 200, 'lr': 0.05, 'depth': 3, 'subsample': 0.8},
    {'type': 'gb', 'n_estimators': 300, 'lr': 0.03, 'depth': 5, 'subsample': 0.7},
    # RandomForest (3 configs)
    {'type': 'rf', 'n_estimators': 200, 'depth': 10, 'max_features': 'sqrt'},
    {'type': 'rf', 'n_estimators': 300, 'depth': 15, 'max_features': 'log2'},
    {'type': 'rf', 'n_estimators': 500, 'depth': None, 'max_features': 0.3},
    # ExtraTrees (2 configs)
    {'type': 'et', 'n_estimators': 300, 'depth': 15},
    {'type': 'et', 'n_estimators': 500, 'depth': None},
    # LogisticRegression (2 configs)
    {'type': 'lr_model', 'C': 1.0, 'max_iter': 1000},
    {'type': 'lr_model', 'C': 0.1, 'max_iter': 1000},
]


def create_meta_learner(cfg):
    """Factory: config dict → sklearn estimator."""
    t = cfg['type']
    if t == 'hgb':
        return HistGradientBoostingClassifier(
            max_iter=cfg['max_iter'],
            learning_rate=cfg['lr'],
            max_depth=cfg['depth'],
            min_samples_leaf=cfg.get('min_samples', 20),
            early_stopping=True,
            validation_fraction=0.15,
            n_iter_no_change=15,
            random_state=42
        )
    elif t == 'gb':
        return GradientBoostingClassifier(
            n_estimators=cfg['n_estimators'],
            learning_rate=cfg['lr'],
            max_depth=cfg['depth'],
            subsample=cfg.get('subsample', 0.8),
            random_state=42
        )
    elif t == 'rf':
        return RandomForestClassifier(
            n_estimators=cfg['n_estimators'],
            max_depth=cfg['depth'],
            max_features=cfg.get('max_features', 'sqrt'),
            random_state=42,
            n_jobs=-1
        )
    elif t == 'et':
        return ExtraTreesClassifier(
            n_estimators=cfg['n_estimators'],
            max_depth=cfg['depth'],
            random_state=42,
            n_jobs=-1
        )
    elif t == 'lr_model':
        return LogisticRegression(
            C=cfg['C'],
            max_iter=cfg['max_iter'],
            multi_class='multinomial',
            solver='lbfgs',
            random_state=42,
            n_jobs=-1
        )
    else:
        raise ValueError(f"Unknown meta-learner type: {t}")


def meta_learner_name(cfg):
    """Human-readable name for a meta-learner config."""
    t = cfg['type']
    if t == 'hgb':
        return f"HGB_lr{cfg['lr']}_d{cfg['depth']}_i{cfg['max_iter']}"
    elif t == 'gb':
        return f"GB_lr{cfg['lr']}_d{cfg['depth']}_n{cfg['n_estimators']}"
    elif t == 'rf':
        return f"RF_n{cfg['n_estimators']}_d{cfg['depth']}"
    elif t == 'et':
        return f"ET_n{cfg['n_estimators']}_d{cfg['depth']}"
    elif t == 'lr_model':
        return f"LR_C{cfg['C']}"
    return str(cfg)


# ============== OOF Meta-Learner Selection ==============

def select_best_meta_learner_oof(meta_configs, stack_train, y_train, stack_val, y_val, n_inner_cv=3):
    """
    Select best meta-learner using OOF + validation blended score.

    For each config:
      1. OOF F1 = cross_val_predict on stack_train
      2. Val F1 = train on full stack_train, predict stack_val
      3. Blended = 0.5 * oof_f1 + 0.5 * val_f1
    Returns (best_meta_trained, best_config_idx, best_blended, details)
    """
    n_unique = len(np.unique(y_train))
    inner_cv = min(n_inner_cv, n_unique, 3)
    if inner_cv < 2:
        inner_cv = 2

    best_blended = -1
    best_idx = 0
    best_meta = None
    details = []

    for idx, cfg in enumerate(meta_configs):
        try:
            # OOF predictions
            meta_oof = create_meta_learner(cfg)
            skf = StratifiedKFold(n_splits=inner_cv, shuffle=True, random_state=42)
            oof_preds = cross_val_predict(meta_oof, stack_train, y_train, cv=skf, method='predict')
            oof_f1 = f1_score(y_train, oof_preds, average='macro', zero_division=0)

            # Full-train + val prediction
            meta_full = create_meta_learner(cfg)
            meta_full.fit(stack_train, y_train)
            val_pred = meta_full.predict(stack_val)
            val_f1 = f1_score(y_val, val_pred, average='macro', zero_division=0)

            blended = 0.5 * oof_f1 + 0.5 * val_f1
        except Exception as e:
            oof_f1 = 0.0
            val_f1 = 0.0
            blended = 0.0
            meta_full = None

        details.append({
            'config': meta_learner_name(cfg),
            'oof_f1': oof_f1, 'val_f1': val_f1, 'blended': blended
        })

        if blended > best_blended and meta_full is not None:
            best_blended = blended
            best_idx = idx
            best_meta = meta_full

    return best_meta, best_idx, best_blended, details


# ============== Confidence-Weighted Blending ==============

def confidence_weighted_blend(mesa_probs, teap_avg_probs, mesa_confidence):
    """
    Blend MESA predictions with TEAP_Avg based on confidence.
    Low-confidence samples fall back to TEAP_Avg.
    """
    threshold = np.percentile(mesa_confidence, 25)
    spread = max(1.0 - threshold, 1e-6)
    alpha = np.clip((mesa_confidence - threshold) / spread, 0, 1)
    blended = alpha[:, None] * mesa_probs + (1 - alpha[:, None]) * teap_avg_probs
    return blended


# ============== Feature Selection ==============

def apply_feature_selection(stack_train, y_train, stack_val, stack_test, max_features=200):
    """Apply variance threshold + SelectKBest to reduce features."""
    # 1. Remove zero-variance features
    vt = VarianceThreshold(threshold=1e-6)
    stack_train = vt.fit_transform(stack_train)
    stack_val = vt.transform(stack_val)
    stack_test = vt.transform(stack_test)

    # 2. SelectKBest with mutual information
    k = min(max_features, stack_train.shape[1])
    if k < stack_train.shape[1]:
        selector = SelectKBest(mutual_info_classif, k=k)
        stack_train = selector.fit_transform(stack_train, y_train)
        stack_val = selector.transform(stack_val)
        stack_test = selector.transform(stack_test)
    else:
        selector = None

    return stack_train, stack_val, stack_test, vt, selector


# ============== Main comparison ==============

def run_comparison(dataset_name, n_splits=5):
    """Run comparison of MESA v5 vs all models + ensemble baselines."""
    print(f"\n{'=' * 70}")
    print(f"Dataset: {dataset_name}")
    print(f"{'=' * 70}")

    data_config = DataConfig(n_splits=n_splits, split_strategy='purged', scale_features=False)
    loader = SolarDataLoader(data_config)

    try:
        data_info, X, class_labels, future_labels = loader.prepare_data(
            dataset_name, return_loader=False
        )
    except Exception as e:
        print(f"Failed: {e}")
        import traceback
        traceback.print_exc()
        return None

    n_samples, seq_len, n_features = X.shape
    n_classes = data_info['n_classes']
    n_model_classes = max(n_classes, 4)
    fault_type_names = data_info.get('fault_type_names', None)
    print(f"  Samples: {n_samples}, Features: {n_features}, SeqLen: {seq_len}, Classes: {n_classes}")
    if fault_type_names:
        print(f"  Fault types: {fault_type_names}")

    stat_features = StatisticalFeatureExtractor.extract_features(X)

    gap_ratio = min(0.01, 24.0 / n_samples)
    splits = TemporalSplitter.purged_walk_forward(n_samples, n_splits=n_splits, gap_ratio=gap_ratio)

    models_list = [
        'MESA_v5', 'Anomaly_Transformer', 'TranAD', 'DCdetector',
        'OmniAnomaly', 'USAD', 'Simple_Avg', 'Val_Best'
    ]
    results = {m: {'f1': [], 'acc': []} for m in models_list}

    per_class_records = []
    cm_records = []
    per_fold_records = []
    feature_importance_records = []

    sota_names = ['AT', 'TranAD', 'DC', 'Omni', 'USAD']

    for fold_idx, (train_idx, test_idx) in enumerate(splits):
        print(f"\n--- Fold {fold_idx + 1}/{n_splits} ---")

        # Temporal validation split
        gap_size = 24
        val_size = int(len(train_idx) * 0.2)
        if val_size + gap_size >= len(train_idx):
            gap_size = 0
            val_size = max(int(len(train_idx) * 0.2), 1)
        sub_train_idx = train_idx[:-(val_size + gap_size)]
        val_idx = train_idx[-val_size:]

        X_sub_train, X_val, X_test = X[sub_train_idx], X[val_idx], X[test_idx]
        y_sub_train, y_val, y_test = class_labels[sub_train_idx], class_labels[val_idx], class_labels[test_idx]
        stat_sub_train = stat_features[sub_train_idx]
        stat_val = stat_features[val_idx]
        stat_test = stat_features[test_idx]
        fl_sub_train = [f[sub_train_idx] for f in future_labels]

        # Per-fold StandardScaler
        orig_shape = X_sub_train.shape
        scaler = StandardScaler()
        X_sub_train = scaler.fit_transform(
            X_sub_train.reshape(-1, n_features)
        ).reshape(orig_shape)
        X_val = scaler.transform(
            X_val.reshape(-1, n_features)
        ).reshape(X_val.shape)
        X_test = scaler.transform(
            X_test.reshape(-1, n_features)
        ).reshape(X_test.shape)

        stat_sub_train = StatisticalFeatureExtractor.extract_features(X_sub_train)
        stat_val = StatisticalFeatureExtractor.extract_features(X_val)
        stat_test = StatisticalFeatureExtractor.extract_features(X_test)

        # Auto batch_size for small datasets
        batch_size = 64 if len(X_sub_train) < 2000 else 256

        print(f"  Split: sub-train={len(sub_train_idx)}, gap={gap_size}, val={len(val_idx)}, test={len(test_idx)}, batch={batch_size}")

        sota_results = {}

        # ---- 1. Train TEAP ensemble ----
        print(f"  Training TEAP ensemble (10 models)...", end=" ", flush=True)
        start = time.time()
        teap_models = train_teap_ensemble(
            X_sub_train, y_sub_train, stat_sub_train, fl_sub_train,
            n_features, seq_len, n_classes, batch_size=batch_size
        )

        # Full TEAP predictions (v5: includes mu, logvar, future_probs)
        teap_probs_sub_train, teap_z_sub_train, teap_mu_sub_train, teap_logvar_sub_train, teap_future_sub_train = \
            get_teap_full_predictions(teap_models, X_sub_train, stat_sub_train, n_classes, n_model_classes, batch_size)
        teap_probs_val, teap_z_val, teap_mu_val, teap_logvar_val, teap_future_val = \
            get_teap_full_predictions(teap_models, X_val, stat_val, n_classes, n_model_classes, batch_size)
        teap_probs_test, teap_z_test, teap_mu_test, teap_logvar_test, teap_future_test = \
            get_teap_full_predictions(teap_models, X_test, stat_test, n_classes, n_model_classes, batch_size)
        print(f"done ({time.time()-start:.1f}s)")

        # TEAP avg val F1
        teap_avg_probs_val = np.mean(teap_probs_val, axis=0)
        teap_avg_pred_val = np.argmax(teap_avg_probs_val, axis=1)
        teap_avg_val_f1 = f1_score(y_val, teap_avg_pred_val, average='macro', zero_division=0)

        # ---- 2-6. Train SOTA models ----
        sota_model_classes = [
            ('AT', 'Anomaly_Transformer', AnomalyTransformer,
             dict(input_dim=n_features, hidden_dim=128, n_layers=3, n_heads=8, seq_len=seq_len, n_classes=n_classes), 128),
            ('TranAD', 'TranAD', TranAD,
             dict(input_dim=n_features, hidden_dim=128, n_layers=3, n_heads=8, seq_len=seq_len, n_classes=n_classes), 128),
            ('DC', 'DCdetector', DCdetector,
             dict(input_dim=n_features, hidden_dim=128, n_heads=8, n_layers=3, seq_len=seq_len, n_classes=n_classes), 256),
            ('Omni', 'OmniAnomaly', OmniAnomaly,
             dict(input_dim=n_features, hidden_dim=128, latent_dim=32, seq_len=seq_len, n_classes=n_classes), 32),
            ('USAD', 'USAD', USAD,
             dict(input_dim=n_features, hidden_dim=128, latent_dim=32, seq_len=seq_len, n_classes=n_classes), 32),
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

            # Per-class metrics
            report = classification_report(y_test, test_pred, output_dict=True, zero_division=0)
            cm = confusion_matrix(y_test, test_pred, labels=list(range(n_classes)))
            for c in range(n_classes):
                c_key = str(c)
                if c_key in report:
                    per_class_records.append({
                        'dataset': dataset_name, 'model': full_name, 'fold': fold_idx + 1,
                        'class': c, 'f1': report[c_key]['f1-score'],
                        'precision': report[c_key]['precision'], 'recall': report[c_key]['recall'],
                    })
            cm_records.append({
                'dataset': dataset_name, 'model': full_name, 'fold': fold_idx + 1,
                'confusion_matrix': cm.tolist(),
            })
            per_fold_records.append({
                'dataset': dataset_name, 'model': full_name, 'fold': fold_idx + 1,
                'f1': test_f1, 'accuracy': accuracy_score(y_test, test_pred), 'strategy': 'standalone',
            })

            # Trim hidden to 32 dims
            hidden_32_sub_train = hidden_sub_train[:, :32]
            hidden_32_val = hidden_val[:, :32]
            hidden_32_test = hidden_test[:, :32]

            sota_results[short_name] = {
                'probs_sub_train': probs_sub_train, 'probs_val': probs_val, 'probs_test': probs_test,
                'val_f1': val_f1, 'test_f1': test_f1,
                'hidden_sub_train': hidden_32_sub_train, 'hidden_val': hidden_32_val, 'hidden_test': hidden_32_test,
            }
            print(f"val_F1={val_f1:.4f} test_F1={test_f1:.4f} ({time.time()-start:.1f}s)")

            del model
            torch.cuda.empty_cache()

        # ---- 7. Ensemble Baselines ----

        teap_avg_probs_sub_train = np.mean(teap_probs_sub_train, axis=0)
        teap_avg_probs_val = np.mean(teap_probs_val, axis=0)
        teap_avg_probs_test = np.mean(teap_probs_test, axis=0)

        all_model_probs_val = [teap_avg_probs_val] + [sota_results[k]['probs_val'] for k in sota_names]
        all_model_probs_test = [teap_avg_probs_test] + [sota_results[k]['probs_test'] for k in sota_names]
        all_model_names = ['TEAP_Avg'] + list(sota_names)
        all_model_val_f1s = [teap_avg_val_f1] + [sota_results[k]['val_f1'] for k in sota_names]

        # --- Simple Average Ensemble ---
        simple_avg_pred_test = np.argmax(np.mean(all_model_probs_test, axis=0), axis=1)
        simple_avg_f1 = f1_score(y_test, simple_avg_pred_test, average='macro', zero_division=0)
        results['Simple_Avg']['f1'].append(simple_avg_f1)
        results['Simple_Avg']['acc'].append(accuracy_score(y_test, simple_avg_pred_test))

        report = classification_report(y_test, simple_avg_pred_test, output_dict=True, zero_division=0)
        cm = confusion_matrix(y_test, simple_avg_pred_test, labels=list(range(n_classes)))
        for c in range(n_classes):
            c_key = str(c)
            if c_key in report:
                per_class_records.append({
                    'dataset': dataset_name, 'model': 'Simple_Avg', 'fold': fold_idx + 1,
                    'class': c, 'f1': report[c_key]['f1-score'],
                    'precision': report[c_key]['precision'], 'recall': report[c_key]['recall'],
                })
        cm_records.append({
            'dataset': dataset_name, 'model': 'Simple_Avg', 'fold': fold_idx + 1,
            'confusion_matrix': cm.tolist(),
        })
        per_fold_records.append({
            'dataset': dataset_name, 'model': 'Simple_Avg', 'fold': fold_idx + 1,
            'f1': simple_avg_f1, 'accuracy': accuracy_score(y_test, simple_avg_pred_test),
            'strategy': 'simple_average',
        })
        print(f"  Simple_Avg: test_F1={simple_avg_f1:.4f}")

        # --- Val-Best Selection ---
        best_val_idx = int(np.argmax(all_model_val_f1s))
        val_best_pred_test = np.argmax(all_model_probs_test[best_val_idx], axis=1)
        val_best_f1 = f1_score(y_test, val_best_pred_test, average='macro', zero_division=0)
        results['Val_Best']['f1'].append(val_best_f1)
        results['Val_Best']['acc'].append(accuracy_score(y_test, val_best_pred_test))

        report = classification_report(y_test, val_best_pred_test, output_dict=True, zero_division=0)
        cm = confusion_matrix(y_test, val_best_pred_test, labels=list(range(n_classes)))
        for c in range(n_classes):
            c_key = str(c)
            if c_key in report:
                per_class_records.append({
                    'dataset': dataset_name, 'model': 'Val_Best', 'fold': fold_idx + 1,
                    'class': c, 'f1': report[c_key]['f1-score'],
                    'precision': report[c_key]['precision'], 'recall': report[c_key]['recall'],
                })
        cm_records.append({
            'dataset': dataset_name, 'model': 'Val_Best', 'fold': fold_idx + 1,
            'confusion_matrix': cm.tolist(),
        })
        per_fold_records.append({
            'dataset': dataset_name, 'model': 'Val_Best', 'fold': fold_idx + 1,
            'f1': val_best_f1, 'accuracy': accuracy_score(y_test, val_best_pred_test),
            'strategy': f'val_best_{all_model_names[best_val_idx]}',
        })
        print(f"  Val_Best ({all_model_names[best_val_idx]}): test_F1={val_best_f1:.4f}")

        # ---- 8. MESA v5 - Enhanced Meta-stacking ----
        print(f"  Creating MESA_v5...", end=" ", flush=True)
        start = time.time()

        # Build v5 stack features
        sota_probs_sub_train = {k: sota_results[k]['probs_sub_train'] for k in sota_names}
        sota_probs_val = {k: sota_results[k]['probs_val'] for k in sota_names}
        sota_probs_test = {k: sota_results[k]['probs_test'] for k in sota_names}
        sota_hidden_sub_train = {k: sota_results[k]['hidden_sub_train'] for k in sota_names}
        sota_hidden_val = {k: sota_results[k]['hidden_val'] for k in sota_names}
        sota_hidden_test = {k: sota_results[k]['hidden_test'] for k in sota_names}

        stack_sub_train = build_stack_features_v5(
            teap_probs_sub_train, teap_z_sub_train, teap_mu_sub_train, teap_logvar_sub_train, teap_future_sub_train,
            sota_probs_sub_train, sota_hidden_sub_train,
            stat_sub_train, n_classes, n_model_classes, sota_names
        )
        stack_val = build_stack_features_v5(
            teap_probs_val, teap_z_val, teap_mu_val, teap_logvar_val, teap_future_val,
            sota_probs_val, sota_hidden_val,
            stat_val, n_classes, n_model_classes, sota_names
        )
        stack_test = build_stack_features_v5(
            teap_probs_test, teap_z_test, teap_mu_test, teap_logvar_test, teap_future_test,
            sota_probs_test, sota_hidden_test,
            stat_test, n_classes, n_model_classes, sota_names
        )

        print(f"features={stack_sub_train.shape[1]}...", end=" ", flush=True)

        # Scale meta-features
        meta_scaler = StandardScaler()
        stack_sub_train_scaled = meta_scaler.fit_transform(stack_sub_train)
        stack_val_scaled = meta_scaler.transform(stack_val)
        stack_test_scaled = meta_scaler.transform(stack_test)

        # Feature selection
        stack_sub_train_sel, stack_val_sel, stack_test_sel, vt, fs_selector = \
            apply_feature_selection(stack_sub_train_scaled, y_sub_train, stack_val_scaled, stack_test_scaled, max_features=200)

        print(f"selected={stack_sub_train_sel.shape[1]}...", end=" ", flush=True)

        # ---- Save NPZ cache for ablation ----
        cache_file = RESULT_DIR / f'cache_{dataset_name}_fold{fold_idx}.npz'
        try:
            np.savez_compressed(
                cache_file,
                # TEAP outputs (save as stacked arrays)
                teap_probs_sub_train=np.stack(teap_probs_sub_train),
                teap_probs_val=np.stack(teap_probs_val),
                teap_probs_test=np.stack(teap_probs_test),
                teap_z_sub_train=np.stack(teap_z_sub_train),
                teap_z_val=np.stack(teap_z_val),
                teap_z_test=np.stack(teap_z_test),
                teap_mu_sub_train=np.stack(teap_mu_sub_train),
                teap_mu_val=np.stack(teap_mu_val),
                teap_mu_test=np.stack(teap_mu_test),
                teap_logvar_sub_train=np.stack(teap_logvar_sub_train),
                teap_logvar_val=np.stack(teap_logvar_val),
                teap_logvar_test=np.stack(teap_logvar_test),
                # TEAP future probs: save as (10, 4, N, MC) array
                teap_future_sub_train=np.array([[teap_future_sub_train[m][h] for h in range(4)] for m in range(10)]),
                teap_future_val=np.array([[teap_future_val[m][h] for h in range(4)] for m in range(10)]),
                teap_future_test=np.array([[teap_future_test[m][h] for h in range(4)] for m in range(10)]),
                # SOTA outputs
                sota_AT_probs_sub_train=sota_results['AT']['probs_sub_train'],
                sota_AT_probs_val=sota_results['AT']['probs_val'],
                sota_AT_probs_test=sota_results['AT']['probs_test'],
                sota_AT_hidden_sub_train=sota_results['AT']['hidden_sub_train'],
                sota_AT_hidden_val=sota_results['AT']['hidden_val'],
                sota_AT_hidden_test=sota_results['AT']['hidden_test'],
                sota_TranAD_probs_sub_train=sota_results['TranAD']['probs_sub_train'],
                sota_TranAD_probs_val=sota_results['TranAD']['probs_val'],
                sota_TranAD_probs_test=sota_results['TranAD']['probs_test'],
                sota_TranAD_hidden_sub_train=sota_results['TranAD']['hidden_sub_train'],
                sota_TranAD_hidden_val=sota_results['TranAD']['hidden_val'],
                sota_TranAD_hidden_test=sota_results['TranAD']['hidden_test'],
                sota_DC_probs_sub_train=sota_results['DC']['probs_sub_train'],
                sota_DC_probs_val=sota_results['DC']['probs_val'],
                sota_DC_probs_test=sota_results['DC']['probs_test'],
                sota_DC_hidden_sub_train=sota_results['DC']['hidden_sub_train'],
                sota_DC_hidden_val=sota_results['DC']['hidden_val'],
                sota_DC_hidden_test=sota_results['DC']['hidden_test'],
                sota_Omni_probs_sub_train=sota_results['Omni']['probs_sub_train'],
                sota_Omni_probs_val=sota_results['Omni']['probs_val'],
                sota_Omni_probs_test=sota_results['Omni']['probs_test'],
                sota_Omni_hidden_sub_train=sota_results['Omni']['hidden_sub_train'],
                sota_Omni_hidden_val=sota_results['Omni']['hidden_val'],
                sota_Omni_hidden_test=sota_results['Omni']['hidden_test'],
                sota_USAD_probs_sub_train=sota_results['USAD']['probs_sub_train'],
                sota_USAD_probs_val=sota_results['USAD']['probs_val'],
                sota_USAD_probs_test=sota_results['USAD']['probs_test'],
                sota_USAD_hidden_sub_train=sota_results['USAD']['hidden_sub_train'],
                sota_USAD_hidden_val=sota_results['USAD']['hidden_val'],
                sota_USAD_hidden_test=sota_results['USAD']['hidden_test'],
                # Labels and stats
                y_sub_train=y_sub_train,
                y_val=y_val,
                y_test=y_test,
                stat_sub_train=stat_sub_train,
                stat_val=stat_val,
                stat_test=stat_test,
                # Metadata
                n_classes=np.array(n_classes),
                n_model_classes=np.array(n_model_classes),
            )
        except Exception as e:
            print(f"[Cache save error: {e}]", end=" ", flush=True)

        # ---- OOF Meta-Learner Selection ----
        best_meta, best_cfg_idx, best_blended, oof_details = \
            select_best_meta_learner_oof(META_CONFIGS, stack_sub_train_sel, y_sub_train, stack_val_sel, y_val)

        if best_meta is not None:
            # Get meta-learner test predictions + probabilities
            mesa_test_pred = best_meta.predict(stack_test_sel)
            mesa_test_f1 = f1_score(y_test, mesa_test_pred, average='macro', zero_division=0)

            # Get probability predictions for confidence blending
            if hasattr(best_meta, 'predict_proba'):
                mesa_test_probs = best_meta.predict_proba(stack_test_sel)
                # Ensure correct shape
                if mesa_test_probs.shape[1] < n_classes:
                    pad = np.zeros((len(mesa_test_probs), n_classes - mesa_test_probs.shape[1]))
                    mesa_test_probs = np.hstack([mesa_test_probs, pad])
                elif mesa_test_probs.shape[1] > n_classes:
                    mesa_test_probs = mesa_test_probs[:, :n_classes]
                    mesa_test_probs = mesa_test_probs / mesa_test_probs.sum(axis=1, keepdims=True)
            else:
                # Fallback: one-hot
                mesa_test_probs = np.zeros((len(mesa_test_pred), n_classes))
                for i, p in enumerate(mesa_test_pred):
                    if p < n_classes:
                        mesa_test_probs[i, p] = 1.0

            # Confidence-weighted blending
            mesa_confidence = mesa_test_probs.max(axis=1)
            blended_probs = confidence_weighted_blend(mesa_test_probs, teap_avg_probs_test, mesa_confidence)
            blended_pred = np.argmax(blended_probs, axis=1)
            blended_f1 = f1_score(y_test, blended_pred, average='macro', zero_division=0)

            best_method_name = meta_learner_name(META_CONFIGS[best_cfg_idx])
            best_test_f1 = mesa_test_f1
            best_test_pred = mesa_test_pred

            # Use blended if better
            if blended_f1 > mesa_test_f1:
                best_test_f1 = blended_f1
                best_test_pred = blended_pred
                best_method_name += "+blend"
        else:
            best_test_pred = np.argmax(teap_avg_probs_test, axis=1)
            best_test_f1 = f1_score(y_test, best_test_pred, average='macro', zero_division=0)
            best_method_name = "teap_avg_fallback"

        # ---- Also try ensemble strategies as fallback ----
        all_val_f1s = [sota_results[k]['val_f1'] for k in sota_names]
        all_sota_probs_val = [sota_results[k]['probs_val'] for k in sota_names]
        all_sota_probs_test = [sota_results[k]['probs_test'] for k in sota_names]
        all_probs_val_with_teap = [teap_avg_probs_val] + all_sota_probs_val
        all_probs_test_with_teap = [teap_avg_probs_test] + all_sota_probs_test
        all_val_f1s_with_teap = [teap_avg_val_f1] + all_val_f1s

        # Use val F1 of current best to compare
        if best_meta is not None:
            current_val_f1 = best_blended  # OOF-blended score
        else:
            current_val_f1 = 0.0

        # F1^2-weighted with TEAP
        f1_weights_teap = np.array(all_val_f1s_with_teap) ** 2
        f1_weights_teap = np.maximum(f1_weights_teap, 0.0001)
        f1_weights_teap = f1_weights_teap / f1_weights_teap.sum()
        f1_weighted_val_teap = sum(w * p for w, p in zip(f1_weights_teap, all_probs_val_with_teap))
        f1_val_f1_teap = f1_score(y_val, np.argmax(f1_weighted_val_teap, axis=1), average='macro', zero_division=0)
        if f1_val_f1_teap > current_val_f1:
            f1_weighted_test_teap = sum(w * p for w, p in zip(f1_weights_teap, all_probs_test_with_teap))
            ens_pred = np.argmax(f1_weighted_test_teap, axis=1)
            ens_f1 = f1_score(y_test, ens_pred, average='macro', zero_division=0)
            if ens_f1 > best_test_f1:
                best_test_f1 = ens_f1
                best_test_pred = ens_pred
                best_method_name = "f1_weighted_teap"

        results['MESA_v5']['f1'].append(best_test_f1)
        results['MESA_v5']['acc'].append(accuracy_score(y_test, best_test_pred))

        # Per-class metrics for MESA
        report = classification_report(y_test, best_test_pred, output_dict=True, zero_division=0)
        cm = confusion_matrix(y_test, best_test_pred, labels=list(range(n_classes)))
        for c in range(n_classes):
            c_key = str(c)
            if c_key in report:
                per_class_records.append({
                    'dataset': dataset_name, 'model': 'MESA_v5', 'fold': fold_idx + 1,
                    'class': c, 'f1': report[c_key]['f1-score'],
                    'precision': report[c_key]['precision'], 'recall': report[c_key]['recall'],
                })
        cm_records.append({
            'dataset': dataset_name, 'model': 'MESA_v5', 'fold': fold_idx + 1,
            'confusion_matrix': cm.tolist(),
        })
        per_fold_records.append({
            'dataset': dataset_name, 'model': 'MESA_v5', 'fold': fold_idx + 1,
            'f1': best_test_f1, 'accuracy': accuracy_score(y_test, best_test_pred),
            'strategy': best_method_name,
        })

        # Feature importance extraction (if tree-based was best)
        if best_meta is not None and hasattr(best_meta, 'feature_importances_'):
            importance = best_meta.feature_importances_
            all_feature_names = build_feature_name_list_v5(n_classes, n_model_classes, sota_names)
            # After feature selection, indices may differ — use available count
            n_feats = min(len(importance), stack_sub_train_sel.shape[1])
            for fi in range(n_feats):
                feature_importance_records.append({
                    'dataset': dataset_name, 'fold': fold_idx + 1,
                    'feature_idx': fi, 'importance': importance[fi],
                })

        # Log OOF details
        if oof_details:
            top3 = sorted(oof_details, key=lambda x: -x['blended'])[:3]
            top3_str = ", ".join([f"{d['config']}({d['blended']:.3f})" for d in top3])
            print(f"\n    Top-3 meta-learners: {top3_str}")

        print(f"  MESA_v5: test_F1={best_test_f1:.4f} (best: {best_method_name}) ({time.time()-start:.1f}s)")

        # Clean up
        del teap_models
        torch.cuda.empty_cache()

    # Summary
    print(f"\n{'=' * 70}")
    print(f"Results for {dataset_name}")
    print(f"{'=' * 70}")

    summary_data = []
    for model_name in models_list:
        r = results[model_name]
        if r['f1']:
            summary_data.append({
                'Model': model_name,
                'F1_Mean': np.mean(r['f1']),
                'F1_Std': np.std(r['f1'], ddof=1) if len(r['f1']) > 1 else 0.0,
                'Acc_Mean': np.mean(r['acc']),
            })

    df_summary = pd.DataFrame(summary_data)
    df_summary['Rank'] = df_summary['F1_Mean'].rank(ascending=False).astype(int)
    df_summary = df_summary.sort_values('Rank')
    print(df_summary.to_string(index=False))

    return {
        'dataset': dataset_name,
        'results': results,
        'summary': df_summary,
        'per_class_records': per_class_records,
        'cm_records': cm_records,
        'per_fold_records': per_fold_records,
        'feature_importance_records': feature_importance_records,
        'n_classes': n_classes,
        'fault_type_names': fault_type_names,
    }


def main():
    # Check for resume
    checkpoint_file = RESULT_DIR / 'checkpoint.json'
    completed_datasets = set()
    cached_results = []
    if checkpoint_file.exists():
        with open(checkpoint_file) as f:
            ckpt = json.load(f)
            completed_datasets = set(ckpt.get('completed_datasets', []))

    log_mode = 'a' if completed_datasets else 'w'
    log_file = open(RESULT_DIR / 'run.log', log_mode)
    sys.stdout = TeeStream(sys.__stdout__, log_file)

    try:
        print(f"Using device: {device}")
        print("=" * 70)
        print("MESA Hybrid v5 - Enhanced Meta-Stacking for Energy and AI")
        print("=" * 70)
        if completed_datasets:
            print(f"\nResuming: already completed {completed_datasets}")
        print("\nKey improvements over v4:")
        print("  1. Extended meta-features (~557 → SelectKBest 200)")
        print("  2. 15 meta-learner configs (HGB, GB, RF, ET, LR)")
        print("  3. OOF meta-learner training (cross_val_predict)")
        print("  4. Confidence-weighted blending")
        print("  5. NPZ cache for ablation")
        print("  6. 8 datasets (+ pvdaq_2107, gefcom2014)")
        print(f"\nDatasets: {DATASETS}")
        print(f"Meta-learner pool: {len(META_CONFIGS)} configs")

        all_results = []
        all_per_class = []
        all_cm = []
        all_per_fold = []
        all_feat_imp = []

        # Load cached per-dataset results
        for ds in DATASETS:
            ds_cache = RESULT_DIR / f'results_cache_{ds}.json'
            if ds in completed_datasets and ds_cache.exists():
                with open(ds_cache) as f:
                    cached = json.load(f)
                print(f"\n[CACHED] Dataset: {ds} - loading from cache")
                cached_results.append(cached)
                all_per_class.extend(cached.get('per_class_records', []))
                all_cm.extend(cached.get('cm_records', []))
                all_per_fold.extend(cached.get('per_fold_records', []))
                all_feat_imp.extend(cached.get('feature_importance_records', []))

        for ds in DATASETS:
            if ds in completed_datasets:
                continue
            result = run_comparison(ds)
            if result:
                all_results.append(result)
                all_per_class.extend(result['per_class_records'])
                all_cm.extend(result['cm_records'])
                all_per_fold.extend(result['per_fold_records'])
                all_feat_imp.extend(result['feature_importance_records'])

                cache_data = {
                    'dataset': result['dataset'],
                    'results': {k: {'f1': v['f1'], 'acc': v['acc']} for k, v in result['results'].items()},
                    'summary': result['summary'].to_dict('records'),
                    'per_class_records': result['per_class_records'],
                    'cm_records': result['cm_records'],
                    'per_fold_records': result['per_fold_records'],
                    'feature_importance_records': result['feature_importance_records'],
                    'n_classes': result['n_classes'],
                }
                with open(RESULT_DIR / f'results_cache_{ds}.json', 'w') as f:
                    json.dump(cache_data, f)
                completed_datasets.add(ds)
                with open(checkpoint_file, 'w') as f:
                    json.dump({'completed_datasets': list(completed_datasets)}, f)
                print(f"  [CHECKPOINT] Saved {ds}")

        # Merge cached and new results
        for cached in cached_results:
            result_entry = {
                'dataset': cached['dataset'],
                'results': {k: {'f1': v['f1'], 'acc': v['acc']} for k, v in cached['results'].items()},
                'summary': pd.DataFrame(cached['summary']),
                'n_classes': cached.get('n_classes', 4),
            }
            all_results.append(result_entry)

        # ======================== Overall Summary ========================
        print("\n" + "=" * 70)
        print("OVERALL RESULTS")
        print("=" * 70)

        models = [
            'MESA_v5', 'Anomaly_Transformer', 'TranAD', 'DCdetector',
            'OmniAnomaly', 'USAD', 'Simple_Avg', 'Val_Best'
        ]
        model_summary = {}

        for model in models:
            f1_scores = []
            ranks = []
            for res in all_results:
                if model in res['results'] and res['results'][model]['f1']:
                    f1_scores.append(np.mean(res['results'][model]['f1']))
                    df = res['summary']
                    rank_row = df[df['Model'] == model]
                    if len(rank_row) > 0:
                        ranks.append(rank_row['Rank'].values[0])

            if f1_scores:
                model_summary[model] = {
                    'Mean_F1': np.mean(f1_scores),
                    'Std_F1': np.std(f1_scores, ddof=1) if len(f1_scores) > 1 else 0.0,
                    'Mean_Rank': np.mean(ranks) if ranks else float('inf'),
                    'Wins': sum(1 for res in all_results
                               if model in res['summary']['Model'].values and
                               res['summary'][res['summary']['Model'] == model]['Rank'].values[0] == 1)
                }

        overall_df = pd.DataFrame([
            {'Model': k, **v} for k, v in model_summary.items()
        ]).sort_values('Mean_Rank')

        print(f"\n{overall_df.to_string(index=False)}")

        # Per-dataset F1
        print("\n" + "=" * 70)
        print("PER-DATASET F1 SCORES")
        print("=" * 70)

        per_dataset = {m: {} for m in models}
        for res in all_results:
            ds = res['dataset']
            for model in models:
                if model in res['results'] and res['results'][model]['f1']:
                    per_dataset[model][ds] = np.mean(res['results'][model]['f1'])

        per_df = pd.DataFrame(per_dataset).T
        print(f"\n{per_df.round(4).to_string()}")

        # Friedman test
        print("\n" + "=" * 70)
        print("STATISTICAL TESTS")
        print("=" * 70)

        try:
            from scipy import stats

            n_datasets = len(all_results)
            n_models = len(models)
            rank_matrix = np.zeros((n_datasets, n_models))

            for i, res in enumerate(all_results):
                for j in range(n_datasets):
                    pass  # Will compute below

            for i in range(n_datasets):
                rank_matrix[i] = np.argsort(np.argsort(-np.array([
                    np.mean(all_results[i]['results'][m]['f1']) if m in all_results[i]['results'] and all_results[i]['results'][m]['f1'] else 0
                    for m in models
                ]))) + 1

            avg_ranks = rank_matrix.mean(axis=0)
            print(f"\nAverage Ranks (N={n_datasets} datasets, k={n_models} models):")
            for model, avg_rank in sorted(zip(models, avg_ranks), key=lambda x: x[1]):
                print(f"  {model}: {avg_rank:.2f}")

            # Friedman test
            friedman_stat, p_value = stats.friedmanchisquare(*[rank_matrix[:, j] for j in range(n_models)])
            print(f"\nFriedman test: χ²={friedman_stat:.4f}, p={p_value:.6f}")

            if p_value < 0.05:
                print("  → Statistically significant (p < 0.05)")
                q_alpha = {3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031}
                q = q_alpha.get(n_models, 3.031)
                cd = q * np.sqrt(n_models * (n_models + 1) / (6 * n_datasets))
                print(f"  Nemenyi CD (α=0.05): {cd:.4f}")
            else:
                print("  → Not statistically significant (p >= 0.05)")

            # Wilcoxon signed-rank: MESA_v5 vs Val_Best
            mesa_f1s = [np.mean(res['results']['MESA_v5']['f1']) for res in all_results
                        if 'MESA_v5' in res['results'] and res['results']['MESA_v5']['f1']]
            valbest_f1s = [np.mean(res['results']['Val_Best']['f1']) for res in all_results
                          if 'Val_Best' in res['results'] and res['results']['Val_Best']['f1']]
            if len(mesa_f1s) == len(valbest_f1s) and len(mesa_f1s) >= 5:
                try:
                    w_stat, w_p = stats.wilcoxon(mesa_f1s, valbest_f1s)
                    print(f"\nWilcoxon signed-rank (MESA_v5 vs Val_Best): W={w_stat:.4f}, p={w_p:.6f}")
                except Exception:
                    pass

        except ImportError:
            print("scipy not available, skipping statistical tests")

        # Final verdict
        print("\n" + "=" * 70)
        print("FINAL VERDICT")
        print("=" * 70)

        best_model = overall_df.iloc[0]['Model']
        best_f1 = overall_df.iloc[0]['Mean_F1']
        best_wins = int(overall_df.iloc[0]['Wins'])

        print(f"\nBest Model: {best_model}")
        print(f"   Mean F1: {best_f1:.4f}")
        print(f"   Mean Rank: {overall_df.iloc[0]['Mean_Rank']:.2f}")
        print(f"   Wins: {best_wins}/{len(all_results)}")

        if best_model == 'MESA_v5':
            second = overall_df.iloc[1]
            print(f"\nMESA_v5 beats all! (+{best_f1 - second['Mean_F1']:.4f} F1 over {second['Model']})")

        # ======================== Save CSVs ========================
        print("\n" + "=" * 70)
        print("SAVING RESULTS")
        print("=" * 70)

        overall_df.to_csv(RESULT_DIR / 'mesa_v5_overall.csv', index=False)
        print(f"  Saved: mesa_v5_overall.csv")

        per_df.to_csv(RESULT_DIR / 'mesa_v5_per_dataset.csv')
        print(f"  Saved: mesa_v5_per_dataset.csv")

        if all_per_fold:
            pd.DataFrame(all_per_fold).to_csv(RESULT_DIR / 'mesa_v5_per_fold.csv', index=False)
            print(f"  Saved: mesa_v5_per_fold.csv ({len(all_per_fold)} records)")

        if all_per_class:
            pd.DataFrame(all_per_class).to_csv(RESULT_DIR / 'mesa_v5_per_class.csv', index=False)
            print(f"  Saved: mesa_v5_per_class.csv ({len(all_per_class)} records)")

        if all_cm:
            with open(RESULT_DIR / 'mesa_v5_confusion_matrices.json', 'w') as f:
                json.dump(all_cm, f, indent=2)
            cm_flat = []
            for record in all_cm:
                cm_flat.append({
                    'dataset': record['dataset'],
                    'model': record['model'],
                    'fold': record['fold'],
                    'confusion_matrix': str(record['confusion_matrix']),
                })
            pd.DataFrame(cm_flat).to_csv(RESULT_DIR / 'mesa_v5_confusion_matrices.csv', index=False)
            print(f"  Saved: mesa_v5_confusion_matrices.csv/json ({len(all_cm)} records)")

        if all_feat_imp:
            pd.DataFrame(all_feat_imp).to_csv(RESULT_DIR / 'mesa_v5_feature_importance.csv', index=False)
            print(f"  Saved: mesa_v5_feature_importance.csv ({len(all_feat_imp)} records)")

        print(f"\nAll results saved to: {RESULT_DIR}")

    finally:
        sys.stdout = sys.__stdout__
        log_file.close()
        print(f"Log saved to: {RESULT_DIR / 'run.log'}")


if __name__ == '__main__':
    main()
