"""
TEAP v3: Further Improved Transformer-Enhanced Anomaly Predictor

Additional improvements over v2:
1. Statistical Feature Augmentation (like RF uses)
2. SAM (Sharpness-Aware Minimization) Optimizer
3. EMA (Exponential Moving Average) for model weights
4. Test-Time Augmentation (TTA)
5. Asymmetric Loss for class imbalance
6. TEAP + RF Hybrid Ensemble
7. Relative Positional Encoding
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Optional, Tuple, Any
import math
from collections import OrderedDict
import copy


# ============== Statistical Feature Engineering ==============

class StatisticalFeatureExtractor:
    """Extract statistical features that RandomForest uses effectively."""

    @staticmethod
    def extract_features(x: np.ndarray) -> np.ndarray:
        """
        Extract statistical features from time series.

        Args:
            x: Input array of shape (batch, seq_len, features)

        Returns:
            Statistical features of shape (batch, n_stats * features)
        """
        batch_size, seq_len, n_features = x.shape

        stats = []
        for i in range(batch_size):
            sample_stats = []
            for f in range(n_features):
                series = x[i, :, f]

                # Basic statistics
                sample_stats.extend([
                    np.mean(series),
                    np.std(series),
                    np.min(series),
                    np.max(series),
                    np.median(series),
                ])

                # Percentiles
                sample_stats.extend([
                    np.percentile(series, 25),
                    np.percentile(series, 75),
                ])

                # Trend features
                sample_stats.extend([
                    series[-1] - series[0],  # Overall change
                    np.mean(np.diff(series)),  # Average change
                    np.std(np.diff(series)),  # Volatility
                ])

                # Rolling statistics (if seq_len > 6)
                if seq_len > 6:
                    rolling_mean = np.convolve(series, np.ones(6)/6, mode='valid')
                    sample_stats.extend([
                        np.mean(rolling_mean),
                        np.std(rolling_mean),
                    ])
                else:
                    sample_stats.extend([np.mean(series), np.std(series)])

            stats.append(sample_stats)

        return np.array(stats, dtype=np.float32)


class StatisticalFeatureModule(nn.Module):
    """Learnable statistical feature integration."""

    def __init__(self, n_features: int, n_stats_per_feature: int = 12, hidden_size: int = 64):
        super().__init__()

        self.n_features = n_features
        self.n_stats = n_stats_per_feature
        stat_dim = n_features * n_stats_per_feature

        self.stat_encoder = nn.Sequential(
            nn.Linear(stat_dim, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_size, hidden_size)
        )

    def forward(self, stat_features: torch.Tensor) -> torch.Tensor:
        return self.stat_encoder(stat_features)


# ============== Relative Positional Encoding ==============

class RelativePositionalEncoding(nn.Module):
    """Relative positional encoding for better generalization."""

    def __init__(self, d_model: int, max_len: int = 512):
        super().__init__()
        self.d_model = d_model

        # Learnable relative position embeddings
        self.relative_positions = nn.Embedding(2 * max_len - 1, d_model)

    def forward(self, seq_len: int) -> torch.Tensor:
        # Create relative position indices
        positions = torch.arange(seq_len, device=self.relative_positions.weight.device)
        relative_positions = positions.unsqueeze(0) - positions.unsqueeze(1)
        relative_positions = relative_positions + seq_len - 1  # Shift to positive

        return self.relative_positions(relative_positions)


# ============== SAM Optimizer ==============

class SAM(torch.optim.Optimizer):
    """
    Sharpness-Aware Minimization (SAM) optimizer.

    Seeks parameters that lie in neighborhoods having uniformly low loss,
    resulting in better generalization.

    Reference: https://arxiv.org/abs/2010.01412
    """

    def __init__(self, params, base_optimizer, rho=0.05, adaptive=False, **kwargs):
        assert rho >= 0.0, f"Invalid rho, should be non-negative: {rho}"

        defaults = dict(rho=rho, adaptive=adaptive, **kwargs)
        super(SAM, self).__init__(params, defaults)

        self.base_optimizer = base_optimizer(self.param_groups, **kwargs)
        self.param_groups = self.base_optimizer.param_groups
        self.defaults.update(self.base_optimizer.defaults)

    @torch.no_grad()
    def first_step(self, zero_grad=False):
        grad_norm = self._grad_norm()
        for group in self.param_groups:
            scale = group["rho"] / (grad_norm + 1e-12)

            for p in group["params"]:
                if p.grad is None:
                    continue
                self.state[p]["old_p"] = p.data.clone()
                e_w = (torch.pow(p, 2) if group["adaptive"] else 1.0) * p.grad * scale.to(p)
                p.add_(e_w)

        if zero_grad:
            self.zero_grad()

    @torch.no_grad()
    def second_step(self, zero_grad=False):
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                p.data = self.state[p]["old_p"]

        self.base_optimizer.step()

        if zero_grad:
            self.zero_grad()

    @torch.no_grad()
    def step(self, closure=None):
        assert closure is not None, "SAM requires closure, but it was not provided"
        closure = torch.enable_grad()(closure)

        self.first_step(zero_grad=True)
        closure()
        self.second_step()

    def _grad_norm(self):
        shared_device = self.param_groups[0]["params"][0].device
        norm = torch.norm(
            torch.stack([
                ((torch.abs(p) if group["adaptive"] else 1.0) * p.grad).norm(p=2).to(shared_device)
                for group in self.param_groups for p in group["params"]
                if p.grad is not None
            ]),
            p=2
        )
        return norm

    def load_state_dict(self, state_dict):
        super().load_state_dict(state_dict)
        self.base_optimizer.param_groups = self.param_groups


# ============== EMA (Exponential Moving Average) ==============

class EMA:
    """
    Exponential Moving Average of model weights.

    Maintains a moving average of model parameters for more stable predictions.
    """

    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.model = model
        self.decay = decay
        self.shadow = {}
        self.backup = {}

        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone()

    def update(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                new_average = (1.0 - self.decay) * param.data + self.decay * self.shadow[name]
                self.shadow[name] = new_average.clone()

    def apply_shadow(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.backup[name] = param.data.clone()
                param.data = self.shadow[name]

    def restore(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                param.data = self.backup[name]
        self.backup = {}


# ============== Asymmetric Loss ==============

class AsymmetricLoss(nn.Module):
    """
    Asymmetric Loss for handling class imbalance.

    Applies different focusing parameters for positive and negative samples.
    Reference: https://arxiv.org/abs/2009.14119
    """

    def __init__(self, gamma_neg=4, gamma_pos=1, clip=0.05, eps=1e-8):
        super().__init__()
        self.gamma_neg = gamma_neg
        self.gamma_pos = gamma_pos
        self.clip = clip
        self.eps = eps

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # Convert to one-hot
        n_classes = logits.size(-1)
        targets_one_hot = F.one_hot(targets, n_classes).float()

        # Probabilities
        probs = torch.softmax(logits, dim=-1)
        probs_pos = probs * targets_one_hot
        probs_neg = probs * (1 - targets_one_hot)

        # Asymmetric clipping
        probs_neg = (probs_neg + self.clip).clamp(max=1)

        # Loss calculation
        loss_pos = targets_one_hot * torch.log(probs_pos.clamp(min=self.eps))
        loss_neg = (1 - targets_one_hot) * torch.log(1 - probs_neg.clamp(min=self.eps))

        # Asymmetric focusing
        loss_pos = loss_pos * ((1 - probs_pos) ** self.gamma_pos)
        loss_neg = loss_neg * (probs_neg ** self.gamma_neg)

        loss = -loss_pos.sum(dim=-1) - loss_neg.sum(dim=-1)
        return loss.mean()


# ============== Improved Architecture Components ==============

class ImprovedSEBlock(nn.Module):
    """Improved SE Block with GELU activation."""

    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        self.squeeze = nn.AdaptiveAvgPool1d(1)
        self.excitation = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.GELU(),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _ = x.size()
        y = self.squeeze(x).view(b, c)
        y = self.excitation(y).view(b, c, 1)
        return x * y.expand_as(x)


class DropPath(nn.Module):
    """Stochastic Depth."""

    def __init__(self, drop_prob: float = 0.):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob == 0. or not self.training:
            return x
        keep_prob = 1 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
        random_tensor.floor_()
        return x.div(keep_prob) * random_tensor


class ConformerBlock(nn.Module):
    """
    Conformer-style block combining convolution and self-attention.

    Better captures both local and global patterns.
    """

    def __init__(self, d_model: int, n_heads: int, conv_kernel_size: int = 31,
                 dropout: float = 0.1, drop_path: float = 0.0):
        super().__init__()

        # Feed-forward 1
        self.ff1 = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model),
            nn.Dropout(dropout)
        )

        # Multi-head self-attention
        self.norm_attn = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.drop_attn = nn.Dropout(dropout)

        # Convolution module
        self.norm_conv = nn.LayerNorm(d_model)
        self.conv = nn.Sequential(
            nn.Conv1d(d_model, d_model * 2, 1),
            nn.GLU(dim=1),
            nn.Conv1d(d_model, d_model, conv_kernel_size, padding=conv_kernel_size // 2, groups=d_model),
            nn.BatchNorm1d(d_model),
            nn.GELU(),
            nn.Conv1d(d_model, d_model, 1),
            nn.Dropout(dropout)
        )

        # Feed-forward 2
        self.ff2 = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model),
            nn.Dropout(dropout)
        )

        self.norm_final = nn.LayerNorm(d_model)
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, d_model)

        # FF1 (half-step)
        x = x + 0.5 * self.drop_path(self.ff1(x))

        # Self-attention
        x_norm = self.norm_attn(x)
        attn_out, _ = self.attn(x_norm, x_norm, x_norm)
        x = x + self.drop_path(self.drop_attn(attn_out))

        # Convolution
        x_norm = self.norm_conv(x)
        x_conv = x_norm.transpose(1, 2)  # (batch, d_model, seq_len)
        x_conv = self.conv(x_conv)
        x_conv = x_conv.transpose(1, 2)  # (batch, seq_len, d_model)
        x = x + self.drop_path(x_conv)

        # FF2 (half-step)
        x = x + 0.5 * self.drop_path(self.ff2(x))

        x = self.norm_final(x)
        return x


# ============== TEAP v3 Model ==============

class TEAPv3(nn.Module):
    """
    TEAP v3: Advanced Transformer-Enhanced Anomaly Predictor.

    Key improvements:
    1. Conformer-style blocks (CNN + Attention)
    2. Statistical feature integration
    3. Relative positional encoding
    4. Better regularization
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 128,
        latent_size: int = 64,
        seq_length: int = 24,
        n_heads: int = 8,
        n_layers: int = 4,
        n_classes: int = 2,
        dropout: float = 0.1,
        drop_path: float = 0.1,
        use_stat_features: bool = True
    ):
        super().__init__()

        self.input_size = input_size
        self.hidden_size = hidden_size
        self.latent_size = latent_size
        self.seq_length = seq_length
        self.n_classes = n_classes
        self.use_stat_features = use_stat_features

        # Input projection
        self.input_proj = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.GELU(),
            nn.Dropout(dropout)
        )

        # Statistical feature module
        if use_stat_features:
            self.stat_module = StatisticalFeatureModule(input_size, n_stats_per_feature=12, hidden_size=hidden_size)

        # Conformer blocks
        dpr = [x.item() for x in torch.linspace(0, drop_path, n_layers)]
        self.conformer_blocks = nn.ModuleList([
            ConformerBlock(
                d_model=hidden_size,
                n_heads=n_heads,
                conv_kernel_size=min(15, seq_length - 1) if seq_length > 2 else 3,
                dropout=dropout,
                drop_path=dpr[i]
            )
            for i in range(n_layers)
        ])

        # Temporal pooling
        self.temporal_pool = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 4),
            nn.Tanh(),
            nn.Linear(hidden_size // 4, 1, bias=False)
        )

        # VAE bottleneck
        if use_stat_features:
            bottleneck_input = hidden_size * 2  # temporal + statistical
        else:
            bottleneck_input = hidden_size

        self.fc_mu = nn.Linear(bottleneck_input, latent_size)
        self.fc_logvar = nn.Linear(bottleneck_input, latent_size)

        # Initialize for stable KL
        nn.init.xavier_uniform_(self.fc_mu.weight, gain=0.1)
        nn.init.zeros_(self.fc_mu.bias)
        nn.init.xavier_uniform_(self.fc_logvar.weight, gain=0.1)
        nn.init.constant_(self.fc_logvar.bias, -2.0)

        # Decoder
        self.decoder = nn.Sequential(
            nn.Linear(latent_size, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size * seq_length)
        )
        self.output_proj = nn.Linear(hidden_size, input_size)

        # Classifier
        self.classifier = nn.Sequential(
            nn.Linear(latent_size, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.LayerNorm(hidden_size // 2),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_size // 2, n_classes)
        )

        # Future prediction heads
        self.future_heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(latent_size, hidden_size // 2),
                nn.GELU(),
                nn.Dropout(0.2),
                nn.Linear(hidden_size // 2, n_classes)
            )
            for _ in range(4)
        ])

    def encode(self, x: torch.Tensor, stat_features: Optional[torch.Tensor] = None):
        # x: (batch, seq_len, input_size)

        # Project input
        h = self.input_proj(x)  # (batch, seq_len, hidden_size)

        # Conformer blocks
        for block in self.conformer_blocks:
            h = block(h)

        # Attention pooling
        weights = self.temporal_pool(h)  # (batch, seq_len, 1)
        weights = F.softmax(weights, dim=1)
        temporal_repr = (h * weights).sum(dim=1)  # (batch, hidden_size)

        # Combine with statistical features
        if self.use_stat_features and stat_features is not None:
            stat_repr = self.stat_module(stat_features)
            combined = torch.cat([temporal_repr, stat_repr], dim=-1)
        elif self.use_stat_features:
            # stat_features not provided but expected: pad with zeros
            pad = torch.zeros(temporal_repr.size(0), self.hidden_size,
                              device=temporal_repr.device)
            combined = torch.cat([temporal_repr, pad], dim=-1)
        else:
            combined = temporal_repr

        # VAE bottleneck
        mu = self.fc_mu(combined)
        logvar = self.fc_logvar(combined)
        logvar = torch.clamp(logvar, min=-10, max=2)

        if self.training:
            std = torch.exp(0.5 * logvar)
            z = mu + std * torch.randn_like(std)
        else:
            z = mu

        return z, mu, logvar

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        h = self.decoder(z)
        h = h.view(z.size(0), self.seq_length, -1)
        return self.output_proj(h)

    def forward(self, x: torch.Tensor, stat_features: Optional[torch.Tensor] = None,
                return_latent: bool = False) -> Dict[str, Any]:

        z, mu, logvar = self.encode(x, stat_features)
        recon = self.decode(z)
        class_logits = self.classifier(z)
        future_logits = [head(z) for head in self.future_heads]

        outputs = {
            'recon': recon,
            'class_logits': class_logits,
            'future_logits': future_logits,
            'mu': mu,
            'logvar': logvar
        }

        if return_latent:
            outputs['z'] = z

        return outputs

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ============== TEAP + RF Hybrid Ensemble ==============

class TEAPRandomForestEnsemble:
    """
    Hybrid ensemble combining TEAP v3 with RandomForest.

    Uses soft voting with learned weights based on validation performance.
    """

    def __init__(self, teap_model: TEAPv3, rf_model, teap_weight: float = 0.5):
        self.teap = teap_model
        self.rf = rf_model
        self.teap_weight = teap_weight
        self.rf_weight = 1 - teap_weight
        self.device = next(teap_model.parameters()).device

    def predict_proba(self, x: np.ndarray, stat_features: np.ndarray = None) -> np.ndarray:
        """Get probability predictions from ensemble."""

        # TEAP predictions
        self.teap.eval()
        with torch.no_grad():
            x_tensor = torch.FloatTensor(x).to(self.device)
            stat_tensor = torch.FloatTensor(stat_features).to(self.device) if stat_features is not None else None
            outputs = self.teap(x_tensor, stat_tensor)
            teap_probs = F.softmax(outputs['class_logits'], dim=-1).cpu().numpy()

        # RandomForest predictions
        x_flat = x.reshape(x.shape[0], -1)
        if stat_features is not None:
            x_flat = np.concatenate([x_flat, stat_features], axis=1)
        rf_probs = self.rf.predict_proba(x_flat)

        # Handle class mismatch
        n_classes = max(teap_probs.shape[1], rf_probs.shape[1])
        if teap_probs.shape[1] < n_classes:
            teap_probs = np.pad(teap_probs, ((0, 0), (0, n_classes - teap_probs.shape[1])))
        if rf_probs.shape[1] < n_classes:
            rf_probs = np.pad(rf_probs, ((0, 0), (0, n_classes - rf_probs.shape[1])))

        # Weighted average
        ensemble_probs = self.teap_weight * teap_probs + self.rf_weight * rf_probs
        return ensemble_probs

    def predict(self, x: np.ndarray, stat_features: np.ndarray = None) -> np.ndarray:
        """Get class predictions from ensemble."""
        probs = self.predict_proba(x, stat_features)
        return np.argmax(probs, axis=1)


# ============== Test-Time Augmentation ==============

def test_time_augmentation(model: TEAPv3, x: torch.Tensor,
                           stat_features: Optional[torch.Tensor] = None,
                           n_augments: int = 5) -> torch.Tensor:
    """
    Apply test-time augmentation for more robust predictions.

    Averages predictions over augmented versions of input.
    """
    model.eval()
    all_probs = []

    with torch.no_grad():
        # Original prediction
        outputs = model(x, stat_features)
        all_probs.append(F.softmax(outputs['class_logits'], dim=-1))

        for i in range(n_augments - 1):
            # Add noise augmentation
            noise_scale = 0.01 * (i + 1)
            x_aug = x + torch.randn_like(x) * noise_scale

            outputs = model(x_aug, stat_features)
            all_probs.append(F.softmax(outputs['class_logits'], dim=-1))

    # Average predictions
    avg_probs = torch.stack(all_probs).mean(dim=0)
    return avg_probs


# ============== Training Utilities ==============

class TEAPv3Loss(nn.Module):
    """Combined loss for TEAP v3 with asymmetric loss."""

    def __init__(
        self,
        w_recon: float = 1.0,
        w_kl: float = 0.001,
        w_cls: float = 2.0,
        w_future: float = 0.5,
        n_classes: int = 2,
        use_asymmetric: bool = True
    ):
        super().__init__()

        self.w_recon = w_recon
        self.w_kl = w_kl
        self.w_cls = w_cls
        self.w_future = w_future

        if use_asymmetric:
            self.cls_loss = AsymmetricLoss(gamma_neg=4, gamma_pos=1)
        else:
            self.cls_loss = nn.CrossEntropyLoss(label_smoothing=0.1)

    def forward(self, x, outputs, class_labels, future_labels):
        # Reconstruction
        recon_loss = F.mse_loss(outputs['recon'], x)

        # KL divergence with free bits
        mu, logvar = outputs['mu'], outputs['logvar']
        kl_loss = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
        kl_loss = torch.clamp(kl_loss, min=0.1)

        # Classification
        cls_loss = self.cls_loss(outputs['class_logits'], class_labels)

        # Future prediction
        future_loss = 0.0
        valid = 0
        for i, (pred, label) in enumerate(zip(outputs['future_logits'], future_labels)):
            if label is not None and len(label) > 0:
                weight = 1.0 / (1 + i * 0.5)
                future_loss += weight * self.cls_loss(pred, label)
                valid += 1
        if valid > 0:
            future_loss /= valid

        total = (self.w_recon * recon_loss + self.w_kl * kl_loss +
                 self.w_cls * cls_loss + self.w_future * future_loss)

        return total, {
            'recon': recon_loss.item(),
            'kl': kl_loss.item(),
            'cls': cls_loss.item(),
            'future': future_loss.item() if isinstance(future_loss, torch.Tensor) else future_loss,
            'total': total.item()
        }
