"""
TEAP Loss Functions

Multi-task loss functions for the Transformer-Enhanced Anomaly Predictor:
1. FocalLoss: Handles class imbalance in anomaly detection
2. ContrastiveLoss: Clusters normal samples in latent space
3. TEAPLoss: Combined multi-task loss
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional, Dict, Tuple


class FocalLoss(nn.Module):
    """
    Focal Loss for multi-class classification with class imbalance.

    FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)

    Args:
        gamma: Focusing parameter (default: 2.0)
        alpha: Class weights (optional)
        reduction: Loss reduction method ('mean', 'sum', 'none')
        label_smoothing: Label smoothing factor (default: 0.0)
    """

    def __init__(
        self,
        gamma: float = 2.0,
        alpha: Optional[torch.Tensor] = None,
        reduction: str = 'mean',
        label_smoothing: float = 0.0
    ):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.reduction = reduction
        self.label_smoothing = label_smoothing

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            logits: Predicted logits of shape (batch, n_classes)
            targets: Target labels of shape (batch,) or (batch, n_classes) for soft labels

        Returns:
            Focal loss value
        """
        n_classes = logits.size(-1)

        # Apply label smoothing
        if targets.dim() == 1:
            # Convert to one-hot
            targets_one_hot = F.one_hot(targets, num_classes=n_classes).float()
        else:
            targets_one_hot = targets.float()

        if self.label_smoothing > 0:
            targets_one_hot = (
                targets_one_hot * (1 - self.label_smoothing)
                + self.label_smoothing / n_classes
            )

        # Compute softmax probabilities
        probs = F.softmax(logits, dim=-1)
        probs = probs.clamp(min=1e-7, max=1 - 1e-7)  # Numerical stability

        # Compute focal weights
        # p_t = sum(targets * probs) for each sample
        p_t = (targets_one_hot * probs).sum(dim=-1)
        focal_weight = (1 - p_t) ** self.gamma

        # Compute cross-entropy loss
        ce_loss = -torch.sum(targets_one_hot * torch.log(probs), dim=-1)

        # Apply focal weight
        focal_loss = focal_weight * ce_loss

        # Apply class weights if provided
        if self.alpha is not None:
            if self.alpha.device != logits.device:
                self.alpha = self.alpha.to(logits.device)

            if targets.dim() == 1:
                alpha_t = self.alpha[targets]
            else:
                alpha_t = (self.alpha.unsqueeze(0) * targets_one_hot).sum(dim=-1)
            focal_loss = alpha_t * focal_loss

        # Reduction
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss


class ContrastiveLoss(nn.Module):
    """
    Contrastive Loss for clustering similar samples in latent space.

    Pulls samples of the same class together and pushes samples of
    different classes apart.

    Args:
        temperature: Temperature scaling factor (default: 0.5)
        margin: Margin for negative pairs (default: 1.0)
        mode: 'supervised' or 'unsupervised' (default: 'supervised')
    """

    def __init__(
        self,
        temperature: float = 0.5,
        margin: float = 1.0,
        mode: str = 'supervised'
    ):
        super().__init__()
        self.temperature = temperature
        self.margin = margin
        self.mode = mode

    def forward(
        self,
        z: torch.Tensor,
        labels: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Args:
            z: Latent vectors of shape (batch, latent_size)
            labels: Class labels of shape (batch,) - required for supervised mode

        Returns:
            Contrastive loss value
        """
        if z.size(0) < 2:
            return torch.tensor(0.0, device=z.device)

        # Normalize embeddings
        z_norm = F.normalize(z, dim=1)

        # Compute similarity matrix
        sim_matrix = torch.mm(z_norm, z_norm.t()) / self.temperature

        batch_size = z.size(0)

        if self.mode == 'supervised' and labels is not None:
            # Create positive/negative masks based on labels
            labels = labels.view(-1, 1)
            positive_mask = (labels == labels.t()).float()
            negative_mask = (labels != labels.t()).float()

            # Remove diagonal (self-similarity)
            eye_mask = torch.eye(batch_size, device=z.device)
            positive_mask = positive_mask * (1 - eye_mask)
            negative_mask = negative_mask * (1 - eye_mask)

            # For each anchor, compute contrastive loss
            # Numerator: similarity with positive samples
            # Denominator: similarity with all non-self samples

            # Exp of similarities
            exp_sim = torch.exp(sim_matrix)
            exp_sim = exp_sim * (1 - eye_mask)  # Remove self

            # Positive pairs contribution
            pos_sum = (exp_sim * positive_mask).sum(dim=1)
            all_sum = exp_sim.sum(dim=1)

            # Avoid division by zero
            pos_count = positive_mask.sum(dim=1).clamp(min=1)

            # Loss: -log(positive / all)
            loss = -torch.log((pos_sum / pos_count + 1e-7) / (all_sum + 1e-7))

            return loss.mean()

        else:
            # Unsupervised: treat all other samples as positive (pull together)
            eye_mask = torch.eye(batch_size, device=z.device)

            # Maximize average similarity (excluding self)
            masked_sim = sim_matrix * (1 - eye_mask)
            loss = -masked_sim.sum() / (batch_size * (batch_size - 1))

            return loss


class SupConLoss(nn.Module):
    """
    Supervised Contrastive Loss (SupCon).

    More sophisticated contrastive learning that handles multiple positives
    per anchor properly.

    Reference: Khosla et al., "Supervised Contrastive Learning", NeurIPS 2020

    Args:
        temperature: Temperature scaling (default: 0.07)
        base_temperature: Base temperature for normalization (default: 0.07)
    """

    def __init__(
        self,
        temperature: float = 0.07,
        base_temperature: float = 0.07
    ):
        super().__init__()
        self.temperature = temperature
        self.base_temperature = base_temperature

    def forward(
        self,
        features: torch.Tensor,
        labels: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            features: Hidden features of shape (batch, hidden_size)
            labels: Ground truth labels of shape (batch,)

        Returns:
            Supervised contrastive loss
        """
        device = features.device
        batch_size = features.size(0)

        if batch_size < 2:
            return torch.tensor(0.0, device=device)

        # Normalize features
        features = F.normalize(features, dim=1)

        # Compute similarity matrix
        contrast_feature = features
        anchor_feature = features
        anchor_dot_contrast = torch.mm(anchor_feature, contrast_feature.t()) / self.temperature

        # For numerical stability
        logits_max, _ = anchor_dot_contrast.max(dim=1, keepdim=True)
        logits = anchor_dot_contrast - logits_max.detach()

        # Create mask: 1 for positive pairs (same class, not self)
        labels = labels.view(-1, 1)
        mask = (labels == labels.t()).float().to(device)

        # Remove self-contrast
        logits_mask = torch.ones_like(mask) - torch.eye(batch_size, device=device)
        mask = mask * logits_mask

        # Compute log probability
        exp_logits = torch.exp(logits) * logits_mask
        log_prob = logits - torch.log(exp_logits.sum(dim=1, keepdim=True) + 1e-7)

        # Compute mean of log-likelihood over positive pairs
        mean_log_prob_pos = (mask * log_prob).sum(dim=1) / (mask.sum(dim=1) + 1e-7)

        # Loss
        loss = -(self.temperature / self.base_temperature) * mean_log_prob_pos
        loss = loss.mean()

        return loss


class TEAPLoss(nn.Module):
    """
    Combined Multi-Task Loss for TEAP.

    L_total = w_recon * L_recon
            + w_kl * L_kl
            + w_cls * L_cls
            + w_future * L_future
            + w_contrast * L_contrast

    Args:
        w_recon: Weight for reconstruction loss (default: 1.0)
        w_kl: Weight for KL divergence (default: 0.01)
        w_cls: Weight for classification loss (default: 1.0)
        w_future: Weight for future prediction loss (default: 0.5)
        w_contrast: Weight for contrastive loss (default: 0.1)
        focal_gamma: Gamma for focal loss (default: 2.0)
        temperature: Temperature for contrastive loss (default: 0.5)
        n_classes: Number of anomaly classes (default: 2)
    """

    def __init__(
        self,
        w_recon: float = 1.0,
        w_kl: float = 0.01,
        w_cls: float = 1.0,
        w_future: float = 0.5,
        w_contrast: float = 0.1,
        focal_gamma: float = 2.0,
        temperature: float = 0.5,
        n_classes: int = 2,
        class_weights: Optional[torch.Tensor] = None
    ):
        super().__init__()

        self.w_recon = w_recon
        self.w_kl = w_kl
        self.w_cls = w_cls
        self.w_future = w_future
        self.w_contrast = w_contrast

        # Loss components
        self.focal_loss = FocalLoss(gamma=focal_gamma, alpha=class_weights)
        self.contrastive_loss = SupConLoss(temperature=temperature)

    def forward(
        self,
        x: torch.Tensor,
        recon: torch.Tensor,
        mu: torch.Tensor,
        logvar: torch.Tensor,
        z: torch.Tensor,
        class_logits: torch.Tensor,
        future_logits: List[torch.Tensor],
        class_labels: torch.Tensor,
        future_labels: List[torch.Tensor],
        return_components: bool = False
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Compute the combined TEAP loss.

        Args:
            x: Original input of shape (batch, seq_len, features)
            recon: Reconstructed input of same shape
            mu: VAE mean of shape (batch, latent_size)
            logvar: VAE log variance of same shape
            z: Sampled latent vector
            class_logits: Current classification logits (batch, n_classes)
            future_logits: List of future prediction logits
            class_labels: Current class labels (batch,)
            future_labels: List of future labels for each horizon
            return_components: Whether to return individual loss components

        Returns:
            total_loss: Combined loss value
            components: Dictionary of individual loss components
        """
        # 1. Reconstruction Loss (MSE)
        L_recon = F.mse_loss(recon, x, reduction='mean')

        # 2. KL Divergence
        # KL(q(z|x) || p(z)) = -0.5 * sum(1 + log(sigma^2) - mu^2 - sigma^2)
        L_kl = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())

        # 3. Classification Loss (Focal Loss)
        L_cls = self.focal_loss(class_logits, class_labels)

        # 4. Future Prediction Loss (Weighted by horizon)
        # Earlier horizons weighted more heavily
        L_future = torch.tensor(0.0, device=x.device)
        if len(future_logits) > 0 and len(future_labels) > 0:
            for i, (pred, label) in enumerate(zip(future_logits, future_labels)):
                # Weight decreases with horizon distance
                horizon_weight = 1.0 / (i + 1)
                L_future = L_future + horizon_weight * self.focal_loss(pred, label)
            L_future = L_future / len(future_logits)

        # 5. Contrastive Loss
        L_contrast = self.contrastive_loss(z, class_labels)

        # Total Loss
        total_loss = (
            self.w_recon * L_recon
            + self.w_kl * L_kl
            + self.w_cls * L_cls
            + self.w_future * L_future
            + self.w_contrast * L_contrast
        )

        # Components dictionary
        components = {
            'recon': L_recon.detach(),
            'kl': L_kl.detach(),
            'cls': L_cls.detach(),
            'future': L_future.detach(),
            'contrast': L_contrast.detach(),
            'total': total_loss.detach()
        }

        return total_loss, components


class KLDivergenceLoss(nn.Module):
    """
    KL Divergence loss for VAE.

    Computes KL(q(z|x) || p(z)) where p(z) = N(0, I)

    Args:
        beta: Annealing factor (default: 1.0)
        free_bits: Minimum bits of information (default: 0.0)
    """

    def __init__(self, beta: float = 1.0, free_bits: float = 0.0):
        super().__init__()
        self.beta = beta
        self.free_bits = free_bits

    def forward(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """
        Args:
            mu: Mean of approximate posterior
            logvar: Log variance of approximate posterior

        Returns:
            KL divergence loss
        """
        # Per-dimension KL
        kl_per_dim = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp())

        # Apply free bits (if desired, don't penalize until exceeds threshold)
        if self.free_bits > 0:
            kl_per_dim = torch.clamp(kl_per_dim, min=self.free_bits)

        # Sum over latent dimensions, mean over batch
        kl_loss = kl_per_dim.sum(dim=-1).mean()

        return self.beta * kl_loss


class ReconstructionLoss(nn.Module):
    """
    Reconstruction loss with optional feature weighting.

    Args:
        loss_type: 'mse', 'mae', or 'huber' (default: 'mse')
        feature_weights: Optional weights for each feature dimension
    """

    def __init__(
        self,
        loss_type: str = 'mse',
        feature_weights: Optional[torch.Tensor] = None
    ):
        super().__init__()
        self.loss_type = loss_type
        self.feature_weights = feature_weights

    def forward(self, x: torch.Tensor, recon: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Original input
            recon: Reconstructed input

        Returns:
            Reconstruction loss
        """
        if self.loss_type == 'mse':
            loss = F.mse_loss(recon, x, reduction='none')
        elif self.loss_type == 'mae':
            loss = F.l1_loss(recon, x, reduction='none')
        elif self.loss_type == 'huber':
            loss = F.smooth_l1_loss(recon, x, reduction='none')
        else:
            raise ValueError(f"Unknown loss type: {self.loss_type}")

        # Apply feature weights if provided
        if self.feature_weights is not None:
            if self.feature_weights.device != loss.device:
                self.feature_weights = self.feature_weights.to(loss.device)
            loss = loss * self.feature_weights

        return loss.mean()
