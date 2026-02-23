"""
TEAP Model Components

Building blocks for the Transformer-Enhanced Anomaly Predictor:
1. MultiScaleEncoder: Dilated CNN with SE blocks for multi-scale feature extraction
2. TemporalTransformer: Transformer encoder for temporal pattern learning
3. VAEBottleneck: Variational autoencoder bottleneck for latent space
4. ReconstructionDecoder: Transformer decoder for reconstruction
5. FuturePredictionHead: Multi-horizon anomaly prediction
6. AnomalyClassifier: Current timestep anomaly classification
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, List


class SEBlock(nn.Module):
    """
    Squeeze-and-Excitation Block for channel attention.

    Adaptively recalibrates channel-wise feature responses by explicitly
    modeling interdependencies between channels.

    Args:
        channels: Number of input channels
        reduction: Reduction ratio for the bottleneck (default: 4)
    """

    def __init__(self, channels: int, reduction: int = 4):
        super().__init__()
        reduced_channels = max(channels // reduction, 1)

        self.squeeze = nn.AdaptiveAvgPool1d(1)
        self.excitation = nn.Sequential(
            nn.Linear(channels, reduced_channels, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(reduced_channels, channels, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor of shape (batch, channels, seq_len)

        Returns:
            Recalibrated tensor of same shape
        """
        batch, channels, _ = x.size()

        # Squeeze: Global average pooling
        y = self.squeeze(x).view(batch, channels)

        # Excitation: FC -> ReLU -> FC -> Sigmoid
        y = self.excitation(y).view(batch, channels, 1)

        # Scale: Channel-wise multiplication
        return x * y


class LearnablePositionalEncoding(nn.Module):
    """
    Learnable positional encoding for sequence data.

    Unlike fixed sinusoidal encoding, this learns position embeddings
    during training, which can better adapt to the specific temporal
    patterns in the data.

    Args:
        d_model: Dimension of the model
        max_len: Maximum sequence length (default: 512)
        dropout: Dropout probability (default: 0.1)
    """

    def __init__(self, d_model: int, max_len: int = 512, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        self.pe = nn.Parameter(torch.randn(1, max_len, d_model) * 0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor of shape (batch, seq_len, d_model)

        Returns:
            Tensor with positional encoding added
        """
        seq_len = x.size(1)
        x = x + self.pe[:, :seq_len, :]
        return self.dropout(x)


class SinusoidalPositionalEncoding(nn.Module):
    """
    Fixed sinusoidal positional encoding (original Transformer).

    Args:
        d_model: Dimension of the model
        max_len: Maximum sequence length (default: 512)
        dropout: Dropout probability (default: 0.1)
    """

    def __init__(self, d_model: int, max_len: int = 512, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)

        self.register_buffer('pe', pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq_len = x.size(1)
        x = x + self.pe[:, :seq_len, :]
        return self.dropout(x)


class MultiScaleEncoder(nn.Module):
    """
    Multi-Scale Feature Extraction with Dilated Convolutions and SE Blocks.

    Extracts features at multiple temporal scales using parallel dilated
    convolution branches, then fuses them with SE attention.

    Architecture:
        Input -> [Conv(d=1) || Conv(d=2) || Conv(d=4)] -> Concat -> SE -> Fusion

    Args:
        in_features: Number of input features
        hidden_size: Hidden dimension size
        dilations: List of dilation rates (default: [1, 2, 4])
        kernel_size: Convolution kernel size (default: 3)
        dropout: Dropout probability (default: 0.1)
    """

    def __init__(
        self,
        in_features: int,
        hidden_size: int,
        dilations: List[int] = [1, 2, 4],
        kernel_size: int = 3,
        dropout: float = 0.1
    ):
        super().__init__()
        self.dilations = dilations

        # Dilated convolution branches
        self.conv_branches = nn.ModuleList()
        for dilation in dilations:
            padding = (kernel_size - 1) * dilation // 2
            branch = nn.Sequential(
                nn.Conv1d(in_features, hidden_size, kernel_size,
                         padding=padding, dilation=dilation),
                nn.BatchNorm1d(hidden_size),
                nn.GELU(),
                nn.Dropout(dropout)
            )
            self.conv_branches.append(branch)

        # Concatenated channels = hidden_size * num_branches
        concat_channels = hidden_size * len(dilations)

        # SE Block for channel attention
        self.se_block = SEBlock(concat_channels, reduction=4)

        # Fusion layer to reduce back to hidden_size
        self.fusion = nn.Sequential(
            nn.Conv1d(concat_channels, hidden_size, kernel_size=1),
            nn.BatchNorm1d(hidden_size),
            nn.GELU()
        )

        # Layer normalization
        self.layer_norm = nn.LayerNorm(hidden_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor of shape (batch, seq_len, in_features)

        Returns:
            Output tensor of shape (batch, seq_len, hidden_size)
        """
        # Transpose for conv1d: (batch, features, seq_len)
        x = x.transpose(1, 2)

        # Multi-scale feature extraction
        branch_outputs = []
        for conv_branch in self.conv_branches:
            branch_out = conv_branch(x)
            branch_outputs.append(branch_out)

        # Concatenate along channel dimension
        multi_scale = torch.cat(branch_outputs, dim=1)

        # SE attention
        attended = self.se_block(multi_scale)

        # Fusion
        fused = self.fusion(attended)

        # Transpose back: (batch, seq_len, hidden_size)
        output = fused.transpose(1, 2)

        # Layer normalization
        output = self.layer_norm(output)

        return output


class TemporalTransformer(nn.Module):
    """
    Temporal Transformer Encoder for sequence modeling.

    Uses multi-head self-attention to capture long-range temporal dependencies.

    Args:
        hidden_size: Hidden dimension size
        n_heads: Number of attention heads (default: 8)
        n_layers: Number of transformer layers (default: 4)
        dim_feedforward: Feedforward dimension (default: hidden_size * 4)
        dropout: Dropout probability (default: 0.1)
        use_learnable_pe: Use learnable positional encoding (default: True)
    """

    def __init__(
        self,
        hidden_size: int,
        n_heads: int = 8,
        n_layers: int = 4,
        dim_feedforward: Optional[int] = None,
        dropout: float = 0.1,
        use_learnable_pe: bool = True
    ):
        super().__init__()

        if dim_feedforward is None:
            dim_feedforward = hidden_size * 4

        # Positional encoding
        if use_learnable_pe:
            self.pos_encoding = LearnablePositionalEncoding(hidden_size, dropout=dropout)
        else:
            self.pos_encoding = SinusoidalPositionalEncoding(hidden_size, dropout=dropout)

        # Transformer encoder layers
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_size,
            nhead=n_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation='gelu',
            batch_first=True,
            norm_first=True  # Pre-LN for better training stability
        )

        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)

        # Final layer norm
        self.layer_norm = nn.LayerNorm(hidden_size)

    def forward(
        self,
        x: torch.Tensor,
        src_key_padding_mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: Input tensor of shape (batch, seq_len, hidden_size)
            src_key_padding_mask: Padding mask of shape (batch, seq_len)

        Returns:
            output: Encoded tensor of shape (batch, seq_len, hidden_size)
            attention_weights: Attention weights (for visualization)
        """
        # Add positional encoding
        x = self.pos_encoding(x)

        # Transformer encoding
        output = self.transformer(x, src_key_padding_mask=src_key_padding_mask)

        # Final layer norm
        output = self.layer_norm(output)

        # Get attention weights from last layer (for visualization)
        # Note: PyTorch TransformerEncoder doesn't directly expose weights
        # We return None here, but the full model can compute them if needed
        attention_weights = None

        return output, attention_weights


class VAEBottleneck(nn.Module):
    """
    Variational Autoencoder Bottleneck.

    Maps encoder output to a latent distribution, then samples using
    the reparameterization trick.

    Args:
        hidden_size: Input hidden dimension
        latent_size: Latent space dimension
    """

    def __init__(self, hidden_size: int, latent_size: int):
        super().__init__()

        self.fc_mu = nn.Linear(hidden_size, latent_size)
        self.fc_logvar = nn.Linear(hidden_size, latent_size)

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """
        Reparameterization trick: z = mu + sigma * epsilon
        """
        if self.training:
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std)
            return mu + eps * std
        return mu

    def forward(self, h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            h: Hidden representation of shape (batch, hidden_size)

        Returns:
            z: Sampled latent vector
            mu: Mean of latent distribution
            logvar: Log variance of latent distribution
        """
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        z = self.reparameterize(mu, logvar)

        return z, mu, logvar


class ReconstructionDecoder(nn.Module):
    """
    Transformer-based Decoder for sequence reconstruction.

    Reconstructs the input sequence from the latent representation.

    Args:
        latent_size: Latent space dimension
        hidden_size: Hidden dimension
        output_size: Output feature dimension
        seq_length: Sequence length to reconstruct
        n_heads: Number of attention heads (default: 4)
        n_layers: Number of decoder layers (default: 2)
        dropout: Dropout probability (default: 0.1)
    """

    def __init__(
        self,
        latent_size: int,
        hidden_size: int,
        output_size: int,
        seq_length: int,
        n_heads: int = 4,
        n_layers: int = 2,
        dropout: float = 0.1
    ):
        super().__init__()
        self.seq_length = seq_length

        # Project latent to sequence
        self.latent_proj = nn.Linear(latent_size, hidden_size * seq_length)

        # Positional encoding
        self.pos_encoding = LearnablePositionalEncoding(hidden_size, dropout=dropout)

        # Transformer decoder (self-attention only, no cross-attention)
        decoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_size,
            nhead=n_heads,
            dim_feedforward=hidden_size * 4,
            dropout=dropout,
            activation='gelu',
            batch_first=True,
            norm_first=True
        )
        self.transformer = nn.TransformerEncoder(decoder_layer, num_layers=n_layers)

        # Output projection
        self.output_proj = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, output_size)
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """
        Args:
            z: Latent vector of shape (batch, latent_size)

        Returns:
            Reconstructed sequence of shape (batch, seq_len, output_size)
        """
        batch_size = z.size(0)

        # Project to sequence
        h = self.latent_proj(z)
        h = h.view(batch_size, self.seq_length, -1)

        # Add positional encoding
        h = self.pos_encoding(h)

        # Transformer decoding
        decoded = self.transformer(h)

        # Output projection
        output = self.output_proj(decoded)

        return output


class FuturePredictionHead(nn.Module):
    """
    Multi-Horizon Future Prediction Head.

    Predicts anomaly class at multiple future time horizons.

    Args:
        latent_size: Latent space dimension
        hidden_size: Hidden dimension for MLP
        n_horizons: Number of prediction horizons
        n_classes: Number of anomaly classes
        dropout: Dropout probability (default: 0.3)
    """

    def __init__(
        self,
        latent_size: int,
        hidden_size: int,
        n_horizons: int,
        n_classes: int,
        dropout: float = 0.3
    ):
        super().__init__()
        self.n_horizons = n_horizons

        # Shared representation
        self.shared = nn.Sequential(
            nn.Linear(latent_size, hidden_size),
            nn.GELU(),
            nn.Dropout(dropout)
        )

        # Horizon-specific heads
        self.horizon_heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_size, hidden_size // 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_size // 2, n_classes)
            )
            for _ in range(n_horizons)
        ])

    def forward(self, z: torch.Tensor) -> List[torch.Tensor]:
        """
        Args:
            z: Latent vector of shape (batch, latent_size)

        Returns:
            List of logits for each horizon, each of shape (batch, n_classes)
        """
        # Shared representation
        shared_repr = self.shared(z)

        # Horizon-specific predictions
        predictions = []
        for head in self.horizon_heads:
            pred = head(shared_repr)
            predictions.append(pred)

        return predictions


class AnomalyClassifier(nn.Module):
    """
    Anomaly Classification Head.

    Classifies the current timestep into anomaly categories.

    Args:
        latent_size: Latent space dimension
        hidden_size: Hidden dimension for MLP
        n_classes: Number of anomaly classes
        dropout: Dropout probability (default: 0.3)
    """

    def __init__(
        self,
        latent_size: int,
        hidden_size: int,
        n_classes: int,
        dropout: float = 0.3
    ):
        super().__init__()

        self.classifier = nn.Sequential(
            nn.Linear(latent_size, hidden_size * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size * 2, hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, n_classes)
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """
        Args:
            z: Latent vector of shape (batch, latent_size)

        Returns:
            Class logits of shape (batch, n_classes)
        """
        return self.classifier(z)


class TemporalPooling(nn.Module):
    """
    Temporal pooling to aggregate sequence information.

    Supports multiple pooling strategies:
    - 'mean': Mean pooling
    - 'max': Max pooling
    - 'last': Last token
    - 'attention': Attention-weighted pooling

    Args:
        hidden_size: Hidden dimension (only needed for attention pooling)
        pooling_type: Type of pooling ('mean', 'max', 'last', 'attention')
    """

    def __init__(self, hidden_size: int = 128, pooling_type: str = 'mean'):
        super().__init__()
        self.pooling_type = pooling_type

        if pooling_type == 'attention':
            self.attention = nn.Sequential(
                nn.Linear(hidden_size, hidden_size // 4),
                nn.Tanh(),
                nn.Linear(hidden_size // 4, 1)
            )

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            x: Input tensor of shape (batch, seq_len, hidden_size)
            mask: Optional padding mask of shape (batch, seq_len)

        Returns:
            Pooled tensor of shape (batch, hidden_size)
        """
        if self.pooling_type == 'mean':
            if mask is not None:
                mask = mask.unsqueeze(-1).float()
                x = x * mask
                return x.sum(dim=1) / mask.sum(dim=1).clamp(min=1)
            return x.mean(dim=1)

        elif self.pooling_type == 'max':
            if mask is not None:
                mask = mask.unsqueeze(-1)
                x = x.masked_fill(~mask, float('-inf'))
            return x.max(dim=1)[0]

        elif self.pooling_type == 'last':
            if mask is not None:
                # Get last non-padded position
                lengths = mask.sum(dim=1).long() - 1
                batch_size = x.size(0)
                return x[torch.arange(batch_size), lengths]
            return x[:, -1, :]

        elif self.pooling_type == 'attention':
            # Compute attention weights
            attn_weights = self.attention(x).squeeze(-1)
            if mask is not None:
                attn_weights = attn_weights.masked_fill(~mask, float('-inf'))
            attn_weights = F.softmax(attn_weights, dim=1)

            # Weighted sum
            return torch.einsum('bs,bsh->bh', attn_weights, x)

        else:
            raise ValueError(f"Unknown pooling type: {self.pooling_type}")
