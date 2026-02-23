"""
TEAP: Transformer-Enhanced Anomaly Predictor for Solar PV Anomaly Detection

Modules:
- components: Building blocks (MultiScaleEncoder, TemporalTransformer, VAEBottleneck, etc.)
- losses: Loss functions (FocalLoss, ContrastiveLoss, TEAPLoss)
- teap: Main TEAP model
- teap_ensemble: Ensemble version with RandomForest
"""

from .components import (
    MultiScaleEncoder,
    TemporalTransformer,
    VAEBottleneck,
    ReconstructionDecoder,
    FuturePredictionHead,
    AnomalyClassifier,
    SEBlock,
    LearnablePositionalEncoding,
)
from .losses import FocalLoss, ContrastiveLoss, TEAPLoss
from .teap import TEAP

__all__ = [
    'TEAP',
    'MultiScaleEncoder',
    'TemporalTransformer',
    'VAEBottleneck',
    'ReconstructionDecoder',
    'FuturePredictionHead',
    'AnomalyClassifier',
    'SEBlock',
    'LearnablePositionalEncoding',
    'FocalLoss',
    'ContrastiveLoss',
    'TEAPLoss',
]
