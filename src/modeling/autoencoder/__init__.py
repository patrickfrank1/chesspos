"""Masked attention autoencoder with a single window-level bottleneck."""

from src.modeling.autoencoder.bottleneck import AttentionBottleneck
from src.modeling.autoencoder.config import (
    AttentionAutoencoderConfig,
    production_config,
)
from src.modeling.autoencoder.decoder import LatentDecoder
from src.modeling.autoencoder.encoder import PackedSegmentEmbedding, SequenceEncoder
from src.modeling.autoencoder.model import (
    AttentionAutoencoderModel,
    build_attention_autoencoder,
    restoration_targets,
)
from src.modeling.autoencoder.motif_readout import (
    MetadataHeads,
    MotifLayout,
    MotifPredictions,
    MotifReadout,
    build_motif_layout,
    predict_motifs,
)

__all__ = [
    "AttentionAutoencoderConfig",
    "AttentionAutoencoderModel",
    "AttentionBottleneck",
    "LatentDecoder",
    "MetadataHeads",
    "MotifLayout",
    "MotifPredictions",
    "MotifReadout",
    "PackedSegmentEmbedding",
    "SequenceEncoder",
    "build_attention_autoencoder",
    "build_motif_layout",
    "production_config",
    "predict_motifs",
    "restoration_targets",
]
