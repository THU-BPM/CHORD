"""CHORD: learned chunk-conditioned watermarking for autoregressive
image generation."""

from .network import ChordSignalNet, ResidualBlock
from .context import (StartEmb, make_start_emb, build_context,
                      build_chunk_context, build_local_context)
from .generate import ChordBiaser
from .verify import ChordDetector, tpr_at_fpr
from .keys import key_permutation, apply_key

__all__ = [
    "ChordSignalNet", "ResidualBlock",
    "StartEmb", "make_start_emb", "build_context",
    "build_chunk_context", "build_local_context",
    "ChordBiaser", "ChordDetector", "tpr_at_fpr",
    "key_permutation", "apply_key",
]

__version__ = "0.1.0"
