"""Verification: replay the signal on re-tokenized images.

Given a suspect image, the verifier re-encodes it with the shared VQ
tokenizer, deterministically replays the same chunk-conditioned signal
w_t from the observed token stream, and scores the sequence by the mean
signal value at the observed tokens (Eq. 6 in the paper). Watermarked
images score high because sampling was tilted toward high-signal
tokens; clean images score near zero.
"""
import torch

from .context import build_context
from .keys import apply_key


class ChordDetector:
    def __init__(self, T, codebook, chunk_size=32, key_perm=None):
        self.T = T.eval()
        self.codebook = codebook
        self.chunk_size = int(chunk_size)
        self.key_perm = key_perm

    @torch.no_grad()
    def score_tokens(self, tokens):
        """Mean replayed signal at the observed tokens.

        Args:
            tokens: (B, N) long, token ids from the shared VQ encoder.
        Returns:
            (B,) float scores; watermarked ~ high, clean ~ 0.
        """
        ctx = build_context(tokens, self.codebook, self.chunk_size,
                            self.T.start_emb)        # (B, N, 2d)
        w = self.T(ctx)                              # (B, N, V)
        if self.key_perm is not None:
            w = apply_key(w, self.key_perm)
        picked = w.gather(-1, tokens.unsqueeze(-1)).squeeze(-1)  # (B, N)
        return picked.mean(dim=-1)

    @torch.no_grad()
    def score_images(self, images, encode_to_tokens):
        """Convenience wrapper: images -> tokens -> scores.

        `encode_to_tokens` is the shared VQ tokenizer's encoder,
        mapping (B, 3, H, W) images to (B, N) token ids.
        """
        return self.score_tokens(encode_to_tokens(images))


def tpr_at_fpr(scores_pos, scores_neg, fpr=0.01):
    """TPR at a fixed FPR, thresholding on the clean-score quantile."""
    neg = torch.as_tensor(scores_neg, dtype=torch.float32)
    pos = torch.as_tensor(scores_pos, dtype=torch.float32)
    thr = torch.quantile(neg, 1.0 - fpr)
    return (pos > thr).float().mean().item(), thr.item()
