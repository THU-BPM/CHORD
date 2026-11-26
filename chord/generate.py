"""Watermarked generation: biasing the frozen AR generator's logits.

At every decoding step t, CHORD adds delta * w_t to the generator's raw
logits before sampling (Eq. 2 in the paper), where w_t is the soft
signal computed from the previous chunk's summary and the preceding
token. The generator itself stays frozen; integration only requires
intercepting the per-step logits, as sketched in the README.
"""
import torch
import torch.nn.functional as F

from .context import chunk_emb_step, local_emb_step
from .keys import apply_key


class ChordBiaser:
    """Stateful per-step logit bias for one batched generation pass.

    Usage inside a decoding loop (one call per step, before sampling):

        biaser = ChordBiaser(T, codebook, delta=4.0, chunk_size=32)
        for t in range(N):
            logits = generator_step(...)          # (B, V) raw logits
            logits = logits + biaser.bias(t)      # add delta * w_t
            z_t = sample(logits)                  # any sampling rule
            biaser.append(z_t)                    # record emitted tokens
    """

    def __init__(self, T, codebook, delta=4.0, chunk_size=32, key_perm=None):
        self.T = T.eval()
        self.codebook = codebook
        self.delta = float(delta)
        self.chunk_size = int(chunk_size)
        self.key_perm = key_perm
        self.ids = None  # (B, t) emitted tokens so far

    def reset(self):
        self.ids = None

    @torch.no_grad()
    def bias(self, t):
        """Return delta * w_t, shape (B, V), for the current step t."""
        cs = self.chunk_size
        start = self.T.start_emb
        if self.ids is None:
            if t != 0:
                raise RuntimeError("call reset() before a new generation pass")
            B = 1
        else:
            B = self.ids.shape[0]

        k = t // cs
        embs = []
        for b in range(B):
            row = None if self.ids is None else self.ids[b]
            if k == 0:
                chunk = chunk_emb_step(None, self.codebook, start)
            else:
                prev = row[(k - 1) * cs: k * cs]
                chunk = chunk_emb_step(prev, self.codebook, start)
            loc = local_emb_step(row, t, self.codebook, start)
            embs.append(torch.cat([chunk, loc], dim=-1))
        ctx = torch.stack(embs, dim=0)                    # (B, 2d)
        w = self.T(ctx, pos=t)                            # (B, V)
        if self.key_perm is not None:
            w = apply_key(w, self.key_perm)
        return self.delta * w

    def append(self, z_t):
        """Record the tokens emitted at this step. z_t: (B,) or (B, 1)."""
        z_t = z_t.reshape(-1, 1)
        self.ids = z_t if self.ids is None else torch.cat([self.ids, z_t], dim=1)
