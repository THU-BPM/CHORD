"""Chunk-conditioned context construction.

CHORD conditions its per-token signal on a continuous summary of the
*previous* chunk of visual tokens: the L2-normalized mean codebook
embedding of the preceding C tokens (Eq. 3 in the paper), concatenated
with the codebook embedding of the immediately preceding token (the
local branch). The first chunk and the first token are seeded from a
key-derived start embedding so that generation and verification share
identical boundary handling.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def make_start_emb(dim, key=0, device="cpu"):
    """Key-seeded unit-norm start embedding used at sequence boundaries."""
    g = torch.Generator(device="cpu")
    g.manual_seed(int(key) ^ 0xC0FFEE)
    v = torch.randn(dim, generator=g)
    return F.normalize(v, dim=0).to(device)


class StartEmb(nn.Module):
    """Registered buffer wrapper so the start embedding ships with T's state."""

    def __init__(self, dim, key=0):
        super().__init__()
        self.register_buffer("emb", make_start_emb(dim, key=key), persistent=True)
        self.key = key

    def forward(self):
        return self.emb


def build_chunk_context(tokens, codebook, chunk_size, start_emb):
    """Per-position chunk summary c_{k-1} from hard token ids.

    Args:
        tokens:    (B, N) long, visual token ids.
        codebook:  (V, d) VQ codebook embeddings.
        chunk_size: tokens per chunk (C).
        start_emb: (d,) key-seeded boundary embedding.
    Returns:
        (B, N, d): for every position t in chunk k, the normalized mean
        codebook embedding of chunk k-1 (start_emb for k = 0).
    """
    codebook_n = F.normalize(codebook.float(), dim=-1)
    start = F.normalize(start_emb.float(), dim=0)
    B, N = tokens.shape
    d = codebook_n.shape[1]
    ctx = torch.empty(B, N, d, device=tokens.device, dtype=codebook_n.dtype)
    n_chunks = (N + chunk_size - 1) // chunk_size
    for k in range(n_chunks):
        s, e = k * chunk_size, min((k + 1) * chunk_size, N)
        if k == 0:
            emb = start.unsqueeze(0).expand(B, -1)
        else:
            prev = tokens[:, (k - 1) * chunk_size: k * chunk_size]
            emb = F.normalize(codebook_n[prev].mean(dim=1), dim=-1)
        ctx[:, s:e] = emb.unsqueeze(1)
    return ctx


def build_local_context(tokens, codebook, start_emb):
    """Per-position local branch: embedding of the preceding token
    (start_emb at t = 0)."""
    codebook_n = F.normalize(codebook.float(), dim=-1)
    start = F.normalize(start_emb.float(), dim=0)
    B, N = tokens.shape
    d = codebook_n.shape[1]
    loc = torch.empty(B, N, d, device=tokens.device, dtype=codebook_n.dtype)
    loc[:, 0] = start.unsqueeze(0).expand(B, -1)
    if N > 1:
        loc[:, 1:] = F.normalize(codebook_n[tokens[:, :-1]], dim=-1)
    return loc


def build_context(tokens, codebook, chunk_size, start_emb):
    """Dual-stream conditioning fed to the signal network T:
    concat(chunk summary, local branch) -> (B, N, 2d)."""
    chunk = build_chunk_context(tokens, codebook, chunk_size, start_emb)
    loc = build_local_context(tokens, codebook, start_emb)
    return torch.cat([chunk, loc], dim=-1)


def chunk_emb_step(prev_chunk_tokens, codebook, start_emb):
    """Chunk summary for a single generation step.

    prev_chunk_tokens: (C,) token ids of the completed previous chunk,
    or None inside the first chunk.
    """
    codebook_n = F.normalize(codebook.float(), dim=-1)
    if prev_chunk_tokens is None or len(prev_chunk_tokens) == 0:
        return F.normalize(start_emb.float(), dim=0)
    e = codebook_n[prev_chunk_tokens.to(codebook_n.device)].mean(dim=0)
    return F.normalize(e, dim=0)


def local_emb_step(generated_ids, t, codebook, start_emb):
    """Local branch for generation step t (embedding of token t-1)."""
    codebook_n = F.normalize(codebook.float(), dim=-1)
    if t == 0 or generated_ids is None or len(generated_ids) == 0:
        return F.normalize(start_emb.float(), dim=0)
    return F.normalize(codebook_n[generated_ids[t - 1]], dim=0)
