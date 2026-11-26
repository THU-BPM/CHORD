"""The CHORD signal network T_theta.

A lightweight residual MLP that maps the dual-stream conditioning
(chunk summary || local branch, 2d) and the position index t to a
vocabulary-sized soft signal w_t in (-1, +1)^V via a scaled tanh
(Eq. 4 in the paper). The network depends only on the codebook size V,
not on the generator's parameter count.
"""
import torch
import torch.nn as nn

from .context import StartEmb


class ResidualBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.fc = nn.Linear(dim, dim)
        self.relu = nn.ReLU()

    def forward(self, x):
        return self.relu(self.fc(x)) + x


class ChordSignalNet(nn.Module):
    """T_theta: ([c_{k-1} || e(z_{t-1})], t) -> w_t in (-1, 1)^V.

    Args:
        codebook_dim:  VQ embedding dimension d.
        vocab_size:    codebook size V (output dimension).
        hidden_dim:    residual trunk width.
        num_res_blocks: number of residual blocks in the trunk.
        k2:            tanh sharpness; the realized logit bias is
                       delta * tanh(k2 * raw), kept un-saturated by k2 = 2.
        proj_dim:      width of the two-layer input projection.
        pos_dim:       width of the learned position embedding.
        max_positions: sequence length N (e.g. 256 for 16x16 tokens).
        key:           secret key seeding the boundary start embedding.
    """

    def __init__(self, codebook_dim, vocab_size, hidden_dim=512,
                 num_res_blocks=3, k2=2.0, proj_dim=256,
                 pos_dim=64, max_positions=256, key=0):
        super().__init__()
        self.codebook_dim = codebook_dim
        self.k2 = k2
        self.max_positions = max_positions
        self.key = key

        self.start = StartEmb(codebook_dim, key=key)

        self.proj = nn.Sequential(
            nn.Linear(codebook_dim * 2, proj_dim), nn.ReLU(),
            nn.Linear(proj_dim, proj_dim), nn.ReLU(),
        )
        self.pos_emb = nn.Parameter(torch.randn(max_positions, pos_dim) * 0.02)

        self.trunk = nn.ModuleList(
            [nn.Linear(proj_dim + pos_dim, hidden_dim)]
            + [ResidualBlock(hidden_dim) for _ in range(num_res_blocks)]
        )
        self.head = nn.Linear(hidden_dim, vocab_size)
        nn.init.normal_(self.head.weight, std=1e-3)
        nn.init.zeros_(self.head.bias)

    @property
    def start_emb(self):
        return self.start()

    def _add_pos(self, x, pos):
        if x.dim() == 3:                       # (B, N, proj_dim): full sequence
            B, N, _ = x.shape
            pe = self.pos_emb[:N].unsqueeze(0).expand(B, N, -1)
            return torch.cat([x, pe], dim=-1)
        B = x.shape[0]                         # (B, proj_dim): single step
        p = min(int(pos), self.max_positions - 1)
        pe = self.pos_emb[p].unsqueeze(0).expand(B, -1)
        return torch.cat([x, pe], dim=-1)

    def raw(self, ctx, pos=None):
        """Pre-tanh output, used by the training losses."""
        x = self.proj(ctx)
        x = self._add_pos(x, pos)
        for layer in self.trunk:
            x = layer(x)
        return self.head(x)

    def forward(self, ctx, pos=None):
        """Soft signal w = tanh(k2 * raw) in (-1, +1)^V."""
        return torch.tanh(self.k2 * self.raw(ctx, pos))
