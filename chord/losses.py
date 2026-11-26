"""Training objectives for the signal network T_theta (Eq. 5).

    L = L_wm + lambda_sm * L_sm + lambda_pc * L_pc + L_cal

* L_wm  = L_det + L_q : position-level detection BCE through a
  differentiable re-tokenization of the decoded image, plus a perceptual
  fidelity term on the decoded image.
* L_sm  = L_s + L_cb  : smoothness in input space (context-cosine
  alignment) and in codeword space (k-NN neighborhood smoothness).
* L_pc  : position-contrast regularizer that disperses each position's
  high-signal token set, removing any static per-position bias.
* L_cal = lambda_n * L_n + lambda_gf * L_gf + lambda_ent * L_ent :
  calibration terms that center the signal, keep a minimum green
  fraction, and prevent tanh saturation.

Only the loss definitions are provided here; the end-to-end training
pipeline (frozen-generator rollout, differentiable re-tokenization, and
data schedule) is not part of this release.
"""
import torch
import torch.nn.functional as F


# ----------------------------------------------------------------- L_det / L_q

def detection_loss(w, soft_q_pos, q_neg, score_scale=10.0):
    """Position-level detection BCE (part of L_wm).

    Args:
        w:          (B, N, V) soft signal, tanh output of T.
        soft_q_pos: (B, N, V) differentiable token distribution obtained
                    by re-tokenizing the decoded *watermarked* image.
        q_neg:      (B, N) hard token ids of the matching clean image.
    Returns:
        scalar loss, plus detached per-image positive/negative scores.
    """
    score_pos = (w * soft_q_pos).sum(-1).mean(-1)                      # (B,)
    score_neg = w.gather(-1, q_neg.unsqueeze(-1)).squeeze(-1).mean(-1)  # (B,)
    L = F.binary_cross_entropy_with_logits(
            score_scale * score_pos, torch.ones_like(score_pos)) \
      + F.binary_cross_entropy_with_logits(
            score_scale * score_neg, torch.zeros_like(score_neg))
    return L, score_pos.detach(), score_neg.detach()


def quality_loss(x_wm, x_ref, lpips_fn=None, mse_weight=0.1):
    """L_q: perceptual (LPIPS) + pixel fidelity between the watermarked
    and reference decodes."""
    mse = F.mse_loss(x_wm, x_ref)
    if lpips_fn is None:
        return mse
    return lpips_fn(x_wm, x_ref).mean() + mse_weight * mse


# ------------------------------------------------------------------ L_s / L_cb

def _cos_matrix(x):
    x = F.normalize(x, dim=-1)
    return x @ x.t()


def similarity_loss(ctx, w_raw, k1=20.0):
    """L_s: pairwise cosine similarities of the signal vectors should
    track (a widened version of) the conditioning similarities, making
    the context -> signal map smooth under small context perturbations.

    Args:
        ctx:   (B, 2d) conditioning vectors.
        w_raw: (B, V) pre-tanh outputs T.raw(ctx).
    """
    sim_c = _cos_matrix(ctx)
    sim_w = _cos_matrix(w_raw)
    target = torch.tanh(k1 * (sim_c - sim_c.mean()))
    return (sim_w - target).abs().mean()


def compute_knn_index(codebook, k=8):
    """k nearest neighbors of every codeword (for L_cb).

    Returns: (V, k) long indices, excluding self.
    """
    with torch.no_grad():
        sq = (codebook ** 2).sum(-1, keepdim=True) + (codebook ** 2).sum(-1) \
             - 2 * codebook @ codebook.t()
        sq.fill_diagonal_(float("inf"))
        _, idx = torch.topk(-sq, k=k, dim=-1)
    return idx


def codebook_smoothness_loss(w, knn_index):
    """L_cb: neighboring codewords should carry similar signal values,
    so benign re-tokenization drift lands on like-signed tokens.

    Args:
        w:         (B, V) soft signal.
        knn_index: (V, k) from compute_knn_index.
    """
    neigh = w[:, knn_index]                       # (B, V, k)
    return ((w.unsqueeze(-1) - neigh) ** 2).mean()


# ------------------------------------------------------------------------ L_pc

def position_contrast_loss(w, top_k=100, n_pairs=16):
    """L_pc: penalize overlap between the top-K token sets of different
    positions within the same image, dispersing any static component.

    Args:
        w: (B, N, V) soft signal over a full sequence.
    """
    B, N, V = w.shape
    n_pairs = min(n_pairs, N)
    idx = torch.randperm(N, device=w.device)[:n_pairs]
    w_sel = w[:, idx]                                       # (B, P, V)
    top_i = torch.topk(w_sel, top_k, dim=-1).indices        # (B, P, K)

    overlap, cnt = 0.0, 0
    for a in range(n_pairs):
        for b in range(n_pairs):
            if a == b:
                continue
            overlap = overlap + w_sel[:, a].gather(-1, top_i[:, b]).mean()
            cnt += 1
    return overlap / max(cnt, 1)


# ------------------------------------------------------------------------ L_cal

def normalization_loss(w_raw, R=1.0, lam=1.0):
    """L_n: per-image zero mean over the vocabulary plus a magnitude
    target |w_raw| -> R on the pre-tanh output. w_raw: (B, V)."""
    row = w_raw.mean(dim=1).abs().mean()
    mag = (R - w_raw.abs()).abs().mean()
    return row + lam * mag


def green_fraction_loss(w, target=0.25):
    """L_gf: log-barrier keeping the per-position green fraction (share
    of positive-signal tokens) above `target`. w: (..., V)."""
    soft_green = torch.sigmoid(5.0 * w)
    frac = soft_green.mean(dim=-1)
    ratio = (frac / target).clamp(min=1e-4, max=2.0)
    return (-torch.log(ratio)).clamp(min=0.0).mean()


def output_entropy_loss(w):
    """L_ent: discourage tanh saturation (w collapsing to {-1, +1})."""
    return -torch.log(1.0 - w ** 2 + 1e-6).mean()
