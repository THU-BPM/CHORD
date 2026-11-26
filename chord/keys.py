"""Multi-key support via output vocabulary permutation.

A single trained signal network serves an arbitrary number of
independent keys without retraining: each key induces a pseudorandom
permutation sigma_key of the vocabulary, applied to T's output at every
position during both generation and verification,

    w_t^(key)(v) = w_t^base(sigma_key(v)).

Verifying under a mismatched key permutes the vocabulary alignment at
every token position, collapsing the score to the unwatermarked
baseline (Sec. 4.4 / Appendix C.7 of the paper).
"""
import torch


def key_permutation(key, vocab_size, device="cpu"):
    """Deterministic vocabulary permutation sigma_key from a secret key."""
    g = torch.Generator(device="cpu")
    g.manual_seed(int(key) ^ 0x5EC2E7)
    return torch.randperm(vocab_size, generator=g).to(device)


def apply_key(w, perm):
    """Apply sigma_key to the last (vocabulary) dimension of a signal
    tensor: out[..., v] = w[..., perm[v]]."""
    return w.index_select(-1, perm.to(w.device))
