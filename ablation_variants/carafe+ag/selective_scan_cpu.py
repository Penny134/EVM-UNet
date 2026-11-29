"""
selective_scan_cpu.py
=====================
Pure PyTorch implementation of selective_scan_fn and selective_scan_ref.

This module serves as a CPU-compatible fallback when the CUDA-based
`mamba_ssm` package is not available (i.e. no NVIDIA GPU or no CUDA toolkit).

It provides the same function signature and behavior as mamba_ssm's
selective_scan_fn, but runs entirely on PyTorch tensors (CPU or GPU).

NOTE: This is significantly slower than the CUDA kernel version.
For actual training, please use a GPU with mamba_ssm installed.
"""

import torch
import torch.nn.functional as F
import math


def selective_scan_fn(u, delta, A, B, C, D=None, z=None,
                      delta_bias=None, delta_softplus=False,
                      return_last_state=False):
    """
    Pure PyTorch selective scan (reference implementation).

    Args:
        u:          (B, D, L)      input sequence
        delta:      (B, D, L)      delta (step size) sequence
        A:          (D, N)         state transition matrix (log-negative)
        B:          (B, N, L)  or  (B, K, N, L)   input matrix
        C:          (B, N, L)  or  (B, K, N, L)   output matrix
        D:          (D,)  or None   feedthrough
        z:          (B, D, L)  or None   gating
        delta_bias: (D,)  or None     bias added to delta
        delta_softplus: bool         apply softplus to delta
        return_last_state: bool      also return the final hidden state

    Returns:
        y: (B, D, L)  or  (y, last_state) if return_last_state
    """
    dtype_in = u.dtype
    u = u.float()
    delta = delta.float()

    if delta_bias is not None:
        delta = delta + delta_bias[..., None].float()
    if delta_softplus:
        delta = F.softplus(delta)

    batch, dim, seqlen = u.shape

    # ---- Handle A ----
    if A.dim() == 2:          # (D, N)
        N = A.shape[1]
    else:                      # (B, D, N)
        N = A.shape[2]

    # ---- Handle B and C (expand to (B, D, N, L)) ----
    if B.dim() == 3:           # (B, N, L) -> all D channels share
        B_exp = B.unsqueeze(1).expand(batch, dim, N, seqlen)
        C_exp = C.unsqueeze(1).expand(batch, dim, N, seqlen)
    elif B.dim() == 4:         # (B, K, N, L) -> each group of d channels shares
        K = B.shape[1]
        d = dim // K
        # (B, K, N, L) -> (B, K, 1, N, L) -> (B, K, d, N, L) -> (B, K*d, N, L)
        B_exp = B.unsqueeze(2).expand(batch, K, d, N, seqlen).reshape(batch, dim, N, seqlen)
        C_exp = C.unsqueeze(2).expand(batch, K, d, N, seqlen).reshape(batch, dim, N, seqlen)
    else:
        raise ValueError(f"Unexpected B dim: {B.dim()}")

    # ---- Compute deltaA and deltaB_u ----
    # A: (D, N) -> (1, D, N, 1) for broadcasting
    A_exp = A.unsqueeze(0).unsqueeze(-1)                    # (1, D, N, 1)
    delta_exp = delta.unsqueeze(2)                           # (B, D, 1, L)

    deltaA = torch.exp(delta_exp * A_exp)                   # (B, D, N, L)
    deltaB_u = delta_exp * B_exp * u.unsqueeze(2)           # (B, D, N, L)

    # ---- Sequential scan ----
    states = torch.zeros(batch, dim, N, device=u.device, dtype=torch.float32)
    ys = []
    for t in range(seqlen):
        states = deltaA[:, :, :, t] * states + deltaB_u[:, :, :, t]   # (B, D, N)
        # y_t = sum_n (states * C) = (B, D)
        y_t = (states * C_exp[:, :, :, t]).sum(dim=-1)
        ys.append(y_t)
    y = torch.stack(ys, dim=2)                               # (B, D, L)

    # ---- Add feedthrough D ----
    if D is not None:
        y = y + D.unsqueeze(0).unsqueeze(-1) * u

    # ---- Gating with z ----
    if z is not None:
        y = y * F.silu(z.float()).to(dtype_in)

    y = y.to(dtype_in)

    if return_last_state:
        return y, states.to(dtype_in)
    return y


# Alias for selective_scan_ref (same implementation)
selective_scan_ref = selective_scan_fn
