"""Core mathematical primitives for Plato's Key (closed-form Orthogonal Procrustes + global scale).

Implements zero-gradient hidden-state transfer between text encoder representation spaces:
    y_hat = (x - donor_mean) @ R * scale + target_mean

where R is an orthogonal / semi-orthogonal matrix solving the Orthogonal Procrustes problem
via thin SVD of the centered cross-covariance matrix X_c^T Y_c, and `scale` is the closed-form
optimal global isotropic scale factor.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import torch
from safetensors.torch import load_file, save_file


@dataclass
class PlatosKey:
    """Container for a calibrated Plato's Key affine-orthogonal transform."""

    R: torch.Tensor  # [d_donor, d_target]
    scale: torch.Tensor  # [1]
    donor_mean: torch.Tensor  # [d_donor]
    target_mean: torch.Tensor  # [d_target]
    metadata: Dict[str, str]

    @property
    def d_donor(self) -> int:
        return int(self.R.shape[0])

    @property
    def d_target(self) -> int:
        return int(self.R.shape[1])

    def to(self, device: torch.device | str, dtype: Optional[torch.dtype] = None) -> "PlatosKey":
        return PlatosKey(
            R=self.R.to(device=device, dtype=dtype),
            scale=self.scale.to(device=device, dtype=dtype),
            donor_mean=self.donor_mean.to(device=device, dtype=dtype),
            target_mean=self.target_mean.to(device=device, dtype=dtype),
            metadata=self.metadata,
        )


def fit_platos_key(
    x_donor: torch.Tensor,
    x_target: torch.Tensor,
    metadata: Optional[Dict[str, Any]] = None,
    save_dtype: torch.dtype = torch.float32,
) -> PlatosKey:
    """Solve closed-form Orthogonal Procrustes with centering and optimal global scale.

    Minimizes || scale * (X_donor - mu_d) @ R - (X_target - mu_t) ||_F^2
    subject to R having orthonormal rows (d_donor <= d_target) or orthonormal columns (d_donor >= d_target).

    Args:
        x_donor: Tensor of shape [N, d_donor].
        x_target: Tensor of shape [N, d_target].
        metadata: Optional metadata dictionary (values will be stringified for safetensors).
        save_dtype: Floating-point dtype for the returned key tensors.

    Returns:
        Calibrated PlatosKey instance.
    """
    if x_donor.ndim != 2 or x_target.ndim != 2:
        raise ValueError(
            f"Expected 2D tensors [N, D], got x_donor={tuple(x_donor.shape)}, x_target={tuple(x_target.shape)}"
        )
    if x_donor.shape[0] != x_target.shape[0]:
        raise ValueError(
            f"Sample count mismatch: x_donor has {x_donor.shape[0]}, x_target has {x_target.shape[0]}"
        )
    if x_donor.shape[0] < 2:
        raise ValueError("Need at least 2 aligned samples to fit Plato's Key.")

    # Compute SVD in float64 on CPU for maximum numerical accuracy
    xd = x_donor.detach().to(device="cpu", dtype=torch.float64)
    xt = x_target.detach().to(device="cpu", dtype=torch.float64)

    donor_mean = xd.mean(dim=0)
    target_mean = xt.mean(dim=0)

    xd_c = xd - donor_mean
    xt_c = xt - target_mean

    # Cross-covariance M = X_c^T @ Y_c, shape [d_donor, d_target]
    cross_cov = xd_c.T @ xt_c
    u, s, vh = torch.linalg.svd(cross_cov, full_matrices=False)
    R = u @ vh  # [d_donor, d_target]

    # Optimal isotropic scale: trace(S) / ||X_c @ R||_F^2
    # Note: when d_donor <= d_target, R @ R.T = I, so ||X_c @ R||_F^2 == ||X_c||_F^2.
    # Computing ||X_c @ R||_F^2 directly is exact for all (d_donor, d_target) regimes.
    if xd_c.shape[1] <= xt_c.shape[1]:
        denom = xd_c.pow(2).sum()
    else:
        denom = (xd_c @ R).pow(2).sum()

    if denom <= 1e-12:
        scale_val = 1.0
    else:
        scale_val = float((s.sum() / denom).item())

    str_meta: Dict[str, str] = {
        "format": "platos_key_v1",
        "d_donor": str(xd.shape[1]),
        "d_target": str(xt.shape[1]),
        "num_samples": str(xd.shape[0]),
        "scale": f"{scale_val:.8f}",
    }
    if metadata:
        for k, v in metadata.items():
            str_meta[str(k)] = v if isinstance(v, str) else json.dumps(v)

    return PlatosKey(
        R=R.to(dtype=save_dtype).contiguous(),
        scale=torch.tensor([scale_val], dtype=save_dtype),
        donor_mean=donor_mean.to(dtype=save_dtype).contiguous(),
        target_mean=target_mean.to(dtype=save_dtype).contiguous(),
        metadata=str_meta,
    )


def fit_ridge_key(
    x_donor: torch.Tensor,
    x_target: torch.Tensor,
    ridge_lambda: float = 10.0,
    norm_variance: bool = False,
    metadata: Optional[Dict[str, Any]] = None,
    save_dtype: torch.dtype = torch.float16,
) -> PlatosKey:
    """Solve closed-form Ridge regression with centering (zero gradient descent).

    Minimizes || (X_donor - mu_d) @ W - (X_target - mu_t) ||_F^2 + lambda * ||W||_F^2.
    Matches anisotropic per-channel outlier variances of MiniMax-H3's 5120-dim 32B space.
    When `norm_variance=True` (`ridge_norm`), rescales `scale` so projected variance matches target variance.
    """
    if x_donor.ndim != 2 or x_target.ndim != 2:
        raise ValueError("Expected 2D tensors [N, D].")
    if x_donor.shape[0] != x_target.shape[0] or x_donor.shape[0] < 2:
        raise ValueError("Mismatched or insufficient aligned samples.")

    xd = x_donor.detach().to(device="cpu", dtype=torch.float64)
    xt = x_target.detach().to(device="cpu", dtype=torch.float64)

    donor_mean = xd.mean(dim=0)
    target_mean = xt.mean(dim=0)
    xd_c = xd - donor_mean
    xt_c = xt - target_mean

    d_in = xd_c.shape[1]
    gram = xd_c.T @ xd_c
    gram.diagonal().add_(float(ridge_lambda))
    rhs = xd_c.T @ xt_c
    W = torch.linalg.solve(gram, rhs)  # [d_donor, d_target]

    scale_val = 1.0
    if norm_variance:
        pred_norm = (xd_c @ W).pow(2).sum()
        tgt_norm = xt_c.pow(2).sum()
        if pred_norm > 1e-12:
            scale_val = float(torch.sqrt(tgt_norm / pred_norm).item())

    str_meta: Dict[str, str] = {
        "format": "platos_key_v1",
        "method": "ridge_norm" if norm_variance else "ridge",
        "ridge_lambda": str(ridge_lambda),
        "d_donor": str(d_in),
        "d_target": str(xt.shape[1]),
        "num_samples": str(xd.shape[0]),
        "scale": f"{scale_val:.8f}",
    }
    if metadata:
        for k, v in metadata.items():
            str_meta[str(k)] = v if isinstance(v, str) else json.dumps(v)

    return PlatosKey(
        R=W.to(dtype=save_dtype).contiguous(),
        scale=torch.tensor([scale_val], dtype=save_dtype),
        donor_mean=donor_mean.to(dtype=save_dtype).contiguous(),
        target_mean=target_mean.to(dtype=save_dtype).contiguous(),
        metadata=str_meta,
    )


def apply_platos_key(
    x: torch.Tensor,
    key: PlatosKey,
    strength: float = 1.0,
) -> torch.Tensor:
    """Apply a Plato's Key transform to hidden states of shape [..., d_donor].

    Args:
        x: Input hidden states with last dimension == key.d_donor.
        key: Calibrated PlatosKey.
        strength: Blend factor.
            - If d_donor == d_target: linear blend `(1 - strength) * x + strength * mapped`.
            - If d_donor != d_target: interpolates from `target_mean` (strength=0) to `mapped` (strength=1).

    Returns:
        Mapped hidden states of shape [..., d_target] with same device and dtype as `x`.
    """
    if x.ndim == 4:
        # ComfyUI multi-layer CLIP outputs have shape [B, num_layers, T, D] (e.g. Qwen3.5-9B / Gemma 4).
        # Support either multi-layer concatenation (`donor_layers="[...]"` -> [B, T, K*D]) or single tap layer.
        layers_meta = key.metadata.get("donor_layers")
        if layers_meta:
            layer_indices = [int(v) for v in json.loads(layers_meta)]
            x = torch.cat([x[:, idx, :, :] for idx in layer_indices], dim=-1)
        else:
            tap_str = key.metadata.get("donor_layer") or key.metadata.get("tap_layer")
            tap_idx = -1
            if tap_str is not None:
                try:
                    parsed = int(tap_str)
                    if -x.shape[1] <= parsed < x.shape[1]:
                        tap_idx = parsed
                except ValueError:
                    pass
            x = x[:, tap_idx, :, :]

    if x.shape[-1] != key.d_donor:
        dim_hints = {
            1024: "Qwen3.5-0.8B",
            1536: "Gemma-4-E2B",
            2048: "Qwen3.5-2B",
            2560: "Qwen3.5-4B or Gemma-4-E4B",
            3840: "Gemma-4-12B",
            4096: "Qwen3.5-9B",
            5120: "Qwen3.8-27B or Gemma-4-31B",
        }
        got_hint = dim_hints.get(x.shape[-1], f"{x.shape[-1]}-dim encoder")
        key_model = key.metadata.get("donor_model") or dim_hints.get(key.d_donor, f"{key.d_donor}-dim encoder")
        raise ValueError(
            f"Encoder/Key dimension mismatch: your loaded CLIP outputs {x.shape[-1]}-dim "
            f"(likely {got_hint}), but the selected Plato's Key expects {key.d_donor}-dim "
            f"({key_model}). Please select the matching .safetensors key for your loaded CLIP."
        )

    orig_dtype = x.dtype
    work_dtype = torch.float32 if orig_dtype in (torch.float16, torch.bfloat16) else orig_dtype
    device = x.device

    R = key.R.to(device=device, dtype=work_dtype)
    scale = key.scale.to(device=device, dtype=work_dtype)
    donor_mean = key.donor_mean.to(device=device, dtype=work_dtype)
    target_mean = key.target_mean.to(device=device, dtype=work_dtype)

    x_w = x.to(dtype=work_dtype)
    projected = ((x_w - donor_mean) @ R) * scale

    if key.d_donor == key.d_target:
        mapped = projected + target_mean
        if strength != 1.0:
            out = x_w * (1.0 - strength) + mapped * strength
        else:
            out = mapped
    else:
        if strength != 1.0:
            out = target_mean + projected * strength
        else:
            out = projected + target_mean

    return out.to(dtype=orig_dtype)


def evaluate_platos_key(
    x_donor: torch.Tensor,
    x_target: torch.Tensor,
    key: PlatosKey,
) -> Dict[str, float]:
    """Compute validation metrics (cosine similarity, R^2, MSE, relative L2 error) on held-out pairs."""
    with torch.no_grad():
        xd = x_donor.detach().to(device="cpu", dtype=torch.float64)
        xt = x_target.detach().to(device="cpu", dtype=torch.float64)
        key_f64 = key.to(device="cpu", dtype=torch.float64)

        pred = apply_platos_key(xd, key_f64, strength=1.0)

        # Per-sample cosine similarity
        cos_sim = torch.nn.functional.cosine_similarity(pred, xt, dim=-1)
        mean_cos = float(cos_sim.mean().item())
        min_cos = float(cos_sim.min().item())
        p10_cos = float(torch.quantile(cos_sim, 0.10).item())

        # Coefficient of determination R^2
        residual = xt - pred
        ss_res = float(residual.pow(2).sum().item())
        ss_tot = float((xt - xt.mean(dim=0, keepdim=True)).pow(2).sum().item())
        r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 1e-12 else 0.0

        mse = float(residual.pow(2).mean().item())
        rel_l2 = float(residual.norm() / (xt.norm() + 1e-12))

    return {
        "cosine_mean": mean_cos,
        "cosine_p10": p10_cos,
        "cosine_min": min_cos,
        "r2": r2,
        "mse": mse,
        "rel_l2": rel_l2,
    }


def save_platos_key(key: PlatosKey, path: str | Path) -> Path:
    """Save a Plato's Key to a compact `.safetensors` file."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tensors = {
        "R": key.R.detach().cpu().contiguous(),
        "scale": key.scale.detach().cpu().reshape(1).contiguous(),
        "donor_mean": key.donor_mean.detach().cpu().contiguous(),
        "target_mean": key.target_mean.detach().cpu().contiguous(),
    }
    save_file(tensors, str(out_path), metadata=key.metadata)
    return out_path


def load_platos_key(path: str | Path, device: str | torch.device = "cpu") -> PlatosKey:
    """Load a Plato's Key from a `.safetensors` file."""
    from safetensors import safe_open

    in_path = Path(path)
    if not in_path.is_file():
        raise FileNotFoundError(f"Plato's Key file not found: {in_path}")

    tensors = load_file(str(in_path), device=str(device))
    required = ("R", "scale", "donor_mean", "target_mean")
    missing = [k for k in required if k not in tensors]
    if missing:
        raise KeyError(f"Invalid Plato's Key file {in_path}; missing tensors: {missing}")

    with safe_open(str(in_path), framework="pt", device=str(device)) as f:
        metadata = dict(f.metadata() or {})

    return PlatosKey(
        R=tensors["R"],
        scale=tensors["scale"].reshape(1),
        donor_mean=tensors["donor_mean"],
        target_mean=tensors["target_mean"],
        metadata=metadata,
    )


def load_spanflow_state(path: str | Path) -> Optional[Dict[str, torch.Tensor]]:
    """Load optional Plato's Key v2 Span-Flow Connector weights (`spanflow.*`) from a `.safetensors` key."""
    from safetensors import safe_open

    in_path = Path(path)
    if not in_path.is_file():
        return None
    state: Dict[str, torch.Tensor] = {}
    with safe_open(str(in_path), framework="pt", device="cpu") as f:
        for k in f.keys():
            if k.startswith("spanflow."):
                state[k[len("spanflow."):]] = f.get_tensor(k).float()
    return state if state else None


def char_overlap_with_span_pos(
    q_offsets: list[tuple[int, int]],
    d_offsets: list[tuple[int, int]],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build row-stochastic [Tq, Td] char-overlap matrix A and [Tq, 3] relative span positions (rel_start, rel_end, span_ratio)."""
    tq, td = len(q_offsets), len(d_offsets)
    A = torch.zeros((tq, td), dtype=torch.float32)
    pos = torch.zeros((tq, 3), dtype=torch.float32)
    j0 = 0
    for i, (qs, qe) in enumerate(q_offsets):
        if qe <= qs:
            pos[i, 1] = 1.0
            pos[i, 2] = 1.0
            continue
        while j0 < td and d_offsets[j0][1] <= qs:
            j0 += 1
        best_j, best_ov = -1, 0
        ov_sum = 0.0
        for j in range(j0, td):
            ds, de = d_offsets[j]
            if ds >= qe:
                break
            ov = min(qe, de) - max(qs, ds)
            if ov > 0:
                A[i, j] = ov
                ov_sum += ov
                if ov > best_ov:
                    best_ov = ov
                    best_j = j
        if ov_sum > 0:
            A[i] /= ov_sum
            ds, de = d_offsets[best_j]
            d_len = max(1.0, float(de - ds))
            pos[i, 0] = max(0.0, min(1.0, (qs - ds) / d_len))
            pos[i, 1] = max(0.0, min(1.0, (qe - ds) / d_len))
            pos[i, 2] = max(0.0, min(1.0, (qe - qs) / d_len))
        else:
            pos[i, 1] = 1.0
            pos[i, 2] = 1.0
    return A, pos


def _rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps) * weight


def subtoken_bytes_from_offsets(text: str, offsets: list[tuple[int, int]], max_bytes: int = 16) -> torch.Tensor:
    """Encode each target sub-token's exact UTF-8 spelling into [T, max_bytes] uint8 (0=pad, 1..255=byte+1)."""
    out = torch.zeros((len(offsets), max_bytes), dtype=torch.uint8)
    for i, (qs, qe) in enumerate(offsets):
        if qe <= qs:
            continue
        b = text[qs:qe].encode("utf-8", errors="ignore")[:max_bytes]
        for bi, bv in enumerate(b):
            out[i, bi] = bv + 1 if bv < 255 else 255
    return out


def _apply_rope_1d(q: torch.Tensor, k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    T, D = q.shape[2], q.shape[3]
    half = D // 2
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, half, device=q.device, dtype=torch.float32) / half))
    freqs = torch.outer(torch.arange(T, device=q.device, dtype=torch.float32), inv_freq)
    cos = freqs.cos()[None, None, :, :].to(q.dtype)
    sin = freqs.sin()[None, None, :, :].to(q.dtype)

    def _rot(x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x[..., :half], x[..., half:]
        return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)

    return _rot(q), _rot(k)


@torch.no_grad()
def apply_spanflow_connector(
    x_donor: torch.Tensor,
    sf: Dict[str, torch.Tensor],
    pos: Optional[torch.Tensor] = None,
    strength: float = 1.0,
    byte_ids: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Apply Plato's Key v2/v3 Span-Flow Connector (v2.0 Conv, v2.1 Self-Attn, or v3 RoPE+CharSpell)."""
    import torch.nn.functional as _F

    orig_dtype = x_donor.dtype
    dev = x_donor.device
    squeezed = (x_donor.ndim == 2)
    x = x_donor.unsqueeze(0).float() if squeezed else x_donor.float()
    B, T, _ = x.shape

    in_mean = sf["in_mean"].to(dev)
    in_std = sf["in_std"].to(dev)
    out_mean = sf["out_mean"].to(dev)
    out_std = sf["out_std"].to(dev)
    W_std = sf["W_std"].to(dev)
    b_std = sf["b_std"].to(dev)

    xz = (x - in_mean) / in_std
    base_z = xz @ W_std + b_std

    if pos is None:
        p = torch.zeros((B, T, 3), dtype=torch.float32, device=dev)
        p[..., 1] = 1.0
        p[..., 2] = 1.0
    else:
        p = pos.to(device=dev, dtype=torch.float32)
        if p.ndim == 2:
            p = p.unsqueeze(0).expand(B, -1, -1)

    if "byte_emb.weight" in sf:
        # v3 Span-Flow RoPE + CharSpell (3 blocks)
        if byte_ids is None:
            b_t = torch.zeros((B, T, 16), dtype=torch.long, device=dev)
        else:
            b_t = byte_ids.to(device=dev, dtype=torch.long)
            if b_t.ndim == 2:
                b_t = b_t.unsqueeze(0).expand(B, -1, -1)
        C = b_t.shape[-1]
        be = _F.embedding(b_t.reshape(B * T, C), sf["byte_emb.weight"].to(dev), padding_idx=0).transpose(1, 2)
        bc = _F.silu(_F.conv1d(be, sf["byte_conv.weight"].to(dev), sf["byte_conv.bias"].to(dev), padding=1))
        bm = (b_t.reshape(B * T, C) > 0).unsqueeze(1).to(bc.dtype)
        mean_p = (bc * bm).sum(dim=-1) / bm.sum(dim=-1).clamp(min=1.0)
        max_p = bc.masked_fill(bm == 0, -1e4).max(dim=-1).values
        max_p = torch.where(bm.sum(dim=-1) > 0, max_p, torch.zeros_like(max_p))
        sp = _rms_norm(torch.cat([mean_p, max_p], dim=-1), sf["byte_norm.weight"].to(dev)).view(B, T, 128)
        h = _F.linear(torch.cat([xz, p, sp], dim=-1), sf["in_proj.weight"].to(dev), sf["in_proj.bias"].to(dev))
        # Block 1: Conv1d k=3,5 + SwiGLU
        ht = _rms_norm(h, sf["norm1.weight"].to(dev)).transpose(1, 2)
        c3 = _F.conv1d(ht, sf["conv3.weight"].to(dev), sf["conv3.bias"].to(dev), padding=1, groups=h.shape[-1])
        c5 = _F.conv1d(ht, sf["conv5.weight"].to(dev), sf["conv5.bias"].to(dev), padding=2, groups=h.shape[-1])
        h = h + 0.5 * (c3 + c5).transpose(1, 2)
        g1, u1 = _F.linear(_rms_norm(h, sf["norm2.weight"].to(dev)), sf["ffn1_gu.weight"].to(dev)).chunk(2, dim=-1)
        h = h + _F.linear(_F.silu(g1) * u1, sf["ffn1_down.weight"].to(dev))
        # Block 2: 1D RoPE Bidirectional Self-Attention + SwiGLU
        n_heads = 16
        hd = h.shape[-1] // n_heads
        q2, k2, v2 = _F.linear(_rms_norm(h, sf["norm3.weight"].to(dev)), sf["qkv2.weight"].to(dev)).chunk(3, dim=-1)
        q2, k2 = _apply_rope_1d(q2.view(B, T, n_heads, hd).transpose(1, 2), k2.view(B, T, n_heads, hd).transpose(1, 2))
        v2 = v2.view(B, T, n_heads, hd).transpose(1, 2)
        a2 = _F.scaled_dot_product_attention(q2, k2, v2, is_causal=False).transpose(1, 2).contiguous().view(B, T, h.shape[-1])
        h = h + _F.linear(a2, sf["attn_out2.weight"].to(dev))
        g2, u2 = _F.linear(_rms_norm(h, sf["norm4.weight"].to(dev)), sf["ffn2_gu.weight"].to(dev)).chunk(2, dim=-1)
        h = h + _F.linear(_F.silu(g2) * u2, sf["ffn2_down.weight"].to(dev))
        # Block 3: 1D RoPE Bidirectional Self-Attention + SwiGLU -> out_proj
        q3, k3, v3 = _F.linear(_rms_norm(h, sf["norm5.weight"].to(dev)), sf["qkv3.weight"].to(dev)).chunk(3, dim=-1)
        q3, k3 = _apply_rope_1d(q3.view(B, T, n_heads, hd).transpose(1, 2), k3.view(B, T, n_heads, hd).transpose(1, 2))
        v3 = v3.view(B, T, n_heads, hd).transpose(1, 2)
        a3 = _F.scaled_dot_product_attention(q3, k3, v3, is_causal=False).transpose(1, 2).contiguous().view(B, T, h.shape[-1])
        h = h + _F.linear(a3, sf["attn_out3.weight"].to(dev))
        g3, u3 = _F.linear(_rms_norm(h, sf["norm6.weight"].to(dev)), sf["ffn3_gu.weight"].to(dev)).chunk(2, dim=-1)
        delta_z = _F.linear(_F.silu(g3) * u3, sf["out_proj.weight"].to(dev), sf["out_proj.bias"].to(dev))
    elif "qkv.weight" in sf:
        # v2.1 Span-Flow Transformer: Block 1 (Conv1d k=3,5 + SwiGLU) + Block 2 (Bidirectional Self-Attention + SwiGLU)
        h = _F.linear(torch.cat([xz, p], dim=-1), sf["in_proj.weight"].to(dev), sf["in_proj.bias"].to(dev))
        h_n = _rms_norm(h, sf["norm1.weight"].to(dev))
        ht = h_n.transpose(1, 2)
        c3 = _F.conv1d(ht, sf["conv3.weight"].to(dev), sf["conv3.bias"].to(dev), padding=1, groups=h.shape[-1])
        c5 = _F.conv1d(ht, sf["conv5.weight"].to(dev), sf["conv5.bias"].to(dev), padding=2, groups=h.shape[-1])
        h = h + 0.5 * (c3 + c5).transpose(1, 2)
        g1, u1 = _F.linear(_rms_norm(h, sf["norm2.weight"].to(dev)), sf["ffn1_gu.weight"].to(dev)).chunk(2, dim=-1)
        h = h + _F.linear(_F.silu(g1) * u1, sf["ffn1_down.weight"].to(dev))
        q, k, v = _F.linear(_rms_norm(h, sf["norm3.weight"].to(dev)), sf["qkv.weight"].to(dev)).chunk(3, dim=-1)
        n_heads = 16
        hd = h.shape[-1] // n_heads
        q = q.view(B, T, n_heads, hd).transpose(1, 2)
        k = k.view(B, T, n_heads, hd).transpose(1, 2)
        v = v.view(B, T, n_heads, hd).transpose(1, 2)
        a = _F.scaled_dot_product_attention(q, k, v, is_causal=False).transpose(1, 2).contiguous().view(B, T, h.shape[-1])
        h = h + _F.linear(a, sf["attn_out.weight"].to(dev))
        g2, u2 = _F.linear(_rms_norm(h, sf["norm4.weight"].to(dev)), sf["ffn2_gu.weight"].to(dev)).chunk(2, dim=-1)
        delta_z = _F.linear(_F.silu(g2) * u2, sf["out_proj.weight"].to(dev), sf["out_proj.bias"].to(dev))
    else:
        # v2.0 Span-Flow Connector: Conv1d k=3,5 + SwiGLU
        h = _F.linear(torch.cat([xz, p], dim=-1), sf["in_proj.weight"].to(dev), sf["in_proj.bias"].to(dev))
        h = _rms_norm(h, sf["norm1.weight"].to(dev))
        ht = h.transpose(1, 2)
        c3 = _F.conv1d(ht, sf["conv3.weight"].to(dev), sf["conv3.bias"].to(dev), padding=1, groups=h.shape[-1])
        c5 = _F.conv1d(ht, sf["conv5.weight"].to(dev), sf["conv5.bias"].to(dev), padding=2, groups=h.shape[-1])
        h = h + 0.5 * (c3 + c5).transpose(1, 2)
        h = _rms_norm(h, sf["norm2.weight"].to(dev))
        g, u = _F.linear(h, sf["gate_up.weight"].to(dev)).chunk(2, dim=-1)
        delta_z = _F.linear(_F.silu(g) * u, sf["out_proj.weight"].to(dev), sf["out_proj.bias"].to(dev))

    pred = out_mean + float(strength) * ((base_z + delta_z) * out_std)
    out = pred.to(orig_dtype)
    return out.squeeze(0) if squeezed else out
