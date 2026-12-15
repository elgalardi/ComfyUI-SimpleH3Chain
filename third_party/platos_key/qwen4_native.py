"""Native ComfyUI-ops Qwen4 text & vision encoder backend (zero ``transformers`` model dependency).

Adapted from the public ComfyUI Qwen4 implementation by Simon Pinfold (@synap5e) in
Comfy-Org/ComfyUI (GPL-3.0):
https://github.com/Comfy-Org/ComfyUI/commit/cc3bfcc2bbb2ce500fa66615376fbb7acbb388b2

Rewritten to run self-contained on stock ComfyUI's ``MixedPrecisionOps`` (``Linear``,
``MoEExperts``, ``Embedding``, ``Conv1d``) so single-file Qwen4 checkpoints (including
LatentFlow's W4A8 GPTQ / INT8 / FP8 / BF16 ``.safetensors`` files) work without requiring
Hugging Face ``transformers`` from source and without ``mmap`` commit-limit crashes on Windows.

Key optimizations for text-encoder & Plato's Key workloads:
- Skips ``lm_head.*`` and ``mtp.*`` weights completely (~2.55 GiB saved).
- Keeps the 128-shard PLE n-gram table (~19.67 GiB) lazy on disk via ``safe_open``
  (``backend="pread"`` on Windows), reading only the rows needed for the current prompt
  (0 GiB RAM / 0 s startup read for the table).
- Keeps all quantized ``Linear`` and ``MoEExperts`` weights packed as ``QuantizedTensor``
  and runs ``comfy-kitchen`` W4A8 kernels directly on CUDA.
- Supports ``stream_merge="mean"`` and early layer exit so existing Plato's Keys and
  PK-LoRAs (text & vision) match Hugging Face hidden states without retraining.
"""

from __future__ import annotations

import json
import logging
import os
import re
import struct
import sys
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)

QWEN4_PRETOKENIZE_REGEX = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}"
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)


# ------------------------------------------------------------------------------
# Header inspection & detection
# ------------------------------------------------------------------------------

def read_safetensors_header(path: Path) -> Tuple[Dict[str, Any], Dict[str, str]]:
    with open(path, "rb") as f:
        length = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(length))
    metadata = header.pop("__metadata__", None) or {}
    return header, metadata


def is_qwen4_safetensors(path: Path) -> bool:
    """Fast header-only check: True if ``path`` is a Qwen4 single-file checkpoint."""
    try:
        header, _ = read_safetensors_header(Path(path))
    except Exception:
        return False
    for prefix in ("model.language_model.", "model."):
        if f"{prefix}layers.0.attn_hyper_connection.hc_norm.weight" in header and (
            f"{prefix}layers.0.linear_attn.A_log" in header
            or f"{prefix}layers.0.self_attn.indexer.index_qk_proj.weight" in header
        ):
            return True
    return False


def _open_safetensors(path: Path):
    from safetensors import safe_open

    options = {"backend": "pread"} if sys.platform == "win32" else {}
    try:
        return safe_open(str(path), framework="pt", device="cpu", **options)
    except TypeError as exc:
        if options:
            raise RuntimeError("Large Windows checkpoints require safetensors >= 0.8.0.") from exc
        raise


def _qwen4_layer_types(n: int, interval: int = 4) -> List[str]:
    return [("full_attention" if (i + 1) % interval == 0 else "linear_attention") for i in range(n)]


@dataclass
class Qwen4Config:
    vocab_size: int = 248320
    hidden_size: int = 2048
    intermediate_size: int = 6144
    num_hidden_layers: int = 40
    # Hyper-Connections
    hc_count: int = 4
    hc_lowrank: int = 256
    # Full attention params
    num_attention_heads: int = 16
    num_key_value_heads: int = 2
    head_dim: int = 256
    partial_rotary_factor: float = 0.25
    # QSA K-Pool sparse attention params
    indexer_n_heads: int = 4
    indexer_head_dim: int = 128
    indexer_compress_ratio: int = 4
    indexer_budget: int = 2048
    # Linear attention (GatedDeltaNet) params
    linear_num_key_heads: int = 16
    linear_num_value_heads: int = 32
    linear_key_head_dim: int = 128
    linear_value_head_dim: int = 128
    conv_kernel_size: int = 4
    # MoE params
    num_experts: int = 0
    num_experts_per_tok: int = 8
    moe_intermediate_size: int = 512
    shared_expert_intermediate_size: int = 512
    # PLE n-gram table
    ple_layer_idx: int = -1
    ngram_size: int = 3
    ple_n_heads: int = 0
    ple_head_dim: int = 0
    ple_conv_kernel_size: int = 4
    ple_shard_sizes: List[int] = field(default_factory=list)
    ple_fp8: bool = False
    ple_eos_token_id: int = 248044
    ple_image_token_id: int = 248056
    # Shared params
    max_position_embeddings: int = 262144
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10000000.0
    mrope_section: List[int] = field(default_factory=lambda: [11, 11, 10])
    layer_types: List[str] = field(default_factory=lambda: _qwen4_layer_types(40))
    rms_norm_add: bool = True
    mlp_activation: str = "silu"
    qkv_bias: bool = False
    final_norm: bool = True
    # Vision
    has_vision: bool = False
    vision_config: Dict[str, Any] = field(default_factory=dict)
    # Compatibility fields for comfy.text_encoders.llama.MLP
    transformer_type: str = "qwen4"


def _normalize_key(key: str) -> str:
    if key.startswith("model.language_model."):
        key = "model." + key[len("model.language_model."):]
    elif key.startswith("model.visual."):
        key = "visual." + key[len("model.visual."):]
    if key.endswith(".mlp.experts.gate_up_proj") or key.endswith(".mlp.experts.down_proj"):
        key = f"{key}.weight"
    return key


def detect_qwen4_config_from_header(
    header: Dict[str, Any],
    config_json: Optional[Any] = None,
) -> Dict[str, Any]:
    """Infer ``Qwen4Config`` fields from safetensors header shapes + optional config JSON."""
    from comfy.text_encoders.qwen35 import QWEN35_VISION_DEFAULTS

    norm = {_normalize_key(k): v for k, v in header.items()}
    cfg: Dict[str, Any] = {}

    if "model.embed_tokens.weight" in norm:
        s = norm["model.embed_tokens.weight"]["shape"]
        cfg["vocab_size"] = int(s[0])
        cfg["hidden_size"] = int(s[1])

    num_layers = 0
    while f"model.layers.{num_layers}.attn_hyper_connection.hc_norm.weight" in norm:
        num_layers += 1
    if num_layers > 0:
        cfg["num_hidden_layers"] = num_layers
        cfg["layer_types"] = [
            "linear_attention" if f"model.layers.{i}.linear_attn.A_log" in norm else "full_attention"
            for i in range(num_layers)
        ]

    if "model.layers.0.attn_hyper_connection.block_inject_weight.weight" in norm:
        cfg["hc_count"] = int(norm["model.layers.0.attn_hyper_connection.block_inject_weight.weight"]["shape"][0])
    if "model.layers.0.attn_hyper_connection.input_mix_weight_down.weight" in norm:
        cfg["hc_lowrank"] = int(norm["model.layers.0.attn_hyper_connection.input_mix_weight_down.weight"]["shape"][0])

    lin_idx = next((i for i, t in enumerate(cfg.get("layer_types", [])) if t == "linear_attention"), None)
    if lin_idx is not None:
        lp = f"model.layers.{lin_idx}.linear_attn."
        n_v = int(norm[f"{lp}A_log"]["shape"][0])
        v_dim = int(norm[f"{lp}norm.weight"]["shape"][0])
        k_dim = v_dim
        conv_dim = int(norm[f"{lp}in_proj_qkv.weight"]["shape"][0])
        n_k = (conv_dim - n_v * v_dim) // (2 * k_dim)
        cfg["linear_num_value_heads"] = n_v
        cfg["linear_value_head_dim"] = v_dim
        cfg["linear_key_head_dim"] = k_dim
        cfg["linear_num_key_heads"] = n_k
        if f"{lp}conv1d.weight" in norm:
            cfg["conv_kernel_size"] = int(norm[f"{lp}conv1d.weight"]["shape"][-1])

    full_idx = next((i for i, t in enumerate(cfg.get("layer_types", [])) if t != "linear_attention"), None)
    if full_idx is not None:
        ap = f"model.layers.{full_idx}.self_attn."
        head_dim = int(norm[f"{ap}q_norm.weight"]["shape"][0])
        cfg["head_dim"] = head_dim
        cfg["num_attention_heads"] = int(norm[f"{ap}q_proj.weight"]["shape"][0]) // (2 * head_dim)
        cfg["num_key_value_heads"] = int(norm[f"{ap}k_proj.weight"]["shape"][0]) // head_dim
        if f"{ap}indexer.q_layernorm.weight" in norm:
            idx_dim = int(norm[f"{ap}indexer.q_layernorm.weight"]["shape"][0])
            idx_heads = int(norm[f"{ap}indexer.index_qk_proj.weight"]["shape"][0]) // idx_dim - 1
            cfg["indexer_head_dim"] = idx_dim
            cfg["indexer_n_heads"] = idx_heads
        else:
            cfg["indexer_n_heads"] = 0
            cfg["indexer_head_dim"] = 0
            cfg["indexer_compress_ratio"] = 0

    if "model.layers.0.mlp.gate.weight" in norm:
        cfg["num_experts"] = int(norm["model.layers.0.mlp.gate.weight"]["shape"][0])
        if "model.layers.0.mlp.experts.gate_up_proj.weight" in norm:
            s = norm["model.layers.0.mlp.experts.gate_up_proj.weight"]["shape"]
            cfg["moe_intermediate_size"] = int(s[1] // 2 if len(s) == 3 else s[0] // (2 * cfg["num_experts"]))
        if "model.layers.0.mlp.shared_expert.gate_proj.weight" in norm:
            cfg["shared_expert_intermediate_size"] = int(norm["model.layers.0.mlp.shared_expert.gate_proj.weight"]["shape"][0])
    elif "model.layers.0.mlp.gate_proj.weight" in norm:
        cfg["num_experts"] = 0
        cfg["intermediate_size"] = int(norm["model.layers.0.mlp.gate_proj.weight"]["shape"][0])

    for i in range(cfg.get("num_hidden_layers", 0)):
        pp = f"model.layers.{i}.ple."
        if f"{pp}ple_embedding.layer_multipliers" in norm:
            cfg["ple_layer_idx"] = i
            cfg["ngram_size"] = int(norm[f"{pp}ple_embedding.layer_multipliers"]["shape"][0])
            cfg["ple_n_heads"] = int(norm[f"{pp}ple_embedding.ngram_heads_offsets"]["shape"][0])
            if f"{pp}conv1d.weight" in norm:
                cfg["ple_conv_kernel_size"] = int(norm[f"{pp}conv1d.weight"]["shape"][-1])
            if f"{pp}ple_embedding.ngram_embedding.shard_0.weight" in norm:
                shard_sizes = []
                s_idx = 0
                while f"{pp}ple_embedding.ngram_embedding.shard_{s_idx}.weight" in norm:
                    info = norm[f"{pp}ple_embedding.ngram_embedding.shard_{s_idx}.weight"]
                    shard_sizes.append(int(info["shape"][0]))
                    if s_idx == 0:
                        cfg["ple_head_dim"] = int(info["shape"][1])
                        cfg["ple_fp8"] = info["dtype"] in ("F8_E4M3", "F8_E5M2")
                    s_idx += 1
                cfg["ple_shard_sizes"] = shard_sizes
            elif f"{pp}ple_embedding.ngram_embedding.weight" in norm:
                info = norm[f"{pp}ple_embedding.ngram_embedding.weight"]
                cfg["ple_shard_sizes"] = [int(info["shape"][0])]
                cfg["ple_head_dim"] = int(info["shape"][1])
                cfg["ple_fp8"] = info["dtype"] in ("F8_E4M3", "F8_E5M2")
            break

    if "visual.patch_embed.proj.weight" in norm:
        cfg["has_vision"] = True
        ps = norm["visual.patch_embed.proj.weight"]["shape"]
        v_hidden = int(ps[0])
        v_cfg = {
            **QWEN35_VISION_DEFAULTS,
            "hidden_size": v_hidden,
            "in_channels": int(ps[1]),
            "temporal_patch_size": int(ps[2]),
            "patch_size": int(ps[3]),
            "out_hidden_size": cfg.get("hidden_size", Qwen4Config.hidden_size),
        }
        if "visual.pos_embed.weight" in norm:
            v_cfg["num_position_embeddings"] = int(norm["visual.pos_embed.weight"]["shape"][0])
        v_depth = 0
        while f"visual.blocks.{v_depth}.mlp.linear_fc1.weight" in norm:
            v_depth += 1
        if v_depth > 0:
            v_cfg["depth"] = v_depth
            v_cfg["intermediate_size"] = int(norm["visual.blocks.0.mlp.linear_fc1.weight"]["shape"][0])
        if "visual.merger.linear_fc1.weight" in norm:
            merge_dim = int(norm["visual.merger.linear_fc1.weight"]["shape"][0])
            v_cfg["spatial_merge_size"] = int(round((merge_dim // v_hidden) ** 0.5))
        if v_hidden == 768:
            v_cfg["num_heads"] = 12
        cfg["vision_config"] = v_cfg
    else:
        cfg["has_vision"] = False

    if config_json is not None:
        raw = json.loads(config_json) if isinstance(config_json, str) else dict(config_json)
        text_cfg = raw.get("text_config", raw)
        rope_params = text_cfg.get("rope_parameters", {})
        if isinstance(rope_params, dict) and "full_attention" in rope_params and isinstance(rope_params["full_attention"], dict):
            rope_params = {**rope_params, **rope_params["full_attention"]}

        direct_keys = (
            "indexer_compress_ratio",
            "indexer_budget",
            "num_experts_per_tok",
            "rms_norm_eps",
            "max_position_embeddings",
            "rope_theta",
            "partial_rotary_factor",
            "mrope_section",
            "ple_eos_token_id",
            "ple_image_token_id",
        )
        for key in direct_keys:
            if key in text_cfg and text_cfg[key] is not None:
                cfg[key] = text_cfg[key]
            elif key in raw and raw[key] is not None:
                cfg[key] = raw[key]
        for rkey in ("rope_theta", "partial_rotary_factor", "mrope_section"):
            if rkey in rope_params and rope_params[rkey] is not None:
                cfg[rkey] = rope_params[rkey]
        if "eos_token_id" in text_cfg and "ple_eos_token_id" not in cfg:
            eos = text_cfg["eos_token_id"]
            cfg["ple_eos_token_id"] = int(eos[-1] if isinstance(eos, list) else eos)
        elif "eos_token_id" in raw and "ple_eos_token_id" not in cfg:
            eos = raw["eos_token_id"]
            cfg["ple_eos_token_id"] = int(eos[-1] if isinstance(eos, list) else eos)
        if "image_token_id" in raw and "ple_image_token_id" not in cfg:
            cfg["ple_image_token_id"] = int(raw["image_token_id"])
        elif "image_token_id" in text_cfg and "ple_image_token_id" not in cfg:
            cfg["ple_image_token_id"] = int(text_cfg["image_token_id"])
        if "vision_config" in raw and isinstance(raw["vision_config"], dict) and cfg.get("has_vision"):
            vc = raw["vision_config"]
            if "num_heads" in vc:
                cfg["vision_config"]["num_heads"] = int(vc["num_heads"])

    head_dim = cfg.get("head_dim", Qwen4Config.head_dim)
    prf = cfg.get("partial_rotary_factor", Qwen4Config.partial_rotary_factor)
    rot_pairs = int(head_dim * prf) // 2
    mrope = cfg.get("mrope_section", [11, 11, 10])
    if sum(mrope) != rot_pairs and rot_pairs > 0:
        w = rot_pairs // 3
        h = rot_pairs // 3
        t = rot_pairs - h - w
        cfg["mrope_section"] = [t, h, w]

    return cfg


# ------------------------------------------------------------------------------
# Core Qwen4 Architecture (using comfy.ops)
# ------------------------------------------------------------------------------

class GroupedRMSNorm(nn.Module):
    def __init__(self, num_streams: int, dim: int, eps: float = 1e-6, add: bool = True, device=None, dtype=None):
        super().__init__()
        self.num_streams = num_streams
        self.dim = dim
        self.eps = eps
        self.add = add
        self.weight = nn.Parameter(torch.empty(num_streams, dim, device=device, dtype=dtype), requires_grad=False)

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs):
        w_key = f"{prefix}weight"
        if w_key in state_dict and state_dict[w_key].ndim == 1 and state_dict[w_key].numel() == self.num_streams * self.dim:
            state_dict[w_key] = state_dict[w_key].view(self.num_streams, self.dim)
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        import comfy.model_management
        x_f = x.float()
        inv_rms = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        w = comfy.model_management.cast_to_device(self.weight, x.device, torch.float32)
        if self.add:
            w = w + 1.0
        return (x_f * inv_rms * w).to(x.dtype)


class HyperConnection(nn.Module):
    def __init__(self, config: Qwen4Config, has_inject: bool = True, device=None, dtype=None, ops=None):
        super().__init__()
        import comfy.ops
        self.hc_count = config.hc_count
        self.hidden_size = config.hidden_size
        self.hc_lowrank = config.hc_lowrank
        self.has_inject = has_inject
        hc_dim = self.hc_count * self.hidden_size

        self.hc_norm = GroupedRMSNorm(self.hc_count, self.hidden_size, eps=config.rms_norm_eps, add=True, device=device, dtype=dtype)
        self.input_mix_weight_down = ops.Linear(hc_dim, self.hc_lowrank, bias=False, device=device, dtype=dtype)
        self.input_mix_weight_up = ops.Linear(self.hc_lowrank, hc_dim, bias=False, device=device, dtype=dtype)
        if has_inject:
            self.block_inject_weight = ops.Linear(hc_dim, self.hc_count, bias=False, device=device, dtype=dtype)
            self.combined_down_inject = comfy.ops.CombinedLinear((self.input_mix_weight_down, self.block_inject_weight))
        else:
            self.block_inject_weight = None
            self.combined_down_inject = None

    def pre_mix(self, x: torch.Tensor):
        batch, seq_len, c, d = x.shape
        xn = self.hc_norm(x)
        xn_flat = xn.reshape(batch, seq_len, c * d)
        inv_c = 1.0 / self.hc_count

        if self.has_inject:
            use_combined = not (self.input_mix_weight_down._forward_hooks or self.block_inject_weight._forward_hooks)
            combined = self.combined_down_inject.forward(xn_flat) if use_combined else NotImplemented
            if combined is NotImplemented:
                down = self.input_mix_weight_down(xn_flat)
                inject_raw = self.block_inject_weight(xn_flat)
            else:
                down, inject_raw = combined.split((self.hc_lowrank, self.hc_count), dim=-1)
            inject = inject_raw.float() * inv_c
        else:
            down = self.input_mix_weight_down(xn_flat)
            inject = None

        lo = F.silu(down.float() * inv_c).to(x.dtype)
        gate = self.input_mix_weight_up(lo).view(batch, seq_len, c, d)
        mixed = (xn.float() * torch.sigmoid(gate.float())).mean(dim=2).to(x.dtype)
        return mixed, inject

    def post_combine(self, x: torch.Tensor, block_out: torch.Tensor, inject: torch.Tensor) -> torch.Tensor:
        w = (2.0 * torch.sigmoid(inject)).to(x.dtype).unsqueeze(-1)
        return x + block_out.unsqueeze(2) * w


def _l2_norm(x: torch.Tensor, eps: float) -> torch.Tensor:
    return x * torch.rsqrt((x * x).sum(dim=-1, keepdim=True) + eps)


def _chunk_gated_delta_rule(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    eps: float = 1e-6,
    chunk_size: int = 64,
):
    initial_dtype = query.dtype
    query, key, value, beta, g = [x.transpose(1, 2).contiguous().to(torch.float32) for x in (query, key, value, beta, g)]
    query = _l2_norm(query, eps)
    key = _l2_norm(key, eps)

    batch_size, num_heads, sequence_length, k_head_dim = key.shape
    v_head_dim = value.shape[-1]
    pad_size = (chunk_size - sequence_length % chunk_size) % chunk_size
    if pad_size > 0:
        query = F.pad(query, (0, 0, 0, pad_size))
        key = F.pad(key, (0, 0, 0, pad_size))
        value = F.pad(value, (0, 0, 0, pad_size))
        beta = F.pad(beta, (0, pad_size))
        g = F.pad(g, (0, pad_size))
    total_sequence_length = sequence_length + pad_size
    query = query * (1.0 / (k_head_dim ** 0.5))

    v_beta = value * beta.unsqueeze(-1)
    k_beta = key * beta.unsqueeze(-1)
    query, key, value, k_beta, v_beta = [
        x.reshape(x.shape[0], x.shape[1], -1, chunk_size, x.shape[-1])
        for x in (query, key, value, k_beta, v_beta)
    ]
    g = g.reshape(g.shape[0], g.shape[1], -1, chunk_size)
    mask = torch.triu(torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=query.device), diagonal=0)

    g = g.cumsum(dim=-1)
    decay_mask = ((g.unsqueeze(-1) - g.unsqueeze(-2)).tril().exp().float()).tril()
    attn = -((k_beta @ key.transpose(-1, -2)) * decay_mask).masked_fill(mask, 0)
    for i in range(1, chunk_size):
        row = attn[..., i, :i].clone()
        sub = attn[..., :i, :i].clone()
        attn[..., i, :i] = row + (row.unsqueeze(-1) * sub).sum(-2)
    attn = attn + torch.eye(chunk_size, dtype=attn.dtype, device=attn.device)
    value = attn @ v_beta
    k_cumdecay = attn @ (k_beta * g.exp().unsqueeze(-1))
    last_recurrent_state = torch.zeros(batch_size, num_heads, k_head_dim, v_head_dim, device=value.device, dtype=torch.float32)
    core_attn_out = torch.zeros_like(value)
    mask = torch.triu(torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=query.device), diagonal=1)

    for i in range(0, total_sequence_length // chunk_size):
        q_i, k_i, v_i = query[:, :, i], key[:, :, i], value[:, :, i]
        attn = (q_i @ k_i.transpose(-1, -2) * decay_mask[:, :, i]).masked_fill_(mask, 0)
        v_prime = (k_cumdecay[:, :, i]) @ last_recurrent_state
        v_new = v_i - v_prime
        attn_inter = (q_i * g[:, :, i, :, None].exp()) @ last_recurrent_state
        core_attn_out[:, :, i] = attn_inter + attn @ v_new
        last_recurrent_state = (
            last_recurrent_state * g[:, :, i, -1, None, None].exp()
            + (k_i * (g[:, :, i, -1, None] - g[:, :, i]).exp()[..., None]).transpose(-1, -2) @ v_new
        )

    core_attn_out = core_attn_out.reshape(batch_size, num_heads, -1, v_head_dim)
    core_attn_out = core_attn_out[:, :, :sequence_length]
    return core_attn_out.transpose(1, 2).contiguous().to(initial_dtype)


class RMSNormSigmoidGated(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6, device=None, dtype=None):
        super().__init__()
        from comfy.text_encoders.llama import RMSNorm
        self._norm = RMSNorm(dim, eps=eps, add=False, device=device, dtype=dtype)

    @property
    def weight(self):
        return self._norm.weight

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs):
        w_key = f"{prefix}weight"
        if w_key in state_dict:
            state_dict[f"{prefix}_norm.weight"] = state_dict.pop(w_key)
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs)

    def forward(self, x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        return self._norm(x) * torch.sigmoid(gate.float()).to(x.dtype)


class Qwen4GatedDeltaNet(nn.Module):
    def __init__(self, config: Qwen4Config, device=None, dtype=None, ops=None):
        super().__init__()
        import comfy.ops
        hidden = config.hidden_size
        self.num_key_heads = config.linear_num_key_heads
        self.num_value_heads = config.linear_num_value_heads
        self.key_head_dim = config.linear_key_head_dim
        self.value_head_dim = config.linear_value_head_dim
        self.conv_kernel_size = config.conv_kernel_size
        self.rms_norm_eps = config.rms_norm_eps

        self.key_dim = self.num_key_heads * self.key_head_dim
        self.value_dim = self.num_value_heads * self.value_head_dim
        self.conv_dim = self.key_dim * 2 + self.value_dim

        self.in_proj_qkv = ops.Linear(hidden, self.conv_dim, bias=False, device=device, dtype=dtype)
        self.in_proj_z = ops.Linear(hidden, self.value_dim, bias=False, device=device, dtype=dtype)
        self.combined_qkvz = comfy.ops.CombinedLinear((self.in_proj_qkv, self.in_proj_z))
        self.in_proj_b = ops.Linear(hidden, self.num_value_heads, bias=False, device=device, dtype=dtype)
        self.in_proj_a = ops.Linear(hidden, self.num_value_heads, bias=False, device=device, dtype=dtype)
        self.out_proj = ops.Linear(self.value_dim, hidden, bias=False, device=device, dtype=dtype)

        self.dt_bias = nn.Parameter(torch.empty(self.num_value_heads, device=device, dtype=dtype), requires_grad=False)
        self.A_log = nn.Parameter(torch.empty(self.num_value_heads, device=device, dtype=dtype), requires_grad=False)

        self.conv1d = ops.Conv1d(
            in_channels=self.conv_dim,
            out_channels=self.conv_dim,
            bias=False,
            kernel_size=self.conv_kernel_size,
            groups=self.conv_dim,
            padding=self.conv_kernel_size - 1,
            device=device,
            dtype=dtype,
        )
        self.norm = RMSNormSigmoidGated(self.value_head_dim, eps=config.rms_norm_eps, device=device, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        import comfy.model_management
        batch_size, seq_len, _ = x.shape

        use_combined = not (self.in_proj_qkv._forward_hooks or self.in_proj_z._forward_hooks)
        qkvz = self.combined_qkvz.forward(x) if use_combined else NotImplemented
        if qkvz is NotImplemented:
            proj = self.in_proj_qkv(x)
            z = self.in_proj_z(x)
        else:
            proj, z = qkvz.split((self.conv_dim, self.value_dim), dim=-1)

        b = self.in_proj_b(x)
        a = self.in_proj_a(x)

        mixed_qkv = F.silu(self.conv1d(proj.transpose(1, 2))[:, :, :seq_len]).transpose(1, 2)
        query, key, value = mixed_qkv.split([self.key_dim, self.key_dim, self.value_dim], dim=-1)

        g_decay = -comfy.model_management.cast_to_device(self.A_log, x.device, torch.float32).exp()
        dt_bias = comfy.model_management.cast_to_device(self.dt_bias, x.device, torch.float32)
        beta = b.float().sigmoid()
        g = g_decay * F.softplus(a.float() + dt_bias)

        query = query.reshape(batch_size, seq_len, self.num_key_heads, self.key_head_dim)
        key = key.reshape(batch_size, seq_len, self.num_key_heads, self.key_head_dim)
        value = value.reshape(batch_size, seq_len, self.num_value_heads, self.value_head_dim)
        if self.num_value_heads != self.num_key_heads:
            rep = self.num_value_heads // self.num_key_heads
            query = query.repeat_interleave(rep, dim=2)
            key = key.repeat_interleave(rep, dim=2)

        core_attn_out = _chunk_gated_delta_rule(query, key, value, g=g, beta=beta, eps=self.rms_norm_eps)
        core_attn_out = self.norm(
            core_attn_out.reshape(-1, self.value_head_dim),
            z.reshape(-1, self.value_head_dim),
        )
        return self.out_proj(core_attn_out.reshape(batch_size, seq_len, -1))


class QSAIndexer(nn.Module):
    def __init__(self, config: Qwen4Config, device=None, dtype=None, ops=None):
        super().__init__()
        from comfy.text_encoders.llama import RMSNorm
        self.num_heads = config.indexer_n_heads
        self.head_dim = config.indexer_head_dim
        self.index_qk_proj = ops.Linear(
            config.hidden_size,
            (self.num_heads + 1) * self.head_dim,
            bias=False,
            device=device,
            dtype=dtype,
        )
        self.q_layernorm = RMSNorm(self.head_dim, eps=config.rms_norm_eps, add=True, device=device, dtype=dtype)
        self.k_layernorm = RMSNorm(self.head_dim, eps=config.rms_norm_eps, add=True, device=device, dtype=dtype)


class Qwen4Attention(nn.Module):
    def __init__(self, config: Qwen4Config, device=None, dtype=None, ops=None):
        super().__init__()
        import comfy.ops
        from comfy.ldm.modules.attention import ComfyAttention
        from comfy.text_encoders.llama import RMSNorm

        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.hidden_size = config.hidden_size
        self.inner_size = self.num_heads * self.head_dim
        self.rotary_dim = int(self.head_dim * config.partial_rotary_factor)
        self.rope_theta = config.rope_theta
        self.mrope_section = config.mrope_section
        self.compress_ratio = config.indexer_compress_ratio
        self.indexer_budget = config.indexer_budget

        self.q_proj = ops.Linear(config.hidden_size, self.inner_size * 2, bias=config.qkv_bias, device=device, dtype=dtype)
        self.k_proj = ops.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=config.qkv_bias, device=device, dtype=dtype)
        self.v_proj = ops.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=config.qkv_bias, device=device, dtype=dtype)
        self.combined_qkv = comfy.ops.CombinedLinear((self.q_proj, self.k_proj, self.v_proj))
        self.o_proj = ops.Linear(self.inner_size, config.hidden_size, bias=False, device=device, dtype=dtype)

        self.q_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps, add=True, device=device, dtype=dtype)
        self.k_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps, add=True, device=device, dtype=dtype)
        self.comfy_attention = ComfyAttention()

        if config.indexer_n_heads > 0 and config.indexer_head_dim > 0:
            self.indexer = QSAIndexer(config, device=device, dtype=dtype, ops=ops)
        else:
            self.indexer = None

    def _run_attention(self, xq, xk, xv, mask, optimized_attention):
        from comfy.ldm.modules.attention import AttentionTensorContainer
        gqa_kwargs = {"enable_gqa": True} if self.num_heads != self.num_kv_heads else {}
        q, k, v = map(AttentionTensorContainer, (xq, xk, xv))
        return optimized_attention(
            q, k, v, self.num_heads, mask=mask, skip_reshape=True,
            preferred_attention=self.comfy_attention, **gqa_kwargs,
        )

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        freqs_cis=None,
        optimized_attention=None,
        position_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        from comfy.ldm.modules.attention import optimized_attention_for_device
        from comfy.text_encoders.llama import precompute_freqs_cis
        from comfy.text_encoders.qwen35 import apply_partial_rope

        batch_size, seq_length, _ = x.shape

        use_combined = not (self.q_proj._forward_hooks or self.k_proj._forward_hooks or self.v_proj._forward_hooks)
        qkv = self.combined_qkv.forward(x) if use_combined else NotImplemented
        if qkv is NotImplemented:
            qg = self.q_proj(x)
            xk = self.k_proj(x)
            xv = self.v_proj(x)
        else:
            kv_size = self.num_kv_heads * self.head_dim
            qg, xk, xv = qkv.split((self.inner_size * 2, kv_size, kv_size), dim=-1)

        qg = qg.view(batch_size, seq_length, self.num_heads, self.head_dim * 2)
        xq, gate = qg[..., :self.head_dim], qg[..., self.head_dim:]
        gate = gate.reshape(batch_size, seq_length, -1)

        xq = self.q_norm(xq).transpose(1, 2)
        xk = self.k_norm(xk.view(batch_size, seq_length, self.num_kv_heads, self.head_dim)).transpose(1, 2)
        xv = xv.view(batch_size, seq_length, self.num_kv_heads, self.head_dim).transpose(1, 2)

        xq, xk = apply_partial_rope(xq, xk, freqs_cis, self.rotary_dim)

        use_qsa = self.indexer is not None and self.compress_ratio > 1 and self.indexer_budget > 0
        k_top = (self.indexer_budget // self.compress_ratio) if use_qsa else 0
        n_pools = (seq_length // self.compress_ratio) if use_qsa else 0

        if not use_qsa or n_pools <= k_top:
            output = self._run_attention(xq, xk, xv, attention_mask, optimized_attention)
        else:
            R = self.compress_ratio
            idx_dim = self.indexer.head_dim
            idx_heads = self.indexer.num_heads
            qk_idx = self.indexer.index_qk_proj(x)
            q_idx_raw, k_raw = qk_idx.split((idx_heads * idx_dim, idx_dim), dim=-1)
            if position_ids is None:
                pos_3d = torch.arange(seq_length, device=x.device, dtype=torch.long).unsqueeze(0).expand(3, seq_length).contiguous()
            elif position_ids.shape[0] == 1:
                pos_3d = position_ids.to(device=x.device, dtype=torch.long).expand(3, seq_length).contiguous()
            else:
                pos_3d = position_ids[:3].to(device=x.device, dtype=torch.long).contiguous()

            raw_blocks = k_raw[:, : n_pools * R].view(batch_size, n_pools, R, idx_dim)
            k_mean = raw_blocks.float().mean(dim=2).to(x.dtype)
            k_normed = self.indexer.k_layernorm(k_mean).unsqueeze(1)
            pool_pos = pos_3d[:, : n_pools * R : R]
            pool_freqs = precompute_freqs_cis(
                self.rotary_dim, pool_pos, self.rope_theta,
                rope_dims=self.mrope_section, interleaved_mrope=True, device=x.device,
            )
            k_rot, _ = apply_partial_rope(k_normed, k_normed, pool_freqs, self.rotary_dim)
            k_pools = k_rot.squeeze(1)

            q_idx = self.indexer.q_layernorm(q_idx_raw.view(batch_size, seq_length, idx_heads, idx_dim)).transpose(1, 2)
            q_idx, _ = apply_partial_rope(q_idx, q_idx, freqs_cis, self.rotary_dim)

            dots = torch.einsum("bhsd,bpd->bhsp", q_idx.float(), k_pools.float())
            scores = F.relu(dots).sum(dim=1) * (idx_dim ** -0.5)

            ranks = torch.arange(seq_length, device=x.device)
            vis_pools = (ranks + 1) // R
            pool_ids = torch.arange(n_pools, device=x.device)
            causal_pool = pool_ids.unsqueeze(0) < vis_pools.unsqueeze(1)
            scores = scores.masked_fill(~causal_pool.unsqueeze(0), float("-inf"))

            n_select = min(n_pools, k_top)
            top_vals, top_idx = torch.topk(scores, k=n_select, dim=-1)
            top_valid = torch.isfinite(top_vals)

            pool_keep = torch.zeros((batch_size, seq_length, n_pools), dtype=torch.bool, device=x.device)
            pool_keep.scatter_(-1, top_idx, top_valid)
            pool_token_keep = pool_keep.repeat_interleave(R, dim=-1)
            if n_pools * R < seq_length:
                pool_token_keep = F.pad(pool_token_keep, (0, seq_length - n_pools * R), value=False)

            k_pos = torch.arange(seq_length, device=x.device).unsqueeze(0)
            tail_start = vis_pools.unsqueeze(1) * R
            tail_keep = (k_pos >= tail_start) & (k_pos <= ranks.unsqueeze(1))

            keep = (pool_token_keep | tail_keep.unsqueeze(0)).unsqueeze(1)
            neg_inf = torch.finfo(xq.dtype).min / 4
            qsa_mask = torch.zeros((batch_size, 1, seq_length, seq_length), dtype=xq.dtype, device=x.device)
            qsa_mask.masked_fill_(~keep, neg_inf)
            if attention_mask is not None:
                qsa_mask = qsa_mask + attention_mask
            sparse_attn = optimized_attention_for_device(x.device, mask=True, small_input=True)
            output = self._run_attention(xq, xk, xv, qsa_mask, sparse_attn)

        output = output * torch.sigmoid(gate.float()).to(output.dtype)
        return self.o_proj(output)


class Qwen4Experts(nn.Module):
    def __init__(self, config: Qwen4Config, device=None, dtype=None, ops=None):
        super().__init__()
        self.num_experts = config.num_experts
        self.gate_up_proj = ops.MoEExperts(
            num_experts=config.num_experts,
            in_features=config.hidden_size,
            out_features=2 * config.moe_intermediate_size,
            bias=False,
            device=device,
            dtype=dtype,
        )
        self.down_proj = ops.MoEExperts(
            num_experts=config.num_experts,
            in_features=config.moe_intermediate_size,
            out_features=config.hidden_size,
            bias=False,
            device=device,
            dtype=dtype,
        )

    def forward(self, x: torch.Tensor, topk_idx: torch.Tensor, topk_weight: torch.Tensor) -> torch.Tensor:
        import comfy.ops
        from comfy.text_encoders.llama import moe_experts_forward
        return moe_experts_forward(
            x, topk_idx, topk_weight, self.num_experts,
            self.gate_up_proj, self.down_proj, comfy.ops._swiglu_eager,
        )


class Qwen4SparseMoe(nn.Module):
    def __init__(self, config: Qwen4Config, device=None, dtype=None, ops=None):
        super().__init__()
        from comfy.text_encoders.llama import MLP
        self.num_experts = config.num_experts
        self.top_k = config.num_experts_per_tok
        self.gate = ops.Linear(config.hidden_size, config.num_experts, bias=False, device=device, dtype=dtype)
        self.experts = Qwen4Experts(config, device=device, dtype=dtype, ops=ops)
        self.shared_expert = MLP(config, device=device, dtype=dtype, ops=ops, intermediate_size=config.shared_expert_intermediate_size)
        self.shared_expert_gate = ops.Linear(config.hidden_size, 1, bias=False, device=device, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, seq_len, hidden = x.shape
        flat = x.reshape(-1, hidden)
        router_logits = self.gate(flat).float()
        probs = F.softmax(router_logits, dim=-1)
        topk_weight, topk_idx = torch.topk(probs, k=self.top_k, dim=-1)
        topk_weight = (topk_weight / topk_weight.sum(dim=-1, keepdim=True)).to(flat.dtype)
        routed = self.experts(flat, topk_idx, topk_weight).view(batch, seq_len, hidden)
        se = self.shared_expert
        if getattr(se, "gate_proj", None) is not None and (se.gate_proj._forward_hooks or se.up_proj._forward_hooks):
            se_out = se.down_proj(se.activation(se.gate_proj(x)) * se.up_proj(x))
        else:
            se_out = se(x, norm=None)
        shared = torch.sigmoid(self.shared_expert_gate(x).float()).to(x.dtype) * se_out
        return routed + shared


# ------------------------------------------------------------------------------
# Lazy Disk-Backed Sharded Host Embedding (0 RAM / 0 VRAM for 20 GB n-gram table)
# ------------------------------------------------------------------------------

class LazyShardedHostEmbedding(nn.Module):
    """Reads only the requested n-gram rows directly from the safetensors file on CPU.

    Overrides ``_apply`` so ``model.to("cuda")`` never copies the 20 GB table to VRAM.
    """

    def __init__(self, shard_sizes: List[int], head_dim: int):
        super().__init__()
        self.shard_sizes = list(shard_sizes)
        self.head_dim = head_dim
        self.offsets = np.cumsum([0] + self.shard_sizes[:-1]).tolist() if shard_sizes else []
        self._path: Optional[Path] = None
        self._shard_keys: List[Tuple[str, Optional[str]]] = []
        self._global_scale_key: Optional[str] = None
        self._global_scale: Optional[torch.Tensor] = None
        self._handle = None
        self._cached_shards: Dict[int, Tuple[Any, Any]] = {}
        self._header_info: Dict[str, Tuple[int, int, str, List[int]]] = {}
        self._data_base: int = 0
        self._bin_file = None

    def bind_file(
        self,
        path: Path,
        shard_keys: List[Tuple[str, Optional[str]]],
        global_scale_key: Optional[str] = None,
    ) -> None:
        self._close()
        self._path = Path(path)
        self._shard_keys = list(shard_keys)
        self._global_scale_key = global_scale_key
        self._global_scale = None
        with open(self._path, "rb") as f:
            hdr_len = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hdr_len))
            self._data_base = 8 + hdr_len
            for wk, sk in self._shard_keys:
                for k in (wk, sk):
                    if k and k in hdr:
                        e = hdr[k]
                        self._header_info[k] = (
                            self._data_base + int(e["data_offsets"][0]),
                            self._data_base + int(e["data_offsets"][1]),
                            e["dtype"],
                            e["shape"],
                        )

    def _close(self) -> None:
        try:
            self._cached_shards.clear()
        except Exception:
            pass
        h = self.__dict__.get("_handle")
        if h is not None:
            try:
                h.__exit__(None, None, None)
            except Exception:
                pass
            object.__setattr__(self, "_handle", None)
        bf = self.__dict__.get("_bin_file")
        if bf is not None:
            try:
                bf.close()
            except Exception:
                pass
            object.__setattr__(self, "_bin_file", None)

    def _read_rows_direct(self, key: str, unique_rows: np.ndarray) -> torch.Tensor:
        """Fast direct seek+read for specific rows on Windows (avoids mmap commit limit & safetensors slice overhead)."""
        start_off, _, dtype_str, shape = self._header_info[key]
        dtype_map = {
            "I8": (torch.int8, 1),
            "U8": (torch.uint8, 1),
            "F8_E4M3": (torch.float8_e4m3fn, 1),
            "F8_E5M2": (torch.float8_e5m2, 1),
            "BF16": (torch.bfloat16, 2),
            "F16": (torch.float16, 2),
            "F32": (torch.float32, 4),
        }
        tdtype, elem_size = dtype_map[dtype_str]
        cols = int(shape[1]) if len(shape) > 1 else 1
        row_bytes = cols * elem_size
        if self._bin_file is None:
            self._bin_file = open(self._path, "rb", buffering=0)
        buf = bytearray(len(unique_rows) * row_bytes)
        mv = memoryview(buf)
        bf = self._bin_file
        for i, r in enumerate(unique_rows.tolist()):
            bf.seek(start_off + r * row_bytes)
            n = bf.readinto(mv[i * row_bytes : (i + 1) * row_bytes])
            if n != row_bytes:
                raise IOError(f"Short read on {key} row {r}: got {n}/{row_bytes} bytes")
        raw = torch.frombuffer(buf, dtype=torch.uint8).view(tdtype)
        return raw.reshape(len(unique_rows), cols) if len(shape) > 1 else raw.reshape(len(unique_rows))

    def __del__(self):
        self._close()

    def _ensure_handle(self):
        if self._handle is None:
            h = _open_safetensors(self._path)
            h.__enter__()
            self._handle = h
        return self._handle

    def _get_shard(self, s_int: int):
        cached = self._cached_shards.get(s_int)
        if cached is not None:
            return cached
        handle = self._ensure_handle()
        w_key, sc_key = self._shard_keys[s_int]
        if sys.platform == "win32":
            w_obj = handle.get_slice(w_key)
            sc_obj = handle.get_slice(sc_key) if sc_key is not None else None
        else:
            # Zero-copy mmap view on POSIX: OS faults only the touched 4 KB pages
            w_obj = handle.get_tensor(w_key)
            sc_obj = handle.get_tensor(sc_key) if sc_key is not None else None
        self._cached_shards[s_int] = (w_obj, sc_obj)
        return w_obj, sc_obj

    def _apply(self, fn, recurse=True):
        return self

    def host_rows(self, indices: torch.Tensor, out_dtype: Optional[torch.dtype] = None) -> torch.Tensor:
        if self._path is None or not self._shard_keys:
            raise RuntimeError("LazyShardedHostEmbedding is not bound to a safetensors file.")
        flat_idx = indices.reshape(-1).cpu().numpy()
        target_dtype = out_dtype if out_dtype is not None else torch.float32
        out = torch.empty((flat_idx.size, self.head_dim), device="cpu", dtype=target_dtype)
        offsets_arr = np.asarray(self.offsets, dtype=np.int64)
        shard_ids = np.searchsorted(offsets_arr, flat_idx, side="right") - 1

        handle = self._ensure_handle()
        global_scale = None
        if self._global_scale_key is not None:
            if self._global_scale is None:
                self._global_scale = handle.get_tensor(self._global_scale_key).float()
            global_scale = self._global_scale

        for s in np.unique(shard_ids):
            try:
                import comfy.model_management as _mm
                _mm.throw_exception_if_processing_interrupted()
            except ImportError:
                pass
            s_int = int(s)
            mask = shard_ids == s_int
            local_idx = flat_idx[mask] - int(offsets_arr[s_int])
            w_key, sc_key = self._shard_keys[s_int]

            if sys.platform == "win32" and w_key in self._header_info:
                unique_rows, inverse = np.unique(local_idx, return_inverse=True)
                rows_f = self._read_rows_direct(w_key, unique_rows).float()
                if sc_key is not None and sc_key in self._header_info:
                    sc_shape = self._header_info[sc_key][3]
                    if not sc_shape or tuple(sc_shape) == (1,):
                        sc = handle.get_tensor(sc_key).float()
                    else:
                        sc = self._read_rows_direct(sc_key, unique_rows).float().reshape(-1, 1)
                    rows_f = rows_f * sc
                elif global_scale is not None:
                    rows_f = rows_f * global_scale
                rows_out = rows_f[torch.from_numpy(inverse).long()].to(target_dtype)
                out[torch.from_numpy(mask)] = rows_out
                continue

            w_obj, sc_obj = self._get_shard(s_int)

            if isinstance(w_obj, torch.Tensor):
                idx_t = torch.from_numpy(local_idx).long()
                if w_obj.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
                    raw = w_obj.view(torch.uint8)[idx_t].view(w_obj.dtype)
                else:
                    raw = w_obj[idx_t]
                rows_f = raw.float()
                if sc_obj is not None:
                    sc = sc_obj.float() if sc_obj.numel() == 1 else sc_obj[idx_t].float().reshape(-1, 1)
                    rows_f = rows_f * sc
                elif global_scale is not None:
                    rows_f = rows_f * global_scale
                rows_out = rows_f.to(target_dtype)
            else:
                unique_rows, inverse = np.unique(local_idx, return_inverse=True)
                chunks = [w_obj[int(r):int(r) + 1] for r in unique_rows]
                if chunks[0].dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
                    raw = torch.cat([c.view(torch.uint8) for c in chunks], dim=0).view(chunks[0].dtype)
                else:
                    raw = torch.cat(chunks, dim=0)
                rows_f = raw.float()
                if sc_obj is not None:
                    sc_shape = sc_obj.get_shape()
                    if not sc_shape or tuple(sc_shape) == (1,):
                        _, sc_key = self._shard_keys[s_int]
                        sc = handle.get_tensor(sc_key).float()
                    else:
                        sc = torch.cat([sc_obj[int(r):int(r) + 1] for r in unique_rows], dim=0).float().reshape(-1, 1)
                    rows_f = rows_f * sc
                elif global_scale is not None:
                    rows_f = rows_f * global_scale
                rows_out = rows_f[torch.from_numpy(inverse).long()].to(target_dtype)
            out[torch.from_numpy(mask)] = rows_out

        return out.to(device=indices.device).view(*indices.shape, self.head_dim)


class Qwen4PLEEmbedding(nn.Module):
    def __init__(self, config: Qwen4Config, device=None, dtype=None):
        super().__init__()
        self.ngram_size = config.ngram_size
        self.n_heads = config.ple_n_heads
        self.heads_per_ngram = config.ple_n_heads // max(1, config.ngram_size - 1)
        self.eos_token_id = config.ple_eos_token_id

        self.register_buffer("layer_multipliers", torch.zeros(config.ngram_size, dtype=torch.int64, device=device))
        self.register_buffer("ngram_heads_offsets", torch.zeros(config.ple_n_heads, dtype=torch.int64, device=device))
        self.register_buffer("ngram_heads_vocab_sizes", torch.ones(config.ple_n_heads, dtype=torch.int64, device=device))
        self.ngram_embedding = LazyShardedHostEmbedding(config.ple_shard_sizes, config.ple_head_dim)

    def hash_ngrams(self, token_ids: torch.Tensor) -> torch.Tensor:
        batch, seq_len = token_ids.shape
        ids_cpu = token_ids.detach().cpu().numpy().astype(np.int64)
        mults = self.layer_multipliers.detach().cpu().numpy().astype(np.uint64)
        offsets = self.ngram_heads_offsets.detach().cpu().numpy().astype(np.int64)
        vocabs = self.ngram_heads_vocab_sizes.detach().cpu().numpy().astype(np.uint64)
        eos = int(self.eos_token_id)
        ngram = self.ngram_size
        h_per_ng = self.heads_per_ngram

        rows = np.empty((batch, seq_len, self.n_heads), dtype=np.int64)
        for b in range(batch):
            seq = ids_cpu[b].tolist()
            for t in range(seq_len):
                window = np.empty(ngram, dtype=np.uint64)
                window[0] = np.uint64(seq[t] & 0xFFFFFFFFFFFFFFFF)
                cut = False
                for s in range(1, ngram):
                    if not cut:
                        p = t - s
                        if p < 0 or seq[p] == eos:
                            cut = True
                            window[s] = np.uint64(eos & 0xFFFFFFFFFFFFFFFF)
                        else:
                            window[s] = np.uint64(seq[p] & 0xFFFFFFFFFFFFFFFF)
                    else:
                        window[s] = np.uint64(eos & 0xFFFFFFFFFFFFFFFF)

                mixed = np.uint64(0)
                for n in range(1, ngram):
                    if n == 1:
                        mixed = np.uint64(window[0] * mults[0]) ^ np.uint64(window[1] * mults[1])
                    else:
                        mixed = mixed ^ np.uint64(window[n] * mults[n])
                    base_h = (n - 1) * h_per_ng
                    for g in range(h_per_ng):
                        h = base_h + g
                        rows[b, t, h] = int(mixed % vocabs[h]) + int(offsets[h])

        return torch.from_numpy(rows).to(device=token_ids.device, dtype=torch.long)


class Qwen4PLE(nn.Module):
    def __init__(self, config: Qwen4Config, device=None, dtype=None, ops=None):
        super().__init__()
        self.hc_count = config.hc_count
        self.hidden_size = config.hidden_size
        self.ngram_size = config.ngram_size
        self.conv_kernel_size = config.ple_conv_kernel_size
        hc_dim = self.hc_count * self.hidden_size
        emb_dim = config.ple_n_heads * config.ple_head_dim

        self.ple_embedding = Qwen4PLEEmbedding(config, device=device, dtype=dtype)
        self.key_proj = ops.Linear(emb_dim, hc_dim, bias=False, device=device, dtype=dtype)
        self.value_proj = ops.Linear(emb_dim, self.hidden_size, bias=False, device=device, dtype=dtype)
        self.norm_key = GroupedRMSNorm(self.hc_count, self.hidden_size, eps=config.rms_norm_eps, add=True, device=device, dtype=dtype)
        self.norm_query = GroupedRMSNorm(self.hc_count, self.hidden_size, eps=config.rms_norm_eps, add=True, device=device, dtype=dtype)
        self.norm_conv = GroupedRMSNorm(self.hc_count, self.hidden_size, eps=config.rms_norm_eps, add=True, device=device, dtype=dtype)
        self.conv1d = ops.Conv1d(
            in_channels=hc_dim,
            out_channels=hc_dim,
            bias=False,
            kernel_size=self.conv_kernel_size,
            groups=hc_dim,
            device=device,
            dtype=dtype,
        )

    def forward(self, x: torch.Tensor, token_ids: torch.Tensor) -> torch.Tensor:
        import comfy.ops
        batch, seq_len, c, d = x.shape
        rows = self.ple_embedding.hash_ngrams(token_ids)
        emb = self.ple_embedding.ngram_embedding.host_rows(rows, out_dtype=x.dtype).reshape(batch, seq_len, -1)

        k = self.norm_key(self.key_proj(emb).view(batch, seq_len, c, d))
        q = self.norm_query(x)
        v = self.value_proj(emb)

        s = (k.float() * q.float()).sum(dim=-1, keepdim=True) * (d ** -0.5)
        gate = torch.sigmoid(torch.sign(s) * torch.sqrt(s.abs().clamp(min=1e-6))).to(x.dtype)
        gated = v.unsqueeze(2) * gate

        normed = self.norm_conv(gated).reshape(batch, seq_len, c * d).transpose(1, 2)
        hist_len = (self.conv_kernel_size - 1) * self.ngram_size
        padded = F.pad(normed, (hist_len, 0))
        with comfy.ops.CastBiasWeightContext(self.conv1d, padded, offloadable=True) as (w_conv, b_conv):
            conv_out = F.silu(
                F.conv1d(padded, w_conv, b_conv, stride=1, padding=0, dilation=self.ngram_size, groups=c * d)
            )
        conv_out = conv_out.transpose(1, 2).reshape(batch, seq_len, c, d)
        return x + gated + conv_out


class Qwen4TransformerBlock(nn.Module):
    def __init__(self, config: Qwen4Config, index: int, device=None, dtype=None, ops=None):
        super().__init__()
        from comfy.text_encoders.llama import MLP
        self.layer_type = config.layer_types[index]
        self.has_ple = (index == config.ple_layer_idx and config.ple_layer_idx >= 0)
        self.ple = Qwen4PLE(config, device=device, dtype=dtype, ops=ops) if self.has_ple else None

        self.attn_hyper_connection = HyperConnection(config, has_inject=True, device=device, dtype=dtype, ops=ops)
        if self.layer_type == "linear_attention":
            self.linear_attn = Qwen4GatedDeltaNet(config, device=device, dtype=dtype, ops=ops)
        else:
            self.self_attn = Qwen4Attention(config, device=device, dtype=dtype, ops=ops)

        self.mlp_hyper_connection = HyperConnection(config, has_inject=True, device=device, dtype=dtype, ops=ops)
        if config.num_experts > 0:
            self.mlp = Qwen4SparseMoe(config, device=device, dtype=dtype, ops=ops)
        else:
            self.mlp = MLP(config, device=device, dtype=dtype, ops=ops)

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        freqs_cis=None,
        optimized_attention=None,
        position_ids: Optional[torch.Tensor] = None,
        input_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self.ple is not None and input_ids is not None:
            x = self.ple(x, input_ids)

        attn_in, attn_inject = self.attn_hyper_connection.pre_mix(x)
        if self.layer_type == "linear_attention":
            h = self.linear_attn(attn_in)
        else:
            h = self.self_attn(
                attn_in,
                attention_mask=attention_mask,
                freqs_cis=freqs_cis,
                optimized_attention=optimized_attention,
                position_ids=position_ids,
            )
        x = self.attn_hyper_connection.post_combine(x, h, attn_inject)

        mlp_in, mlp_inject = self.mlp_hyper_connection.pre_mix(x)
        ffn_out = self.mlp(mlp_in) if isinstance(self.mlp, Qwen4SparseMoe) else self.mlp(mlp_in, norm=None)
        x = self.mlp_hyper_connection.post_combine(x, ffn_out, mlp_inject)
        return x


@contextmanager
def _stream_module(mod: nn.Module, device: torch.device):
    """Temporarily move ``mod`` to ``device`` and restore its original CPU tensors with zero GPU->CPU copy."""
    saved_params = []
    saved_buffers = []
    for m in mod.modules():
        if isinstance(m, LazyShardedHostEmbedding):
            continue
        for k, p in m._parameters.items():
            if p is not None:
                saved_params.append((m, k, p, p.data))
        for k, b in m._buffers.items():
            if b is not None:
                saved_buffers.append((m, k, b))
    mod.to(device)
    try:
        yield
    finally:
        for m, k, p, orig_data in saved_params:
            p.data = orig_data
            m._parameters[k] = p
        for m, k, b in saved_buffers:
            m._buffers[k] = b


class Qwen4Transformer(nn.Module):
    def __init__(self, config: Qwen4Config, device=None, dtype=None, ops=None):
        super().__init__()
        self.config = config
        self.embed_tokens = ops.Embedding(config.vocab_size, config.hidden_size, device=device, dtype=dtype)
        self.layers = nn.ModuleList([
            Qwen4TransformerBlock(config, index=i, device=device, dtype=dtype, ops=ops)
            for i in range(config.num_hidden_layers)
        ])
        self.hyper_connection_mixer = HyperConnection(config, has_inject=False, device=device, dtype=dtype, ops=ops)

    def compute_freqs_cis(self, position_ids, device):
        from comfy.text_encoders.llama import precompute_freqs_cis
        rotary_dim = int(self.config.head_dim * self.config.partial_rotary_factor)
        return precompute_freqs_cis(
            rotary_dim,
            position_ids,
            self.config.rope_theta,
            rope_dims=self.config.mrope_section,
            interleaved_mrope=True,
            device=device,
        )

    def forward(
        self,
        input_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        embeds: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        output_layers: Optional[Sequence[int]] = None,
        dtype: Optional[torch.dtype] = None,
        stream_merge: str = "mean",
        stream_device: Optional[torch.device] = None,
    ) -> Dict[int, torch.Tensor]:
        """Run Qwen4 trunk and return ``{layer_idx: [B, S, hidden_size]}``.

        ``layer_idx == 0`` is the embedding output; ``1..N-1`` are after layer ``idx - 1``;
        ``N`` is the final output after ``hyper_connection_mixer``.
        Stops early once ``max(output_layers)`` has been collected.
        When ``stream_device`` is set, moves one block (~0.5 GB) at a time to ``stream_device``
        so 8/12/16 GB GPUs run Qwen4-35B-A3B using CUDA W4A8 kernels in ~1.5 GB VRAM.
        """
        from comfy.ldm.modules.attention import optimized_attention_for_device

        if embeds is not None:
            h_emb = embeds
        elif stream_device is not None:
            with _stream_module(self.embed_tokens, stream_device):
                h_emb = self.embed_tokens(input_ids.to(stream_device), out_dtype=dtype)
        else:
            h_emb = self.embed_tokens(input_ids, out_dtype=dtype)
        batch_size, seq_len, hidden = h_emb.shape

        if position_ids is None:
            position_ids = torch.arange(0, seq_len, device=h_emb.device).unsqueeze(0)
        freqs_cis = self.compute_freqs_cis(position_ids, h_emb.device)

        mask = None
        if attention_mask is not None:
            mask = 1.0 - attention_mask.to(h_emb.dtype).reshape(
                (attention_mask.shape[0], 1, -1, attention_mask.shape[-1])
            ).expand(attention_mask.shape[0], 1, seq_len, attention_mask.shape[-1])
            mask = mask.masked_fill(mask.to(torch.bool), torch.finfo(h_emb.dtype).min / 4)

        if seq_len > 1:
            q_pos = torch.arange(0, seq_len, device=h_emb.device).unsqueeze(1)
            k_pos = torch.arange(0, seq_len, device=h_emb.device).unsqueeze(0)
            causal_mask = torch.zeros((seq_len, seq_len), dtype=h_emb.dtype, device=h_emb.device)
            causal_mask.masked_fill_(k_pos > q_pos, torch.finfo(h_emb.dtype).min / 4)
            mask = mask + causal_mask if mask is not None else causal_mask

        optimized_attention = optimized_attention_for_device(h_emb.device, mask=mask is not None, small_input=True)
        res_hc = h_emb.unsqueeze(2).expand(batch_size, seq_len, self.config.hc_count, hidden).contiguous()

        num_layers = len(self.layers)
        if output_layers is None:
            want = set(range(num_layers + 1))
        else:
            want = {(li if li >= 0 else num_layers + 1 + li) for li in output_layers}
        max_want = max(want) if want else num_layers

        def _collapse(hc: torch.Tensor) -> torch.Tensor:
            if stream_merge == "mean":
                return hc.float().mean(dim=2).to(hc.dtype)
            mixed, _ = self.hyper_connection_mixer.pre_mix(hc)
            return mixed

        pbar = None
        try:
            import comfy.utils
            pbar = comfy.utils.ProgressBar(max_want)
        except Exception:
            pbar = None

        collected: Dict[int, torch.Tensor] = {}
        for i, layer in enumerate(self.layers):
            try:
                import comfy.model_management as _mm
                _mm.throw_exception_if_processing_interrupted()
            except ImportError:
                pass
            if i in want:
                collected[i] = h_emb if i == 0 else _collapse(res_hc)
            if i >= max_want:
                return collected
            if stream_device is not None:
                with _stream_module(layer, stream_device):
                    res_hc = layer(
                        res_hc,
                        attention_mask=mask,
                        freqs_cis=freqs_cis,
                        optimized_attention=optimized_attention,
                        position_ids=position_ids,
                        input_ids=input_ids,
                    )
            else:
                res_hc = layer(
                    res_hc,
                    attention_mask=mask,
                    freqs_cis=freqs_cis,
                    optimized_attention=optimized_attention,
                    position_ids=position_ids,
                    input_ids=input_ids,
                )
            if pbar is not None:
                pbar.update(1)

        if num_layers in want:
            if stream_device is not None:
                with _stream_module(self.hyper_connection_mixer, stream_device):
                    out, _ = self.hyper_connection_mixer.pre_mix(res_hc)
            else:
                out, _ = self.hyper_connection_mixer.pre_mix(res_hc)
            collected[num_layers] = out
        return collected


class Qwen4NativeModel(nn.Module):
    """Self-contained Qwen4 text + vision model using ComfyUI ops."""

    def __init__(self, config: Qwen4Config, dtype: torch.dtype, device, ops):
        super().__init__()
        from comfy.text_encoders.qwen35 import Qwen35VisionModel, QWEN35_VISION_DEFAULTS
        self.config = config
        self.dtype = dtype
        self.model = Qwen4Transformer(config, device=device, dtype=dtype, ops=ops)
        if config.has_vision:
            v_cfg = {**QWEN35_VISION_DEFAULTS, **config.vision_config, "out_hidden_size": config.hidden_size}
            self.visual = Qwen35VisionModel(v_cfg, device=device, dtype=dtype, ops=ops)
        else:
            self.visual = None

    @property
    def language_model(self) -> Qwen4Transformer:
        return self.model

    def encode_images(self, image_tensors: List[torch.Tensor], device: torch.device) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        """Encode ``[1, H, W, 3]`` float ``[0, 1]`` tensors through ``self.visual``."""
        from comfy.text_encoders import qwen_vl
        if self.visual is None:
            raise RuntimeError("Qwen4NativeModel was loaded without vision tower.")
        vis_embeds = []
        grids = []
        for img in image_tensors:
            if img.ndim == 3:
                img = img.unsqueeze(0)
            patches, grid = qwen_vl.process_qwen2vl_images(
                img, patch_size=16, image_mean=[0.5, 0.5, 0.5], image_std=[0.5, 0.5, 0.5]
            )
            feat = self.visual(patches.to(device=device, dtype=torch.float32), grid)
            vis_embeds.append(feat)
            grids.append(grid)
        return vis_embeds, grids


# ------------------------------------------------------------------------------
# Tokenizer loader (zero HF remote code, offline fallback via ComfyUI qwen35)
# ------------------------------------------------------------------------------

def load_qwen4_tokenizer(model_dir: Optional[str] = None, safetensors_path: Optional[Path] = None):
    from tokenizers import AddedToken, Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    # 1. Embedded tokenizer JSON in safetensors metadata
    if safetensors_path is not None and Path(safetensors_path).is_file():
        _, meta = read_safetensors_header(Path(safetensors_path))
        emb_tok = meta.get("qwen4_tokenizer_json") or meta.get("tokenizer_json")
        if emb_tok:
            tok = Tokenizer.from_str(emb_tok)
            return PreTrainedTokenizerFast(
                tokenizer_object=tok,
                eos_token="<|im_end|>",
                pad_token="<|endoftext|>",
                clean_up_tokenization_spaces=False,
            )

    # 2. Local tokenizer.json / tokenizer-compat/tokenizer.json
    if model_dir and os.path.isdir(model_dir):
        for candidate in (
            os.path.join(model_dir, "tokenizer.json"),
            os.path.join(model_dir, "tokenizer-compat", "tokenizer.json"),
        ):
            if os.path.isfile(candidate):
                tok = Tokenizer.from_file(candidate)
                return PreTrainedTokenizerFast(
                    tokenizer_object=tok,
                    eos_token="<|im_end|>",
                    pad_token="<|endoftext|>",
                    clean_up_tokenization_spaces=False,
                )

    # 3. Offline fallback from ComfyUI's bundled qwen35_tokenizer/ (same vocab + ignore_merges=True)
    import comfy.text_encoders.qwen35 as _q35
    q35_dir = os.path.join(os.path.dirname(os.path.realpath(_q35.__file__)), "qwen35_tokenizer")
    vocab_path = os.path.join(q35_dir, "vocab.json")
    merges_path = os.path.join(q35_dir, "merges.txt")
    cfg_path = os.path.join(q35_dir, "tokenizer_config.json")
    if os.path.isfile(vocab_path) and os.path.isfile(merges_path) and os.path.isfile(cfg_path):
        with open(vocab_path, "r", encoding="utf-8") as f:
            vocab = json.load(f)
        merges = []
        with open(merges_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.rstrip("\r\n")
                if not line or line.startswith("#"):
                    continue
                parts = line.split(" ")
                if len(parts) == 2:
                    merges.append((parts[0], parts[1]))
        with open(cfg_path, "r", encoding="utf-8") as f:
            tcfg = json.load(f)
        tok = Tokenizer(models.BPE(vocab=vocab, merges=merges, ignore_merges=True, byte_fallback=False))
        tok.pre_tokenizer = pre_tokenizers.Sequence([
            pre_tokenizers.Split(pattern=QWEN4_PRETOKENIZE_REGEX, behavior="isolated", invert=False),
            pre_tokenizers.ByteLevel(add_prefix_space=False, trim_offsets=False, use_regex=False),
        ])
        tok.decoder = decoders.ByteLevel()
        added = []
        for _id_str, info in sorted(tcfg.get("added_tokens_decoder", {}).items(), key=lambda kv: int(kv[0])):
            added.append(AddedToken(
                info["content"],
                single_word=info.get("single_word", False),
                lstrip=info.get("lstrip", False),
                rstrip=info.get("rstrip", False),
                normalized=info.get("normalized", False),
                special=info.get("special", False),
            ))
        if added:
            tok.add_tokens(added)
        return PreTrainedTokenizerFast(
            tokenizer_object=tok,
            eos_token="<|im_end|>",
            pad_token="<|endoftext|>",
            clean_up_tokenization_spaces=False,
        )

    raise FileNotFoundError(
        "[H3 Text Encoders] Could not find a Qwen4 tokenizer (checked safetensors metadata, "
        f"{model_dir!r}, and ComfyUI's bundled qwen35_tokenizer/)."
    )


# ------------------------------------------------------------------------------
# Fast Direct Loader
# ------------------------------------------------------------------------------

def load_qwen4_native(
    path: Path,
    dtype: torch.dtype = torch.bfloat16,
    load_vision: bool = True,
    config_dir: Optional[Path] = None,
) -> Qwen4NativeModel:
    """Load a Qwen4 ``.safetensors`` file directly into ``Qwen4NativeModel`` using ComfyUI ops."""
    import comfy.ops
    import comfy.utils

    path = Path(path)
    header, metadata = read_safetensors_header(path)

    config_json = metadata.get("qwen4_config_json")
    if config_json is None and config_dir is not None:
        cfg_file = Path(config_dir) / "config.json"
        if cfg_file.is_file():
            config_json = cfg_file.read_text(encoding="utf-8")

    cfg_dict = detect_qwen4_config_from_header(header, config_json=config_json)
    if not load_vision:
        cfg_dict["has_vision"] = False

    valid_fields = {f.name for f in Qwen4Config.__dataclass_fields__.values()}
    config = Qwen4Config(**{k: v for k, v in cfg_dict.items() if k in valid_fields})

    # Identify PLE n-gram keys so they stay lazy on disk (never loaded into RAM!)
    ple_shard_keys: List[Tuple[str, Optional[str]]] = []
    ple_global_scale: Optional[str] = None
    ngram_skip: set[str] = set()
    if config.ple_layer_idx >= 0:
        for orig_k in header:
            if ".ple.ple_embedding.ngram_embedding." in orig_k:
                ngram_skip.add(orig_k)
        # Match shards in order
        for raw_prefix in (
            f"model.language_model.layers.{config.ple_layer_idx}.ple.ple_embedding.ngram_embedding",
            f"model.layers.{config.ple_layer_idx}.ple.ple_embedding.ngram_embedding",
        ):
            if f"{raw_prefix}.shard_0.weight" in header:
                s_idx = 0
                while f"{raw_prefix}.shard_{s_idx}.weight" in header:
                    wk = f"{raw_prefix}.shard_{s_idx}.weight"
                    sk = f"{raw_prefix}.shard_{s_idx}.weight_scale"
                    ple_shard_keys.append((wk, sk if sk in header else None))
                    s_idx += 1
                if f"{raw_prefix}.weight_scale" in header:
                    ple_global_scale = f"{raw_prefix}.weight_scale"
                break
            elif f"{raw_prefix}.weight" in header:
                wk = f"{raw_prefix}.weight"
                sk = f"{raw_prefix}.weight_scale"
                ple_shard_keys.append((wk, sk if sk in header else None))
                break

    # Load only the tensors we actually need (skipping mtp.*, lm_head.*, ngram_embedding.*, and optionally visual.*)
    sd: Dict[str, torch.Tensor] = {}
    with _open_safetensors(path) as handle:
        for orig_k in header:
            if orig_k in ngram_skip:
                continue
            if orig_k.startswith("mtp.") or orig_k.startswith("model.mtp.") or orig_k.startswith("lm_head.") or orig_k.startswith("model.lm_head."):
                continue
            if not load_vision and (orig_k.startswith("model.visual.") or orig_k.startswith("visual.")):
                continue
            sd[_normalize_key(orig_k)] = handle.get_tensor(orig_k)

    # Detect quantization metadata from comfy_quant tensors
    quant_meta = comfy.utils.detect_layer_quantization(sd, "")
    if quant_meta is not None:
        ops = comfy.ops.mixed_precision_ops(quant_meta, compute_dtype=dtype)
    else:
        ops = comfy.ops.manual_cast

    model = Qwen4NativeModel(config, dtype=dtype, device="cpu", ops=ops)
    missing, unexpected = model.load_state_dict(sd, strict=False, assign=True)
    del sd

    # Bind lazy n-gram table
    if config.ple_layer_idx >= 0 and ple_shard_keys:
        ple_mod = model.model.layers[config.ple_layer_idx].ple
        if ple_mod is not None:
            ple_mod.ple_embedding.ngram_embedding.bind_file(path, ple_shard_keys, ple_global_scale)

    # Filter expected missing keys (only if any)
    real_missing = [k for k in missing if "ngram_embedding" not in k]
    if real_missing:
        logger.warning("[Qwen4Native] Missing keys (%d): %s", len(real_missing), real_missing[:10])
    if unexpected:
        logger.debug("[Qwen4Native] Unexpected keys (%d): %s", len(unexpected), unexpected[:10])

    model.eval()
    model.requires_grad_(False)
    return model
