"""Simple H3 Text Encoder Key: use a smaller text encoder (Qwen 3.5, Qwen 3.8, Gemma 4...) with MiniMax H3.

A Plato's Key file is a closed-form linear map from the donor encoder's hidden states to H3's native
5120-dim Qwen3-VL-32B space:  y = (x - donor_mean) @ R * scale + target_mean.

Adapted from ComfyUI-H3-Text-Encoders by alisson-anjos (GNU GPL v3,
https://github.com/alisson-anjos/ComfyUI-H3-Text-Encoders): the key file format, the projection and the
encoder-parity rules (layer and final-norm choice, no chat template, no LTX left padding, <bos> kept for the
forward pass and dropped afterwards, H3 token tags and a 5120-dim pooled output) follow that node, so its
published keys work unchanged. Local changes: the patch survives clone() (LoRA loaders and CLIP Set Last
Layer clone the CLIP and silently dropped the original patch), fewer controls, clearer errors.
"""

from __future__ import annotations

import json
import os
from contextlib import contextmanager
from pathlib import Path

import torch

try:
    import folder_paths
except ImportError:  # tests
    folder_paths = None

CATEGORY = "MiniMax H3/Simple Chain/Loaders"
_KEYS = {}
_DIMS = {1024: "Qwen 3.5 0.8B", 1536: "Gemma 4 E2B", 2048: "Qwen 3.5 2B", 2560: "Qwen 3.5 4B or Gemma 4 E4B",
         3840: "Gemma 4 12B", 4096: "Qwen 3.5 9B", 5120: "Qwen 3.8 27B or Gemma 4 31B"}


def _key_dirs():
    if folder_paths is None:
        return []
    base = Path(folder_paths.models_dir)
    return [base / "clip_projections", base / "platos_key"]


def key_files():
    found = []
    for base in _key_dirs():
        if base.is_dir():
            found += [str(p.relative_to(base)) for p in sorted(base.rglob("*.safetensors"))
                      if str(p.relative_to(base)) not in found]
    return found or ["(no keys in models/clip_projections)"]


class Key:
    def __init__(self, path):
        from safetensors import safe_open
        from safetensors.torch import load_file
        tensors = load_file(str(path), device="cpu")
        missing = [name for name in ("R", "scale", "donor_mean", "target_mean") if name not in tensors]
        if missing:
            raise ValueError(f"{Path(path).name} is not a Plato's Key file (missing {', '.join(missing)}).")
        with safe_open(str(path), framework="pt", device="cpu") as handle:
            self.meta = dict(handle.metadata() or {})
        self.R, self.donor_mean, self.target_mean = tensors["R"], tensors["donor_mean"], tensors["target_mean"]
        self.scale = tensors["scale"].reshape(1)
        self.name = Path(path).name
        layers = self.meta.get("donor_layers", "")
        self.layers = [int(v) for v in json.loads(layers)] if layers else None
        try:
            self.tap = int(self.meta.get("donor_layer") or self.meta.get("tap_layer") or -1)
        except ValueError:
            self.tap = -1

    @property
    def d_donor(self):
        return int(self.R.shape[0])

    @property
    def d_target(self):
        return int(self.R.shape[1])

    def project(self, x, strength=1.0):
        if x.ndim == 4:  # [B, layers, T, D] when every layer is returned
            x = torch.cat([x[:, i] for i in self.layers], dim=-1) if self.layers else x[:, self.tap if
                                                                                         -x.shape[1] <= self.tap < x.shape[1] else -1]
        if x.shape[-1] != self.d_donor:
            raise ValueError(
                f"The CLIP gives {x.shape[-1]}-dim states ({_DIMS.get(x.shape[-1], 'another encoder')}) but {self.name} "
                f"expects {self.d_donor} ({self.meta.get('donor_model') or _DIMS.get(self.d_donor, 'another encoder')}). "
                f"Pick the key that matches the loaded text encoder.")
        dtype = x.dtype
        work = torch.float32 if dtype in (torch.float16, torch.bfloat16) else dtype
        put = dict(device=x.device, dtype=work)
        projected = ((x.to(work) - self.donor_mean.to(**put)) @ self.R.to(**put)) * self.scale.to(**put)
        target = self.target_mean.to(**put)
        if self.d_donor == self.d_target:
            mapped = projected + target
            out = mapped if strength == 1.0 else x.to(work) * (1.0 - strength) + mapped * strength
        else:
            out = target + projected * strength
        return out.to(dtype)


def load_key(name):
    for base in _key_dirs():
        path = base / name
        if path.is_file():
            stamp = (str(path.resolve()), os.path.getmtime(path))
            if stamp not in _KEYS:
                for old in [k for k in _KEYS if k[0] == stamp[0]]:
                    del _KEYS[old]
                _KEYS[stamp] = Key(path)
            return _KEYS[stamp]
    raise FileNotFoundError(f"Key '{name}' not found. Put the .safetensors key in ComfyUI/models/clip_projections/.")


def _clip_models(csm):
    """The encoder modules whose layer options decide which hidden state is returned."""
    if csm is None:
        return []
    if hasattr(csm, "layer_norm_hidden_state") or hasattr(csm, "options_default"):
        return [csm]
    found = []
    for module in csm.modules() if hasattr(csm, "modules") else []:
        if module is not csm and (hasattr(module, "layer_norm_hidden_state") or hasattr(module, "options_default")):
            if all(module is not seen for seen in found):
                found.append(module)
    return found


class _KeyedCLIP:
    """Mixin placed in front of the CLIP's own class; state lives in self._h3_key."""

    def clone(self, *args, **kwargs):
        copy = super().clone(*args, **kwargs)
        return attach_key(copy, self._h3_key["key"], self._h3_key["strength"], clone=False)

    @contextmanager
    def _h3_extraction(self):
        key = self._h3_key["key"]
        if key.layers:
            layer, layer_idx, final_norm = "all", None, False
        elif key.tap == -1:
            layer, layer_idx, final_norm = "last", None, True
        else:
            layer, layer_idx, final_norm = "hidden", key.tap, False
        saved = []
        for target in _clip_models(getattr(self, "cond_stage_model", None)):
            state = {}
            for attr in ("layer", "layer_idx", "layer_norm_hidden_state", "options_default"):
                if hasattr(target, attr):
                    value = getattr(target, attr)
                    state[attr] = dict(value) if isinstance(value, dict) else value
            saved.append((target, state))
            if hasattr(target, "layer"):
                target.layer = layer
            if hasattr(target, "layer_idx"):
                target.layer_idx = layer_idx
            if hasattr(target, "layer_norm_hidden_state"):
                target.layer_norm_hidden_state = final_norm
            options = getattr(target, "options_default", None)
            if isinstance(options, tuple) and len(options) >= 2:
                target.options_default = (layer, layer_idx) + options[2:]
            elif isinstance(options, dict):
                target.options_default = {**options, "layer": layer, "layer_idx": layer_idx,
                                          "layer_norm_hidden_state": final_norm}
        try:
            yield
        finally:
            for target, state in saved:
                for attr, value in state.items():
                    setattr(target, attr, value)

    def tokenize(self, text, *args, **kwargs):
        # Raw text like the key's calibration: no chat template, no LTX left padding; <bos> kept (attention sink).
        tokenizer = getattr(self, "tokenizer", None)
        candidates = [tokenizer] if tokenizer is not None else []
        inner = getattr(tokenizer, "clip", None)
        if isinstance(inner, str) and hasattr(tokenizer, inner):
            candidates.append(getattr(tokenizer, inner))
        restore, has_bos = [], False
        for item in candidates:
            if isinstance(getattr(item, "min_length", None), int) and item.min_length > 1:
                restore.append((item, item.min_length))
                item.min_length = 1
            has_bos = has_bos or getattr(item, "start_token", None) is not None
        self._h3_key["bos"] = has_bos
        kwargs.setdefault("llama_template", "{}")
        try:
            try:
                return super().tokenize(text, *args, **kwargs)
            except TypeError:  # donor tokenizers do not know H3's reference arguments
                for drop in (("minimax_ref_items", "images", "return_word_ids"),
                             ("minimax_ref_items", "images", "return_word_ids", "llama_template")):
                    try:
                        return super().tokenize(text, **{k: v for k, v in kwargs.items() if k not in drop})
                    except TypeError:
                        continue
                return super().tokenize(text)
        finally:
            for item, value in restore:
                item.min_length = value

    def _h3_cond(self, cond_list):
        key, strength = self._h3_key["key"], self._h3_key["strength"]
        out = []
        for tensor, meta in cond_list:
            meta = dict(meta) if isinstance(meta, dict) else {}
            if self._h3_key.get("bos") and isinstance(tensor, torch.Tensor):
                axis = 1 if tensor.ndim == 3 else 2 if tensor.ndim == 4 else None
                if axis is not None and tensor.shape[axis] > 1:
                    tensor = tensor.narrow(axis, 1, tensor.shape[axis] - 1)
                    mask = meta.get("attention_mask")
                    if isinstance(mask, torch.Tensor) and mask.ndim >= 2 and mask.shape[-1] > 1:
                        meta["attention_mask"] = mask[..., 1:]
            tensor = key.project(tensor, strength)
            if tensor.ndim == 3:
                meta.setdefault("minimax_token_tags", torch.ones(tensor.shape[:2], dtype=torch.long))
                pooled = meta.get("pooled_output")
                if not isinstance(pooled, torch.Tensor) or pooled.shape[-1] != key.d_target:
                    meta["pooled_output"] = torch.zeros((tensor.shape[0], key.d_target), dtype=tensor.dtype,
                                                        device=tensor.device)
            out.append([tensor, meta])
        return out

    def encode_from_tokens_scheduled(self, *args, **kwargs):
        if self._h3_key.get("busy"):
            return super().encode_from_tokens_scheduled(*args, **kwargs)
        self._h3_key["busy"] = True
        try:
            with self._h3_extraction():
                cond = super().encode_from_tokens_scheduled(*args, **kwargs)
            return self._h3_cond(cond)
        finally:
            self._h3_key["busy"] = False

    def encode_from_tokens(self, *args, **kwargs):
        if self._h3_key.get("busy"):
            return super().encode_from_tokens(*args, **kwargs)
        self._h3_key["busy"] = True
        key, strength = self._h3_key["key"], self._h3_key["strength"]
        try:
            with self._h3_extraction():
                out = super().encode_from_tokens(*args, **kwargs)
            if isinstance(out, dict) and "cond" in out:
                return {**out, "cond": key.project(out["cond"], strength)}
            if isinstance(out, tuple) and out and isinstance(out[0], torch.Tensor):
                return (key.project(out[0], strength),) + out[1:]
            if isinstance(out, torch.Tensor):
                return key.project(out, strength)
            return out
        finally:
            self._h3_key["busy"] = False


_CLASSES = {}


def attach_key(clip, key, strength=1.0, clone=True):
    patched = clip.clone() if clone and hasattr(clip, "clone") else clip
    base = type(patched)
    if issubclass(base, _KeyedCLIP):  # re-keying an already keyed CLIP replaces its key
        base = next(c for c in base.__mro__[1:] if not issubclass(c, _KeyedCLIP))
    if base not in _CLASSES:
        _CLASSES[base] = type(f"H3Keyed{base.__name__}", (_KeyedCLIP, base), {})
    patched.__class__ = _CLASSES[base]
    patched._h3_key = {"key": key, "strength": float(strength)}
    if not key.layers and hasattr(patched, "clip_layer"):
        try:
            patched.clip_layer(None if key.tap == -1 else key.tap)
        except Exception:  # noqa: BLE001 - some encoders have no layer choice
            pass
    return patched


class SimpleH3TextEncoderKey:
    """Load CLIP (Qwen 3.5, Qwen 3.8, Gemma 4...) + its Plato's Key = a text encoder MiniMax H3 understands."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "clip": ("CLIP", {"tooltip": "The smaller text encoder from Load CLIP (Qwen 3.5, Qwen 3.8, Gemma 4...)."}),
            "key_file": (key_files(), {"tooltip": "The Plato's Key that matches that encoder, from "
                                                  "ComfyUI/models/clip_projections/."}),
            "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05,
                                   "tooltip": "1.0 is the calibrated map. Lower follows the prompt more loosely, "
                                              "higher more strictly."}),
        }}

    RETURN_TYPES = ("CLIP",)
    RETURN_NAMES = ("clip",)
    FUNCTION = "attach"
    CATEGORY = CATEGORY

    def attach(self, clip, key_file, strength=1.0):
        return (attach_key(clip, load_key(key_file), strength),)


NODE_CLASS_MAPPINGS = {"SimpleH3TextEncoderKey": SimpleH3TextEncoderKey}
NODE_DISPLAY_NAME_MAPPINGS = {"SimpleH3TextEncoderKey": "Simple H3 Text Encoder Key (Plato's Key)"}
