"""Single-file quantized text encoders (ComfyUI layout) through Hugging Face transformers.

A file such as ``qwen4_35b_a3b_w4a8_gptq.safetensors`` (written by LatentFlow's Quantize / Convert Model with Single
File) holds every tensor of a model, its quantized matrices packed in ComfyUI's layout: ``<layer>.weight`` plus side
tensors (``weight_scale``, ``weight_s_rel``, ``weight_s_channel``, ``weight_codebook``) and a ``comfy_quant``
description. It carries no configuration or tokenizer, so they come from the model it was made from (its
``base_model`` metadata, or a repository the user names), downloaded once next to the file without any weights.

transformers then loads the float tensors as usual and leaves the packed matrices out; this module keeps them packed,
as buffers of the modules that own them (so ``model.to(...)`` moves them like any weight), and expands each one only
while its module runs. In a mixture-of-experts bank only the experts the router picked are expanded. Embedding tables
over 1 GB (Qwen4's n-gram table) stay in CPU memory and are looked up row by row, whatever ``model.to`` does.
A 35B mixture of experts in W4A8 runs this way in about 21 GB of GPU memory.

The packed formats are decoded with comfy-kitchen, which ComfyUI installs.
"""

from __future__ import annotations

import json
import re
import struct
import sys
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
from torch import nn

_GROUPED = {"w3a8_int8", "asym_w4a8_int8", "w5a8_int8", "w6a8_int8"}
_SIDES = ("weight_scale", "weight_s_rel", "weight_s_channel", "weight_codebook", "pre_quant_scale")
_FLOAT8 = (torch.float8_e4m3fn, torch.float8_e5m2)
_LARGE_TABLE = 1 << 30  # bytes
_SHARD = re.compile(r"^(?P<table>.*)\.shard_(?P<index>\d+)\.weight$")
_PER_EXPERT = re.compile(r"^(?P<bank>.*\.experts)\.(?P<expert>\d+)\.(?P<piece>gate_proj|up_proj|down_proj)\.weight$")
# what a configuration folder needs, and never weights or repository code
_CONFIG_FILES = ["*.json", "*.jinja", "*.txt", "*.model", "*.tiktoken", "tiktoken*", "merges.txt", "vocab.*",
                 "tokenizer*", "tokenizer-compat/*"]
_NOT_CONFIG = ["*.safetensors", "*.bin", "*.pt", "*.pth", "*.gguf", "*.py", "*.safetensors.index.json"]


# ------------------------------------------------------------------------------------------------ the file


def read_header(path: Path) -> Tuple[Dict[str, Any], Dict[str, str]]:
    """(tensor entries, metadata) of a .safetensors file, without reading its tensors."""
    with open(path, "rb") as handle:
        length = struct.unpack("<Q", handle.read(8))[0]
        header = json.loads(handle.read(length))
    metadata = header.pop("__metadata__", None) or {}
    return header, metadata


def is_quantized_file(path: Path) -> bool:
    """A single .safetensors file holding ComfyUI-layout quantized layers."""
    try:
        header, metadata = read_header(path)
    except Exception:
        return False
    return "_quantization_metadata" in metadata or any(key.endswith(".comfy_quant") for key in header)


def base_model(path: Path) -> Optional[str]:
    """The repository a single file was made from, when its metadata names it."""
    try:
        return read_header(path)[1].get("base_model") or None
    except Exception:
        return None


def config_folder(path: Path, repo_id: str) -> Path:
    """Fetch only the configuration and tokenizer needed to open the local checkpoint."""
    from huggingface_hub import snapshot_download

    path = Path(path).resolve()
    folder = path.parent / f".{path.stem}.hf"
    folder.mkdir(parents=True, exist_ok=True)
    if not (folder / "config.json").is_file():
        snapshot_download(repo_id=repo_id, local_dir=str(folder), allow_patterns=_CONFIG_FILES,
                          ignore_patterns=_NOT_CONFIG)
    return folder


# ------------------------------------------------------------------------------------------------ decoding


def _description(handle, layer: str, metadata_layers: Dict[str, Any]) -> Optional[dict]:
    key = f"{layer}.comfy_quant"
    if key in handle.keys():
        return json.loads(bytes(handle.get_tensor(key).tolist()).decode())
    return metadata_layers.get(layer)


def _decode(description: dict, value: torch.Tensor, sides: Dict[str, Optional[torch.Tensor]]) -> torch.Tensor:
    """A packed weight in float32."""
    kind = description.get("format")
    scale = sides.get("weight_scale")
    if kind in _GROUPED:
        from comfy_kitchen.backends.eager.w4a8_int8 import dequantize_w4a8_int8_weight

        group, rotation = int(description.get("group_size", 16)), int(description.get("convrot_groupsize", 256))
        s_rel, s_channel, codebook = sides["weight_s_rel"], sides["weight_s_channel"], sides.get("weight_codebook")
        if value.dim() == 3:  # an expert bank [E, N, ...]: rows decode independently, so all in one call
            experts, rows = value.shape[:2]
            flat = dequantize_w4a8_int8_weight(value.reshape(experts * rows, -1), s_rel.reshape(experts * rows, -1),
                                               s_channel.reshape(-1).float(), codebook, None, group, rotation,
                                               torch.float32)
            weight = flat.reshape(experts, rows, -1)
        else:
            weight = dequantize_w4a8_int8_weight(value, s_rel, s_channel.float(), codebook, None, group, rotation,
                                                 torch.float32)
    elif kind == "int8_tensorwise":
        weight = value.float() * scale.float()
        settings = {**description.get("params", {}), **description}
        if settings.get("convrot"):
            from comfy_kitchen.backends.eager.quantization import rotate_int8_convrot_weight

            weight = rotate_int8_convrot_weight(weight, int(settings.get("convrot_groupsize", 256)))
    elif kind == "float8_e4m3fn":
        weight = value.float() if scale is None else value.float() * scale.float()
    else:
        raise RuntimeError(f"[H3 Text Encoders] quantized format '{kind}' is not supported by this loader "
                           "(supported: W3A8-W6A8 int, int8, fp8).")
    smoothing = sides.get("pre_quant_scale")
    return weight if smoothing is None else weight * smoothing.float()[None, :]


# ------------------------------------------------------------------------------------------------ names


def _parameter(params: Dict[str, nn.Parameter], name: str) -> Optional[str]:
    """``name`` as the model calls it: the same, or with the head's ``model.`` prefix added or removed."""
    for candidate in (name, name.removeprefix("model."), f"model.{name}"):
        if candidate in params:
            return candidate
    return None


def _target(params: Dict[str, nn.Parameter], key: str, rows: int) -> Optional[Tuple[str, tuple]]:
    """The parameter a quantized tensor goes to and the part of it: the whole parameter, the rows of one piece of a
    table stored in equal pieces (``<table>.shard_<i>.weight``, joined in order as transformers does), or one expert
    of a fused bank (``experts.<e>.gate_proj.weight`` ...)."""
    name = _parameter(params, key) or _parameter(params, key.removesuffix(".weight"))
    if name is not None:
        return name, ()
    shard = _SHARD.match(key)
    if shard is not None:
        name = _parameter(params, f"{shard['table']}.weight")
        if name is not None:
            start = int(shard["index"]) * rows
            return name, (slice(start, start + rows),)
    expert = _PER_EXPERT.match(key)
    if expert is not None:
        piece = expert["piece"]
        name = _parameter(params, f"{expert['bank']}.{'down_proj' if piece == 'down_proj' else 'gate_up_proj'}")
        if name is None or params[name].dim() != 3:
            return None
        if piece == "down_proj":
            return name, (int(expert["expert"]),)
        half = params[name].shape[1] // 2
        return name, (int(expert["expert"]), slice(0, half) if piece == "gate_proj" else slice(half, None))
    return None


def _layer_of(key: str, layers: Dict[str, Any]) -> Optional[str]:
    if key.endswith(".weight") and key.removesuffix(".weight") in layers:
        return key.removesuffix(".weight")
    return key if key in layers else None


def _quantized_layers(path: Path) -> Dict[str, Optional[dict]]:
    header, metadata = read_header(path)
    listed = json.loads(metadata["_quantization_metadata"]).get("layers", {}) if "_quantization_metadata" in metadata else {}
    layers: Dict[str, Optional[dict]] = {key.removesuffix(".comfy_quant"): None for key in header if key.endswith(".comfy_quant")}
    for layer, description in listed.items():
        layers[layer] = description
    return layers


def _dense_tables(header, layers):
    """Large floating-point tables bypass Transformers' shard concatenation."""
    groups = {}
    for key, entry in header.items():
        shard = _SHARD.match(key)
        if shard and _layer_of(key, layers) is None and entry["dtype"] in {"BF16", "F16", "F32", "F8_E4M3", "F8_E5M2"}:
            groups.setdefault(shard["table"], []).append(key)
    return {
        key
        for keys in groups.values()
        if sum(header[key]["data_offsets"][1] - header[key]["data_offsets"][0] for key in keys) > _LARGE_TABLE
        for key in keys
    }


def filled_parameters(params: Dict[str, nn.Parameter], path: Path) -> set:
    """Names of the parameters :func:`hold` writes, so the loader need not initialise them first."""
    header, _ = read_header(path)
    layers = _quantized_layers(path)
    dense_tables = _dense_tables(header, layers)
    found = set()
    for key, entry in header.items():
        layer = _layer_of(key, layers)
        if key not in dense_tables and (layer is None or key.endswith(".comfy_quant")
                                        or key[len(layer):].lstrip(".") in _SIDES):
            continue
        hit = _target(params, key, int(entry["shape"][0]))
        if hit is not None:
            found.add(hit[0])
    return found


# ------------------------------------------------------------------------------------------------ holding


def _open_checkpoint(path: Path):
    from safetensors import safe_open

    # Transformers likewise uses pread on Windows: a copy-on-write map of a
    # large checkpoint can exhaust the system commit limit before a tensor is read.
    options = {"backend": "pread"} if sys.platform == "win32" else {}
    try:
        return safe_open(str(path), framework="pt", device="cpu", **options)
    except TypeError as error:
        if options:
            raise RuntimeError("Large Windows checkpoints require safetensors >= 0.8.0.") from error
        raise


def _table_rows(source, key: str):
    return source.get_slice(key) if sys.platform == "win32" else source.get_tensor(key)


def _select_rows(table, rows: torch.Tensor) -> torch.Tensor:
    if isinstance(table, torch.Tensor):
        if table.dtype in _FLOAT8:
            return table.view(torch.uint8)[rows].view(table.dtype)
        return table[rows]
    unique, inverse = rows.unique(return_inverse=True)
    chunks = [table[row:row + 1] for row in unique.tolist()]
    if chunks[0].dtype in _FLOAT8:
        return torch.cat([chunk.view(torch.uint8) for chunk in chunks])[inverse].view(chunks[0].dtype)
    return torch.cat(chunks)[inverse]


def hold(model: nn.Module, path: Path, source=None, *, packed_experts: bool = False) -> int:
    """Keep the packed matrices of ``path`` in ``model``, expanded only while their module runs. Returns how many."""
    params = dict(model.named_parameters())
    owners: Dict[str, Tuple[nn.Module, str]] = {}
    for module_name, module in model.named_modules():
        for leaf, _ in module.named_parameters(recurse=False):
            owners[f"{module_name}.{leaf}" if module_name else leaf] = (module, leaf)
    layers = _quantized_layers(path)
    header, _ = read_header(path)
    dense_tables = _dense_tables(header, layers)
    entries: Dict[str, List[Tuple[tuple, str, dict]]] = {}  # parameter -> [(part, key, description)]
    source_context = nullcontext(source) if source is not None else _open_checkpoint(path)
    with source_context as handle:
        metadata_layers = layers
        for key in handle.keys():
            layer = _layer_of(key, layers)
            if key not in dense_tables and (layer is None or key.endswith(".comfy_quant")
                                            or key[len(layer):].lstrip(".") in _SIDES):
                continue
            hit = _target(params, key, int(handle.get_slice(key).get_shape()[0]))
            if hit is None:
                raise RuntimeError(f"[H3 Text Encoders] quantized tensor {key} of {path.name} has no parameter in the model.")
            description = (_description(handle, layer, metadata_layers) or {}) if layer is not None else {}
            entries.setdefault(hit[0], []).append((hit[1], key, description))
        held = 0
        for name, parts in entries.items():
            module, leaf = owners[name]
            parameter = params[name]
            shape, dtype = tuple(parameter.shape), parameter.dtype
            if isinstance(module, nn.Embedding) and all(k in dense_tables or _rowwise(d, handle, k) for _, k, d in parts):
                table = []
                for part, key, _ in parts:
                    layer = _layer_of(key, layers) or key.removesuffix(".weight")
                    scale_key = f"{layer}.weight_scale"
                    if key in dense_tables and scale_key not in header:
                        scale_key = f"{_SHARD.match(key)['table']}.weight_scale"
                    scale = None
                    if scale_key in header:
                        dims = header[scale_key]["shape"]
                        scale = (handle.get_tensor(scale_key) if not dims or dims == [1]
                                 else _table_rows(handle, scale_key))
                    table.append((part, _table_rows(handle, key), scale))
                _look_up(module, parameter, table)
                held += len(parts)
                continue
            stored = []
            for index, (part, key, description) in enumerate(parts):
                layer = _layer_of(key, layers)
                prefix = f"_pk_{leaf}_{index}"
                module.register_buffer(f"{prefix}_value", handle.get_tensor(key), persistent=False)
                sides = []
                for side in _SIDES:
                    side_key = f"{layer}.{side}"
                    if side_key in handle.keys():
                        module.register_buffer(f"{prefix}_{side}", handle.get_tensor(side_key), persistent=False)
                        sides.append(side)
                stored.append((part, prefix, sides, description))
                held += 1
            parameter.data = torch.empty(0, dtype=dtype)
            plan = getattr(module, "_pk_plan", [])
            plan.append((leaf, shape, dtype, stored))
            module._pk_plan = plan
    for module in {id(m): m for m, _ in owners.values() if hasattr(m, "_pk_plan")}.values():
        if packed_experts and _install_packed_experts(module):
            continue
        module.register_forward_pre_hook(_expand_hook, with_kwargs=True)
        module.register_forward_hook(_empty_hook)
    _tables_on_cpu(model)
    return held


def _rowwise(description: dict, handle, key: str) -> bool:
    """int8 with one scale per row (no rotation): rows decode alone, so a table can be looked up without expanding."""
    if description.get("format") != "int8_tensorwise" or description.get("convrot"):
        return False
    scale_key = key.removesuffix(".weight") + ".weight_scale"
    if scale_key not in handle.keys():
        return False
    rows = handle.get_slice(key).get_shape()[0]
    return tuple(handle.get_slice(scale_key).get_shape()) in {(rows,), (rows, 1)}


def _install_packed_experts(module: nn.Module) -> bool:
    """Use the W4A8 linear kernel directly for Qwen4's fused expert banks."""
    if type(module).__name__ != "Qwen4MoeTextExperts":
        return False

    plans = {leaf: stored for leaf, _, _, stored in module._pk_plan}
    if set(plans) != {"gate_up_proj", "down_proj"}:
        return False
    for stored in plans.values():
        if len(stored) != 1:
            return False
        part, _, sides, description = stored[0]
        if (part or description.get("format") != "asym_w4a8_int8" or "pre_quant_scale" in sides
                or not {"weight_s_rel", "weight_s_channel"}.issubset(sides)):
            return False
    try:
        from comfy_kitchen.tensor.w4a8_int8 import w4a8_int8_linear
    except ImportError:
        return False

    original = module.forward
    use_kernel = True

    def linear(states, expert, leaf):
        _, prefix, _, description = plans[leaf][0]
        buffers = module._buffers
        return w4a8_int8_linear(
            states, buffers[f"{prefix}_value"][expert],
            buffers[f"{prefix}_weight_s_rel"][expert], buffers[f"{prefix}_weight_s_channel"][expert],
            codebook=buffers.get(f"{prefix}_weight_codebook"),
            group_size=int(description.get("group_size", 16)),
            convrot_groupsize=int(description.get("convrot_groupsize", 256)),
            out_dtype=states.dtype,
        )

    def forward(hidden_states, top_k_index, top_k_weights):
        nonlocal use_kernel
        if use_kernel and hidden_states.is_cuda and hidden_states.dtype in (torch.float16, torch.bfloat16):
            try:
                experts, order = top_k_index.flatten().sort()
                counts = experts.bincount(minlength=module.num_experts).tolist()
                weights = top_k_weights.flatten()[order]
                tokens = order // top_k_index.shape[-1]
                output = torch.zeros_like(hidden_states)
                start = 0
                for expert, count in enumerate(counts):
                    stop = start + count
                    if count and expert < module.num_experts:
                        indices = tokens[start:stop]
                        gate, up = linear(hidden_states[indices], expert, "gate_up_proj").chunk(2, dim=-1)
                        values = linear(module.act_fn(gate) * up, expert, "down_proj")
                        output.index_add_(0, indices, (values * weights[start:stop, None]).to(output.dtype))
                    start = stop
                return output
            except torch.OutOfMemoryError:
                raise
            except (RuntimeError, ValueError, NotImplementedError) as error:
                import logging

                logging.getLogger(__name__).warning("Qwen4 W4A8 expert kernel unavailable: %s", error)
                use_kernel = False

        args = (hidden_states, top_k_index, top_k_weights)
        try:
            _expand_hook(module, args, {})
            return original(*args)
        finally:
            _empty_hook(module, args, None)

    module.forward = forward
    return True


def _routed(args, kwargs, banks: int) -> Optional[torch.Tensor]:
    """The experts a mixture-of-experts forward uses: its integer routing indices (``top_k_index``), if any."""
    for value in (*args, *kwargs.values()):
        if torch.is_tensor(value) and not value.is_floating_point() and value.dtype != torch.bool and value.numel():
            if int(value.max()) < banks:
                return value.unique()
    return None


def _expand_hook(module: nn.Module, args, kwargs) -> None:
    for leaf, shape, dtype, stored in module._pk_plan:
        parameter = module._parameters[leaf]
        value0 = module._buffers[f"{stored[0][1]}_value"]
        if parameter.numel() == 0:
            parameter.data = torch.empty(shape, dtype=dtype, device=value0.device)  # experts not routed stay unset
        experts = _routed(args, kwargs, shape[0]) if len(shape) == 3 and len(stored) == 1 and not stored[0][0] else None
        for part, prefix, sides, description in stored:
            value = module._buffers[f"{prefix}_value"]
            found = {side: module._buffers[f"{prefix}_{side}"] for side in sides}
            if experts is not None:
                banks = value.shape[0]
                value = value[experts]
                found = {s: (t[experts] if t.dim() > 0 and t.shape[0] == banks and t.numel() > 1 else t) for s, t in found.items()}
                parameter.data[experts] = _decode(description, value, found).to(dtype).reshape(len(experts), *shape[1:])
                continue
            target = parameter.data[part] if part else parameter.data
            target.copy_(_decode(description, value, found).to(dtype).reshape(target.shape))


def _empty_hook(module: nn.Module, _args, _output) -> None:
    for leaf, _shape, dtype, _stored in module._pk_plan:
        parameter = module._parameters[leaf]
        parameter.data = torch.empty(0, dtype=dtype, device=parameter.device)


def _look_up(module: nn.Embedding, parameter: nn.Parameter, parts) -> None:
    """Keep the original shards and gather only the requested rows."""
    parts = sorted(parts, key=lambda item: item[0][0].start if item[0] else 0)
    shapes = [value.shape if isinstance(value, torch.Tensor) else value.get_shape() for _, value, _ in parts]
    shard_rows, width = shapes[0]
    if sum(shape[0] for shape in shapes) != parameter.shape[0] or any(
        shape[1] != width or (part[0].start if part else 0) != index * shard_rows
        for index, ((part, _, _), shape) in enumerate(zip(parts, shapes))
    ):
        raise RuntimeError("[H3 Text Encoders] Incomplete or inconsistent embedding table shards.")

    def lookup(ids: torch.Tensor) -> torch.Tensor:
        indices = ids.reshape(-1)
        shard_ids = indices // shard_rows
        if indices.numel() and (int(indices.min()) < 0 or int(indices.max()) >= row_count):
            raise IndexError("Embedding index out of range")
        result = torch.empty((indices.numel(), width), dtype=dtype)
        for shard_id in shard_ids.unique().tolist():
            _, values, scales = parts[shard_id]
            positions = (shard_ids == shard_id).nonzero(as_tuple=True)[0]
            rows = indices[positions] - shard_id * shard_rows
            selected = _select_rows(values, rows)
            if scales is not None:
                scalar = isinstance(scales, torch.Tensor) and scales.numel() == 1
                scale = scales if scalar else _select_rows(scales, rows).reshape(-1, 1)
                selected = selected.float() * scale.float()
            result[positions] = selected.to(dtype)
        return result.reshape(*ids.shape, width)

    row_count, dtype = parameter.shape[0], parameter.dtype
    _replace_forward(module, parameter, lookup)


def _tables_on_cpu(model: nn.Module) -> None:
    """Embedding tables over 1 GB leave the module tree: ``model.to("cuda")`` would otherwise copy them to the GPU."""
    for module in model.modules():
        if isinstance(module, nn.Embedding) and not getattr(module, "_pk_lookup", False):
            weight = module.weight
            if weight.numel() * weight.element_size() > _LARGE_TABLE:
                table = weight.data.cpu()
                _replace_forward(module, weight, lambda rows, table=table: table[rows])


def _replace_forward(module: nn.Embedding, parameter: nn.Parameter, rows_of: Callable[[torch.Tensor], torch.Tensor]) -> None:
    dtype, padding = parameter.dtype, module.padding_idx
    parameter.data = torch.empty(0, dtype=dtype)

    def forward(ids: torch.Tensor) -> torch.Tensor:
        flat = ids.cpu()
        rows = rows_of(flat)
        if padding is not None:
            rows = rows.masked_fill((flat == padding).unsqueeze(-1), 0)
        return rows.to(dtype).to(ids.device)

    module.forward = forward
    module._pk_lookup = True


# ------------------------------------------------------------------------------------------------ loading


def from_pretrained(factory, folder: Path, path: Path, dtype: torch.dtype, *, packed_experts: bool = False):
    """Load regular tensors with Transformers and attach packed weights and tables separately."""
    from transformers import AutoConfig, PreTrainedModel
    from transformers.models.auto.auto_factory import _get_model_class

    original = getattr(PreTrainedModel, "_initialize_missing_keys", None)

    def skip_filled(model, *args, **kwargs):  # would fill them with random values first: tens of GB for MoE
        params = dict(model.named_parameters())
        for name in filled_parameters(params, path):
            params[name]._is_hf_initialized = True
        return original(model, *args, **kwargs)

    if original is not None:
        PreTrainedModel._initialize_missing_keys = skip_filled
    try:
        header, _ = read_header(path)
        layers = _quantized_layers(path)
        dense_tables = _dense_tables(header, layers)
        dense_scales = {f"{_SHARD.match(key)['table']}.weight_scale" for key in dense_tables}
        dense_scales.update(f"{key.removesuffix('.weight')}.weight_scale" for key in dense_tables)
        config = AutoConfig.from_pretrained(str(folder), trust_remote_code=False)
        if type(config) not in factory._model_mapping:
            raise ValueError(f"{factory.__name__} does not support {type(config).__name__}")
        model_class = _get_model_class(config, factory._model_mapping)
        with _open_checkpoint(path) as source:
            weights = {
                key: source.get_slice(key)
                for key in header
                if key not in dense_tables and key not in dense_scales
                and not key.endswith(".comfy_quant") and _layer_of(key, layers) is None
                and not (key.rsplit(".", 1)[-1] in _SIDES and key.rsplit(".", 1)[0] in layers)
            }
            model = model_class.from_pretrained(None, config=config, state_dict=weights, dtype=dtype)
            hold(model, path, source, packed_experts=packed_experts)
    finally:
        if original is not None:
            PreTrainedModel._initialize_missing_keys = original
    return model
