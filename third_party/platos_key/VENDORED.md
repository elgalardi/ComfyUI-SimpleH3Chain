# Plato's Key (vendored)

Source: https://github.com/alisson-anjos/ComfyUI-H3-Text-Encoders by alisson-anjos, GNU GPL v3.
Commit: 8a38d36 (2026-12-07, v0.11.2).

Files: `platos_key_core.py`, `quantized_loader.py`, `qwen4_native.py` and `keys/h3_qwen32b_token0_sink.safetensors` unchanged; `nodes.py` unchanged except the
calibration-node import and the node registrations at its end are removed. SimpleH3Chain's `text_encoder_key.py`
calls `PlatosKeyPatchCLIP.patch` and only adds a CLIP class whose `clone()` re-applies the patch.

To update: copy `platos_key_core.py`, `quantized_loader.py`, `qwen4_native.py`, `keys/h3_qwen32b_token0_sink.safetensors` and `nodes.py` from the new
upstream commit, cut `nodes.py` at `from .calibrate_node import`, and update the commit above.
