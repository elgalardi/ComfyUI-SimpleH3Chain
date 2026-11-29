"""Simple H3 Text Encoder Key: use a smaller text encoder (Qwen 3.5, Qwen 3.8, Gemma 4...) with MiniMax H3.

The work is done by the Plato's Key runtime from ComfyUI-H3-Text-Encoders by alisson-anjos (GNU GPL v3,
https://github.com/alisson-anjos/ComfyUI-H3-Text-Encoders), vendored unchanged in third_party/platos_key (see
VENDORED.md): the projection to H3's 5120-dim space, the text-encoder LoRA of pk_lora keys, reference pictures
through the donor's vision tower when the key supports it, token alignment and the token-0 sink that keeps the
first spoken word whole. This node only adds what the original lacks: the patch survives clone(), so a LoRA
loader or CLIP Set Last Layer after it no longer drops it silently.
"""

from __future__ import annotations

from .third_party.platos_key import nodes as _pk

CATEGORY = "MiniMax H3/Simple Chain/Loaders"


class _KeyedCLIP:
    """Placed in front of the CLIP's own class; clone() returns a copy with the same key applied."""

    def clone(self, *args, **kwargs):
        plain = self._h3_plain_class.clone(self, *args, **kwargs)
        return attach_key(plain, **self._h3_key_args)


_CLASSES = {}


def attach_key(clip, key_file, strength=1.0, first_word_fix=True):
    if isinstance(clip, _KeyedCLIP):  # a second key replaces the first one instead of stacking on it
        clip = clip._h3_plain_class.clone(clip)
    plain_class = type(clip)
    patched = _pk.PlatosKeyPatchCLIP().patch(clip, key_file, float(strength),
                                             inject_token0_sink=bool(first_word_fix))[0]
    if plain_class not in _CLASSES:
        _CLASSES[plain_class] = type(f"H3Keyed{plain_class.__name__}", (_KeyedCLIP, plain_class),
                                     {"_h3_plain_class": plain_class})
    patched.__class__ = _CLASSES[plain_class]
    patched._h3_key_args = {"key_file": key_file, "strength": float(strength), "first_word_fix": bool(first_word_fix)}
    return patched


class SimpleH3TextEncoderKey:
    """Load CLIP (Qwen 3.5, Qwen 3.8, Gemma 4...) + its Plato's Key = a text encoder MiniMax H3 understands."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "clip": ("CLIP", {"tooltip": "The smaller text encoder from Load CLIP (Qwen 3.5, Qwen 3.8, Gemma 4...)."}),
            "key_file": (_pk.discover_key_files(), {"tooltip": "The Plato's Key that matches that encoder, from "
                                                               "ComfyUI/models/clip_projections/. pk_lora keys "
                                                               "also carry a small LoRA for the encoder; vision "
                                                               "keys also read the reference pictures."}),
            "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05,
                                   "tooltip": "1.0 is the calibrated map. Lower follows the prompt more loosely, "
                                              "higher more strictly."}),
            "first_word_fix": ("BOOLEAN", {"default": True,
                                           "tooltip": "Restores the first token H3 expects, so the first spoken "
                                                      "word of the video is not clipped."}),
        }}

    RETURN_TYPES = ("CLIP",)
    RETURN_NAMES = ("clip",)
    FUNCTION = "attach"
    CATEGORY = CATEGORY

    def attach(self, clip, key_file, strength=1.0, first_word_fix=True):
        return (attach_key(clip, key_file, strength, first_word_fix),)


NODE_CLASS_MAPPINGS = {"SimpleH3TextEncoderKey": SimpleH3TextEncoderKey}
NODE_DISPLAY_NAME_MAPPINGS = {"SimpleH3TextEncoderKey": "Simple H3 Text Encoder Key (Plato's Key)"}
