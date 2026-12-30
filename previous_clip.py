"""Simple H3 Previous Clip: continue from the newest clip of the Clip Bin.

When continue_previous is on (connect the `continue` output of Director Chat, which is on when you press Continue on
a prompt card), the newest clip in the Clip Bin becomes the continuation context of this run, prepared exactly like
Simple H3 Existing Video — Continuation Context with prepend off: the new clip starts where the previous one ended
(picture and sound) and contains only the new part, so clips join seamlessly in the bin's final. When it is off, or
the bin is empty, nothing is given and the run starts fresh. Connect external_context to Simple H3 Start / Resume."""
import os

from .stable_engine import chain_nodes as _chain
from . import clip_bin


def newest_clip(bin_name, root=None):
    """Path of the newest clip in the bin, or None."""
    data = clip_bin.listing(bin_name, root)
    if not data["clips"]:
        return None
    clip = data["clips"][-1]
    return os.path.join(clip_bin.bin_dir(bin_name, root), clip_bin.CLIPS, clip["file"])


class SimpleH3PreviousClip:
    CATEGORY = "MiniMax H3/Simple Chain"
    FUNCTION = "prepare"
    RETURN_TYPES = (_chain.EXTERNAL_CONTEXT_TYPE, "STRING")
    RETURN_NAMES = ("external_context", "status")
    OUTPUT_TOOLTIPS = ("Continuation context for Simple H3 Start / Resume, or nothing when not continuing.",
                       "Which clip is continued, or why the run starts fresh.")
    DESCRIPTION = ("Continue from the newest clip of the Clip Bin when continue_previous is on (the Continue button "
                   "of Director Chat). Otherwise the run starts fresh.")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "plan": (_chain.PLAN_TYPE, {"tooltip": "The run's plan (as Existing Video — Continuation "
                                                       "Context)."}),
                "bin_name": ("STRING", {"default": "",
                                        "tooltip": "Leave it empty: it uses the Clip Bin of this workflow. Write a "
                                                   "folder only to continue from another bin."}),
                "continue_previous": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Connect the `continue` output of Director Chat: on when you press Continue on a "
                               "prompt, off with Use."}),
            },
            "hidden": {"prompt": "PROMPT"},
        }

    @staticmethod
    def _bin(bin_name, prompt):
        return bin_name if str(bin_name or "").strip() else clip_bin.bin_from_prompt(prompt)

    @classmethod
    def IS_CHANGED(cls, plan=None, bin_name="", continue_previous=False, prompt=None, **_):
        if not continue_previous:
            return "fresh"
        path = newest_clip(cls._bin(bin_name, prompt))
        try:
            return f"{path}:{os.path.getmtime(path)}" if path else "empty"
        except OSError:
            return "missing"

    def prepare(self, plan, bin_name="", continue_previous=False, prompt=None):
        if not continue_previous:
            return (None, "New scene: starts fresh (Use).")
        path = newest_clip(self._bin(bin_name, prompt))
        if not path or not os.path.isfile(path):
            _chain._LOG.warning("Simple H3 Previous Clip: the Clip Bin is empty, the run starts fresh.")
            return (None, "Continue asked, but the Clip Bin has no clip yet: the run starts fresh.")
        from comfy_api.latest import InputImpl
        from . import SimpleH3ExistingVideoContext
        context, status = SimpleH3ExistingVideoContext().prepare(
            plan, source_fps=24.0, prepend_original=False, source_video=InputImpl.VideoFromFile(path))
        exact = load_continuation(path)
        if exact and isinstance(context, dict):
            # the same take, carried on from its sampled latent (masked AV), as scenes continue inside one run
            context.update(exact)
            return (context, f"Continues from {os.path.basename(path)} (same take, from its latent). {status}")
        return (context, f"Continues from {os.path.basename(path)} (from its video). {status}")


def load_continuation(clip_path):
    """The sampled AV latent Save Scene & Final left next to the clip, or None (clips from elsewhere)."""
    from .clip_bin import CONTINUATION_SUFFIX
    path = str(clip_path) + CONTINUATION_SUFFIX
    if not os.path.isfile(path):
        return None
    try:
        from safetensors.torch import load_file
        tensors = load_file(path)
    except Exception as error:  # noqa: BLE001 - a broken file: continue from the video instead
        _chain._LOG.warning("Simple H3 Previous Clip: cannot read %s (%s); continuing from the video.", path, error)
        return None
    if "video" not in tensors or "audio" not in tensors:
        return None
    exact = {"previous_latent": {"samples": [tensors["video"], tensors["audio"]]}}
    if "refined_video" in tensors and "refined_audio" in tensors:
        exact["previous_refined_latent"] = {"samples": [tensors["refined_video"], tensors["refined_audio"]]}
    # the take's keystone (its first clip's first latent); a clip saved before keystones were kept gives its own
    exact["keystone_latent"] = tensors["keystone_video"] if "keystone_video" in tensors else tensors["video"][:, :, 0:1]
    return exact


NODE_CLASS_MAPPINGS = {"SimpleH3PreviousClip": SimpleH3PreviousClip}
NODE_DISPLAY_NAME_MAPPINGS = {"SimpleH3PreviousClip": "Simple H3 Previous Clip (Continue)"}
