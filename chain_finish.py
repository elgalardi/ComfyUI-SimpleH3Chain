"""Simple H3 Save Scene & Final: one node in place of Segment Save + Chain End + Assemble Final Video.

Each scene is saved exactly as Segment Save does (video, checkpoint, prompt), the loop continues exactly as Chain
End does (this node is the loop's end: later scenes run through a clone of it), and after the last scene the final
video is assembled exactly as Assemble Final Video does. There is a single preview, the final video, and it can be
turned off. video_path goes to Simple H3 Clip Bin."""
from .stable_engine import chain_nodes as _chain

CONTINUATION_SUFFIX = ".h3ctx.safetensors"  # next to a finished video: what Continue needs to carry it on


def save_continuation(video_path, state, images, sampled_latent):
    """Save the last scene's sampled AV latent and context frames next to the finished video, so a later run
    can continue it exactly as the chain continues a scene inside one run (masked AV: the same take, no
    re-encoding), instead of guiding from the decoded MP4, which changes the texture at the join."""
    from safetensors.torch import save_file
    compact = _chain._compact_latent(sampled_latent)
    video, audio = compact["samples"]
    length = int(state["plan"]["compatibility"]["context_length"])
    tensors = {"video": video.contiguous(), "audio": audio.contiguous(),
               "context_frames": images[-length:].detach().cpu().contiguous()}
    keystone = _keystone_to_keep(state, video, sampled_latent)
    if keystone is not None:
        tensors["keystone_video"] = keystone.detach().cpu().contiguous()
    refined = sampled_latent.get("_simple_h3_refined_latent") if isinstance(sampled_latent, dict) else None
    if isinstance(refined, dict):
        refined_video, refined_audio = _chain._compact_latent(refined)["samples"]
        tensors.update(refined_video=refined_video.contiguous(), refined_audio=refined_audio.contiguous())
    path = str(video_path) + CONTINUATION_SUFFIX
    save_file(tensors, path + ".tmp", metadata={"format": "simple_h3_continuation_v1"})
    import os
    os.replace(path + ".tmp", path)
    return path


def _keystone_to_keep(state, video, sampled_latent):
    """The keystone the next continuation should use: the one locked into this clip, the one this take already
    had, or, for a take that starts here, this clip's own clean first latent."""
    if isinstance(sampled_latent, dict) and "_simple_h3_keystone_real" in sampled_latent:
        return video[:, :, 0:1]
    inherited = state.get("keystone_latent") if isinstance(state, dict) else None
    if inherited is not None:
        return inherited if inherited.ndim == 5 else inherited.unsqueeze(0)
    if not isinstance(state, dict) or state.get("external_context"):
        return None
    if int(state.get("index", 1)) <= 1:
        return video[:, :, 0:1]
    try:  # a take of several scenes in one run: scene 1's first latent
        from . import SimpleH3ChainContext
        return SimpleH3ChainContext._keystone_of(state)
    except Exception:  # noqa: BLE001 - no keystone is never an error
        return None


class SimpleH3ChainSaveFinish(_chain.MiniMaxH3ChainLoopEnd):
    CATEGORY = "MiniMax H3/Simple Chain"
    FUNCTION = "finish"
    OUTPUT_NODE = True
    RETURN_TYPES = ("STRING", _chain.MANIFEST_TYPE)
    RETURN_NAMES = ("video_path", "manifest")
    OUTPUT_TOOLTIPS = (
        "The finished clip of this run, a temporary file: connect it to Simple H3 Clip Bin, which keeps, shows "
        "and joins the clips.",
        "The completed chain manifest, as Chain End gives it.",
    )
    DESCRIPTION = ("Finishes the run: saves each scene, continues the loop and, after the last scene, joins them "
                   "into the run's clip (with its continuation latent) for Simple H3 Clip Bin. No preview and "
                   "nothing kept in output: the Clip Bin is where clips are seen, kept and joined.")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "flow": (_chain.FLOW_TYPE, {
                    "rawLink": True,
                    "tooltip": "Connect DIRECTLY from Loop Start's flow output (as Chain End)."}),
                "state": (_chain.STATE_TYPE, {"tooltip": "Current state from Current Shot."}),
                "images": ("IMAGE", {"tooltip": "Delivered scene images AFTER the trim (as Segment Save and "
                                                "Chain End). Their tail is the next scene's context."}),
                "sampled_latent": ("LATENT", {"tooltip": "Raw sampler output of the scene."}),
            },
            "optional": {
                "audio": ("AUDIO", {"tooltip": "Delivered decoded audio AFTER the trim (as Segment Save)."}),
                "delivery_images": ("IMAGE", {"tooltip": "Optional refined frames AFTER the same trim (as Segment "
                                                         "Save)."}),
                "source_audio": ("AUDIO", {"tooltip": "The full source song, only when the plan uses source audio."}),
                "preserve_recovery": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Keep this run's checkpoints for a later refined pass (otherwise they are removed)."}),
                "use_video_audio": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Use the original soundtrack of the video in the upstream VHS loader instead of the "
                               "plan's audio."}),
            },
            "hidden": {"dynprompt": "DYNPROMPT", "unique_id": "UNIQUE_ID", "prompt": "PROMPT",
                       "extra_pnginfo": "EXTRA_PNGINFO"},
        }

    @classmethod
    def IS_CHANGED(cls, *args, **kwargs):
        return float("NaN")

    def finish(self, flow, state, images, sampled_latent, audio=None, delivery_images=None, source_audio=None,
               preserve_recovery=False, use_video_audio=False, dynprompt=None, unique_id=None, prompt=None,
               extra_pnginfo=None, **_ignored):
        saved = _chain.MiniMaxH3ChainSegmentSave().save(
            state, images, sampled_latent, audio=audio, prompt=prompt, extra_pnginfo=extra_pnginfo,
            delivery_images=delivery_images, show_preview=False)
        segment = saved["result"][0]
        ended = self.end(flow, state, images, sampled_latent, segment, dynprompt=dynprompt, unique_id=unique_id)
        if isinstance(ended, dict):
            return ended  # more scenes: the loop continues through a clone of this node
        manifest = ended[0]
        from . import SimpleH3ChainAssemble
        final = SimpleH3ChainAssemble().assemble(
            manifest, "%date:yyyy-MM-dd_HH-mm-ss%", False, source_audio=source_audio,
            preserve_recovery=bool(preserve_recovery), use_video_audio=bool(use_video_audio),
            prompt=prompt, unique_id=unique_id)
        try:
            save_continuation(final["result"][0], state, images, sampled_latent)
        except Exception as error:  # noqa: BLE001 - the video is fine; Continue then uses the video path
            _chain._LOG.warning("Simple H3 Save Scene & Final: no continuation latent saved (%s).", error)
        status = (final.get("ui") or {}).get("text") or ["clip ready for the Clip Bin"]
        return {"ui": {"text": list(status)}, "result": (final["result"][0], manifest)}


NODE_CLASS_MAPPINGS = {"SimpleH3ChainSaveFinish": SimpleH3ChainSaveFinish}
NODE_DISPLAY_NAME_MAPPINGS = {"SimpleH3ChainSaveFinish": "Simple H3 Finish Clip (to Clip Bin)"}
