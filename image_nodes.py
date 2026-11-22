"""Focused still-image generation nodes for MiniMax H3.

The graph surface is ours; low-level tensor conventions come directly from
ComfyUI's native MiniMax H3 implementation.
"""

import math
import re

import torch
import torch.nn.functional as F

import comfy.model_sampling
import comfy.samplers
import comfy.utils
from comfy_extras.nodes_minimax_h3 import (
    CANVAS_MULTIPLE,
    REF_IMAGE_SHORT_EDGE,
    _empty_av_latent,
    _resize,
)


CATEGORY = "MiniMax H3/Simple Chain/Image"


class SimpleH3ImageBatchPrepare:
    """Prepare one to four independent still-image samples without storyboard logic."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "clip": ("CLIP",),
                "vae": ("VAE",),
                "prompt": ("STRING", {"forceInput": True}),
                "width": ("INT", {"default": 1344, "min": 256, "max": 6144, "step": 32}),
                "height": ("INT", {"default": 768, "min": 256, "max": 6144, "step": 32}),
                "batch_count": ("INT", {"default": 1, "min": 1, "max": 4, "step": 1}),
                "candidate_frames": ([5, 22], {"default": 5}),
            },
            "optional": {
                "reference_image_1": ("IMAGE",),
                "reference_image_2": ("IMAGE",),
                "reference_image_3": ("IMAGE",),
                "reference_image_4": ("IMAGE",),
            },
        }

    RETURN_TYPES = ("CONDITIONING", "LATENT", "STRING", "STRING")
    RETURN_NAMES = ("positive", "latent", "final_prompt", "info")
    FUNCTION = "prepare"
    CATEGORY = CATEGORY

    def prepare(self, clip, vae, prompt, width, height,
                batch_count, candidate_frames, reference_image_1=None,
                reference_image_2=None, reference_image_3=None,
                reference_image_4=None):
        width = max(32, round(int(width) / 32) * 32)
        height = max(32, round(int(height) / 32) * 32)
        batch_count = max(1, min(4, int(batch_count)))
        indexed_references = [
            (index, image) for index, image in enumerate((
                reference_image_1, reference_image_2,
                reference_image_3, reference_image_4,
            ), 1) if image is not None
        ]
        requested_subjects = {
            int(value) for value in re.findall(
                r"(?:<Picture\s+|\bS)([1-4])(?:>|\b)", str(prompt), re.IGNORECASE
            )
        }
        active_references = (
            [(index, image) for index, image in indexed_references if index in requested_subjects]
            if requested_subjects else indexed_references
        )
        references = [image for _, image in active_references]
        if references:
            labels = ", ".join(
                f"vision reference {position} depicts S{subject_index}"
                for position, (subject_index, _image) in enumerate(active_references, 1)
            )
            reference_rule = (
                f"Connected identity references: {labels}. Preserve recognizable identity "
                "while following the requested composition. Do not copy the reference layout, "
                "background, crop, borders, or pose unless explicitly requested. "
            )
        else:
            reference_rule = "No identity reference is connected. "
        final_prompt = (
            "Create one single finished high-detail image per batch sample. Each output must be "
            "an independent full-frame composition, never a storyboard, grid, collage, contact "
            "sheet, split screen, sequence, captioned panel, or duplicated layout. "
            f"{reference_rule}\n\n{str(prompt).strip()}"
        )
        frames = int(candidate_frames)
        latent, natural_frames = _empty_av_latent(
            width, height, frames, batch_size=batch_count
        )
        latent["h3_context_frames"] = natural_frames
        latent["h3_requested_frames"] = natural_frames
        latent["h3_image_batch_count"] = batch_count
        latent["h3_frames_per_batch"] = natural_frames
        vision_references = [image[:1, ..., :3] for image in references]
        tokens = clip.tokenize(final_prompt, images=vision_references)
        conditioning = clip.encode_from_tokens_scheduled(tokens)
        return (
            conditioning,
            latent,
            final_prompt,
            f"H3 independent image batch · {batch_count} outputs · {len(references)} scene-selected refs · "
            f"{width}x{height} · {natural_frames} candidates per output",
        )


class SimpleH3ImageSampling:
    PROFILES = {
        "LightX balanced | ER-SDE 6 steps": ("er_sde", 6),
        "LightX fastest | ER-SDE 4 steps": ("er_sde", 4),
        "LightX studio balanced | ER-SDE 8 steps": ("er_sde", 8),
        "LightX studio quality | ER-SDE 12 steps": ("er_sde", 12),
        "Base balanced | RES 12 steps": ("res_multistep", 12),
        "Base quality | RES 20 steps": ("res_multistep", 20),
    }

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL",),
            "profile": (list(cls.PROFILES), {"default": "LightX balanced | ER-SDE 6 steps"}),
            "shift_video": ("FLOAT", {"default": 12.0, "min": 0.01, "max": 100.0, "step": 0.1}),
            "shift_audio": ("FLOAT", {"default": 3.0, "min": 0.01, "max": 100.0, "step": 0.1}),
        }}

    RETURN_TYPES = ("MODEL", "SAMPLER", "SIGMAS", "STRING")
    RETURN_NAMES = ("model", "sampler", "sigmas", "info")
    FUNCTION = "build"
    CATEGORY = CATEGORY

    def build(self, model, profile, shift_video, shift_audio):
        sampler_name, steps = self.PROFILES[profile]
        patched = model.clone()

        class H3Sampling(comfy.model_sampling.ModelSamplingAV, comfy.model_sampling.CONST):
            pass

        original = patched.get_model_object("model_sampling")
        sampling = H3Sampling(patched.model.model_config)
        sampling.set_parameters(
            shift=float(shift_video), audio_shift=float(shift_audio),
            multiplier=getattr(original, "multiplier", 1000),
        )
        if hasattr(original, "noise_scale"):
            sampling.set_noise_scale(original.noise_scale)
        patched.add_object_patch("model_sampling", sampling)
        options = patched.model_options.get("transformer_options", {}).copy()
        options["minimax_h3_sigma_shift_video"] = float(shift_video)
        options["minimax_h3_sigma_shift_audio"] = float(shift_audio)
        patched.model_options["transformer_options"] = options
        sampler = comfy.samplers.sampler_object(sampler_name)
        sigmas = comfy.samplers.calculate_sigmas(sampling, "simple", steps).cpu()
        return patched, sampler, sigmas, f"{profile} · shifts {shift_video:g}/{shift_audio:g}"


class SimpleH3ImageDecode:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"samples": ("LATENT",), "vae": ("VAE",)}}

    RETURN_TYPES = ("IMAGE", "INT", "STRING", "INT")
    RETURN_NAMES = ("candidate_frames", "frame_count", "info", "batch_count")
    FUNCTION = "decode"
    CATEGORY = CATEGORY

    def decode(self, samples, vae):
        batch_count = max(1, int(samples.get("h3_image_batch_count", 1)))
        latent = samples["samples"]
        if latent.is_nested:
            latent = latent.unbind()[0]
        images = vae.decode(latent)
        if images.ndim == 5:
            images = images.reshape(-1, *images.shape[-3:])
        elif images.ndim != 4:
            raise ValueError("MiniMax H3 VAE returned an unsupported image tensor.")
        frames_per_batch = max(1, int(samples.get(
            "h3_frames_per_batch", samples.get("h3_requested_frames", images.shape[0])
        )))
        keep = min(int(images.shape[0]), frames_per_batch * batch_count)
        images = images[:keep].contiguous()
        return (
            images,
            int(images.shape[0]),
            f"decoded {int(images.shape[0])} candidates across {batch_count} image batches",
            batch_count,
        )


class SimpleH3ImageSelect:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "candidate_frames": ("IMAGE",),
            "selection": (["stable_quality", "sharpest", "first", "middle", "last"], {"default": "stable_quality"}),
            "skip_first_frames": ("INT", {"default": 5, "min": 0, "max": 38, "step": 1}),
        }, "optional": {
            "batch_count": ("INT", {"default": 1, "min": 1, "max": 4, "forceInput": True}),
        }}

    RETURN_TYPES = ("IMAGE", "IMAGE", "INT", "STRING")
    RETURN_NAMES = ("selected_image", "all_candidates", "selected_index", "report")
    FUNCTION = "select"
    CATEGORY = CATEGORY

    def select(self, candidate_frames, selection, skip_first_frames, batch_count=1):
        frames = candidate_frames
        if frames.ndim != 4 or frames.shape[0] < 1:
            raise ValueError("No H3 still candidates were supplied.")
        count = int(frames.shape[0])
        batch_count = max(1, min(int(batch_count), count))
        if batch_count > 1:
            per_batch = count // batch_count
            selected, reports = [], []
            for batch_index in range(batch_count):
                start = batch_index * per_batch
                end = count if batch_index == batch_count - 1 else start + per_batch
                chosen, _, chosen_index, report = self.select(
                    frames[start:end], selection, skip_first_frames, 1
                )
                selected.append(chosen)
                reports.append(f"batch {batch_index + 1}: {report}")
            return (
                torch.cat(selected, dim=0).contiguous(),
                frames,
                -1,
                f"selected {batch_count} independent images · " + " · ".join(reports),
            )
        start = min(count - 1, max(0, int(skip_first_frames)))
        fixed = {"first": start, "middle": start + (count - start) // 2, "last": count - 1}
        if selection in fixed:
            index = fixed[selection]
            return frames[index:index + 1].clone(), frames, index, f"selected {selection} frame {index}/{count - 1}"

        # Metrics run on small CPU/GPU-friendly previews, not full-resolution candidates.
        candidate_view = frames[start:]
        x = candidate_view[..., :3].movedim(-1, 1)
        h, w = x.shape[-2:]
        scale = min(1.0, 384.0 / max(h, w))
        if scale < 1.0:
            x = F.interpolate(x.float(), scale_factor=scale, mode="bilinear", align_corners=False, antialias=True)
        else:
            x = x.float()
        gray = 0.2126 * x[:, :1] + 0.7152 * x[:, 1:2] + 0.0722 * x[:, 2:3]
        kernel = torch.tensor([[0.,1.,0.],[1.,-4.,1.],[0.,1.,0.]], device=x.device).view(1,1,3,3)
        sharp = torch.log1p(F.conv2d(gray, kernel, padding=1).var(dim=(1,2,3)) * 1000)
        count = int(candidate_view.shape[0])  # candidates actually scored (skip can leave only one)
        if selection == "sharpest" or count == 1:
            scores = sharp
        else:
            sharp_n = (sharp - sharp.min()) / (sharp.max() - sharp.min() + 1e-8)
            delta = torch.zeros_like(sharp_n)
            if count > 1:
                delta[0] = (x[0] - x[1]).abs().mean()
                delta[-1] = (x[-1] - x[-2]).abs().mean()
                if count > 2:
                    delta[1:-1] = ((x[1:-1]-x[:-2]).abs().mean((1,2,3)) + (x[1:-1]-x[2:]).abs().mean((1,2,3))) / 2
            stability = 1 - (delta - delta.min()) / (delta.max() - delta.min() + 1e-8)
            scores = 0.82 * sharp_n + 0.18 * stability
        index = start + int(torch.argmax(scores).item())
        return frames[index:index + 1].clone(), frames, index, f"selected frame {index}/{frames.shape[0] - 1} by {selection}"


class SimpleH3DimensionsScale:
    """Calculate a target canvas without loading or resizing an image."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "width": ("INT", {"default": 1920, "min": 1, "max": 1048576, "forceInput": True}),
            "height": ("INT", {"default": 1080, "min": 1, "max": 1048576, "forceInput": True}),
            "megapixels": ("FLOAT", {"default": 2.0, "min": 0.01, "max": 256.0, "step": 0.1,
                                     "tooltip": "Target pixel area in decimal megapixels. Rounding to the multiple may change the final area slightly."}),
            "multiple": ("INT", {"default": 32, "min": 1, "max": 4096, "step": 1,
                                 "tooltip": "Both output dimensions are rounded to the nearest positive multiple."}),
        }}

    RETURN_TYPES = ("INT", "INT")
    RETURN_NAMES = ("width", "height")
    FUNCTION = "scale"
    CATEGORY = CATEGORY

    def scale(self, width, height, megapixels, multiple):
        width, height, multiple = int(width), int(height), int(multiple)
        megapixels = float(megapixels)
        if width <= 0 or height <= 0 or multiple <= 0:
            raise ValueError("Width, height and multiple must be positive.")
        if not math.isfinite(megapixels) or megapixels <= 0:
            raise ValueError("Megapixels must be finite and positive.")
        factor = math.sqrt(megapixels * 1_000_000 / (width * height))
        return tuple(
            max(1, math.floor(dimension * factor / multiple + 0.5)) * multiple
            for dimension in (width, height)
        )


NODE_CLASS_MAPPINGS = {
    "SimpleH3DimensionsScale": SimpleH3DimensionsScale,
    "SimpleH3ImageBatchPrepare": SimpleH3ImageBatchPrepare,
    "SimpleH3ImageSampling": SimpleH3ImageSampling,
    "SimpleH3ImageDecode": SimpleH3ImageDecode,
    "SimpleH3ImageSelect": SimpleH3ImageSelect,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "SimpleH3DimensionsScale": "Simple H3 Dimensions Scale",
    "SimpleH3ImageBatchPrepare": "Simple H3 Image Batch Prepare (1–4)",
    "SimpleH3ImageSampling": "Simple H3 Image Sampling",
    "SimpleH3ImageDecode": "Simple H3 Image Decode",
    "SimpleH3ImageSelect": "Simple H3 Best Image",
}
