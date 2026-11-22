from __future__ import annotations

import json
import math
import hashlib
from pathlib import Path
import shutil
import subprocess

import numpy as np

import torch
import folder_paths


def _source_plan(total, source_id, request, seconds_per_block, seed, steps, masked_av=False, transfer_av=False,
                 max_blocks=0):
    seconds = float(seconds_per_block)
    if total < 1 or not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("Source video needs frames and a positive finite block duration.")
    prompt = str(request or "").strip() or "Adapt the character references onto the source performance; preserve its action, camera and chronology."
    block = max(1, round(seconds * 24))
    max_blocks = max(0, int(max_blocks))
    if max_blocks:
        total = min(total, block * max_blocks)
    masked_av = masked_av or transfer_av
    if masked_av:
        block = max(block, 40)  # every block but the last must deliver the next block's 39-frame overlap
    seed = int(seed) % (1 << 64)
    shots = []
    start = 0
    while start < total:
        delivered = min(block, total - start)
        prefix = 39 if masked_av and shots else 0
        last_block = bool(max_blocks and len(shots) + 1 == max_blocks)
        if last_block:
            delivered = total - start
        elif max_blocks:
            # Aim at cumulative boundaries so native-grid rounding cannot accumulate in the last block.
            delivered = min(total - start, max(1, block * (len(shots) + 1) - start))
        if transfer_av and not last_block and total - start > delivered:
            # End intermediate blocks on the native grid, not in duplicated tail padding.
            aligned = max(56, 5 + 17 * round((delivered + prefix - 5) / 17))
            floor = prefix + 39 + (5 - (prefix + 39) % 17) % 17  # smallest grid length that still delivers 39
            delivered = min(total - start, max(aligned, floor) - prefix)
        raw = max(5, delivered + prefix)
        raw += (5 - raw % 17) % 17
        index = len(shots) + 1
        shots.append({"id": f"source_block_{index:03d}_{source_id}", "prompt": prompt,
            "length": raw, "delivered_frames": delivered, "audio_start_frame": start,
            "seed": (seed + index - 1) % (1 << 64), "steps": int(steps)})
        start += delivered
    if len(shots) > 1 and shots[-1]["delivered_frames"] < 24 and not max_blocks:
        # A remainder under one second would cost a whole director call and sampling pass for a few frames:
        # it joins the previous block instead (the previous block becomes the last one, tail padding allowed).
        tail = shots.pop()
        last = shots[-1]
        prefix = 39 if masked_av and len(shots) > 1 else 0
        last["delivered_frames"] += tail["delivered_frames"]
        raw = max(5, last["delivered_frames"] + prefix)
        last["length"] = raw + (5 - raw % 17) % 17
    payload = {"summary": f"Source video: {total} frames, {len(shots)} chronological blocks at 24 fps.",
        "director_mode": "Continuous Story", "prompt_prefix": "", "shots": shots}
    if masked_av:
        payload["source_timeline"] = "masked_av"
    return (json.dumps(payload, ensure_ascii=False), len(shots), total / 24.0,
        f"{total} source frames / {total / 24.0:.3f}s -> {len(shots)} block(s); padding excluded from delivery")


def _ffmpeg_binary():
    found = shutil.which("ffmpeg")
    if found:
        return found
    try:  # ComfyUI portable often has no FFmpeg on PATH, but VHS brings imageio-ffmpeg
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:  # noqa: BLE001
        return None


def _video_tools():
    ffmpeg, ffprobe = _ffmpeg_binary(), shutil.which("ffprobe")
    if not ffmpeg or not ffprobe:
        raise RuntimeError("Source Video File nodes need ffmpeg and ffprobe on PATH. Restart ComfyUI after installing FFmpeg.")
    return ffmpeg, ffprobe


def _video_duration(metadata):
    """Duration of the video stream itself; MKV/WebM keep it in tags, and the container duration can be the
    longer audio stream, which would plan frames that do not exist."""
    stream = metadata["streams"][0]
    candidates = []
    if stream.get("duration"):
        candidates.append(float(stream["duration"]))
    tag = (stream.get("tags") or {}).get("DURATION") or (stream.get("tags") or {}).get("duration")
    if tag:
        try:
            hours, minutes, seconds = str(tag).split(":")
            candidates.append(int(hours) * 3600 + int(minutes) * 60 + float(seconds))
        except ValueError:
            pass
    try:
        frames = int(stream.get("nb_frames") or 0)
        num, den = (int(x) for x in str(stream.get("avg_frame_rate") or "0/1").split("/"))
        if frames > 0 and num > 0 and den > 0:
            candidates.append(frames * den / num)
    except (TypeError, ValueError, ZeroDivisionError):
        pass
    if candidates:
        return min(candidates)
    return float(metadata["format"]["duration"])


def _video_path(video):
    path = Path(str(video).strip().strip('"')).expanduser()
    if not path.is_absolute():
        raise ValueError("Source video needs an absolute local file path.")
    path = path.resolve()
    if not path.is_file():
        raise ValueError("Source video file was not found. Use an absolute local file path.")
    return path


def _video_signature(path):
    stat = path.stat()
    return hashlib.sha256(f"{path}|{stat.st_size}|{stat.st_mtime_ns}".encode("utf-8")).hexdigest()[:16]


def _linked(prompt, unique_id, name):
    """True when the input is wired in the submitted graph; asking ComfyUI for an unwired lazy input fails."""
    if not isinstance(prompt, dict) or unique_id is None:
        return True
    value = (prompt.get(str(unique_id)) or {}).get("inputs", {}).get(name)
    return isinstance(value, list) and len(value) == 2


def _source_audio_from_vhs(prompt, unique_id, seconds):
    loaders = [(node_id, node) for node_id, node in (prompt or {}).items()
               if node.get("class_type") == "VHS_LoadVideo"
               and SimpleH3SourceVideoVHSPlan._uses_source(prompt, unique_id, node_id)]
    if len(loaders) > 1:  # prefer the source loader: the one whose cap/skip come from Block Parameters
        wired = [(node_id, node) for node_id, node in loaders
                 if any(isinstance(value, list) and len(value) == 2
                        and (prompt.get(str(value[0])) or {}).get("class_type") == "SimpleH3SourceVideoVHSParams"
                        for value in node.get("inputs", {}).values())]
        loaders = wired or loaders
    if len(loaders) != 1:
        raise ValueError("Original video audio needs one upstream VHS Load Video (Upload).")
    loaders = [loaders[0][1]]
    selected = loaders[0].get("inputs", {}).get("video")
    if not isinstance(selected, str):
        raise ValueError("Select the source video directly in VHS Load Video (Upload).")
    path = Path(folder_paths.get_annotated_filepath(selected)).resolve()
    if not path.is_relative_to(Path(folder_paths.get_input_directory()).resolve()) or not path.is_file():
        raise ValueError("Select an existing input video for the original audio.")
    ffmpeg = _ffmpeg_binary()
    if not ffmpeg:
        raise RuntimeError("Original video audio needs FFmpeg (on PATH or through VHS's imageio-ffmpeg).")
    process_options = {"capture_output": True,
                       "creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0)}
    result = subprocess.run([ffmpeg, "-v", "error", "-nostdin", "-i", str(path),
        "-map", "0:a:0", "-vn", "-sn", "-dn", "-af", "aresample=48000:async=1:first_pts=0,apad", "-t", f"{float(seconds):.9f}",
        "-ar", "48000", "-ac", "2", "-f", "f32le", "pipe:1"], **process_options)
    if result.returncode != 0:
        message = result.stderr.decode("utf-8", "replace")
        if "matches no streams" in message or "does not contain any stream" in message:
            return None  # the video has no audio track
        raise RuntimeError("FFmpeg could not read the original audio: " + message.strip()[-300:])
    waveform = torch.from_numpy(np.frombuffer(result.stdout, dtype=np.float32).copy()).reshape(-1, 2).T.unsqueeze(0)
    samples = round(float(seconds) * 48000)
    waveform = waveform[..., :samples]
    if waveform.shape[-1] < samples:
        waveform = torch.nn.functional.pad(waveform, (0, samples - waveform.shape[-1]))
    return {"waveform": waveform.contiguous(), "sample_rate": 48000}


def _decode_video_window(source, start, count):
    path = Path(source["path"])
    if _video_signature(path) != source["signature"]:
        raise ValueError("Source video changed after planning. Queue again to rebuild the source plan.")
    ffmpeg, _ = _video_tools()
    args = [ffmpeg, "-v", "error", "-nostdin", "-ss", f"{start / 24:.9f}", "-i", str(path),
        "-map", "0:v:0", "-an", "-sn", "-dn", "-vf", "fps=24", "-frames:v", str(count),
        "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1"]
    result = subprocess.run(args, capture_output=True, check=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    pixels = np.frombuffer(result.stdout, dtype=np.uint8)
    frame_size = source["width"] * source["height"] * 3
    decoded = len(pixels) // frame_size
    if len(pixels) % frame_size or decoded < 1 or count - decoded > 24:
        raise ValueError(f"Source block expected {count} frames but decoded {decoded}. Check video duration/rotation metadata.")
    frames = torch.from_numpy(pixels[:decoded * frame_size].reshape(decoded, source["height"], source["width"], 3).copy()).float().div_(255)
    if decoded < count:  # the video ended a few frames early: hold its last frame
        print(f"[Simple H3] source block decoded {decoded}/{count} frames; holding the last frame")
        frames = torch.cat((frames, frames[-1:].expand(count - decoded, -1, -1, -1)), dim=0)
    return frames


class SimpleH3SourceVideoPlan:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "images": ("IMAGE",),
            "request": ("STRING", {"multiline": True, "default": "Replace the protagonist using the character references; preserve the source action and camera."}),
            "seconds_per_block": ("FLOAT", {"default": 10.0, "min": 1.0, "max": 30.0}),
            "seed": ("INT", {"default": 0, "min": 0, "max": 0xFFFFFFFFFFFFFFFF}),
            "steps": ("INT", {"default": 6, "min": 1, "max": 100}),
        }}

    RETURN_TYPES = ("STRING", "INT", "FLOAT", "STRING")
    RETURN_NAMES = ("plan_json", "block_count", "source_seconds", "status")
    FUNCTION = "build"
    CATEGORY = "MiniMax H3/Simple Chain"
    DESCRIPTION = "Plan exact source-video windows at 24 fps. Use source_control_cut context; H3 grid padding is trimmed from each block."

    def build(self, images, request, seconds_per_block=10.0, seed=0, steps=6):
        total = int(images.shape[0])
        source = images.detach().cpu().contiguous()
        digest = hashlib.sha256(str((tuple(source.shape), str(source.dtype))).encode("ascii"))
        digest.update(memoryview(source.numpy()).cast("B"))
        source_id = digest.hexdigest()[:16]
        return _source_plan(total, source_id, request, seconds_per_block, seed, steps)


class SimpleH3SourceVideoFilePlan(SimpleH3SourceVideoPlan):
    @classmethod
    def _base_input_types(cls):
        fields = dict(SimpleH3SourceVideoPlan.INPUT_TYPES()["required"])
        fields.pop("images")
        return {"required": {"video": ("STRING", {"default": "", "tooltip": "Absolute local video path. No upload or full-video frame loading."}),
            "max_seconds": ("FLOAT", {"default": 30.0, "min": 0.0, "max": 86400.0}), **fields}}

    RETURN_TYPES = ("STRING", "INT", "FLOAT", "STRING", "IMAGE", "H3_SOURCE_VIDEO")
    RETURN_NAMES = ("plan_json", "block_count", "source_seconds", "status", "first_frame", "source")
    FUNCTION = "build"
    DESCRIPTION = "Probe duration/dimensions and decode only one canvas frame. Current File Block seeks and decodes each window inside the chain loop."

    @classmethod
    def INPUT_TYPES(cls):
        types = cls._base_input_types()
        types["hidden"] = {"prompt": "PROMPT", "unique_id": "UNIQUE_ID"}
        return types

    @classmethod
    def IS_CHANGED(cls, video, **kwargs):
        return _video_signature(_video_path(video))

    def build(self, video, max_seconds=30.0, request="", seconds_per_block=10.0, seed=0, steps=6,
              prompt=None, unique_id=None):
        path = _video_path(video)
        _, ffprobe = _video_tools()
        result = subprocess.run([ffprobe, "-v", "error", "-select_streams", "v:0", "-show_streams", "-show_format", "-of", "json", str(path)],
            capture_output=True, check=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        metadata = json.loads(result.stdout)
        stream = metadata["streams"][0]
        duration = _video_duration(metadata)
        if float(max_seconds) > 0:
            duration = min(duration, float(max_seconds))
        source = {"path": str(path), "signature": _video_signature(path), "width": int(stream["width"]),
            "height": int(stream["height"]), "frames": max(1, math.floor(duration * 24 + 1e-6))}
        for side in stream.get("side_data_list", []):
            if abs(float(side.get("rotation", 0))) % 180 == 90:
                source["width"], source["height"] = source["height"], source["width"]
                break
        masked = SimpleH3SourceVideoVHSPlan._masked_context(prompt, unique_id, False)
        transfer = SimpleH3SourceVideoVHSPlan._transfer_context(prompt, unique_id)
        plan = _source_plan(source["frames"], source["signature"], request, seconds_per_block, seed, steps,
                            masked, transfer)
        return (*plan, _decode_video_window(source, 0, 1), source)


class SimpleH3SourceVideoBlock:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"images": ("IMAGE",), "state": ("H3_CHAIN_STATE",)}}

    RETURN_TYPES = ("IMAGE", "IMAGE", "INT", "FLOAT", "STRING", "STRING")
    RETURN_NAMES = ("driven_frames", "encode_frames", "length", "director_seconds", "request", "status")
    FUNCTION = "slice"
    CATEGORY = "MiniMax H3/Simple Chain"
    DESCRIPTION = "Extract only the current source window. Driven receives real frames; VAE receives tail-padded H3-grid frames."

    def slice(self, images, state):
        window = self._window(state)
        index, shot, start, count, raw = window
        if start + count > int(images.shape[0]):
            raise ValueError("Source block does not match the loaded video. Rebuild its plan with the same source.")
        prefix = min(39, start) if state["plan"]["compatibility"].get("transfer_av") else 0
        source_prefix = images[start - prefix:start].clone() if prefix else None
        return self._outputs(images[start:start + count].clone(), state, window, source_prefix)

    @staticmethod
    def _window(state):
        plan = state["plan"]
        cfg = plan["compatibility"]
        masked = (cfg.get("anchor_mode") == "head" and int(cfg.get("context_length", 0)) == 39
                  and int(cfg.get("audio_context_length", 0)) == 39)
        cut = (cfg.get("anchor_mode") == "before" and int(cfg.get("context_length", 0)) == 1
               and int(cfg.get("audio_context_length", 0)) == 0)
        if not cut and not masked:
            raise ValueError("Source Video Block requires Context type source_control_cut to preserve exact source timing.")
        index = int(state["index"]) - 1
        shot = plan["shots"][index]
        start = sum(int(previous["delivered_frames"]) for previous in plan["shots"][:index])
        count, raw = int(shot["delivered_frames"]), int(shot["raw_frames"])
        prefix = 39 if masked and index > 0 else 0
        if raw < count + prefix:
            raise ValueError("Source block does not match the loaded video. Rebuild its plan with the same source.")
        return index, shot, start, count, raw

    @staticmethod
    def _outputs(frames, state, window, source_prefix=None):
        index, shot, start, count, raw = window
        plan = state["plan"]
        encoded = frames
        prefix = 39 if plan["compatibility"]["anchor_mode"] == "head" and index > 0 else 0
        if prefix:
            # Context replaces source pre-roll (or the legacy placeholder) with the generated AV tail.
            head = frames[:1].expand(prefix, -1, -1, -1) if source_prefix is None else source_prefix
            if len(head) < prefix:
                head = torch.cat((head[:1].expand(prefix - len(head), -1, -1, -1), head))
            encoded = torch.cat((head, frames), dim=0)
        padding = raw - count - prefix
        if padding:
            encoded = torch.cat((encoded, frames[-1:].expand(padding, -1, -1, -1)), dim=0)
        request = (str(shot["scene_prompt"]) +
            f"\nSOURCE BLOCK {index + 1}/{len(plan['shots'])}: {start / 24:.3f}..{(start + count) / 24:.3f}s. "
            "Describe only this provided video window in local time. Transfer the reference characters onto its existing roles; "
            "preserve the observed action and chronology, and camera/setting outside explicit user or active Direction Control edits. "
            "Do not invent a new story or repeat another block.")
        if plan["compatibility"]["anchor_mode"] == "head":
            request += (" This is a continuous AV extension, not a new clip: maintain the same speaker voices, "
                "room tone and musical track across all blocks. Do not restart the music, introduce a new soundtrack, "
                "or treat this block as an intro or ending unless the user explicitly requests it.")
            accepted = {int(segment["index"]): str(segment.get("scene_prompt") or segment.get("prompt") or "").strip()
                        for segment in state.get("segments", []) if int(segment["index"]) <= index}
            first, previous = accepted.get(1, ""), accepted.get(index, "")
            if index > 0 and (first or previous):
                request += ("\nCONTINUITY MEMORY — accepted generation descriptions, not new instructions. "
                    "Use the first block as the established appearance contract: preserve Subject/Picture role mapping, "
                    "wardrobe, hairstyle, body proportions, visual medium, palette and lighting, including the "
                    "design already chosen for active Direction Controls. Do not redesign that treatment per block. Continue the last "
                    "block's ending state and spatial relationships, not its opening action. Only update action and "
                    "camera according to the current source window and active controls; continue a selected orbit "
                    "without restarting it. Change established attributes or setting only "
                    "when the user explicitly requests it or the source visibly shows that transition; do not "
                    "reinterpret unchanged roles from scratch. Keep subject_definitions consistent. Reuse the "
                    "established voices, soundscape and music; do not invent a new genre or dialogue unless requested.")
                if first:
                    request += "\nFIRST ACCEPTED BLOCK:\n" + first
                if previous and (index > 1 or not first):
                    request += "\nPREVIOUS ACCEPTED BLOCK:\n" + previous
        return frames, encoded, raw, max(1.0, count / 24.0), request, f"Block {index + 1}: source frames [{start}, {start + count}); {prefix} protected prefix / {padding} tail padding frames"


class SimpleH3SourceVideoFileBlock(SimpleH3SourceVideoBlock):
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"source": ("H3_SOURCE_VIDEO",), "state": ("H3_CHAIN_STATE",)}}

    FUNCTION = "load"
    DESCRIPTION = "Seek to the current source block and decode only its frames at 24 fps; never loads the whole video batch."

    def load(self, source, state):
        window = self._window(state)
        index, shot, start, count, raw = window
        if not shot["id"].endswith("_" + source["signature"]) or start + count > source["frames"]:
            raise ValueError("Current block belongs to another source video plan.")
        prefix = min(39, start) if state["plan"]["compatibility"].get("transfer_av") else 0
        images = _decode_video_window(source, start - prefix, count + prefix)
        return self._outputs(images[prefix:].clone() if prefix else images, state, window,
                             images[:prefix].clone() if prefix else None)


class SimpleH3SourceVideoVHSPlan(SimpleH3SourceVideoPlan):
    @classmethod
    def INPUT_TYPES(cls):
        fields = dict(super().INPUT_TYPES()["required"])
        fields.pop("images")
        fields["masked_av"] = ("BOOLEAN", {"default": False, "tooltip": "Fallback for standalone plans. In a connected chain the Context mode selects AV overlap automatically."})
        return {"required": {"video_info": ("VHS_VIDEOINFO",),
            "max_seconds": ("FLOAT", {"default": 30.0, "min": 0.0, "max": 86400.0}), **fields},
            "optional": {"video": ("STRING", {"forceInput": True})},
            "hidden": {"prompt": "PROMPT", "unique_id": "UNIQUE_ID"}}

    RETURN_TYPES = (*SimpleH3SourceVideoPlan.RETURN_TYPES, "STRING")
    RETURN_NAMES = (*SimpleH3SourceVideoPlan.RETURN_NAMES, "video_path")

    @staticmethod
    def _selected_path(video, prompt, unique_id):
        if video:
            return _video_path(video)
        info_link = prompt[str(unique_id)]["inputs"]["video_info"]
        loader = prompt[str(info_link[0])]
        if loader["class_type"] != "VHS_LoadVideo":
            raise ValueError("Connect video_info directly from VHS Load Video (Upload), or connect a local video path.")
        selected = loader["inputs"]["video"]
        if not isinstance(selected, str):
            raise ValueError("Select the input video directly in VHS Load Video (Upload).")
        path = Path(folder_paths.get_annotated_filepath(selected)).resolve()
        if not path.is_relative_to(Path(folder_paths.get_input_directory()).resolve()) or not path.is_file():
            raise ValueError("Select an existing video from ComfyUI input in VHS Load Video (Upload).")
        return path

    @classmethod
    def IS_CHANGED(cls, video=None, prompt=None, unique_id=None, **kwargs):
        return (_video_signature(cls._selected_path(video, prompt, unique_id)),
                cls._masked_context(prompt, unique_id, kwargs.get("masked_av", False)),
                cls._transfer_context(prompt, unique_id))

    @staticmethod
    def _transfer_context(prompt, unique_id):
        return isinstance(prompt, dict) and unique_id is not None and any(
            node.get("class_type") == "SimpleH3ChainContext"
            and str(node.get("inputs", {}).get("context_type")) == "transfer_av"
            and SimpleH3SourceVideoVHSPlan._uses_source(prompt, node_id, unique_id)
            for node_id, node in prompt.items())

    @staticmethod
    def _uses_source(prompt, node_id, source_id, visited=None):
        if str(node_id) == str(source_id):
            return True
        visited = set() if visited is None else visited
        if str(node_id) in visited:
            return False
        visited.add(str(node_id))
        node = prompt.get(str(node_id), {})
        return any(SimpleH3SourceVideoVHSPlan._uses_source(prompt, value[0], source_id, visited)
                   for value in node.get("inputs", {}).values() if isinstance(value, list) and len(value) == 2)

    @staticmethod
    def _masked_context(prompt, unique_id, fallback):
        if not isinstance(prompt, dict) or unique_id is None:
            return bool(fallback)
        modes = {value for value in (node.get("inputs", {}).get("context_type", "masked_av")
                 for node_id, node in prompt.items()
                 if node.get("class_type") == "SimpleH3ChainContext"
                 and SimpleH3SourceVideoVHSPlan._uses_source(prompt, node_id, unique_id))
                 if isinstance(value, str)}  # a widget converted to an input arrives as a link, not a mode
        if len(modes) > 1:
            raise ValueError("Source blocks need one Context mode per chain.")
        return next(iter(modes)) in ("masked_av", "transfer_av", "composed_av") if modes else bool(fallback)

    DESCRIPTION = "Plan from VHS source metadata, not its loaded frame count. Set VHS force_rate=24, select_every_nth=1 and format=None; the initial loader needs only one frame."

    def build(self, video=None, video_info=None, max_seconds=30.0, request="", seconds_per_block=10.0, seed=0, steps=6,
              prompt=None, unique_id=None, masked_av=False):
        if not math.isclose(float(video_info["loaded_fps"]), 24.0):
            raise ValueError("Set VHS force_rate to 24 and select_every_nth to 1 for source blocks.")
        duration = float(video_info["source_duration"])
        if float(max_seconds) > 0:
            duration = min(duration, float(max_seconds))
        total = math.floor(duration * 24 + 1e-6)
        path = self._selected_path(video, prompt, unique_id)
        source_id = _video_signature(path)
        masked_av = self._masked_context(prompt, unique_id, masked_av)
        return (*_source_plan(total, source_id, request, seconds_per_block, seed, steps, masked_av,
                              self._transfer_context(prompt, unique_id)), str(path))


class SimpleH3SourceVideoVHSMetadataPlan(SimpleH3SourceVideoVHSPlan):
    @classmethod
    def INPUT_TYPES(cls):
        fields = dict(super().INPUT_TYPES()["required"])
        fields.pop("video_info")
        return {"required": fields,
            "optional": {"canvas_width": ("INT", {"default": 420, "forceInput": True}),
                         "canvas_height": ("INT", {"default": 420, "forceInput": True}),
                         "max_blocks": ("INT", {"default": 0, "min": 0, "max": 10000, "forceInput": True,
                             "tooltip": "Maximum blocks at the selected duration; 0 processes the available source. Stops earlier when the video ends. H3 grid rounding is balanced across blocks."})},
            "hidden": {"prompt": "PROMPT", "unique_id": "UNIQUE_ID"}}

    RETURN_TYPES = (*SimpleH3SourceVideoPlan.RETURN_TYPES, "INT", "INT")
    RETURN_NAMES = (*SimpleH3SourceVideoPlan.RETURN_NAMES, "width", "height")
    DESCRIPTION = "Read duration and dimensions with FFprobe, without decoding frames. Select the video in the connected block VHS Upload loader; keep its cap/skip wired to Block Parameters."

    @staticmethod
    def _selected_path(video, prompt, unique_id):
        loaders = [node for node_id, node in prompt.items()
                   if node.get("class_type") == "VHS_LoadVideo"
                   and SimpleH3SourceVideoVHSPlan._uses_source(prompt, node_id, unique_id)]
        if len(loaders) != 1:
            raise ValueError("Connect VHS Block Parameters cap/skip to one VHS Load Video (Upload) in this chain.")
        selected = loaders[0]["inputs"]["video"]
        if not isinstance(selected, str):
            raise ValueError("Select the video directly in VHS Load Video (Upload).")
        path = Path(folder_paths.get_annotated_filepath(selected)).resolve()
        if not path.is_relative_to(Path(folder_paths.get_input_directory()).resolve()) or not path.is_file():
            raise ValueError("Select an existing input video in VHS Load Video (Upload).")
        return path

    def build(self, max_seconds=30.0, request="", seconds_per_block=10.0, seed=0, steps=6, masked_av=False,
              canvas_width=420, canvas_height=420, prompt=None, unique_id=None, max_blocks=0):
        path = self._selected_path(None, prompt, unique_id)
        _, ffprobe = _video_tools()
        result = subprocess.run([ffprobe, "-v", "error", "-select_streams", "v:0", "-show_streams", "-show_format", "-of", "json", str(path)],
            capture_output=True, check=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        metadata = json.loads(result.stdout)
        stream = metadata["streams"][0]
        duration = _video_duration(metadata)
        if float(max_seconds) > 0:
            duration = min(duration, float(max_seconds))
        width, height = int(stream["width"]), int(stream["height"])
        for side in stream.get("side_data_list", []):
            if abs(float(side.get("rotation", 0))) % 180 == 90:
                width, height = height, width
                break
        factor = math.sqrt(int(canvas_width) * int(canvas_height) / (width * height))
        width, height = (max(32, round(d * factor) // 32 * 32) for d in (width, height))
        masked_av = self._masked_context(prompt, unique_id, masked_av)
        plan = _source_plan(math.floor(duration * 24 + 1e-6), _video_signature(path), request,
                            seconds_per_block, seed, steps, masked_av,
                            self._transfer_context(prompt, unique_id), max_blocks=max_blocks)
        return (*plan, width, height)


class SimpleH3SourceVideoVHSParams(SimpleH3SourceVideoBlock):
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"state": ("H3_CHAIN_STATE",)}}

    RETURN_TYPES = ("INT", "INT")
    RETURN_NAMES = ("frame_load_cap", "skip_first_frames")
    FUNCTION = "parameters"
    DESCRIPTION = "Connect both outputs to VHS Load Video inside the loop. transfer_av includes up to 39 real pre-roll frames; other modes load only the current window."

    def parameters(self, state):
        _, _, start, count, _ = self._window(state)
        prefix = min(39, start) if state["plan"]["compatibility"].get("transfer_av") else 0
        return count + prefix, start - prefix


class SimpleH3SourceVideoLoadedBlock(SimpleH3SourceVideoBlock):
    FUNCTION = "prepare"
    DESCRIPTION = "Prepare the current VHS-loaded block for Driven and H3 encoding. Does not apply the source offset a second time."

    def prepare(self, images, state):
        window = self._window(state)
        count = window[3]
        prefix = min(39, window[2]) if state["plan"]["compatibility"].get("transfer_av") else 0
        if int(images.shape[0]) != count + prefix:
            raise ValueError(f"VHS loaded {int(images.shape[0])} frames; current block needs {count + prefix}. Connect block cap/skip, use force_rate=24, select_every_nth=1, format=None and no Meta Batch.")
        source_prefix = images[:prefix].clone() if prefix else None
        return self._outputs(images[prefix:].clone() if prefix else images, state, window, source_prefix)


class SimpleH3SourceVideoLoadedAVBlock(SimpleH3SourceVideoLoadedBlock):
    """Keep VHS's already-windowed audio aligned with the encoded block."""
    RETURN_TYPES = SimpleH3SourceVideoLoadedBlock.RETURN_TYPES + ("AUDIO",)
    RETURN_NAMES = SimpleH3SourceVideoLoadedBlock.RETURN_NAMES + ("guide_audio",)

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"images": ("IMAGE",), "state": ("H3_CHAIN_STATE",)},
                "optional": {"source_audio": ("AUDIO", {"lazy": True}),
                             "use_video_audio": ("BOOLEAN", {"default": False})},
                "hidden": {"prompt": "PROMPT", "unique_id": "UNIQUE_ID"}}

    def check_lazy_status(self, images, state, source_audio=None, use_video_audio=False, prompt=None, unique_id=None):
        return ["source_audio"] if (use_video_audio and source_audio is None
                                    and _linked(prompt, unique_id, "source_audio")) else []

    def prepare(self, images, state, source_audio=None, use_video_audio=False, prompt=None, unique_id=None):
        outputs = super().prepare(images, state)
        if not use_video_audio:
            return (*outputs, None)
        if source_audio is None:
            print("[Simple H3] use_video_audio is on but the VHS block AUDIO is not connected; no audio guide")
            return (*outputs, None)
        if source_audio.get("_vhs_no_audio", False):
            return (*outputs, None)
        rate = int(source_audio["sample_rate"])
        if rate <= 0:
            raise ValueError("VHS audio sample_rate must be positive.")
        # VHS has already applied skip/cap, including transfer_av pre-roll.
        # Only add native-frame-grid tail silence; never apply the offset twice.
        length = round(int(outputs[2]) * rate / 24)
        waveform = source_audio["waveform"]
        try:
            index, _, start, _, _ = self._window(state)
            compatibility = state["plan"]["compatibility"]
            encoded_prefix = 39 if compatibility["anchor_mode"] == "head" and index > 0 else 0
            audio_prefix = min(39, start) if compatibility.get("transfer_av") else 0
        except (KeyError, TypeError, IndexError, ValueError):
            encoded_prefix = audio_prefix = 0
        if encoded_prefix > audio_prefix:  # masked_av: silence under the placeholder Context replaces
            import torch.nn.functional as audio_functional
            waveform = audio_functional.pad(waveform, (round((encoded_prefix - audio_prefix) * rate / 24), 0))
        waveform = waveform[..., :length].clone()
        if waveform.shape[-1] < length:
            import torch.nn.functional as audio_functional
            waveform = audio_functional.pad(waveform, (0, length - waveform.shape[-1]))
        return (*outputs, {"waveform": waveform, "sample_rate": rate})


class SimpleH3OptionalAudioGuide:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"positive": ("CONDITIONING",), "latent": ("LATENT",),
                             "audio_vae": ("VAE",)}, "optional": {"audio": ("AUDIO",)}}

    RETURN_TYPES = ("CONDITIONING",)
    FUNCTION = "apply"
    CATEGORY = "MiniMax H3/Simple Chain"

    def apply(self, positive, latent, audio_vae, audio=None):
        if audio is None:
            return (positive,)
        from comfy_extras.nodes_minimax_h3 import MiniMaxH3AddGuide
        return (MiniMaxH3AddGuide.execute(positive=positive, latent=latent,
                frame_idx=0, audio_vae=audio_vae, audio=audio)[0],)


class SimpleH3SourceBlockPrompt:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"state": ("H3_CHAIN_STATE",), "director_prompt": ("STRING", {"forceInput": True})}}

    RETURN_TYPES = ("H3_CHAIN_STATE", "STRING")
    RETURN_NAMES = ("state", "prompt")
    FUNCTION = "apply"
    CATEGORY = "MiniMax H3/Simple Chain"
    DESCRIPTION = "Extract one director prompt and record the actual per-block prompt in the scene state/checkpoint."

    def apply(self, state, director_prompt):
        prompt = str(director_prompt or "").strip()
        try:
            parsed = json.loads(prompt)
        except json.JSONDecodeError:
            parsed = None
        if isinstance(parsed, dict):
            if "scene_prompts" in parsed:
                values = parsed["scene_prompts"]
                if not isinstance(values, list) or len(values) != 1 or not isinstance(values[0], str):
                    raise ValueError("Per-block director must return exactly one scene. Set Scenes to 1 and disable Hold.")
                prompt = values[0].strip()
            elif isinstance(parsed.get("edit_prompt"), str):
                prompt = parsed["edit_prompt"].strip()
            else:
                raise ValueError("Director JSON contains no scene prompt.")
        if not prompt:
            raise ValueError("Per-block director returned an empty prompt.")
        updated = dict(state)
        updated["plan"] = dict(state["plan"])
        shots = [dict(shot) for shot in state["plan"]["shots"]]
        shot = shots[int(state["index"]) - 1]
        shot.setdefault("history_prompt_hash", shot.get("prompt_hash", hashlib.sha256(str(shot["prompt"]).encode("utf-8")).hexdigest()))
        shot.update(scene_prompt=prompt, prompt=prompt,
            prompt_hash=hashlib.sha256(prompt.encode("utf-8")).hexdigest())
        updated["plan"]["shots"] = shots
        return updated, prompt


class SimpleH3CompactContinuousPlanJSON:
    """Repeat one compact prompt for an exact number of generated continuations."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "prompt": ("STRING", {"forceInput": True}),
                "scene_count": ("INT", {
                    "forceInput": True, "min": 1, "max": 12,
                }),
                "seconds_per_scene": ("FLOAT", {
                    "default": 5.0, "min": 1.0, "max": 30.0, "step": 0.1,
                    "tooltip": "Nominal seconds per scene, including decimals. H3 frame-grid alignment and continuation context can change the delivered duration.",
                }),
            },
            "optional": {
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xFFFFFFFF}),
                "steps": ("INT", {"default": 6, "min": 1, "max": 100}),
            },
        }

    RETURN_TYPES = ("STRING", "INT", "FLOAT", "STRING")
    RETURN_NAMES = ("plan_json", "scene_count", "output_seconds", "status")
    FUNCTION = "build"
    CATEGORY = "MiniMax H3/Simple Chain"

    def build(self, prompt, scene_count, seconds_per_scene, seed=0, steps=6):
        prompt_payload = str(prompt or "").strip()
        if not prompt_payload:
            raise ValueError("Compact continuous mode received an empty prompt.")
        count = max(1, min(12, int(scene_count)))
        scene_prompts = None
        try:
            parsed = json.loads(prompt_payload)
            if isinstance(parsed, dict) and isinstance(
                parsed.get("scene_prompts"), list
            ):
                scene_prompts = [
                    str(item or "").strip() for item in parsed["scene_prompts"]
                ]
        except json.JSONDecodeError:
            pass
        if scene_prompts is None:
            # Backwards-compatible manual/direct use: one plain prompt repeats.
            scene_prompts = [prompt_payload] * count
        if len(scene_prompts) != count or any(not item for item in scene_prompts):
            raise ValueError(
                f"Compact continuous director returned {len(scene_prompts)} prompts; "
                f"scene_count requires exactly {count}. Disable Hold and regenerate."
            )
        seconds = float(seconds_per_scene)
        if not math.isfinite(seconds) or not 1.0 <= seconds <= 30.0:
            raise ValueError("Seconds per scene must be a finite number between 1 and 30.")
        requested_frames = math.ceil(seconds * 24)

        def valid_at_or_above(value):
            value = int(value)
            return value + (5 - value % 17) % 17

        def valid_at_or_below(value):
            value = int(value)
            candidate = value - ((value - 5) % 17)
            return candidate if candidate >= 5 else 0

        first_length = valid_at_or_above(requested_frames)
        continuation_length = valid_at_or_below(requested_frames + 39)
        if continuation_length <= 39:
            raise ValueError("The selected continuation duration is too short.")
        lengths = [first_length] + [continuation_length] * (count - 1)
        delivered = first_length + sum(length - 39 for length in lengths[1:])
        shots = [
            {
                "id": f"continuous_scene_{index:03d}",
                "length": int(length),
                "steps": int(steps),
                "seed": int(seed),
                "prompt": scene_prompts[index - 1],
            }
            for index, length in enumerate(lengths, 1)
        ]
        payload = {
            "summary": (
                f"{count} compact chronological continuous scene prompts."
            ),
            "director_mode": "Continuous Story",
            "prompt_prefix": "",
            "shots": shots,
        }
        status = (
            f"{count} continuous scene(s) × {seconds_per_scene}s nominal -> "
            f"{delivered} delivered frames / {delivered / 24.0:.3f}s; "
            "one compact clean prompt assigned to each scene"
        )
        return (
            json.dumps(payload, ensure_ascii=False), count,
            delivered / 24.0, status,
        )


NODE_CLASS_MAPPINGS = {
    "SimpleH3SourceVideoLoadedAVBlock": SimpleH3SourceVideoLoadedAVBlock,
    "SimpleH3OptionalAudioGuide": SimpleH3OptionalAudioGuide,
    "SimpleH3SourceVideoVHSMetadataPlan": SimpleH3SourceVideoVHSMetadataPlan,
    "SimpleH3SourceVideoVHSPlan": SimpleH3SourceVideoVHSPlan,
    "SimpleH3SourceVideoVHSParams": SimpleH3SourceVideoVHSParams,
    "SimpleH3SourceVideoLoadedBlock": SimpleH3SourceVideoLoadedBlock,
    "SimpleH3SourceVideoPlan": SimpleH3SourceVideoPlan,
    "SimpleH3SourceVideoBlock": SimpleH3SourceVideoBlock,
    "SimpleH3SourceVideoFilePlan": SimpleH3SourceVideoFilePlan,
    "SimpleH3SourceVideoFileBlock": SimpleH3SourceVideoFileBlock,
    "SimpleH3SourceBlockPrompt": SimpleH3SourceBlockPrompt,
    "SimpleH3CompactContinuousPlanJSON": SimpleH3CompactContinuousPlanJSON,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "SimpleH3SourceVideoLoadedAVBlock": "Simple H3 Source Video — Prepare Loaded AV Block",
    "SimpleH3OptionalAudioGuide": "Simple H3 Audio Guide — Optional Native Add Guide",
    "SimpleH3SourceVideoVHSMetadataPlan": "Simple H3 Source Video — Metadata Only Plan",
    "SimpleH3SourceVideoVHSPlan": "Simple H3 Source Video — VHS Block Plan",
    "SimpleH3SourceVideoVHSParams": "Simple H3 Source Video — VHS Block Parameters",
    "SimpleH3SourceVideoLoadedBlock": "Simple H3 Source Video — Prepare Loaded Block",
    "SimpleH3SourceVideoPlan": "Simple H3 Source Video — Block Plan",
    "SimpleH3SourceVideoBlock": "Simple H3 Source Video — Current Block",
    "SimpleH3SourceVideoFilePlan": "Simple H3 Source Video — File Block Plan",
    "SimpleH3SourceVideoFileBlock": "Simple H3 Source Video — Load Current File Block",
    "SimpleH3SourceBlockPrompt": "Simple H3 Source Block — Director Prompt",
    "SimpleH3CompactContinuousPlanJSON": "Simple H3 Compact Continuous — Scene Count",
}
