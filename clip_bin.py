"""Simple H3 Clip Bin: keep every clip you make, watch them, pick the good ones, join them into one final video.

Each run, the node takes the finished clip (the video_path of Simple H3 Assemble Final Video) and copies it into its
own folder, because the chain replaces its clip on the next run. Copying leaves the scene and final players working. The node shows every saved clip with a player.
Tick the clips you like, in the order they should play, and press Assemble: they are joined into one final MP4
(stream copy when the clips match, otherwise one clean re-encode), the final is saved, and then every clip in the
bin is deleted."""
import json
import os
import re
import shutil
import subprocess
import threading
from datetime import datetime

BIN_FILE = "bin.json"
CLIPS = "clips"
_locks = {}
_locks_guard = threading.Lock()


def _lock(path):
    with _locks_guard:
        return _locks.setdefault(os.path.abspath(path), threading.Lock())


def _output_root():
    import folder_paths
    return os.path.abspath(folder_paths.get_output_directory())


def safe_bin_name(value):
    """A folder inside ComfyUI's output: 'Sexy AI Studio/...' keeps its sub-folders, anything else is one name."""
    text = str(value or "").replace("\\", "/").strip().strip("/")
    parts = [re.sub(r"[^A-Za-z0-9 ._-]+", "_", part).strip(" ._-") for part in text.split("/")]
    parts = [part[:96] for part in parts if part]
    return "/".join(parts[:6]) or "Clip_Bin"


def expand_name(value, now=None):
    now = now or datetime.now()

    def replace(match):
        pattern = match.group(1)
        for source, target in (("yyyy", "%Y"), ("yy", "%y"), ("MM", "%m"), ("dd", "%d"), ("HH", "%H"),
                               ("mm", "%M"), ("ss", "%S")):
            pattern = pattern.replace(source, target)
        try:
            return now.strftime(pattern)
        except ValueError:
            return now.strftime("%Y-%m-%d")
    text = re.sub(r"%date:([^%]+)%", replace, str(value or "Final"), flags=re.I)
    text = re.sub(r"[^A-Za-z0-9._-]+", "_", text).strip("._-")
    return text[:120] or "Final"


def bin_dir(name, root=None):
    root = os.path.abspath(root or _output_root())
    path = os.path.abspath(os.path.join(root, safe_bin_name(name)))
    if os.path.commonpath([root, path]) != root or path == root:
        raise ValueError("The clip bin must be a folder inside ComfyUI's output folder.")
    return path


def _read(directory):
    try:
        with open(os.path.join(directory, BIN_FILE), encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, ValueError):
        data = {}
    data = data if isinstance(data, dict) else {}
    clips = [c for c in data.get("clips") or [] if isinstance(c, dict) and isinstance(c.get("file"), str)]
    clips = [c for c in clips if os.path.isfile(os.path.join(directory, CLIPS, os.path.basename(c["file"])))]
    finals = [f for f in data.get("finals") or [] if isinstance(f, dict)]
    return {"clips": clips, "finals": finals[-10:], "next": int(data.get("next") or 1)}


def _write(directory, data):
    os.makedirs(directory, exist_ok=True)
    temporary = os.path.join(directory, BIN_FILE + ".tmp")
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=1)
    os.replace(temporary, os.path.join(directory, BIN_FILE))


def probe(path):
    """Video and audio stream facts used to decide whether the clips can be joined without re-encoding."""
    try:
        import av
    except ImportError:
        return None
    try:
        with av.open(path) as container:
            video = container.streams.video[0] if container.streams.video else None
            audio = container.streams.audio[0] if container.streams.audio else None
            duration = float(container.duration or 0) / 1_000_000.0
            if not duration and video is not None and video.duration and video.time_base:
                duration = float(video.duration * video.time_base)
            info = {"duration": round(duration, 3)}
            if video is not None:
                ctx = video.codec_context
                info["video"] = [str(ctx.name), int(ctx.width), int(ctx.height),
                                 str(ctx.format.name if ctx.format is not None else ""),
                                 str(video.average_rate or video.guessed_rate or "")]
            if audio is not None:
                ctx = audio.codec_context
                info["audio"] = [str(ctx.name), int(ctx.sample_rate or 0), int(ctx.channels or 0)]
            return info
    except Exception:  # noqa: BLE001 - an unreadable clip is still listed; joining re-encodes
        return None


def add_clip(name, source, root=None):
    """Copy a finished clip into the bin. The source stays, so the nodes that show it keep playing; the chain
    replaces it on its next run."""
    source = os.path.abspath(str(source or ""))
    if not os.path.isfile(source):
        raise FileNotFoundError(f"Simple H3 Clip Bin: the clip does not exist: {source}")
    directory = bin_dir(name, root)
    clips_dir = os.path.join(directory, CLIPS)
    if os.path.commonpath([clips_dir, source]) == clips_dir:
        return None  # already in this bin
    with _lock(directory):
        data = _read(directory)
        os.makedirs(clips_dir, exist_ok=True)
        number = data["next"]
        target = os.path.join(clips_dir, "take_%04d%s" % (number, os.path.splitext(source)[1].lower() or ".mp4"))
        while os.path.exists(target):
            number += 1
            target = os.path.join(clips_dir, "take_%04d.mp4" % number)
        shutil.copy2(source, target)
        info = probe(target) or {}
        clip = {"file": os.path.basename(target), "added": datetime.now().isoformat(timespec="seconds"),
                "source": os.path.basename(source), "duration": info.get("duration", 0)}
        data["clips"].append(clip)
        data["next"] = number + 1
        _write(directory, data)
        return clip


def listing(name, root=None):
    directory = bin_dir(name, root)
    output = os.path.abspath(root or _output_root())
    data = _read(directory)
    sub = os.path.relpath(os.path.join(directory, CLIPS), output).replace("\\", "/")
    clips = []
    for clip in data["clips"]:
        path = os.path.join(directory, CLIPS, clip["file"])
        clips.append(dict(clip, subfolder=sub, type="output", stamp=int(os.path.getmtime(path))))
    finals = []
    for final in data["finals"]:
        path = os.path.join(output, str(final.get("path") or ""))
        if os.path.isfile(path):
            finals.append(dict(final, filename=os.path.basename(path),
                               subfolder=os.path.dirname(final["path"]).replace("\\", "/"), type="output"))
    return {"bin": safe_bin_name(name), "clips": clips, "finals": finals}


def delete_clip(name, file, root=None):
    directory = bin_dir(name, root)
    file = os.path.basename(str(file or ""))
    with _lock(directory):
        data = _read(directory)
        if not any(c["file"] == file for c in data["clips"]):
            raise FileNotFoundError("that clip is not in the bin")
        path = os.path.join(directory, CLIPS, file)
        if os.path.isfile(path):
            os.unlink(path)
        data["clips"] = [c for c in data["clips"] if c["file"] != file]
        _write(directory, data)


def find_ffmpeg():
    found = shutil.which("ffmpeg")
    if found:
        return found
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:  # noqa: BLE001
        return None


def _run(command):
    result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                            encoding="utf-8", errors="replace")
    if result.returncode:
        tail = "\n".join(result.stderr.splitlines()[-15:])
        raise RuntimeError(f"ffmpeg failed ({result.returncode}):\n{tail}")


def join(paths, target, ffmpeg):
    """Join the clips in order. Same codec, size, frame rate and audio: stream copy (no quality loss). Otherwise
    one re-encode to the first clip's size and frame rate, with silence where a clip has no sound."""
    infos = [probe(path) for path in paths]
    same = all(infos) and all(i.get("video") == infos[0].get("video") and i.get("audio") == infos[0].get("audio")
                              for i in infos)
    temporary = target + ".joining.mp4"
    listing_file = target + ".list.txt"
    try:
        if same:
            with open(listing_file, "w", encoding="utf-8") as handle:
                for path in paths:
                    handle.write("file '%s'\n" % path.replace("\\", "/").replace("'", "'\\''"))
            _run([ffmpeg, "-y", "-f", "concat", "-safe", "0", "-i", listing_file, "-map", "0", "-c", "copy",
                  "-movflags", "+faststart", temporary])
            method = "stream copy"
        else:
            first = next((i for i in infos if i and i.get("video")), None)
            width, height = (first["video"][1], first["video"][2]) if first else (1280, 720)
            rate = first["video"][4] if first and first["video"][4] else "24"
            with_sound = any(i and i.get("audio") for i in infos)
            command, filters, chain = [ffmpeg, "-y"], [], ""
            for path in paths:
                command += ["-i", path]
            extra = len(paths)
            for n, (path, info) in enumerate(zip(paths, infos)):
                filters.append(f"[{n}:v]scale={width}:{height}:force_original_aspect_ratio=decrease,"
                               f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2,setsar=1,fps={rate},format=yuv420p[v{n}]")
                if with_sound:
                    if info and info.get("audio"):
                        filters.append(f"[{n}:a]aresample=48000,aformat=channel_layouts=stereo[a{n}]")
                    else:
                        seconds = max(0.04, float((info or {}).get("duration") or 0.04))
                        command += ["-f", "lavfi", "-t", f"{seconds:.3f}", "-i",
                                    "anullsrc=channel_layout=stereo:sample_rate=48000"]
                        filters.append(f"[{extra}:a]anull[a{n}]")
                        extra += 1
                chain += f"[v{n}]" + (f"[a{n}]" if with_sound else "")
            filters.append(f"{chain}concat=n={len(paths)}:v=1:a={1 if with_sound else 0}[v]" + ("[a]" if with_sound else ""))
            command += ["-filter_complex", ";".join(filters), "-map", "[v]"] + (["-map", "[a]"] if with_sound else [])
            command += ["-c:v", "libx264", "-crf", "16", "-preset", "veryfast", "-pix_fmt", "yuv420p"]
            command += (["-c:a", "aac", "-b:a", "256k"] if with_sound else []) + ["-movflags", "+faststart", temporary]
            _run(command)
            method = "re-encoded (the clips differ in size, frame rate or sound)"
        os.replace(temporary, target)
        return method
    finally:
        for leftover in (temporary, listing_file):
            if os.path.exists(leftover):
                os.unlink(leftover)


def assemble(name, files, final_name, root=None, ffmpeg=None):
    """Join the chosen clips in the given order, save the final, then delete every clip in the bin."""
    directory = bin_dir(name, root)
    output = os.path.abspath(root or _output_root())
    files = [os.path.basename(str(f)) for f in files or []]
    if not files:
        raise ValueError("choose at least one clip")
    ffmpeg = ffmpeg or find_ffmpeg()
    if not ffmpeg:
        raise RuntimeError("ffmpeg was not found (install ffmpeg or the imageio-ffmpeg package)")
    with _lock(directory):
        data = _read(directory)
        known = {c["file"] for c in data["clips"]}
        missing = [f for f in files if f not in known]
        if missing:
            raise FileNotFoundError("not in the bin: " + ", ".join(missing))
        paths = [os.path.join(directory, CLIPS, f) for f in files]
        base = expand_name(final_name)
        target = os.path.join(directory, base + ".mp4")
        suffix = 2
        while os.path.exists(target):
            target = os.path.join(directory, f"{base}_{suffix}.mp4")
            suffix += 1
        method = join(paths, target, ffmpeg)
        final_info = probe(target) or {}
        deleted, kept = 0, []
        for clip in data["clips"]:  # the final exists: every clip of the bin goes
            try:
                os.unlink(os.path.join(directory, CLIPS, clip["file"]))
                deleted += 1
            except FileNotFoundError:
                deleted += 1
            except OSError:
                kept.append(clip)  # Windows may still be playing it in the browser: listed again, delete later
        relative = os.path.relpath(target, output).replace("\\", "/")
        data["clips"] = kept
        data["finals"].append({"path": relative, "made": datetime.now().isoformat(timespec="seconds"),
                               "clips": files, "duration": final_info.get("duration", 0), "method": method})
        _write(directory, data)
        return {"path": target, "relative": relative, "method": method, "joined": len(files), "deleted": deleted,
                "not_deleted": [c["file"] for c in kept], "duration": final_info.get("duration", 0)}


class SimpleH3ClipBin:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "bin_name": ("STRING", {"default": "Sexy AI Studio/Clip_Bin",
                                        "tooltip": "Folder inside ComfyUI's output where the clips are kept."}),
                "final_name": ("STRING", {"default": "Final_%date:yyyy-MM-dd_HH-mm-ss%",
                                          "tooltip": "Name of the joined final video. Date tokens are supported."}),
            },
            "optional": {
                "video_path": ("STRING", {"forceInput": True,
                                          "tooltip": "The finished clip of this run: connect video_path of Simple H3 "
                                                     "Assemble Final Video. A copy goes into the bin."}),
            },
        }

    RETURN_TYPES = ()
    FUNCTION = "collect"
    OUTPUT_NODE = True
    CATEGORY = "MiniMax H3/Simple Chain"
    DESCRIPTION = ("Keeps every clip you make, shows them, and joins the ones you tick (in the order you tick them) "
                   "into one final video. After the final is saved, all clips in the bin are deleted.")

    @classmethod
    def IS_CHANGED(cls, *args, **kwargs):
        return float("NaN")

    def collect(self, bin_name, final_name, video_path=None):
        note = ""
        if video_path:
            clip = add_clip(bin_name, video_path)
            note = f"added {clip['file']}" if clip else "already in the bin"
        state = listing(bin_name)
        state["note"] = note
        return {"ui": {"h3bin": [state]}}


def _register_routes():
    try:
        from aiohttp import web
        from server import PromptServer
        routes = PromptServer.instance.routes
    except Exception:  # noqa: BLE001 - outside ComfyUI (tests)
        return
    import asyncio

    async def body(request):
        try:
            data = await request.json()
            return data if isinstance(data, dict) else {}
        except Exception:  # noqa: BLE001
            return {}

    @routes.get("/simple_h3/clip_bin/list")
    async def _list(request):
        try:
            return web.json_response({"ok": True, **listing(request.query.get("bin", ""))})
        except Exception as error:  # noqa: BLE001
            return web.json_response({"ok": False, "error": str(error)})

    @routes.post("/simple_h3/clip_bin/delete")
    async def _delete(request):
        data = await body(request)
        try:
            delete_clip(data.get("bin", ""), data.get("file", ""))
            return web.json_response({"ok": True, **listing(data.get("bin", ""))})
        except Exception as error:  # noqa: BLE001
            return web.json_response({"ok": False, "error": str(error)})

    @routes.post("/simple_h3/clip_bin/assemble")
    async def _assemble(request):
        data = await body(request)
        try:
            result = await asyncio.get_running_loop().run_in_executor(
                None, assemble, data.get("bin", ""), data.get("files") or [], data.get("name", ""))
            return web.json_response({"ok": True, "result": result, **listing(data.get("bin", ""))})
        except Exception as error:  # noqa: BLE001
            return web.json_response({"ok": False, "error": f"{type(error).__name__}: {error}"})


_register_routes()

NODE_CLASS_MAPPINGS = {"SimpleH3ClipBin": SimpleH3ClipBin}
NODE_DISPLAY_NAME_MAPPINGS = {"SimpleH3ClipBin": "Simple H3 Clip Bin (Preview & Pick)"}
