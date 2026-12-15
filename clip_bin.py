"""Simple H3 Clip Bin: keep every clip you make, watch them, pick the good ones, join them into one final video.

Each run, the node takes the finished clip (the video_path of Simple H3 Assemble Final Video) and copies it into its
own folder, because the chain replaces its clip on the next run. Copying leaves the scene and final players working. The node shows every saved clip with a player.
Tick the clips you like, in the order they should play, and press Assemble: they are joined into one final MP4
(stream copy when the clips match, otherwise one clean re-encode), the final is saved, and then every clip in the
bin is deleted. Each ComfyUI session starts with an empty bin: the clips of an earlier session (and the auto mode's
rejected clips) are deleted the first time the bin is used, and the takes are numbered from take_0001 again. Saved
finals are kept."""
import json
import os
import re
import shutil
import subprocess
import sys
import time
import threading
from datetime import datetime

BIN_FILE = "bin.json"
SESSION_START = datetime.now().isoformat(timespec="seconds")  # finals made before this ComfyUI start are not shown
REJECTED = "rejected"  # clips the chat's auto mode turned down
CONTINUATION_SUFFIX = ".h3ctx.safetensors"  # Save Scene & Final's latent next to a clip: exact Continue
WORKFLOW_SUFFIX = ".workflow.json"  # the ComfyUI workflow and prompt of the run that made a clip
CLIPS = "clips"
_locks = {}
_locks_guard = threading.Lock()


def _lock(path):
    with _locks_guard:
        return _locks.setdefault(os.path.abspath(path), threading.RLock())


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


def bin_from_prompt(prompt, fallback="Clip_Bin"):
    """The bin_name of the Clip Bin node in this workflow run (the one place a workflow says where clips go)."""
    if isinstance(prompt, dict):
        for node in prompt.values():
            if isinstance(node, dict) and node.get("class_type") == "SimpleH3ClipBin":
                value = (node.get("inputs") or {}).get("bin_name")
                if isinstance(value, str) and value.strip():
                    return value
    return fallback


def bin_dir(name, root=None):
    root = os.path.abspath(root or _output_root())
    path = os.path.abspath(os.path.join(root, safe_bin_name(name)))
    if os.path.commonpath([root, path]) != root or path == root:
        raise ValueError("The clip bin must be a folder inside ComfyUI's output folder.")
    return path


def _drop_continuation(clip_path):
    for suffix in (CONTINUATION_SUFFIX, WORKFLOW_SUFFIX):
        try:
            os.unlink(clip_path + suffix)
        except OSError:
            pass


def run_metadata(prompt=None, extra_pnginfo=None):
    """The run's ComfyUI metadata as video tags: "prompt" (API graph) and "workflow" (the editor's graph), the
    keys ComfyUI's own video saver writes, so dropping the video on ComfyUI loads its workflow."""
    tags = {}
    if prompt:
        tags["prompt"] = json.dumps(prompt, ensure_ascii=False, separators=(",", ":"))
    if isinstance(extra_pnginfo, dict):
        for key, value in extra_pnginfo.items():
            tags[str(key)] = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False,
                                                                             separators=(",", ":"))
    return tags


def video_metadata(path):
    """The prompt/workflow tags already inside a video (a clip saved with them, or an earlier final)."""
    try:
        import av
        with av.open(path) as container:
            found = dict(container.metadata or {})
    except Exception:  # noqa: BLE001
        return {}
    tags = {key: found[key] for key in ("prompt", "workflow") if found.get(key)}
    if not tags and found.get("comment"):  # VideoHelperSuite style: one JSON comment
        try:
            comment = json.loads(found["comment"])
            tags = {key: (value if isinstance(value, str) else json.dumps(value, separators=(",", ":")))
                    for key, value in comment.items() if key in ("prompt", "workflow") and value}
        except (TypeError, ValueError):
            pass
    return tags


def clip_metadata(path):
    """A clip's workflow: the one the bin saved next to it, else the tags inside the clip."""
    try:
        with open(path + WORKFLOW_SUFFIX, encoding="utf-8") as handle:
            tags = json.load(handle)
        if isinstance(tags, dict) and tags:
            return {str(k): str(v) for k, v in tags.items()}
    except (OSError, ValueError):
        pass
    return video_metadata(path)


def embed_metadata(path, tags, ffmpeg):
    """Write the workflow into a finished video without re-encoding it: as ComfyUI tags ("prompt", "workflow")
    and as a VideoHelperSuite-style JSON comment, so either loader finds it when the video is dropped on ComfyUI."""
    if not tags:
        return False
    comment = {}
    for key, value in tags.items():
        try:
            comment[key] = json.loads(value)
        except (TypeError, ValueError):
            comment[key] = value
    fields = dict(tags, comment=json.dumps(comment, ensure_ascii=False, separators=(",", ":")))

    def escape(value):
        text = str(value).replace("\\", "\\\\")
        for character in ("=", ";", "#"):
            text = text.replace(character, "\\" + character)
        return text.replace("\n", "\\\n")

    listing_file, temporary = path + ".meta.txt", path + ".meta.mp4"
    try:
        with open(listing_file, "w", encoding="utf-8") as handle:
            handle.write(";FFMETADATA1\n" + "".join(f"{escape(k)}={escape(v)}\n" for k, v in fields.items()))
        _run([ffmpeg, "-y", "-i", path, "-f", "ffmetadata", "-i", listing_file, "-map", "0", "-map_metadata", "1",
              "-c", "copy", "-movflags", "+faststart+use_metadata_tags", temporary])
        os.replace(temporary, path)
        return True
    finally:
        for leftover in (listing_file, temporary):
            if os.path.exists(leftover):
                os.unlink(leftover)


def _clear_folder(folder):
    """Delete the files of a folder; a file Windows still holds is left and retried next session."""
    try:
        names = os.listdir(folder)
    except OSError:
        return
    for name in names:
        path = os.path.join(folder, name)
        if os.path.isfile(path):
            try:
                os.unlink(path)
            except OSError:
                pass


def _read(directory):
    with _lock(directory):
        try:
            with open(os.path.join(directory, BIN_FILE), encoding="utf-8") as handle:
                data = json.load(handle)
        except (OSError, ValueError):
            data = {}
        data = data if isinstance(data, dict) else {}
        if data.get("session") != SESSION_START and os.path.isdir(directory):
            # a new ComfyUI session: the bin starts empty and the takes are numbered from 1 again
            _clear_folder(os.path.join(directory, CLIPS))
            _clear_folder(os.path.join(directory, REJECTED))
            finals = [f for f in data.get("finals") or [] if isinstance(f, dict)]
            data = {"clips": [], "finals": finals[-10:], "next": 1, "session": SESSION_START}
            _write(directory, data)
    clips = [c for c in data.get("clips") or [] if isinstance(c, dict) and isinstance(c.get("file"), str)]
    clips = [c for c in clips if os.path.isfile(os.path.join(directory, CLIPS, os.path.basename(c["file"])))]
    finals = [f for f in data.get("finals") or [] if isinstance(f, dict)]
    return {"clips": clips, "finals": finals[-10:], "next": int(data.get("next") or 1), "session": SESSION_START}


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
            if video is not None and video.frames and (video.average_rate or video.guessed_rate):
                info["video_seconds"] = float(video.frames / (video.average_rate or video.guessed_rate))
            elif video is not None and video.duration and video.time_base:
                info["video_seconds"] = float(video.duration * video.time_base)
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


def chat_choice():
    """The prompt Director Chat (ComfyUI-Director-Chat) chose in the run being executed, or None: what
    made this clip. Only a choice of this same run counts, so a workflow without the chat records nothing."""
    try:
        from server import PromptServer
        prompt_id = getattr(PromptServer.instance, "last_prompt_id", None)
    except Exception:  # noqa: BLE001 - outside ComfyUI
        return None
    for module in list(sys.modules.values()):
        chosen = getattr(module, "h3chat_chosen", None)
        if callable(chosen) and str(getattr(module, "__name__", "")).endswith("prompt_chat"):
            try:
                found = chosen(prompt_id)
            except Exception:  # noqa: BLE001
                return None
            if found:
                return found
    return None


def prompts_text(prompts):
    """The prompts of a final, in order, as a readable text file."""
    blocks = []
    for number, item in enumerate(prompts or [], 1):
        how = "continues the clip before" if item.get("continue") else "new scene"
        head = f"=== Clip {number} · {item.get('clip') or '?'} · {how} ==="
        blocks.append(head + "\n" + (str(item.get("prompt") or "").strip() or "(no prompt recorded)"))
    return "\n\n".join(blocks) + "\n"


def add_clip(name, source, root=None, chosen=None, metadata=None):
    """Copy a finished clip into the bin. The source stays, so the nodes that show it keep playing; the chain
    replaces it on its next run. chosen = {"prompt", "continue"}: the chat's prompt that made it, kept with it.
    metadata: the run's workflow tags (run_metadata), kept next to the clip so the final carries them."""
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
        if os.path.isfile(source + CONTINUATION_SUFFIX):
            shutil.copy2(source + CONTINUATION_SUFFIX, target + CONTINUATION_SUFFIX)
        if metadata:
            try:
                with open(target + WORKFLOW_SUFFIX, "w", encoding="utf-8") as handle:
                    json.dump(metadata, handle, ensure_ascii=False)
            except OSError:
                pass
        info = probe(target) or {}
        clip = {"file": os.path.basename(target), "added": datetime.now().isoformat(timespec="seconds"),
                "source": os.path.basename(source), "duration": info.get("duration", 0)}
        if chosen and str(chosen.get("prompt") or "").strip():
            clip["prompt"] = str(chosen["prompt"]).strip()
            clip["continue"] = bool(chosen.get("continue"))
        data["clips"].append(clip)
        data["next"] = number + 1
        _write(directory, data)
        return clip


def listing(name, root=None, since=None):
    directory = bin_dir(name, root)
    output = os.path.abspath(root or _output_root())
    data = _read(directory)
    sub = os.path.relpath(os.path.join(directory, CLIPS), output).replace("\\", "/")
    clips = []
    for clip in data["clips"]:
        path = os.path.join(directory, CLIPS, clip["file"])
        clips.append(dict(clip, subfolder=sub, type="output", stamp=int(os.path.getmtime(path))))
    finals = []
    since = SESSION_START if since is None else since
    for final in data["finals"]:
        if str(final.get("made") or "") < since:
            continue  # kept in bin.json and on disk, just not shown after a restart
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
        _drop_continuation(path)
        data["clips"] = [c for c in data["clips"] if c["file"] != file]
        _write(directory, data)


def reject_clip(name, file, problem="", root=None):
    """Director Chat's auto review: move a failed clip to the bin's rejected folder (recoverable until the next
    session), with a .txt saying what was wrong and the prompt that made it. Its saved latent is dropped, so the
    next clip continues the one before it."""
    directory = bin_dir(name, root)
    file = os.path.basename(str(file or ""))
    with _lock(directory):
        data = _read(directory)
        clip = next((c for c in data["clips"] if c["file"] == file), None)
        if clip is None:
            raise FileNotFoundError("that clip is not in the bin")
        path = os.path.join(directory, CLIPS, file)
        rejected = os.path.join(directory, REJECTED)
        os.makedirs(rejected, exist_ok=True)
        target = os.path.join(rejected, file)
        if os.path.exists(target):
            stem, ext = os.path.splitext(file)
            target = os.path.join(rejected, f"{stem}_{int(time.time())}{ext}")
        if os.path.isfile(path):
            shutil.move(path, target)  # an OSError (Windows still playing it) reaches the caller
        _drop_continuation(path)
        note = str(problem or "rejected by the auto review").strip()
        if clip.get("prompt"):
            note += "\n\nPrompt:\n" + clip["prompt"]
        with open(os.path.splitext(target)[0] + ".txt", "w", encoding="utf-8") as handle:
            handle.write(note + "\n")
        data["clips"] = [c for c in data["clips"] if c["file"] != file]
        _write(directory, data)
    return target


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


def _audio_track(paths, infos, first_input, rate):
    """Inputs and filters for the joined sound: each clip's own audio (decoded, so its encoder delay is dropped)
    cut or padded to exactly its video length, silence for a clip without sound. Joining the AAC packets as they
    are lets every clip's audio run a few tens of milliseconds past its video, and the sound drifts later at each
    join (about 1 s after 20 clips)."""
    inputs, filters, labels = [], [], ""
    extra = first_input + len(paths)
    for n, (path, info) in enumerate(zip(paths, infos)):
        seconds = max(0.04, float((info or {}).get("video_seconds") or (info or {}).get("duration") or 0.04))
        if info and info.get("audio"):
            source = f"[{first_input + n}:a]"
        else:
            inputs += ["-f", "lavfi", "-t", f"{seconds:.6f}", "-i",
                       f"anullsrc=channel_layout=stereo:sample_rate={rate}"]
            source = f"[{extra}:a]"
            extra += 1
        filters.append(f"{source}aresample={rate}:async=1:min_hard_comp=0.01:first_pts=0,aformat=sample_fmts=fltp:channel_layouts=stereo,"
                       f"atrim=end={seconds:.6f},apad=whole_dur={seconds:.6f},asetpts=N/SR/TB[a{n}]")
        labels += f"[a{n}]"
    return inputs, filters, labels


def join(paths, target, ffmpeg):
    """Join the clips in order. Same codec, size, frame rate and audio: the video is stream copied (no quality
    loss). Otherwise one re-encode to the first clip's size and frame rate. The sound is always rebuilt clip by
    clip to each clip's exact video length (see _audio_track), so it stays in sync however many clips there are."""
    infos = [probe(path) for path in paths]
    same = all(infos) and all(i.get("video") == infos[0].get("video") for i in infos)
    with_sound = any(i and i.get("audio") for i in infos)
    rate = next((i["audio"][1] for i in infos if i and i.get("audio") and i["audio"][1]), 48000)
    temporary = target + ".joining.mp4"
    video_only = target + ".video.mp4"
    listing_file = target + ".list.txt"
    try:
        if same:
            with open(listing_file, "w", encoding="utf-8") as handle:
                for path in paths:
                    handle.write("file '%s'\n" % path.replace("\\", "/").replace("'", "'\\''"))
            if not with_sound:
                _run([ffmpeg, "-y", "-f", "concat", "-safe", "0", "-i", listing_file, "-map", "0:v", "-c", "copy",
                      "-movflags", "+faststart", temporary])
            else:
                _run([ffmpeg, "-y", "-f", "concat", "-safe", "0", "-i", listing_file, "-map", "0:v", "-c", "copy",
                      video_only])
                command = [ffmpeg, "-y", "-i", video_only]
                for path in paths:
                    command += ["-i", path]
                inputs, filters, labels = _audio_track(paths, infos, 1, rate)
                filters.append(f"{labels}concat=n={len(paths)}:v=0:a=1[a]")
                command += inputs + ["-filter_complex", ";".join(filters), "-map", "0:v", "-map", "[a]",
                                     "-c:v", "copy", "-c:a", "aac", "-b:a", "256k", "-movflags", "+faststart",
                                     temporary]
                _run(command)
            method = "stream copy" + (" (sound rebuilt in sync)" if with_sound else "")
        else:
            first = next((i for i in infos if i and i.get("video")), None)
            width, height = (first["video"][1], first["video"][2]) if first else (1280, 720)
            fps = first["video"][4] if first and first["video"][4] else "24"
            command, filters, chain = [ffmpeg, "-y"], [], ""
            for path in paths:
                command += ["-i", path]
            for n in range(len(paths)):
                filters.append(f"[{n}:v]scale={width}:{height}:force_original_aspect_ratio=decrease,"
                               f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2,setsar=1,fps={fps},format=yuv420p[v{n}]")
            if with_sound:
                inputs, sound, _labels = _audio_track(paths, infos, 0, rate)
                command += inputs
                filters += sound
            for n in range(len(paths)):
                chain += f"[v{n}]" + (f"[a{n}]" if with_sound else "")
            filters.append(f"{chain}concat=n={len(paths)}:v=1:a={1 if with_sound else 0}[v]" + ("[a]" if with_sound else ""))
            command += ["-filter_complex", ";".join(filters), "-map", "[v]"] + (["-map", "[a]"] if with_sound else [])
            command += ["-c:v", "libx264", "-crf", "16", "-preset", "veryfast", "-pix_fmt", "yuv420p"]
            command += (["-c:a", "aac", "-b:a", "256k"] if with_sound else []) + ["-movflags", "+faststart", temporary]
            _run(command)
            method = "re-encoded (the clips differ in size or frame rate)"
        os.replace(temporary, target)
        return method
    finally:
        for leftover in (temporary, video_only, listing_file):
            if os.path.exists(leftover):
                os.unlink(leftover)


FINAL_PICK = "final:"  # a pick of an earlier final of this bin: "final:<its path in output>"


def assemble(name, files, final_name, root=None, ffmpeg=None):
    """Join the chosen clips in the given order, save the final, then delete every clip in the bin. A pick can be an
    earlier final of the bin (FINAL_PICK + its path), so a final grows with the clips made after it."""
    directory = bin_dir(name, root)
    output = os.path.abspath(root or _output_root())
    files = [(FINAL_PICK + str(f)[len(FINAL_PICK):].replace("\\", "/")) if str(f).startswith(FINAL_PICK)
             else os.path.basename(str(f)) for f in files or []]
    if not files:
        raise ValueError("choose at least one clip")
    ffmpeg = ffmpeg or find_ffmpeg()
    if not ffmpeg:
        raise RuntimeError("ffmpeg was not found (install ffmpeg or the imageio-ffmpeg package)")
    with _lock(directory):
        data = _read(directory)
        known = {c["file"] for c in data["clips"]}
        finals = {FINAL_PICK + str(f.get("path") or "") for f in data["finals"]}
        missing = [f for f in files if f not in known and f not in finals]
        missing += [f for f in files if f in finals and not os.path.isfile(os.path.join(output, f[len(FINAL_PICK):]))]
        if missing:
            raise FileNotFoundError("not in the bin: " + ", ".join(missing))
        paths = [os.path.join(output, f[len(FINAL_PICK):]) if f in finals else os.path.join(directory, CLIPS, f)
                 for f in files]
        base = expand_name(final_name)
        target = os.path.join(directory, base + ".mp4")
        suffix = 2
        while os.path.exists(target):
            target = os.path.join(directory, f"{base}_{suffix}.mp4")
            suffix += 1
        method = join(paths, target, ffmpeg)
        # the final carries the workflow of its newest clip (the settings it ended with), so dropping it on
        # ComfyUI loads them; an earlier final picked alone brings its own
        newest = sorted(((os.path.getmtime(p), p) for p in paths if os.path.isfile(p)), reverse=True)
        tags = next((t for t in (clip_metadata(p) for _, p in newest) if t.get("workflow")), None)
        try:
            if tags and embed_metadata(target, tags, ffmpeg):
                method += " · workflow embedded"
        except Exception as exc:  # noqa: BLE001 - the final itself is fine; say why the workflow is missing
            method += f" · workflow NOT embedded ({str(exc).splitlines()[0][:120]})"
        final_info = probe(target) or {}
        by_clip = {c["file"]: c for c in data["clips"]}
        by_final = {FINAL_PICK + str(f.get("path") or ""): f for f in data["finals"]}
        prompts = []  # what made each part of the final, in order; a picked final brings its own
        for f in files:
            if f in by_final:
                prompts += by_final[f].get("prompts") or [{"clip": os.path.basename(f), "prompt": ""}]
            else:
                clip = by_clip.get(f, {})
                prompts.append({"clip": f, "prompt": clip.get("prompt", ""), "continue": bool(clip.get("continue"))})
        if any(p.get("prompt") for p in prompts):
            try:
                with open(os.path.splitext(target)[0] + ".prompts.txt", "w", encoding="utf-8") as handle:
                    handle.write(prompts_text(prompts))
            except OSError:
                pass
        deleted, kept = 0, []
        for clip in data["clips"]:  # the final exists: every clip of the bin goes
            _drop_continuation(os.path.join(directory, CLIPS, clip["file"]))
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
                               "clips": files, "duration": final_info.get("duration", 0), "method": method,
                               "prompts": prompts})
        _write(directory, data)
        return {"path": target, "relative": relative, "method": method, "joined": len(files), "deleted": deleted,
                "not_deleted": [c["file"] for c in kept], "duration": final_info.get("duration", 0)}


class SimpleH3ClipBin:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "hidden": {"prompt": "PROMPT", "extra_pnginfo": "EXTRA_PNGINFO"},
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

    def collect(self, bin_name, final_name, video_path=None, prompt=None, extra_pnginfo=None):
        note = ""
        if video_path:
            clip = add_clip(bin_name, video_path, chosen=chat_choice(),
                            metadata=run_metadata(prompt, extra_pnginfo))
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
