"""Clip Bin with real MP4s (needs ffmpeg and PyAV; skipped otherwise)."""
import importlib.util
import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

spec = importlib.util.spec_from_file_location("clip_bin", Path(__file__).resolve().parents[1] / "clip_bin.py")
clip_bin = importlib.util.module_from_spec(spec)
spec.loader.exec_module(clip_bin)
FFMPEG = clip_bin.find_ffmpeg()


def make_clip(path, seconds, size="320x240", rate=24, sound=True, color="red"):
    command = [FFMPEG, "-y", "-loglevel", "error", "-f", "lavfi", "-i", f"color=c={color}:s={size}:r={rate}:d={seconds}"]
    if sound:
        command += ["-f", "lavfi", "-i", f"sine=frequency=440:sample_rate=48000:duration={seconds}", "-ac", "2"]
    command += ["-c:v", "libx264", "-pix_fmt", "yuv420p"] + (["-c:a", "aac", "-shortest"] if sound else []) + [path]
    subprocess.run(command, check=True)


@unittest.skipUnless(FFMPEG and clip_bin.probe.__module__, "ffmpeg not available")
class ClipBinTests(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp()
        self.outside = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.root, ignore_errors=True)
        shutil.rmtree(self.outside, ignore_errors=True)

    def run_clip(self, name, **kw):
        folder = os.path.join(self.root, "Sexy AI Studio", "Tests", "Chat")
        os.makedirs(folder, exist_ok=True)
        path = os.path.join(folder, name)
        make_clip(path, **kw)
        return path

    def test_collect_pick_join_and_delete(self):
        bin_name = "Sexy AI Studio/Clip_Bin"
        first = self.run_clip("run1.mp4", seconds=1, color="red")
        second = self.run_clip("run2.mp4", seconds=2, color="blue")
        third = self.run_clip("run3.mp4", seconds=1, color="green")
        for path in (first, second, third):
            clip_bin.add_clip(bin_name, path, root=self.root)
            self.assertTrue(os.path.exists(path))  # copied: the scene and final players keep their file
        listing = clip_bin.listing(bin_name, root=self.root)
        self.assertEqual([c["file"] for c in listing["clips"]], ["take_0001.mp4", "take_0002.mp4", "take_0003.mp4"])
        self.assertEqual(listing["clips"][0]["subfolder"], "Sexy AI Studio/Clip_Bin/clips")
        result = clip_bin.assemble(bin_name, ["take_0002.mp4", "take_0001.mp4"], "Final_%date:yyyy%", root=self.root)
        self.assertTrue(result["method"].startswith("stream copy"))
        self.assertEqual(result["deleted"], 3)
        self.assertAlmostEqual(result["duration"], 3.0, delta=0.2)
        self.assertTrue(os.path.isfile(result["path"]))
        self.assertTrue(os.path.basename(result["path"]).startswith("Final_20"))
        self.assertEqual(clip_bin.listing(bin_name, root=self.root, since="9999")["finals"], [])  # after a restart
        after = clip_bin.listing(bin_name, root=self.root)
        self.assertEqual(after["clips"], [])
        self.assertEqual(after["finals"][-1]["clips"], ["take_0002.mp4", "take_0001.mp4"])
        self.assertEqual(os.listdir(os.path.join(self.root, "Sexy AI Studio", "Clip_Bin", "clips")), [])
        # numbering keeps going, so the browser never shows an old take under a new one's name
        clip_bin.add_clip(bin_name, self.run_clip("run4.mp4", seconds=1), root=self.root)
        self.assertEqual(clip_bin.listing(bin_name, root=self.root)["clips"][0]["file"], "take_0004.mp4")

    def test_the_final_carries_the_workflow(self):
        bin_name = "wf"
        old = {"nodes": [{"id": 1, "type": "Old"}]}
        new = {"nodes": [{"id": 1, "type": "Note", "widgets_values": ["a=b; #c \\ x\nnext ñ"]}]}
        clip_bin.add_clip(bin_name, self.run_clip("a.mp4", seconds=1), root=self.root,
                          metadata=clip_bin.run_metadata({"1": {"class_type": "Old"}}, {"workflow": old}))
        later = self.run_clip("b.mp4", seconds=1)
        clip_bin.add_clip(bin_name, later, root=self.root,
                          metadata=clip_bin.run_metadata({"1": {"class_type": "Note"}}, {"workflow": new}))
        os.utime(os.path.join(clip_bin.bin_dir(bin_name, self.root), "clips", "take_0001.mp4"), (1, 1))
        result = clip_bin.assemble(bin_name, ["take_0002.mp4", "take_0001.mp4"], "Final", root=self.root)
        self.assertIn("workflow embedded", result["method"])
        tags = clip_bin.video_metadata(result["path"])
        self.assertEqual(json.loads(tags["workflow"]), new)  # the newest clip's settings
        self.assertEqual(json.loads(tags["prompt"]), {"1": {"class_type": "Note"}})
        self.assertEqual(os.listdir(os.path.join(clip_bin.bin_dir(bin_name, self.root), "clips")), [])
        again = clip_bin.assemble(bin_name, [clip_bin.FINAL_PICK + result["relative"]], "Final", root=self.root)
        self.assertEqual(json.loads(clip_bin.video_metadata(again["path"])["workflow"]), new)

    def test_a_final_grows_with_the_clips_made_after_it(self):
        bin_name = "Sexy AI Studio/Clip_Bin"
        for name in ("a.mp4", "b.mp4"):
            clip_bin.add_clip(bin_name, self.run_clip(name, seconds=1), root=self.root)
        first = clip_bin.assemble(bin_name, ["take_0001.mp4", "take_0002.mp4"], "Final", root=self.root)
        clip_bin.add_clip(bin_name, self.run_clip("c.mp4", seconds=2, color="blue"), root=self.root)
        pick = clip_bin.FINAL_PICK + first["relative"]
        grown = clip_bin.assemble(bin_name, [pick, "take_0003.mp4"], "Final", root=self.root)
        self.assertTrue(grown["method"].startswith("stream copy"))
        self.assertAlmostEqual(grown["duration"], 4.0, delta=0.2)
        self.assertTrue(os.path.isfile(first["path"]))  # the earlier final stays
        self.assertNotEqual(grown["path"], first["path"])
        self.assertEqual(clip_bin.listing(bin_name, root=self.root)["finals"][-1]["clips"], [pick, "take_0003.mp4"])
        with self.assertRaises(FileNotFoundError):  # only finals of this bin
            clip_bin.assemble(bin_name, [clip_bin.FINAL_PICK + "../../etc/passwd"], "X", root=self.root)

    def test_sound_stays_in_sync_over_many_clips(self):
        import av
        bin_name = "Sexy AI Studio/Clip_Bin"
        for n in range(12):  # each clip's sound runs 0.1 s past its video, as AAC clips often do
            path = os.path.join(self.outside, f"s{n}.mp4")
            subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-f", "lavfi", "-i", "color=c=red:s=160x120:r=24:d=1",
                            "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=32000:duration=1.1", "-ac", "2",
                            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", path], check=True)
            clip_bin.add_clip(bin_name, path, root=self.root)
        files = [c["file"] for c in clip_bin.listing(bin_name, root=self.root)["clips"]]
        result = clip_bin.assemble(bin_name, files, "Final", root=self.root)
        self.assertIn("in sync", result["method"])
        with av.open(result["path"]) as container:
            frames = container.streams.video[0].frames
            samples = sum(f.samples for f in container.decode(audio=0))
            rate = container.streams.audio[0].sample_rate
        self.assertEqual(frames, 12 * 24)
        self.assertAlmostEqual(samples / rate, 12.0, delta=0.05)  # what a player plays: no drift

    def test_the_final_keeps_the_prompt_of_each_clip(self):
        bin_name = "Sexy AI Studio/Clip_Bin"
        clip_bin.add_clip(bin_name, self.run_clip("a.mp4", seconds=1), root=self.root,
                          chosen={"prompt": "She opens the door.", "continue": False})
        clip_bin.add_clip(bin_name, self.run_clip("b.mp4", seconds=1), root=self.root,
                          chosen={"prompt": "She walks in.", "continue": True})
        clips = clip_bin.listing(bin_name, root=self.root)["clips"]
        self.assertEqual(clips[1]["prompt"], "She walks in.")
        first = clip_bin.assemble(bin_name, ["take_0001.mp4", "take_0002.mp4"], "Final", root=self.root)
        clip_bin.add_clip(bin_name, self.run_clip("c.mp4", seconds=1), root=self.root)  # made without the chat
        grown = clip_bin.assemble(bin_name, [clip_bin.FINAL_PICK + first["relative"], "take_0003.mp4"], "Final",
                                  root=self.root)
        prompts = clip_bin.listing(bin_name, root=self.root)["finals"][-1]["prompts"]
        self.assertEqual([p["prompt"] for p in prompts], ["She opens the door.", "She walks in.", ""])
        with open(os.path.splitext(grown["path"])[0] + ".prompts.txt", encoding="utf-8") as handle:
            text = handle.read()
        self.assertIn("=== Clip 2 · take_0002.mp4 · continues the clip before ===\nShe walks in.", text)
        self.assertIn("(no prompt recorded)", text)

    def test_a_rejected_clip_leaves_the_bin_with_a_note(self):
        bin_name = "Sexy AI Studio/Clip_Bin"
        clip_bin.add_clip(bin_name, self.run_clip("a.mp4", seconds=1), root=self.root)
        clip_bin.add_clip(bin_name, self.run_clip("b.mp4", seconds=1), root=self.root,
                          chosen={"prompt": "She sits down.", "continue": True})
        target = clip_bin.reject_clip(bin_name, "take_0002.mp4", "Her left hand melts.", root=self.root)
        self.assertTrue(os.path.isfile(target))
        with open(os.path.splitext(target)[0] + ".txt", encoding="utf-8") as handle:
            note = handle.read()
        self.assertIn("Her left hand melts.", note)
        self.assertIn("She sits down.", note)
        self.assertEqual([c["file"] for c in clip_bin.listing(bin_name, root=self.root)["clips"]], ["take_0001.mp4"])
        clip_bin.add_clip(bin_name, self.run_clip("c.mp4", seconds=1), root=self.root)
        self.assertEqual(clip_bin.listing(bin_name, root=self.root)["clips"][-1]["file"], "take_0003.mp4")

    def test_different_clips_are_reencoded_with_silence(self):
        bin_name = "bin"
        clip_bin.add_clip(bin_name, self.run_clip("a.mp4", seconds=1), root=self.root)
        clip_bin.add_clip(bin_name, self.run_clip("b.mp4", seconds=1, size="640x360", sound=False), root=self.root)
        result = clip_bin.assemble(bin_name, ["take_0001.mp4", "take_0002.mp4"], "final", root=self.root)
        self.assertIn("re-encoded", result["method"])
        info = clip_bin.probe(result["path"])
        self.assertEqual(info["video"][1:3], [320, 240])
        self.assertEqual(info["audio"][1:], [48000, 2])
        self.assertAlmostEqual(info["duration"], 2.0, delta=0.2)

    def test_copy_from_outside_delete_one_and_safety(self):
        outside = os.path.join(self.outside, "x.mp4")
        make_clip(outside, seconds=1)
        clip_bin.add_clip("bin", outside, root=self.root)
        self.assertTrue(os.path.exists(outside))
        clip_bin.delete_clip("bin", "take_0001.mp4", root=self.root)
        self.assertEqual(clip_bin.listing("bin", root=self.root)["clips"], [])
        with self.assertRaises(ValueError):
            clip_bin.assemble("bin", [], "f", root=self.root)
        with self.assertRaises(FileNotFoundError):
            clip_bin.assemble("bin", ["../../etc/passwd"], "f", root=self.root)
        self.assertEqual(clip_bin.safe_bin_name("../../evil/..//x y"), "evil/x y")
        target = clip_bin.bin_dir("../../evil", root=self.root)
        self.assertTrue(target.startswith(os.path.abspath(self.root)))

    def test_same_final_name_does_not_overwrite(self):
        for n in range(2):
            clip_bin.add_clip("bin", self.run_clip(f"r{n}.mp4", seconds=1), root=self.root)
            clip_bin.assemble("bin", [f"take_{n + 1:04d}.mp4"], "final", root=self.root)
        names = sorted(f for f in os.listdir(os.path.join(self.root, "bin")) if f.endswith(".mp4"))
        self.assertEqual(names, ["final.mp4", "final_2.mp4"])
        data = json.load(open(os.path.join(self.root, "bin", "bin.json")))
        self.assertEqual(len(data["finals"]), 2)



class ClipBinSessionTests(unittest.TestCase):
    def test_each_session_starts_empty_and_numbers_from_one(self):
        root = tempfile.mkdtemp()
        try:
            directory = clip_bin.bin_dir("Studio/Bin", root)
            for folder in ("clips", "rejected"):
                os.makedirs(os.path.join(directory, folder))
            for name in ("clips/take_0071.mp4", "clips/take_0072.mp4", "clips/stray.mp4", "rejected/take_0070.mp4",
                         "rejected/take_0070.txt", "Final_old.mp4"):
                with open(os.path.join(directory, name), "wb") as handle:
                    handle.write(b"x")
            with open(os.path.join(directory, "bin.json"), "w") as handle:
                json.dump({"clips": [{"file": "take_0071.mp4"}, {"file": "take_0072.mp4"}], "next": 73,
                           "finals": [{"path": "Studio/Bin/Final_old.mp4", "made": "2026-01-01T00:00:00"}],
                           "session": "2026-01-01T00:00:00"}, handle)
            self.assertEqual(clip_bin.listing("Studio/Bin", root)["clips"], [])  # an earlier session's clips
            self.assertEqual(os.listdir(os.path.join(directory, "clips")), [])
            self.assertEqual(os.listdir(os.path.join(directory, "rejected")), [])
            self.assertTrue(os.path.isfile(os.path.join(directory, "Final_old.mp4")))  # finals are kept
            with open(os.path.join(directory, "bin.json")) as handle:
                data = json.load(handle)
            self.assertEqual((data["next"], data["session"], len(data["finals"])), (1, clip_bin.SESSION_START, 1))
            source = os.path.join(root, "made.mp4")
            with open(source, "wb") as handle:
                handle.write(b"y")
            from unittest import mock
            with mock.patch.object(clip_bin, "probe", lambda path: {}):
                self.assertEqual(clip_bin.add_clip("Studio/Bin", source, root)["file"], "take_0001.mp4")
                self.assertEqual(clip_bin.add_clip("Studio/Bin", source, root)["file"], "take_0002.mp4")
            self.assertEqual(len(clip_bin.listing("Studio/Bin", root)["clips"]), 2)  # same session: kept
        finally:
            shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
