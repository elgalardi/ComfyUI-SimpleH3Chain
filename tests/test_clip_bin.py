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
        self.assertEqual(result["method"], "stream copy")
        self.assertEqual(result["deleted"], 3)
        self.assertAlmostEqual(result["duration"], 3.0, delta=0.2)
        self.assertTrue(os.path.isfile(result["path"]))
        self.assertTrue(os.path.basename(result["path"]).startswith("Final_20"))
        after = clip_bin.listing(bin_name, root=self.root)
        self.assertEqual(after["clips"], [])
        self.assertEqual(after["finals"][-1]["clips"], ["take_0002.mp4", "take_0001.mp4"])
        self.assertEqual(os.listdir(os.path.join(self.root, "Sexy AI Studio", "Clip_Bin", "clips")), [])
        # numbering keeps going, so the browser never shows an old take under a new one's name
        clip_bin.add_clip(bin_name, self.run_clip("run4.mp4", seconds=1), root=self.root)
        self.assertEqual(clip_bin.listing(bin_name, root=self.root)["clips"][0]["file"], "take_0004.mp4")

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


if __name__ == "__main__":
    unittest.main()
