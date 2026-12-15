"""Previous Clip: continue from the newest Clip Bin clip. Needs ComfyUI on the path and ffmpeg."""
import importlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
try:
    _argv, sys.argv = sys.argv[:], ["test", "--cpu"]
    try:
        import comfy.options
        comfy.options.enable_args_parsing()
        import comfy.cli_args  # noqa: F401
    finally:
        sys.argv = _argv
    sys.path.insert(0, str(ROOT.parent))
    package = importlib.import_module(ROOT.name)
    previous = importlib.import_module(ROOT.name + ".previous_clip")
    bin_module = importlib.import_module(ROOT.name + ".clip_bin")
    chain = package._chain
except Exception as error:  # noqa: BLE001
    package = None
FFMPEG = shutil.which("ffmpeg")


@unittest.skipIf(package is None or not FFMPEG, "ComfyUI or ffmpeg not available")
class PreviousClipTests(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp()
        self.patch = patch.object(bin_module, "_output_root", lambda: self.root)
        self.patch.start()
        self.plan = chain._normalize_plan(
            json.dumps({"shots": [{"prompt": "x", "duration_seconds": 10}]}), "r", 960, 544, 39, "video", "head",
            "disabled", "generated_audio", 39, 15.0, 5, 0, 18, "fp", preserve_delivered_duration=False,
            compensate_final_overlap_loss=True)

    def tearDown(self):
        self.patch.stop()
        shutil.rmtree(self.root, ignore_errors=True)

    def clip(self, color, seconds=3):
        path = os.path.join(self.root, f"{color}.mp4")
        subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-f", "lavfi", "-i",
                        f"color=c={color}:s=1280x720:r=24:d={seconds}", "-f", "lavfi", "-i",
                        f"sine=frequency=440:sample_rate=48000:duration={seconds}", "-ac", "2", "-c:v", "libx264",
                        "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", path], check=True)
        bin_module.add_clip("bin", path, root=self.root)

    def test_off_or_empty_bin_starts_fresh(self):
        node = previous.SimpleH3PreviousClip()
        self.assertEqual(node.prepare(self.plan, "bin", False)[0], None)
        context, status = node.prepare(self.plan, "bin", True)
        self.assertIsNone(context)
        self.assertIn("no clip yet", status)

    def test_continues_from_the_newest_clip_without_prepending_it(self):
        self.clip("red")
        self.clip("blue")
        context, status = previous.SimpleH3PreviousClip().prepare(self.plan, "bin", True)
        self.assertIn("take_0002.mp4", status)
        frames = context["context_frames"]
        self.assertEqual(tuple(frames.shape), (39, 544, 960, 3))
        self.assertGreater(float(frames[..., 2].mean()), 0.7)  # blue: the newest clip
        self.assertLess(float(frames[..., 0].mean()), 0.1)
        self.assertIsNotNone(context["context_audio"])
        self.assertIsNone(context["prelude"])  # the new clip holds only the extension
        state = package.SimpleH3ChainLoopStart().start(self.plan, 1, external_context=context)
        self.assertTrue(state)  # Start / Resume accepts it for this plan

    def test_continues_the_same_take_from_its_saved_latent(self):
        import torch
        finish = importlib.import_module(ROOT.name + ".chain_finish")
        source = os.path.join(self.root, "made.mp4")
        subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-f", "lavfi", "-i", "color=c=red:s=1280x720:r=24:d=2",
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", source], check=True)
        video, audio = torch.randn(1, 8, 5, 4, 6), torch.randn(1, 8, 20, 2)
        images = torch.rand(50, 4, 6, 3)
        state = {"plan": {"compatibility": {"context_length": 39}}}
        saved = finish.save_continuation(source, state, images, {"samples": [video, audio]})
        self.assertTrue(saved.endswith("made.mp4" + bin_module.CONTINUATION_SUFFIX))
        clip = bin_module.add_clip("bin", source, root=self.root)
        take = os.path.join(bin_module.bin_dir("bin", self.root), "clips", clip["file"])
        self.assertTrue(os.path.isfile(take + bin_module.CONTINUATION_SUFFIX))  # travels with its clip
        context, status = previous.SimpleH3PreviousClip().prepare(self.plan, "bin", True)
        self.assertIn("same take", status)
        before, after = context["previous_latent"]["samples"]
        self.assertTrue(torch.equal(before, video) and torch.equal(after, audio))
        state = package.SimpleH3ChainLoopStart().start(self.plan, 1, external_context=context)
        self.assertTrue(state)
        self.assertTrue(package._latent_fits({"samples": [video, audio]}, {"samples": [video * 0, audio * 0]}))
        self.assertFalse(package._latent_fits({"samples": [video, audio]},
                                              {"samples": [torch.zeros(1, 8, 5, 8, 6), audio]}))
        bin_module.delete_clip("bin", clip["file"], root=self.root)
        self.assertFalse(os.path.exists(take + bin_module.CONTINUATION_SUFFIX))  # goes with its clip
        # a clip from elsewhere (no latent): continued from its video, as before
        self.clip("blue")
        context, status = previous.SimpleH3PreviousClip().prepare(self.plan, "bin", True)
        self.assertIn("from its video", status)
        self.assertNotIn("previous_latent", context)

    def test_cache_key_follows_the_newest_clip(self):
        node = previous.SimpleH3PreviousClip
        self.assertEqual(node.IS_CHANGED(bin_name="bin", continue_previous=False), "fresh")
        self.assertEqual(node.IS_CHANGED(bin_name="bin", continue_previous=True), "empty")
        self.clip("red")
        first = node.IS_CHANGED(bin_name="bin", continue_previous=True)
        self.clip("blue")
        self.assertNotEqual(first, node.IS_CHANGED(bin_name="bin", continue_previous=True))


if __name__ == "__main__":
    unittest.main()
