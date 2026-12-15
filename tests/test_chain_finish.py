"""Save Scene & Final: one node doing Segment Save + Chain End + Assemble. Needs ComfyUI on the path."""
import importlib
import sys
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
    finish = importlib.import_module(ROOT.name + ".chain_finish")
    from comfy_execution.graph import DynamicPrompt
except Exception as error:  # noqa: BLE001
    package = None
    REASON = str(error)


@unittest.skipIf(package is None, "ComfyUI not importable")
class SaveFinishTests(unittest.TestCase):
    def node(self):
        return finish.SimpleH3ChainSaveFinish()

    def test_registered_with_the_same_inputs_as_the_three_nodes(self):
        self.assertIn("SimpleH3ChainSaveFinish", package.NODE_CLASS_MAPPINGS)
        spec = finish.SimpleH3ChainSaveFinish.INPUT_TYPES()
        self.assertEqual(list(spec["required"]), ["flow", "state", "images", "sampled_latent"])
        self.assertTrue(spec["required"]["flow"][1]["rawLink"])
        self.assertEqual(set(spec["optional"]), {"audio", "delivery_images", "source_audio", "preserve_recovery",
                                                 "use_video_audio"})
        self.assertEqual(finish.SimpleH3ChainSaveFinish.RETURN_NAMES, ("video_path", "manifest"))

    def run_finish(self, ended):
        calls = {}

        def save(this, state, images, latent, **kw):
            calls["save"] = kw
            return {"ui": {"videos": ["scene"]}, "result": ({"index": 1}, "saved")}

        def end(this, flow, state, images, latent, segment, dynprompt=None, unique_id=None):
            calls["end"] = segment
            return ended

        def assemble(this, manifest, filename, save_output, **kw):
            calls["assemble"] = (manifest, filename, save_output, kw)
            return {"ui": {"text": ["ok"], "videos": [{"filename": "final.mp4"}]}, "result": ("/out/final.mp4",)}

        with patch.object(package._chain.MiniMaxH3ChainSegmentSave, "save", save), \
                patch.object(finish.SimpleH3ChainSaveFinish, "end", end), \
                patch.object(package.SimpleH3ChainAssemble, "assemble", assemble):
            out = self.node().finish(["1", 0], {"index": 1}, "IMAGES", "LATENT", audio="AUDIO", delivery_images="REFINED",
                                     source_audio="SONG", preserve_recovery=True, use_video_audio=False,
                                     dynprompt="DP", unique_id="9", prompt="P", extra_pnginfo="X")
        return out, calls

    def test_last_scene_saves_then_joins_a_temporary_clip_without_preview(self):
        out, calls = self.run_finish(({"done": True}, "{}", "F", "L"))
        self.assertEqual(calls["save"]["show_preview"], False)  # the scene itself is never shown
        self.assertEqual(calls["save"]["audio"], "AUDIO")
        self.assertEqual(calls["save"]["delivery_images"], "REFINED")
        self.assertEqual(calls["end"], {"index": 1})
        manifest, filename, save_output, kw = calls["assemble"]
        self.assertEqual((manifest, save_output), ({"done": True}, False))  # temporary: the Clip Bin keeps it
        self.assertEqual((kw["source_audio"], kw["preserve_recovery"], kw["use_video_audio"]), ("SONG", True, False))
        self.assertEqual(out["result"], ("/out/final.mp4", {"done": True}))
        self.assertEqual(out["ui"], {"text": ["ok"]})  # no preview: the Clip Bin shows the clips

    def test_more_scenes_continue_the_loop_without_assembling(self):
        expand = {"result": ("a", "b"), "expand": {"x": 1}}
        out, calls = self.run_finish(expand)
        self.assertIs(out, expand)
        self.assertNotIn("assemble", calls)

    def test_loop_clones_this_node_as_its_end(self):
        prompt = {
            "1": {"class_type": "SimpleH3ChainLoopStart", "inputs": {"initial_state": ["0", 0]}},
            "0": {"class_type": "SimpleH3ChainPlan", "inputs": {}},
            "2": {"class_type": "SimpleH3ChainCurrent", "inputs": {"flow": ["1", 0], "state": ["1", 1]}},
            "3": {"class_type": "SimpleH3ChainSaveFinish",
                  "inputs": {"flow": ["1", 0], "state": ["2", 0], "images": ["2", 1], "sampled_latent": ["2", 2],
                             }},
            "4": {"class_type": "SimpleH3ClipBin", "inputs": {"video_path": ["3", 0], "bin_name": "b",
                                                             "final_name": "f"}},
        }
        dynprompt = DynamicPrompt(prompt)
        out = self.node()._recurse(["1", 0], {"index": 2}, dynprompt, "3")
        graph = {key.rsplit(".", 1)[-1]: value for key, value in out["expand"].items()}  # drop the builder prefix
        self.assertEqual(len(out["result"]), 2)  # video_path and manifest of the clone
        self.assertEqual(graph["Recurse"]["class_type"], "SimpleH3ChainSaveFinish")
        self.assertEqual(graph["Recurse"]["override_display_id"], "3")  # its preview shows on this node
        self.assertEqual(graph["1"]["inputs"]["initial_state"], {"index": 2})
        self.assertEqual(set(graph), {"Recurse", "1", "2"})  # the Clip Bin is not cloned: it runs once, at the end
        self.assertTrue(graph["Recurse"]["inputs"]["state"][0].endswith("2"))


if __name__ == "__main__":
    unittest.main()
