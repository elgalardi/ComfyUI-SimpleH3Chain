"""Simple H3 Text Encoder Key: same conditioning as the vendored Plato's Key patch, and it survives clone()."""
import importlib
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest

import torch
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[1]


class Inner(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layer, self.layer_idx, self.layer_norm_hidden_state = "last", None, True
        self.options_default = ("last", None, True)


class Tok:
    def __init__(self):
        self.min_length, self.start_token = 1024, 2


class FakeCLIP:
    def __init__(self):
        self.cond_stage_model, self.tokenizer, self.layer_idx, self.calls = Inner(), Tok(), None, []

    def clone(self, disable_dynamic=False):
        copy = FakeCLIP()
        copy.cond_stage_model, copy.tokenizer, copy.layer_idx, copy.calls = (
            self.cond_stage_model, self.tokenizer, self.layer_idx, self.calls)
        return copy

    def clip_layer(self, index):
        self.layer_idx = index

    def tokenize(self, text, return_word_ids=False, llama_template=None, **kwargs):
        if "minimax_ref_items" in kwargs:
            raise TypeError("donor tokenizer")
        self.calls.append((text, llama_template, self.tokenizer.min_length))
        return {"q": [[(1, 1.0)] * 6]}

    def encode_from_tokens_scheduled(self, tokens, **kwargs):
        shape = (1, 4, 6, 8) if self.cond_stage_model.layer == "all" else (1, 6, 8)
        return [[torch.arange(torch.Size(shape).numel(), dtype=torch.float32).reshape(shape) / 10, {}]]


class TextEncoderKeyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp())
        (cls.tmp / "clip_projections").mkdir()
        folder = types.ModuleType("folder_paths")
        folder.models_dir = str(cls.tmp)
        folder.folder_names_and_paths = {"clip_projections": ([str(cls.tmp / "clip_projections")], {".safetensors"})}
        folder.add_model_folder_path = lambda name, path, is_default=False: None
        folder.get_folder_paths = lambda name: folder.folder_names_and_paths.get(name, ([], set()))[0]
        sys.modules["folder_paths"] = folder
        package = types.ModuleType("sh3_key_pkg")
        package.__path__ = [str(ROOT)]
        sys.modules["sh3_key_pkg"] = package
        cls.m = importlib.import_module("sh3_key_pkg.text_encoder_key")
        cls.pk = importlib.import_module("sh3_key_pkg.third_party.platos_key.nodes")
        torch.manual_seed(0)
        for name, meta, rows, cols in (("one.safetensors", {"donor_layer": "-1"}, 8, 12),
                                       ("two.safetensors", {"donor_layers": json.dumps([-1, -3])}, 16, 12),
                                       ("h3.safetensors", {"donor_layer": "-1"}, 8, 5120)):
            save_file({"R": torch.randn(rows, cols) * 0.01, "scale": torch.tensor([2.0]),
                       "donor_mean": torch.randn(rows), "target_mean": torch.zeros(cols)},
                      str(cls.tmp / "clip_projections" / name), metadata=meta)

    def run_both(self, name, **kwargs):
        ours = self.m.SimpleH3TextEncoderKey().attach(FakeCLIP(), name, 1.0, **kwargs)[0]
        upstream = self.pk.PlatosKeyPatchCLIP().patch(FakeCLIP(), name, 1.0,
                                                      inject_token0_sink=kwargs.get("first_word_fix", True))[0]
        return [clip.encode_from_tokens_scheduled(clip.tokenize("hello", minimax_ref_items=[1])) for clip in (ours, upstream)]

    def test_same_conditioning_as_the_vendored_patch(self):
        for name in ("one.safetensors", "two.safetensors", "h3.safetensors"):
            ours, upstream = self.run_both(name)
            self.assertTrue(torch.equal(ours[0][0], upstream[0][0]), name)
            self.assertEqual(sorted(ours[0][1]), sorted(upstream[0][1]))

    def test_first_word_fix_restores_token_zero_on_h3_keys(self):
        on, _ = self.run_both("h3.safetensors", first_word_fix=True)
        off, _ = self.run_both("h3.safetensors", first_word_fix=False)
        self.assertEqual(on[0][0].shape[-1], 5120)
        self.assertGreater(float(on[0][0][0, 0].pow(2).mean().sqrt()), 50.0)
        self.assertLess(float(off[0][0][0, 0].pow(2).mean().sqrt()), 50.0)

    def test_survives_clone_and_does_not_stack(self):
        clip = self.m.SimpleH3TextEncoderKey().attach(FakeCLIP(), "one.safetensors", 1.0, True)[0]
        copy = clip.clone()
        copy.clip_layer(-2)
        self.assertEqual(copy.encode_from_tokens_scheduled(copy.tokenize("x"))[0][0].shape[-1], 12)
        again = self.m.SimpleH3TextEncoderKey().attach(clip, "one.safetensors", 1.0, True)[0]
        self.assertEqual(again.encode_from_tokens_scheduled(again.tokenize("x"))[0][0].shape[-1], 12)
        self.assertFalse(hasattr(FakeCLIP(), "_h3_key_args"))

    def test_raw_text_without_padding(self):
        clip = self.m.SimpleH3TextEncoderKey().attach(FakeCLIP(), "one.safetensors", 1.0, True)[0]
        clip.tokenize("hello")
        self.assertEqual(clip.calls[-1], ("hello", "{}", 1))
        self.assertEqual(clip.tokenizer.min_length, 1024)


if __name__ == "__main__":
    unittest.main()
