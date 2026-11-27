"""Simple H3 Text Encoder Key: projection math, encoder parity rules and clone survival, with a fake CLIP."""
import importlib.util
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
        model = self.cond_stage_model
        shape = (1, 4, 6, 8) if model.layer == "all" else (1, 6, 8)
        return [[torch.arange(torch.Size(shape).numel(), dtype=torch.float32).reshape(shape) / 10, {}]]


class TextEncoderKeyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp())
        (cls.tmp / "clip_projections").mkdir()
        folder = types.ModuleType("folder_paths")
        folder.models_dir = str(cls.tmp)
        sys.modules["folder_paths"] = folder
        spec = importlib.util.spec_from_file_location("simple_h3_key", ROOT / "text_encoder_key.py")
        cls.m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.m)
        torch.manual_seed(0)
        cls.R, cls.mu_d, cls.mu_t = torch.randn(8, 12), torch.randn(8), torch.randn(12)
        for name, meta, rows in (("one.safetensors", {"donor_layer": "-1"}, 8),
                                 ("two.safetensors", {"donor_layers": json.dumps([-1, -3])}, 16)):
            save_file({"R": torch.randn(rows, 12) if rows == 16 else cls.R, "scale": torch.tensor([2.0]),
                       "donor_mean": torch.randn(rows) if rows == 16 else cls.mu_d, "target_mean": cls.mu_t},
                      str(cls.tmp / "clip_projections" / name), metadata=meta)

    def keyed(self, name="one.safetensors", strength=1.0):
        return self.m.SimpleH3TextEncoderKey().attach(FakeCLIP(), name, strength)[0]

    def test_projection_and_h3_metadata(self):
        clip = self.keyed()
        cond = clip.encode_from_tokens_scheduled(clip.tokenize("hello"))
        x = FakeCLIP().encode_from_tokens_scheduled(None)[0][0][:, 1:]  # <bos> dropped after encoding
        expected = (x - self.mu_d) @ self.R * 2.0 + self.mu_t
        self.assertTrue(torch.allclose(cond[0][0], expected, atol=1e-5))
        self.assertEqual(tuple(cond[0][1]["minimax_token_tags"].shape), (1, 5))
        self.assertEqual(cond[0][1]["pooled_output"].shape[-1], 12)

    def test_raw_text_no_padding_and_layer_choice(self):
        clip = self.keyed()
        clip.encode_from_tokens_scheduled(clip.tokenize("hello", minimax_ref_items=[1]))
        self.assertEqual(clip.calls[-1], ("hello", "{}", 1))
        self.assertEqual(clip.tokenizer.min_length, 1024)  # restored
        self.assertEqual(clip.cond_stage_model.options_default, ("last", None, True))  # restored

    def test_multi_layer_keys_concatenate(self):
        clip = self.keyed("two.safetensors")
        self.assertEqual(clip.encode_from_tokens_scheduled(clip.tokenize("x"))[0][0].shape[-1], 12)

    def test_survives_clone(self):
        clip = self.keyed().clone()
        clip.clip_layer(-2)
        self.assertEqual(clip.encode_from_tokens_scheduled(clip.tokenize("x"))[0][0].shape[-1], 12)
        self.assertFalse(hasattr(FakeCLIP(), "_h3_key"))

    def test_mismatched_key_is_explained(self):
        with self.assertRaisesRegex(ValueError, "expects 8"):
            self.m.load_key("one.safetensors").project(torch.randn(1, 3, 5))


if __name__ == "__main__":
    unittest.main()
