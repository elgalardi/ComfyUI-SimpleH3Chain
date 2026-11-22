"""Regression checks for the November 2026 review fixes; no model loads, HTTP calls or sampling."""
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]


def load(name, relative):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


blocks = load('review_long_edit', 'long_edit_nodes.py')
direct = load('review_direct', 'direct_transfer_nodes.py')


def chain_module():
    folder = types.ModuleType('folder_paths')
    folder.get_output_directory = lambda: tempfile.gettempdir()
    sys.modules.setdefault('folder_paths', folder)
    package = types.ModuleType('review_engine')
    package.__path__ = [str(ROOT / 'stable_engine')]
    sys.modules['review_engine'] = package
    nodes = types.ModuleType('review_engine.nodes')
    for name in ('MiniMaxH3MotionContext', '_prepare_native_guide_conditioning', '_resize', '_streams_from_latent'):
        setattr(nodes, name, None)
    sys.modules['review_engine.nodes'] = nodes
    spec = importlib.util.spec_from_file_location('review_engine.chain_nodes', ROOT / 'stable_engine' / 'chain_nodes.py')
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class ReviewFixTests(unittest.TestCase):
    def plan(self, total, seconds, masked=False, transfer=False):
        return json.loads(blocks._source_plan(total, 'src', 'r', seconds, 0, 6, masked, transfer)[0])['shots']

    def test_tiny_remainder_joins_previous_block(self):
        for total, seconds, transfer in ((246, 10, True), (246, 10, False), (722, 30, True), (57, 1, False)):
            with self.subTest(total=total):
                shots = self.plan(total, seconds, transfer=transfer)
                self.assertEqual(sum(s['delivered_frames'] for s in shots), total)
                self.assertGreaterEqual(shots[-1]['delivered_frames'], 24)
                self.assertTrue(all(s['length'] % 17 == 5 for s in shots))

    def test_av_blocks_always_deliver_the_next_overlap(self):
        for total, seconds, masked, transfer in ((85, 1, False, True), (99, 2, False, True), (240, 1, True, False)):
            with self.subTest(total=total, seconds=seconds):
                shots = self.plan(total, seconds, masked, transfer)
                self.assertTrue(all(s['delivered_frames'] >= 39 for s in shots[:-1]), shots)
                for index, shot in enumerate(shots):
                    self.assertGreaterEqual(shot['length'], shot['delivered_frames'] + (39 if index else 0))

    def test_video_stream_duration_beats_container(self):
        metadata = {'streams': [{'tags': {'DURATION': '00:00:10.500000000'}}], 'format': {'duration': '12.0'}}
        self.assertAlmostEqual(blocks._video_duration(metadata), 10.5)
        metadata = {'streams': [{'nb_frames': '240', 'avg_frame_rate': '24/1'}], 'format': {'duration': '11.0'}}
        self.assertAlmostEqual(blocks._video_duration(metadata), 10.0)

    def test_masked_av_guide_audio_is_silent_under_the_placeholder(self):
        state = {'plan': {'compatibility': {'anchor_mode': 'head'}}}
        outputs = (None, None, 294, 12.0, 'r', 'status')
        with patch.object(blocks.SimpleH3SourceVideoLoadedBlock, 'prepare', return_value=outputs), \
             patch.object(blocks.SimpleH3SourceVideoBlock, '_window', return_value=(1, {}, 240, 240, 294)):
            audio = blocks.SimpleH3SourceVideoLoadedAVBlock().prepare(
                None, state, {'waveform': torch.ones(1, 2, 24000), 'sample_rate': 2400}, True)[6]
        waveform = audio['waveform']
        self.assertEqual(waveform.shape[-1], round(294 * 2400 / 24))
        self.assertEqual(float(waveform[..., :round(39 * 100)].abs().sum()), 0.0)
        self.assertGreater(float(waveform[..., 3900:4000].abs().sum()), 0.0)

    def test_unwired_lazy_audio_is_never_requested(self):
        prompt = {'7': {'inputs': {'images': ['3', 0]}}}
        self.assertEqual(direct.SimpleH3DirectTransferPrepare().check_lazy_status(
            None, True, None, prompt=prompt, unique_id='7'), [])
        prompt['7']['inputs']['source_audio'] = ['4', 2]
        self.assertEqual(direct.SimpleH3DirectTransferPrepare().check_lazy_status(
            None, True, None, prompt=prompt, unique_id='7'), ['source_audio'])
        node = blocks.SimpleH3SourceVideoLoadedAVBlock()
        self.assertEqual(node.check_lazy_status(None, {}, None, True, prompt={'9': {'inputs': {}}}, unique_id='9'), [])

    def test_direct_output_uses_generated_audio_when_source_audio_is_missing(self):
        generated = {'waveform': torch.ones(1, 2, 4800), 'sample_rate': 4800}
        images, audio = direct.SimpleH3DirectTransferOutput().finish(torch.zeros(30, 1, 1, 3), 24, generated, True, None)
        self.assertEqual(images.shape[0], 24)
        self.assertEqual(audio['waveform'].shape[-1], 4800)

    def test_later_overlap_is_continuous_at_both_band_edges(self):
        source = (ROOT / 'ultimate_upscale.py').read_text(encoding='utf-8')
        start = source.index('def blend_weights(')
        end = source.index('\ndef ', start + 1)
        scope = {'torch': torch}
        exec(source[start:end], scope)
        t = torch.linspace(0.0, 1.0, 16)
        for blend in ('linear', 'smoothstep', 'midpoint'):
            for mode in ('earlier', 'later'):
                weights = scope['blend_weights'](t, blend, mode)
                self.assertAlmostEqual(float(weights[0]), 0.0, msg=(blend, mode))
                self.assertAlmostEqual(float(weights[-1]), 1.0, msg=(blend, mode))
            self.assertGreaterEqual(float(scope['blend_weights'](t, blend, 'later').mean()),
                                    float(scope['blend_weights'](t, blend, 'earlier').mean()))

    def test_final_scene_recovery_is_capped(self):
        chain = chain_module()
        plan = chain._normalize_plan(json.dumps({'shots': [{'prompt': 'x', 'duration_seconds': 10}] * 20}), 'r', 960, 544, 39,
                                     'video', 'head', 'disabled', 'generated_audio', 39, 15.0, 5, 0, 18, 'fp',
                                     preserve_delivered_duration=False, compensate_final_overlap_loss=True)
        raws = [shot['raw_frames'] for shot in plan['shots']]
        self.assertLessEqual(raws[-1], 2 * max(raws[:-1]))
        self.assertIn('not recovered', plan['summary'])
        small = chain._normalize_plan(json.dumps({'shots': [{'prompt': 'x', 'duration_seconds': 10}] * 4}), 'r', 960, 544, 39,
                                      'video', 'head', 'disabled', 'generated_audio', 39, 15.0, 5, 0, 18, 'fp',
                                      preserve_delivered_duration=False, compensate_final_overlap_loss=True)
        self.assertNotIn('not recovered', small['summary'])
        self.assertEqual(small['shots'][-1]['requested_delivered_frames'], small['shots'][-1]['delivered_frames'])

    def test_temporary_preview_cleanup_keeps_saved_finals_and_foreign_files(self):
        import ast
        tree = ast.parse((ROOT / '__init__.py').read_text(encoding='utf-8'))
        cls = next(n for n in tree.body if getattr(n, 'name', None) == 'SimpleH3ChainAssemble')
        method = next(n for n in cls.body if getattr(n, 'name', None) == '_remove_completed_run')
        with tempfile.TemporaryDirectory() as root:
            run = Path(root) / 'shared'
            for name in ('final/earlier.mp4', 'previews/base/clip_0001.mp4', 'previews/base/keep.mp4',
                         'checkpoints/clip_0001.safetensors', 'manifest.json', 'other_project/video.mp4'):
                (run / name).parent.mkdir(parents=True, exist_ok=True)
                (run / name).write_bytes(b'x')
            chain = types.SimpleNamespace(_safe_unlink=lambda path: os.remove(path),
                                          _LOG=types.SimpleNamespace(warning=print))
            scope = {'os': os, 'threading': __import__('threading'), '_chain': chain,
                     '_safe_run_name': lambda name: name,
                     'folder_paths': types.SimpleNamespace(get_output_directory=lambda: root)}
            module = ast.Module(body=[ast.FunctionDef(**{**method.__dict__, 'decorator_list': []})], type_ignores=[])
            exec(compile(ast.fix_missing_locations(module), 'review', 'exec'), scope)
            keep = str(run / 'previews/base/keep.mp4')
            scope['_remove_completed_run']({'run_name': 'shared'}, keep_path=keep)
            self.assertTrue((run / 'final/earlier.mp4').exists())
            self.assertTrue((run / 'other_project/video.mp4').exists())
            self.assertTrue(Path(keep).exists())
            self.assertFalse((run / 'checkpoints').exists())
            self.assertFalse((run / 'manifest.json').exists())
            self.assertFalse((run / 'previews/base/clip_0001.mp4').exists())

    def test_first_scene_audio_skips_the_imported_head(self):
        chain = chain_module()
        rate, fps = 2400, 24
        first = torch.arange(243 * 100, dtype=torch.float32).reshape(1, 1, -1)
        second = torch.zeros(1, 1, 243 * 100)
        store = {'c1': {'masked_raw_audio': first, 'delivered_audio': first[..., 3900:3900 + 20400]},
                 'c2': {'masked_raw_audio': second, 'delivered_audio': second[..., 3900:3900 + 20400]}}
        manifest = {'total_delivered_frames': 204 + 204,
                    'compatibility': {'generation_fingerprint': 'x:type=masked_av:y', 'context_length': 39},
                    'segments': [{'index': 1, 'checkpoint': 'c1', 'raw_frames': 243, 'delivered_frames': 204},
                                 {'index': 2, 'checkpoint': 'c2', 'raw_frames': 243, 'delivered_frames': 204}]}
        for segment in manifest['segments']:
            segment['sample_rate'] = rate
        with patch.object(chain, '_absolute_output_path', side_effect=lambda value: value), \
             patch.object(chain, '_st_load', side_effect=lambda path: store[path]):
            result = chain._generated_audio(manifest)
        waveform = result['waveform']
        self.assertEqual(float(waveform[0, 0, 0]), 3900.0)  # starts after the 39-frame imported head


if __name__ == '__main__':
    unittest.main()
