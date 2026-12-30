import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(ROOT))

import torch  # noqa: E402
import comfy.nested_tensor  # noqa: E402

PKG = os.path.basename(ROOT)
pkg = __import__(PKG)
from importlib import import_module  # noqa: E402
chain_finish = import_module(PKG + ".chain_finish")


def av(video):
    return {"samples": comfy.nested_tensor.NestedTensor((video, torch.zeros(1, 32, 2, 40))),
            "noise_mask": None}


class KeystoneTests(unittest.TestCase):
    def test_lock_puts_the_keystone_first_and_keeps_the_real_frame(self):
        video = torch.randn(1, 24, 12, 4, 6)
        keystone = torch.full((1, 24, 1, 4, 6), 7.0)
        out = pkg.SimpleH3ChainContext._lock_keystone(av(video), {"keystone_latent": keystone})
        locked = out["samples"].unbind()[0]
        self.assertTrue(torch.equal(locked[:, :, 0:1], keystone))
        self.assertTrue(torch.equal(locked[:, :, 1:], video[:, :, 1:]))
        self.assertTrue(torch.equal(out["_simple_h3_keystone_real"], video[:, :, 0:1]))

    def test_other_size_or_no_keystone_leaves_the_latent(self):
        latent = av(torch.randn(1, 24, 12, 4, 6))
        self.assertIs(pkg.SimpleH3ChainContext._lock_keystone(latent, {"keystone_latent": torch.zeros(1, 24, 1, 8, 8)}), latent)
        self.assertIs(pkg.SimpleH3ChainContext._lock_keystone(latent, {"segments": []}), latent)

    def test_keystone_kept_for_the_next_clip(self):
        video = torch.randn(1, 24, 12, 4, 6)
        inherited = torch.ones(1, 24, 1, 4, 6)
        keep = chain_finish._keystone_to_keep
        self.assertTrue(torch.equal(keep({"index": 1}, video, {}), video[:, :, 0:1]))  # a take starts here
        self.assertTrue(torch.equal(keep({"external_context": True, "keystone_latent": inherited}, video, {}), inherited))
        self.assertTrue(torch.equal(keep({"external_context": True}, video, {"_simple_h3_keystone_real": 1}),
                                    video[:, :, 0:1]))
        self.assertIsNone(keep({"external_context": True}, video, {}))


if __name__ == "__main__":
    unittest.main()
