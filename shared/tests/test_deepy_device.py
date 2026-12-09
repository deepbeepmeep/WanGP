# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Unit tests for --deepy-gpu (shared/deepy/device.py). They run on the CPU with mocked CUDA calls."""
from __future__ import annotations

import os
import sys
import unittest
from unittest import mock

from shared.default_device import set_default_cuda_device_from_arg

try:
    import torch
    from shared.deepy import device as deepy_device
except ImportError:  # a checkout used without the application's environment
    torch = None
    deepy_device = None

requires_torch = unittest.skipUnless(torch is not None, "PyTorch is required")


class VisibleDeviceTests(unittest.TestCase):
    def _run(self, argv):
        argv = list(argv)
        with mock.patch.object(sys, "argv", argv), \
             mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "", "WANGP_MULTI_GPU": ""}):
            changed = set_default_cuda_device_from_arg("gpu")
            return changed, argv, dict(os.environ)

    def test_deepy_gpu_outside_gpu_is_added_to_the_visible_devices(self):
        changed, argv, env = self._run(["wgp.py", "--gpu", "4,5", "--deepy-gpu", "0"])
        self.assertTrue(changed)
        self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "4,5,0")
        self.assertEqual(env["WANGP_MULTI_GPU"], "1")
        self.assertEqual(argv[2], "cuda:0")
        self.assertEqual(argv[4], "2")  # global 0 is visible index 2

    def test_deepy_gpu_already_in_gpu_keeps_its_position(self):
        changed, argv, env = self._run(["wgp.py", "--gpu", "4,5", "--deepy-gpu", "4"])
        self.assertTrue(changed)
        self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "4,5")
        self.assertEqual(argv[4], "0")

    def test_cuda_prefixes_are_accepted(self):
        changed, argv, env = self._run(["wgp.py", "--gpu=cuda:4,cuda:5", "--deepy-gpu=cuda:0"])
        self.assertTrue(changed)
        self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "4,5,0")
        self.assertEqual(argv[1], "--gpu=cuda:0")
        self.assertEqual(argv[2], "--deepy-gpu=2")

    def test_without_deepy_gpu_only_the_media_devices_are_visible(self):
        changed, argv, env = self._run(["wgp.py", "--gpu", "4,5"])
        self.assertTrue(changed)
        self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "4,5")
        self.assertEqual(argv[2], "cuda:0")

    def test_without_gpu_the_environment_is_left_alone(self):
        changed, argv, env = self._run(["wgp.py", "--deepy-gpu", "0"])
        self.assertFalse(changed)
        self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "")


@requires_torch
class DeepyDeviceTests(unittest.TestCase):
    def tearDown(self):
        deepy_device.configure("")

    def test_normalize(self):
        self.assertIsNone(deepy_device.normalize(""))
        self.assertIsNone(deepy_device.normalize("-1"))
        self.assertIsNone(deepy_device.normalize(None))
        self.assertIsNone(deepy_device.normalize("auto"))
        self.assertEqual(deepy_device.normalize("2"), 2)
        self.assertEqual(deepy_device.normalize("cuda:3"), 3)
        with self.assertRaises(ValueError):
            deepy_device.normalize("cuda:x")

    def test_configure_rejects_an_invisible_device(self):
        with mock.patch.object(deepy_device.torch.cuda, "is_available", return_value=True), \
             mock.patch.object(deepy_device.torch.cuda, "device_count", return_value=2):
            self.assertEqual(deepy_device.configure("cuda:1"), 1)
            self.assertEqual(deepy_device.index(), 1)
            with self.assertRaises(ValueError):
                deepy_device.configure("2")

    def test_cuda_index_falls_back_to_the_default_when_no_card_is_selected(self):
        deepy_device.configure("")
        self.assertEqual(deepy_device.cuda_index(0), 0)
        with mock.patch.object(deepy_device.torch.cuda, "is_available", return_value=True), \
             mock.patch.object(deepy_device.torch.cuda, "device_count", return_value=4):
            deepy_device.configure("3")
        self.assertEqual(deepy_device.cuda_index(0), 3)

    def test_context_sets_the_deepy_device_then_restores_the_caller_device(self):
        calls = []
        with mock.patch.object(deepy_device.torch.cuda, "is_available", return_value=True), \
             mock.patch.object(deepy_device.torch.cuda, "device_count", return_value=4), \
             mock.patch.object(deepy_device.torch.cuda, "current_device", return_value=0), \
             mock.patch.object(deepy_device.torch.cuda, "set_device", side_effect=calls.append):
            deepy_device.configure("1")
            with deepy_device.context():
                pass
        self.assertEqual(calls, [1, 0])

    def test_context_is_a_noop_without_a_selected_device(self):
        with mock.patch.object(deepy_device.torch.cuda, "current_device") as current, \
             mock.patch.object(deepy_device.torch.cuda, "set_device") as set_device:
            with deepy_device.context():
                pass
        current.assert_not_called()
        set_device.assert_not_called()


if __name__ == "__main__":
    unittest.main()
