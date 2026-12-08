# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Unit tests for --deepy-gpu (shared/deepy/device.py). They run on the CPU with mocked CUDA calls."""
from __future__ import annotations

import unittest
from unittest import mock

try:
    import torch
    from shared.deepy import device as deepy_device
except ImportError:  # a checkout used without the application's environment
    torch = None
    deepy_device = None

requires_torch = unittest.skipUnless(torch is not None, "PyTorch is required")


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
