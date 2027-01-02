# Copyright (c) 2027 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Run from the WanGP folder: python -m unittest shared.tests.test_default_device"""
import os
import unittest
from unittest import mock

from shared.default_device import set_default_cuda_device_from_arg


class DefaultDeviceTest(unittest.TestCase):
    def visible_gpus(self, *options, **environment):
        """CUDA_VISIBLE_DEVICES once WanGP has read its options."""
        with mock.patch.dict(os.environ, environment, clear=True), mock.patch("sys.argv", ["wgp.py", *options]):
            set_default_cuda_device_from_arg("gpu")
            return os.environ.get("CUDA_VISIBLE_DEVICES")

    def test_wangp_sees_only_its_gpu(self):
        self.assertEqual(self.visible_gpus(), "0")
        self.assertEqual(self.visible_gpus("--gpu", "cuda:1"), "1")

    def test_a_choice_made_outside_wangp_is_kept(self):
        self.assertEqual(self.visible_gpus(CUDA_VISIBLE_DEVICES="1"), "1")
        self.assertIsNone(self.visible_gpus(HIP_VISIBLE_DEVICES="1"))


if __name__ == "__main__":
    unittest.main()
