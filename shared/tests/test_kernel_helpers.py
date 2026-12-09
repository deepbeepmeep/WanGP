# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Unit tests for optional kernel packages (shared/kernels/expert_gguf_triton.py)."""
from __future__ import annotations

import importlib
import unittest
from unittest import mock

try:
    from shared.kernels import expert_gguf_triton
except ImportError:  # a checkout used without the application's environment
    expert_gguf_triton = None

requires_triton = unittest.skipUnless(expert_gguf_triton is not None, "PyTorch and Triton are required")


@requires_triton
class NativeExpertsTests(unittest.TestCase):
    def test_a_missing_parent_package_gives_none(self):
        with mock.patch.object(importlib.util, "find_spec", side_effect=ModuleNotFoundError("No module named 'wgpkernels'")):
            self.assertIsNone(expert_gguf_triton.native_experts_module())

    def test_an_absent_submodule_gives_none(self):
        with mock.patch.object(importlib.util, "find_spec", return_value=None):
            self.assertIsNone(expert_gguf_triton.native_experts_module())

    def test_an_installed_submodule_is_imported(self):
        installed = object()
        with mock.patch.object(importlib.util, "find_spec", return_value=object()), \
             mock.patch.object(importlib, "import_module", return_value=installed) as import_module:
            self.assertIs(expert_gguf_triton.native_experts_module(), installed)
        import_module.assert_called_once_with("wgpkernels.experts")


if __name__ == "__main__":
    unittest.main()
