# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Unit tests for optional kernel packages (shared/kernels/expert_gguf_triton.py)."""
from __future__ import annotations

import unittest
from unittest import mock

try:
    from shared.kernels import expert_gguf_triton
except ImportError:  # a checkout used without the application's environment
    expert_gguf_triton = None

requires_triton = unittest.skipUnless(expert_gguf_triton is not None, "PyTorch and Triton are required")


@requires_triton
class NativeExpertsTests(unittest.TestCase):
    def setUp(self):
        expert_gguf_triton.native_experts.cache_clear()

    def tearDown(self):
        expert_gguf_triton.native_experts.cache_clear()

    def test_a_missing_parent_package_gives_none(self):
        error = ModuleNotFoundError("No module named 'wgpkernels'", name="wgpkernels")
        with mock.patch.object(expert_gguf_triton.importlib, "import_module", side_effect=error):
            self.assertIsNone(expert_gguf_triton.native_experts())

    def test_a_missing_submodule_gives_none(self):
        error = ModuleNotFoundError("No module named 'wgpkernels.experts'", name="wgpkernels.experts")
        with mock.patch.object(expert_gguf_triton.importlib, "import_module", side_effect=error):
            self.assertIsNone(expert_gguf_triton.native_experts())

    def test_another_missing_module_is_not_hidden(self):
        error = ModuleNotFoundError("No module named 'other'", name="other")
        with mock.patch.object(expert_gguf_triton.importlib, "import_module", side_effect=error):
            with self.assertRaises(ModuleNotFoundError):
                expert_gguf_triton.native_experts()

    def test_an_installed_submodule_is_imported(self):
        installed = object()
        with mock.patch.object(expert_gguf_triton.importlib, "import_module", return_value=installed) as import_module:
            self.assertIs(expert_gguf_triton.native_experts(), installed)
        import_module.assert_called_once_with("wgpkernels.experts")


if __name__ == "__main__":
    unittest.main()
