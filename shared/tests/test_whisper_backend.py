# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Unit tests for the Whisper backend and model download choices."""
from __future__ import annotations

import unittest
from unittest import mock

from shared.deepy import assets


class WhisperBackendTests(unittest.TestCase):
    def test_explicit_backend_is_kept(self):
        self.assertEqual(assets.whisper_backend({"whisper_backend": "openai"}), "openai")
        self.assertEqual(assets.whisper_backend({"whisper_backend": "faster-whisper"}), "faster-whisper")

    def test_auto_uses_faster_whisper_when_installed_and_downloaded(self):
        with mock.patch.object(assets.importlib.util, "find_spec", return_value=object()), \
             mock.patch.object(assets, "whisper_model_name", return_value="large-v3"), \
             mock.patch.object(assets, "_faster_whisper_model_files_present", return_value=True):
            self.assertEqual(assets.whisper_backend({"whisper_backend": "auto"}), "faster-whisper")

    def test_auto_falls_back_when_the_package_is_missing(self):
        with mock.patch.object(assets.importlib.util, "find_spec", return_value=None):
            self.assertEqual(assets.whisper_backend({"whisper_backend": "auto"}), "openai")

    def test_auto_falls_back_when_the_model_is_not_downloaded(self):
        with mock.patch.object(assets.importlib.util, "find_spec", return_value=object()), \
             mock.patch.object(assets, "whisper_model_name", return_value="large-v3"), \
             mock.patch.object(assets, "_faster_whisper_model_files_present", return_value=False):
            self.assertEqual(assets.whisper_backend({"whisper_backend": "auto"}), "openai")

    def test_faster_whisper_download_def_is_used_for_the_backend(self):
        definition = assets.whisper_download_def("large-v3", "faster-whisper")
        self.assertEqual(definition["sourceFolderList"], [assets.WHISPER_FASTER_LARGE_V3_FOLDER])
        self.assertEqual(definition["repoId"], "Systran/faster-whisper-large-v3")


if __name__ == "__main__":
    unittest.main()
